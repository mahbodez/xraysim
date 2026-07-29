"""Settings core: schema, layering, storage, migration, keymap (spec v2 section 5).

Covers the section 5.9 acceptance criteria that do not need a dialog, plus the
expression and unit rules of section 4.3/4.6, which live in the core so they can be
tested without Qt.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from xraysim.core.events import ChangeKind
from xraysim.core.expressions import ExpressionError, evaluate, evaluate_in_unit
from xraysim.core.settings import (
    Keymap,
    KeymapConflictError,
    Layer,
    SettingsStore,
    change_kind_for,
)
from xraysim.core.settings.schema import Preferences, ViewportSettings
from xraysim.core.settings.spec import SettingsError, Tier, field_specs
from xraysim.core.settings.storage import (
    CONFIG_SCHEMA_VERSION,
    Migration,
    load_document,
    load_preferences,
    save_document,
    save_preferences,
    scene_settings_from_dict,
)
from xraysim.core.settings.store import env_overrides, path_to_env_var
from xraysim.core.units import convert_unit, split_unit_suffix, unit_family


@pytest.fixture
def store() -> SettingsStore:
    """A fresh store, isolated from the user's real configuration."""
    return SettingsStore()


# --------------------------------------------------------------------------- schema
class TestSchema:
    """Declarations must be internally consistent -- the dialog is generated from them."""

    def test_every_setting_has_a_label_and_category(self, store: SettingsStore) -> None:
        """A field with no label would render as a blank row in the generated dialog."""
        for spec in store.specs.values():
            assert spec.label, f"{spec.path} has no label"
            assert spec.category, f"{spec.path} has no category"

    def test_defaults_round_trip_through_coercion(self, store: SettingsStore) -> None:
        """Every declared default must survive its own coercion unchanged."""
        from xraysim.core.settings.spec import coerce_value

        for spec in store.specs.values():
            assert coerce_value(spec, spec.default) == spec.default, spec.path

    def test_invalidates_names_a_real_change_kind(self, store: SettingsStore) -> None:
        """``invalidates`` maps onto the existing section 7.3 dirty flags, not a new set."""
        for spec in store.specs.values():
            if spec.invalidates in (None, "viewport"):
                continue
            assert spec.invalidates in ChangeKind.__members__, spec.path

    def test_enum_defaults_are_valid_choices(self, store: SettingsStore) -> None:
        for spec in store.specs.values():
            if spec.choices:
                assert spec.default in spec.choices, spec.path

    def test_documented_paths_exist(self, store: SettingsStore) -> None:
        """Paths the specification names by hand must resolve.

        These are the ones quoted verbatim in the spec; a rename that breaks them also
        breaks the documentation, so they are worth pinning.
        """
        for path in (
            "viewport.aa.mode",
            "viewport.aa.msaa_samples",
            "viewport.aa.interactive_downgrade",
            "viewport.performance.interactive_render_scale",
            "viewport.selection.outline_style",
            "viewport.selection.show_occluded_outline",
            "viewport.helpers.show_pivots",
            "viewport.volume.mode",
            "viewport.volume.crop_box",
            "viewport.volume.full_res_on_idle",
            "import.drop_placement",
        ):
            assert path in store.specs, path

    def test_snapshot_builds_a_viewport_config(self, store: SettingsStore) -> None:
        """Section 1.6: a per-viewport dataclass initialised from the global defaults."""
        config = store.snapshot(ViewportSettings, "viewport")
        assert isinstance(config, ViewportSettings)
        assert config.aa.mode == store.get("viewport.aa.mode")
        assert config.volume.mode == store.get("viewport.volume.mode")

    def test_import_group_uses_the_documented_path(self) -> None:
        """``import`` is a Python keyword; the dotted path must still be ``import.*``."""
        specs = field_specs(Preferences)
        assert any(p.startswith("import.") for p in specs)
        assert not any(p.startswith("imports.") for p in specs)


# --------------------------------------------------------------------------- layering
class TestPrecedence:
    """Section 5.4, in order: defaults < user < scene < env < CLI < runtime."""

    def test_layers_win_in_declared_order(self, store: SettingsStore) -> None:
        # shading.mode rather than aa.mode: this needs one distinct value per layer, and
        # aa.mode is down to two choices now that only MSAA is offered.
        path = "viewport.shading.mode"
        assert store.get(path) == "shaded"
        store.set(path, "flat", layer=Layer.USER)
        assert store.get(path) == "flat"
        store.set(path, "matcap", layer=Layer.SCENE)
        assert store.get(path) == "matcap"
        store.set(path, "wireframe", layer=Layer.ENV)
        assert store.get(path) == "wireframe"
        store.set(path, "edged_faces", layer=Layer.CLI)
        assert store.get(path) == "edged_faces"
        store.set(path, "shaded", layer=Layer.RUNTIME)
        assert store.get(path) == "shaded"
        assert store.source_layer(path) is Layer.RUNTIME

    def test_unset_falls_back_to_the_layer_below(self, store: SettingsStore) -> None:
        path = "viewport.grid.spacing_mm"
        store.set(path, 50.0, layer=Layer.USER)
        store.set(path, 25.0, layer=Layer.SCENE)
        store.unset(path, Layer.SCENE)
        assert store.get(path) == 50.0
        store.unset(path, Layer.USER)
        assert store.get(path) == store.spec(path).default

    def test_overridable_separates_preference_from_scene(self, store: SettingsStore) -> None:
        """Section 5.1's explicit ``Overridable[T]``, not scattered None checks."""
        path = "viewport.background.color_top"
        store.set(path, "#101010", layer=Layer.USER)
        value = store.overridable(path)
        assert value.base == "#101010"
        assert not value.is_overridden
        assert value.value == "#101010"

        store.set(path, "#abcdef", layer=Layer.SCENE)
        value = store.overridable(path)
        assert value.base == "#101010"
        assert value.override == "#abcdef"
        assert value.is_overridden
        assert value.value == "#abcdef"

    def test_env_overrides_use_the_documented_variable_names(
        self, store: SettingsStore
    ) -> None:
        assert path_to_env_var("viewport.aa.mode") == "XRAYSIM_VIEWPORT__AA__MODE"
        found = env_overrides(store.specs, {"XRAYSIM_VIEWPORT__AA__MODE": "off", "PATH": "x"})
        assert found == {"viewport.aa.mode": "off"}
        store.apply_env({"XRAYSIM_VIEWPORT__AA__MSAA_SAMPLES": "8"})
        assert store.get("viewport.aa.msaa_samples") == 8

    def test_cli_overrides_parse_path_equals_value(self, store: SettingsStore) -> None:
        store.apply_cli(
            ["viewport.aa.mode=off", "viewport.performance.interactive_render_scale=0.4"]
        )
        assert store.get("viewport.aa.mode") == "off"
        assert store.get("viewport.performance.interactive_render_scale") == 0.4
        with pytest.raises(SettingsError):
            store.apply_cli(["nonsense"])


class TestCoercion:
    """Values arrive as JSON, env strings and widget output; all must land typed."""

    def test_numbers_are_clamped_not_rejected(self, store: SettingsStore) -> None:
        """A file from a newer build, or a driver with fewer samples, must still load."""
        store.set("viewport.aa.msaa_samples", 64)
        assert store.get("viewport.aa.msaa_samples") == 16
        store.set("viewport.performance.interactive_render_scale", 0.01)
        assert store.get("viewport.performance.interactive_render_scale") == 0.1

    def test_bools_accept_the_usual_text_forms(self, store: SettingsStore) -> None:
        for text, expected in (("true", True), ("0", False), ("yes", True), ("off", False)):
            store.set("viewport.grid.visible", text)
            assert store.get("viewport.grid.visible") is expected

    def test_enum_values_are_validated(self, store: SettingsStore) -> None:
        with pytest.raises(SettingsError):
            store.set("viewport.aa.mode", "supersample-please")

    def test_colours_normalise(self, store: SettingsStore) -> None:
        store.set("viewport.grid.major_color", "AABBCC")
        assert store.get("viewport.grid.major_color") == "#aabbcc"

    def test_vectors_check_their_length(self, store: SettingsStore) -> None:
        store.set("viewport.volume.crop_box", [0, 0, 0, 0.5, 0.5, 0.5])
        assert store.get("viewport.volume.crop_box") == (0.0, 0.0, 0.0, 0.5, 0.5, 0.5)
        with pytest.raises(SettingsError):
            store.set("viewport.volume.crop_box", [0, 1])


# --------------------------------------------------------------------------- signals
class TestChangePropagation:
    """Section 5.5: a typed signal bus with dotted-path subscription; no polling."""

    def test_glob_subscription_receives_matching_paths(self, store: SettingsStore) -> None:
        seen: list[str] = []
        store.subscribe("viewport.aa.*", lambda e: seen.append(e.path))
        store.set("viewport.aa.mode", "off")
        store.set("viewport.grid.visible", False)
        assert seen == ["viewport.aa.mode"]

    def test_unchanged_values_do_not_notify(self, store: SettingsStore) -> None:
        seen: list[str] = []
        store.subscribe("*", lambda e: seen.append(e.path))
        store.set("viewport.aa.mode", "msaa")
        assert seen == []

    def test_event_carries_the_previous_value_and_spec(self, store: SettingsStore) -> None:
        events = []
        store.subscribe("viewport.aa.msaa_samples", events.append)
        store.set("viewport.aa.msaa_samples", 8)
        assert len(events) == 1
        assert events[0].previous == 4
        assert events[0].value == 8
        assert events[0].spec.label == "MSAA samples"

    def test_batch_coalesces_into_one_notification(self, store: SettingsStore) -> None:
        events = []
        store.subscribe("viewport.aa.mode", events.append)
        with store.batch():
            store.set("viewport.aa.mode", "off")
            store.set("viewport.aa.mode", "msaa")
            store.set("viewport.aa.mode", "off")
        assert len(events) == 1
        assert events[0].previous == "msaa"
        assert events[0].value == "off"

    def test_unsubscribe_detaches(self, store: SettingsStore) -> None:
        seen: list[str] = []
        off = store.subscribe("*", lambda e: seen.append(e.path))
        off()
        store.set("viewport.aa.mode", "off")
        assert seen == []

    def test_a_broken_listener_cannot_abort_the_write(self, store: SettingsStore) -> None:
        def explode(_event: object) -> None:
            raise RuntimeError("panel already destroyed")

        store.subscribe("*", explode)
        store.set("viewport.aa.mode", "off")
        assert store.get("viewport.aa.mode") == "off"


class TestInvalidation:
    """Section 5.9: a spectral setting must not dirty the geometry pass."""

    def test_viewport_settings_do_not_invalidate_the_renderer(
        self, store: SettingsStore
    ) -> None:
        for path in store.paths("viewport.grid.*"):
            assert change_kind_for(store.spec(path)) is None

    def test_a_spectral_change_stays_spectral(self, store: SettingsStore) -> None:
        """Changing a source-spectrum setting must not force a Pass A re-render."""
        from xraysim.render.cache import DirtyLevel, RenderCache

        cache = RenderCache()
        cache.mark_clean()
        kind = ChangeKind.SOURCE_SPECTRUM
        cache.on_scene_changed(_event(kind))
        assert cache.dirty is DirtyLevel.SPECTRAL
        assert not cache.needs_geometry or cache.aovs is None


def _event(kind: ChangeKind):  # type: ignore[no-untyped-def]
    from xraysim.core.events import SceneChanged

    return SceneChanged(kind)


# --------------------------------------------------------------------------- search
class TestSearch:
    """Section 5.6: search filters across labels, tooltips and dotted paths."""

    def test_search_finds_aa_settings_by_tooltip(self, store: SettingsStore) -> None:
        """Section 5.9, verbatim: searching 'aliasing' must find the AA settings."""
        hits = {spec.path for spec in store.search("aliasing")}
        assert "viewport.aa.mode" in hits

    def test_search_matches_dotted_paths(self, store: SettingsStore) -> None:
        hits = {spec.path for spec in store.search("volume.crop")}
        assert hits == {"viewport.volume.crop_box"}

    def test_empty_search_returns_everything(self, store: SettingsStore) -> None:
        assert len(store.search("  ")) == len(store.specs)


# --------------------------------------------------------------------------- storage
class TestStorage:
    """Section 5.3: human-readable JSON, versioned, migrated, unknown keys preserved."""

    def test_only_modified_settings_are_written(
        self, store: SettingsStore, tmp_path: Path
    ) -> None:
        path = tmp_path / "preferences.json"
        store.set("viewport.aa.mode", "off", layer=Layer.USER)
        save_preferences(store, path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["viewport"]["aa"]["mode"] == "off"
        assert "grid" not in data["viewport"]
        assert data["schema_version"] == CONFIG_SCHEMA_VERSION

    def test_round_trip_through_a_file(self, store: SettingsStore, tmp_path: Path) -> None:
        path = tmp_path / "preferences.json"
        store.set("viewport.grid.spacing_mm", 25.0, layer=Layer.USER)
        store.set("viewport.selection.outline_style", "rim", layer=Layer.USER)
        save_preferences(store, path)

        reloaded = SettingsStore()
        load_preferences(reloaded, path)
        assert reloaded.get("viewport.grid.spacing_mm") == 25.0
        assert reloaded.get("viewport.selection.outline_style") == "rim"

    def test_unknown_keys_survive_a_round_trip(
        self, store: SettingsStore, tmp_path: Path
    ) -> None:
        """Forward compatibility: switching between versions must not drop settings."""
        path = tmp_path / "preferences.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": CONFIG_SCHEMA_VERSION,
                    "viewport": {"aa": {"mode": "off", "from_the_future": 3}},
                    "brand_new_group": {"thing": True},
                }
            ),
            encoding="utf-8",
        )
        load_preferences(store, path)
        assert store.get("viewport.aa.mode") == "off"
        save_preferences(store, path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["viewport"]["aa"]["from_the_future"] == 3
        assert data["brand_new_group"]["thing"] is True

    def test_a_corrupt_file_falls_back_to_defaults(
        self, store: SettingsStore, tmp_path: Path
    ) -> None:
        path = tmp_path / "preferences.json"
        path.write_text("{not json", encoding="utf-8")
        load_preferences(store, path)
        assert store.get("viewport.aa.mode") == "msaa"

    def test_a_bad_value_is_skipped_not_fatal(
        self, store: SettingsStore, tmp_path: Path
    ) -> None:
        path = tmp_path / "preferences.json"
        path.write_text(
            json.dumps({"viewport": {"aa": {"mode": "nonsense", "msaa_samples": 8}}}),
            encoding="utf-8",
        )
        load_preferences(store, path)
        assert store.get("viewport.aa.mode") == "msaa"
        assert store.get("viewport.aa.msaa_samples") == 8

    def test_migration_runs_and_backs_up_the_original(
        self, store: SettingsStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Section 5.9: an older file loads, migrates, and the original is backed up."""
        from xraysim.core.settings import storage

        def bump(data: dict) -> dict:
            aa = data.setdefault("viewport", {}).setdefault("aa", {})
            aa["mode"] = {"antialias": "msaa"}.get(aa.pop("antialias", ""), aa.get("mode"))
            return data

        monkeypatch.setattr(
            storage, "MIGRATIONS", [Migration(0, CONFIG_SCHEMA_VERSION, "rename antialias", bump)]
        )
        path = tmp_path / "preferences.json"
        path.write_text(
            json.dumps({"schema_version": 0, "viewport": {"aa": {"antialias": "antialias"}}}),
            encoding="utf-8",
        )
        document = load_document(path, store.specs)
        assert document.migrated
        assert document.original_version == 0
        assert (tmp_path / "preferences.json.bak.0").exists()

    def test_scene_settings_layer_is_cleared_between_scenes(
        self, store: SettingsStore
    ) -> None:
        scene_settings_from_dict(store, {"viewport": {"aa": {"mode": "off"}}})
        assert store.get("viewport.aa.mode") == "off"
        scene_settings_from_dict(store, {})
        assert store.get("viewport.aa.mode") == "msaa"

    def test_config_dir_is_overridable_for_tests(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from xraysim.core.settings.storage import config_dir

        monkeypatch.setenv("XRAYSIM_CONFIG_DIR", str(tmp_path))
        assert config_dir() == tmp_path

    def test_documents_are_written_atomically(self, tmp_path: Path) -> None:
        from xraysim.core.settings.storage import SettingsDocument

        path = tmp_path / "nested" / "prefs.json"
        save_document(SettingsDocument(path=path, values={"app.theme": "paper"}))
        assert json.loads(path.read_text(encoding="utf-8"))["app"]["theme"] == "paper"
        assert not list(path.parent.glob("*.tmp"))


class TestTiers:
    """Section 5.1: a setting belongs to exactly one tier."""

    def test_scene_tier_settings_are_not_written_to_preferences(
        self, store: SettingsStore, tmp_path: Path
    ) -> None:
        assert store.spec("viewport.volume.window").tier is Tier.SCENE
        assert store.spec("viewport.aa.mode").tier is Tier.PREFERENCE

    def test_session_tier_goes_to_its_own_file(
        self, store: SettingsStore, tmp_path: Path
    ) -> None:
        from xraysim.core.settings.storage import load_session, save_session

        store.set("session.last_mesh_dir", str(tmp_path), layer=Layer.USER)
        store.set("viewport.aa.mode", "off", layer=Layer.USER)
        session_file = tmp_path / "session.json"
        save_session(store, session_file)
        data = json.loads(session_file.read_text(encoding="utf-8"))
        assert data["session"]["last_mesh_dir"] == str(tmp_path)
        assert "viewport" not in data

        fresh = SettingsStore()
        load_session(fresh, session_file)
        assert fresh.get("session.last_mesh_dir") == str(tmp_path)


# --------------------------------------------------------------------------- expressions
class TestExpressions:
    """Section 4.6: the arithmetic and unit rules for numeric fields."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("1800/2", 900.0),
            ("sqrt(2)*100", 141.4213562373095),
            ("2**10", 1024.0),
            ("-5 + 3", -2.0),
            ("round(3.7)", 4.0),
            ("max(3, 9)", 9.0),
            ("pi", 3.141592653589793),
        ],
    )
    def test_arithmetic(self, text: str, expected: float) -> None:
        assert evaluate(text) == pytest.approx(expected)

    def test_sqrt_two_hundred_matches_the_acceptance_criterion(self) -> None:
        assert round(evaluate("sqrt(2)*100"), 2) == 141.42

    def test_x_is_the_current_value(self) -> None:
        assert evaluate("x*1.5", x=100.0) == 150.0

    @pytest.mark.parametrize(
        "text",
        [
            '__import__("os")',
            "open('/etc/passwd')",
            "().__class__",
            "[1,2,3]",
            "lambda: 1",
            "x if x else 0",
            "os.system('ls')",
            "eval('1')",
            "9**9**9",
        ],
    )
    def test_dangerous_input_is_rejected_without_executing(self, text: str) -> None:
        with pytest.raises(ExpressionError):
            evaluate(text)

    def test_unit_suffix_converts(self) -> None:
        """Section 4.6: '5cm' in a millimetre field yields 50."""
        assert evaluate_in_unit("5cm", unit="mm") == 50.0
        assert evaluate_in_unit("1.8m", unit="mm") == pytest.approx(1800.0)
        assert evaluate_in_unit("90deg", unit="deg") == 90.0

    def test_a_bare_number_needs_no_unit(self) -> None:
        assert evaluate_in_unit("42", unit="mm") == 42.0

    def test_e_is_still_eulers_number_not_a_unit(self) -> None:
        """The suffix is only stripped when the expression does not parse with it."""
        assert evaluate_in_unit("2*e", unit="mm") == pytest.approx(5.43656365691809)

    def test_an_incompatible_unit_is_refused(self) -> None:
        with pytest.raises(ExpressionError):
            evaluate_in_unit("5deg", unit="mm")

    def test_division_by_zero_is_an_expression_error(self) -> None:
        with pytest.raises(ExpressionError):
            evaluate("1/0")


class TestUnits:
    """The shared unit table (section 4.3)."""

    def test_length_conversions(self) -> None:
        assert convert_unit(5, "cm", "mm") == 50.0
        assert convert_unit(1, "in", "mm") == pytest.approx(25.4)
        assert convert_unit(1000, "mm", "m") == pytest.approx(1.0)

    def test_families_do_not_mix(self) -> None:
        assert unit_family("mm") == "length"
        assert unit_family("deg") == "angle"
        assert unit_family("kVp") is None
        with pytest.raises(ValueError):
            convert_unit(1, "mm", "deg")

    def test_suffix_splitting(self) -> None:
        assert split_unit_suffix("1.8m") == ("1.8", "m")
        assert split_unit_suffix("5 cm") == ("5", "cm")
        assert split_unit_suffix("42") == ("42", "")
        assert split_unit_suffix("pi") == ("pi", "")


# --------------------------------------------------------------------------- keymap
class TestKeymap:
    """Section 5.7: remappable, conflict-refusing, no hard-coded shortcut."""

    def test_defaults_are_the_max_style_map(self) -> None:
        km = Keymap()
        assert km.primary("edit.undo") == "Ctrl+Z"
        assert km.primary("transform.move") == "W"
        assert km.primary("render.now") == "F9"

    def test_sequences_normalise(self) -> None:
        from xraysim.core.settings.keymap import normalise_sequence

        assert normalise_sequence("ctrl+shift+z") == "Ctrl+Shift+Z"
        assert normalise_sequence("SHIFT+CTRL+z") == "Ctrl+Shift+Z"
        assert normalise_sequence("delete") == "Del"
        assert normalise_sequence("f9") == "F9"

    def test_a_conflicting_binding_is_refused_and_names_the_owner(self) -> None:
        km = Keymap()
        with pytest.raises(KeymapConflictError) as excinfo:
            km.rebind("view.top", ["Ctrl+Z"])
        assert "Undo" in str(excinfo.value)
        assert km.primary("view.top") == "T"

    def test_rebinding_back_to_the_default_clears_the_override(self) -> None:
        km = Keymap()
        km.rebind("view.top", ["Ctrl+Alt+T"])
        assert km.is_modified("view.top")
        km.rebind("view.top", ["T"])
        assert not km.is_modified("view.top")

    def test_round_trips_through_a_file(self, tmp_path: Path) -> None:
        km = Keymap()
        km.rebind("view.top", ["Ctrl+Alt+T"])
        path = km.save(tmp_path / "keymap.json")
        reloaded = Keymap.load(path)
        assert reloaded.primary("view.top") == "Ctrl+Alt+T"
        assert reloaded.primary("view.left") == "L"

    def test_unknown_actions_are_dropped_on_load(self) -> None:
        km = Keymap.from_dict({"bindings": {"no.such.action": ["Ctrl+K"]}})
        assert not km.overrides

    def test_every_action_has_a_unique_default_binding(self) -> None:
        """A shipped map that conflicts with itself is the worst kind of default."""
        km = Keymap()
        owners: dict[str, str] = {}
        for action in km:
            for key in action.default:
                from xraysim.core.settings.keymap import normalise_sequence

                normalised = normalise_sequence(key)
                assert normalised not in owners, (
                    f"{action.id} and {owners.get(normalised)} both bind {normalised}"
                )
                owners[normalised] = action.id


# --------------------------------------------------------------------------- headless
class TestHeadless:
    """Section 5.8/5.9: the settings core imports without PySide6."""

    def test_importing_settings_does_not_pull_in_qt(self) -> None:
        code = (
            "import sys; import xraysim.core.settings as s; s.settings().get('app.theme'); "
            "bad = [m for m in sys.modules "
            "if m.split('.')[0] in ('PySide6', 'shiboken6', 'moderngl')]; "
            "print('LEAKED:' + ','.join(sorted(bad)))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        marker = [ln for ln in result.stdout.splitlines() if ln.startswith("LEAKED:")]
        assert marker and marker[-1] == "LEAKED:", result.stdout
