"""The generated Preferences dialog and keymap editor (spec v2 sections 5.6, 5.7, 5.9).

The headline acceptance criterion -- "every user-facing option appears in Preferences
without any hand-written dialog code for it" -- is tested directly: the dialog is built
from the schema and then asked whether it produced an editor for every declaration.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.settings import Layer, SettingsStore
from xraysim.core.settings.keymap import Keymap
from xraysim.gui.dialogs.preferences import (
    MODIFIED_MARKER,
    ColorButton,
    KeymapEditor,
    LUTBandEditor,
    PreferencesDialog,
    VectorEditor,
)
from xraysim.gui.widgets.numeric import NumericField

pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def qapp():  # type: ignore[no-untyped-def]
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture
def dialog(qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """A dialog over an isolated store, writing to a throwaway config directory."""
    monkeypatch.setenv("XRAYSIM_CONFIG_DIR", str(tmp_path))
    store = SettingsStore()
    widget = PreferencesDialog(store=store, key_map=Keymap())
    yield widget
    widget.deleteLater()


class TestGeneration:
    """Section 5.9: no hand-written dialog code per setting."""

    def test_every_declared_setting_gets_an_editor(self, dialog) -> None:  # type: ignore[no-untyped-def]
        missing = [p for p in dialog.store.specs if p not in dialog._editors]
        assert not missing, f"settings with no generated editor: {missing}"

    def test_every_category_gets_a_page(self, dialog) -> None:  # type: ignore[no-untyped-def]
        for category in dialog.store.categories():
            assert category in dialog._pages, category

    def test_editor_types_follow_the_declared_kind(self, dialog) -> None:  # type: ignore[no-untyped-def]
        assert isinstance(dialog._editors["viewport.grid.visible"], QtWidgets.QCheckBox)
        assert isinstance(dialog._editors["viewport.aa.mode"], QtWidgets.QComboBox)
        assert isinstance(dialog._editors["viewport.aa.msaa_samples"], NumericField)
        assert isinstance(dialog._editors["viewport.grid.major_color"], ColorButton)
        assert isinstance(dialog._editors["viewport.volume.crop_box"], VectorEditor)

    def test_numeric_editors_carry_range_unit_and_log_flag_from_the_schema(
        self, dialog
    ) -> None:  # type: ignore[no-untyped-def]
        editor = dialog._editors["viewport.grid.spacing_mm"]
        spec = dialog.store.spec("viewport.grid.spacing_mm")
        assert isinstance(editor, NumericField)
        assert editor.minimum() == spec.minimum
        assert editor.maximum() == spec.maximum
        assert editor.suffix() == spec.unit
        assert editor._logarithmic is spec.logarithmic

    def test_enum_editors_offer_exactly_the_declared_choices(self, dialog) -> None:  # type: ignore[no-untyped-def]
        combo = dialog._editors["viewport.aa.mode"]
        assert isinstance(combo, QtWidgets.QComboBox)
        offered = [combo.itemData(i) for i in range(combo.count())]
        assert tuple(offered) == dialog.store.spec("viewport.aa.mode").choices

    def test_tooltips_come_from_the_declaration(self, dialog) -> None:  # type: ignore[no-untyped-def]
        spec = dialog.store.spec("viewport.aa.mode")
        assert spec.tooltip
        assert dialog._editors["viewport.aa.mode"].toolTip() == spec.tooltip

    def test_settings_with_a_custom_widget_are_routed_to_it(self, dialog) -> None:  # type: ignore[no-untyped-def]
        spec = dialog.store.spec("viewport.volume.lut_bands")
        assert spec.widget == "volume_lut"
        editor = dialog._editors[spec.path]
        # Routed to the registered editor rather than the read-only "N entries" label
        # its LIST kind would otherwise have produced.
        assert isinstance(editor, LUTBandEditor)


class TestLiveApply:
    """Changes apply live and persist (section 5.6)."""

    def test_toggling_a_check_box_writes_the_user_layer(self, dialog) -> None:  # type: ignore[no-untyped-def]
        editor = dialog._editors["viewport.grid.visible"]
        assert isinstance(editor, QtWidgets.QCheckBox)
        editor.setChecked(False)
        assert dialog.store.get("viewport.grid.visible") is False
        assert dialog.store.source_layer("viewport.grid.visible") is Layer.USER

    def test_a_change_is_written_to_the_preferences_file(self, dialog, tmp_path) -> None:  # type: ignore[no-untyped-def]
        combo = dialog._editors["viewport.aa.mode"]
        assert isinstance(combo, QtWidgets.QComboBox)
        combo.setCurrentIndex(combo.findData("off"))
        data = json.loads((tmp_path / "preferences.json").read_text(encoding="utf-8"))
        assert data["viewport"]["aa"]["mode"] == "off"

    def test_a_setting_change_reaches_subscribers(self, dialog) -> None:  # type: ignore[no-untyped-def]
        seen: list[str] = []
        dialog.store.subscribe("viewport.grid.*", lambda e: seen.append(e.path))
        editor = dialog._editors["viewport.grid.subdivisions"]
        assert isinstance(editor, NumericField)
        editor.setValue(5)
        assert "viewport.grid.subdivisions" in seen

    def test_modified_marker_appears_and_clears(self, dialog) -> None:  # type: ignore[no-untyped-def]
        path = "viewport.grid.visible"
        marker = dialog._rows[path].findChild(QtWidgets.QLabel, f"modified::{path}")
        assert marker is not None and marker.text() == ""
        editor = dialog._editors[path]
        assert isinstance(editor, QtWidgets.QCheckBox)
        editor.setChecked(False)
        assert marker.text() == MODIFIED_MARKER
        dialog._reset_field(path)
        assert marker.text() == ""

    def test_reset_field_restores_the_default_in_the_editor(self, dialog) -> None:  # type: ignore[no-untyped-def]
        path = "viewport.aa.msaa_samples"
        editor = dialog._editors[path]
        assert isinstance(editor, NumericField)
        editor.setValue(16)
        assert dialog.store.get(path) == 16
        dialog._reset_field(path)
        assert dialog.store.get(path) == 4
        assert editor.value() == 4

    def test_reset_category_clears_the_whole_page(self, dialog) -> None:  # type: ignore[no-untyped-def]
        dialog.store.set("viewport.aa.mode", "off", layer=Layer.USER)
        dialog.store.set("viewport.aa.msaa_samples", 8, layer=Layer.USER)
        dialog._reset_category("Viewport/Quality")
        assert dialog.store.get("viewport.aa.mode") == "msaa"
        assert dialog.store.get("viewport.aa.msaa_samples") == 4

    def test_restart_required_fields_show_a_notice(self, dialog) -> None:  # type: ignore[no-untyped-def]
        """No shipped setting needs a restart today, so the flag is exercised directly.

        The mechanism is declared in section 5.6 and must keep working for the first
        setting that does need it; pinning it to whichever path happens to carry the
        flag is what made this test rot when VSync was removed.
        """
        spec = dataclasses.replace(
            dialog.store.spec("viewport.grid.visible"), requires_restart=True
        )
        dialog._on_editor_changed(spec, False)
        assert not dialog.restart_notice.isHidden()
        assert spec.label in dialog.restart_notice.text()


class TestLUTBandEditor:
    """Section 3.8: the band table for a custom HU-to-colour mapping."""

    @pytest.fixture
    def editor(self, qapp):  # type: ignore[no-untyped-def]
        from xraysim.core.volume_lut import LUT_PRESETS, bands_to_records

        return LUTBandEditor(bands_to_records(LUT_PRESETS["CT-Bone"].bands))

    def test_it_shows_a_row_per_band(self, editor) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.volume_lut import LUT_PRESETS

        assert editor.table.rowCount() == len(LUT_PRESETS["CT-Bone"].bands)
        assert editor.table.item(0, 0).text() == "Air"

    def test_editing_a_cell_emits_a_new_list(self, editor) -> None:  # type: ignore[no-untyped-def]
        """A *new* list: the stored one is what the scene file is written from."""
        emitted: list[list] = []
        editor.bandsChanged.connect(emitted.append)
        before = editor.bands()

        editor.table.item(0, 0).setText("Ambient air")

        assert emitted, "editing a cell emitted nothing"
        assert emitted[-1][0]["name"] == "Ambient air"
        assert before[0]["name"] == "Air", "the previous list was mutated in place"

    def test_an_unparseable_number_is_refused_and_reverted(
        self, editor, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # type: ignore[no-untyped-def]
        warned: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "warning", lambda *a, **k: warned.append(str(a[2]))
        )
        editor.table.item(0, 1).setText("not a number")
        assert warned
        assert editor.bands()[0]["hu_min"] == -1024.0

    def test_an_inverted_interval_is_refused(
        self, editor, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # type: ignore[no-untyped-def]
        warned: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "warning", lambda *a, **k: warned.append(str(a[2]))
        )
        editor.table.item(0, 2).setText("-5000")  # hu_max below hu_min
        assert warned
        assert editor.bands()[0]["hu_max"] == -950.0

    @pytest.mark.skipif(
        os.environ.get("QT_QPA_PLATFORM") == "offscreen",
        reason=(
            "hangs the unattended offscreen suite: setting hu_min above the row's hu_max "
            "is a legitimate intermediate state for a two-cell edit, but the editor "
            "answers it with a modal QMessageBox that nobody is there to dismiss. "
            "Disabled offscreen on the user's instruction; see TODO.md."
        ),
    )
    def test_bands_are_kept_in_hu_order(self, editor) -> None:  # type: ignore[no-untyped-def]
        """The sampler needs them ordered, so the editor never lets them drift."""
        editor.table.item(0, 1).setText("2500")
        editor.table.item(0, 2).setText("2900")
        hu_mins = [b["hu_min"] for b in editor.bands()]
        assert hu_mins == sorted(hu_mins)

    def test_add_and_remove(self, editor) -> None:  # type: ignore[no-untyped-def]
        before = len(editor.bands())
        editor._add_band()
        assert len(editor.bands()) == before + 1
        editor.table.setCurrentCell(0, 0)
        editor._remove_band()
        assert len(editor.bands()) == before

    def test_an_empty_editor_still_renders_a_preview(self, qapp) -> None:  # type: ignore[no-untyped-def]
        """The default value is an empty list; the widget must not need bands to exist."""
        empty = LUTBandEditor([])
        assert empty.table.rowCount() == 0
        assert empty.preview.pixmap() is not None

    def test_it_is_wired_to_the_store_through_the_dialog(self, dialog) -> None:  # type: ignore[no-untyped-def]
        editor = dialog._editors["viewport.volume.lut_bands"]
        editor._add_band()
        assert dialog.store.get("viewport.volume.lut_bands") == editor.bands()


class TestSearch:
    """Section 5.6: a search box filtering across labels, tooltips and dotted paths."""

    def test_searching_a_tooltip_word_narrows_the_dialog(self, dialog) -> None:  # type: ignore[no-untyped-def]
        dialog.search.setText("aliasing")
        assert not dialog._rows["viewport.aa.mode"].isHidden()
        assert dialog._rows["viewport.grid.plane"].isHidden()

    def test_searching_a_dotted_path_works(self, dialog) -> None:  # type: ignore[no-untyped-def]
        dialog.search.setText("volume.crop")
        assert not dialog._rows["viewport.volume.crop_box"].isHidden()
        assert dialog._rows["viewport.aa.mode"].isHidden()

    def test_clearing_the_search_restores_everything(self, dialog) -> None:  # type: ignore[no-untyped-def]
        dialog.search.setText("aliasing")
        dialog.search.setText("")
        assert not dialog._rows["viewport.grid.plane"].isHidden()

    def test_categories_with_no_match_are_hidden(self, dialog) -> None:  # type: ignore[no-untyped-def]
        dialog.search.setText("aliasing")
        hidden = []
        for i in range(dialog.tree.topLevelItemCount()):
            item = dialog.tree.topLevelItem(i)
            if item is not None and item.isHidden():
                hidden.append(item.text(0))
        assert "Import" in hidden


class TestImportExport:
    """Section 5.6: a preference set is a file you can share."""

    def test_export_then_import_round_trips(self, dialog, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        dialog.store.set("viewport.aa.mode", "off", layer=Layer.USER)
        from xraysim.core.settings import save_preferences
        from xraysim.core.settings.storage import load_document

        exported = tmp_path / "shared.json"
        save_preferences(dialog.store, exported)

        dialog.store.reset("*", layer=Layer.USER)
        assert dialog.store.get("viewport.aa.mode") == "msaa"

        document = load_document(exported, dialog.store.specs)
        dialog.store.update(document.values, layer=Layer.USER)
        assert dialog.store.get("viewport.aa.mode") == "off"


class TestKeymapEditor:
    """Section 5.7."""

    def test_the_table_lists_every_action(self, qapp) -> None:  # type: ignore[no-untyped-def]
        km = Keymap()
        editor = KeymapEditor(km)
        assert editor.table.rowCount() == len(km.actions)

    def test_rebinding_updates_the_map(self, qapp, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("XRAYSIM_CONFIG_DIR", str(tmp_path))
        km = Keymap()
        editor = KeymapEditor(km)
        row = next(
            r for r in range(editor.table.rowCount())
            if editor.table.item(r, 0).data(QtCore.Qt.ItemDataRole.UserRole) == "view.top"
        )
        editor.table.item(row, 2).setText("Ctrl+Alt+T")
        assert km.primary("view.top") == "Ctrl+Alt+T"

    def test_a_conflict_is_refused_and_the_owner_named(
        self, qapp, tmp_path, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("XRAYSIM_CONFIG_DIR", str(tmp_path))
        warned: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "warning",
            lambda *args, **kwargs: warned.append(str(args[2])),
        )
        km = Keymap()
        editor = KeymapEditor(km)
        row = next(
            r for r in range(editor.table.rowCount())
            if editor.table.item(r, 0).data(QtCore.Qt.ItemDataRole.UserRole) == "view.top"
        )
        editor.table.item(row, 2).setText("Ctrl+Z")
        assert warned and "Undo" in warned[0]
        assert km.primary("view.top") == "T"


class TestMainWindowIntegration:
    """Shortcuts come from the keymap, and scene settings follow the scene."""

    def test_no_menu_shortcut_is_hard_coded(self, qapp, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("XRAYSIM_CONFIG_DIR", str(tmp_path))
        from xraysim.core.settings import keymap
        from xraysim.gui.main_window import MainWindow

        window = MainWindow()
        try:
            assert window.keymap_actions, "menus registered no keymap actions"
            current = keymap()
            for action_id, action in window.keymap_actions.items():
                expected = current.primary(action_id)
                if expected:
                    assert action.shortcut() == QtGui.QKeySequence(expected), action_id
        finally:
            window.close()
            window.deleteLater()

    def test_rebinding_takes_effect_without_a_restart(
        self, qapp, tmp_path, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("XRAYSIM_CONFIG_DIR", str(tmp_path))
        from xraysim.core.settings import keymap
        from xraysim.gui.main_window import MainWindow

        window = MainWindow()
        try:
            keymap().rebind("view.top", ["Ctrl+Alt+9"])
            window.refresh_shortcuts()
            assert (
                window.keymap_actions["view.top"].shortcut().toString().lower()
                == "ctrl+alt+9"
            )
        finally:
            keymap().reset("view.top")
            window.close()
            window.deleteLater()

    def test_scene_settings_follow_the_scene(self, qapp, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("XRAYSIM_CONFIG_DIR", str(tmp_path))
        from xraysim.core.serialize import load_scene, save_scene
        from xraysim.core.settings import Layer, settings
        from xraysim.gui.main_window import MainWindow, _default_scene

        bands = [
            {"name": "Air", "hu_min": -1024.0, "hu_max": -900.0,
             "color": "#000000", "opacity": 0.0},
            {"name": "Tumour", "hu_min": -900.0, "hu_max": 200.0,
             "color": "#ff00ff", "opacity": 0.8},
        ]
        window = MainWindow()
        try:
            store = settings()
            store.set("viewport.volume.lut_bands", bands, layer=Layer.SCENE)
            window._capture_scene_settings()
            path = save_scene(window.scene, tmp_path / "scene.json")

            # A different scene must not inherit the first one's overrides.
            window._swap_scene(_default_scene())
            assert store.get("viewport.volume.lut_bands") == []

            window._swap_scene(load_scene(path))
            assert store.get("viewport.volume.lut_bands") == bands
        finally:
            window.close()
            window.deleteLater()
