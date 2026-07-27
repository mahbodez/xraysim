"""Every declared setting either has a consumer or is on the deferred list (section 5).

A setting that appears in Preferences and does nothing is worse than a missing one: the
user changes it, sees no effect, and reasonably concludes the application is broken. The
declaration and the consumer are in different files, nothing links them, and a schema is
exactly the kind of thing that gets extended in anticipation -- so the drift is silent and
one-directional.

This module closes that loop from both ends:

* every path in the schema is either referenced by the code or named in
  :data:`DEFERRED`, with the phase that will wire it;
* every path in :data:`DEFERRED` still exists in the schema, so the list cannot rot into
  a set of excuses for settings nobody declares any more.

Adding a setting without a consumer is therefore a deliberate act that costs one line and
records why.
"""

from __future__ import annotations

import pathlib
import re

from xraysim.core.settings.schema import Preferences
from xraysim.core.settings.spec import field_specs

# Paths whose feature is not built yet. The value is the phase that will wire it, so this
# is a work list rather than a suppression file.
DEFERRED: dict[str, str] = {
    # P6 -- real-time voxel volume preview (spec v2 section 3).
    "viewport.volume.mode": "P6",
    "viewport.volume.quality_interactive": "P6",
    "viewport.volume.quality_idle": "P6",
    "viewport.volume.preview_resolution_budget_mb": "P6",
    "viewport.volume.full_res_on_idle": "P6",
    "viewport.volume.interpolation": "P6",
    "viewport.volume.window": "P6",
    "viewport.volume.level": "P6",
    "viewport.volume.wl_preset": "P6",
    "viewport.volume.tf_preset": "P6",
    "viewport.volume.transfer_function": "P6",
    "viewport.volume.opacity_scale": "P6",
    "viewport.volume.gradient_shading": "P6",
    "viewport.volume.light_direction": "P6",
    "viewport.volume.empty_space_skipping": "P6",
    "viewport.volume.crop_box": "P6",
    "viewport.volume.slice_x_enabled": "P6",
    "viewport.volume.slice_y_enabled": "P6",
    "viewport.volume.slice_z_enabled": "P6",
    "viewport.volume.slice_x_position": "P6",
    "viewport.volume.slice_y_position": "P6",
    "viewport.volume.slice_z_position": "P6",
    "viewport.volume.show_slice_frames": "P6",
    "viewport.volume.show_orientation_labels": "P6",
    "viewport.aa.max_accum_samples": "P6 -- temporal accumulation for the ray-cast modes",
    "viewport.performance.volume_lod": "P6",
    # P7 -- drag-and-drop import (spec v2 section 6).
    "import.drop_placement": "P7",
    "import.ask_every_time": "P7",
    "import.default_scale_to_mm": "P7",
    "import.plausible_min_mm": "P7",
    "import.plausible_max_mm": "P7",
    "import.axis_convention": "P7",
    "import.material_strategy": "P7",
    "import.default_material": "P7",
    "import.run_mesh_repair": "P7",
    "import.hu_map": "P7",
    "import.volume_preview_downsample": "P7",
    "import.default_priority": "P7",
    # Features that do not exist yet at all.
    "viewport.shading.ssao_enabled": "screen-space ambient occlusion pass",
    "viewport.shading.ssao_radius": "screen-space ambient occlusion pass",
    "viewport.shading.ssao_intensity": "screen-space ambient occlusion pass",
    "viewport.selection.frozen_color": "object freeze / reference display",
    "viewport.performance.target_fps": "adaptive quality loop",
    "viewport.performance.vsync": "swap-interval control at startup",
    "app.keymap": "additional shipped keymap presets; only 'max' exists so far",
}

_SCHEMA_MODULES = {"schema.py", "spec.py", "storage.py"}


def source_blob() -> str:
    """Every line of the package that could plausibly consume a setting.

    The schema modules themselves are excluded: a declaration is not a consumer, and
    including them would make every setting trivially "referenced".
    """
    package = pathlib.Path(__file__).resolve().parents[2] / "xraysim"
    return "\n".join(
        path.read_text(encoding="utf-8")
        for path in package.rglob("*.py")
        if not (path.parent.name == "settings" and path.name in _SCHEMA_MODULES)
    )


def is_referenced(path: str, blob: str) -> bool:
    """True when something outside the schema reads this setting.

    Three spellings count, because all three are used and all three are legitimate:
    the full dotted path in a ``store.get`` call, the ``group.leaf`` tail of a snapshot
    attribute access, and the bare leaf as a quoted string for the paths built from a
    variable.
    """
    leaf = path.rsplit(".", 1)[-1]
    group = path.split(".")[-2]
    return any(
        re.search(pattern, blob)
        for pattern in (
            re.escape(path),
            rf"\b{re.escape(group)}\.{re.escape(leaf)}\b",
            rf'"{re.escape(leaf)}"',
        )
    )


class TestEverySettingIsWired:
    def test_no_setting_is_silently_inert(self) -> None:
        blob = source_blob()
        inert = [
            path
            for path in field_specs(Preferences)
            if path not in DEFERRED and not is_referenced(path, blob)
        ]
        assert not inert, (
            "These settings appear in Preferences but nothing reads them. Wire them, or "
            "add them to DEFERRED with the phase that will:\n  " + "\n  ".join(inert)
        )

    def test_the_deferred_list_has_not_rotted(self) -> None:
        """Every deferred path still exists, so the list stays a work list."""
        declared = set(field_specs(Preferences))
        stale = sorted(set(DEFERRED) - declared)
        assert not stale, (
            "DEFERRED names settings that are no longer declared:\n  " + "\n  ".join(stale)
        )

    def test_deferred_entries_explain_themselves(self) -> None:
        blank = sorted(path for path, why in DEFERRED.items() if not why.strip())
        assert not blank, f"DEFERRED entries need a reason: {blank}"

    def test_most_settings_are_actually_wired(self) -> None:
        """A canary: if the deferred list ever grows past the wired one, say so."""
        total = len(field_specs(Preferences))
        assert len(DEFERRED) < total / 2, (
            f"{len(DEFERRED)} of {total} settings are deferred; the schema has run ahead "
            "of the implementation."
        )
