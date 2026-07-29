# todo

Handoff for the next session. Written 2026-07-28.

**Branch:** `spec-v2-viewport-ux` — `dbe2ee2`, pushed to `origin`.
**Suite:** 538 passed, ruff clean. Working tree clean.
**Spec:** `XRAYSIM_SPEC_V2_VIEWPORT_UX.md` — the prescribed phase order is §9. P1–P5 are done.

Run tests with `C:\Users\Mahbod\miniforge3\envs\xraysim\python.exe -m pytest tests/ -q`
(Python is not on PATH; the env interpreter must be named explicitly).

---

## 0. Ground rules that still apply

From spec §0. Violating any of these is grounds for rejecting a change.

1. `core/` stays Qt-free. `import xraysim` must not pull in PySide6 or moderngl —
   `tests/validation/test_reproducibility.py::TestV14NoQtImport` is the acceptance test and
   must keep passing. Settings *schema and store* live in `core/`; only the *dialog* is in
   `gui/`.
2. Every scene mutation goes through `CommandStack.execute`.
3. One continuous interaction = exactly one undo entry. Use `stack.group(label)` — the
   nesting-safe context manager on `CommandStack`, which joins an already-open group rather
   than raising.
4. Nothing touches the physics. Viewport preview shading is decorative and must never be
   confused with a render.
5. No blocking the Qt event loop.

Two conventions added since, worth keeping:

- **Never assign a uniform directly.** Use `_set(program, name=value)` / `_write(program,
  name, data)` in `gl_viewport.py`. GLSL strips uniforms no active code path reads, and
  moderngl then raises `KeyError`. An unused `u_texel` in the outline shader raised on every
  frame and silently disabled outlines, hover *and* MSAA together, because `paintGL` falls
  back rather than crashing.
- **A setting with no consumer fails the build.** `tests/unit/test_settings_wiring.py`
  enforces it; anything not yet wired goes in its `DEFERRED` dict with the reason.

---

## 1. Remove four settings that are not wanted

These are currently in `DEFERRED` in `tests/unit/test_settings_wiring.py` as "wire later".
They are not wanted at all, so delete the declarations instead.

| Path | Where |
|---|---|
| `viewport.performance.target_fps` | `core/settings/schema.py` → `PerformanceSettings` |
| `viewport.performance.vsync` | same |
| `viewport.selection.frozen_color` | `SelectionSettings` |
| `app.keymap` | `AppSettings` |

Steps:

1. Delete the four `setting(...)` declarations.
2. Delete their entries from `DEFERRED`.
3. `app.keymap` has `widget="keymap"`, which is the last non-default custom editor. Check
   `gui/dialogs/preferences.py::CUSTOM_EDITORS` — the **keymap editor itself must stay**
   (spec §5.7, and `TestKeymapEditor` covers it); only the *preset selector* row goes. If
   removing the setting leaves the Keymap page with no way in, keep the page reachable from
   the category tree directly.
4. `tests/unit/test_preferences_dialog.py::test_settings_with_a_custom_widget_are_routed_to_it`
   currently pins `app.keymap`. Re-point it at whatever custom editor remains, or delete it
   if none does.

After this: 120 → 116 declared, 39 → 35 deferred.

---

## 2. P6 — volume preview, minimal LUT design

**This replaces what the schema currently declares.** The existing `VolumePreviewSettings`
was written for a full DVR with a transfer-function editor. That is not wanted.

### What is wanted

A **lookup table from HU range to tissue colour**, in the manner of 3D Slicer's volume
presets — not a physically-motivated transfer function, not gradient shading, not lighting.
The user picks a predefined mapping *or* defines their own, and controls the volume's
opacity.

### Proposed shape (confirm before building)

**Core, Qt-free — new `xraysim/core/volume_lut.py`:**

```python
@dataclass(frozen=True)
class TissueBand:
    name: str          # "Lung", "Fat", "Soft tissue", "Bone", ...
    hu_min: float
    hu_max: float
    color: str         # "#rrggbb"
    opacity: float     # 0..1, multiplied by the global opacity scale

@dataclass(frozen=True)
class VolumeLUT:
    name: str
    bands: tuple[TissueBand, ...]
    def sample(self, hu: NDArray) -> NDArray:      # -> RGBA float32
    def to_texture(self, size: int = 256) -> NDArray  # 1-D RGBA for GL
```

Ship presets roughly matching Slicer's: `CT-Air-Lung`, `CT-Soft-Tissue`, `CT-Bone`,
`CT-All` (air/lung/fat/soft/bone in one), plus `Custom`. Bands are ordered and
non-overlapping; the sampler is a step function, not interpolated between bands — the point
is that "this range is bone" reads unambiguously.

**Settings — replace `VolumePreviewSettings` with roughly:**

| Keep | Add | Delete |
|---|---|---|
| `mode` (see below) | `lut_preset` (enum, presets + `Custom`) | `quality_interactive` |
| `opacity_scale` | `lut_bands` (LIST, `Tier.SCENE`, custom editor) | `quality_idle` |
| `interpolation` | | `full_res_on_idle` |
| `crop_box` | | `gradient_shading` |
| `show_bbox` | | `light_direction` |
| `show_slice_frames` | | `empty_space_skipping` |
| `slice_{x,y,z}_{enabled,position}` | | `window` / `level` / `wl_preset` * |
| `show_orientation_labels` | | `preview_resolution_budget_mb` ** |
| | | `performance.volume_lod` |

\* Window/level is a *greyscale* windowing control and is redundant once colour comes from
the LUT. Confirm — if orthoslices should still be greyscale-windowable rather than
LUT-coloured, keep them.

\*\* Keep only if the downsampled preview texture is still built; see rendering below.

`mode` choices reduce to `("bbox", "slices")`. `mip`/`minip`/`average` are projection modes
that a colour LUT does not serve — decide explicitly whether to keep them as greyscale-only
modes or drop them. Recommendation: **drop them**, leaving `bbox` and `slices`.

### Rendering

Recommended: **`slices` only** — three orthoslices, coloured through the LUT, at the
positions the existing `slice_*_position` settings already declare. This is what spec §9's
own scope note calls "80% of the value for 25% of the effort", it needs no ray march, no
empty-space skipping and no LOD, and it is genuinely the more useful view for placing
anatomy relative to a source and a detector.

If a solid 3D look is wanted later, add a single front-to-back composite ray march using the
same LUT texture. That is an additive change, not a redesign.

Implementation notes:

- Upload the volume as a 3D `R16F` (or `R8` after HU→index mapping) texture; `GLCapabilities`
  already probes `GL_MAX_3D_TEXTURE_SIZE`.
- Upload the LUT as a 1-D (or `N×1` 2-D) RGBA texture, rebuilt only when the mapping changes.
- Composite against `targets.depth_texture` — the depth attachment already exists for this.
- **Corner badge**: spec §3.7 requires a persistent badge whenever the preview is not
  `bbox`, so nobody mistakes it for a render. `refresh_badge()` and
  `_preview_badge_text()` in `gl_viewport.py` are already stubbed for exactly this.

### UI

A LUT editor is needed for `Custom`: a table of bands (name, HU min, HU max, colour,
opacity) with add/remove/reorder. Register it in
`gui/dialogs/preferences.py::CUSTOM_EDITORS` under `widget="volume_lut"`. Editing a band
must go through the settings store, not mutate in place.

### Acceptance

- A CT volume renders coloured orthoslices; switching preset changes the colours without a
  reload.
- `opacity_scale` visibly changes the volume and nothing else.
- A custom mapping round-trips through the scene file (`Tier.SCENE`) and through
  export/import of preferences.
- The badge appears whenever `mode != "bbox"` and names the mode.
- `import xraysim` still does not import Qt or moderngl (V14).

---

## 3. P7 — drag-and-drop import (spec §6)

12 settings deferred, all under `import.*`. None are wired.

Today `gl_viewport.py` accepts drops of `MATERIAL_MIME_TYPE` only
(`dragEnterEvent`/`dragMoveEvent`/`dropEvent`, ~line 2182). Extend to file URLs.

- `drop_placement` — `world_origin` / `cursor_on_grid` / `cursor_on_surface` /
  `scene_center` / `volume_origin`. `cursor_on_surface` should reuse the same ray query as
  hover picking (`_pick_ids`), not a second implementation.
- `ask_every_time` — show an import dialog, or import silently with these defaults.
- `default_scale_to_mm`, `plausible_min_mm`, `plausible_max_mm` — OBJ/STL/PLY carry no
  units. Apply the assumed scale, then check the bounding-box diagonal and raise a
  **non-modal** warning if it falls outside the plausible range. Non-modal is specified.
- `axis_convention` — detect heuristically and *offer*; never apply silently.
- `material_strategy`, `default_material`, `hu_map`, `default_priority`, `run_mesh_repair`,
  `volume_preview_downsample`.

Existing loaders to reuse: `geometry/mesh_io.py::load_mesh_file` + `MeshImportOptions`,
`Scene.add_volume`. Import must be one undo entry per drop
(`main_window.import_mesh` already groups; match it).

Session directories (`session.last_mesh_dir` etc.) are already wired via
`MainWindow._remembered_dir` / `_remember_dir` — reuse those.

---

## 4. Documentation

- **`docs/settings.md` is stale.** It documents `viewport.aa.mode=fxaa` and
  `viewport.aa.render_scale` (lines ~77 and ~95), both removed. It also predates the wiring
  of the camera, helper, gizmo, app and session settings. Rewrite the examples and add the
  now-wired paths.
- **`docs/viewport.md` does not exist.** Should cover: the offscreen render path and why the
  ID buffer is `R32F` and never multisampled; the shading modes; selection and hover;
  marquee semantics; the mouse binding table (`MOUSE_BINDINGS` in `main_window.py` is the
  source of truth); pivots and Reset XForm.
- **`docs/limitations.md`** needs: the §7.2 scale/pivot decision (scale honours the pivot's
  *position*, never its orientation, because scaling along a rotated pivot's axes produces
  unrepresentable shear); "the viewport preview is not a render"; and the removal of
  ActiveShade with the reason (two tone paths for one image).

---

## 5. Final regression pass

- Full V1–V14 validation run: `pytest tests/validation/ -q`.
- Golden-image check — `tests/validation/test_reproducibility.py` covers V13; confirm the
  goldens still match after the viewport changes (they should; nothing touched the renderer).
- Re-run the whole suite on a machine with a different GPU if one is available. The viewport
  falls back to `_paint_direct()` when the offscreen path throws, and that fallback has only
  ever been exercised deliberately, not by a real driver.

---

## Known-good state / gotchas

- `tests/conftest.py::isolated_settings` is autouse and gives every test a fresh settings
  store plus a redirected `XRAYSIM_CONFIG_DIR`. It exists because the viewport *writes*
  settings (shading mode, grid visibility, projection), so one test's change leaked into
  every later test — it surfaced as a construction-order crash in an unrelated module,
  reproducible only in a full run. Do not remove it.
- The viewport subscribes to settings in `__init__`, **not** `initializeGL`. Qt only calls
  `initializeGL` on first show, so subscribing there left the cached config stale before the
  first paint and permanently stale where GL failed.
- `SHADING_MODES` in `gl_viewport.py` is the single source of truth for shading; the toolbar
  combo, the command-panel combo and the viewport menu are all views onto
  `viewport.shading.mode`. Do not add a parallel attribute.
- PowerShell `Get-Content -Raw` + `Set-Content` corrupts non-ASCII on this machine (Windows
  PowerShell 5.1 reads as ANSI). Use the Edit tool or a Python script for any file
  containing non-ASCII.
