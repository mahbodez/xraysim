# xraysim

A real-time, physically-grounded X-ray projection engine: a headless Python library for
generating synthetic radiographs, plus a DCC-style (3ds-Max-flavoured) GUI for authoring
and inspecting scenes.

Quantitative for materials and spectra — validated against NIST — and perceptually
convincing for final images.

```python
import xraysim as xs

scene = xs.Scene()
vol = scene.add_volume("chest.nii.gz", hu_map=xs.hu_maps["schneider_default"])
imp = scene.add_mesh("implant.obj", material="Titanium", priority=100)
src = scene.add_source(xs.presets.CHEST_PA.make_source())
det = scene.add_detector(xs.presets.DR_CSI_43x43.make(), pixels=(2048, 2048))
scene.place_source_detector(sid=1800, view="PA", isocenter=vol.center_world)

img = xs.render(scene, aovs=["intensity", "lambda", "object_mask", "depth_first"])
img.save("out/case001.tiff", sidecar=True)
```

---

## This is not a ray tracer

No secondary rays, no reflection, no refraction, no recursion, no Monte Carlo in the core
renderer. At diagnostic energies (20–150 keV) refraction and specular reflection are
physically negligible, and image formation is a **line integral of attenuation** along
straight rays. See [docs/physics.md](docs/physics.md).

Rendering is split into two decoupled passes:

* **Pass A (geometry, expensive, cached)** — per pixel, the mass-thickness vector
  `Λ_m = ∫ ρ χ_m dl` in g/cm².
* **Pass B (spectral, cheap, re-runnable)** — per pixel, the polychromatic sum over the
  source spectrum.

The geometry cost is independent of the number of energy bins, so changing kVp,
filtration, mAs, detector material or a material's elemental composition re-runs only
Pass B. That is what makes real-time polychromatic rendering possible. See
[docs/architecture.md](docs/architecture.md).

## Install

```bash
conda create -n xraysim python=3.11 -y
conda activate xraysim

pip install -e .              # headless library
pip install -e '.[gui]'       # + PySide6 / moderngl / pyqtgraph
pip install -e '.[dev]'       # + pytest / ruff / mypy
```

Check what your installation can actually do:

```bash
xraysim selfcheck
```

```
xraysim 0.1.0
python  3.11.15 on Linux x86_64
NIST tables: OK (Z=1..92, 200 energies)
spectra:     OK (40-150 kVp)
backends:    warp-cuda, warp-cpu, numpy
CUDA:        NVIDIA GeForce RTX 5070 Laptop GPU
```

**macOS:** Warp has no Metal backend, so the renderer runs on the CPU only — seconds per
frame, not 30 fps. macOS is supported as a functional platform (GUI, scene authoring,
small renders, overnight batch), not as a real-time one. `selfcheck` says so on macOS.

## Command line

```bash
xraysim materials                            # list the shipped material library
xraysim materials "ICRU-44 Cortical Bone"    # composition, Zeff, mu(E) table
xraysim materials Water --plot mu.png        # log-log mu/rho and mu

xraysim spectrum --kvp 120 --mas 2 --al 2.5 --cu 0.1
xraysim spectrum --kvp 80 --plot spectrum.png

xraysim render scene.json -o out/render.tiff --aovs intensity lambda
xraysim sweep sweep.json --dry-run
```

`xraysim spectrum` reports the numbers a medical physicist will use to check the tool:

```
120 kVp, 2 mAs, 2.5 mm Al + 0.1 mm Cu
  total fluence      5.2493e+06 photons/mm2 @1000 mm
  air kerma          197.251 uGy
  mean energy        59.86 keV
  HVL1               6.3635 mm Al
  HVL2               8.3705 mm Al
  homogeneity coeff  0.7602
```

## GUI

```bash
xraysim-gui [scene.json]
```

### Windows executable (optional)

Freeze a self-contained onedir build (build-time PyInstaller; not a runtime dependency):

```bash
conda activate xraysim
conda install -c conda-forge pyinstaller   # once
python tools/build_gui_exe.py
```

The result is `dist/xraysim-gui/xraysim-gui.exe`. Launch it the same way as
`xraysim-gui` (optional scene path, `--version`, `--set`, …). GPU X-ray renders still
need a normal host NVIDIA/CUDA install — the freeze does not bundle the CUDA toolkit.
OpenGL for the 3D viewport comes from the system, as with the editable install.

3ds Max navigation and panel scheme: a single 3D viewport with a dockable X-ray render
view. The viewport draws preview shading only and never a radiograph — see
[docs/viewport.md](docs/viewport.md).

| Input | Action |
|---|---|
| MMB drag | Pan |
| Alt + MMB, Alt + LMB | Orbit |
| Ctrl + Alt + MMB/LMB | Zoom |
| Wheel | Zoom (cursor-centred) |
| RMB | Context menu (mode, materials, create, views, isolate, clone, delete) |
| Q / W / E / R | Select / Move / Rotate / Scale |
| X | Toggle the gizmo between world and local axes |
| Del / Ctrl+D / F2 | Delete / clone / rename the selection |
| H / Alt+H | Hide the selection / unhide everything |
| Esc | Cancel a gizmo drag, then clear the selection |
| Z / Ctrl+Shift+Z | Zoom extents (selection / all) |
| S / A / G | Snap / angle snap / grid |
| F3 / F4 | Wireframe / edged faces |
| T / L / F / P | Top / Left / Front / Perspective |
| Ctrl+Z / Ctrl+Y | Undo / Redo |
| F9 | Render now (X-ray Render View dock) |

The gizmo holds a constant pixel size at any zoom and solves each drag against the
cursor's *absolute* position, so the handle you grabbed stays under the pointer instead of
drifting; axis, plane and screen-space handles are all pickable, RMB or Esc cancels a drag
in progress, and one drag becomes one undo step. In the Render View the image is
letterboxed to the detector's physical aspect ratio rather than stretched, and clicks
select through the `object_id` AOV, so you pick the object the ray actually hit.

There is deliberately no in-viewport X-ray mode. One existed and was removed: it
tone-mapped through a second, private path that drifted out of step with the Render
View's, so the same render looked like two different images depending on which panel you
read it in.

Every shortcut comes from `<config>/keymap.json` and is rebindable in
File ▸ Preferences ▸ Keymap; conflicts are refused with the owning action named. Mouse
gestures are not remappable. See [docs/settings.md](docs/settings.md).

Image row 0 is the top of the picture: the detector's local +Y is the panel's *up*
direction, so the row axis runs the other way, and a superior structure images at the top on
every projection. The Transform rollout keeps the Euler angles you typed — a half turn about
Y still reads as a half turn about Y when you come back to the object, rather than as the
equivalent-but-unrecognisable half turns about X and Z that a fresh decomposition can
produce.

Materials drag from the Material Editor list onto an object in either the viewport or the
Scene Explorer; the drop target highlights as you pass over it. Editing a material, moving
an object or dropping a new material re-renders the Render View continuously (at reduced
resolution while you drag, full quality once you let go).

Meshes, CT volumes and scene files can be dragged into the viewport from the file manager.
Where an object lands is `import.drop_placement` — the world origin, the cursor on the
grid, the cursor on the surface under it, the scene centre or the volume origin. One drop
is one undo entry however many files it held. An assumed unit scale, an implausible
imported size and a detected Y-up axis convention are all *reported*, never applied
silently, and the warning is non-modal so a drag of forty files does not become forty
clicks.

CT volumes preview as three orthoslices coloured through an HU-range-to-tissue-colour
table, in the manner of 3D Slicer's volume presets — `CT-Air-Lung`, `CT-Soft-Tissue`,
`CT-Bone`, `CT-All`, or your own bands edited in Preferences and saved with the scene. A
corner badge names the mode and the table for as long as it is on screen, because a
coloured slice is not a radiograph.

The Create tab is generated from the primitive library in
`xraysim/geometry/primitives.py` — box, slab, sphere, ellipsoid, cylinder, tube, cone,
capsule, torus, wedge, pyramid and a parameterised step wedge for beam-hardening work.
Every primitive is watertight and outward-wound, which is what lets the attenuation sweep
take its fast path. Adding an entry to that table adds the shape to the GUI with an
editable parameter rollout and no widget code.

Docks: Scene Explorer, Material Editor (with log-log μ(E) plots and the source spectrum
overlaid), X-ray Render View, Mesh Health, Log.

### If the 3D viewport is blank (Linux / WSL)

`xraysim-gui` configures the graphics stack itself and should just work. If the viewport
still reports that it is unavailable, it says so *in the viewport* along with the fix —
and note that **the X-ray renderer is unaffected**: it runs on CUDA or the CPU, never on
OpenGL, so rendering, the API and batch generation all keep working. `Help > Graphics
diagnostics` shows what each half is running on.

The usual causes, in order:

| Symptom | Cause | Fix |
|---|---|---|
| `libGL.so: cannot open shared object file` | `moderngl` dlopens the unversioned name, which only the dev package ships | handled automatically (falls back to `libGL.so.1`), or `sudo apt install libgl-dev` |
| `glXGetCurrentContext: cannot detect OpenGL context` | Qt is on Wayland/EGL, `moderngl` detects GLX | handled automatically (switches to the `xcb`/XWayland plugin) |
| `Could not load the Qt platform plugin "xcb"` | `libxcb-cursor.so.0` missing | `sudo apt install libxcb-cursor0`, or `conda install -c conda-forge xcb-util-cursor` |
| `libEGL warning: ... ZINK: failed to choose pdev` | noise from Mesa probing a Vulkan driver that is not configured | harmless; ignore |
| mouse pointer invisible over the window | under xcb the *client* draws the pointer, and a conda-installed `libxcb-cursor` searches only `$CONDA_PREFIX/share/icons`, missing the system themes | handled automatically (`XCURSOR_PATH`/`XCURSOR_THEME` are set), or `sudo apt install adwaita-icon-theme` |

Under WSLg the viewport runs on Mesa's `llvmpipe` software rasteriser. That is fine — the
preview draws a handful of shaded meshes — and it does not affect X-ray render speed.

## Batch generation

Deterministic given a seed, resumable, with a manifest CSV and a full JSON sidecar per
sample:

```python
sweep = xs.batch.Sweep(
    scene_template="chest.json",
    n=5000,
    seed=1234,
    randomize={
        "object.patient.rotation.z": xs.rand.Normal(0, 5, unit="deg"),
        "object.patient.rotation.y": xs.rand.Uniform(-8, 8, unit="deg"),
        "source.kvp":                xs.rand.Uniform(100, 130),
        "source.mas":                xs.rand.LogUniform(1.0, 4.0),
        "detector.noise_seed":       xs.rand.Seed(),
    },
    outputs=["intensity_postproc", "intensity_raw", "object_mask", "lambda"],
    out_dir="dataset/",
)
sweep.dry_run(5)                    # validate parameter paths first
sweep.run(workers=1, resume=True)
```

Every sidecar carries the complete resolved parameter set, the library version and the git
commit hash. Rendering the same CT at controlled rotations with per-organ projected masks
gives geometrically exact rotated radiographs rather than approximate 2-D reprojections.

## Data provenance

No attenuation coefficient in this project is invented or recalled from memory.

| Data | Source |
|---|---|
| `data/nist_xcom.npz` | NIST SRD 126 mass attenuation coefficients, Z = 1–92 (public domain) |
| `data/materials_icru.json` | NIST XAAMDI Tables 1–2; tissue compositions are ICRU Report 44 |
| `data/spectra_w.npz` | Generated with SpekPy v2 (MIT), build-time only |

Every table is regenerated by a committed script under `tools/`, and every material
records its own provenance string. See [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

## Validation

The validation suite is a first-class deliverable, not an afterthought.

```bash
pytest -m validation        # physics validation, section 12
pytest                      # everything
```

| # | Test | Acceptance | Measured |
|---|---|---|---|
| V1 | μ/ρ vs NIST for water, bone, air, Ti, I | < 1% | **0.038%** |
| V2 | Monochromatic slab `I/I₀` vs `exp(−μd)` | < 0.1% | **~1e-6** |
| V3 | Analytic sphere path length | RMS < 1e-4 | **2.7e-5** |
| V4 | Siddon vs ray march as `Δl → 0` | ratio ≈ 2 | **2.05, 2.18, 1.92** |
| V5 | Mesh sphere vs voxelised sphere | < 1% mean, < 3% max | **0.31% / 2.5%** |
| V6 | HVL in Al at 80 kVp | within 5% | **0.77%** |
| V7 | Beam hardening monotone in Λ | strictly monotone | pass |
| V8 | Empty scene `1/r²` and `cos³γ` | < 0.5% | pass |
| V9 | SNR ∝ √mAs over two decades | slope 0.5 ± 0.02 | pass |
| V10 | Nested priority shell integrals | < 0.1% | pass |
| V11 | Mesh–volume compositing | < 1% | pass |
| V12 | Same seed → bit-identical | exact | pass |
| V13 | Golden-image regression, 5 scenes | SSIM > 0.999 | pass |
| V14 | `import xraysim` pulls in no Qt | exact | pass |

V1 is non-circular: `xraysim` computes each compound from the *element* tables via the
mixture rule and compares against NIST's separately published *compound* tabulation.
V6 compares our own HVL implementation, using NIST attenuation data, against an
independent implementation using different underlying cross-sections.

## Performance

Measured on an RTX 5070 Laptop GPU, two ~20k-triangle meshes, CsI detector.

| Scenario | Target | Measured |
|---|---|---|
| Interactive 512², progressive config, Pass A cached | ≥ 30 fps | **31.9 fps** |
| Idle full render 1024², full chain | ≤ 300 ms | 360 ms |
| Batch 2048², full chain | ≤ 2 s | 2.7 s |

The two full-chain figures are over budget; the remaining cost is the NumPy detector and
post-processing chain, and [docs/limitations.md](docs/limitations.md) §11 says where it
goes and what would fix it.

## Read this before using the output as data

[**docs/limitations.md**](docs/limitations.md) is mandatory reading. The headline:

**Scatter is off by default.** Without it, chest radiographs have unrealistically high
contrast. The typical clinical scatter-to-primary ratio for an adult chest *without* a
grid is roughly **2 to 5** — most of what reaches a real detector is scattered, not
primary. This is the largest remaining domain gap, and anyone generating synthetic
training data needs to know it.

Also documented there: no Rayleigh scattering, no phase contrast, no motion blur, rigid
geometry only, the deliberate volume-interpolation artefact, the depth-collapsed fast
focal-spot blur, and the fact that cosmetic post-processing is non-physical and would be a
silent confound if it were not recorded in every sidecar.

## Licence

Apache-2.0.
