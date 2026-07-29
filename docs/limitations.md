# Known limitations

This file is mandatory (specification section 15) and is the first thing to read before
using `xraysim` output as research data. Nothing here is a bug report: every item is a
deliberate modelling decision or a documented approximation. The failure mode this
document exists to prevent is the one that matters most for a rendering tool — output
that is **physically wrong but visually plausible**.

---

## 1. Scatter is off by default — the largest remaining domain gap

Only **primary** radiation is simulated unless a scatter model is explicitly enabled.

Consequences:

* Chest radiographs have **unrealistically high contrast**.
* The signal in the lung fields and behind the mediastinum is too low relative to a real
  acquisition.
* Any model trained on default-configuration output will see a contrast distribution no
  clinical system produces.

For scale: the typical clinical **scatter-to-primary ratio for an adult chest without a
grid is roughly 2 to 5**. That is, in a real radiograph most of what reaches the detector
is scattered, not primary. With a 10:1 grid it falls to roughly 0.3–0.6, but it is never
negligible.

`KernelSuperpositionScatter` (section 9.6) is available and off by default. It is a
**convolutional approximation, not a transport calculation**: it reproduces the
low-frequency pedestal and the contrast loss, and it does not reproduce object-dependent
spatial structure. Enabling it narrows the gap; it does not close it.

Every output sidecar records the scatter model in use, including a warning string when it
is `"none"`.

## 2. Physics that is not modelled at all

| Effect | Status | Why it matters |
|---|---|---|
| Rayleigh (coherent) scattering | not modelled | ~5–10% of interactions at diagnostic energies; contributes small-angle scatter |
| Phase contrast / refraction | not modelled | negligible at clinical geometries; requires a coherent source and micron-scale detector pitch |
| Motion blur | not modelled | geometry is static within an exposure |
| Characteristic X-ray escape from the detector | not modelled | affects the very high-exposure tail of the detector response |
| Backscatter from the patient support and cassette | not modelled | contributes a low-frequency pedestal |
| Detector lag and ghosting | not modelled | frame-to-frame effects; irrelevant for single exposures |
| Anode roughening / tube ageing | not modelled | shifts the heel profile over a tube's lifetime |

## 3. Geometry is rigid

Objects can be translated, rotated and scaled. They cannot be **deformed**. There is no
breathing motion, no cardiac motion, no non-rigid registration, and no 4D geometry.

The Modify panel presents a **property stack** (Transform → Material → Priority → Render
Flags → Display Overrides) in the visual idiom of a 3ds Max modifier stack, but it is not
a geometry evaluation graph and no modifier system exists behind it (section 1.1).

## 4. The volume interpolation artefact (section 5.2)

Volume sampling interpolates **density trilinearly** but takes **material by nearest
neighbour**. These two rules deliberately disagree.

The reason: interpolating HU *before* mapping to a material means a sample halfway across
a lung/bone interface passes through soft-tissue HU values, so the renderer invents a
thin soft-tissue shell around every bone that borders lung. Interpolating a material
*index* is meaningless anyway — halfway between index 3 and index 7 is not a material.

The consequence, which remains: at a material boundary the density is smooth while the
material assignment jumps. Across a lung/bone interface the outermost sub-voxel layer is
assigned bone at a density lower than bone's, or lung at a density higher than lung's,
depending on which side of the midpoint the sample falls. The error is confined to one
voxel either side of the interface.

This also means the fixed-step ray march does **not** converge to the exact Siddon result
for a binary-voxelised object: the two integrate different fields, and their difference is
independent of step size. Validation test V4 asserts both facts — first-order convergence
on a uniform field, and a step-independent offset at a hard boundary.

## 5. Focal spot blur is depth-collapsed in the fast mode

The default (`focal_spot_mode="fast"`) convolves the intensity image with the focal-spot
distribution scaled by a **single** effective magnification, derived from the
attenuation-weighted mean depth of intersected geometry.

Real focal-spot blur is depth dependent: a structure near the detector is sharp, one near
the tube is blurred, and one image contains both. The fast mode gives every structure the
blur of the *average* depth.

Use `focal_spot_mode="accurate"` for batch work. It supersamples the spot with N stratified
source positions and costs N × Pass A.

## 6. Cosmetic post-processing is non-physical

The chain in section 9.5 — log transform, Laplacian pyramid enhancement, unsharp masking,
tone curve, window/level — exists to make output *look* like a PACS image. It has no
physical content and it destroys the quantitative relationship between pixel value and
detected quanta.

**If these images train a model, undocumented cosmetic processing is a silent confound.**
Two datasets with identical physics and different tone curves are not the same dataset,
and nothing in the pixels says so. Every parameter is therefore written to the output
sidecar, and the stage is labelled "non-physical / appearance only" in the UI.

For quantitative work use `intensity_raw`, which is the noise-free, unprocessed mean
detector signal.

## 7. Approximations in the source model

* **Heel effect** is a parametric anode self-attenuation model, not a tabulated
  measurement of a specific tube. It is energy dependent (so it hardens the beam toward
  the anode, which a multiplicative intensity ramp would miss), but the effective electron
  penetration depth is solved from a single user-facing number rather than measured.
* **Off-focus radiation** is explicitly phenomenological: a fraction `k_off` of a
  wide-Gaussian-blurred copy of the primary. The real distribution depends on tube
  geometry and is not Gaussian.
* **Collimator penumbra** is a linear ramp, not a physical projection of the blades
  through the focal spot.
* The **spectrum table** is for a tungsten anode at a 12° reference angle. Other anode
  materials are not tabulated; changing `anode_material` affects only the heel model.

## 8. Approximations in the detector model

* The scintillator MTF is a parametric `1/(1+(f/f0)^n)` form unless a measured curve is
  loaded. It is applied as a **separable** filter, which is exact for the pixel aperture
  and standard for the scintillator term.
* Swank noise uses a single factor `A_S`; the true conversion-gain distribution is
  energy dependent.
* K-fluorescence reabsorption within the scintillator is not modelled, so the MTF near
  the CsI K edge is slightly optimistic.
* The anti-scatter grid is a transmission model with a geometric cutoff term. Individual
  strip shadows are only rendered if `moire=True`, and then they alias, exactly as a real
  digital system does.
* Electronic noise is white and Gaussian. Real readout noise has structure (row/column
  banding, fixed-pattern offsets) that is not simulated.

## 9. Numerical and capacity limits

* **`MAX_HITS = 64`** intersections per ray. Beyond this the `overflow` AOV is set, a
  warning is logged, and those pixels are physically wrong. They are **never silently
  truncated**. Raise the constant in `render/kernels_warp.py` and rebuild if a scene
  genuinely needs more.
* **`MAX_OBJECTS = 64`** mesh objects per render.
* Ray parameters are `float32` on the GPU. At source-to-detector distances of ~2000 mm
  the resolution is ~1e-4 mm, which is fine; contrived geometries at 1e6 mm are not.
* The energy grid is **1 keV bins, 1–200 keV**. An absorption edge that falls between two
  bins (iodine K is at 33.17 keV) is placed at the nearest bin boundary in the resampled
  table. The edge-aware interpolator (`exact=True`) resolves edges to their true energy
  where sub-keV placement matters.

## 10. Platform: macOS is not a real-time platform

NVIDIA Warp has **no Metal backend**. On macOS the renderer runs on the **CPU only**,
which is one to two orders of magnitude slower — expect seconds per frame, not 30 fps.

macOS is supported as a *functional* platform: the GUI runs, scenes can be authored,
small renders and overnight batch jobs work. It is **not** supported as an interactive
platform, and no amount of configuration changes that. If real-time on macOS becomes
important, the `Backend` protocol in `render/backend.py` is where a wgpu or Metal
implementation would plug in.

## 9a. The viewport preview is not a render

The 3D viewport draws rasterized preview shading — Shaded, Flat, Edged Faces, Matcap,
Wireframe — plus, for voxel volumes, three orthoslices coloured through a lookup table.
**None of it goes through the physics.** No attenuation, no spectrum, no detector. The
radiograph exists in exactly one place, the X-ray Render View dock. See
[viewport.md](viewport.md).

This is worth stating as a limitation because a coloured, semi-transparent volume slice
looks enough like a medical image to be screenshotted as one. Two guards exist:

* A persistent corner badge names the preview mode and the colour table and ends in
  *not a render*, for as long as any volume is drawn as anything but a bounding box.
* An in-viewport "ActiveShade" mode, which really did show the renderer's output, was
  **removed**. It tone-mapped through a second, private path that could and did drift out
  of step with the Render View's, so the same render looked like two different images
  depending on which panel you read it in. One image, one tone path.

Two further properties of the preview specifically:

* The volume colour table is **not** a transfer function. It has no gradient magnitude, no
  lighting and no opacity correction for step size. It maps an HU range to a tissue
  colour, and nothing about it is physically motivated.
* Because a `VolumeNode` stores density rather than HU, the preview recovers HU by
  inverting the node's HU curve. Where that curve is **flat** the inverse is ambiguous:
  the default Schneider map assigns everything below −950 HU the density of air, so no
  preset can distinguish air from very low-density lung. This affects the preview's
  colours only; the renderer reads density directly and is unaffected.

## 9b. Scale honours a pivot's position, never its orientation

Move and rotate act on the pivot frame. **Scale holds the pivot's position fixed but
scales along the object's own axes.**

This is a decision, made because the alternative is unrepresentable rather than merely
awkward. Scaling along a rotated pivot's axes is the ordering `S · R`, which produces
shear, and no translation-rotation-scale decomposition can hold a sheared frame. Honouring
the pivot's orientation would therefore mean either silently discarding the shear — so the
object ends up somewhere the user did not ask for — or storing a general 3×3 that every
downstream consumer of `Transform` would have to learn to handle.

Spec §7.2 requires this be decided rather than left ambiguous. See `scale_frame` in
`xraysim/core/pivot.py`.

## 10a. The viewport and the renderer are independent

The 3D preview uses OpenGL through `moderngl`. The X-ray renderer uses CUDA (or the CPU)
through Warp and **never** touches OpenGL. A machine with a broken or software-only GL
stack — WSL, a headless node with an X forward, a container — renders radiographs at full
speed and full accuracy while the preview is slow or unavailable.

Under WSLg specifically the viewport falls back to Mesa `llvmpipe` (software), because
neither the d3d12 Gallium driver nor Zink is reachable through XWayland in that
configuration. The preview draws only wireframes and a few shaded meshes, so this is not
a practical limitation.

## 10b. Frozen Windows GUI still needs host CUDA and OpenGL

`python tools/build_gui_exe.py` produces `dist/xraysim-gui/` (PyInstaller onedir). That
bundle ships the Python deps, including Warp and PySide6, but **not** the NVIDIA CUDA
toolkit and **not** a system OpenGL ICD. GPU renders and the 3D viewport therefore have
the same host requirements as the editable install. macOS / Linux freezes are not
provided yet.

The freeze deliberately omits ICU / UCRT stub DLLs (`icuuc.dll`, `icudt*.dll`,
`ucrtbase.dll`, `api-ms-win-*`) so Windows System32 supplies them — shipping conda's
copies shadows those and breaks `import PySide6.QtWidgets`. Use `dist\xraysim-gui\`,
not the intermediate `build\` tree.

## 11. Measured performance against the section 13.1 targets

Measured on an RTX 5070 Laptop GPU (8 GB, sm_120), two mesh objects of ~20k triangles,
CsI detector, full physics unless stated. "Interactive" means the progressive-refinement
configuration of section 7.4 (half resolution per axis, no noise, no MTF, no
post-processing) with Pass A cached, which is how the viewport actually runs.

| Scenario | Target | Measured | Status |
|---|---|---|---|
| Interactive navigation, 512² | ≥ 30 fps | **31.9 fps** (31 ms) | met |
| Idle full render, 1024², full chain | ≤ 300 ms | **360 ms** | ~20% over |
| Batch, 2048², full chain | ≤ 2 s | **2.7 s** | ~36% over |

Where the remaining time goes at 1024²: geometry pass ~0 ms (cached), spectral pass 55 ms,
detector + post-processing **287 ms**. The detector chain is the bottleneck, and it is
still pure NumPy: FFT-based MTF and focal blur, plus the Laplacian pyramid in the cosmetic
chain. Moving those to Warp is the obvious next step and would close both gaps; it was not
done because the spec's own guidance (section 13.2) is not to over-optimise, and because
the interactive target — the one that determines whether the tool feels like a DCC — is met.

Note that the volume-rendering budget in section 13.2 is comfortably met: the geometry
pass costs ~120 ms for 1M rays against two meshes and is not the limiting factor.

## 12. What is *not* approximate

For balance, the following are exact to the stated tolerance and are covered by the
validation suite:

* mass attenuation coefficients and the mixture rule — **< 0.04%** against NIST's own
  independently tabulated compound values (V1)
* monochromatic Beer–Lambert transmission — **~1e-6** relative (V2)
* mesh path length against an analytic sphere — **2.7e-5** RMS relative (V3)
* nested priority resolution — no double counting, exact shell integrals (V10)
* mesh/volume compositing — no double counting (V11)
* half-value layer against an independent implementation — **< 1%** (V6)
* determinism: identical seed produces bit-identical output (V12)
