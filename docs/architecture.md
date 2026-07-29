# Architecture

## The core decision: two decoupled passes

**Pass A — geometry (expensive, cached).** For each detector pixel, compute a
mass-thickness vector `Λ ∈ ℝ^M` (M = number of materials):

```
Λ_m(u,v) = ∫_L ρ(x) · χ_m(x) dl        [g/cm²]
```

**Pass B — spectral (cheap, re-runnable).** For each pixel, integrate over the spectrum:

```
S(u,v) = Σ_E Φ(E,u,v) · A_pix · η_abs(E) · w(E) · exp( − Σ_m (μ/ρ)_m(E) · Λ_m(u,v) )
```

**Why this matters:** the geometry cost is *independent of the number of energy bins*.
Changing kVp, filtration, mAs, detector material or a material's elemental composition
re-runs only Pass B. Changing geometry, pose, material *assignment* or detector placement
invalidates Pass A.

This is the whole reason interactive polychromatic rendering is possible, and it is why
the cache invalidation graph is designed at field granularity rather than object
granularity.

## Invalidation graph (`render/cache.py`)

| Change | Invalidates |
|---|---|
| Object transform, add/remove, mesh edit | Pass A |
| Material *assignment* or priority | Pass A |
| Detector position/orientation/size/pixel count | Pass A |
| Source position | Pass A |
| Material **density** | Pass A (Λ scales with ρ) |
| Material **composition** | Pass B only (μ/ρ changes, Λ does not) |
| kVp, filtration, mAs, spectrum | Pass B |
| Detector material/thickness/response, MTF, grid | Pass B or post |
| Noise seed, post-processing | Post only |

The density/composition split is the row that is easy to get wrong. They arrive as
*separate* `ChangeKind` events precisely so that editing an elemental composition in the
Material Editor does not trigger a geometry re-render. Collapsing them into one "material
changed" signal would silently undo the main benefit of the design, and the only symptom
would be "the material editor feels slow".

Per-pixel *geometry terms* (source distances, obliquity cosines, heel emission angles,
collimator transmission) ride along with the Pass-A cache: they are invalidated by exactly
the same events, and recomputing them on a kVp change would put an O(pixels) cost back
into the pass whose entire point is to avoid it.

## Module layout

```
xraysim/
  core/         units  scene  nodes  transform  commands  serialize  events
                logging_config  pivot  align  expressions  settings/
                volume_lut  import_policy
  materials/    material  database  presets  xcom
  spectra/      tube  filtration  hvl
  geometry/     mesh_io  mesh_repair  mesh_health  volume_io  hu_map
                siddon_reference
  render/       backend  kernels_warp  kernels_cpu  pass_geometry
                pass_spectral  cache  aov  progressive
  source/       source  focal_spot  heel  collimator
  detector/     detector  response  mtf  noise  grid  postproc  scatter
  api/          facade  presets  batch  rand  cli  rest
  gui/          app  main_window  viewport/  panels/  dialogs/  widgets/  theme/
  data/         nist_xcom.npz  spectra_w.npz  materials_icru.json
tools/          build_xcom_tables  build_spectra  build_material_presets
                build_reference_values
tests/          unit/  validation/  golden/
docs/           physics  architecture  viewport  settings  limitations
                DEPENDENCIES
```

Two of those `core/` modules exist there rather than in `gui/` for the same reason: the
decisions they hold are testable without a widget and must stay Qt-free. `volume_lut` is
the HU-to-tissue-colour table the viewport preview samples; `import_policy` decides what a
dropped file is, how big it should be and which way up it was authored. The GL and Qt
halves that consume them live in `gui/viewport/volume_preview.py` and
`gui/dialogs/import_options.py`. See [viewport.md](viewport.md).

### The dependency rule

**The GUI imports the core. The core never imports the GUI.**

Enforced three ways by validation test V14: a subprocess check that `import xraysim` pulls
in no Qt module, a subprocess check that a full headless render does not either, and a
static scan asserting that no file outside `gui/` has an import statement mentioning
PySide6, moderngl or pyqtgraph.

This is not stylistic. It is what lets the library be used in a training pipeline, on a
headless node, or by someone who cannot accept the LGPL.

## Pass A: the geometry pass

### Mesh traversal (`render/kernels_warp.py::mesh_all_hits_kernel`)

Per object, one `wp.Mesh` with its own BVH. Per ray, iterate-and-advance to collect *all*
hits, then sort by distance and sweep the intervals maintaining per-object depth counters.
The winner over each interval is the highest-priority object currently containing it.

Three implementation notes that are not obvious from the code:

* **Rays are transformed into object space, not geometry into world space.** The ray
  parameter `t` is preserved exactly by an affine map, so as long as the *world* direction
  is unit length, every `t` is a distance in world millimetres — even inside a scaled
  object's local frame. This is what lets mesh hits and volume samples share one monotone
  parameterisation, and it means moving an object never rebuilds its BVH.
* **Hit records live in global scratch memory, not registers.** Warp has no dynamic local
  arrays, and a 64-entry per-thread array would destroy occupancy. Rays are therefore
  processed in chunks so the scratch stays bounded (~36 MB at the default chunk size).
* **Entering/exiting is decided from the face normal**, not from Warp's `query.sign`,
  whose value is a winding count rather than a ±1 orientation flag.

`MAX_HITS = 64`. Overflow sets a per-pixel AOV *and* logs a warning. It is never silently
truncated: a truncated ray produces a physically wrong but entirely plausible-looking
pixel, which is the worst possible failure mode for a research tool.

**Robust fallback for non-watertight meshes:** depth counters clamp at zero (unmatched
exits are ignored rather than inverting the inside test for the rest of the ray), and an
interval still open at `t_far` is force-closed.

### Volume march (`volume_march_kernel`)

Fixed step `Δl = 0.5 × min(voxel spacing)` with a per-pixel jittered start offset, which
turns the regular banding of a fixed-step integrator into high-frequency noise the eye
reads as texture rather than structure. Entry/exit by slab-method AABB intersection in
volume-local space.

Density is sampled **trilinearly**, material by **nearest neighbour** — see
`limitations.md` §4 for why these deliberately disagree.

### Mesh–volume compositing

Both the mesh interval list and the volume march are monotonic in `t`, so a moving pointer
walks the (already sorted) hit list in lockstep with the march. Deciding whether a sample
lies inside a higher-priority mesh interval is therefore amortised O(1) per sample. Where
it does, the sample is skipped — the mesh already accounted for that segment.

## Pass B: the spectral pass

Two implementations of the same quantity:

* `spectral_pass_numpy` — the reference. Block-wise BLAS: one `(pixels, materials) @
  (materials, energies)` matmul for the exponent, then moment matrices to get the count,
  first and second moments in a single further matmul rather than three reductions.
* `_spectral_pass_warp` — the default fast path, one GPU thread per pixel. Keeps the
  `(pixels × energies)` intermediates in registers instead of materialising them in host
  memory. At 1024² with ~110 active energy bins that is 115 million values *per temporary*,
  and simply allocating and streaming those is what makes the CPU path bandwidth-bound.

`tests/` pins the two to each other so the fast path cannot drift from the reference.

The energy axis is trimmed to the spectrum's actual support. Above the tube potential the
fluence is exactly zero and filtration wipes out the low-energy tail, so at 120 kVp roughly
half of the 1–200 keV grid carries no photons. Trimming is **exact**, not an approximation:
the discarded bins contribute identically zero.

### Leaving room for differentiability

Pass B is written against an array-namespace shim. Passing `xp=torch` routes to the NumPy
reference path with torch semantics, so gradients with respect to spectrum, filtration,
composition and density work by construction. Gradients with respect to *pose* would need
a differentiable Pass A — a separate future backend, deliberately not attempted, but not
precluded either: `render/backend.py::Backend` is a `Protocol` with a single meaningful
method.

## The command layer (`core/commands.py`)

Every scene mutation is a `Command` with `do()` / `undo()` / `serialize()`. One mechanism
serves three purposes:

* **undo/redo**, via `CommandStack`;
* **the scripting API surface** — which is how the specification's "no scripting console"
  and "the API is all three layers" requirements are reconciled. The console *widget* is
  not built; adding one later is a small dockable REPL because the hard part already
  exists;
* **replayable sessions** — commands serialise, so a session is a script. That gives
  reproducible bug reports and regression tests for free.

The rule that makes it work: **no widget mutates the scene directly, ever.** Interactive
drags coalesce into a single undo entry via `begin_group`/`end_group`; the viewport
restores the original transform on mouse release and hands the final one to the stack.

## Threading

The renderer runs on a worker thread (`render/progressive.py`) and never blocks the Qt
event loop. Warp streams are per-thread, so *all* rendering happens on that one thread.
Results reach the UI through a queued Qt signal; the progressive renderer itself contains
no Qt at all, so it is directly testable headless.

A generation counter makes in-flight full-resolution renders abandon their result when the
user interacts again, rather than overwriting a newer preview.

## Backends

`render/backend.py::Backend` is a `Protocol`. Three implementations:

| Name | Use |
|---|---|
| `warp-cuda` | default when a CUDA device is present |
| `warp-cpu` | Warp's CPU device — the fast CPU path, and the only path on macOS |
| `numpy` | a second, independent implementation of the priority sweep and ray march, in readable Python. Genuinely slow; its job is to disagree with the Warp kernel when one of them is wrong |

The narrow surface is what leaves room for the escape hatches the specification
anticipates — a hand-written OptiX any-hit module, or a CuPy `RawKernel` volume backend
using hardware texture filtering — without designing them in now.
