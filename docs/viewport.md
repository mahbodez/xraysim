# The 3D viewport

`xraysim/gui/viewport/` — a `moderngl` context inside a `QOpenGLWidget`.

## Where things live

`GLViewport` is one widget composed from one mixin per concern; each mixin module says in
its docstring that it is only ever mixed in there. Everything below is addressed through
`gl_viewport.py`, which re-exports the names the rest of the application and the tests
import (`SHADING_MODES`, `_NodeState`, `_text_image`, …).

| Module | What is in it |
|---|---|
| `gl_viewport.py` | the widget: signals, construction, settings/camera glue, `initializeGL` / `paintGL` / `resizeGL`, hover |
| `passes.py` | every GL pass — background, grid, meshes, IDs, resolve, outlines, volume slices, gizmo and wire helpers — plus the mesh cache and `_report_fallback` |
| `overlays.py` | the `QPainter` overlays, the no-GL error panel, and `_restore_gl_state` |
| `navigation.py` | mouse, wheel, keyboard, marquee |
| `gizmo_drag.py` | gizmo frames, `_NodeState`, and solving a drag against the press-time state |
| `selection.py` | selection state and the CPU ray picking |
| `drops.py` | material and file drops |
| `camera.py`, `framebuffers.py`, `shaders.py`, `volume_preview.py` | as before |
| `uniforms.py`, `overlay_text.py`, `shading_modes.py` | free helpers, no widget state |

The modules that log do so under their own name: the fallback report now comes from
`xraysim.gui.viewport.passes`, not from `…gl_viewport`.

**The viewport is not a renderer.** It draws rasterized preview shading so you can place
anatomy relative to a source and a detector. The radiograph lives in one place, the X-ray
Render View dock (F9), and it gets there through the physics pipeline described in
[physics.md](physics.md). Nothing in this document affects a rendered image.

That separation is enforced, not just stated:

* An in-viewport "ActiveShade" mode existed and was **removed**. It showed the renderer's
  output through a second, private tone-mapping path that could and did drift out of step
  with the Render View's, so the same render looked like two different images depending on
  which panel you read it in. Two tone paths for one image is not a feature.
* The coloured volume preview carries a persistent corner badge naming the mode and the
  colour table, ending in *not a render*, for as long as it is on screen.
* `xraysim/core/` never imports Qt or moderngl. Validation test V14 is the acceptance
  check, and it runs in a subprocess so nothing the test session already imported can
  contaminate it.

---

## The render path

`paintGL` runs a multi-pass offscreen path and falls back to a single-pass direct one if
anything in it throws. The fallback is worse-looking and never broken; a driver quirk must
degrade the preview, not blank the widget.

**It is also permanent for the session, and therefore loud.** `_report_fallback` logs it
once at `ERROR`, with a traceback and with the state that tells a driver limit apart from
a bug in one of the passes — renderer, target size and samples, render scale, what the
scene holds, and whether the hovered id is still in the ID buffer. It is reported once
rather than per frame because `paintGL` runs at frame rate. Being quiet about it is how
this last went unnoticed: an exception in one pass costs MSAA, the gradient background,
the resolve pass and every outline at once, and that reads as a shading, anti-aliasing or
clipping bug rather than as a pass that threw.

```
  geometry FBO (multisampled)      background, grid, meshes, gadgets, volume slices
        |  resolve
  resolved colour texture  ------> present to Qt's FBO
  depth texture                    (kept for depth compositing)

  ID FBO (single sample, R32F) --> picking, hover, and the outline pass
```

### Framebuffers, and two decisions in them

`xraysim/gui/viewport/framebuffers.py`.

**`QSurfaceFormat.setSamples()` is not used.** It must be set before `QApplication`
exists, it is not per-widget controllable, and it conflicts silently with
render-to-texture. It stays available only as a last-resort fallback. MSAA is a
renderbuffer this module owns, clamped to `GL_MAX_SAMPLES` — degrading is fine, degrading
silently is not, so the effective value is surfaced in Preferences and in
Help ▸ Graphics diagnostics.

**The ID buffer is never multisample-resolved.** Averaging integer IDs produces IDs that
identify nothing, and picking would then select the wrong object along every silhouette.
IDs get their own attachment, rendered once, at one sample per pixel.

It is stored as **`R32F`, not `R32I`**. Clearing and reading an integer attachment goes
through a different GL entry point that several drivers get wrong, and float32 represents
every integer up to 2²⁴ exactly — far more objects than any scene has. The property that
matters, and is preserved, is that this buffer is never resolved.

### Uniforms: never assign one directly

Use `_set(program, name=value)` and `_write(program, name, data)` in `uniforms.py`.

GLSL strips uniforms that no active code path reads, and moderngl then raises `KeyError`
for them, so assigning one directly couples every draw call to the *current* body of the
shader. This is not hypothetical: an unused `u_texel` in the outline shader raised on
every frame, and because `paintGL` falls back rather than crashing, the only symptom was
that selection outlines, hover highlighting **and** MSAA all quietly stopped working at
once.

---

## Shading modes

`SHADING_MODES` in `shading_modes.py` (re-exported from `gl_viewport.py`, which is where
the rest of the application imports it from) is the single source of truth. The toolbar combo, the
command-panel combo and the viewport menu are three views onto `viewport.shading.mode`.
Do not add a parallel attribute — there were three sources of truth for this once, and
whichever the renderer happened to read won, so a mode chosen in Preferences and a mode
chosen on the toolbar could simply disagree.

| Mode | Key | What it is |
|---|---|---|
| Shaded | F3 | Smooth vertex normals, headlight or a camera-relative three-point rig |
| Flat | — | Face normals from screen-space derivatives, so faceting is visible |
| Edged Faces | F4 | Shaded plus a barycentric wireframe |
| Matcap | — | Shading from the view-space normal; reads form well on noisy segmentation meshes |
| Wireframe | F3 toggle | `ctx.wireframe` |

**Wireframes are barycentric.** Each vertex carries a barycentric attribute, so the
fragment knows its distance to the nearest triangle edge and `fwidth` anti-aliases it.
No second draw call, no polygon-offset guesswork, no z-fighting.

**The grid is a shader, not geometry.** Drawn grid lines moiré, alias, and have to pick a
line width they cannot honour in a core profile. The analytic version derives coverage
from the screen-space derivative of the grid coordinate, so it is correctly anti-aliased
at any zoom from a 1 mm cell to a 10 m one, with logarithmic level cross-fading. It also
fades at grazing angles, because a nearly edge-on grid otherwise integrates into a solid
sheet — worse than no grid at all.

FXAA was offered and is gone. It works on luminance edges in the final image, and this
viewport is largely made of thin high-contrast lines — the analytic grid, wireframes,
gizmo axes, beam helpers, selection outlines — which is exactly what it blurs. SSAA is
gone too: it duplicated the interactive-render-scale mechanism in the opposite direction,
for a framebuffer several times the size, to fix geometry edges MSAA already resolves.

---

## Selection, hover and outlines

The outline pass reads the ID buffer with `texelFetch` and marks a pixel as an outline
pixel when its membership of the highlighted set differs from a neighbour's within the
radius. That is exact for arbitrary topology — holes, multiple shells, a genus-1 organ —
which is precisely what a scaled-shell outline cannot do.

With a multi-object selection the set is a **flag texture indexed by ID**, so outlining
fifty objects costs one pass rather than fifty.

**Every id an outline pass names is filtered against `_id_order` first**, in
`_outline_passes`. The ID pass rebuilds that list every frame from what it actually drew,
so an id held anywhere else can already be gone: deleting the object under the cursor
leaves `hovered_id` pointing at it — `_sample_hover` only refreshes on a mouse *move*, and
the cursor does not move when you press Del — and a volume never enters the ID buffer at
all, yet can be hovered from the Scene Explorer. An unfiltered id reaches
`_id_order.index` and raises, which takes the whole viewport into the fallback path above
for the rest of the session.

`viewport.selection.show_occluded_outline` defaults to `dimmed`, not `off`. With nested
anatomy — a nodule inside a lung inside a body mesh — an outline that only appears where
nothing occludes it is invisible exactly when it is most needed.

The outline pass indexes through `v_uv`, not `gl_FragCoord`: it runs at the widget's
resolution while the ID buffer is at render scale × device pixel ratio, and on any HiDPI
display those are simply different rasters.

### Hover

Sampled inside `paintGL` immediately after the ID pass, so it costs no extra pipeline
flush. `viewport.selection.hover_debounce_ms` delays the highlight so that sweeping
across a crowded scene does not strobe.

### Picking

`_pick_hits(pos)` is a CPU ray-AABB test against world bounds, returning
`(ray distance, node id)` nearest-first. Fast, dependency-free, and precise enough for
selection in a preview; the exact per-pixel answer is the ID buffer, which is what hover
reads. Drop placement uses the same query — see [Drops](#drops).

Repeated clicks at the same position **cycle** through everything the ray hit, which is
how you reach a nodule inside a body mesh without hiding the body first.

### Marquee semantics

The selection as it stood *before* the press is kept, and the region result is applied to
that rather than to whatever the press-click left behind — otherwise a Ctrl+drag toggles
the object under the cursor twice.

`Alt + LMB` is deliberately two bindings. Held and dragged it orbits (the alias for
`Alt + MMB`, kept because plenty of laptops and pens have no usable middle button);
clicked without moving more than `CLICK_SLOP_PX` it removes an object from the selection,
which is what it does in 3ds Max. A click and a drag are different gestures, so both can
be honoured — and region *deselect* therefore takes `Ctrl + Alt + LMB`.

---

## Mouse bindings

`MOUSE_BINDINGS` in `main_window.py` is the source of truth; this table is a copy.

| Gesture | Action |
|---|---|
| LMB click | Select (repeat clicks cycle through objects behind) |
| LMB drag | Region select |
| Ctrl + LMB | Click: add / remove one. Drag: add a region |
| Alt + LMB click | Remove from the selection |
| Ctrl + Alt + LMB | Remove a region |
| MMB drag | Pan |
| Alt + MMB / LMB | Orbit |
| Ctrl + Alt + MMB | Zoom |
| Wheel | Zoom (cursor-centred) |
| RMB during a drag | Cancel the transform |

Mouse gestures are **not** in the keymap: they are not key sequences and are not
remappable. Keyboard shortcuts all are — see [settings.md](settings.md#keymap).

---

## Pivots and Reset XForm

`xraysim/core/pivot.py` is Qt-free and holds the algebra; the viewport only drives it.

Move and rotate act on the **pivot frame**, which is the entire point of pivots: rotating
about a pivot placed on the beam isocenter spins anatomy in place instead of sweeping it
across the detector.

**Scale is a half-exception, and this is a decision rather than an oversight.** It holds
the pivot's *position* fixed but scales along the **object's own axes**, never the
pivot's. Scaling along a rotated pivot's axes is the `S · R` ordering that produces shear,
and no TRS decomposition can hold a sheared frame — the transform would be silently
unrepresentable. See `scale_frame` and [limitations.md](limitations.md).

Pivot modes are shown on the persistent corner badge. Anything that changes what a gizmo
drag will *do* has to be visible without looking for it: "Affect Pivot Only" with no badge
is a bug report about objects that will not move.

---

## Volume preview

`xraysim/gui/viewport/volume_preview.py`. Two modes: `bbox` (a wireframe box) and
`slices`.

`slices` draws three orthoslices, coloured through an HU-range-to-tissue-colour lookup
table in the manner of 3D Slicer's volume presets. There is no ray march, no gradient
shading, no lighting and no empty-space skipping. Slices are more informative than a
rendered fog for placing anatomy against a source and a detector, and they cost a fraction
of the effort.

Greyscale window/level is **not** offered alongside the LUT. Two ways to decide what a
voxel looks like means every screenshot needs a caption saying which one produced it.

### How HU-authored colours reach a density-storing scene

A `VolumeNode` stores **density**, not HU: the Hounsfield volume is consumed by the HU map
at import and discarded, because a second full-size copy of a chest CT is hundreds of
megabytes. The LUT is authored in HU, because that is the unit a user thinks in.

The two meet **once**, on the CPU, when the palette is built: a 1024-value density ramp is
inverted through the node's HU map (`HUMap.hu_from_density`), coloured through the LUT, and
uploaded as an `N × 1` RGBA strip. The shader then does one fetch per fragment. Inverting
the curve per *voxel* instead would be a hundred million interpolations per upload.

Consequence worth knowing: where the HU curve is **flat**, the inverse is ambiguous. The
default Schneider map gives everything below −950 HU the density of air, so a preset cannot
distinguish air from very low-density lung. That is a property of what the scene stores,
not of the LUT.

### Textures and budget

The volume goes up as one 3D `R16F` texture, downsampled by an integer stride to fit both
`viewport.volume.preview_resolution_budget_mb` and the driver's `GL_MAX_3D_TEXTURE_SIZE`.
512³ × R16F is 268 MB, which is why there is a budget at all. Turning off
`import.volume_preview_downsample` ignores the budget and honours only the driver limit.

**Box-averaging, not point subsampling**, and the texture carries a mip chain sampled with
`LINEAR_MIPMAP_LINEAR`. This was originally the other way round — `[::step]` with an
unmipmapped `LINEAR` filter — on the reasoning that an average "needs the shape to divide
evenly and costs a full pass over the array, and the difference is invisible in a preview
showing one plane out of five hundred". Evenness is handled by edge-padding to a multiple
of the stride, which keeps the texel count at `ceil(n / step)` so the 0..1 coordinate still
spans the node's bounds; the pass costs a fraction of the import it follows; and the
difference is not invisible. At the stride a chest CT actually gets (2), point subsampling
keeps one voxel in eight, and everything finer than two voxels folds back as speckle.

That speckle is what gets reported as "the viewport preview is aliased" or "MSAA turned
itself off". MSAA is not involved and cannot help: the preview is three textured quads, so
its visible structure is texture, not geometric coverage. Measured on `CTChest.nii.gz`,
switching MSAA from 8× to off changes 104 of the preview's 123,097 pixels. Preview aliasing
has to be fixed where it is introduced — at the stride, and at minification.

The volume texture is keyed by node id and rebuilt only when the data changes. Changing
the preset or editing a band rebuilds the 1024-texel strip and nothing else.

### Texel centres

`VolumeNode.bounds_local` measures from voxel **faces**, so the quads' 0..1 coordinate
spans the bounds; `texture()` maps 0..1 to the texture's outer **edges**, whose texel
centres sit half a texel inside. The slice shader insets the coordinate by half a texel per
axis before fetching. Without it the preview is stretched by half a voxel on each axis and
sits slightly off the bounding box that frames it — the kind of quiet geometric error that
a plausible-looking image will never reveal. The crop-box test deliberately stays in bounds
space, because the crop is authored as a fraction of the volume's extent, not of its grid.

### Drawing order

Slices are semi-transparent, so they are drawn after every opaque object with depth
**testing** on and depth **writing** off. Testing on means a mesh in front of the volume
still occludes it; writing off means the three slices of one volume blend where they cross
instead of one of them winning the whole intersection line.

### Orientation labels

L/R/A/P/S/I on the six faces of the bounding box, drawn with `QPainter` over the GL frame.
Driven by the stored affine, never by an assumption about axis order: a silent LPS/RAS flip
produces a mirror-image radiograph that looks entirely plausible, and that is the classic
medical-imaging bug. Where a node carries no affine — a volume built in code rather than
imported — the identity is used, and the labels then honestly describe the node's own axes.

Text overlays generally use `QPainter`, not GL. A glyph atlas, its cache and its DPI
handling would be several hundred lines to reproduce something Qt already does correctly
at every scale factor, and these overlays are diagnostic rather than part of an image.

**They are rasterized to a `QImage` first, and blitted.** `QPainter.drawText` *on the
viewport* goes through Qt's OpenGL glyph cache, and on at least one driver that cache
returns eroded glyphs — strokes broken into scattered pixels, which at the 8 pt these
overlays use is simply unreadable. It is specifically the glyph path: `drawImage` through
the *same* GL paint engine is pixel-exact, and none of the GL state this module owns
changes the outcome. Forcing the premultiplied blend factor Qt's engine assumes, setting
`GL_UNPACK_ALIGNMENT` to 4, disabling `GL_MULTISAMPLE` and disabling subpixel
anti-aliasing were each measured, and each left the output byte-identical.

So `_text_image` and `_stats_image` draw with the **raster** paint engine and the result is
blitted. This is not a text renderer: Qt still shapes, hints and rasterizes every glyph,
and there is no atlas, no cache and no DPI handling of our own — only the surface the
glyphs land on has changed. Two consequences worth keeping:

* The image is sized from the **advance and line metrics**, never from
  `QFontMetricsF.boundingRect`. An outline bound is allowed to be unavailable, and Qt does
  not report that as an error — it returns `glyph_metrics_t`'s invalid sentinel, an origin
  of (100000, 100000). Used as a blit offset that places the label a hundred thousand
  pixels off screen, so the text is not wrong, it is silently absent. The offscreen Qt
  platform hits exactly this, which is why the test for it runs there.
* Blit destinations are snapped to whole device pixels. Labels anchored to *projected*
  world points have fractional coordinates, and `drawImage` at a fractional offset
  resamples — which would soften the very glyphs this went to the trouble of sharpening.

**A `QPainter` on the viewport costs GL state, and the cost is not paid back.** Qt draws it
with its own OpenGL paint engine, which returns the context with `GL_MULTISAMPLE`,
`GL_BLEND` and `GL_DEPTH_TEST` disabled and the blend source factor switched from
`GL_SRC_ALPHA` to `GL_ONE`, because Qt composites premultiplied alpha. Blending and depth
testing happen to be re-enabled later in the frame by the ID and background passes;
multisampling and the blend factor are not, and moderngl still believes it enabled all of
them, so `ctx.enable` will not reissue the call.

The result was a viewport that lost its anti-aliasing entirely from the frame *after* any
overlay was drawn — with `effective_samples` still reporting `4x`, because the framebuffer
really was still multisampled and the resolve was faithfully averaging four identical
samples — and drew every alpha-blended line at full intensity, which read as the grid
becoming coarse. Because the damage is to context state, turning the overlay off did not
undo it. The volume preview triggered it without anyone touching the statistics overlay:
`show_orientation_labels` fills `_volume_label_points`, and that alone is enough to
construct the painter.

`GLViewport._restore_gl_state` therefore re-asserts all four at the top of every frame,
through raw GL rather than through moderngl. Anything else that paints over the viewport
must not assume the context survives it.

---

## Drops

`dragEnterEvent` / `dragMoveEvent` / `dropEvent` accept two things: a material drag from
the Material Editor, and file URLs.

Volumes are **not** material drop targets. They take their materials from an HU map rather
than from an assignment, so silently reassigning one would be a lie.

A file drop emits `filesDropped(paths, world point)` and the main window does the
importing. The widget owns no scene state — selection, transform drags, deletes, material
drops and file drops are all signals, and the main window turns them into commands
(spec §10.4). One drop is **one undo entry**, however many files it held.

`import.drop_placement` decides where the object lands:

| Value | Where |
|---|---|
| `world_origin` | (0, 0, 0) |
| `cursor_on_grid` | Where the cursor ray crosses the active grid plane |
| `cursor_on_surface` | On whatever is under the cursor, via `_pick_hits` — the same ray query that decides the hover highlight |
| `scene_center` | `Scene.center()` |
| `volume_origin` | The lower corner of the first visible volume |

The object is seated by its **base**, not its centre: everything dropped onto a grid or a
surface is being stood on it, and centring would bury half of it.

`cursor_on_surface` falls back to the grid over empty space. A zero ray distance would
place the object inside the camera, which reads as "the drop did nothing".

Import policy — what a file is, how big it should be, which way up it was authored — lives
in `xraysim/core/import_policy.py`, Qt-free and unit-tested. Two rules from spec §6.6 run
through it: nothing is applied silently (an assumed unit scale, a detected axis convention
and an implausible size are all reported), and a warning is **not** a modal dialog (a drag
of forty files must not become forty clicks).

The axis heuristic reads a bounding box and nothing else. It is *offered*, never applied:
a bounding box cannot tell a Y-up model from a supine patient, and a wrong answer mirrors
anatomy. The conversions are rotations, not axis swaps — a swap mirrors the model, and on
anatomy that turns a left femur into a right one.

---

## Settings and the render loop

The viewport reads a **snapshot** of `viewport.*` as a plain dataclass, not the store, so
the render loop does not do a dictionary lookup per uniform. It is refreshed by a
subscription.

That subscription is created in `__init__`, **not** `initializeGL`. Qt only calls
`initializeGL` when the widget is first *shown*, so hanging it off that left the cached
config stale the moment anything changed a setting before the first paint — and
permanently stale on a machine where GL failed to initialise. The subscription costs
nothing without a context and the repaint it schedules is a no-op.

`import.*` is not in that snapshot, which covers `viewport.*` only. The drop path reads it
from the store directly; a drop happens once, so the lookup costs nothing.

---

## When there is no OpenGL

`initializeGL` captures the failure and `paintGL` paints an explanation with `QPainter` —
which needs no GL context of its own, so it works precisely when nothing else does. Qt
swallows exceptions raised from `initializeGL`, and without this the user gets an empty
panel and a wall of unrelated `libEGL` warnings.

The message says the thing that matters: **the X-ray renderer is unaffected.** It runs on
CUDA or the CPU, not on OpenGL. Rendering, the API and batch generation all work normally;
only the 3D preview is gone.

---

## Testing

Whether a fragment shader produces the right pixel is not something a unit test can answer
honestly, so what is pinned is everything feeding it: quad corners, palette contents, the
badge, the drop point, the undo grouping.

`tests/conftest.py::isolated_settings` is autouse and gives every test a fresh settings
store plus a redirected `XRAYSIM_CONFIG_DIR`. It exists because the viewport *writes*
settings — shading mode, grid visibility, projection — so one test's change leaked into
every later one. It surfaced as a construction-order crash in an unrelated module,
reproducible only in a full run. Do not remove it.
