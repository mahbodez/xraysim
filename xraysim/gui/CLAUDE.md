# gui/ — local rules

Inherits everything in the root `CLAUDE.md`. These are additional and specific.

## Commands

1. **No widget mutates the scene.** Ever. Every mutation is a `Command` passed to
   `CommandStack.execute` (`INV-03`). A signal handler that assigns to a node attribute is a bug even
   if it works.
2. **One continuous interaction, one undo entry** (`INV-04`). Drags, scrubs and slider moves use
   `begin_group()` / `end_group()`. Add or extend the synthetic-event test whenever you add an
   interaction that can be dragged.
3. Commands are serializable. Keep them so — it is what makes sessions replayable and what will make
   a scripting console cheap later.

## Settings

4. **Every user-configurable value lives in the settings schema** (`core/settings`), declared once
   with type, default, range, label, tooltip, category, unit, and its invalidation target. The
   Preferences dialog is *generated* from the schema.
5. Never hand-write a preferences page, never read a config value directly from disk, never cache a
   setting in a widget attribute. Subscribe to the change signal.
6. **Never hard-code a shortcut.** All keybindings come from the keymap in settings.
7. Adding a setting is a user-visible decision: name, default, category and wording all require
   asking (`workflow.md` §3).

## Threading

8. **The main thread never blocks** (`INV-14`). Imports, DICOM parsing, volume uploads and
   full-resolution renders run on workers with progress and cancellation. No GPU calls off the main
   thread — marshal uploads back.
9. Long operations land as a single command when they complete, so one Ctrl+Z undoes the whole thing.

## Viewport

10. **The object-ID buffer is never multisample-resolved** (`INV-10`). Averaged integer IDs identify
    nothing and break picking on every silhouette. Render IDs single-sample, or read sample 0.
11. **No `glLineWidth`.** Core profile does not honour it on most drivers. Lines are screen-space
    expanded quads; the grid is an analytic `fwidth`-based shader.
12. **Volume preview must be depth-composited against meshes.** Clamp `t_far` to the mesh depth
    buffer or the volume paints over the scene.
13. **Opacity correction** for step size is mandatory in any compositing march
    (`α = 1 − (1 − α_ref)^{Δl/Δl_ref}`), or changing quality changes brightness and looks like a bug.
14. **A preview is never mistakable for a render** (`INV-15`): badge it, and carry the mode name into
    exported screenshots.
15. The X-ray display path has its own tone mapping (log / window-level). Do not route it through the
    sRGB path used for shaded geometry.
16. Reuse the existing progressive-refinement and dirty-flag mechanisms. Do not add a parallel
    accumulation buffer, redraw timer, or invalidation system.
17. **A `QPainter` on the viewport clobbers GL state and does not restore it** — multisampling
    and the blend factor stay broken for every later frame, and moderngl will not notice because
    it thinks it already enabled them. `GLViewport._restore_gl_state` re-asserts them each frame;
    if you add another overlay, do not assume the context survived it (`docs/viewport.md`).

## Tests

18. Everything here is testable offscreen: `QT_QPA_PLATFORM=offscreen pytest -m gui`. New
    interactions get a synthetic-event test. New viewport output gets a golden-image test with a
    tolerance, and that tolerance is not to be loosened later (`INV-16`).
19. GUI code without tests rots fastest in this repo. A GUI change with no test needs a stated reason
    in the report.

## Asking

20. Layout, wording, iconography, colour, default values, keybindings and placement are **all**
    user-visible decisions. Propose two or three options with a recommendation and wait
    (`CLAUDE.md` R2). Do not ship your first guess and ask afterwards.
