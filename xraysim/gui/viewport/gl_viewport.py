"""The 3D viewport (specification sections 10.1, 10.2, 10.5).

``moderngl`` inside a ``QOpenGLWidget``. Rasterized preview shading only: Shaded, Flat,
Edged Faces, Matcap and Wireframe. Section 0.4 permits a visible-light shading model here
explicitly, because the viewport preview is *separate* from the X-ray renderer and nothing
in it feeds the physics.

The viewport deliberately does **not** display radiographs. An in-viewport "ActiveShade"
mode existed and was removed: it showed the renderer's output through a second, private
tone-mapping path that could and did drift out of step with the Render View's, so the same
render looked like two different images depending on which panel you read it in. The
Render View dock (F9) is the one place a radiograph is shown.

Navigation follows the 3ds Max scheme of section 10.3, with Alt + LMB accepted as an
alias for Alt + MMB because plenty of laptops and pens have no usable middle button.

The widget owns no scene state: selection, transform drags, deletes and material drops
are all emitted as signals and turned into commands by the main window (section 10.4).

This module holds the widget itself: its signals, its construction, the settings and
camera glue, ``initializeGL`` / ``paintGL`` / ``resizeGL``, and hover. The rest of
``GLViewport`` is composed from mixins, one per concern, each of which documents that it
is only ever mixed in here:

============================ ===================================================
:mod:`.passes`               every GL pass, the fallback path and the mesh cache
:mod:`.overlays`             the ``QPainter`` overlays and the GL state they cost
:mod:`.navigation`           mouse, wheel, keyboard, marquee
:mod:`.gizmo_drag`           gizmo frames and solving a transform drag
:mod:`.selection`            selection state and CPU picking
:mod:`.drops`                material and file drops
============================ ===================================================

Free helpers live beside them in :mod:`.uniforms`, :mod:`.overlay_text` and
:mod:`.shading_modes`. Names other modules and tests import from here -- ``SHADING_MODES``,
``_NodeState``, ``_text_image`` and friends -- are re-exported below, so this module stays
the address of the viewport.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from PySide6 import QtCore, QtWidgets
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import VolumeNode
from xraysim.core.pivot import PivotMode
from xraysim.gui.gizmos.transform_gizmo import TransformGizmo
from xraysim.gui.glsetup import GL_LIBRARY_CANDIDATES
from xraysim.gui.viewport.camera import Camera
from xraysim.gui.viewport.drops import DropsMixin
from xraysim.gui.viewport.framebuffers import ViewportTargets, probe_capabilities
from xraysim.gui.viewport.gizmo_drag import GizmoDragMixin, _NodeState
from xraysim.gui.viewport.navigation import CLICK_SLOP_PX, NavigationMixin
from xraysim.gui.viewport.overlay_text import TEXT_IMAGE_PAD_PX, _stats_image, _text_image
from xraysim.gui.viewport.overlays import OverlayPainterMixin
from xraysim.gui.viewport.passes import RenderPassesMixin
from xraysim.gui.viewport.selection import SelectionMixin
from xraysim.gui.viewport.shaders import (
    BACKGROUND_FRAGMENT,
    FLAT_FRAGMENT,
    FLAT_VERTEX,
    GRID_FRAGMENT,
    GRID_VERTEX,
    ID_FRAGMENT,
    ID_VERTEX,
    MESH_FRAGMENT,
    MESH_VERTEX,
    OUTLINE_FRAGMENT,
    RESOLVE_FRAGMENT,
    SCREEN_VERTEX,
    SLICE_FRAGMENT,
    SLICE_VERTEX,
)
from xraysim.gui.viewport.shading_modes import SHADING_MODES, ShadingMode, shading_family
from xraysim.gui.viewport.volume_preview import VolumePreviewCache

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene

logger = get_logger(__name__)

# Re-exported for the callers and tests that address these through this module.
__all__ = [
    "CLICK_SLOP_PX",
    "NEAR_CLIP_DISTANCE_FRACTION",
    "SHADING_MODES",
    "TEXT_IMAGE_PAD_PX",
    "GLViewport",
    "ShadingMode",
    "_NodeState",
    "_stats_image",
    "_text_image",
    "shading_family",
]

NEAR_CLIP_DISTANCE_FRACTION = 0.01
"""Near plane as a fraction of the orbit distance, when the camera is inside the scene.

``(distance - radius)`` goes negative the moment the scene's bounding sphere is bigger
than the camera is far away -- which is every imported CT, and most imported meshes. The
floor that used to catch that case was ``far * 1e-4``, so the near plane it produced
pinned the far/near ratio at exactly 1e4: the ratio :meth:`GLViewport._update_auto_clip`
exists to keep the depth buffer away from. On ``CTChest.nii.gz`` that was measured at
81 before the import and 10000 after it. A hundredth of the orbit distance keeps the
ratio in the hundreds instead, and is still nearer than anything the user can be looking
at while orbiting from that distance.
"""


class GLViewport(
    RenderPassesMixin,
    OverlayPainterMixin,
    NavigationMixin,
    GizmoDragMixin,
    SelectionMixin,
    DropsMixin,
    QOpenGLWidget,
):
    """The main 3D viewport widget.

    The mixins come first so their overrides of the Qt event handlers win over
    ``QOpenGLWidget``'s, and their ``super()`` calls still reach it.
    """

    selectionChanged = QtCore.Signal(str)
    """The *active* node, or ``""``. Panels that edit one object listen to this."""

    selectionSetChanged = QtCore.Signal(object)
    """The whole selection as a ``list[str]``, active member last (section 2.5)."""

    transformChanging = QtCore.Signal(str)
    """Emitted continuously during a gizmo drag, so the Render View can keep up."""

    transformDragFinished = QtCore.Signal(str, object)
    cameraChanged = QtCore.Signal()
    statusMessage = QtCore.Signal(str)
    contextMenuRequested = QtCore.Signal(object)
    materialDropped = QtCore.Signal(str, str)
    filesDropped = QtCore.Signal(list, object)
    """``(paths, world point)`` for a file drop. The main window does the importing."""

    deleteRequested = QtCore.Signal()
    cloneRequested = QtCore.Signal()
    renameRequested = QtCore.Signal()
    visibilityRequested = QtCore.Signal(bool)
    """``True`` hides the selection, ``False`` unhides everything."""

    hoverChanged = QtCore.Signal(str)
    """The node under the cursor, or ``""``. Drives the Scene Explorer's row highlight."""

    pivotDragFinished = QtCore.Signal(str, object)
    """"Affect Pivot Only" drag: the new pivot frame in world space."""

    objectDragFinished = QtCore.Signal(str, object, object)
    """"Affect Object Only" drag: the new ``(transform, pivot_offset)`` pair."""

    selectionDragFinished = QtCore.Signal(object)
    """A drag that moved more than one node: ``[(node_id, transform, offset), ...]``."""

    def __init__(self, scene: Scene, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.scene = scene
        self.camera = Camera()
        # Ordered, with the *active* node last: the one panels edit, and the one whose
        # frame orients a local-space gizmo. Ordinary single selection is the one-element
        # case of this list, not a separate code path.
        self._selection: list[str] = []
        self.lock_selection = False
        self.snap_enabled = False
        self.angle_snap_enabled = False
        self.snap_step_mm = 10.0
        self.angle_snap_deg = 5.0
        self.pivot_mode: PivotMode = PivotMode.NORMAL
        """Which frame the gizmo edits (spec v2 section 7.3)."""

        self.gizmo = TransformGizmo()
        self._drag_start_frame: Any = None
        self._drag_start_states: dict[str, _NodeState] = {}

        self._ctx: Any = None
        self._prog: Any = None
        self._flat: Any = None
        self._grid_prog: Any = None
        self._id_prog: Any = None
        self._outline_prog: Any = None
        self._resolve_prog: Any = None
        self._background_prog: Any = None
        self._slice_prog: Any = None
        self._volumes = VolumePreviewCache()
        self._mesh_cache: dict[str, Any] = {}
        self._id_cache: dict[str, Any] = {}
        self._grid_vao: Any = None
        self._screen_vao: dict[int, Any] = {}
        self._flag_texture: Any = None
        self.targets = ViewportTargets()
        self.capabilities: Any = None
        self._effective_samples = 1
        self._offscreen_disabled = False
        self._fallback_reported = False
        self._last_render_scale = 1.0
        self._frame_ms = 0.0
        self._pass_ms: dict[str, float] = {}
        self._pivot_labels: list[tuple[NDArray[np.float64], str]] = []
        self._volume_label_points: list[tuple[NDArray[np.float64], str]] = []
        """L/R/A/P/S/I anchors collected during the volume pass, drawn by QPainter."""

        # Hover state (section 2.2): the ID buffer is sampled inside paintGL, right after
        # the ID pass, so hover costs no extra pipeline flush of its own.
        self.hovered_id: str | None = None
        self._hover_request: QtCore.QPointF | None = None
        self._hover_pending: str | None = None
        self._hover_timer = QtCore.QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.timeout.connect(self._commit_hover)
        self._id_order: list[str] = []
        self._navigating_until = QtCore.QElapsedTimer()
        self._navigating_until.start()
        self._unsubscribe: list[Any] = []
        self._gl_error: str | None = None
        self._qt_fbo: Any = None
        self._active_fbo: Any = None
        """Whichever framebuffer the current pass is drawing into.

        moderngl puts ``depth_mask`` on the framebuffer rather than the context, and the
        transparent volume slices need to turn depth *writes* off without turning depth
        *testing* off, so the pass has to know where it is drawing."""
        self.renderer_name: str = ""

        self._last_pos = QtCore.QPointF()
        self._navigation: str | None = None
        self._navigation_origin: QtCore.QPointF | None = None
        self._navigation_click: str | None = None
        self._drop_target_id: str | None = None

        # Marquee (rubber-band) selection. The selection as it stood *before* the press is
        # kept so the region result is applied to that, not to what the press-click left
        # behind -- otherwise a Ctrl+drag toggles the object under the cursor twice.
        self._marquee_origin: QtCore.QPointF | None = None
        self._marquee_active = False
        """Tracked separately from the rubber band's visibility, which is also False
        whenever the parent window is not shown -- true of every headless test."""

        self._marquee_mode = "replace"
        self._marquee_before: list[str] = []
        self._rubber_band = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Shape.Rectangle, self)
        self._pick_cycle_ids: tuple[str, ...] = ()
        self._pick_cycle_index = -1
        self._pick_cycle_pos: QtCore.QPointF | None = None
        self._pick_cycle_shading = self.shading

        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)

        self._projection_combo = QtWidgets.QComboBox(self)
        self._projection_combo.addItem("Perspective", False)
        self._projection_combo.addItem("Orthographic", True)
        self._projection_combo.setFixedWidth(118)
        self._projection_combo.setToolTip("Camera projection (U activates Orthographic)")
        self._projection_combo.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._projection_combo.currentIndexChanged.connect(self._on_projection_combo)
        self._projection_combo.move(8, 8)
        self._projection_combo.raise_()
        self._sync_projection_combo()

        # A child QLabel rather than GL text: it costs nothing, reads at any DPI, and is
        # the difference between a user knowing they are in "Affect Pivot Only" and
        # filing a bug report about objects that will not move (spec v2 section 7.3).
        self._badge = QtWidgets.QLabel(self)
        self._badge.setObjectName("viewportBadge")
        self._badge.setStyleSheet(
            "background: rgba(220, 150, 40, 200); color: #101010; font-weight: bold;"
            "padding: 3px 9px; border-radius: 3px;"
        )
        self._badge.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._badge.hide()

        self._subscribe_to_settings()

    # ------------------------------------------------------------------ modes
    # Shading, grid visibility and X-ray polarity live in the settings store and *only*
    # there. They used to be plain attributes as well, which meant three sources of truth
    # for one piece of state: the toolbar combo wrote the attribute, Preferences wrote the
    # setting, and whichever the renderer happened to read won -- so a mode chosen in
    # Preferences and a mode chosen on the toolbar could simply disagree.
    @property
    def shading_mode(self) -> str:
        """The active ``viewport.shading.mode`` value."""
        return str(self.config.shading.mode)

    @shading_mode.setter
    def shading_mode(self, mode: str) -> None:
        from xraysim.core.settings import settings

        settings().set("viewport.shading.mode", mode)

    @property
    def shading(self) -> ShadingMode:
        """Which render path the current mode takes."""
        return shading_family(self.shading_mode)

    @shading.setter
    def shading(self, family: ShadingMode) -> None:
        # Setting the family keeps the current look where it can: leaving Wireframe
        # should not silently discard a Matcap or Flat choice made earlier.
        if family is shading_family(self.shading_mode):
            return
        self.shading_mode = "wireframe" if family is ShadingMode.WIREFRAME else "shaded"

    @property
    def edged_faces(self) -> bool:
        """True in the Edged Faces mode (F4)."""
        return self.shading_mode == "edged_faces"

    @edged_faces.setter
    def edged_faces(self, on: bool) -> None:
        if on:
            self.shading_mode = "edged_faces"
        elif self.shading_mode == "edged_faces":
            self.shading_mode = "shaded"

    @property
    def show_grid(self) -> bool:
        """Grid visibility (G)."""
        return bool(self.config.grid.visible)

    @show_grid.setter
    def show_grid(self, on: bool) -> None:
        from xraysim.core.settings import settings

        settings().set("viewport.grid.visible", bool(on))

    @property
    def gizmo_mode(self) -> str:
        """Current transform mode as a string (``select`` / ``move`` / ...)."""
        return str(self.gizmo.mode.value)

    @gizmo_mode.setter
    def gizmo_mode(self, mode: str) -> None:
        self.gizmo.set_mode(mode)

    @property
    def gizmo_space(self) -> str:
        """Reference coordinate system for the gizmo: ``world`` or ``local``."""
        return self.gizmo.space

    @gizmo_space.setter
    def gizmo_space(self, space: str) -> None:
        self.gizmo.space = space

    def set_pivot_mode(self, mode: PivotMode) -> None:
        """Switch what the gizmo edits, and say so on screen."""
        self.pivot_mode = mode
        self.refresh_badge()
        self.statusMessage.emit(
            mode.label if mode is not PivotMode.NORMAL else "Transform mode: normal"
        )
        self.update()

    def refresh_badge(self) -> None:
        """Show or hide the persistent corner badge.

        Anything that changes what a gizmo drag will *do* has to be visible without
        looking for it: leaving a mode must be obvious, not discovered.
        """
        parts = [p for p in (self.pivot_mode.label, self._preview_badge_text()) if p]
        if not parts or not self.config.helpers.mode_badge:
            self._badge.hide()
            return
        self._badge.setText("   ".join(parts))
        self._badge.adjustSize()
        self._badge.move(8, self.height() - self._badge.height() - 8)
        self._badge.show()
        self._badge.raise_()

    def _preview_badge_text(self) -> str:
        """The volume-preview badge required by section 3.7.

        A coloured, semi-transparent volume looks enough like an image that somebody will
        eventually screenshot one and call it a radiograph. The badge is the standing
        answer: it names the preview mode and the colour table, and it is on screen the
        whole time the preview is, not just when it is switched on.
        """
        if str(self.config.volume.mode) == "bbox":
            return ""
        if not any(
            isinstance(node, VolumeNode) and node.visible and node.density.size
            for node in self.scene
        ):
            return ""
        preset = str(self.config.volume.lut_preset)
        return f"Volume preview: slices / {preset} -- not a render"

    def set_projection(self, orthographic: bool) -> None:
        """Switch between perspective and orthographic projection without moving the camera."""
        from xraysim.core.settings import settings

        if self.camera.orthographic == orthographic:
            self._sync_projection_combo()
            return
        self.camera.orthographic = bool(orthographic)
        settings().set("viewport.camera.orthographic", bool(orthographic))
        self._sync_projection_combo()
        kind = "Orthographic" if self.camera.orthographic else "Perspective"
        self.statusMessage.emit(f"Projection: {kind}")
        self.cameraChanged.emit()
        self.update()

    def apply_standard_view(self, name: str) -> None:
        """Named camera view (T/L/F/P); syncs the projection combo with Max-style defaults."""
        from xraysim.core.settings import settings

        self.camera.set_standard_view(name)
        # A standard view picks its own projection, and that choice has to reach the
        # setting or the next config reload would undo it.
        settings().set("viewport.camera.orthographic", bool(self.camera.orthographic))
        self._sync_projection_combo()
        self.cameraChanged.emit()
        self.update()

    def _on_projection_combo(self, index: int) -> None:
        """User picked Perspective / Orthographic from the corner control."""
        orthographic = bool(self._projection_combo.itemData(index))
        self.set_projection(orthographic)

    def _sync_projection_combo(self) -> None:
        """Keep the corner combo aligned with ``camera.orthographic``."""
        want = 1 if self.camera.orthographic else 0
        if self._projection_combo.currentIndex() == want:
            return
        self._projection_combo.blockSignals(True)
        self._projection_combo.setCurrentIndex(want)
        self._projection_combo.blockSignals(False)

    # ------------------------------------------------------------------ GL setup
    def _create_context(self) -> Any:
        """Create a moderngl context, naming the GL library explicitly if needed.

        ``moderngl`` dlopens the *unversioned* ``libGL.so``, which only ships with the
        ``-dev`` package; ``libGL.so.1`` is the one that is actually installed almost
        everywhere. Trying the candidates in order turns a hard failure into a non-event
        on a stock system.
        """
        import moderngl

        errors: list[str] = []
        for libgl in (None, *GL_LIBRARY_CANDIDATES):
            try:
                if libgl is None:
                    return moderngl.create_context()
                return moderngl.create_context(libgl=libgl)
            except Exception as exc:
                errors.append(f"{libgl or 'default'}: {exc}")
        raise RuntimeError(" | ".join(errors))

    def initializeGL(self) -> None:
        """Create the moderngl context and compile shaders.

        A failure here must never leave a silently blank widget: Qt swallows exceptions
        raised from ``initializeGL``, and the user is left with an empty panel and a
        wall of unrelated ``libEGL`` warnings. The error is captured and painted instead.
        """
        import moderngl

        try:
            self._ctx = self._create_context()
            self._ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
            self.capabilities = probe_capabilities(self._ctx)
            self._prog = self._ctx.program(vertex_shader=MESH_VERTEX, fragment_shader=MESH_FRAGMENT)
            self._flat = self._ctx.program(vertex_shader=FLAT_VERTEX, fragment_shader=FLAT_FRAGMENT)
            self._grid_prog = self._ctx.program(
                vertex_shader=GRID_VERTEX, fragment_shader=GRID_FRAGMENT
            )
            self._id_prog = self._ctx.program(vertex_shader=ID_VERTEX, fragment_shader=ID_FRAGMENT)
            self._outline_prog = self._ctx.program(
                vertex_shader=SCREEN_VERTEX, fragment_shader=OUTLINE_FRAGMENT
            )
            self._resolve_prog = self._ctx.program(
                vertex_shader=SCREEN_VERTEX, fragment_shader=RESOLVE_FRAGMENT
            )
            self._background_prog = self._ctx.program(
                vertex_shader=SCREEN_VERTEX, fragment_shader=BACKGROUND_FRAGMENT
            )
            self._slice_prog = self._ctx.program(
                vertex_shader=SLICE_VERTEX, fragment_shader=SLICE_FRAGMENT
            )
            self._build_grid()
        except Exception as exc:
            self._ctx = None
            self._gl_error = str(exc)
            logger.error(
                "viewport OpenGL unavailable: %s\n"
                "The X-ray renderer is unaffected -- it runs on CUDA/CPU, not OpenGL. "
                "Only the 3D preview is disabled. See docs/limitations.md.",
                exc,
            )
            self.statusMessage.emit("3D viewport unavailable (see Log)")
            return

        self.renderer_name = str(self._ctx.info.get("GL_RENDERER", "unknown"))
        logger.info(
            "viewport GL: %s | %s", self.renderer_name, self._ctx.info.get("GL_VERSION", "?")
        )

    # ------------------------------------------------------------------ settings
    @property
    def config(self) -> Any:
        """A snapshot of the ``viewport.*`` settings (spec v2 section 1.6).

        Read as a plain dataclass rather than through the store, so the render loop does
        not do a dictionary lookup per uniform. Refreshed by the subscription below.
        """
        if getattr(self, "_config", None) is None:
            self.reload_config()
        return self._config

    def reload_config(self) -> None:
        """Re-read the settings snapshot and push the camera half of it into the camera."""
        from xraysim.core.settings import ViewportSettings, settings

        self._config = settings().snapshot(ViewportSettings, "viewport")
        self._apply_camera_config()

    def _apply_camera_config(self) -> None:
        """Copy ``viewport.camera.*`` onto the camera object.

        The camera is a plain dataclass with no knowledge of settings -- it is the Qt-free
        half of navigation and stays that way -- so somebody has to carry the values
        across, and this is the one place that does.
        """
        camera = self.camera
        config = self._config
        camera.fov_y_deg = float(config.camera.fov_deg)
        if bool(config.camera.orthographic) != camera.orthographic:
            camera.orthographic = bool(config.camera.orthographic)
            # Reachable during __init__, before the corner control exists: the first
            # config read happens while the widget is still being built.
            if getattr(self, "_projection_combo", None) is not None:
                self._sync_projection_combo()
        if not config.camera.auto_clip:
            camera.near = float(config.camera.near_clip)
            camera.far = float(config.camera.far_clip)

    def _update_auto_clip(self) -> None:
        """Derive near/far from the scene each frame, when asked to.

        A fixed 1 mm / 100 m pair is a far/near ratio of 1e5, which collapses a 24-bit
        depth buffer to roughly nothing near the far plane -- objects flicker through each
        other at SID distances. Fitting the planes to what is actually in view keeps the
        ratio in the thousands.

        The near plane is the distance to the front of the scene while the camera is
        outside it, and :data:`NEAR_CLIP_DISTANCE_FRACTION` of the orbit distance once the
        camera is inside it -- see that constant for why the old ``far * 1e-4`` floor
        defeated the purpose of the whole method on any imported volume.
        """
        if not self.config.camera.auto_clip:
            return
        lo, hi = self.scene.bounds(renderable_only=False)
        radius = max(float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) * 0.5, 1.0)
        distance = max(float(self.camera.distance), 1.0)
        self.camera.far = (distance + radius) * 4.0
        self.camera.near = max(
            (distance - radius) * 0.05, distance * NEAR_CLIP_DISTANCE_FRACTION, 0.05
        )

    def _orbit_focus(self, pos: QtCore.QPointF) -> None:
        """Move the orbit target according to ``viewport.camera.focal_point``.

        ``fixed`` leaves the target alone -- the camera keeps orbiting whatever it was
        already orbiting, which is the behaviour you want while framing a shot and the
        wrong one while inspecting anatomy.
        """
        policy = str(self.config.camera.focal_point)
        if policy == "fixed":
            return
        point: NDArray[np.float64] | None = None
        if policy == "selection":
            nodes = self.selected_nodes()
            if nodes:
                bounds = [n.bounds_world() for n in nodes]
                point = (
                    np.min([b[0] for b in bounds], axis=0) + np.max([b[1] for b in bounds], axis=0)
                ) * 0.5
        elif policy == "cursor":
            node = self.scene.get(self._pick_id(pos) or "")
            if node is not None:
                lo, hi = node.bounds_world()
                point = (np.asarray(lo) + np.asarray(hi)) * 0.5
        else:
            point = np.asarray(self.scene.center(), dtype=np.float64)
        # A policy that found nothing -- an empty selection, a click on the background --
        # leaves the target alone rather than snapping to the origin.
        if point is not None:
            self.camera.retarget(point)

    def _subscribe_to_settings(self) -> None:
        """Repaint when any ``viewport.*`` setting changes -- no polling (section 5.5).

        Subscribed from ``__init__`` rather than from ``initializeGL``. Qt only calls
        ``initializeGL`` when the widget is first *shown*, so hanging the subscription off
        it meant the cached config went stale the moment anything changed a setting before
        the first paint -- or at all, on a machine where GL failed to initialise. The
        subscription costs nothing without a context; the repaint it schedules is a no-op.
        """
        from xraysim.core.settings import settings

        def _on_change(_event: Any) -> None:
            self.reload_config()
            self.refresh_badge()
            self.update()

        self._unsubscribe.append(settings().subscribe("viewport.*", _on_change))
        self.reload_config()

    # ------------------------------------------------------------------ painting
    def resizeGL(self, w: int, h: int) -> None:
        """Handle viewport resize.

        Qt recreates its framebuffer object on resize, so the cached handle is dropped
        and re-detected on the next paint.
        """
        self._qt_fbo = None
        if self._ctx is not None:
            ratio = self.devicePixelRatioF()
            self._ctx.viewport = (0, 0, max(int(w * ratio), 1), max(int(h * ratio), 1))
        self.refresh_badge()

    def paintGL(self) -> None:
        """Draw one frame, or the reason there is no frame."""
        if self._ctx is None:
            self._paint_gl_error()
            return
        self._restore_gl_state()

        # A QOpenGLWidget does NOT render into the default framebuffer: Qt gives each
        # widget its own FBO and composites them. moderngl defaults to framebuffer 0, so
        # without this every draw call lands somewhere Qt never shows and the viewport is
        # simply black -- with no error anywhere, because nothing actually failed.
        if self._qt_fbo is None:
            self._qt_fbo = self._ctx.detect_framebuffer(self.defaultFramebufferObject())

        try:
            self._paint_offscreen()
        except Exception:
            # Same philosophy as initializeGL: a driver quirk in the multi-pass path must
            # degrade to a plain viewport, never to a blank widget or a hard crash. The
            # targets are dropped so the fallback is taken from here on rather than
            # rediscovered every frame.
            self._report_fallback("the offscreen pass raised", exc_info=True)
            self.targets.release()
            self._offscreen_disabled = True
            self._paint_direct()

    # ------------------------------------------------------------------ hover
    def _sample_hover(self, size: tuple[int, int], ratio: float, scale: float) -> None:
        """Read the hovered object ID, inside the frame that just produced it.

        Sampling here rather than from ``mouseMoveEvent`` is the whole trick: the ID pass
        has just been submitted, so reading one pixel costs no *additional* pipeline
        flush. A synchronous read on every mouse move would stall the pipeline and drop
        the frame rate hard (section 2.2).
        """
        request = self._hover_request
        self._hover_request = None
        if request is None or not self.config.selection.hover_enabled:
            return
        x = int(request.x() * ratio * scale)
        # The ID framebuffer's origin is bottom-left; the widget's is top-left.
        y = size[1] - 1 - int(request.y() * ratio * scale)
        index = self.targets.read_id(x, y)
        node_id = self._id_order[index] if 0 <= index < len(self._id_order) else None
        if node_id == self.hovered_id:
            self._hover_pending = None
            return
        self._hover_pending = node_id
        if node_id is None:
            # Leaving is immediate; only *entering* is debounced, so a cursor sweep across
            # a crowded scene does not strobe (section 2.2).
            self._commit_hover()
        else:
            self._hover_timer.start(int(self.config.selection.hover_debounce_ms))

    def _commit_hover(self) -> None:
        """Apply the debounced hover change."""
        if self._hover_pending == self.hovered_id:
            return
        self.hovered_id = self._hover_pending
        self.hoverChanged.emit(self.hovered_id or "")
        self.update()

    def set_hovered(self, node_id: str | None) -> None:
        """Highlight a node from outside -- the Scene Explorer's half of section 2.4."""
        if node_id == self.hovered_id:
            return
        self._hover_timer.stop()
        self.hovered_id = node_id or None
        self.update()

    @property
    def gl_available(self) -> bool:
        """True when a GL context was created successfully."""
        return self._ctx is not None
