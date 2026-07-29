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
"""

from __future__ import annotations

import enum
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import DetectorNode, MeshNode, Node, SourceNode, VolumeNode
from xraysim.core.pivot import (
    PivotMode,
    apply_world_delta,
    pivot_world,
    rigid_part,
    scale_about_pivot,
    scale_frame,
    selection_frame,
    world_delta,
)
from xraysim.gui import MATERIAL_MIME_TYPE
from xraysim.gui.gizmos.transform_gizmo import TransformGizmo
from xraysim.gui.glsetup import GL_LIBRARY_CANDIDATES
from xraysim.gui.viewport.camera import Camera
from xraysim.gui.viewport.framebuffers import ViewportTargets, probe_capabilities
from xraysim.gui.viewport.shaders import (
    BACKGROUND_FRAGMENT,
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
from xraysim.gui.viewport.volume_preview import (
    VolumePreviewCache,
    crop_bounds,
    hu_map_for,
    orientation_labels,
    slice_quads,
)

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene

logger = get_logger(__name__)

FLAT_VERTEX = """
#version 330
uniform mat4 u_mvp;
in vec3 in_position;
in vec3 in_color;
out vec3 v_color;
void main() {
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

FLAT_FRAGMENT = """
#version 330
uniform float u_alpha;
in vec3 v_color;
out vec4 f_color;
void main() { f_color = vec4(v_color, u_alpha); }
"""

GIZMO_OVERLAY_ALPHA = 0.30

QT_CLOBBERED_GL_FLAGS = (0x809D, 0x0BE2, 0x0B71)
"""``GL_MULTISAMPLE``, ``GL_BLEND``, ``GL_DEPTH_TEST`` -- raw GL enums.

Raw enums rather than the ``moderngl`` constants because these have to be re-enabled
behind moderngl's back: it believes it already enabled them, so ``ctx.enable`` would skip
the call that matters. See :meth:`GLViewport._restore_gl_state`.
"""

GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
"""The straight-alpha blend factors every shader here is written against.

Qt's paint engine swaps the source factor to ``GL_ONE`` because it composites
*premultiplied* alpha, and leaves it that way. See :meth:`GLViewport._restore_gl_state`.
"""

GL_TEXTURE0 = 0x84C0
"""The texture unit Qt's paint engine samples. See :meth:`GLViewport._select_texture_unit_0`."""

TEXT_IMAGE_PAD_PX = 1.0
"""Logical-pixel guard band around a rasterized text run.

The image is sized from the advance width and the line height, both of which bound the
*layout* rather than the ink: anti-aliasing spreads coverage about a pixel further, and a
negative left bearing puts part of a glyph left of the baseline origin. One pixel on each
side keeps both inside the image instead of clipped against its edge.
"""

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

CLICK_SLOP_PX = 4.0
"""How far the cursor may travel and still count as a click rather than a drag.

Alt + LMB is both "orbit" (the alias for Alt + MMB, kept because plenty of laptops and
pens have no usable middle button) and "remove from selection" (the 3ds Max binding). The
two coexist because a *click* and a *drag* are different gestures: below this threshold
the press was a click and the few pixels of orbit it caused are imperceptible.
"""


def _set(program: Any, **uniforms: Any) -> None:
    """Assign uniforms, ignoring any the compiler stripped.

    GLSL removes uniforms that no active code path reads, and moderngl then raises
    ``KeyError`` for them. Assigning one directly therefore couples every draw call to the
    *current* body of the shader: adding an ``if`` that stops reading a uniform breaks the
    Python side, at run time, in a way no test of the shader itself would catch.

    This is not hypothetical -- an unused ``u_texel`` in the outline shader raised on every
    frame, and because ``paintGL`` falls back rather than crashing, the only symptom was
    that selection outlines, hover highlighting and MSAA all quietly stopped working.
    """
    members = program._members
    for name, value in uniforms.items():
        member = members.get(f"u_{name}")
        if member is not None:
            member.value = value


def _write(program: Any, name: str, data: Any) -> None:
    """``write`` a matrix uniform, ignoring one the compiler stripped."""
    member = program._members.get(f"u_{name}")
    if member is not None:
        member.write(data)


def _rgb(color: str) -> tuple[float, float, float]:
    """``#rrggbb`` to a linear-ish 0..1 triple for a shader uniform."""
    text = color.lstrip("#")
    return tuple(int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _blank_overlay_image(width: float, height: float, ratio: float) -> QtGui.QImage:
    """A transparent premultiplied image of ``width`` x ``height`` *logical* pixels.

    Sized in device pixels and tagged with the ratio, so a painter on it takes logical
    coordinates and ``drawImage`` places it at logical size -- the overlay is authored once
    and is correct on a HiDPI display without a second code path.
    """
    image = QtGui.QImage(
        max(int(width * ratio + 0.5), 1),
        max(int(height * ratio + 0.5), 1),
        QtGui.QImage.Format.Format_ARGB32_Premultiplied,
    )
    image.setDevicePixelRatio(ratio)
    image.fill(QtCore.Qt.GlobalColor.transparent)
    return image


def _text_image(
    text: str, font: QtGui.QFont, color: QtGui.QColor, ratio: float
) -> tuple[QtGui.QImage, QtCore.QPointF]:
    """Rasterize one run of text, with the offset from its baseline origin to the image.

    Returns ``(image, offset)`` for ``painter.drawImage(baseline + offset, image)``, so the
    caller keeps passing the same baseline point it passed to ``drawText``.

    Why this exists: ``QPainter.drawText`` **on the viewport** goes through Qt's OpenGL
    glyph cache, and on this context that cache returns eroded glyphs -- strokes broken
    into speckle, unreadable at the sizes these overlays use. Measured against a raster
    rendering of the identical string, font, size and colour, the difference is entirely in
    the glyph path: ``drawImage`` through the *same* GL paint engine is pixel-exact. So the
    text is rasterized here by the raster engine and blitted as an image.

    This is not a text renderer. There is no glyph atlas, no cache and no DPI handling of
    our own -- Qt still shapes, hints and rasterizes every glyph. Only the surface it
    rasterizes onto has changed.
    """
    metrics = QtGui.QFontMetricsF(font)
    # Sized from the advance and the line metrics rather than from ``boundingRect``.
    # ``boundingRect`` is a glyph-outline bound, and when the font engine cannot supply one
    # it does not fail -- it returns ``glyph_metrics_t``'s invalid sentinel, an origin of
    # (100000, 100000). Used as a blit offset that puts the label a hundred thousand pixels
    # off screen, so the text does not look wrong, it silently is not there. The offscreen
    # Qt platform hits exactly that. Advance, ascent and descent are always well defined.
    baseline = QtCore.QPointF(TEXT_IMAGE_PAD_PX, TEXT_IMAGE_PAD_PX + metrics.ascent())
    image = _blank_overlay_image(
        metrics.horizontalAdvance(text) + 2.0 * TEXT_IMAGE_PAD_PX,
        metrics.height() + 2.0 * TEXT_IMAGE_PAD_PX,
        ratio,
    )
    painter = QtGui.QPainter(image)
    try:
        painter.setFont(font)
        painter.setPen(color)
        painter.drawText(baseline, text)
    finally:
        painter.end()
    return image, QtCore.QPointF(-baseline.x(), -baseline.y())


def _stats_image(lines: list[str], font: QtGui.QFont, ratio: float) -> QtGui.QImage:
    """Rasterize the whole statistics box -- backing panel and every line -- as one image.

    One image rather than one per line, because the panel and the text share a single
    ``drawImage``; and rasterized rather than drawn on the viewport for the reason in
    :func:`_text_image`. The geometry is unchanged from when this was a ``fillRect`` plus a
    ``drawText`` per line, so the box looks exactly as it always did.
    """
    metrics = QtGui.QFontMetricsF(font)
    width = max(metrics.horizontalAdvance(line) for line in lines) + 16
    height = metrics.height() * len(lines) + 12
    image = _blank_overlay_image(width, height, ratio)
    painter = QtGui.QPainter(image)
    try:
        painter.fillRect(QtCore.QRectF(0.0, 0.0, width, height), QtGui.QColor(16, 18, 20, 190))
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#c9d3de"))
        for index, line in enumerate(lines):
            painter.drawText(
                QtCore.QPointF(8.0, 8.0 + metrics.ascent() + index * metrics.height()), line
            )
    finally:
        painter.end()
    return image


class _NodeState:
    """The two transforms the pivot algebra needs, without a live node.

    A drag is solved against the state at *press* time, not against whatever the previous
    move event happened to leave behind; accumulating deltas frame by frame drifts, and
    the drift shows up as an object that does not come back when the drag is cancelled.
    """

    __slots__ = ("pivot_offset", "transform")

    def __init__(self, transform: Any, pivot_offset: Any) -> None:
        self.transform = transform
        self.pivot_offset = pivot_offset


class ShadingMode(enum.Enum):
    """The viewport shading *families* (section 10.2).

    A coarser grouping than ``viewport.shading.mode``, which names five looks. What
    distinguishes the two families is the render path taken, not the appearance: filled
    triangles or lines. Everything that has to branch on the path branches on this.
    """

    SHADED = "Shaded"
    WIREFRAME = "Wireframe"


SHADING_MODES: tuple[tuple[str, str], ...] = (
    ("shaded", "Shaded"),
    ("flat", "Flat"),
    ("edged_faces", "Edged Faces"),
    ("matcap", "Matcap"),
    ("wireframe", "Wireframe"),
)
"""``viewport.shading.mode`` values and their menu labels, in display order."""

_MODE_FAMILY = {"wireframe": ShadingMode.WIREFRAME}


def shading_family(mode: str) -> ShadingMode:
    """Which render path a ``viewport.shading.mode`` value takes."""
    return _MODE_FAMILY.get(mode, ShadingMode.SHADED)


class GLViewport(QOpenGLWidget):
    """The main 3D viewport widget."""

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

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Run the GL frame, then draw the text overlays on top with QPainter.

        Text is the one thing not worth doing in GL here. A glyph atlas, its cache and its
        DPI handling would be several hundred lines to reproduce something Qt already does
        correctly at every scale factor; and these overlays are diagnostic, not part of the
        rendered image.
        """
        super().paintEvent(event)
        if self._ctx is None:
            return
        try:
            self._paint_text_overlays()
        except Exception as exc:  # pragma: no cover - platform dependent
            logger.debug("text overlay skipped: %s", exc)

    def _paint_text_overlays(self) -> None:
        """Pivot labels, volume orientation letters and the statistics overlay (§1.5, §3.8)."""
        helpers = self.config.helpers
        labels = self._pivot_labels if helpers.pivot_labels else []
        orientation = self._volume_label_points
        stats = self._stats_lines() if helpers.stats_overlay else []
        if not labels and not orientation and not stats:
            return

        ratio = self.devicePixelRatioF()
        font = self.font()
        font.setPointSizeF(max(font.pointSizeF() - 1.0, 7.0))

        self._select_texture_unit_0()
        painter = QtGui.QPainter(self)
        try:
            if labels or orientation:
                aspect = self.width() / max(self.height(), 1)
                vp = self.camera.view_projection(aspect)
                for position, name in labels:
                    point = self._project_to_widget(position, vp)
                    if point is not None:
                        self._blit_text(
                            painter, point + QtCore.QPointF(6.0, -6.0), name, font, "#e8d9a8", ratio
                        )

                # L/R/A/P/S/I, bold and in their own colour: mistaking one of these for a
                # pivot name is how a mirrored volume gets accepted as correct.
                if orientation:
                    bold = QtGui.QFont(font)
                    bold.setBold(True)
                    for position, letter in orientation:
                        point = self._project_to_widget(position, vp)
                        if point is not None:
                            self._blit_text(
                                painter,
                                point + QtCore.QPointF(-4.0, 4.0),
                                letter,
                                bold,
                                "#7fd4ff",
                                ratio,
                            )

            if stats:
                painter.drawImage(QtCore.QPointF(8.0, 34.0), _stats_image(stats, font, ratio))
        finally:
            painter.end()

    @staticmethod
    def _select_texture_unit_0() -> None:
        """Make texture unit 0 current before handing the context to Qt's paint engine.

        Qt binds the texture it is about to draw to whatever unit is *active*, but its
        shader samples unit 0. Those are the same thing only if unit 0 is active, and after
        the outline pass it is not: that pass's last bind is the flag texture on unit 1
        (``_flags_for(...).use(1)``), and moderngl leaves the unit selected. So on any frame
        carrying a hover or a selection, Qt uploaded each overlay to unit 1 and then
        sampled the object-ID texture in its place -- and every text overlay came out as a
        solid black rectangle, panel, glyphs and all.

        It cannot be folded into :meth:`_restore_gl_state`, which runs at the *top* of the
        frame: the outline pass runs after it and clobbers the unit again before the
        painter is constructed. Same family of trap, different point in the frame.
        """
        context = QtGui.QOpenGLContext.currentContext()
        if context is None:  # pragma: no cover - no current context during teardown
            return
        context.functions().glActiveTexture(GL_TEXTURE0)

    @staticmethod
    def _blit_text(
        painter: QtGui.QPainter,
        baseline: QtCore.QPointF,
        text: str,
        font: QtGui.QFont,
        color: str,
        ratio: float,
    ) -> None:
        """Draw one text run at ``baseline``, rasterized off the GL glyph path.

        Positionally equivalent to ``painter.drawText(baseline, text)``; see
        :func:`_text_image` for why it cannot be that call.

        The destination is snapped to a whole device pixel. These labels are anchored to
        *projected* world points, so their coordinates are fractional in general, and
        ``drawImage`` at a fractional offset resamples -- which would soften the very
        glyphs this went to the trouble of rasterizing sharply.
        """
        image, offset = _text_image(text, font, QtGui.QColor(color), ratio)
        top_left = baseline + offset
        painter.drawImage(
            QtCore.QPointF(
                round(top_left.x() * ratio) / ratio, round(top_left.y() * ratio) / ratio
            ),
            image,
        )

    def _project_to_widget(
        self, point: NDArray[np.float64], vp: NDArray[np.float64]
    ) -> QtCore.QPointF | None:
        """World point to widget pixels, or ``None`` when it is behind the camera."""
        clip = np.asarray(vp, dtype=np.float64) @ np.array([*point, 1.0])
        if clip[3] <= 1e-9:
            return None
        ndc = clip[:2] / clip[3]
        return QtCore.QPointF(
            float((ndc[0] + 1.0) * 0.5 * self.width()),
            float((1.0 - ndc[1]) * 0.5 * self.height()),
        )

    def _stats_lines(self) -> list[str]:
        """What the statistics overlay reports.

        CPU wall time per pass, and labelled as such. Reporting these as GPU times would
        need timer queries; quoting the CPU submit time as if it were the GPU cost is the
        kind of number that sends someone optimising the wrong pass for a week.
        """
        triangles = sum(
            int(n.n_triangles) for n in self.scene if isinstance(n, MeshNode) and n.visible
        )
        lines = [
            f"frame        {self._frame_ms:6.2f} ms  (CPU submit)",
            f"raster       {self._pass_ms.get('raster', 0.0):6.2f} ms",
            f"object ids   {self._pass_ms.get('ids', 0.0):6.2f} ms",
            f"resolve      {self._pass_ms.get('resolve', 0.0):6.2f} ms",
            f"outline      {self._pass_ms.get('outline', 0.0):6.2f} ms",
            f"overlays     {self._pass_ms.get('overlay', 0.0):6.2f} ms",
            f"MSAA         {self._effective_samples}x"
            + (f"  (of {self.capabilities.max_samples} max)" if self.capabilities else ""),
            f"render scale {self._last_render_scale:.2f}",
            f"objects      {len(self._id_order)} picked  |  {triangles} triangles",
        ]
        return lines

    def _paint_gl_error(self) -> None:
        """Paint an explanation over the viewport when there is no GL context.

        Uses QPainter, which needs no GL context of its own, so this works precisely in
        the situation where everything else does not.
        """
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#241f1f"))
        painter.setPen(QtGui.QColor("#d95c4a"))
        font = painter.font()
        font.setPointSize(11)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            self.rect().adjusted(24, 24, -24, -24),
            int(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft),
            "3D viewport unavailable: no OpenGL context.",
        )
        font.setBold(False)
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#c8c8c8"))
        detail = (
            f"{self._gl_error or 'unknown error'}\n\n"
            "The X-ray renderer is NOT affected: it runs on CUDA (or the CPU), not on\n"
            "OpenGL. Rendering, the API and batch generation all work normally --\n"
            "use the X-ray Render View dock (F9) instead of the 3D preview.\n\n"
            "Common fixes on Linux / WSL:\n"
            "  - install the Qt xcb dependency:  sudo apt install libxcb-cursor0\n"
            "  - install the GL dev symlink:     sudo apt install libgl-dev\n"
            "  - force software rendering:       LIBGL_ALWAYS_SOFTWARE=1 xraysim-gui\n"
            "  - force the X11 backend:          QT_QPA_PLATFORM=xcb xraysim-gui"
        )
        painter.drawText(
            self.rect().adjusted(24, 56, -24, -24),
            int(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft),
            detail,
        )
        painter.end()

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

    def _build_grid(self) -> None:
        """One quad; the grid itself is analytic in the fragment shader (section 1.3)."""
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        vbo = self._ctx.buffer(quad.tobytes())
        self._grid_vao = self._ctx.vertex_array(self._grid_prog, [(vbo, "2f", "in_position")])

    def _mesh_buffers(self, node: MeshNode) -> tuple[Any, Any]:
        """Upload (and cache) a mesh's position/normal/barycentric buffers.

        The barycentric attribute is what makes "edged faces" a shading option rather than
        a second draw call: the fragment shader knows its distance to the nearest edge, so
        there is no wireframe pass, no polygon offset and no z-fighting.
        """
        key = f"{node.node_id}:{node.faces.shape[0]}"
        cached = self._mesh_cache.get(key)
        if cached is not None:
            return cached, self._id_cache[key]

        v = np.asarray(node.vertices, dtype=np.float32)
        f = np.asarray(node.faces, dtype=np.int32)
        tri = v[f]
        face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])

        # Smooth, area-weighted vertex normals. Uploading *face* normals here instead --
        # which is what this did -- bakes faceting into the buffer, and then the "flat"
        # shading mode has nothing left to flatten: every mode renders identically and the
        # setting looks broken. The cross product is already area-weighted (its length is
        # twice the triangle area), so accumulating it unnormalised is the weighting.
        vertex_normals = np.zeros_like(v, dtype=np.float64)
        for corner in range(3):
            np.add.at(vertex_normals, f[:, corner], face_normals)
        lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
        # A vertex whose faces cancel out -- a degenerate or non-manifold seam -- has no
        # meaningful smooth normal, so it falls back to the face normal of one of them.
        degenerate = (lengths < 1e-12).ravel()
        vertex_normals = vertex_normals / np.maximum(lengths, 1e-12)
        normals = vertex_normals[f].reshape(-1, 3)
        if degenerate.any():
            face_unit = face_normals / np.maximum(
                np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-12
            )
            fallback = np.repeat(face_unit, 3, axis=0)
            normals = np.where(degenerate[f].reshape(-1, 1), fallback, normals)
        normals = normals.astype(np.float32)
        positions = tri.reshape(-1, 3).astype(np.float32)
        bary = np.tile(np.eye(3, dtype=np.float32), (tri.shape[0], 1))
        data = np.hstack([positions, normals, bary]).ravel()

        vbo = self._ctx.buffer(data.tobytes())
        vao = self._ctx.vertex_array(
            self._prog, [(vbo, "3f 3f 3f", "in_position", "in_normal", "in_bary")]
        )
        id_vao = self._ctx.vertex_array(self._id_prog, [(vbo, "3f 3x4 3x4", "in_position")])
        self._mesh_cache[key] = vao
        self._id_cache[key] = id_vao
        return vao, id_vao

    def invalidate_mesh_cache(self, node_id: str | None = None) -> None:
        """Drop cached GL buffers after a geometry change.

        Volume textures go with them. They are keyed by node id, so a scene reload that
        reuses an id -- opening a second scene written by the same session -- would
        otherwise show the previous patient's voxels inside the new bounding box.
        """
        if node_id is None:
            self._mesh_cache.clear()
            self._id_cache.clear()
        else:
            for cache in (self._mesh_cache, self._id_cache):
                for key in [k for k in cache if k.startswith(f"{node_id}:")]:
                    del cache[key]
        self._volumes.forget(node_id)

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

    def _restore_gl_state(self) -> None:
        """Put back the GL state Qt's own paint engine takes away.

        ``QPainter`` on a ``QOpenGLWidget`` -- which is how the pivot labels, the volume
        orientation letters and the statistics overlay are drawn -- runs Qt's OpenGL paint
        engine. It configures the context for 2D work and leaves it that way. Measured
        here, it returns with ``GL_MULTISAMPLE``, ``GL_BLEND`` and ``GL_DEPTH_TEST`` all
        disabled, and the blend source factor switched from ``GL_SRC_ALPHA`` to
        ``GL_ONE`` -- Qt composites premultiplied alpha.

        Two of the three flags repair themselves by accident, because the ID pass toggles
        blending and the background pass toggles depth testing. The other two do not, and
        together they are the whole bug:

        * nothing re-enables multisampling, so every later frame rasterises one sample per
          pixel into a framebuffer that is still multisampled. The resolve averages four
          identical samples, the reported sample count stays at 4x, and the viewport
          silently loses its anti-aliasing;
        * nothing restores the blend factor, so everything drawn with straight alpha --
          the analytic grid, whose lines *are* alpha coverage, and the wire gadgets --
          composites at full intensity instead of being scaled by its alpha. Lines come
          out bright and coarse. Opaque geometry is unaffected, which is why the symptom
          looks like "the grid broke" rather than "blending broke".

        Turning the overlay back off does not undo any of it: the damage is to context
        state, not to anything the overlay owns. Hence re-asserting at the top of every
        frame rather than saving and restoring around the painter.
        """
        context = QtGui.QOpenGLContext.currentContext()
        if context is None:  # pragma: no cover - no current context during teardown
            return
        functions = context.functions()
        for flag in QT_CLOBBERED_GL_FLAGS:
            functions.glEnable(flag)
        functions.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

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

    def _report_fallback(self, reason: str, *, exc_info: bool = False) -> None:
        """Say -- once, at ERROR, with a traceback -- that the direct path has taken over.

        The fallback is deliberately invisible to the user: a driver quirk must degrade
        the preview, not blank the widget. That is exactly why it has to be loud here,
        because what it silently costs is not subtle -- MSAA, the gradient background, the
        resolve pass and every selection outline, for the rest of the session -- and it
        has been mistaken for a shading, anti-aliasing or clipping bug more than once.

        Reported once per session because ``paintGL`` runs at frame rate. The state dumped
        with it is what separates a real driver limit from a bug in one of the passes: a
        stale hovered id, an id buffer that does not contain what something is asking to
        outline, or an empty scene are all things the pass itself got wrong.
        """
        if self._fallback_reported:
            return
        self._fallback_reported = True
        meshes = sum(1 for n in self.scene if isinstance(n, MeshNode) and n.visible)
        volumes = sum(1 for n in self.scene if isinstance(n, VolumeNode) and n.visible)
        stale = self.hovered_id is not None and self.hovered_id not in self._id_order
        logger.error(
            "viewport fell back to the direct path: %s.\n"
            "  This is permanent for the session; it costs MSAA, the gradient background, "
            "the resolve pass and every selection outline.\n"
            "  renderer      %s (%s)\n"
            "  targets       %d x %d, %d sample(s) of %d requested, valid=%s\n"
            "  render scale  %.3g%s\n"
            "  scene         %d visible mesh(es), %d visible volume(s), %d id(s) in the "
            "ID buffer\n"
            "  hovered       %r%s\n"
            "  selection     %r",
            reason,
            getattr(self.capabilities, "renderer", "?"),
            getattr(self.capabilities, "version", "?"),
            self.targets.size[0],
            self.targets.size[1],
            self.targets.samples,
            self._requested_samples(self.config, self._is_interactive()),
            self.targets.valid,
            self._last_render_scale,
            " (interactive)" if self._is_interactive() else "",
            meshes,
            volumes,
            len(self._id_order),
            self.hovered_id,
            " -- STALE, not in the ID buffer" if stale else "",
            self._selection,
            exc_info=exc_info,
        )

    def _paint_offscreen(self) -> None:
        """The multi-pass path: geometry, IDs, resolve, outlines (section 1.2)."""
        import time

        started = time.perf_counter()
        marks: list[tuple[str, float]] = []

        def mark(name: str) -> None:
            marks.append((name, time.perf_counter()))

        config = self.config
        interactive = self._is_interactive()
        scale = self._render_scale(config, interactive)
        self._last_render_scale = scale
        ratio = self.devicePixelRatioF()
        size = (
            max(int(self.width() * ratio * scale), 1),
            max(int(self.height() * ratio * scale), 1),
        )
        self._update_auto_clip()
        samples = self._requested_samples(config, interactive)
        if not self._offscreen_disabled:
            self.targets.ensure(self._ctx, size, samples)
        if not self.targets.valid:
            # No offscreen targets on this driver: fall back to drawing straight into
            # Qt's framebuffer. Worse-looking, never broken. `ViewportTargets.ensure` has
            # already logged why the build failed; this says what the failure costs.
            self._report_fallback(f"no offscreen targets for {size[0]}x{size[1]} at {samples}x")
            self._paint_direct()
            return
        self._effective_samples = self.targets.samples

        aspect = size[0] / max(size[1], 1)
        vp = self.camera.view_projection(aspect).astype(np.float32)

        target = self.targets.geometry_target()
        target.use()
        self._active_fbo = target
        self._ctx.viewport = (0, 0, *size)
        self._ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self._draw_background(config)
        self._draw_scene(config, vp, size)
        self.targets.resolve()
        mark("raster")

        self._draw_id_pass(vp, size)
        self._sample_hover(size, ratio, scale)
        mark("ids")

        # Present: resolved colour, optional FXAA, then the screen-space outline and the
        # overlays that must not be anti-aliased into the ID buffer.
        self._qt_fbo.use()
        self._ctx.viewport = (
            0,
            0,
            max(int(self.width() * ratio), 1),
            max(int(self.height() * ratio), 1),
        )
        self._ctx.clear(0.0, 0.0, 0.0, 1.0)
        self._present(config, size)
        mark("resolve")
        self._draw_outlines(config, size)
        mark("outline")
        self._draw_overlays(self.width() / max(self.height(), 1), vp)
        mark("overlay")

        previous = started
        for name, at in marks:
            self._pass_ms[name] = (at - previous) * 1000.0
            previous = at
        self._frame_ms = (previous - started) * 1000.0

    def _draw_scene(self, config: Any, vp: NDArray[np.float32], size: tuple[int, int]) -> None:
        """Grid and geometry into the (possibly multisampled) geometry target."""
        import moderngl

        if config.grid.visible:
            self._draw_grid(config, vp, size)

        wireframe = config.shading.mode == "wireframe"
        self._ctx.wireframe = wireframe
        if config.shading.backface_culling and not wireframe:
            self._ctx.enable(moderngl.CULL_FACE)

        volumes: list[VolumeNode] = []
        for node in self.scene:
            if not node.visible:
                continue
            if isinstance(node, MeshNode) and node.n_triangles:
                self._draw_mesh(node, vp)
            elif isinstance(node, VolumeNode) and node.density.size:
                if config.volume.show_bbox or config.helpers.show_volume_bounds:
                    self._draw_volume_box(node, vp)
                volumes.append(node)
            elif (isinstance(node, SourceNode) and config.helpers.show_source) or (
                isinstance(node, DetectorNode) and config.helpers.show_detector
            ):
                self._draw_gadget(node, vp)

        self._ctx.disable(moderngl.CULL_FACE)
        self._ctx.wireframe = False
        # Slices are semi-transparent, so they go after every opaque draw. Depth *testing*
        # stays on -- a mesh in front of the volume must still occlude it -- while depth
        # *writing* is off, so two slices of the same volume blend instead of one of them
        # winning the whole crossing line.
        self._draw_volume_slices(config, volumes, vp)
        self._draw_beam_helpers(config, vp)

    def _paint_direct(self) -> None:
        """Fallback path when offscreen targets could not be created."""
        self._update_auto_clip()
        aspect = self.width() / max(self.height(), 1)
        vp = self.camera.view_projection(aspect).astype(np.float32)
        self._qt_fbo.use()
        self._active_fbo = self._qt_fbo
        self._ctx.clear(0.16, 0.16, 0.17, 1.0)
        self._draw_scene(self.config, vp, (self.width(), self.height()))
        self._draw_overlays(aspect, vp)

    def _draw_overlays(self, aspect: float, vp: NDArray[np.float32] | None = None) -> None:
        """Gizmo, pivots and the ViewCube, drawn last and never into the ID buffer."""
        helpers = self.config.helpers
        if vp is not None:
            self._draw_gizmo(vp)
            if helpers.world_axes:
                self._draw_world_axes(vp)
            if helpers.safe_frame:
                self._draw_safe_frame(aspect)
        if helpers.view_cube:
            self._draw_view_cube(aspect)

    # ------------------------------------------------------------------ quality
    def _is_interactive(self) -> bool:
        """True while the camera or a gizmo is being driven."""
        return self._navigation is not None or self.gizmo.dragging

    def _render_scale(self, config: Any, interactive: bool) -> float:
        """Render resolution factor, downgraded while navigating if configured.

        Only ever <= 1. Supersampling above 1 was offered as an "SSAA" mode and is gone:
        it duplicated this same mechanism in the opposite direction, for a framebuffer
        several times the size, while MSAA already resolves the geometry edges it was
        being asked to fix.
        """
        if interactive and config.aa.interactive_downgrade:
            return float(config.performance.interactive_render_scale)
        return 1.0

    def _requested_samples(self, config: Any, interactive: bool) -> int:
        """MSAA sample count, clamped to what the driver reports (section 1.2)."""
        if interactive and config.aa.interactive_downgrade:
            return 1
        if config.aa.mode != "msaa":
            return 1
        requested = int(config.aa.msaa_samples)
        if self.capabilities is None:
            return max(1, requested)
        return self.capabilities.clamp_samples(requested)

    @property
    def effective_samples(self) -> int:
        """The sample count actually in use, for Preferences and diagnostics."""
        return self._effective_samples

    # ------------------------------------------------------------------ passes
    def _screen_quad(self, program: Any) -> Any:
        """A cached full-screen triangle strip for one program."""
        key = id(program)
        vao = self._screen_vao.get(key)
        if vao is None:
            quad = np.array([-1, -1, 0, 0, 1, -1, 1, 0, -1, 1, 0, 1, 1, 1, 1, 1], dtype=np.float32)
            vbo = self._ctx.buffer(quad.tobytes())
            vao = self._ctx.vertex_array(program, [(vbo, "2f 2f", "in_position", "in_uv")])
            self._screen_vao[key] = vao
        return vao

    def _draw_background(self, config: Any) -> None:
        """Solid or gradient background, drawn with the depth test off."""
        import moderngl

        style = {"solid": 0, "gradient_vertical": 1, "gradient_horizontal": 2}
        self._ctx.disable(moderngl.DEPTH_TEST)
        _set(
            self._background_prog,
            top=_rgb(config.background.color_top),
            bottom=_rgb(config.background.color_bottom),
            style=style.get(config.background.style, 1),
            # The ground plane darkens the lower half of the *background*, below the
            # horizon of the grid plane, so a scene with nothing in it still reads as
            # having an up direction.
            ground=1 if config.background.ground_plane else 0,
            horizon=float(self._horizon_ndc()),
        )
        self._screen_quad(self._background_prog).render(mode=5)
        self._ctx.enable(moderngl.DEPTH_TEST)

    def _horizon_ndc(self) -> float:
        """Where the grid plane crosses the screen, in 0..1 from the bottom edge."""
        aspect = self.width() / max(self.height(), 1)
        vp = self.camera.view_projection(aspect)
        # A point far along the camera's forward direction, projected onto the grid plane.
        far = np.asarray(self.camera.target, dtype=np.float64).copy()
        plane = str(self.config.grid.plane)
        axis = {"XY": 2, "XZ": 1, "YZ": 0}.get(plane, 2)
        far[axis] = 0.0
        clip = vp @ np.array([*far, 1.0])
        if clip[3] <= 1e-9:
            return 0.5
        return float(np.clip((clip[1] / clip[3] + 1.0) * 0.5, 0.0, 1.0))

    def _draw_grid(self, config: Any, vp: NDArray[np.float32], size: tuple[int, int]) -> None:
        """The analytic grid (section 1.3)."""
        import moderngl

        grid = config.grid
        planes = {"XY": 0, "XZ": 1, "YZ": 2}
        far = max(float(self.camera.distance) * 12.0, 1000.0)
        centre = np.asarray(self.camera.target, dtype=np.float64)

        _write(self._grid_prog, "mvp", vp.T.astype(np.float32).tobytes())
        _set(self._grid_prog, center=tuple(float(v) for v in centre))
        _set(self._grid_prog, extent=far)
        _set(self._grid_prog, plane=planes.get(grid.plane, 0))
        _set(self._grid_prog, spacing=float(grid.spacing_mm))
        _set(self._grid_prog, subdivisions=int(grid.subdivisions))
        _set(self._grid_prog, adaptive=1 if grid.adaptive else 0)
        _set(self._grid_prog, major=_rgb(grid.major_color))
        _set(self._grid_prog, minor=_rgb(grid.minor_color))
        _set(self._grid_prog, axis_highlight=1 if grid.axis_highlight else 0)
        _set(self._grid_prog, axis_a=(0.80, 0.28, 0.28))
        _set(self._grid_prog, axis_b=(0.30, 0.75, 0.32))
        _set(self._grid_prog, fade_start=float(grid.fade_start))
        _set(self._grid_prog, fade_end=float(grid.fade_end))
        _set(self._grid_prog, far=far)
        _set(self._grid_prog, eye=tuple(float(v) for v in self.camera.eye))
        if not grid.draw_behind:
            self._ctx.disable(moderngl.DEPTH_TEST)
        self._grid_vao.render(mode=5)
        self._ctx.enable(moderngl.DEPTH_TEST)
        _ = size

    def _draw_id_pass(self, vp: NDArray[np.float32], size: tuple[int, int]) -> None:
        """Render object IDs at one sample per pixel (section 1.2, 2.1)."""
        import moderngl

        if self.targets.id_fbo is None:
            return
        self.targets.id_fbo.use()
        self._ctx.viewport = (0, 0, *size)
        # -1 means "no object". The attachment is R32F rather than R32I precisely so this
        # is an ordinary float clear: the integer clear path is one several drivers get
        # wrong, and float32 is exact for every ID a scene will ever hold.
        self.targets.id_fbo.clear(-1.0, -1.0, -1.0, -1.0, depth=1.0)
        self._ctx.disable(moderngl.BLEND)

        self._id_order = []
        for node in self.scene:
            if not node.visible:
                continue
            if isinstance(node, MeshNode) and node.n_triangles:
                _shaded, id_vao = self._mesh_buffers(node)
                model = node.transform.matrix().astype(np.float32)
                _write(self._id_prog, "mvp", (vp @ model).T.astype(np.float32).tobytes())
                _set(self._id_prog, id=float(len(self._id_order)))
                id_vao.render(moderngl.TRIANGLES)
                self._id_order.append(node.node_id)
        self._ctx.enable(moderngl.BLEND)

    def _present(self, config: Any, size: tuple[int, int]) -> None:
        """Blit the resolved colour to the widget, with optional FXAA and downsampling."""
        import moderngl

        if self.targets.resolved_texture is None:
            return
        self._ctx.disable(moderngl.DEPTH_TEST)
        self.targets.resolved_texture.use(0)
        _set(self._resolve_prog, color=0)
        self._screen_quad(self._resolve_prog).render(mode=5)
        _ = config, size
        self._ctx.enable(moderngl.DEPTH_TEST)

    def _flags_for(self, node_ids: list[str]) -> Any:
        """A 1-pixel-per-ID lookup texture marking membership of a set.

        Uploading a flag row is what lets an arbitrary multi-object selection be outlined
        in a single full-screen pass instead of one pass per object, which matters because
        each pass costs ``(2r+1)^2`` texture fetches per pixel (section 2.2).
        """
        count = max(len(self._id_order), 1)
        if self._flag_texture is None or self._flag_texture.width != count:
            if self._flag_texture is not None:
                self._flag_texture.release()
            self._flag_texture = self._ctx.texture((count, 1), 1, dtype="f4")
            self._flag_texture.filter = (0x2600, 0x2600)  # GL_NEAREST
        flags = np.zeros(count, dtype=np.float32)
        for node_id in node_ids:
            if node_id in self._id_order:
                flags[self._id_order.index(node_id)] = 1.0
        self._flag_texture.write(flags.tobytes())
        return self._flag_texture

    def _outline_passes(self, config: Any) -> list[tuple[list[str], str, bool]]:
        """The outline passes to draw, each ``(node ids, colour, silhouette)``.

        Contour lines go first because they surround everything, so selection and hover
        draw over them.

        **Both id sets are filtered against ``_id_order``**, which the ID pass rebuilds
        every frame from what it actually drew. An id held elsewhere can therefore be
        absent from it: deleting the node under the cursor is the ordinary way to produce
        that -- the cursor has not moved, and :meth:`_sample_hover` only refreshes on a
        mouse move -- and a volume, which never enters the ID buffer at all, can be
        hovered from the Scene Explorer.

        An unfiltered id reaches ``_id_order.index`` in :meth:`_draw_outlines` and raises
        ``ValueError``. ``paintGL`` answers an exception by disabling the offscreen path
        for the rest of the session, so the symptom is not a missing outline: it is a
        viewport that permanently loses MSAA, its gradient background and its resolve
        pass, from one Delete until the application is restarted.
        """
        styled = config.selection.outline_style in ("outline", "outline+rim")
        selected = [i for i in self._selection if i in self._id_order]
        hovered = self.hovered_id if self.hovered_id in self._id_order else None

        passes: list[tuple[list[str], str, bool]] = []
        if config.shading.silhouette:
            passes.append(([], "#101214", True))
        if styled and hovered and not self.is_selected(hovered):
            passes.append(([hovered], config.selection.hover_color, False))
        if styled and selected:
            colour = (
                config.selection.selected_hovered_color
                if hovered in selected
                else config.selection.selection_color
            )
            passes.append((selected, colour, False))
        return passes

    def _draw_outlines(self, config: Any, size: tuple[int, int]) -> None:
        """Screen-space contour, selection and hover outlines from the IDs (section 2.1)."""
        import moderngl

        if self.targets.id_texture is None:
            return
        passes = self._outline_passes(config)
        if not passes:
            return

        self._ctx.disable(moderngl.DEPTH_TEST)
        self.targets.id_texture.use(0)
        _set(
            self._outline_prog,
            ids=0,
            flags=1,
            radius=max(1, int(config.selection.outline_width)),
            show_occluded=0 if config.selection.show_occluded_outline == "off" else 1,
            occluded_opacity=float(config.selection.occluded_opacity),
        )
        for node_ids, colour, silhouette in passes:
            _set(self._outline_prog, silhouette=1 if silhouette else 0, color=_rgb(colour))
            if silhouette:
                # Every object is "in the set", so the boundary found is the union
                # silhouette; the target and flag texture are unused but must still be
                # bound to something valid.
                self._flags_for([]).use(1)
                _set(self._outline_prog, flag_count=0, target=-1.0)
            elif len(node_ids) == 1:
                self._flags_for([]).use(1)
                _set(
                    self._outline_prog,
                    flag_count=0,
                    target=float(self._id_order.index(node_ids[0])),
                )
            else:
                self._flags_for(node_ids).use(1)
                _set(self._outline_prog, flag_count=len(self._id_order), target=-1.0)
            self._screen_quad(self._outline_prog).render(mode=5)
        self._ctx.enable(moderngl.DEPTH_TEST)
        _ = size

    def _draw_beam_helpers(self, config: Any, vp: NDArray[np.float32]) -> None:
        """Central ray and collimated field outline (section 1.5)."""
        import moderngl

        source = self.scene.source_node
        detector = self.scene.detector_node
        if source is None or detector is None:
            return
        data: list[float] = []
        origin = source.transform.translation
        if config.helpers.show_central_ray:
            data += [*origin, 0.95, 0.80, 0.30, *detector.transform.translation, 0.95, 0.80, 0.30]
        cone = config.helpers.show_beam_cone or config.helpers.show_detector_frustum
        if cone or config.helpers.show_field_outline:
            lo, hi = detector.bounds_local()
            basis = detector.transform.matrix()[:3, :3]
            centre = detector.transform.translation
            corners = [
                centre + basis @ np.array([x, y, 0.0])
                for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))
            ]
            for index, corner in enumerate(corners):
                # The cone is the four rays from the focal spot; the field outline is the
                # rectangle they land on. They are separate toggles because the outline is
                # the one you want while framing and the cone is the one that clutters.
                if cone:
                    data += [*origin, 0.45, 0.70, 0.80, *corner, 0.45, 0.70, 0.80]
                if config.helpers.show_field_outline:
                    nxt = corners[(index + 1) % 4]
                    data += [*corner, 0.45, 0.70, 0.80, *nxt, 0.45, 0.70, 0.80]
        if not data:
            return
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=0.75)
        vao.render(moderngl.LINES)
        vbo.release()

    def _draw_mesh(self, node: MeshNode, vp: NDArray[np.float32], edge_pass: bool = False) -> None:
        """Draw one mesh with the preview shader."""
        import moderngl

        config = self.config
        vao, _id_vao = self._mesh_buffers(node)
        model = node.transform.matrix().astype(np.float32)
        mvp = (vp @ model).astype(np.float32)

        material = self.scene.materials[node.material_index]
        colour = np.array(material.color, dtype=np.float32)

        highlight = 0
        if node.node_id == self._drop_target_id:
            highlight = 2
        elif self.is_selected(node.node_id):
            highlight = 1

        rigs = {"headlight": 0, "three_point": 1, "studio": 2}
        mode = config.shading.mode
        _write(self._prog, "mvp", mvp.T.tobytes())
        _write(self._prog, "model", model.T.tobytes())
        _set(
            self._prog,
            color=tuple(float(c) for c in colour),
            eye=tuple(float(c) for c in self.camera.eye),
            alpha=1.0,
            selected=highlight,
            edged=1 if mode == "edged_faces" else 0,
            flat=1 if mode == "flat" else 0,
            matcap=1 if mode == "matcap" else 0,
            ambient=float(config.shading.ambient),
            two_sided=1 if config.shading.two_sided else 0,
            light_rig=rigs.get(config.shading.light_rig, 0),
            srgb=1 if config.color.srgb_output else 0,
            selection_color=_rgb(config.selection.selection_color),
        )
        vao.render(moderngl.TRIANGLES)
        _ = edge_pass

    def _draw_volume_box(self, node: VolumeNode, vp: NDArray[np.float32]) -> None:
        """Volumes are shown as a wireframe bounding box in the preview."""
        lo, hi = node.bounds_local()
        self._draw_box(
            lo,
            hi,
            node.transform.matrix(),
            vp,
            (0.35, 0.6, 0.85),
            selected=self.is_selected(node.node_id),
        )

    # ------------------------------------------------------------------ volume preview
    def _draw_volume_slices(
        self, config: Any, volumes: list[VolumeNode], vp: NDArray[np.float32]
    ) -> None:
        """Three LUT-coloured orthoslices per volume (section 3.8).

        A failure anywhere in here -- a driver that will not take a 3D texture, a volume
        larger than ``GL_MAX_3D_TEXTURE_SIZE`` even downsampled -- leaves the bounding box
        and nothing else. The preview is decorative; losing it must never cost the frame.
        """
        self._volume_label_points = []
        if str(config.volume.mode) != "slices" or not volumes or self._slice_prog is None:
            return
        fbo = self._active_fbo

        from xraysim.core.settings import settings

        lut = self._volume_lut()
        max_3d = self.capabilities.max_3d_texture if self.capabilities else 0
        budget = int(config.volume.preview_resolution_budget_mb)
        interpolation = str(config.volume.interpolation)
        downsample = bool(settings().get("import.volume_preview_downsample"))
        crop_lo, crop_hi = crop_bounds(config.volume.crop_box)

        if fbo is not None:
            fbo.depth_mask = False
        try:
            for node in volumes:
                try:
                    texture = self._volumes.volume_texture(
                        self._ctx, node, budget, max_3d, interpolation, downsample
                    )
                except Exception as exc:  # pragma: no cover - driver dependent
                    logger.warning("volume preview unavailable for %r: %s", node.name, exc)
                    continue
                if texture is None:
                    continue

                quads = slice_quads(node, config)
                if not quads:
                    continue

                palette = self._volumes.palette(
                    self._ctx,
                    lut,
                    hu_map_for(node),
                    texture.density_lo,
                    texture.density_hi,
                )
                texture.texture.use(location=0)
                palette.use(location=1)
                _write(self._slice_prog, "mvp", vp.T.tobytes())
                _set(
                    self._slice_prog,
                    volume=0,
                    lut=1,
                    density_lo=texture.density_lo,
                    density_hi=texture.density_hi,
                    opacity=float(config.volume.opacity_scale),
                    crop_lo=tuple(float(v) for v in crop_lo),
                    crop_hi=tuple(float(v) for v in crop_hi),
                    texel=texture.texel_size,
                    srgb=1 if config.color.srgb_output else 0,
                )
                for quad in quads:
                    self._draw_slice_quad(quad)
                if config.volume.show_slice_frames:
                    self._draw_slice_frames(quads, vp)
                if config.volume.show_orientation_labels:
                    self._volume_label_points += orientation_labels(node)
        finally:
            if fbo is not None:
                fbo.depth_mask = True

    def _draw_slice_quad(self, quad: Any) -> None:
        """One textured quad. The VBO is per-frame: three of them, at 96 bytes each."""
        import moderngl

        data = np.hstack([quad.world, quad.uvw]).astype(np.float32).ravel()
        vbo = self._ctx.buffer(data.tobytes())
        vao = self._ctx.vertex_array(self._slice_prog, [(vbo, "3f 3f", "in_position", "in_uvw")])
        vao.render(moderngl.TRIANGLE_STRIP)
        vbo.release()

    def _draw_slice_frames(self, quads: list[Any], vp: NDArray[np.float32]) -> None:
        """Outline each slice, so an all-air plane is still locatable."""
        import moderngl

        colours = ((0.90, 0.35, 0.35), (0.35, 0.85, 0.45), (0.40, 0.60, 0.95))
        data: list[float] = []
        for quad in quads:
            rgb = colours[quad.axis]
            # Strip order is (0,1,3,2) around the rectangle, not (0,1,2,3).
            ring = [quad.world[i] for i in (0, 1, 3, 2)]
            for index in range(4):
                data += [*ring[index], *rgb, *ring[(index + 1) % 4], *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=0.85)
        vao.render(moderngl.LINES)
        vbo.release()

    def _volume_lut(self) -> Any:
        """The active colour table, from the preset name and the custom band list."""
        from xraysim.core.volume_lut import resolve_lut

        volume = self.config.volume
        return resolve_lut(str(volume.lut_preset), volume.lut_bands)

    def _draw_gadget(self, node: Any, vp: NDArray[np.float32]) -> None:
        """Source and detector are drawn as simple wire gadgets."""
        lo, hi = node.bounds_local()
        colour = (0.95, 0.8, 0.3) if isinstance(node, SourceNode) else (0.5, 0.85, 0.9)
        self._draw_box(
            lo, hi, node.transform.matrix(), vp, colour, selected=self.is_selected(node.node_id)
        )

    def _draw_box(
        self,
        lo: NDArray[np.float64],
        hi: NDArray[np.float64],
        model: NDArray[np.float64],
        vp: NDArray[np.float32],
        colour: tuple[float, float, float],
        selected: bool = False,
    ) -> None:
        """Draw a wireframe box in world space."""
        import moderngl

        c = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        world = c @ model[:3, :3].T + model[:3, 3]
        edges = [
            (0, 1),
            (0, 2),
            (0, 4),
            (1, 3),
            (1, 5),
            (2, 3),
            (2, 6),
            (3, 7),
            (4, 5),
            (4, 6),
            (5, 7),
            (6, 7),
        ]
        rgb = (1.0, 0.62, 0.15) if selected else colour
        data = []
        for a, b in edges:
            data += [*world[a], *rgb, *world[b], *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=1.0)
        vao.render(moderngl.LINES)
        vbo.release()

    def gizmo_frame(self, node: Node) -> Any:
        """The frame the gizmo manipulates, given the current pivot mode.

        Move and rotate act on the **pivot frame**, which is the whole point of pivots:
        rotating about a pivot placed on the beam isocenter spins anatomy in place instead
        of sweeping it across the detector.

        Scale is a half-exception: it holds the pivot's *position* fixed but scales along
        the object's own axes. Scaling along a rotated pivot's axes is precisely the
        ``S . R`` ordering that produces shear, which no TRS decomposition can hold;
        section 7.2 requires that be decided rather than left ambiguous, and this is the
        decision. See :func:`~xraysim.core.pivot.scale_frame`.
        """
        if self.gizmo.mode.value == "scale":
            return scale_frame(node)
        if self.pivot_mode is PivotMode.AFFECT_OBJECT:
            return rigid_part(node.transform)
        return pivot_world(node)

    def selection_gizmo_frame(self) -> Any:
        """The frame the gizmo actually sits in, for one node or many.

        A multi-object selection gets one gizmo at the mean of the selected pivots,
        oriented by the active node. Moving or rotating it applies a single rigid motion
        of world space to every member, so the selection keeps its internal arrangement
        -- which is the behaviour that makes it useful for posing a rig of source,
        phantom and detector together.

        With one node this returns exactly what :meth:`gizmo_frame` returns, so the
        single-selection path is unchanged rather than merely equivalent.
        """
        nodes = self.selected_nodes()
        if not nodes:
            return None
        if len(nodes) == 1:
            return self.gizmo_frame(nodes[0])
        return selection_frame(nodes, self.gizmo_frame(nodes[-1]))

    def _draw_gizmo(self, vp: NDArray[np.float32]) -> None:
        """Draw the transform gizmo on top of the scene (section 10.3)."""
        import moderngl

        frame = self.selection_gizmo_frame()
        if frame is None or not self.gizmo.visible:
            return
        self._draw_pivots(vp)
        selection = self.config.selection
        self.gizmo.axis_length_px = float(selection.gizmo_size_px)
        # Recomputed every frame, including mid-drag, so the gizmo tracks what it is
        # moving. The selection centre is invariant under rotation about itself and moves
        # with a translation, so a multi-object gizmo tracks its selection the same way a
        # single-object one tracks its node.
        self.gizmo.configure(frame, self.camera, self.width(), self.height())
        geometry = self.gizmo.geometry()

        opacity = float(selection.gizmo_opacity)
        self._ctx.disable(moderngl.DEPTH_TEST)
        _write(self._flat, "mvp", vp.T.tobytes())
        for data, mode, alpha in (
            (geometry.overlay, moderngl.TRIANGLES, GIZMO_OVERLAY_ALPHA * opacity),
            (geometry.triangles, moderngl.TRIANGLES, opacity),
            (geometry.lines, moderngl.LINES, opacity),
        ):
            if data.size == 0:
                continue
            vbo = self._ctx.buffer(np.ascontiguousarray(data).tobytes())
            vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
            _set(self._flat, alpha=alpha)
            vao.render(mode)
            vbo.release()
        self._ctx.enable(moderngl.DEPTH_TEST)

    def _draw_pivots(self, vp: NDArray[np.float32]) -> None:
        """Bracketed tripods at the pivot frames (section 7.5).

        Drawn in a distinct style from the transform gizmo -- bracketed rather than
        arrowed -- so the two are never confused for one another while a pivot mode is
        active.
        """
        import moderngl

        helpers = self.config.helpers
        policy = str(helpers.show_pivots)
        if policy == "never" and self.pivot_mode is PivotMode.NORMAL:
            return
        size_px = float(helpers.pivot_size_px)

        nodes = (
            list(self.scene)
            if policy == "always"
            else [n for n in self.scene if self.is_selected(n.node_id)]
        )
        labels: list[tuple[NDArray[np.float64], str]] = []
        data: list[float] = []
        for node in nodes:
            if not node.visible:
                continue
            frame = pivot_world(node)
            scale = self.camera.world_per_pixel(frame.translation, self.height()) * size_px
            basis = frame.matrix()[:3, :3]
            origin = frame.translation
            active = self.pivot_mode is not PivotMode.NORMAL
            if helpers.pivot_labels:
                labels.append((origin, node.name))
            for axis in range(3):
                rgb = [0.35, 0.35, 0.35]
                rgb[axis] = 1.0 if active else 0.8
                tip = origin + basis[:, axis] * scale
                data += [*origin, *rgb, *tip, *rgb]
                # The bracket: two short ticks at the tip, perpendicular to the axis.
                for other in range(3):
                    if other == axis:
                        continue
                    tick = basis[:, other] * scale * 0.18
                    data += [*(tip - tick), *rgb, *(tip + tick), *rgb]
        self._pivot_labels = labels
        if not data:
            return
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        self._ctx.disable(moderngl.DEPTH_TEST)
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=1.0)
        vao.render(moderngl.LINES)
        self._ctx.enable(moderngl.DEPTH_TEST)
        vbo.release()

    def _draw_world_axes(self, vp: NDArray[np.float32]) -> None:
        """A tripod at the world origin, sized in world mm rather than pixels.

        Distinct from the ViewCube, which shows *orientation* in a fixed corner. This one
        shows *where the origin is*, which is the thing that matters when a phantom has
        been imported at an offset and nothing is where it should be.
        """
        import moderngl

        extent = max(float(self.camera.distance) * 0.15, 1.0)
        data: list[float] = []
        for axis, rgb in enumerate(((0.85, 0.3, 0.3), (0.3, 0.8, 0.3), (0.35, 0.55, 0.95))):
            tip = [0.0, 0.0, 0.0]
            tip[axis] = extent
            data += [0.0, 0.0, 0.0, *rgb, *tip, *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=0.9)
        vao.render(moderngl.LINES)
        vbo.release()

    def _draw_safe_frame(self, aspect: float) -> None:
        """Outline the region the detector actually covers (section 1.5).

        Framing a projection in the 3D viewport and then finding that a third of the
        anatomy fell outside the panel is a slow way to discover the detector's aspect
        ratio. The frame shows it directly.
        """
        import moderngl

        detector = self.scene.detector_node
        if detector is None or detector.detector is None:
            return
        size = detector.detector.size_mm
        if size[1] <= 0:
            return
        panel_aspect = float(size[0]) / float(size[1])
        if panel_aspect >= aspect:
            half_x, half_y = 0.94, 0.94 * aspect / panel_aspect
        else:
            half_x, half_y = 0.94 * panel_aspect / aspect, 0.94
        corners = [(-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y)]
        rgb = (0.85, 0.75, 0.35)
        data: list[float] = []
        for index, (x, y) in enumerate(corners):
            nx, ny = corners[(index + 1) % 4]
            data += [x, y, 0.0, *rgb, nx, ny, 0.0, *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        self._ctx.disable(moderngl.DEPTH_TEST)
        _write(self._flat, "mvp", np.eye(4, dtype=np.float32).tobytes())
        _set(self._flat, alpha=0.8)
        vao.render(moderngl.LINES)
        self._ctx.enable(moderngl.DEPTH_TEST)
        vbo.release()

    def _draw_view_cube(self, aspect: float) -> None:
        """Small orientation cube in the top-right corner (section 10.3)."""
        import moderngl

        size = 0.13
        cx, cy = 1.0 - size * 1.35 / aspect, 1.0 - size * 1.35
        axes = {
            "X": (np.array([1.0, 0, 0]), (0.85, 0.3, 0.3)),
            "Y": (np.array([0, 1.0, 0]), (0.3, 0.8, 0.3)),
            "Z": (np.array([0, 0, 1.0]), (0.35, 0.55, 0.95)),
        }
        view = self.camera.view_matrix()[:3, :3]
        data = []
        for vec, rgb in axes.values():
            projected = view @ vec
            end_x = cx + projected[0] * size / aspect
            end_y = cy + projected[1] * size
            data += [cx, cy, 0.0, *rgb, end_x, end_y, 0.0, *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        self._ctx.disable(moderngl.DEPTH_TEST)
        _write(self._flat, "mvp", np.eye(4, dtype=np.float32).tobytes())
        _set(self._flat, alpha=1.0)
        vao.render(moderngl.LINES)
        self._ctx.enable(moderngl.DEPTH_TEST)
        vbo.release()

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

    # ------------------------------------------------------------------ input
    def _ndc(self, pos: QtCore.QPointF) -> tuple[float, float]:
        """Convert widget coordinates to normalised device coordinates."""
        return (
            2.0 * pos.x() / max(self.width(), 1) - 1.0,
            1.0 - 2.0 * pos.y() / max(self.height(), 1),
        )

    def _pixel(self, pos: QtCore.QPointF) -> tuple[float, float]:
        """Widget coordinates as a plain pixel pair, for the gizmo."""
        return (pos.x(), pos.y())

    @staticmethod
    def _navigation_action(button: QtCore.Qt.MouseButton, alt: bool, ctrl: bool) -> str | None:
        """Map a press to a navigation action, or ``None`` for a scene interaction.

        Resolved once on press and remembered for the whole drag: deriving it afresh on
        every move event means letting go of Alt halfway through an orbit silently turns
        it into a pan.

        Ctrl + Alt + LMB is *not* a navigation gesture. It used to be a second binding for
        zoom, which the wheel and Ctrl + Alt + MMB both already cover; it is now the
        region-deselect drag. Alt + LMB stays orbit because that alias exists for hardware
        with no usable middle button, so a region deselect could not have it.
        """
        if button is QtCore.Qt.MouseButton.MiddleButton:
            if alt and ctrl:
                return "zoom"
            return "orbit" if alt else "pan"
        if button is QtCore.Qt.MouseButton.LeftButton and alt and not ctrl:
            return "orbit"
        return None

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Begin navigation, selection or a gizmo drag."""
        self._last_pos = event.position()
        mods = event.modifiers()
        alt = bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)
        ctrl = bool(mods & QtCore.Qt.KeyboardModifier.ControlModifier)

        if event.button() == QtCore.Qt.MouseButton.RightButton and self.gizmo.dragging:
            self._cancel_gizmo_drag()
            return

        navigation = self._navigation_action(event.button(), alt, ctrl)
        if navigation is not None:
            if navigation == "orbit":
                self._orbit_focus(event.position())
            self._navigation = navigation
            self._navigation_origin = QtCore.QPointF(event.position())
            # Alt + LMB is orbit *and* "remove from selection". Which one it was is not
            # known until the button comes back up, so the click intent is remembered and
            # resolved on release against CLICK_SLOP_PX.
            self._navigation_click = (
                self._selection_mode(alt, ctrl)
                if event.button() is QtCore.Qt.MouseButton.LeftButton and alt and not ctrl
                else None
            )
            return

        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            node = self.scene.get(self.selected_id or "")
            frame = self.selection_gizmo_frame()
            if node is not None and frame is not None and self.gizmo.visible:
                handle = self.gizmo.pick(self._pixel(event.position()))
                if handle is not None and self.gizmo.begin_drag(
                    handle, self._pixel(event.position()), frame
                ):
                    # Both halves of every selected node's state are remembered: a
                    # pivot-mode drag rewrites the offset rather than the transform, and
                    # cancelling has to restore whichever one moved.
                    self._drag_start_frame = frame.copy()
                    self._drag_start_states = {
                        n.node_id: _NodeState(n.transform.copy(), n.pivot_offset.copy())
                        for n in self.selected_nodes()
                    }
                    count = len(self._drag_start_states)
                    self.statusMessage.emit(
                        f"{self.gizmo_mode.capitalize()} {handle.label}"
                        + (f" [{count} objects]" if count > 1 else "")
                        + (
                            f" [{self.pivot_mode.label}]"
                            if self.pivot_mode is not PivotMode.NORMAL
                            else ""
                        )
                    )
                    self.update()
                    return
            if not self.lock_selection:
                mode = self._selection_mode(alt, ctrl)
                self._marquee_origin = QtCore.QPointF(event.position())
                self._marquee_mode = mode
                self._marquee_before = list(self._selection)
                # Cycling through overlapping hits is a repeated-click gesture and would
                # fight with "add the next object I click"; only a plain click cycles.
                picked = (
                    self._pick_next_id(event.position())
                    if mode == "replace"
                    else self._pick_id(event.position())
                )
                self._select(picked, mode)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Navigation, gizmo dragging and hover feedback (section 10.3)."""
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos

        if self._navigation is not None:
            camera = self.config.camera
            if self._navigation == "zoom":
                self.camera.dolly(dy * 4.0 * float(camera.zoom_sensitivity))
            elif self._navigation == "orbit":
                self.camera.orbit(
                    -dx if camera.invert_orbit_x else dx,
                    -dy if camera.invert_orbit_y else dy,
                    speed=0.006 * float(camera.orbit_sensitivity),
                )
            else:
                pan = float(camera.pan_sensitivity)
                self.camera.pan(dx * pan, dy * pan, self.height())
            self.cameraChanged.emit()
            self.update()
            return

        if self.gizmo.dragging:
            self._apply_gizmo_drag(pos)
            return

        if self._marquee_origin is not None and (
            event.buttons() & QtCore.Qt.MouseButton.LeftButton
        ):
            self._update_marquee(pos)
            return

        idle = event.buttons() == QtCore.Qt.MouseButton.NoButton
        hoverable = idle and self.gizmo.visible and bool(self.selected_id)
        if hoverable and self.gizmo.update_hover(self._pixel(pos)):
            self.setCursor(
                QtGui.QCursor(
                    QtCore.Qt.CursorShape.OpenHandCursor
                    if self.gizmo.hover is not None
                    else QtCore.Qt.CursorShape.ArrowCursor
                )
            )
            self.update()

        # Re-pick only when the cursor has actually moved, and at most once per frame:
        # paintGL consumes the request (section 2.2).
        if idle and abs(dx) + abs(dy) >= 2.0:
            self._hover_request = QtCore.QPointF(pos)
            self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Finish navigation, or commit a gizmo drag as one command (section 10.4)."""
        if self._navigation is not None:
            pending = self._navigation_click
            origin = self._navigation_origin
            self._navigation = None
            self._navigation_click = None
            self._navigation_origin = None
            travelled = (event.position() - origin).manhattanLength() if origin is not None else 0.0
            if pending is not None and travelled <= CLICK_SLOP_PX and not self.lock_selection:
                self._select(self._pick_id(event.position()), pending)
            return
        if self.gizmo.dragging:
            self._finish_gizmo_drag()
            return
        if self._marquee_origin is not None:
            self._finish_marquee()
            return
        super().mouseReleaseEvent(event)

    def _apply_gizmo_drag(self, pos: QtCore.QPointF) -> None:
        """Solve and apply the in-progress drag, previewing it in the scene."""
        active = self.scene.get(self.selected_id or "")
        if active is None:
            return
        frame = self.gizmo.drag(
            self._pixel(pos),
            snap_mm=self.snap_step_mm if self.snap_enabled else None,
            snap_deg=self.angle_snap_deg if self.angle_snap_enabled else None,
        )
        if frame is None:
            return
        for node_id, (transform, offset) in self._solve_drag(frame).items():
            node = self.scene.get(node_id)
            if node is None:
                continue
            node.transform = transform
            node.pivot_offset = offset
        self.transformChanging.emit(active.node_id)
        self.update()

    def _solve_drag(self, frame: Any) -> dict[str, tuple[Any, Any]]:
        """The new ``(transform, pivot_offset)`` for every node the drag moves.

        The gizmo is handed whichever frame :meth:`selection_gizmo_frame` chose and hands
        back that frame moved; the difference is one rigid motion of world space, applied
        to each member. Solving against the state captured at *press* time rather than
        accumulating frame-to-frame deltas is what keeps a long drag from drifting.
        """
        states = self._drag_start_states
        if not states:
            return {}

        if self.gizmo.mode.value == "scale":
            return self._solve_scale_drag(frame)

        start = self._drag_start_frame
        if start is None:
            return {}
        delta = world_delta(start, frame)
        return {
            node_id: apply_world_delta(state, delta, self.pivot_mode)
            for node_id, state in states.items()
        }

    def _solve_scale_drag(self, frame: Any) -> dict[str, tuple[Any, Any]]:
        """Scale each selected object about its own pivot, by the ratio the gizmo reports.

        The ratio is read against the frame the gizmo *started* from, not against any
        node's own scale. Those are the same thing for a single selection and are not for
        a multi-object one, whose gizmo starts from a synthetic frame at the selection
        centre with unit scale -- taking the ratio from a node there would both mis-scale
        it and teleport it to the centre.

        Section 7.2 already forbids scaling along a rotated pivot's axes: that ordering
        produces unrepresentable shear. The same reasoning rules out scaling a selection
        about one common centre, which would shear any member rotated relative to the
        others. Each member scales about its own pivot instead, so the arrangement is
        preserved rather than silently distorted.
        """
        start = self._drag_start_frame
        if start is None:
            return {}
        base = np.asarray(start.scale, dtype=np.float64)
        ratio = np.asarray(frame.scale, dtype=np.float64) / np.where(
            np.abs(base) < 1e-12, 1.0, base
        )
        return {
            node_id: scale_about_pivot(state, ratio)
            for node_id, state in self._drag_start_states.items()
        }

    def _finish_gizmo_drag(self) -> None:
        """Hand the result to the command stack and restore the pre-drag state."""
        node = self.scene.get(self.selected_id or "")
        start = self.gizmo.cancel_drag()
        self.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
        if node is None or start is None:
            self._restore_drag_start()
            self._clear_drag_state()
            self.update()
            return

        # The widget never mutates the scene permanently: it captures the result, restores
        # the original state and hands the new one to the command stack.
        final: list[tuple[str, Any, Any]] = []
        for node_id in self._drag_start_states:
            moved = self.scene.get(node_id)
            if moved is not None:
                final.append((node_id, moved.transform.copy(), moved.pivot_offset.copy()))
        self._restore_drag_start()

        pivot_drag = self.gizmo.mode.value != "scale" and self.pivot_mode in (
            PivotMode.AFFECT_PIVOT,
            PivotMode.AFFECT_OBJECT,
        )
        if len(final) > 1:
            # One signal, one command group, one undo entry (section 0, rule 3).
            self.selectionDragFinished.emit(final)
        elif final:
            node_id, transform, offset = final[0]
            start = self._drag_start_states.get(node_id)
            # A scale about an off-origin pivot rewrites the offset too, so a plain
            # TransformCommand would drop half the result on undo.
            offset_changed = start is not None and not np.allclose(
                offset.matrix(), start.pivot_offset.matrix(), atol=1e-12
            )
            if self.pivot_mode is PivotMode.AFFECT_PIVOT and self.gizmo.mode.value != "scale":
                self.pivotDragFinished.emit(node_id, self._pivot_from(node_id, transform, offset))
            elif pivot_drag or offset_changed:
                self.objectDragFinished.emit(node_id, transform, offset)
            else:
                self.transformDragFinished.emit(node_id, transform)
        self._clear_drag_state()
        self.update()

    def _pivot_from(self, node_id: str, transform: Any, offset: Any) -> Any:
        """The world pivot frame implied by a ``(transform, offset)`` pair."""
        return pivot_world(_NodeState(transform, offset))

    def _restore_drag_start(self) -> None:
        """Put every node the drag touched back where it was before it started."""
        for node_id, state in self._drag_start_states.items():
            node = self.scene.get(node_id)
            if node is not None:
                node.transform = state.transform.copy()
                node.pivot_offset = state.pivot_offset.copy()

    def _cancel_gizmo_drag(self) -> None:
        """Right-click during a drag: put the objects back where they started."""
        node = self.scene.get(self.selected_id or "")
        start = self.gizmo.cancel_drag()
        if start is not None:
            self._restore_drag_start()
            if node is not None:
                self.transformChanging.emit(node.node_id)
        self._clear_drag_state()
        self.statusMessage.emit("Transform cancelled")
        self.update()

    def _clear_drag_state(self) -> None:
        """Forget the pre-drag snapshot."""
        self._drag_start_frame = None
        self._drag_start_states = {}

    # ------------------------------------------------------------------ marquee
    def _update_marquee(self, pos: QtCore.QPointF) -> None:
        """Show or resize the rubber band once the drag passes the click threshold."""
        origin = self._marquee_origin
        if origin is None:
            return
        if not self._marquee_active and (pos - origin).manhattanLength() <= CLICK_SLOP_PX:
            return
        self._marquee_active = True
        self._rubber_band.setGeometry(QtCore.QRectF(origin, pos).normalized().toRect())
        self._rubber_band.show()

    def _finish_marquee(self) -> None:
        """Apply the region selection, or fall through if it was only a click."""
        was_active = self._marquee_active
        rect = self._rubber_band.geometry()
        self._rubber_band.hide()
        self._marquee_origin = None
        self._marquee_active = False
        if not was_active or self.lock_selection:
            return

        hits = self.nodes_in_rect(rect)
        selection = list(self._marquee_before)
        if self._marquee_mode == "replace":
            selection = hits
        elif self._marquee_mode == "remove":
            selection = [i for i in selection if i not in set(hits)]
        else:  # toggle: a region add, since toggling a whole region is unpredictable
            selection = selection + [i for i in hits if i not in set(selection)]
        self.set_selection(selection)
        self.statusMessage.emit(
            f"Region select: {len(hits)} object(s)"
            if hits
            else "Region select: nothing in the region"
        )

    def cancel_marquee(self) -> None:
        """Abandon an in-progress region select (Escape)."""
        self._rubber_band.hide()
        self._marquee_origin = None
        self._marquee_active = False

    def nodes_in_rect(self, rect: QtCore.QRect) -> list[str]:
        """Every visible node whose projected bounds touch ``rect``, in widget pixels.

        Crossing semantics -- touching counts -- rather than full containment: the objects
        a radiographic scene most often needs selected together are a source and detector
        that stick out well past any comfortable drag, and a window-mode marquee would
        refuse all of them.

        The test is against the projected world AABB, so it is conservative: a diagonal
        thin object can be caught by a rectangle its geometry misses. That is the right
        error to make for a selection tool, and the exact per-pixel answer is already
        available through clicking, which reads the object-ID buffer.
        """
        aspect = self.width() / max(self.height(), 1)
        vp = self.camera.view_projection(aspect)
        found: list[str] = []
        for node in self.scene:
            if not node.visible:
                continue
            box = self._project_bounds(node, vp)
            if box is not None and rect.intersects(box):
                found.append(node.node_id)
        return found

    def _project_bounds(self, node: Node, vp: NDArray[np.float64]) -> QtCore.QRect | None:
        """The node's world AABB projected to a widget-pixel rectangle, or ``None``."""
        lo, hi = node.bounds_world()
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        clip = np.hstack([corners, np.ones((8, 1))]) @ np.asarray(vp, dtype=np.float64).T
        w = clip[:, 3]
        # Corners behind the eye project to nonsense. Dropping them is approximate for an
        # object straddling the near plane, which is a case a drag-select cannot be
        # precise about anyway.
        visible = w > 1e-9
        if not visible.any():
            return None
        ndc = clip[visible, :2] / w[visible, None]
        px = (ndc[:, 0] + 1.0) * 0.5 * self.width()
        py = (1.0 - ndc[:, 1]) * 0.5 * self.height()
        return QtCore.QRect(
            QtCore.QPoint(int(np.floor(px.min())), int(np.floor(py.min()))),
            QtCore.QPoint(int(np.ceil(px.max())), int(np.ceil(py.max()))),
        )

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Cursor-centred zoom."""
        steps = (event.angleDelta().y() / 120.0) * float(self.config.camera.zoom_sensitivity)
        aspect = self.width() / max(self.height(), 1)
        self.camera.zoom_at_cursor(steps, self._ndc(event.position()), aspect)
        self.cameraChanged.emit()
        self.update()

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:
        """Right-click in the viewport: select what is under the cursor, then ask.

        The menu itself is built by the main window, which owns the command stack and
        the material table; the viewport only reports where and on what.
        """
        if self._navigation is not None or self.gizmo.dragging:
            event.ignore()
            return
        node_id = self._pick_id(QtCore.QPointF(event.pos()))
        # Right-clicking inside an existing multi-selection keeps it: the menu is about to
        # offer operations on "the selection", and silently shrinking it to one object
        # first is how a user ends up deleting only a third of what they meant to.
        if node_id and not self.is_selected(node_id) and not self.lock_selection:
            self._select(node_id)
        self.contextMenuRequested.emit(event.globalPos())
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """The section 10.3 shortcut table."""
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & QtCore.Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
        alt = bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)

        modes = {
            int(QtCore.Qt.Key.Key_Q): "select",
            int(QtCore.Qt.Key.Key_W): "move",
            int(QtCore.Qt.Key.Key_E): "rotate",
            int(QtCore.Qt.Key.Key_R): "scale",
        }
        if key in modes:
            self.gizmo.set_mode(modes[key])
            self.statusMessage.emit(f"Mode: {self.gizmo_mode}")
        elif key in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
            self.deleteRequested.emit()
            return
        elif key == QtCore.Qt.Key.Key_D and ctrl:
            self.cloneRequested.emit()
            return
        elif key == QtCore.Qt.Key.Key_F2:
            self.renameRequested.emit()
            return
        elif key == QtCore.Qt.Key.Key_H and alt:
            self.visibilityRequested.emit(False)
            return
        elif key == QtCore.Qt.Key.Key_H:
            self.visibilityRequested.emit(True)
            return
        elif key == QtCore.Qt.Key.Key_Escape:
            if self.gizmo.dragging:
                self._cancel_gizmo_drag()
            elif self._marquee_active:
                self.cancel_marquee()
            elif self.selected_id:
                self._select(None)
            return
        elif key == QtCore.Qt.Key.Key_X:
            self.gizmo.space = "local" if self.gizmo.space == "world" else "world"
            self.statusMessage.emit(f"Gizmo space: {self.gizmo.space}")
        elif key == QtCore.Qt.Key.Key_Z and ctrl and shift:
            self.zoom_extents(all_objects=True)
        elif key == QtCore.Qt.Key.Key_Z and not ctrl:
            self.zoom_extents(all_objects=self.selected_id is None)
        elif key == QtCore.Qt.Key.Key_Home:
            self.zoom_extents(all_objects=True)
        elif key == QtCore.Qt.Key.Key_G:
            self.show_grid = not self.show_grid
        elif key == QtCore.Qt.Key.Key_S:
            self.snap_enabled = not self.snap_enabled
            self.statusMessage.emit(f"Snap {'on' if self.snap_enabled else 'off'}")
        elif key == QtCore.Qt.Key.Key_A and ctrl:
            self.invert_selection() if shift else self.select_all()
            return
        elif key == QtCore.Qt.Key.Key_A:
            self.angle_snap_enabled = not self.angle_snap_enabled
            self.statusMessage.emit(f"Angle snap {'on' if self.angle_snap_enabled else 'off'}")
        elif key == QtCore.Qt.Key.Key_Space:
            self.lock_selection = not self.lock_selection
            self.statusMessage.emit(f"Selection {'locked' if self.lock_selection else 'unlocked'}")
        elif key == QtCore.Qt.Key.Key_F3:
            self.shading_mode = "shaded" if self.shading_mode == "wireframe" else "wireframe"
        elif key == QtCore.Qt.Key.Key_F4:
            self.edged_faces = not self.edged_faces
        elif key == QtCore.Qt.Key.Key_T:
            self.apply_standard_view("top")
            return
        elif key == QtCore.Qt.Key.Key_L:
            self.apply_standard_view("left")
            return
        elif key == QtCore.Qt.Key.Key_F:
            self.apply_standard_view("front")
            return
        elif key == QtCore.Qt.Key.Key_P:
            self.apply_standard_view("perspective")
            return
        elif key == QtCore.Qt.Key.Key_U:
            self.set_projection(True)
            return
        else:
            super().keyPressEvent(event)
            return
        self.cameraChanged.emit()
        self.update()

    # ------------------------------------------------------------------ drag and drop
    # ------------------------------------------------------------------ drops
    @staticmethod
    def _dropped_files(mime: QtCore.QMimeData) -> list[str]:
        """Local file paths this application can open, from a drag's URL list."""
        from xraysim.core.import_policy import droppable_paths

        if not mime.hasUrls():
            return []
        local = [url.toLocalFile() for url in mime.urls() if url.isLocalFile()]
        return [str(p) for p in droppable_paths([p for p in local if p])]

    def drop_point(self, pos: QtCore.QPointF) -> NDArray[np.float64]:
        """Where an object dropped at ``pos`` should land (spec v2 section 6.6).

        ``cursor_on_surface`` uses :meth:`_pick_hits` -- the same ray query that decides
        what the cursor is hovering -- so the object seats on whatever is highlighted
        rather than on whatever a second, subtly different ray cast happened to find.
        """
        from xraysim.core.settings import settings

        # ``import.*`` is not part of the cached viewport snapshot, which covers
        # ``viewport.*`` only. A drop happens once, so a store lookup costs nothing here.
        policy = str(settings().get("import.drop_placement"))
        if policy == "world_origin":
            return np.zeros(3)
        if policy == "scene_center":
            return np.asarray(self.scene.center(), dtype=np.float64)
        if policy == "volume_origin":
            for node in self.scene:
                if isinstance(node, VolumeNode) and node.density.size:
                    lo, _hi = node.bounds_world()
                    return np.asarray(lo, dtype=np.float64)
            return np.zeros(3)

        aspect = self.width() / max(self.height(), 1)
        origin, direction = self.camera.ray_through_ndc(self._ndc(pos), aspect)
        if policy == "cursor_on_surface":
            hits = self._pick_hits(pos)
            if hits:
                return origin + direction * hits[0][0]
            # Nothing under the cursor: fall through to the grid rather than dropping the
            # object at the camera, which is what a zero distance would do.
        return self._grid_point(origin, direction)

    def _grid_point(
        self, origin: NDArray[np.float64], direction: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Where a ray crosses the active grid plane, or the orbit target if it never does."""
        axis = {"xy": 2, "xz": 1, "yz": 0}.get(str(self.config.grid.plane), 2)
        if abs(float(direction[axis])) < 1e-9:
            return np.asarray(self.camera.target, dtype=np.float64)
        distance = -float(origin[axis]) / float(direction[axis])
        if distance <= 0.0:
            # The plane is behind the camera; a negative distance would place the object
            # behind the viewer, which reads as "the drop did nothing".
            return np.asarray(self.camera.target, dtype=np.float64)
        return origin + direction * distance

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        """Accept material drags from the Material Editor, and file drops (section 6)."""
        if event.mimeData().hasFormat(MATERIAL_MIME_TYPE) or self._dropped_files(event.mimeData()):
            event.setDropAction(QtCore.Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        """Highlight the mesh the material would land on."""
        if not event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
            # A file drop lands wherever the placement policy says, so there is no target
            # to highlight; it is accepted anywhere inside the viewport.
            if self._dropped_files(event.mimeData()):
                event.setDropAction(QtCore.Qt.DropAction.CopyAction)
                event.accept()
            else:
                event.ignore()
            return
        node_id = self._pick_id(event.position())
        node = self.scene.get(node_id or "")
        # Volumes take their materials from an HU map, not from an assignment, so they
        # are not drop targets: silently reassigning one would be a lie.
        target = node_id if isinstance(node, MeshNode) else None
        if target != self._drop_target_id:
            self._drop_target_id = target
            self.update()
        if target is None:
            event.ignore()
        else:
            event.setDropAction(QtCore.Qt.DropAction.CopyAction)
            event.accept()

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:
        """Clear the drop highlight."""
        if self._drop_target_id is not None:
            self._drop_target_id = None
            self.update()
        event.accept()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        """Assign a dropped material, or import dropped files (sections 6, 10.4)."""
        target = self._drop_target_id
        self._drop_target_id = None
        self.update()

        files = self._dropped_files(event.mimeData())
        if files:
            # The widget owns no scene state: the main window turns this into commands,
            # in one undo group, exactly as it does for the Import Mesh action.
            self.filesDropped.emit(files, self.drop_point(event.position()))
            event.acceptProposedAction()
            return

        if target is None or not event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
            event.ignore()
            return
        name = bytes(event.mimeData().data(MATERIAL_MIME_TYPE).data()).decode("utf-8")
        self.materialDropped.emit(target, name)
        event.acceptProposedAction()

    # ------------------------------------------------------------------ picking
    def zoom_extents(self, all_objects: bool = False) -> None:
        """Z / Ctrl+Shift+Z -- frames the whole selection, however many objects it holds."""
        nodes = [] if all_objects else self.selected_nodes()
        if nodes:
            bounds = [n.bounds_world() for n in nodes]
            self.camera.zoom_extents(
                (
                    np.min([b[0] for b in bounds], axis=0),
                    np.max([b[1] for b in bounds], axis=0),
                )
            )
            self.update()
            return
        self.camera.zoom_extents(self.scene.bounds(renderable_only=False))
        self.update()

    def select_all(self) -> None:
        """Ctrl+A."""
        if self.lock_selection:
            return
        self.set_selection([n.node_id for n in self.scene if n.visible])
        self.statusMessage.emit(f"Selected {len(self._selection)} objects")

    def invert_selection(self) -> None:
        """Ctrl+I."""
        if self.lock_selection:
            return
        self.set_selection(
            [n.node_id for n in self.scene if n.visible and not self.is_selected(n.node_id)]
        )

    # ------------------------------------------------------------------ selection
    @property
    def selected_id(self) -> str | None:
        """The active node -- the last one added to the selection, or ``None``.

        Kept as the primary accessor because almost everything that acts on "the
        selection" acts on one object: the Modify panel, the rename box, the material
        swatch. Assigning to it replaces the whole selection, which is what a caller
        writing ``viewport.selected_id = x`` means.
        """
        return self._selection[-1] if self._selection else None

    @selected_id.setter
    def selected_id(self, node_id: str | None) -> None:
        self._selection = [node_id] if node_id else []

    @property
    def selected_ids(self) -> tuple[str, ...]:
        """The whole selection, in the order it was built, active member last."""
        return tuple(self._selection)

    def selected_nodes(self) -> list[Node]:
        """The selected nodes that still exist, in selection order."""
        return [n for n in (self.scene.get(i) for i in self._selection) if n is not None]

    def is_selected(self, node_id: str) -> bool:
        """True when ``node_id`` is part of the current selection."""
        return node_id in self._selection

    def set_selection(self, node_ids: list[str] | tuple[str, ...]) -> None:
        """Replace the selection wholesale, from the Scene Explorer or a script."""
        wanted = [i for i in dict.fromkeys(node_ids) if self.scene.get(i) is not None]
        if wanted == self._selection:
            return
        self._selection = wanted
        self._emit_selection()

    def _select(self, node_id: str | None, mode: str = "replace") -> None:
        """Apply a pick to the selection.

        ``mode`` follows the 3ds Max bindings of section 2.5: plain click replaces,
        Ctrl toggles, Alt removes. Toggling rather than merely adding on Ctrl matters --
        it is the only way to correct a mis-click without starting the selection again.
        """
        before = list(self._selection)
        if node_id is None:
            # Clicking empty space with a modifier held is a miss, not "deselect all":
            # the user was reaching for an object and the ray went past it.
            if mode == "replace":
                self._selection = []
        elif mode == "add":
            self._selection = [i for i in self._selection if i != node_id] + [node_id]
        elif mode == "remove":
            self._selection = [i for i in self._selection if i != node_id]
        elif mode == "toggle":
            if node_id in self._selection:
                self._selection = [i for i in self._selection if i != node_id]
            else:
                self._selection = [*self._selection, node_id]
        else:
            self._selection = [node_id]

        self.gizmo.hover = None
        if self._selection == before:
            self.update()
            return
        self._emit_selection()

    def _emit_selection(self) -> None:
        """Announce a selection change once, to both audiences."""
        self.selectionSetChanged.emit(list(self._selection))
        self.selectionChanged.emit(self.selected_id or "")
        self.update()

    @staticmethod
    def _selection_mode(alt: bool, ctrl: bool) -> str:
        """Modifier state to a selection mode (section 2.5)."""
        if alt:
            return "remove"
        if ctrl:
            return "toggle"
        return "replace"

    def _pick_hits(self, pos: QtCore.QPointF) -> list[tuple[float, str]]:
        """``(ray distance, node id)`` for every node under the cursor, nearest first.

        A CPU ray-AABB test against world bounds: fast, dependency-free and precise
        enough for selection in a preview. The exact per-pixel answer is available from
        the object-ID buffer, which is what hover highlighting reads.

        The distance is kept, not just the id, because drop placement needs a *point* on
        the thing under the cursor (section 6.6) and that has to be the same query --
        picking one object and seating the drop on another is the kind of disagreement
        two independent ray casts produce.
        """
        aspect = self.width() / max(self.height(), 1)
        origin, direction = self.camera.ray_through_ndc(self._ndc(pos), aspect)

        hits: list[tuple[float, str]] = []
        for node in self.scene:
            if not node.visible:
                continue
            lo, hi = node.bounds_world()
            with np.errstate(divide="ignore", invalid="ignore"):
                t0 = (lo - origin) / direction
                t1 = (hi - origin) / direction
            t_lo = np.nanmax(np.minimum(t0, t1))
            t_hi = np.nanmin(np.maximum(t0, t1))
            if t_hi >= max(t_lo, 0.0):
                hits.append((float(max(t_lo, 0.0)), node.node_id))
        hits.sort(key=lambda item: item[0])
        return hits

    def _pick_ids(self, pos: QtCore.QPointF) -> list[str]:
        """All nodes under the cursor, ordered nearest -> farthest."""
        return [node_id for _, node_id in self._pick_hits(pos)]

    def _pick_next_id(self, pos: QtCore.QPointF) -> str | None:
        """Cycle selection through all ray hits on repeated clicks.

        A single click picks the nearest hit. Repeated clicks at (roughly) the same pixel
        walk farther along that same mouse ray, wrapping back to the nearest hit.
        """
        hits = tuple(self._pick_ids(pos))
        if not hits:
            self._pick_cycle_ids = ()
            self._pick_cycle_index = -1
            self._pick_cycle_pos = None
            return None
        same_pos = (
            self._pick_cycle_pos is not None
            and (pos - self._pick_cycle_pos).manhattanLength() <= 3.0
        )
        if same_pos and hits == self._pick_cycle_ids and self.shading is self._pick_cycle_shading:
            self._pick_cycle_index = (self._pick_cycle_index + 1) % len(hits)
        else:
            self._pick_cycle_ids = hits
            self._pick_cycle_index = 0
            self._pick_cycle_pos = QtCore.QPointF(pos)
            self._pick_cycle_shading = self.shading
        return hits[self._pick_cycle_index]

    def _pick_id(self, pos: QtCore.QPointF) -> str | None:
        """The nearest node under the cursor, or ``None``."""
        hits = self._pick_ids(pos)
        return hits[0] if hits else None
