"""The 3D viewport (specification sections 10.1, 10.2, 10.5).

``moderngl`` inside a ``QOpenGLWidget``. Three shading modes:

* **Shaded** -- ordinary OpenGL lighting. Section 0.4 permits this explicitly: the
  viewport preview is *separate* from the X-ray renderer and may use a visible-light
  shading model. Nothing here feeds the physics.
* **Wireframe / edged faces** -- F3 / F4.
* **X-ray (ActiveShade)** -- the viewport switches its camera to the detector and displays
  the output of the actual X-ray renderer at interactive resolution (section 10.5).
  Objects stay selectable in this mode via the ``object_id`` AOV.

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
    compose_rigid,
    invert_rigid,
    move_pivot,
    offset_about_pivot,
    pivot_world,
    rigid_part,
    transform_about_pivot,
)
from xraysim.gui import MATERIAL_MIME_TYPE
from xraysim.gui.gizmos.transform_gizmo import TransformGizmo
from xraysim.gui.glsetup import GL_LIBRARY_CANDIDATES
from xraysim.gui.viewport.camera import Camera

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene

logger = get_logger(__name__)

VERTEX_SHADER = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_model;
in vec3 in_position;
in vec3 in_normal;
out vec3 v_normal;
out vec3 v_world;
void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world = world.xyz;
    v_normal = mat3(u_model) * in_normal;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330
uniform vec3 u_color;
uniform vec3 u_eye;
uniform float u_alpha;
uniform int u_selected;
in vec3 v_normal;
in vec3 v_world;
out vec4 f_color;
void main() {
    vec3 n = normalize(v_normal);
    vec3 view = normalize(u_eye - v_world);
    // Two-sided headlight plus a little rim, so unlit interiors stay readable.
    float ndl = abs(dot(n, view));
    float rim = pow(1.0 - ndl, 3.0) * 0.35;
    vec3 base = u_color * (0.35 + 0.65 * ndl) + rim;
    if (u_selected == 1) {
        base = mix(base, vec3(1.0, 0.62, 0.15), 0.45);
    } else if (u_selected == 2) {
        base = mix(base, vec3(0.30, 0.85, 0.45), 0.55);
    }
    f_color = vec4(base, u_alpha);
}
"""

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

IMAGE_VERTEX = """
#version 330
uniform vec2 u_scale;
in vec2 in_position;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_position * u_scale, 0.0, 1.0);
}
"""

IMAGE_FRAGMENT = """
#version 330
uniform sampler2D u_image;
uniform int u_invert;
in vec2 v_uv;
out vec4 f_color;
void main() {
    float v = texture(u_image, v_uv).r;
    if (u_invert == 1) { v = 1.0 - v; }
    f_color = vec4(v, v, v, 1.0);
}
"""

GIZMO_OVERLAY_ALPHA = 0.30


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
    """Viewport shading modes (section 10.2)."""

    SHADED = "Shaded"
    WIREFRAME = "Wireframe"
    XRAY = "X-ray (ActiveShade)"


class GLViewport(QOpenGLWidget):
    """The main 3D viewport widget."""

    selectionChanged = QtCore.Signal(str)
    transformChanging = QtCore.Signal(str)
    """Emitted continuously during a gizmo drag, for real-time ActiveShade."""

    transformDragFinished = QtCore.Signal(str, object)
    cameraChanged = QtCore.Signal()
    statusMessage = QtCore.Signal(str)
    contextMenuRequested = QtCore.Signal(object)
    materialDropped = QtCore.Signal(str, str)
    deleteRequested = QtCore.Signal()
    cloneRequested = QtCore.Signal()
    renameRequested = QtCore.Signal()
    visibilityRequested = QtCore.Signal(bool)
    """``True`` hides the selection, ``False`` unhides everything."""

    pivotDragFinished = QtCore.Signal(str, object)
    """"Affect Pivot Only" drag: the new pivot frame in world space."""

    objectDragFinished = QtCore.Signal(str, object, object)
    """"Affect Object Only" drag: the new ``(transform, pivot_offset)`` pair."""

    def __init__(self, scene: Scene, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.scene = scene
        self.camera = Camera()
        self.shading = ShadingMode.SHADED
        self.show_grid = True
        self.edged_faces = False
        self.selected_id: str | None = None
        self.lock_selection = False
        self.snap_enabled = False
        self.angle_snap_enabled = False
        self.snap_step_mm = 10.0
        self.angle_snap_deg = 5.0
        self.xray_invert = False
        self.pivot_mode: PivotMode = PivotMode.NORMAL
        """Which frame the gizmo edits (spec v2 section 7.3)."""

        self.gizmo = TransformGizmo()
        self._drag_start_transform: Any = None
        self._drag_start_offset: Any = None

        self._ctx: Any = None
        self._prog: Any = None
        self._flat: Any = None
        self._image_prog: Any = None
        self._mesh_cache: dict[str, Any] = {}
        self._grid_vao: Any = None
        self._image_texture: Any = None
        self._image_vao: Any = None
        self._xray_image: NDArray[np.float64] | None = None
        self._xray_object_id: NDArray[np.int32] | None = None
        self._xray_object_ids: list[str] = []
        self._gl_error: str | None = None
        self._qt_fbo: Any = None
        self.renderer_name: str = ""

        self._last_pos = QtCore.QPointF()
        self._navigation: str | None = None
        self._drop_target_id: str | None = None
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

    # ------------------------------------------------------------------ modes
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
        if not parts:
            self._badge.hide()
            return
        self._badge.setText("   ".join(parts))
        self._badge.adjustSize()
        self._badge.move(8, self.height() - self._badge.height() - 8)
        self._badge.show()
        self._badge.raise_()

    def _preview_badge_text(self) -> str:
        """Placeholder for the volume-preview badge of section 3.7."""
        return ""

    def set_projection(self, orthographic: bool) -> None:
        """Switch between perspective and orthographic projection without moving the camera."""
        if self.camera.orthographic == orthographic:
            self._sync_projection_combo()
            return
        self.camera.orthographic = bool(orthographic)
        self._sync_projection_combo()
        kind = "Orthographic" if self.camera.orthographic else "Perspective"
        self.statusMessage.emit(f"Projection: {kind}")
        self.cameraChanged.emit()
        self.update()

    def apply_standard_view(self, name: str) -> None:
        """Named camera view (T/L/F/P); syncs the projection combo with Max-style defaults."""
        self.camera.set_standard_view(name)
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
            self._prog = self._ctx.program(
                vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER
            )
            self._flat = self._ctx.program(
                vertex_shader=FLAT_VERTEX, fragment_shader=FLAT_FRAGMENT
            )
            self._image_prog = self._ctx.program(
                vertex_shader=IMAGE_VERTEX, fragment_shader=IMAGE_FRAGMENT
            )
            self._build_grid()
            self._build_image_quad()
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

    def _build_grid(self) -> None:
        """Construction grid on the LPS XY plane, with highlighted axes."""
        lines: list[list[float]] = []
        extent = 500.0
        step = 50.0
        n = int(extent / step)
        for i in range(-n, n + 1):
            c = i * step
            major = i == 0
            colour = [0.45, 0.45, 0.45] if major else [0.27, 0.27, 0.27]
            x_colour = [0.55, 0.25, 0.25] if major else colour
            y_colour = [0.25, 0.55, 0.25] if major else colour
            lines += [[-extent, c, 0.0, *x_colour], [extent, c, 0.0, *x_colour]]
            lines += [[c, -extent, 0.0, *y_colour], [c, extent, 0.0, *y_colour]]
        data = np.asarray(lines, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(data.tobytes())
        self._grid_vao = self._ctx.vertex_array(
            self._flat, [(vbo, "3f 3f", "in_position", "in_color")]
        )

    def _build_image_quad(self) -> None:
        """Full-screen quad for the X-ray (ActiveShade) mode."""
        quad = np.array(
            [-1, -1, 0, 1,  1, -1, 1, 1,  -1, 1, 0, 0,  1, 1, 1, 0], dtype=np.float32
        )
        vbo = self._ctx.buffer(quad.tobytes())
        self._image_vao = self._ctx.vertex_array(
            self._image_prog, [(vbo, "2f 2f", "in_position", "in_uv")]
        )

    def _mesh_buffers(self, node: MeshNode) -> Any:
        """Upload (and cache) a mesh's vertex/normal buffers."""
        key = f"{node.node_id}:{node.faces.shape[0]}"
        cached = self._mesh_cache.get(key)
        if cached is not None:
            return cached

        v = np.asarray(node.vertices, dtype=np.float32)
        f = np.asarray(node.faces, dtype=np.int32)
        tri = v[f]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(lengths, 1e-12)
        normals = np.repeat(normals, 3, axis=0).astype(np.float32)
        positions = tri.reshape(-1, 3).astype(np.float32)
        data = np.hstack([positions, normals]).ravel()

        vbo = self._ctx.buffer(data.tobytes())
        vao = self._ctx.vertex_array(
            self._prog, [(vbo, "3f 3f", "in_position", "in_normal")]
        )
        self._mesh_cache[key] = vao
        return vao

    def invalidate_mesh_cache(self, node_id: str | None = None) -> None:
        """Drop cached GL buffers after a geometry change."""
        if node_id is None:
            self._mesh_cache.clear()
        else:
            for key in [k for k in self._mesh_cache if k.startswith(f"{node_id}:")]:
                del self._mesh_cache[key]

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
        import moderngl

        if self._ctx is None:
            self._paint_gl_error()
            return

        # A QOpenGLWidget does NOT render into the default framebuffer: Qt gives each
        # widget its own FBO and composites them. moderngl defaults to framebuffer 0, so
        # without this every draw call lands somewhere Qt never shows and the viewport is
        # simply black -- with no error anywhere, because nothing actually failed.
        if self._qt_fbo is None:
            self._qt_fbo = self._ctx.detect_framebuffer(self.defaultFramebufferObject())
        self._qt_fbo.use()

        self._ctx.clear(0.16, 0.16, 0.17, 1.0)

        if self.shading is ShadingMode.XRAY:
            self._draw_xray()
            return

        aspect = self.width() / max(self.height(), 1)
        vp = self.camera.view_projection(aspect).astype(np.float32)

        if self.show_grid:
            self._flat["u_mvp"].write(vp.T.tobytes())
            self._flat["u_alpha"].value = 0.85
            self._grid_vao.render(moderngl.LINES)

        wireframe = self.shading is ShadingMode.WIREFRAME
        self._ctx.wireframe = wireframe

        for node in self.scene:
            if not node.visible:
                continue
            if isinstance(node, MeshNode) and node.n_triangles:
                self._draw_mesh(node, vp)
            elif isinstance(node, VolumeNode) and node.density.size:
                self._draw_volume_box(node, vp)
            elif isinstance(node, (SourceNode, DetectorNode)):
                self._draw_gadget(node, vp)

        if self.edged_faces and not wireframe:
            self._ctx.wireframe = True
            for node in self.scene:
                if isinstance(node, MeshNode) and node.visible and node.n_triangles:
                    self._draw_mesh(node, vp, edge_pass=True)
            self._ctx.wireframe = False

        self._ctx.wireframe = False
        self._draw_gizmo(vp)
        self._draw_view_cube(aspect)

    def _draw_mesh(self, node: MeshNode, vp: NDArray[np.float32], edge_pass: bool = False) -> None:
        """Draw one mesh with the preview shader."""
        import moderngl

        vao = self._mesh_buffers(node)
        model = node.transform.matrix().astype(np.float32)
        mvp = (vp @ model).astype(np.float32)

        material = self.scene.materials[node.material_index]
        colour = (
            np.array([0.6, 0.6, 0.6], dtype=np.float32)
            if edge_pass
            else np.array(material.color, dtype=np.float32)
        )

        highlight = 0
        if node.node_id == self._drop_target_id:
            highlight = 2
        elif node.node_id == self.selected_id:
            highlight = 1

        self._prog["u_mvp"].write(mvp.T.tobytes())
        self._prog["u_model"].write(model.T.tobytes())
        self._prog["u_color"].value = tuple(float(c) for c in colour)
        self._prog["u_eye"].value = tuple(float(c) for c in self.camera.eye)
        self._prog["u_alpha"].value = 1.0
        self._prog["u_selected"].value = 0 if edge_pass else highlight
        vao.render(moderngl.TRIANGLES)

    def _draw_volume_box(self, node: VolumeNode, vp: NDArray[np.float32]) -> None:
        """Volumes are shown as a wireframe bounding box in the preview."""
        lo, hi = node.bounds_local()
        self._draw_box(lo, hi, node.transform.matrix(), vp, (0.35, 0.6, 0.85),
                       selected=node.node_id == self.selected_id)

    def _draw_gadget(self, node: Any, vp: NDArray[np.float32]) -> None:
        """Source and detector are drawn as simple wire gadgets."""
        lo, hi = node.bounds_local()
        colour = (0.95, 0.8, 0.3) if isinstance(node, SourceNode) else (0.5, 0.85, 0.9)
        self._draw_box(lo, hi, node.transform.matrix(), vp, colour,
                       selected=node.node_id == self.selected_id)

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
            (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
            (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
        ]
        rgb = (1.0, 0.62, 0.15) if selected else colour
        data = []
        for a, b in edges:
            data += [*world[a], *rgb, *world[b], *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(
            self._flat, [(vbo, "3f 3f", "in_position", "in_color")]
        )
        self._flat["u_mvp"].write(vp.T.tobytes())
        self._flat["u_alpha"].value = 1.0
        vao.render(moderngl.LINES)
        vbo.release()

    def gizmo_frame(self, node: Node) -> Any:
        """The frame the gizmo manipulates, given the current pivot mode.

        Move and rotate act on the **pivot frame**, which is the whole point of pivots:
        rotating about a pivot placed on the beam isocenter spins anatomy in place instead
        of sweeping it across the detector.

        Scale is the exception and acts on the object's own frame. Scaling about a rotated
        pivot is precisely the ``S . R`` ordering that produces shear, which no TRS
        decomposition can hold; section 7.2 requires that be decided rather than left
        ambiguous, and this is the decision.
        """
        if self.gizmo.mode.value == "scale":
            return node.transform
        if self.pivot_mode is PivotMode.AFFECT_OBJECT:
            return rigid_part(node.transform)
        return pivot_world(node)

    def _draw_gizmo(self, vp: NDArray[np.float32]) -> None:
        """Draw the transform gizmo on top of the scene (section 10.3)."""
        import moderngl

        node = self.scene.get(self.selected_id or "")
        if node is None or not self.gizmo.visible:
            return
        self._draw_pivots(vp)
        self.gizmo.configure(
            self.gizmo_frame(node), self.camera, self.width(), self.height()
        )
        geometry = self.gizmo.geometry()

        self._ctx.disable(moderngl.DEPTH_TEST)
        self._flat["u_mvp"].write(vp.T.tobytes())
        for data, mode, alpha in (
            (geometry.overlay, moderngl.TRIANGLES, GIZMO_OVERLAY_ALPHA),
            (geometry.triangles, moderngl.TRIANGLES, 1.0),
            (geometry.lines, moderngl.LINES, 1.0),
        ):
            if data.size == 0:
                continue
            vbo = self._ctx.buffer(np.ascontiguousarray(data).tobytes())
            vao = self._ctx.vertex_array(
                self._flat, [(vbo, "3f 3f", "in_position", "in_color")]
            )
            self._flat["u_alpha"].value = alpha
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

        from xraysim.core.settings import settings

        store = settings()
        policy = str(store.get("viewport.helpers.show_pivots"))
        if policy == "never" and self.pivot_mode is PivotMode.NORMAL:
            return
        size_px = float(store.get("viewport.helpers.pivot_size_px"))

        nodes = (
            list(self.scene)
            if policy == "always"
            else [n for n in self.scene if n.node_id == self.selected_id]
        )
        data: list[float] = []
        for node in nodes:
            if not node.visible:
                continue
            frame = pivot_world(node)
            scale = self.camera.world_per_pixel(frame.translation, self.height()) * size_px
            basis = frame.matrix()[:3, :3]
            origin = frame.translation
            active = self.pivot_mode is not PivotMode.NORMAL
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
        if not data:
            return
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        self._ctx.disable(moderngl.DEPTH_TEST)
        self._flat["u_mvp"].write(vp.T.tobytes())
        self._flat["u_alpha"].value = 1.0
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
        vao = self._ctx.vertex_array(
            self._flat, [(vbo, "3f 3f", "in_position", "in_color")]
        )
        self._ctx.disable(moderngl.DEPTH_TEST)
        self._flat["u_mvp"].write(np.eye(4, dtype=np.float32).tobytes())
        self._flat["u_alpha"].value = 1.0
        vao.render(moderngl.LINES)
        self._ctx.enable(moderngl.DEPTH_TEST)
        vbo.release()

    @property
    def gl_available(self) -> bool:
        """True when a GL context was created successfully."""
        return self._ctx is not None

    # ------------------------------------------------------------------ ActiveShade
    def set_xray_image(
        self,
        image: NDArray[np.float64],
        object_id: NDArray[np.int32] | None = None,
        object_ids: list[str] | None = None,
    ) -> None:
        """Supply the latest X-ray render for ActiveShade mode.

        The ``object_id`` AOV comes along so clicking in X-ray mode selects the object
        the ray actually hit rather than whatever bounding box the preview camera
        happens to line up with (section 10.5).
        """
        self._xray_image = np.asarray(image, dtype=np.float64)
        self._xray_object_id = None if object_id is None else np.asarray(object_id)
        self._xray_object_ids = list(object_ids or [])
        if self.shading is ShadingMode.XRAY:
            self.update()

    def _xray_fit(self, image_shape: tuple[int, int]) -> tuple[float, float]:
        """Scale factors that letterbox the render into the widget without distortion.

        The detector's *physical* aspect ratio is used where it is known, so a panel with
        non-square pixels still displays with the right proportions.
        """
        height, width = image_shape
        image_aspect = width / max(height, 1)
        node = self.scene.detector_node
        if node is not None and node.detector is not None:
            size = node.detector.size_mm
            if size[1] > 0:
                image_aspect = float(size[0]) / float(size[1])
        widget_aspect = self.width() / max(self.height(), 1)
        if image_aspect >= widget_aspect:
            return 1.0, widget_aspect / image_aspect
        return image_aspect / widget_aspect, 1.0

    def _draw_xray(self) -> None:
        """Blit the X-ray render as an aspect-correct textured quad."""
        if self._xray_image is None or self._ctx is None:
            return
        img = self._xray_image
        # Percentile rather than min/max: one saturated pixel must not flatten the whole
        # preview, which is exactly what happens on a scene with a small metal object.
        sample = img[::4, ::4] if img.size > 65536 else img
        lo, hi = (float(v) for v in np.percentile(sample, [0.5, 99.5]))
        normalised = np.clip((img - lo) / max(hi - lo, 1e-12), 0.0, 1.0).astype(np.float32)
        h, w = normalised.shape

        if self._image_texture is None or self._image_texture.size != (w, h):
            if self._image_texture is not None:
                self._image_texture.release()
            self._image_texture = self._ctx.texture((w, h), 1, dtype="f4")
            self._image_texture.filter = (0x2601, 0x2601)  # GL_LINEAR
        self._image_texture.write(np.ascontiguousarray(normalised).tobytes())
        self._image_texture.use(0)
        self._image_prog["u_image"].value = 0
        self._image_prog["u_scale"].value = self._xray_fit(normalised.shape)
        self._image_prog["u_invert"].value = 1 if self.xray_invert else 0
        self._image_vao.render(mode=5)  # GL_TRIANGLE_STRIP

    def _xray_pixel(self, pos: QtCore.QPointF) -> tuple[int, int] | None:
        """Widget position to a pixel in the displayed render, or ``None`` if outside."""
        if self._xray_object_id is None:
            return None
        height, width = self._xray_object_id.shape
        scale_x, scale_y = self._xray_fit((height, width))
        ndc_x = (2.0 * pos.x() / max(self.width(), 1) - 1.0) / scale_x
        ndc_y = (1.0 - 2.0 * pos.y() / max(self.height(), 1)) / scale_y
        if abs(ndc_x) > 1.0 or abs(ndc_y) > 1.0:
            return None
        col = int((ndc_x + 1.0) * 0.5 * width)
        row = int((1.0 - ndc_y) * 0.5 * height)
        return min(max(row, 0), height - 1), min(max(col, 0), width - 1)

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
    def _navigation_action(
        button: QtCore.Qt.MouseButton, alt: bool, ctrl: bool
    ) -> str | None:
        """Map a press to a navigation action, or ``None`` for a scene interaction.

        Resolved once on press and remembered for the whole drag: deriving it afresh on
        every move event means letting go of Alt halfway through an orbit silently turns
        it into a pan.
        """
        if button is QtCore.Qt.MouseButton.MiddleButton:
            if alt and ctrl:
                return "zoom"
            return "orbit" if alt else "pan"
        if button is QtCore.Qt.MouseButton.LeftButton and alt:
            return "zoom" if ctrl else "orbit"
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
            self._navigation = navigation
            return

        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            node = self.scene.get(self.selected_id or "")
            if node is not None and self.gizmo.visible:
                handle = self.gizmo.pick(self._pixel(event.position()))
                if handle is not None and self.gizmo.begin_drag(
                    handle, self._pixel(event.position()), self.gizmo_frame(node)
                ):
                    # Both halves of the node's state are remembered: a pivot-mode drag
                    # rewrites the offset rather than the transform, and cancelling has to
                    # restore whichever one moved.
                    self._drag_start_transform = node.transform.copy()
                    self._drag_start_offset = node.pivot_offset.copy()
                    self.statusMessage.emit(
                        f"{self.gizmo_mode.capitalize()} {handle.label}"
                        + (f" [{self.pivot_mode.label}]" if self.pivot_mode
                           is not PivotMode.NORMAL else "")
                    )
                    self.update()
                    return
            if not self.lock_selection:
                self._select(self._pick_next_id(event.position()))
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Navigation, gizmo dragging and hover feedback (section 10.3)."""
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos

        if self._navigation is not None:
            if self._navigation == "zoom":
                self.camera.dolly(dy * 4.0)
            elif self._navigation == "orbit":
                self.camera.orbit(dx, dy)
            else:
                self.camera.pan(dx, dy, self.height())
            self.cameraChanged.emit()
            self.update()
            return

        if self.gizmo.dragging:
            self._apply_gizmo_drag(pos)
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

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Finish navigation, or commit a gizmo drag as one command (section 10.4)."""
        if self._navigation is not None:
            self._navigation = None
            return
        if self.gizmo.dragging:
            self._finish_gizmo_drag()
            return
        super().mouseReleaseEvent(event)

    def _apply_gizmo_drag(self, pos: QtCore.QPointF) -> None:
        """Solve and apply the in-progress drag, previewing it in the scene."""
        node = self.scene.get(self.selected_id or "")
        if node is None:
            return
        frame = self.gizmo.drag(
            self._pixel(pos),
            snap_mm=self.snap_step_mm if self.snap_enabled else None,
            snap_deg=self.angle_snap_deg if self.angle_snap_enabled else None,
        )
        if frame is None:
            return
        self._apply_frame(node, frame)
        self.transformChanging.emit(node.node_id)
        self.update()

    def _apply_frame(self, node: Node, frame: Any) -> None:
        """Turn the gizmo's new frame into the node state the current pivot mode implies.

        The gizmo is handed whichever frame :meth:`gizmo_frame` chose and hands back that
        frame moved. Converting once, here, is what keeps the three pivot modes from
        turning into three parallel drag implementations.
        """
        if self.gizmo.mode.value == "scale":
            node.transform = frame
            return

        start_transform = self._drag_start_transform or node.transform
        start_offset = self._drag_start_offset or node.pivot_offset
        start_node = _NodeState(start_transform, start_offset)

        if self.pivot_mode is PivotMode.AFFECT_OBJECT:
            delta = compose_rigid(invert_rigid(rigid_part(start_transform)), rigid_part(frame))
            node.transform, node.pivot_offset = offset_about_pivot(start_node, delta)
            return

        start_pivot = pivot_world(start_node)
        delta = compose_rigid(invert_rigid(start_pivot), rigid_part(frame))
        if self.pivot_mode is PivotMode.AFFECT_PIVOT:
            node.pivot_offset = move_pivot(start_node, delta)
            node.transform = start_transform.copy()
        else:
            node.transform = transform_about_pivot(start_node, delta)

    def _finish_gizmo_drag(self) -> None:
        """Hand the result to the command stack and restore the pre-drag state."""
        node = self.scene.get(self.selected_id or "")
        start = self.gizmo.cancel_drag()
        self.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
        if node is None or start is None:
            self._clear_drag_state()
            self.update()
            return

        # The widget never mutates the scene permanently: it restores the original state
        # and hands the new one to the command stack.
        final_transform = node.transform.copy()
        final_offset = node.pivot_offset.copy()
        node.transform = (self._drag_start_transform or final_transform).copy()
        node.pivot_offset = (self._drag_start_offset or final_offset).copy()

        if self.pivot_mode is PivotMode.AFFECT_PIVOT and self.gizmo.mode.value != "scale":
            node.pivot_offset = final_offset
            pivot = pivot_world(node)
            node.pivot_offset = (self._drag_start_offset or final_offset).copy()
            self.pivotDragFinished.emit(node.node_id, pivot)
        elif self.pivot_mode is PivotMode.AFFECT_OBJECT and self.gizmo.mode.value != "scale":
            self.objectDragFinished.emit(node.node_id, final_transform, final_offset)
        else:
            self.transformDragFinished.emit(node.node_id, final_transform)
        self._clear_drag_state()
        self.update()

    def _cancel_gizmo_drag(self) -> None:
        """Right-click during a drag: put the object back where it started."""
        node = self.scene.get(self.selected_id or "")
        start = self.gizmo.cancel_drag()
        if node is not None and start is not None:
            node.transform = (self._drag_start_transform or node.transform).copy()
            node.pivot_offset = (self._drag_start_offset or node.pivot_offset).copy()
            self.transformChanging.emit(node.node_id)
        self._clear_drag_state()
        self.statusMessage.emit("Transform cancelled")
        self.update()

    def _clear_drag_state(self) -> None:
        """Forget the pre-drag snapshot."""
        self._drag_start_transform = None
        self._drag_start_offset = None

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Cursor-centred zoom."""
        steps = event.angleDelta().y() / 120.0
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
        if node_id and node_id != self.selected_id and not self.lock_selection:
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
        elif key == QtCore.Qt.Key.Key_A:
            self.angle_snap_enabled = not self.angle_snap_enabled
            self.statusMessage.emit(
                f"Angle snap {'on' if self.angle_snap_enabled else 'off'}"
            )
        elif key == QtCore.Qt.Key.Key_Space:
            self.lock_selection = not self.lock_selection
            self.statusMessage.emit(
                f"Selection {'locked' if self.lock_selection else 'unlocked'}"
            )
        elif key == QtCore.Qt.Key.Key_F3:
            self.shading = (
                ShadingMode.SHADED if self.shading is ShadingMode.WIREFRAME
                else ShadingMode.WIREFRAME
            )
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
    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        """Accept material drags from the Material Editor."""
        if event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
            event.setDropAction(QtCore.Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        """Highlight the mesh the material would land on."""
        if not event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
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
        """Assign the dropped material to the highlighted mesh."""
        target = self._drop_target_id
        self._drop_target_id = None
        self.update()
        if target is None or not event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
            event.ignore()
            return
        name = bytes(event.mimeData().data(MATERIAL_MIME_TYPE).data()).decode("utf-8")
        self.materialDropped.emit(target, name)
        event.acceptProposedAction()

    # ------------------------------------------------------------------ picking
    def zoom_extents(self, all_objects: bool = False) -> None:
        """Z / Ctrl+Shift+Z."""
        if not all_objects and self.selected_id:
            node = self.scene.get(self.selected_id)
            if node is not None:
                self.camera.zoom_extents(node.bounds_world())
                self.update()
                return
        self.camera.zoom_extents(self.scene.bounds(renderable_only=False))
        self.update()

    def _select(self, node_id: str | None) -> None:
        """Set the selection and tell the rest of the UI."""
        self.selected_id = node_id
        self.gizmo.hover = None
        self.selectionChanged.emit(node_id or "")
        self.update()

    def _pick_ids(self, pos: QtCore.QPointF) -> list[str]:
        """All nodes under the cursor, ordered nearest -> farthest.

        In X-ray mode this reads the ``object_id`` AOV, which is exact. Otherwise it is
        a CPU ray-AABB test against world bounds: fast, dependency-free and precise
        enough for selection in a preview.
        """
        if self.shading is ShadingMode.XRAY:
            node_id = self._pick_xray(pos)
            return [node_id] if node_id else []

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
                hits.append((float(t_lo), node.node_id))
        hits.sort(key=lambda item: item[0])
        return [node_id for _, node_id in hits]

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
        if (
            same_pos
            and hits == self._pick_cycle_ids
            and self.shading is self._pick_cycle_shading
        ):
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

    def _pick_xray(self, pos: QtCore.QPointF) -> str | None:
        """Selection in ActiveShade mode, from the ``object_id`` AOV (section 10.5)."""
        pixel = self._xray_pixel(pos)
        if pixel is None or self._xray_object_id is None:
            return None
        index = int(self._xray_object_id[pixel])
        if 0 <= index < len(self._xray_object_ids):
            return self._xray_object_ids[index]
        return None
