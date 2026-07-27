"""The 3D viewport (specification sections 10.1, 10.2, 10.5).

``moderngl`` inside a ``QOpenGLWidget``. Three shading modes:

* **Shaded** -- ordinary OpenGL lighting. Section 0.4 permits this explicitly: the
  viewport preview is *separate* from the X-ray renderer and may use a visible-light
  shading model. Nothing here feeds the physics.
* **Wireframe / edged faces** -- F3 / F4.
* **X-ray (ActiveShade)** -- the viewport switches its camera to the detector and displays
  the output of the actual X-ray renderer at interactive resolution (section 10.5).
  Objects stay selectable in this mode via the ``object_id`` AOV.

Navigation follows the 3ds Max scheme of section 10.3.
"""

from __future__ import annotations

import enum
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import DetectorNode, MeshNode, SourceNode, VolumeNode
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
in vec2 in_position;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_position, 0.0, 1.0);
}
"""

IMAGE_FRAGMENT = """
#version 330
uniform sampler2D u_image;
in vec2 v_uv;
out vec4 f_color;
void main() {
    float v = texture(u_image, v_uv).r;
    f_color = vec4(v, v, v, 1.0);
}
"""


class ShadingMode(enum.Enum):
    """Viewport shading modes (section 10.2)."""

    SHADED = "Shaded"
    WIREFRAME = "Wireframe"
    XRAY = "X-ray (ActiveShade)"


class GLViewport(QOpenGLWidget):
    """The main 3D viewport widget."""

    selectionChanged = QtCore.Signal(str)
    transformDragFinished = QtCore.Signal(str, object)
    cameraChanged = QtCore.Signal()
    statusMessage = QtCore.Signal(str)

    def __init__(self, scene: Scene, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.scene = scene
        self.camera = Camera()
        self.shading = ShadingMode.SHADED
        self.show_grid = True
        self.edged_faces = False
        self.selected_id: str | None = None
        self.lock_selection = False
        self.gizmo_mode = "select"
        self.snap_enabled = False
        self.angle_snap_enabled = False
        self.snap_step_mm = 10.0
        self.angle_snap_deg = 5.0

        self._ctx: Any = None
        self._prog: Any = None
        self._flat: Any = None
        self._image_prog: Any = None
        self._mesh_cache: dict[str, Any] = {}
        self._grid_vao: Any = None
        self._image_texture: Any = None
        self._image_vao: Any = None
        self._xray_image: NDArray[np.float64] | None = None
        self._gl_error: str | None = None
        self._qt_fbo: Any = None
        self.renderer_name: str = ""

        self._last_pos = QtCore.QPointF()
        self._dragging = False
        self._drag_axis: int | None = None
        self._drag_start_transform: Any = None

        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)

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
        import moderngl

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
        del moderngl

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

        if self.selected_id and self.gizmo_mode in ("move", "rotate", "scale"):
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

        self._prog["u_mvp"].write(mvp.T.tobytes())
        self._prog["u_model"].write(model.T.tobytes())
        self._prog["u_color"].value = tuple(float(c) for c in colour)
        self._prog["u_eye"].value = tuple(float(c) for c in self.camera.eye)
        self._prog["u_alpha"].value = 1.0
        self._prog["u_selected"].value = 1 if node.node_id == self.selected_id else 0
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

    def _draw_gizmo(self, vp: NDArray[np.float32]) -> None:
        """Screen-space-constant transform gizmo with axis handles (section 10.3)."""
        import moderngl

        node = self.scene.get(self.selected_id or "")
        if node is None:
            return
        origin = node.transform.translation
        # Constant screen size: scale by distance to the camera.
        scale = 0.12 * float(np.linalg.norm(self.camera.eye - origin))
        axes = np.eye(3) * scale
        colours = [(0.85, 0.25, 0.25), (0.3, 0.8, 0.3), (0.3, 0.5, 0.9)]

        data = []
        for i in range(3):
            rgb = colours[i]
            if self.gizmo_mode == "rotate":
                # Ring in the plane normal to this axis.
                normal = np.zeros(3)
                normal[i] = 1.0
                basis_a = np.roll(normal, 1)
                basis_b = np.cross(normal, basis_a)
                for k in range(48):
                    t0 = 2 * np.pi * k / 48
                    t1 = 2 * np.pi * (k + 1) / 48
                    p0 = origin + scale * (np.cos(t0) * basis_a + np.sin(t0) * basis_b)
                    p1 = origin + scale * (np.cos(t1) * basis_a + np.sin(t1) * basis_b)
                    data += [*p0, *rgb, *p1, *rgb]
            else:
                data += [*origin, *rgb, *(origin + axes[i]), *rgb]
                if self.gizmo_mode == "move":
                    # Plane handles, as in Max.
                    j = (i + 1) % 3
                    a = origin + axes[i] * 0.35
                    b = a + axes[j] * 0.35
                    c = origin + axes[j] * 0.35
                    data += [*a, *rgb, *b, *rgb, *b, *rgb, *c, *rgb]

        arr = np.asarray(data, dtype=np.float32).ravel()
        if arr.size == 0:
            return
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(
            self._flat, [(vbo, "3f 3f", "in_position", "in_color")]
        )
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

    def set_xray_image(self, image: NDArray[np.float64]) -> None:
        """Supply the latest X-ray render for ActiveShade mode."""
        self._xray_image = np.asarray(image, dtype=np.float64)
        self.update()

    def _draw_xray(self) -> None:
        """Blit the X-ray render as a full-screen textured quad."""
        if self._xray_image is None or self._ctx is None:
            return
        img = self._xray_image
        lo, hi = float(img.min()), float(img.max())
        normalised = ((img - lo) / max(hi - lo, 1e-12)).astype(np.float32)
        h, w = normalised.shape

        if self._image_texture is None or self._image_texture.size != (w, h):
            if self._image_texture is not None:
                self._image_texture.release()
            self._image_texture = self._ctx.texture((w, h), 1, dtype="f4")
            self._image_texture.filter = (0x2600, 0x2600)  # GL_NEAREST
        self._image_texture.write(np.ascontiguousarray(normalised).tobytes())
        self._image_texture.use(0)
        self._image_prog["u_image"].value = 0
        self._image_vao.render(mode=5)  # GL_TRIANGLE_STRIP

    # ------------------------------------------------------------------ input
    def _ndc(self, pos: QtCore.QPointF) -> tuple[float, float]:
        """Convert widget coordinates to normalised device coordinates."""
        return (
            2.0 * pos.x() / max(self.width(), 1) - 1.0,
            1.0 - 2.0 * pos.y() / max(self.height(), 1),
        )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Begin navigation, selection or a gizmo drag."""
        self._last_pos = event.position()

        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            if self.gizmo_mode in ("move", "rotate", "scale") and self.selected_id:
                self._drag_axis = self._pick_gizmo_axis(event.position())
                if self._drag_axis is not None:
                    node = self.scene.get(self.selected_id)
                    if node is not None:
                        self._drag_start_transform = node.transform.copy()
                        self._dragging = True
                        return
            if not self.lock_selection:
                self._pick(event.position())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Navigation and gizmo dragging (section 10.3)."""
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos

        buttons = event.buttons()
        mods = event.modifiers()
        alt = bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)
        ctrl = bool(mods & QtCore.Qt.KeyboardModifier.ControlModifier)

        if self._dragging and self._drag_axis is not None:
            self._apply_gizmo_drag(dx, dy)
            self.update()
            return

        if buttons & QtCore.Qt.MouseButton.MiddleButton:
            if alt and ctrl:
                self.camera.dolly(dy * 4.0)
            elif alt:
                self.camera.orbit(dx, dy)
            else:
                self.camera.pan(dx, dy, self.height())
            self.cameraChanged.emit()
            self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Finish a gizmo drag, emitting one coalesced command (section 10.4)."""
        if self._dragging and self.selected_id:
            node = self.scene.get(self.selected_id)
            if node is not None:
                # The widget never mutates the scene permanently: it restores the
                # original transform and hands the new one to the command stack.
                final = node.transform.copy()
                if self._drag_start_transform is not None:
                    node.transform = self._drag_start_transform
                self.transformDragFinished.emit(self.selected_id, final)
        self._dragging = False
        self._drag_axis = None
        self._drag_start_transform = None
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Cursor-centred zoom."""
        steps = event.angleDelta().y() / 120.0
        aspect = self.width() / max(self.height(), 1)
        self.camera.zoom_at_cursor(steps, self._ndc(event.position()), aspect)
        self.cameraChanged.emit()
        self.update()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """The section 10.3 shortcut table."""
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & QtCore.Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)

        mapping = {
            QtCore.Qt.Key.Key_Q: ("select", None),
            QtCore.Qt.Key.Key_W: ("move", None),
            QtCore.Qt.Key.Key_E: ("rotate", None),
            QtCore.Qt.Key.Key_R: ("scale", None),
        }
        if key in mapping:
            self.gizmo_mode = mapping[key][0]
            self.statusMessage.emit(f"Mode: {self.gizmo_mode}")
        elif key == QtCore.Qt.Key.Key_Z and ctrl and shift:
            self.zoom_extents(all_objects=True)
        elif key == QtCore.Qt.Key.Key_Z and not ctrl:
            self.zoom_extents(all_objects=self.selected_id is None)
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
            self.camera.set_standard_view("top")
        elif key == QtCore.Qt.Key.Key_L:
            self.camera.set_standard_view("left")
        elif key == QtCore.Qt.Key.Key_F:
            self.camera.set_standard_view("front")
        elif key == QtCore.Qt.Key.Key_P:
            self.camera.set_standard_view("perspective")
        else:
            super().keyPressEvent(event)
            return
        self.cameraChanged.emit()
        self.update()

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

    def _pick(self, pos: QtCore.QPointF) -> None:
        """Select the closest object along the cursor ray.

        Uses a CPU ray-AABB test against world bounds: fast, dependency-free and precise
        enough for selection. Precise picking in X-ray mode uses the ``object_id`` AOV
        instead (section 10.5).
        """
        aspect = self.width() / max(self.height(), 1)
        origin, direction = self.camera.ray_through_ndc(self._ndc(pos), aspect)

        best_id: str | None = None
        best_t = np.inf
        for node in self.scene:
            if not node.visible:
                continue
            lo, hi = node.bounds_world()
            with np.errstate(divide="ignore", invalid="ignore"):
                t0 = (lo - origin) / direction
                t1 = (hi - origin) / direction
            t_lo = np.nanmax(np.minimum(t0, t1))
            t_hi = np.nanmin(np.maximum(t0, t1))
            if t_hi >= max(t_lo, 0.0) and t_lo < best_t:
                best_t = t_lo
                best_id = node.node_id

        self.selected_id = best_id
        self.selectionChanged.emit(best_id or "")
        self.update()

    def _pick_gizmo_axis(self, pos: QtCore.QPointF) -> int | None:
        """Which gizmo axis, if any, is under the cursor."""
        node = self.scene.get(self.selected_id or "")
        if node is None:
            return None
        aspect = self.width() / max(self.height(), 1)
        vp = self.camera.view_projection(aspect)
        origin = node.transform.translation
        scale = 0.12 * float(np.linalg.norm(self.camera.eye - origin))
        cursor = np.array(self._ndc(pos))

        def project(p: NDArray[np.float64]) -> NDArray[np.float64] | None:
            """World point to NDC, or None if behind the camera."""
            clip = vp @ np.array([*p, 1.0])
            if clip[3] <= 1e-9:
                return None
            return clip[:2] / clip[3]

        origin_ndc = project(origin)
        if origin_ndc is None:
            return None

        best_axis = None
        best_distance = 0.06  # NDC pick radius
        for axis in range(3):
            tip = np.zeros(3)
            tip[axis] = scale
            tip_ndc = project(origin + tip)
            if tip_ndc is None:
                continue
            seg = tip_ndc - origin_ndc
            length2 = float(seg @ seg)
            if length2 < 1e-12:
                continue
            t = float(np.clip((cursor - origin_ndc) @ seg / length2, 0.0, 1.0))
            distance = float(np.linalg.norm(cursor - (origin_ndc + t * seg)))
            if distance < best_distance:
                best_distance = distance
                best_axis = axis
        return best_axis

    def _apply_gizmo_drag(self, dx: float, dy: float) -> None:
        """Apply an in-progress gizmo drag to the node's transform."""
        node = self.scene.get(self.selected_id or "")
        if node is None or self._drag_axis is None:
            return
        axis = self._drag_axis

        if self.gizmo_mode == "move":
            world_per_px = (
                2.0
                * self.camera.distance
                * np.tan(np.radians(self.camera.fov_y_deg) * 0.5)
                / max(self.height(), 1)
            )
            direction = np.zeros(3)
            direction[axis] = 1.0
            # Project the screen drag onto the axis as seen by the camera.
            screen_axis = np.array([self.camera.right @ direction, -(self.camera.up @ direction)])
            norm = float(np.linalg.norm(screen_axis))
            amount = 0.0 if norm < 1e-9 else (dx * screen_axis[0] + dy * screen_axis[1]) / norm
            node.transform.translation = node.transform.translation + direction * (
                amount * world_per_px
            )
            if self.snap_enabled:
                node.transform.translation = (
                    np.round(node.transform.translation / self.snap_step_mm)
                    * self.snap_step_mm
                )
        elif self.gizmo_mode == "rotate":
            from xraysim.core.transform import quat_from_axis_angle, quat_multiply

            direction = np.zeros(3)
            direction[axis] = 1.0
            angle = np.radians((dx + dy) * 0.4)
            if self.angle_snap_enabled:
                step = np.radians(self.angle_snap_deg)
                angle = round(angle / step) * step
            node.transform.rotation = quat_multiply(
                quat_from_axis_angle(direction, angle), node.transform.rotation
            )
        elif self.gizmo_mode == "scale":
            factor = float(np.exp((dx - dy) * 0.005))
            scale = node.transform.scale.copy()
            scale[axis] *= factor
            node.transform.scale = scale
