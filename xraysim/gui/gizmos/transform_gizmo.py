"""Interactive transform gizmos (specification section 10.3).

Three things make a gizmo feel solid, and the naive implementation gets all three
wrong:

* **Constant *pixel* size.** Scaling the handles by the raw eye-to-pivot distance
  ignores the field of view, the viewport height and orthographic projection entirely,
  so the gizmo grows and shrinks as the camera moves and is a different physical size
  in every view.
* **Absolute, not incremental, dragging.** Integrating per-event mouse deltas makes the
  handle drift away from the cursor, and the drift is unrecoverable because there is no
  reference to return to. Every drag here solves for the cursor's position *now*
  against a reference captured on mouse-down, so the grabbed point stays under the
  pointer for the whole drag and a round trip returns exactly to the start.
* **Picking against what is actually drawn.** Hit-testing three infinite axis lines in
  normalised device coordinates makes the tolerance depend on the window's aspect
  ratio and offers nothing to grab for plane or screen-space moves. Handles here are
  projected to pixels and hit-tested with a pixel tolerance.

The module is Qt-free: the viewport converts events into pixel coordinates and calls
in. That keeps the geometry and the drag solver testable without a display.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from xraysim.core.transform import (
    Transform,
    quat_from_axis_angle,
    quat_multiply,
    quat_to_matrix,
)

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.gui.viewport.camera import Camera

__all__ = ["GizmoGeometry", "GizmoHandle", "GizmoMode", "HandleKind", "TransformGizmo"]

AXIS_LENGTH_PX = 88.0
"""Length of an axis handle on screen, in pixels, at any zoom or projection."""

PICK_RADIUS_PX = 8.0
CENTRE_RADIUS_PX = 10.0
SHAFT_WIDTH_PX = 2.6
RING_WIDTH_PX = 3.2
HEAD_LENGTH_PX = 17.0
HEAD_RADIUS_PX = 5.0
BOX_RADIUS_PX = 5.0
PLANE_INNER = 0.28
PLANE_OUTER = 0.56
SCREEN_RING_SCALE = 1.22
RING_SEGMENTS = 72

AXIS_COLORS: tuple[tuple[float, float, float], ...] = (
    (0.93, 0.31, 0.34),
    (0.44, 0.80, 0.35),
    (0.32, 0.56, 0.95),
)
HOVER_COLOR = (1.0, 0.85, 0.22)
SCREEN_COLOR = (0.78, 0.78, 0.84)


class GizmoMode(enum.Enum):
    """Q / W / E / R."""

    SELECT = "select"
    MOVE = "move"
    ROTATE = "rotate"
    SCALE = "scale"


class HandleKind(enum.Enum):
    """What a handle constrains the transform to."""

    AXIS = "axis"
    PLANE = "plane"
    SCREEN = "screen"
    """The camera plane: move or rotate freely in the view."""

    UNIFORM = "uniform"


@dataclass(frozen=True)
class GizmoHandle:
    """One grabbable part of the gizmo."""

    kind: HandleKind
    axis: int = -1
    """Primary axis index, or ``-1`` for screen-space handles."""

    other: int = -1
    """Second axis of a plane handle."""

    @property
    def label(self) -> str:
        """Short description for the status bar."""
        names = "XYZ"
        if self.kind is HandleKind.AXIS:
            return names[self.axis]
        if self.kind is HandleKind.PLANE:
            return f"{names[self.axis]}{names[self.other]}"
        if self.kind is HandleKind.UNIFORM:
            return "uniform"
        return "screen"


@dataclass
class GizmoGeometry:
    """Vertex buffers for one gizmo, in the flat shader's ``position + colour`` layout."""

    lines: NDArray[np.float32]
    triangles: NDArray[np.float32]
    overlay: NDArray[np.float32]
    """Translucent fills (plane quads), drawn in a separate blended pass."""


@dataclass
class _DragState:
    """Everything captured on mouse-down that the drag solver needs."""

    handle: GizmoHandle
    start: Transform
    origin: NDArray[np.float64]
    length: float
    axis: NDArray[np.float64] = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    normal: NDArray[np.float64] = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    basis_u: NDArray[np.float64] = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    basis_v: NDArray[np.float64] = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    reference: float = 0.0
    reference_point: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    last_angle: float = 0.0
    total_angle: float = 0.0


class _Buffer:
    """Accumulates interleaved ``(position, colour)`` vertices."""

    def __init__(self) -> None:
        self.data: list[float] = []

    def vertex(self, point: NDArray[np.float64], colour: tuple[float, float, float]) -> None:
        """Append one vertex."""
        self.data.extend((float(point[0]), float(point[1]), float(point[2]), *colour))

    def segment(
        self,
        a: NDArray[np.float64],
        b: NDArray[np.float64],
        colour: tuple[float, float, float],
    ) -> None:
        """Append a line segment."""
        self.vertex(a, colour)
        self.vertex(b, colour)

    def triangle(
        self,
        a: NDArray[np.float64],
        b: NDArray[np.float64],
        c: NDArray[np.float64],
        colour: tuple[float, float, float],
    ) -> None:
        """Append a triangle."""
        self.vertex(a, colour)
        self.vertex(b, colour)
        self.vertex(c, colour)

    def array(self) -> NDArray[np.float32]:
        """The accumulated vertices as an ``(N, 6)`` float32 array."""
        if not self.data:
            return np.zeros((0, 6), dtype=np.float32)
        return np.asarray(self.data, dtype=np.float32).reshape(-1, 6)


def _normalize(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Unit vector, or the input unchanged when it is degenerate."""
    n = float(np.linalg.norm(v))
    return v if n < 1e-15 else v / n


def _perpendicular(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Some unit vector orthogonal to ``v``."""
    reference = np.array([0.0, 0.0, 1.0]) if abs(v[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    return _normalize(np.cross(v, reference))


def _closest_param(
    origin: NDArray[np.float64],
    axis: NDArray[np.float64],
    ray_origin: NDArray[np.float64],
    ray_dir: NDArray[np.float64],
) -> float | None:
    """Parameter ``t`` of the point ``origin + t * axis`` closest to a ray.

    ``None`` when the axis is within a few degrees of the view direction, where the
    solution is numerically meaningless and dragging would fly off to infinity.
    """
    b = float(axis @ ray_dir)
    denom = 1.0 - b * b
    if denom < 1.0e-3:
        return None
    w = origin - ray_origin
    return float((b * (ray_dir @ w) - (axis @ w)) / denom)


def _ray_plane(
    origin: NDArray[np.float64],
    normal: NDArray[np.float64],
    ray_origin: NDArray[np.float64],
    ray_dir: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Intersection of a ray with the plane through ``origin``, or ``None`` if edge-on."""
    denom = float(normal @ ray_dir)
    if abs(denom) < 0.02:
        return None
    t = float(normal @ (origin - ray_origin)) / denom
    return ray_origin + t * ray_dir


def _wrap_angle(angle: float) -> float:
    """Fold an angle into ``(-pi, pi]``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _point_segment_distance(
    p: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]
) -> float:
    """Distance from a 2-D point to a line segment."""
    ab = b - a
    length2 = float(ab @ ab)
    if length2 < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip((p - a) @ ab / length2, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _point_in_polygon(p: NDArray[np.float64], polygon: list[NDArray[np.float64]]) -> bool:
    """Even-odd test for a small convex-or-not 2-D polygon."""
    inside = False
    n = len(polygon)
    for i in range(n):
        a, b = polygon[i], polygon[(i + 1) % n]
        if (a[1] > p[1]) != (b[1] > p[1]):
            x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if p[0] < x:
                inside = not inside
    return inside


class TransformGizmo:
    """Move / rotate / scale gizmo: geometry, hit-testing and the drag solver."""

    def __init__(self) -> None:
        self.mode = GizmoMode.SELECT
        self.space = "world"
        """``"world"`` or ``"local"``. Scale is always local -- see :meth:`configure`."""

        self.hover: GizmoHandle | None = None
        self.axis_length_px = AXIS_LENGTH_PX

        self._camera: Camera | None = None
        self._width = 1
        self._height = 1
        self._aspect = 1.0
        self._vp = np.eye(4)
        self._origin = np.zeros(3)
        self._basis = np.eye(3)
        self._length = 1.0
        self._drag: _DragState | None = None

    # ------------------------------------------------------------------ state
    @property
    def dragging(self) -> bool:
        """True while a handle is being dragged."""
        return self._drag is not None

    @property
    def active_handle(self) -> GizmoHandle | None:
        """The handle currently being dragged, if any."""
        return self._drag.handle if self._drag is not None else None

    @property
    def visible(self) -> bool:
        """True when the current mode draws a gizmo at all."""
        return self.mode is not GizmoMode.SELECT

    def set_mode(self, mode: str | GizmoMode) -> None:
        """Set the mode from a string or enum, cancelling any drag in progress."""
        self.mode = GizmoMode(mode) if not isinstance(mode, GizmoMode) else mode
        self.hover = None
        self._drag = None

    def configure(
        self, transform: Transform, camera: Camera, width: int, height: int
    ) -> None:
        """Recompute the gizmo frame for this node and camera. Call once per frame.

        Scale is expressed in the node's own axes by the ``T @ R @ S`` composition, so a
        "world X" scale is not representable at all; the scale gizmo therefore always
        shows the local frame rather than silently doing something else.
        """
        self._camera = camera
        self._width = max(int(width), 1)
        self._height = max(int(height), 1)
        self._aspect = self._width / self._height
        self._vp = camera.view_projection(self._aspect)
        self._origin = np.asarray(transform.translation, dtype=np.float64).copy()
        local = self.space == "local" or self.mode is GizmoMode.SCALE
        self._basis = quat_to_matrix(transform.rotation) if local else np.eye(3)
        self._length = self.axis_length_px * self._world_per_pixel(self._origin)

    # ------------------------------------------------------------------ projection
    def _world_per_pixel(self, point: NDArray[np.float64]) -> float:
        """World millimetres spanned by one vertical pixel at ``point``."""
        camera = self._camera
        assert camera is not None
        half = math.tan(math.radians(camera.fov_y_deg) * 0.5)
        if camera.orthographic:
            depth = camera.distance
        else:
            depth = max(float((point - camera.eye) @ camera.forward), 1e-3)
        return 2.0 * depth * half / self._height

    def _view_dir(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Unit vector from ``point`` toward the viewer."""
        camera = self._camera
        assert camera is not None
        if camera.orthographic:
            return -camera.forward
        return _normalize(camera.eye - point)

    def _project(self, point: NDArray[np.float64]) -> NDArray[np.float64] | None:
        """World point to widget pixels, or ``None`` when behind the camera."""
        clip = self._vp @ np.array([point[0], point[1], point[2], 1.0])
        if clip[3] <= 1e-9:
            return None
        ndc = clip[:2] / clip[3]
        return np.array(
            [(ndc[0] + 1.0) * 0.5 * self._width, (1.0 - ndc[1]) * 0.5 * self._height]
        )

    def _ray(
        self, pixel: tuple[float, float]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """World-space ray through a pixel."""
        camera = self._camera
        assert camera is not None
        ndc = (
            2.0 * pixel[0] / self._width - 1.0,
            1.0 - 2.0 * pixel[1] / self._height,
        )
        return camera.ray_through_ndc(ndc, self._aspect)

    def _axis(self, index: int) -> NDArray[np.float64]:
        """Unit world direction of gizmo axis ``index``."""
        return _normalize(self._basis[:, index].astype(np.float64))

    # ------------------------------------------------------------------ handles
    def handles(self) -> list[GizmoHandle]:
        """Handles for the current mode, most specific first (pick order)."""
        planes = [
            GizmoHandle(HandleKind.PLANE, 0, 1),
            GizmoHandle(HandleKind.PLANE, 1, 2),
            GizmoHandle(HandleKind.PLANE, 2, 0),
        ]
        axes = [GizmoHandle(HandleKind.AXIS, i) for i in range(3)]
        if self.mode is GizmoMode.MOVE:
            return [GizmoHandle(HandleKind.SCREEN), *planes, *axes]
        if self.mode is GizmoMode.SCALE:
            return [GizmoHandle(HandleKind.UNIFORM), *planes, *axes]
        if self.mode is GizmoMode.ROTATE:
            return [*axes, GizmoHandle(HandleKind.SCREEN)]
        return []

    def _ring_points(
        self, normal: NDArray[np.float64], radius: float, *, front_only: bool
    ) -> list[NDArray[np.float64]]:
        """Points around a circle, optionally keeping only the camera-facing half.

        Hiding the far half is not decoration: a full ring reads as a sphere outline and
        the user cannot tell which side of it the cursor is grabbing.
        """
        u = _perpendicular(normal)
        v = np.cross(normal, u)
        view = self._view_dir(self._origin)
        points: list[NDArray[np.float64]] = []
        for k in range(RING_SEGMENTS + 1):
            theta = 2.0 * math.pi * k / RING_SEGMENTS
            offset = radius * (math.cos(theta) * u + math.sin(theta) * v)
            if front_only and float(offset @ view) < -0.04 * radius:
                points.append(np.array([np.nan, np.nan, np.nan]))
                continue
            points.append(self._origin + offset)
        return points

    def _plane_corners(self, handle: GizmoHandle) -> list[NDArray[np.float64]]:
        """The four world corners of a plane handle's quad."""
        u = self._axis(handle.axis) * self._length
        v = self._axis(handle.other) * self._length
        inner, outer = PLANE_INNER, PLANE_OUTER
        return [
            self._origin + u * inner + v * inner,
            self._origin + u * outer + v * inner,
            self._origin + u * outer + v * outer,
            self._origin + u * inner + v * outer,
        ]

    def _handle_paths(self, handle: GizmoHandle) -> list[list[NDArray[np.float64]]]:
        """Polylines describing a handle, for both drawing and hit-testing."""
        if handle.kind is HandleKind.AXIS:
            if self.mode is GizmoMode.ROTATE:
                return [self._ring_points(self._axis(handle.axis), self._length, front_only=True)]
            tip = self._origin + self._axis(handle.axis) * self._length
            return [[self._origin, tip]]
        if handle.kind is HandleKind.PLANE:
            corners = self._plane_corners(handle)
            return [[*corners, corners[0]]]
        if handle.kind is HandleKind.SCREEN and self.mode is GizmoMode.ROTATE:
            normal = self._view_dir(self._origin)
            return [self._ring_points(normal, self._length * SCREEN_RING_SCALE, front_only=False)]
        return []

    def pick(self, pixel: tuple[float, float]) -> GizmoHandle | None:
        """The handle under the cursor, or ``None``."""
        if self._camera is None or not self.visible:
            return None
        cursor = np.asarray(pixel, dtype=np.float64)
        origin_px = self._project(self._origin)

        best: GizmoHandle | None = None
        best_distance = PICK_RADIUS_PX
        for handle in self.handles():
            if handle.kind in (HandleKind.SCREEN, HandleKind.UNIFORM) and (
                self.mode is not GizmoMode.ROTATE
            ):
                if origin_px is not None:
                    distance = float(np.linalg.norm(cursor - origin_px))
                    if distance <= CENTRE_RADIUS_PX:
                        return handle
                continue

            distance = self._path_distance(handle, cursor)
            if handle.kind is HandleKind.PLANE and self._inside_plane(handle, cursor):
                return handle
            if distance < best_distance:
                best_distance = distance
                best = handle
        return best

    def _path_distance(self, handle: GizmoHandle, cursor: NDArray[np.float64]) -> float:
        """Smallest pixel distance from the cursor to a handle's polylines."""
        best = math.inf
        for path in self._handle_paths(handle):
            previous: NDArray[np.float64] | None = None
            for point in path:
                projected = None if np.isnan(point[0]) else self._project(point)
                if projected is not None and previous is not None:
                    best = min(best, _point_segment_distance(cursor, previous, projected))
                previous = projected
        return best

    def _inside_plane(self, handle: GizmoHandle, cursor: NDArray[np.float64]) -> bool:
        """True when the cursor is inside a plane handle's projected quad."""
        corners = [self._project(c) for c in self._plane_corners(handle)]
        if any(c is None for c in corners):
            return False
        return _point_in_polygon(cursor, [c for c in corners if c is not None])

    def update_hover(self, pixel: tuple[float, float]) -> bool:
        """Refresh the highlighted handle. Returns True when it changed."""
        handle = self.pick(pixel)
        if handle == self.hover:
            return False
        self.hover = handle
        return True

    def clear_hover(self) -> bool:
        """Drop the highlight. Returns True when something changed."""
        if self.hover is None:
            return False
        self.hover = None
        return True

    # ------------------------------------------------------------------ dragging
    def begin_drag(
        self, handle: GizmoHandle, pixel: tuple[float, float], transform: Transform
    ) -> bool:
        """Capture the reference geometry for a drag. False if the handle is unusable."""
        if self._camera is None:
            return False
        origin = np.asarray(transform.translation, dtype=np.float64).copy()
        ray_origin, ray_dir = self._ray(pixel)
        state = _DragState(
            handle=handle, start=transform.copy(), origin=origin, length=max(self._length, 1e-6)
        )

        if handle.kind is HandleKind.AXIS and self.mode is not GizmoMode.ROTATE:
            axis = self._axis(handle.axis)
            t = _closest_param(origin, axis, ray_origin, ray_dir)
            if t is None:
                return False
            state.axis = axis
            state.reference = t
        elif handle.kind is HandleKind.UNIFORM:
            origin_px = self._project(origin)
            if origin_px is None:
                return False
            radius = float(np.linalg.norm(np.asarray(pixel) - origin_px))
            state.reference = max(radius, CENTRE_RADIUS_PX)
            state.reference_point = origin_px
        else:
            normal = self._drag_plane_normal(handle)
            point = _ray_plane(origin, normal, ray_origin, ray_dir)
            if point is None:
                return False
            state.normal = normal
            state.basis_u = _perpendicular(normal)
            state.basis_v = np.cross(normal, state.basis_u)
            state.reference_point = point
            offset = point - origin
            if self.mode is GizmoMode.ROTATE:
                state.last_angle = math.atan2(offset @ state.basis_v, offset @ state.basis_u)
            elif self.mode is GizmoMode.SCALE:
                state.reference = max(float(np.linalg.norm(offset)), 0.2 * state.length)

        self._drag = state
        self.hover = handle
        return True

    def _drag_plane_normal(self, handle: GizmoHandle) -> NDArray[np.float64]:
        """The plane a non-axis drag is solved in."""
        if handle.kind is HandleKind.PLANE:
            return _normalize(np.cross(self._axis(handle.axis), self._axis(handle.other)))
        if handle.kind is HandleKind.AXIS:  # rotate about the axis
            return self._axis(handle.axis)
        return self._view_dir(self._origin)

    def drag(
        self,
        pixel: tuple[float, float],
        *,
        snap_mm: float | None = None,
        snap_deg: float | None = None,
    ) -> Transform | None:
        """Solve the transform for the cursor's current position.

        Returns ``None`` when this event cannot be solved (a plane seen edge-on, say),
        in which case the caller should simply leave the transform as it is.
        """
        state = self._drag
        if state is None or self._camera is None:
            return None
        ray_origin, ray_dir = self._ray(pixel)

        if self.mode is GizmoMode.MOVE:
            return self._drag_move(state, ray_origin, ray_dir, snap_mm)
        if self.mode is GizmoMode.ROTATE:
            return self._drag_rotate(state, ray_origin, ray_dir, snap_deg)
        if self.mode is GizmoMode.SCALE:
            return self._drag_scale(state, pixel, ray_origin, ray_dir)
        return None

    def _drag_move(
        self,
        state: _DragState,
        ray_origin: NDArray[np.float64],
        ray_dir: NDArray[np.float64],
        snap_mm: float | None,
    ) -> Transform | None:
        """Translate along an axis, in a plane, or in the camera plane."""
        if state.handle.kind is HandleKind.AXIS:
            t = _closest_param(state.origin, state.axis, ray_origin, ray_dir)
            if t is None:
                return None
            delta = state.axis * (t - state.reference)
        else:
            point = _ray_plane(state.origin, state.normal, ray_origin, ray_dir)
            if point is None:
                return None
            delta = point - state.reference_point

        translation = state.start.translation + delta
        if snap_mm and snap_mm > 0.0:
            snapped = np.round(translation / snap_mm) * snap_mm
            # Snap only the axes this handle actually moves, so a constrained drag never
            # quietly shifts the two coordinates the user locked.
            translation = np.where(np.abs(delta) > 1e-9, snapped, translation)

        result = state.start.copy()
        result.translation = translation
        return result

    def _drag_rotate(
        self,
        state: _DragState,
        ray_origin: NDArray[np.float64],
        ray_dir: NDArray[np.float64],
        snap_deg: float | None,
    ) -> Transform | None:
        """Rotate about an axis or about the view direction."""
        point = _ray_plane(state.origin, state.normal, ray_origin, ray_dir)
        if point is None:
            return None
        offset = point - state.origin
        angle = math.atan2(float(offset @ state.basis_v), float(offset @ state.basis_u))
        # Accumulate the wrapped increment so a drag past half a turn keeps going instead
        # of snapping back through zero.
        state.total_angle += _wrap_angle(angle - state.last_angle)
        state.last_angle = angle

        total = state.total_angle
        if snap_deg and snap_deg > 0.0:
            step = math.radians(snap_deg)
            total = round(total / step) * step

        result = state.start.copy()
        result.rotation = quat_multiply(
            quat_from_axis_angle(state.normal, total), state.start.rotation
        )
        return result

    def _drag_scale(
        self,
        state: _DragState,
        pixel: tuple[float, float],
        ray_origin: NDArray[np.float64],
        ray_dir: NDArray[np.float64],
    ) -> Transform | None:
        """Scale one axis, two axes, or all three."""
        scale = state.start.scale.copy()
        if state.handle.kind is HandleKind.AXIS:
            t = _closest_param(state.origin, state.axis, ray_origin, ray_dir)
            if t is None:
                return None
            reference = state.reference
            if abs(reference) < 0.2 * state.length:
                reference = math.copysign(0.2 * state.length, reference or 1.0)
            scale[state.handle.axis] *= _clamp_ratio(t / reference)
        elif state.handle.kind is HandleKind.PLANE:
            point = _ray_plane(state.origin, state.normal, ray_origin, ray_dir)
            if point is None:
                return None
            ratio = _clamp_ratio(float(np.linalg.norm(point - state.origin)) / state.reference)
            scale[state.handle.axis] *= ratio
            scale[state.handle.other] *= ratio
        else:
            radius = float(np.linalg.norm(np.asarray(pixel) - state.reference_point))
            scale *= _clamp_ratio(radius / state.reference)

        result = state.start.copy()
        result.scale = scale
        return result

    def end_drag(self) -> None:
        """Finish a drag."""
        self._drag = None

    def cancel_drag(self) -> Transform | None:
        """Abort a drag, returning the transform to restore."""
        state = self._drag
        self._drag = None
        return state.start.copy() if state is not None else None

    # ------------------------------------------------------------------ geometry
    def geometry(self) -> GizmoGeometry:
        """Build the vertex buffers for the current frame."""
        lines, triangles, overlay = _Buffer(), _Buffer(), _Buffer()
        if self._camera is None or not self.visible:
            return GizmoGeometry(lines.array(), triangles.array(), overlay.array())

        highlighted = self.active_handle or self.hover
        for handle in self.handles():
            colour = self._colour(handle, handle == highlighted)
            if handle.kind is HandleKind.AXIS and self.mode is GizmoMode.ROTATE:
                self._draw_ring(self._handle_paths(handle)[0], colour, triangles)
            elif handle.kind is HandleKind.AXIS:
                self._draw_axis(handle, colour, triangles)
            elif handle.kind is HandleKind.PLANE:
                self._draw_plane(handle, colour, lines, overlay)
            elif handle.kind is HandleKind.SCREEN and self.mode is GizmoMode.ROTATE:
                self._draw_ring(self._handle_paths(handle)[0], colour, triangles)
            else:
                self._draw_centre(colour, lines, overlay)
        return GizmoGeometry(lines.array(), triangles.array(), overlay.array())

    def _colour(self, handle: GizmoHandle, highlighted: bool) -> tuple[float, float, float]:
        """Colour for a handle, highlighting hover and the active drag."""
        if highlighted:
            return HOVER_COLOR
        if handle.kind is HandleKind.AXIS:
            return AXIS_COLORS[handle.axis]
        if handle.kind is HandleKind.PLANE:
            return AXIS_COLORS[3 - handle.axis - handle.other]
        return SCREEN_COLOR

    def _ribbon(
        self,
        a: NDArray[np.float64],
        b: NDArray[np.float64],
        width_px: float,
        colour: tuple[float, float, float],
        buffer: _Buffer,
    ) -> None:
        """A camera-facing quad standing in for a thick line.

        ``glLineWidth`` above 1.0 is not required to work in the core profile and is
        ignored by most drivers, so a one-pixel gizmo would be the result of asking for
        thick lines directly.
        """
        mid = 0.5 * (a + b)
        half = 0.5 * width_px * self._world_per_pixel(mid)
        perpendicular = np.cross(b - a, self._view_dir(mid))
        norm = float(np.linalg.norm(perpendicular))
        if norm < 1e-12:
            return
        offset = perpendicular * (half / norm)
        buffer.triangle(a - offset, a + offset, b + offset, colour)
        buffer.triangle(a - offset, b + offset, b - offset, colour)

    def _draw_axis(
        self, handle: GizmoHandle, colour: tuple[float, float, float], buffer: _Buffer
    ) -> None:
        """Shaft plus an arrow head (move) or a box head (scale)."""
        direction = self._axis(handle.axis)
        tip = self._origin + direction * self._length
        head = HEAD_LENGTH_PX * self._world_per_pixel(tip)
        if self.mode is GizmoMode.MOVE:
            base = tip - direction * head
            self._ribbon(self._origin, base, SHAFT_WIDTH_PX, colour, buffer)
            self._draw_cone(base, tip, HEAD_RADIUS_PX, colour, buffer)
        else:
            self._ribbon(self._origin, tip, SHAFT_WIDTH_PX, colour, buffer)
            self._draw_billboard(tip, BOX_RADIUS_PX, colour, buffer)

    def _draw_cone(
        self,
        base: NDArray[np.float64],
        tip: NDArray[np.float64],
        radius_px: float,
        colour: tuple[float, float, float],
        buffer: _Buffer,
    ) -> None:
        """A closed cone, used as the move gizmo's arrow head."""
        direction = _normalize(tip - base)
        u = _perpendicular(direction)
        v = np.cross(direction, u)
        radius = radius_px * self._world_per_pixel(base)
        previous = base + u * radius
        for k in range(1, 13):
            theta = 2.0 * math.pi * k / 12.0
            current = base + (math.cos(theta) * u + math.sin(theta) * v) * radius
            buffer.triangle(previous, current, tip, colour)
            buffer.triangle(base, current, previous, colour)
            previous = current

    def _draw_billboard(
        self,
        centre: NDArray[np.float64],
        radius_px: float,
        colour: tuple[float, float, float],
        buffer: _Buffer,
    ) -> None:
        """A camera-facing square, used as the scale gizmo's handle head."""
        camera = self._camera
        assert camera is not None
        radius = radius_px * self._world_per_pixel(centre)
        right = camera.right * radius
        up = camera.up * radius
        a = centre - right - up
        b = centre + right - up
        c = centre + right + up
        d = centre - right + up
        buffer.triangle(a, b, c, colour)
        buffer.triangle(a, c, d, colour)

    def _draw_ring(
        self,
        points: list[NDArray[np.float64]],
        colour: tuple[float, float, float],
        buffer: _Buffer,
    ) -> None:
        """A rotation ring, drawn as ribbon segments so it is thick enough to grab."""
        previous: NDArray[np.float64] | None = None
        for point in points:
            if np.isnan(point[0]):
                previous = None
                continue
            if previous is not None:
                self._ribbon(previous, point, RING_WIDTH_PX, colour, buffer)
            previous = point

    def _draw_plane(
        self,
        handle: GizmoHandle,
        colour: tuple[float, float, float],
        lines: _Buffer,
        overlay: _Buffer,
    ) -> None:
        """A translucent quad with a solid outline."""
        corners = self._plane_corners(handle)
        overlay.triangle(corners[0], corners[1], corners[2], colour)
        overlay.triangle(corners[0], corners[2], corners[3], colour)
        for i in range(4):
            lines.segment(corners[i], corners[(i + 1) % 4], colour)

    def _draw_centre(
        self, colour: tuple[float, float, float], lines: _Buffer, overlay: _Buffer
    ) -> None:
        """The screen-space square at the pivot."""
        camera = self._camera
        assert camera is not None
        radius = CENTRE_RADIUS_PX * 0.8 * self._world_per_pixel(self._origin)
        right = camera.right * radius
        up = camera.up * radius
        corners = [
            self._origin - right - up,
            self._origin + right - up,
            self._origin + right + up,
            self._origin - right + up,
        ]
        overlay.triangle(corners[0], corners[1], corners[2], colour)
        overlay.triangle(corners[0], corners[2], corners[3], colour)
        for i in range(4):
            lines.segment(corners[i], corners[(i + 1) % 4], colour)


def _clamp_ratio(ratio: float) -> float:
    """Keep a scale factor finite and positive; mirroring is not offered by the gizmo."""
    if not math.isfinite(ratio):
        return 1.0
    return float(np.clip(ratio, 0.01, 100.0))
