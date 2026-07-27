"""Unit tests for the viewport transform gizmo (section 10.4).

The gizmo is deliberately Qt-free: it is pure geometry plus a drag solver, so its
behaviour -- the part users actually feel -- can be pinned down without a window.

The property that matters is *absolute* dragging: the handle stays under the cursor for
the whole gesture, so a drag never accumulates error and releasing the mouse leaves the
object exactly where it looked like it was.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from xraysim.core.transform import Transform
from xraysim.gui.gizmos.transform_gizmo import (
    GizmoHandle,
    GizmoMode,
    HandleKind,
    TransformGizmo,
)
from xraysim.gui.viewport.camera import Camera

WIDTH, HEIGHT = 1200, 800


def make_gizmo(mode: str, transform: Transform, view: str = "perspective") -> TransformGizmo:
    camera = Camera()
    camera.set_standard_view(view)
    gizmo = TransformGizmo()
    gizmo.set_mode(mode)
    gizmo.configure(transform, camera, WIDTH, HEIGHT)
    return gizmo


def pixel_of(gizmo: TransformGizmo, point: np.ndarray) -> tuple[float, float]:
    """Project a world point to widget pixels, failing loudly if it is off-screen."""
    projected = gizmo._project(np.asarray(point, dtype=np.float64))
    assert projected is not None
    return float(projected[0]), float(projected[1])


def axis_point(gizmo: TransformGizmo, axis: int, fraction: float) -> np.ndarray:
    return gizmo._origin + gizmo._axis(axis) * gizmo._length * fraction


class TestFraming:
    def test_select_mode_draws_nothing(self) -> None:
        gizmo = make_gizmo("select", Transform())
        assert not gizmo.visible
        assert gizmo.pick((WIDTH / 2, HEIGHT / 2)) is None

    def test_constant_pixel_size(self) -> None:
        """The gizmo must not shrink to a dot when the camera pulls back."""
        transform = Transform()
        camera = Camera()
        camera.set_standard_view("perspective")
        gizmo = TransformGizmo()
        gizmo.set_mode("move")

        sizes = []
        for factor in (1.0, 4.0, 16.0):
            camera.distance = 500.0 * factor
            gizmo.configure(transform, camera, WIDTH, HEIGHT)
            sizes.append(gizmo._length)
            in_pixels = gizmo._length / gizmo._world_per_pixel(gizmo._origin)
            assert in_pixels == pytest.approx(gizmo.axis_length_px, rel=1e-9)
        assert sizes[0] < sizes[1] < sizes[2]

    def test_scale_gizmo_is_always_local(self) -> None:
        """``T @ R @ S`` cannot express a world-axis scale, so the frame must follow R."""
        transform = Transform()
        transform.rotation = np.array([math.cos(math.pi / 8), 0.0, math.sin(math.pi / 8), 0.0])
        gizmo = TransformGizmo()
        gizmo.space = "world"
        gizmo.set_mode("scale")
        camera = Camera()
        camera.set_standard_view("perspective")
        gizmo.configure(transform, camera, WIDTH, HEIGHT)
        assert not np.allclose(gizmo._basis, np.eye(3))

    def test_geometry_is_produced_for_every_mode(self) -> None:
        for mode in ("move", "rotate", "scale"):
            geometry = make_gizmo(mode, Transform()).geometry()
            assert geometry.lines.size or geometry.triangles.size, mode


class TestPicking:
    def test_axis_handle_is_picked_on_the_shaft(self) -> None:
        gizmo = make_gizmo("move", Transform())
        for axis in range(3):
            handle = gizmo.pick(pixel_of(gizmo, axis_point(gizmo, axis, 0.6)))
            assert handle is not None, axis
            assert handle.kind is HandleKind.AXIS and handle.axis == axis

    def test_empty_space_picks_nothing(self) -> None:
        gizmo = make_gizmo("move", Transform())
        assert gizmo.pick((5.0, 5.0)) is None

    def test_plane_handle_wins_over_the_axis_it_shares(self) -> None:
        """The XY quad sits between the two shafts; inside it, the plane must win."""
        gizmo = make_gizmo("move", Transform())
        corner = gizmo._plane_corners(GizmoHandle(HandleKind.PLANE, 0, 1))
        centre = sum(corner) / len(corner)
        handle = gizmo.pick(pixel_of(gizmo, centre))
        assert handle is not None and handle.kind is HandleKind.PLANE

    def test_hover_tracks_the_cursor(self) -> None:
        gizmo = make_gizmo("move", Transform())
        assert gizmo.update_hover(pixel_of(gizmo, axis_point(gizmo, 0, 0.6)))
        assert gizmo.hover is not None and gizmo.hover.axis == 0
        assert gizmo.update_hover((5.0, 5.0))
        assert gizmo.hover is None
        assert not gizmo.update_hover((6.0, 6.0)), "no repaint when nothing changed"


class TestMove:
    def test_handle_stays_under_the_cursor(self) -> None:
        transform = Transform()
        gizmo = make_gizmo("move", transform)
        grab = axis_point(gizmo, 0, 0.6)
        handle = GizmoHandle(HandleKind.AXIS, 0)
        assert gizmo.begin_drag(handle, pixel_of(gizmo, grab), transform)

        for distance in (5.0, 40.0, -30.0):
            target = grab + gizmo._axis(0) * distance
            result = gizmo.drag(pixel_of(gizmo, target))
            assert result is not None
            delta = np.asarray(result.translation) - np.asarray(transform.translation)
            assert delta[0] == pytest.approx(distance, abs=0.5)
            assert delta[1] == pytest.approx(0.0, abs=1e-9)
            assert delta[2] == pytest.approx(0.0, abs=1e-9)

    def test_drag_is_absolute_not_incremental(self) -> None:
        """Re-sending the same cursor position must not move the object twice."""
        transform = Transform()
        gizmo = make_gizmo("move", transform)
        grab = axis_point(gizmo, 0, 0.6)
        assert gizmo.begin_drag(GizmoHandle(HandleKind.AXIS, 0), pixel_of(gizmo, grab), transform)
        target = pixel_of(gizmo, grab + gizmo._axis(0) * 25.0)
        first = gizmo.drag(target)
        second = gizmo.drag(target)
        assert first is not None and second is not None
        assert np.allclose(first.translation, second.translation)

    def test_snapping_lands_on_the_grid(self) -> None:
        transform = Transform()
        gizmo = make_gizmo("move", transform)
        grab = axis_point(gizmo, 0, 0.6)
        assert gizmo.begin_drag(GizmoHandle(HandleKind.AXIS, 0), pixel_of(gizmo, grab), transform)
        result = gizmo.drag(pixel_of(gizmo, grab + gizmo._axis(0) * 43.0), snap_mm=25.0)
        assert result is not None
        assert float(result.translation[0]) == pytest.approx(50.0)

    def test_plane_drag_leaves_the_normal_untouched(self) -> None:
        transform = Transform()
        gizmo = make_gizmo("move", transform)
        handle = GizmoHandle(HandleKind.PLANE, 0, 1)
        corners = gizmo._plane_corners(handle)
        centre = sum(corners) / len(corners)
        assert gizmo.begin_drag(handle, pixel_of(gizmo, centre), transform)
        target = centre + gizmo._axis(0) * 20.0 + gizmo._axis(1) * 10.0
        result = gizmo.drag(pixel_of(gizmo, target))
        assert result is not None
        assert float(result.translation[2]) == pytest.approx(0.0, abs=1e-9)
        assert float(result.translation[0]) == pytest.approx(20.0, abs=0.5)
        assert float(result.translation[1]) == pytest.approx(10.0, abs=0.5)

    def test_cancel_restores_the_starting_transform(self) -> None:
        transform = Transform()
        transform.translation = np.array([10.0, -5.0, 2.0])
        gizmo = make_gizmo("move", transform)
        grab = axis_point(gizmo, 0, 0.6)
        assert gizmo.begin_drag(GizmoHandle(HandleKind.AXIS, 0), pixel_of(gizmo, grab), transform)
        gizmo.drag(pixel_of(gizmo, grab + gizmo._axis(0) * 80.0))
        restored = gizmo.cancel_drag()
        assert restored is not None
        assert np.allclose(restored.translation, [10.0, -5.0, 2.0])
        assert not gizmo.dragging


class TestRotate:
    def _drag_by(self, degrees: float, snap_deg: float | None = None) -> float:
        transform = Transform()
        gizmo = make_gizmo("rotate", transform)
        axis = gizmo._axis(2)
        u = np.array([1.0, 0.0, 0.0])
        v = np.cross(axis, u)
        start = gizmo._origin + u * gizmo._length
        assert gizmo.begin_drag(GizmoHandle(HandleKind.AXIS, 2), pixel_of(gizmo, start), transform)
        theta = math.radians(degrees)
        end = gizmo._origin + (u * math.cos(theta) + v * math.sin(theta)) * gizmo._length
        result = gizmo.drag(pixel_of(gizmo, end), snap_deg=snap_deg)
        assert result is not None
        rotated = result.matrix()[:3, :3] @ np.array([1.0, 0.0, 0.0])
        return float(np.degrees(math.atan2(rotated[1], rotated[0])))

    def test_rotation_follows_the_cursor_angle(self) -> None:
        assert self._drag_by(30.0) == pytest.approx(30.0, abs=1.0)
        assert self._drag_by(-45.0) == pytest.approx(-45.0, abs=1.0)

    def test_angle_snapping(self) -> None:
        angle = self._drag_by(38.0, snap_deg=45.0)
        assert angle == pytest.approx(45.0, abs=1e-3)

    def test_rotation_does_not_move_or_scale(self) -> None:
        transform = Transform()
        transform.translation = np.array([3.0, 4.0, 5.0])
        gizmo = make_gizmo("rotate", transform)
        start = gizmo._origin + np.array([1.0, 0.0, 0.0]) * gizmo._length
        assert gizmo.begin_drag(GizmoHandle(HandleKind.AXIS, 2), pixel_of(gizmo, start), transform)
        end = gizmo._origin + np.array([0.0, 1.0, 0.0]) * gizmo._length
        result = gizmo.drag(pixel_of(gizmo, end))
        assert result is not None
        assert np.allclose(result.translation, [3.0, 4.0, 5.0])
        assert np.allclose(result.scale, [1.0, 1.0, 1.0])


class TestScale:
    def test_axis_scale_doubles_one_axis_only(self) -> None:
        transform = Transform()
        gizmo = make_gizmo("scale", transform)
        grab = axis_point(gizmo, 1, 1.0)
        assert gizmo.begin_drag(GizmoHandle(HandleKind.AXIS, 1), pixel_of(gizmo, grab), transform)
        result = gizmo.drag(pixel_of(gizmo, axis_point(gizmo, 1, 2.0)))
        assert result is not None
        assert float(result.scale[1]) == pytest.approx(2.0, abs=0.05)
        assert float(result.scale[0]) == pytest.approx(1.0)
        assert float(result.scale[2]) == pytest.approx(1.0)

    def test_uniform_handle_scales_every_axis_together(self) -> None:
        transform = Transform()
        gizmo = make_gizmo("scale", transform)
        centre = pixel_of(gizmo, gizmo._origin)
        handle = GizmoHandle(HandleKind.UNIFORM)
        assert gizmo.begin_drag(handle, (centre[0] + 30.0, centre[1]), transform)
        result = gizmo.drag((centre[0] + 60.0, centre[1]))
        assert result is not None
        scale = np.asarray(result.scale)
        assert scale[0] == pytest.approx(scale[1]) == pytest.approx(scale[2])
        assert scale[0] > 1.5

    def test_scale_never_collapses_to_zero(self) -> None:
        """A mirrored or zero scale makes normals meaningless for the attenuation sweep."""
        transform = Transform()
        gizmo = make_gizmo("scale", transform)
        grab = axis_point(gizmo, 0, 1.0)
        assert gizmo.begin_drag(GizmoHandle(HandleKind.AXIS, 0), pixel_of(gizmo, grab), transform)
        result = gizmo.drag(pixel_of(gizmo, gizmo._origin - gizmo._axis(0) * gizmo._length * 3))
        assert result is not None
        assert float(result.scale[0]) > 0.0


class TestModeSwitching:
    def test_switching_mode_cancels_a_drag(self) -> None:
        transform = Transform()
        gizmo = make_gizmo("move", transform)
        grab = axis_point(gizmo, 0, 0.6)
        assert gizmo.begin_drag(GizmoHandle(HandleKind.AXIS, 0), pixel_of(gizmo, grab), transform)
        gizmo.set_mode("rotate")
        assert not gizmo.dragging
        assert gizmo.mode is GizmoMode.ROTATE
        assert gizmo.hover is None

    def test_mode_accepts_strings_and_enums(self) -> None:
        gizmo = TransformGizmo()
        gizmo.set_mode("scale")
        assert gizmo.mode is GizmoMode.SCALE
        gizmo.set_mode(GizmoMode.MOVE)
        assert gizmo.mode is GizmoMode.MOVE
        with pytest.raises(ValueError):
            gizmo.set_mode("wobble")
