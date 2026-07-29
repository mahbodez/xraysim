"""Viewport camera with 3ds Max navigation (specification section 10.3).

===========================  ===========================
Input                        Action
===========================  ===========================
MMB drag                     Pan
Alt + MMB drag               Orbit
Ctrl + Alt + MMB drag        Zoom
Scroll wheel                 Zoom (cursor-centred)
===========================  ===========================

Cursor-centred zoom is the detail users notice: the point under the cursor must stay
under the cursor as the wheel turns. That requires unprojecting the cursor, scaling the
distance to the orbit target and shifting the target so the ray through the cursor is
preserved -- not simply moving the eye along the view axis.

This module contains no Qt: the widget translates events into these calls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

__all__ = ["STANDARD_VIEWS", "Camera"]

# Named views for the T/L/F/P shortcuts and the ViewCube.
# Values are (azimuth, elevation) in radians, in the scene's LPS frame.
STANDARD_VIEWS: dict[str, tuple[float, float]] = {
    "front": (0.0, 0.0),
    "back": (math.pi, 0.0),
    "left": (math.pi / 2, 0.0),
    "right": (-math.pi / 2, 0.0),
    "top": (0.0, math.pi / 2 - 1e-3),
    "bottom": (0.0, -math.pi / 2 + 1e-3),
    "perspective": (math.radians(-35.0), math.radians(25.0)),
}


@dataclass
class Camera:
    """An orbit camera.

    Attributes
    ----------
    target
        The orbit pivot, in world mm.
    distance
        Eye-to-target distance.
    azimuth, elevation
        Spherical angles [rad]. Elevation is clamped just short of the poles to avoid
        the up-vector degenerating.
    fov_y_deg
        Vertical field of view for the perspective projection.
    orthographic
        Standard views (T/L/F) use an orthographic projection, as in Max.
    """

    target: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    distance: float = 1000.0
    azimuth: float = math.radians(-35.0)
    elevation: float = math.radians(25.0)
    fov_y_deg: float = 45.0
    near: float = 1.0
    far: float = 100000.0
    orthographic: bool = False
    up_axis: NDArray[np.float64] = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    MIN_DISTANCE = 1.0
    MAX_ELEVATION = math.pi / 2 - 1e-3

    # ------------------------------------------------------------------ basis
    @property
    def eye(self) -> NDArray[np.float64]:
        """Eye position in world space."""
        ce, se = math.cos(self.elevation), math.sin(self.elevation)
        ca, sa = math.cos(self.azimuth), math.sin(self.azimuth)
        # LPS: +Z is superior, so elevation lifts along Z.
        offset = np.array([ce * sa, -ce * ca, se], dtype=np.float64)
        return self.target + offset * self.distance

    @property
    def forward(self) -> NDArray[np.float64]:
        """Unit vector from the eye toward the target."""
        d = self.target - self.eye
        return d / max(float(np.linalg.norm(d)), 1e-12)

    @property
    def right(self) -> NDArray[np.float64]:
        """Camera right vector."""
        r = np.cross(self.forward, self.up_axis)
        n = float(np.linalg.norm(r))
        if n < 1e-9:
            r = np.array([1.0, 0.0, 0.0])
            n = 1.0
        return r / n

    @property
    def up(self) -> NDArray[np.float64]:
        """Camera up vector, orthogonal to forward and right."""
        return np.cross(self.right, self.forward)

    # ------------------------------------------------------------------ matrices
    def view_matrix(self) -> NDArray[np.float64]:
        """World-to-camera matrix (OpenGL convention: camera looks down -Z)."""
        eye = self.eye
        f, r, u = self.forward, self.right, self.up
        m = np.eye(4, dtype=np.float64)
        m[0, :3] = r
        m[1, :3] = u
        m[2, :3] = -f
        m[:3, 3] = -m[:3, :3] @ eye
        return m

    def projection_matrix(self, aspect: float) -> NDArray[np.float64]:
        """Camera-to-clip matrix."""
        if self.orthographic:
            half_h = self.distance * math.tan(math.radians(self.fov_y_deg) * 0.5)
            half_w = half_h * aspect
            m = np.eye(4, dtype=np.float64)
            m[0, 0] = 1.0 / half_w
            m[1, 1] = 1.0 / half_h
            m[2, 2] = -2.0 / (self.far - self.near)
            m[2, 3] = -(self.far + self.near) / (self.far - self.near)
            return m
        f = 1.0 / math.tan(math.radians(self.fov_y_deg) * 0.5)
        m = np.zeros((4, 4), dtype=np.float64)
        m[0, 0] = f / aspect
        m[1, 1] = f
        m[2, 2] = (self.far + self.near) / (self.near - self.far)
        m[2, 3] = 2 * self.far * self.near / (self.near - self.far)
        m[3, 2] = -1.0
        return m

    def world_per_pixel(self, point: NDArray[np.float64], viewport_height: int) -> float:
        """World millimetres spanned by one vertical pixel at ``point``.

        The conversion every screen-space-sized overlay needs -- gizmo handles, pivot
        tripods, outline widths -- so that they keep a constant apparent size at any zoom
        and under either projection.
        """
        half = math.tan(math.radians(self.fov_y_deg) * 0.5)
        if self.orthographic:
            depth = self.distance
        else:
            offset = np.asarray(point, dtype=np.float64) - self.eye
            depth = max(float(offset @ self.forward), 1e-3)
        return 2.0 * depth * half / max(int(viewport_height), 1)

    def view_projection(self, aspect: float) -> NDArray[np.float64]:
        """Combined world-to-clip matrix."""
        return self.projection_matrix(aspect) @ self.view_matrix()

    # ------------------------------------------------------------------ navigation
    def retarget(self, point: NDArray[np.float64]) -> None:
        """Orbit around ``point`` from here, without moving the eye.

        The eye is *derived* from ``target``, ``distance``, ``azimuth`` and ``elevation``,
        so assigning ``target`` on its own teleports the camera: it keeps the old distance
        and angles and swings the eye to wherever they now point. That is what made the
        "orbit focal point" preference look broken -- picking a focal point threw the view
        away instead of changing what it pivoted about.

        Re-solving the spherical coordinates against the eye's current position changes
        only what the camera orbits, which is the whole point of the setting.
        """
        eye = self.eye
        offset = eye - np.asarray(point, dtype=np.float64)
        distance = float(np.linalg.norm(offset))
        if distance < self.MIN_DISTANCE:
            return
        u = offset / distance
        self.target = np.asarray(point, dtype=np.float64).copy()
        self.distance = distance
        self.elevation = float(
            np.clip(math.asin(np.clip(u[2], -1.0, 1.0)), -self.MAX_ELEVATION, self.MAX_ELEVATION)
        )
        # eye offset is [cos(el) sin(az), -cos(el) cos(az), sin(el)], so the azimuth comes
        # straight back out of the horizontal pair.
        self.azimuth = float(math.atan2(u[0], -u[1]))

    def orbit(self, dx_px: float, dy_px: float, speed: float = 0.006) -> None:
        """Alt + MMB drag."""
        self.azimuth -= dx_px * speed
        self.elevation = float(
            np.clip(self.elevation + dy_px * speed, -self.MAX_ELEVATION, self.MAX_ELEVATION)
        )

    def pan(self, dx_px: float, dy_px: float, viewport_height: int) -> None:
        """MMB drag. Pans in the camera plane, scaled so the scene tracks the cursor."""
        scale = 2.0 * self.distance * math.tan(math.radians(self.fov_y_deg) * 0.5)
        scale /= max(viewport_height, 1)
        self.target = self.target - self.right * dx_px * scale + self.up * dy_px * scale

    def dolly(self, delta: float, factor: float = 0.0025) -> None:
        """Ctrl + Alt + MMB drag: exponential zoom, so it feels linear at any scale."""
        self.distance = float(
            np.clip(self.distance * math.exp(-delta * factor), self.MIN_DISTANCE, 1e7)
        )

    def zoom_at_cursor(
        self, steps: float, cursor_ndc: tuple[float, float], aspect: float
    ) -> None:
        """Scroll wheel, cursor-centred.

        The point under the cursor stays under the cursor: the eye moves toward it and
        the orbit target shifts by the residual, rather than the camera simply dollying
        along its own axis (which slides the scene away from the pointer).
        """
        old_distance = self.distance
        self.distance = float(
            np.clip(self.distance * math.pow(0.9, steps), self.MIN_DISTANCE, 1e7)
        )
        delta = old_distance - self.distance
        if abs(delta) < 1e-12:
            return
        half_h = math.tan(math.radians(self.fov_y_deg) * 0.5)
        ndc_x, ndc_y = cursor_ndc
        direction = self.forward + self.right * (ndc_x * half_h * aspect) + self.up * (
            ndc_y * half_h
        )
        direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
        # Shift the target along the cursor ray by the distance the eye gained.
        self.target = self.target + (direction - self.forward) * delta

    def zoom_extents(
        self, bounds: tuple[NDArray[np.float64], NDArray[np.float64]], margin: float = 1.25
    ) -> None:
        """Z / Ctrl+Shift+Z: frame an AABB."""
        lo, hi = bounds
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        self.target = 0.5 * (lo + hi)
        radius = 0.5 * float(np.linalg.norm(hi - lo))
        if radius < 1e-6:
            radius = 100.0
        self.distance = float(
            margin * radius / max(math.tan(math.radians(self.fov_y_deg) * 0.5), 1e-6)
        )

    def set_standard_view(self, name: str, *, orthographic: bool | None = None) -> None:
        """T / L / F / P and the ViewCube."""
        key = name.lower()
        if key not in STANDARD_VIEWS:
            raise KeyError(f"unknown view {name!r}; available: {', '.join(STANDARD_VIEWS)}")
        self.azimuth, self.elevation = STANDARD_VIEWS[key]
        if orthographic is None:
            self.orthographic = key != "perspective"
        else:
            self.orthographic = orthographic

    # ------------------------------------------------------------------ picking
    def ray_through_ndc(
        self, ndc: tuple[float, float], aspect: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """World-space ray ``(origin, direction)`` through a normalised device coordinate."""
        half_h = math.tan(math.radians(self.fov_y_deg) * 0.5)
        ndc_x, ndc_y = ndc
        if self.orthographic:
            half = self.distance * half_h
            origin = (
                self.eye
                + self.right * (ndc_x * half * aspect)
                + self.up * (ndc_y * half)
            )
            return origin, self.forward
        direction = (
            self.forward
            + self.right * (ndc_x * half_h * aspect)
            + self.up * (ndc_y * half_h)
        )
        direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
        return self.eye, direction

    def copy(self) -> Camera:
        """Deep copy."""
        return Camera(
            target=self.target.copy(),
            distance=self.distance,
            azimuth=self.azimuth,
            elevation=self.elevation,
            fov_y_deg=self.fov_y_deg,
            near=self.near,
            far=self.far,
            orthographic=self.orthographic,
            up_axis=self.up_axis.copy(),
        )
