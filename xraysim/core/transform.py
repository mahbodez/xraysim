"""Rigid transforms: translation + rotation (quaternion) + optional scale.

Specification section 1 locks geometry to *rigid* transforms -- meaning no deformation,
no modifier stack, no non-rigid registration. A uniform/anisotropic object-to-world
scale is still supported because it is needed for unit conversion on import and because
the Max-style Scale gizmo (section 10.3) must do something; it is an affine map of the
object, never a deformation of it.

Conventions
-----------
* Column-vector convention: ``p_world = M @ p_local`` with ``M`` 4x4 row-major.
* Composition order is ``M = T @ R @ S``.
* Quaternions are ``(w, x, y, z)``, unit norm.
* Angles are radians internally (section 0.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

Vec3 = NDArray[np.float64]
Mat4 = NDArray[np.float64]
Quat = NDArray[np.float64]

__all__ = [
    "Transform",
    "look_at_rotation",
    "quat_from_axis_angle",
    "quat_from_euler_xyz",
    "quat_from_matrix",
    "quat_identity",
    "quat_multiply",
    "quat_normalize",
    "quat_to_euler_xyz",
    "quat_to_euler_xyz_near",
    "quat_to_matrix",
]


def quat_identity() -> Quat:
    """The identity rotation ``(w, x, y, z) = (1, 0, 0, 0)``."""
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_normalize(q: NDArray[np.float64]) -> Quat:
    """Return ``q`` scaled to unit norm; falls back to identity for a null quaternion."""
    n = float(np.linalg.norm(q))
    if n < 1e-15:
        return quat_identity()
    return np.asarray(q, dtype=np.float64) / n


def quat_from_axis_angle(axis: NDArray[np.float64], angle_rad: float) -> Quat:
    """Quaternion for a rotation of ``angle_rad`` about ``axis`` (need not be unit)."""
    a = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-15:
        return quat_identity()
    a = a / n
    h = 0.5 * angle_rad
    s = math.sin(h)
    return np.array([math.cos(h), a[0] * s, a[1] * s, a[2] * s], dtype=np.float64)


def quat_multiply(a: Quat, b: Quat) -> Quat:
    """Hamilton product ``a * b`` (apply ``b`` first, then ``a``)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def quat_conjugate(q: Quat) -> Quat:
    """Conjugate (= inverse for unit quaternions)."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_to_matrix(q: Quat) -> NDArray[np.float64]:
    """Convert a unit quaternion to a 3x3 rotation matrix."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_from_matrix(m: NDArray[np.float64]) -> Quat:
    """Convert a 3x3 rotation matrix to a unit quaternion (Shepperd's method)."""
    m = np.asarray(m, dtype=np.float64)[:3, :3]
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        )
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        )
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array(
            [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        )
    return quat_normalize(q)


def quat_from_euler_xyz(rx: float, ry: float, rz: float) -> Quat:
    """Quaternion from intrinsic X-then-Y-then-Z Euler angles [rad] (UI convention)."""
    qx = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), rx)
    qy = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), ry)
    qz = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), rz)
    return quat_multiply(qz, quat_multiply(qy, qx))


def _euler_branches(q: Quat) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Both XYZ Euler solutions for ``q``.

    Every rotation has two XYZ decompositions, related by ``(rx+pi, pi-ry, rz+pi)``. They
    describe the *same* orientation, so a decomposition that always returns the first one
    is free to hand back ``(180, 0, 180)`` for what the user typed as ``(0, 180, 0)``.
    """
    m = quat_to_matrix(q)
    sy = max(-1.0, min(1.0, float(-m[2, 0])))
    ry = math.asin(sy)
    if abs(sy) < 0.999999:
        rx = math.atan2(m[2, 1], m[2, 2])
        rz = math.atan2(m[1, 0], m[0, 0])
    else:
        # Gimbal lock: rx and rz are not separable, so put the whole turn on rx.
        rx = math.atan2(-m[1, 2], m[1, 1])
        rz = 0.0
    return (rx, ry, rz), (rx + math.pi, math.pi - ry, rz + math.pi)


def _wrap_near(angle: float, reference: float) -> float:
    """``angle`` shifted by whole turns to sit closest to ``reference``."""
    return angle - 2.0 * math.pi * round((angle - reference) / (2.0 * math.pi))


def quat_to_euler_xyz_near(
    q: Quat, reference: tuple[float, float, float]
) -> tuple[float, float, float]:
    """XYZ Euler angles for ``q`` [rad], chosen closest to ``reference``.

    Both branches and all whole-turn offsets describe the same orientation, so the UI can
    keep showing the angles the user typed instead of an equivalent set that jumps between
    axes. Pass ``(0, 0, 0)`` to get the plainest representation of a rotation.
    """
    best: tuple[float, float, float] | None = None
    best_distance = math.inf
    for branch in _euler_branches(q):
        candidate = tuple(_wrap_near(a, r) for a, r in zip(branch, reference))
        distance = sum((a - r) ** 2 for a, r in zip(candidate, reference))
        if distance < best_distance - 1e-12:
            best_distance = distance
            best = (candidate[0], candidate[1], candidate[2])
    assert best is not None
    return best


def quat_to_euler_xyz(q: Quat) -> tuple[float, float, float]:
    """Inverse of :func:`quat_from_euler_xyz`; returns ``(rx, ry, rz)`` in radians.

    Of the two equivalent decompositions this returns the one closest to zero, so a half
    turn about Y reads as ``(0, 180, 0)`` rather than the equally valid ``(180, 0, 180)``.
    """
    return quat_to_euler_xyz_near(q, (0.0, 0.0, 0.0))


def look_at_rotation(forward: NDArray[np.float64], up: NDArray[np.float64]) -> Quat:
    """Rotation mapping local -Z onto ``forward`` and local +Y toward ``up``.

    Uses the OpenGL/DCC camera convention (camera looks down its local -Z axis).
    """
    f = np.asarray(forward, dtype=np.float64)
    f = f / max(float(np.linalg.norm(f)), 1e-15)
    u = np.asarray(up, dtype=np.float64)
    right = np.cross(f, u)
    if float(np.linalg.norm(right)) < 1e-9:  # forward parallel to up
        u = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        right = np.cross(f, u)
    right /= float(np.linalg.norm(right))
    true_up = np.cross(right, f)
    m = np.column_stack([right, true_up, -f])
    return quat_from_matrix(m)


@dataclass
class Transform:
    """An object-to-world affine transform ``T @ R @ S``.

    Attributes
    ----------
    translation
        Position in world millimetres.
    rotation
        Unit quaternion ``(w, x, y, z)``.
    scale
        Per-axis scale factors (default 1). Scale is an affine map of the object, not a
        deformation of its geometry; see the module docstring.
    """

    translation: Vec3 = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    rotation: Quat = field(default_factory=quat_identity)
    scale: Vec3 = field(default_factory=lambda: np.ones(3, dtype=np.float64))

    def __post_init__(self) -> None:
        self.translation = np.asarray(self.translation, dtype=np.float64).reshape(3)
        self.rotation = quat_normalize(np.asarray(self.rotation, dtype=np.float64).reshape(4))
        self.scale = np.asarray(self.scale, dtype=np.float64).reshape(3)

    # ---------------------------------------------------------------- matrices
    def matrix(self) -> Mat4:
        """4x4 object-to-world matrix."""
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = quat_to_matrix(self.rotation) * self.scale[np.newaxis, :]
        m[:3, 3] = self.translation
        return m

    def inverse_matrix(self) -> Mat4:
        """4x4 world-to-object matrix (analytic inverse; no LU decomposition)."""
        r_t = quat_to_matrix(self.rotation).T
        inv_s = 1.0 / self.scale
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = inv_s[:, np.newaxis] * r_t
        m[:3, 3] = -m[:3, :3] @ self.translation
        return m

    @property
    def is_rigid(self) -> bool:
        """True when the scale is (numerically) unity on every axis."""
        return bool(np.allclose(self.scale, 1.0, atol=1e-12))

    # ---------------------------------------------------------------- points
    def transform_point(self, p: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map object-space point(s) to world space, preserving the input shape."""
        arr = np.asarray(p, dtype=np.float64)
        out = np.atleast_2d(arr) @ self.matrix()[:3, :3].T + self.translation
        return out.reshape(arr.shape)

    def transform_direction(self, d: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map object-space direction(s) to world space (no translation, no re-normalising)."""
        arr = np.asarray(d, dtype=np.float64)
        out = np.atleast_2d(arr) @ self.matrix()[:3, :3].T
        return out.reshape(arr.shape)

    # ---------------------------------------------------------------- algebra
    def compose(self, other: Transform) -> Transform:
        """Return ``self ∘ other`` (apply ``other`` first). Exact only for rigid ``other``."""
        m = self.matrix() @ other.matrix()
        return Transform.from_matrix(m)

    @classmethod
    def from_matrix(cls, m: Mat4) -> Transform:
        """Decompose a 4x4 affine matrix into translation / rotation / scale."""
        m = np.asarray(m, dtype=np.float64)
        translation = m[:3, 3].copy()
        basis = m[:3, :3]
        scale = np.linalg.norm(basis, axis=0)
        scale = np.where(scale < 1e-15, 1.0, scale)
        rot = basis / scale[np.newaxis, :]
        if np.linalg.det(rot) < 0:  # mirrored: fold the flip into the scale
            scale[0] = -scale[0]
            rot[:, 0] = -rot[:, 0]
        return cls(translation=translation, rotation=quat_from_matrix(rot), scale=scale)

    def copy(self) -> Transform:
        """Deep copy (arrays included)."""
        return replace(
            self,
            translation=self.translation.copy(),
            rotation=self.rotation.copy(),
            scale=self.scale.copy(),
        )

    # ---------------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict[str, list[float]]:
        """JSON-friendly form; rotation is exported as XYZ Euler *degrees* (section 0.3)."""
        rx, ry, rz = quat_to_euler_xyz(self.rotation)
        return {
            "translation_mm": [float(v) for v in self.translation],
            "rotation_deg": [math.degrees(rx), math.degrees(ry), math.degrees(rz)],
            "scale": [float(v) for v in self.scale],
        }

    @classmethod
    def from_dict(cls, d: dict[str, list[float]]) -> Transform:
        """Inverse of :meth:`to_dict`."""
        rot_deg = d.get("rotation_deg", [0.0, 0.0, 0.0])
        return cls(
            translation=np.asarray(d.get("translation_mm", [0.0, 0.0, 0.0]), dtype=np.float64),
            rotation=quat_from_euler_xyz(*(math.radians(v) for v in rot_deg)),
            scale=np.asarray(d.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64),
        )
