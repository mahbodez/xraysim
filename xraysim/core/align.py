"""Alignment (spec v2 section 8).

Two families:

* **Generic alignment** -- the Max ``Alt+A`` set: per-axis alignment of a selection to a
  target using minimum / centre / pivot / maximum anchors, orientation matching, quick
  align, align to view, snap to ground, distribute.
* **Radiographic setup** (section 8.3) -- standard projections, collinear
  source--isocenter--detector with a chosen lock, detector re-orthogonalisation, and
  aligning a volume back to its own patient coordinates. This is the high-value half:
  one click from "imported CT" to "geometrically correct chest PA" is the difference
  between a usable tool and a fiddly one.

Bounding boxes
--------------

Alignment uses :meth:`~xraysim.core.nodes.Node.bounds_world_exact`, never the loose
corner box. For a rotated object the world AABB of the *transformed local AABB corners*
is a strict over-estimate of the true world AABB, and aligning with it visibly
mis-places rotated anatomy -- surfaces that should touch end up separated by the
over-estimate. The loose box remains correct for viewport culling, which is what
:meth:`~xraysim.core.nodes.Node.bounds_world` is for.

Every function here returns transforms; nothing mutates a scene. The caller wraps the
result in commands so an alignment is one undo entry (section 8.4).

This module never imports Qt.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.pivot import pivot_world, scene_isocenter
from xraysim.core.transform import Transform, look_at_rotation, quat_to_matrix

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.nodes import Node
    from xraysim.core.scene import Scene

__all__ = [
    "STANDARD_PROJECTIONS",
    "AlignSpec",
    "Anchor",
    "GeometryReport",
    "Lock",
    "ReferenceFrame",
    "align_to_view",
    "align_volume_to_patient",
    "center_at",
    "center_at_isocenter",
    "compute_align",
    "constrain_collinear",
    "distribute",
    "geometry_report",
    "mate_faces",
    "orthogonalise_detector",
    "quick_align",
    "radiographic_setup",
    "snap_to_ground",
    "upright_by_principal_axes",
]

logger = get_logger(__name__)


class Anchor(enum.Enum):
    """Which point on an object an axis is aligned by."""

    MINIMUM = "minimum"
    CENTER = "center"
    PIVOT = "pivot"
    MAXIMUM = "maximum"


class ReferenceFrame(enum.Enum):
    """The frame the per-axis alignment is expressed in."""

    WORLD = "world"
    LOCAL = "local"
    SCREEN = "screen"
    PARENT = "parent"


@dataclass
class AlignSpec:
    """One Align Objects operation (section 8.1)."""

    axes: tuple[bool, bool, bool] = (True, True, True)
    frame: ReferenceFrame = ReferenceFrame.WORLD
    source_anchor: Anchor = Anchor.CENTER
    target_anchor: Anchor = Anchor.CENTER
    orientation_axes: tuple[bool, bool, bool] = (False, False, False)
    scale_axes: tuple[bool, bool, bool] = (False, False, False)
    screen_basis: NDArray[np.float64] | None = field(default=None, repr=False)
    """Camera right/up/forward as columns, needed only for ``ReferenceFrame.SCREEN``."""


def anchor_point(node: Node, anchor: Anchor, basis: NDArray[np.float64]) -> NDArray[np.float64]:
    """The anchor's position, measured in the frame whose axes are ``basis``' columns.

    The extremes are taken along the *reference frame's* axes rather than the world axes,
    which is what makes "align the minimum X in screen space" mean what a user expects
    when the camera is not looking down a world axis.
    """
    if anchor is Anchor.PIVOT:
        return basis.T @ pivot_world(node).translation
    lo, hi = _bounds_in_basis(node, basis)
    if anchor is Anchor.MINIMUM:
        return lo
    if anchor is Anchor.MAXIMUM:
        return hi
    return 0.5 * (lo + hi)


def _bounds_in_basis(
    node: Node, basis: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Tight bounds of the node's geometry, projected onto ``basis``' axes."""
    points = _world_points(node)
    projected = points @ basis
    return projected.min(axis=0), projected.max(axis=0)


def _world_points(node: Node) -> NDArray[np.float64]:
    """World-space points describing the node's extent.

    Mesh vertices where they exist -- the exact answer -- and the eight corners of the
    local box otherwise, for which the corner set *is* the geometry.
    """
    vertices = getattr(node, "vertices", None)
    if vertices is not None and len(vertices):
        return (
            np.asarray(vertices, dtype=np.float64) @ node.transform.matrix()[:3, :3].T
            + node.transform.translation
        )
    lo, hi = node.bounds_local()
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    )
    return corners @ node.transform.matrix()[:3, :3].T + node.transform.translation


def frame_basis(
    spec: AlignSpec, node: Node, target: Node, parent: Node | None = None
) -> NDArray[np.float64]:
    """Orthonormal basis (axes as columns) for the chosen reference frame."""
    if spec.frame is ReferenceFrame.WORLD:
        return np.eye(3)
    if spec.frame is ReferenceFrame.LOCAL:
        return quat_to_matrix(node.transform.rotation)
    if spec.frame is ReferenceFrame.PARENT:
        return np.eye(3) if parent is None else quat_to_matrix(parent.transform.rotation)
    if spec.screen_basis is None:
        logger.warning("screen reference frame requested with no camera basis; using world")
        return np.eye(3)
    return np.asarray(spec.screen_basis, dtype=np.float64).reshape(3, 3)


def compute_align(
    node: Node, target: Node, spec: AlignSpec, parent: Node | None = None
) -> Transform:
    """The node's new transform after aligning it to ``target`` per ``spec``.

    Orientation is applied first, because rotating the object changes its bounds and
    therefore the translation needed to bring the chosen anchors together. Doing it the
    other way round leaves the object correctly rotated and slightly mis-placed, which
    reads as a rounding bug rather than an ordering one.
    """
    result = node.transform.copy()

    if any(spec.orientation_axes):
        result.rotation = _blend_orientation(
            result.rotation, target.transform.rotation, spec.orientation_axes
        )

    if any(spec.scale_axes):
        scale = result.scale.copy()
        for axis, enabled in enumerate(spec.scale_axes):
            if enabled:
                scale[axis] = target.transform.scale[axis]
        result.scale = scale

    if any(spec.axes):
        basis = frame_basis(spec, node, target, parent)
        rotated = _with_transform(node, result)
        source_point = anchor_point(rotated, spec.source_anchor, basis)
        target_point = anchor_point(target, spec.target_anchor, basis)
        delta_in_frame = np.zeros(3)
        for axis, enabled in enumerate(spec.axes):
            if enabled:
                delta_in_frame[axis] = target_point[axis] - source_point[axis]
        result.translation = result.translation + basis @ delta_in_frame

    return result


def _with_transform(node: Node, transform: Transform) -> Any:
    """A shallow stand-in for ``node`` carrying a different transform.

    Needed because the translation step must measure the bounds of the object *as it will
    be after* the orientation step, not as it is now.
    """
    import copy as _copy

    clone = _copy.copy(node)
    clone.transform = transform
    return clone


def _blend_orientation(
    current: NDArray[np.float64],
    target: NDArray[np.float64],
    axes: tuple[bool, bool, bool],
) -> NDArray[np.float64]:
    """Take the selected axes from ``target``'s frame and keep the rest, re-orthonormalised."""
    from xraysim.core.transform import quat_from_matrix

    if all(axes):
        return np.asarray(target, dtype=np.float64).copy()
    current_basis = quat_to_matrix(current)
    target_basis = quat_to_matrix(target)
    basis = current_basis.copy()
    for axis, enabled in enumerate(axes):
        if enabled:
            basis[:, axis] = target_basis[:, axis]
    # Gram-Schmidt: taking one column from another frame leaves a non-orthogonal basis,
    # and a quaternion built from that silently encodes a shear as a rotation.
    q, _r = np.linalg.qr(basis)
    if np.linalg.det(q) < 0:
        q[:, 2] = -q[:, 2]
    for axis in range(3):
        if np.dot(q[:, axis], basis[:, axis]) < 0:
            q[:, axis] = -q[:, axis]
    if np.linalg.det(q) < 0:
        q[:, 2] = -q[:, 2]
    return quat_from_matrix(q)


# --------------------------------------------------------------------------- quick ops
def quick_align(node: Node, target: Node) -> Transform:
    """Snap the node's pivot onto the target's pivot (``Shift+A``)."""
    delta = pivot_world(target).translation - pivot_world(node).translation
    result = node.transform.copy()
    result.translation = result.translation + delta
    return result


def align_to_view(
    node: Node, view_direction: NDArray[np.float64], up: NDArray[np.float64], axis: int = 2
) -> Transform:
    """Point one of the node's local axes along the current view direction."""
    result = node.transform.copy()
    rotation = look_at_rotation(
        -np.asarray(view_direction, dtype=np.float64), np.asarray(up, dtype=np.float64)
    )
    if axis != 2:
        # look_at_rotation aims local -Z; rotate the frame so the requested axis lands there.
        from xraysim.core.transform import quat_from_axis_angle, quat_multiply

        swap = {
            0: quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), -np.pi / 2),
            1: quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), np.pi / 2),
        }[axis]
        rotation = quat_multiply(rotation, swap)
    result.rotation = rotation
    return result


def snap_to_ground(node: Node, ground_axis: int = 2, ground_level: float = 0.0) -> Transform:
    """Translate so the *exact* world bbox minimum along one axis sits at ``ground_level``.

    Exact, not loose: with the corner box a rotated object floats above the grid by the
    over-estimate, which looks like a physics bug and is really a bounds bug.
    """
    lo, _hi = node.bounds_world_exact()
    result = node.transform.copy()
    delta = np.zeros(3)
    delta[ground_axis] = ground_level - lo[ground_axis]
    result.translation = result.translation + delta
    return result


def center_at(node: Node, point: NDArray[np.float64]) -> Transform:
    """Move the node so its exact bbox centre lands on ``point``."""
    lo, hi = node.bounds_world_exact()
    result = node.transform.copy()
    result.translation = result.translation + (
        np.asarray(point, dtype=np.float64) - 0.5 * (lo + hi)
    )
    return result


def distribute(
    nodes: list[Node], axis: int = 0, pitch: float | None = None
) -> dict[str, Transform]:
    """Evenly space three or more objects along an axis.

    With no ``pitch`` the two extremes stay put and everything between is spread evenly;
    with a ``pitch`` the whole run is laid out at that spacing from the first object.
    """
    if len(nodes) < 3 and pitch is None:
        return {}
    ordered = sorted(nodes, key=lambda n: n.bounds_world_exact()[0][axis])
    centres = [0.5 * (n.bounds_world_exact()[0] + n.bounds_world_exact()[1]) for n in ordered]
    start = centres[0][axis]
    if pitch is None:
        span = centres[-1][axis] - start
        step = span / (len(ordered) - 1)
    else:
        step = float(pitch)

    result: dict[str, Transform] = {}
    for index, node in enumerate(ordered):
        wanted = start + step * index
        delta = np.zeros(3)
        delta[axis] = wanted - centres[index][axis]
        if abs(delta[axis]) < 1e-12:
            continue
        transform = node.transform.copy()
        transform.translation = transform.translation + delta
        result[node.node_id] = transform
    return result


def mate_faces(
    node: Node,
    point_a: NDArray[np.float64],
    normal_a: NDArray[np.float64],
    point_b: NDArray[np.float64],
    normal_b: NDArray[np.float64],
    *,
    offset: float = 0.0,
    twist_deg: float = 0.0,
) -> Transform:
    """Seat face A against face B: coincident points, opposed normals.

    Useful for placing a detector flush against a phantom, which is otherwise a fiddly
    two-rotation-and-a-translate job done by eye.
    """
    from xraysim.core.transform import quat_from_axis_angle, quat_multiply

    na = _unit(normal_a)
    nb = _unit(normal_b)
    rotation = _rotation_between(na, -nb)
    if abs(twist_deg) > 1e-12:
        rotation = quat_multiply(quat_from_axis_angle(-nb, np.radians(twist_deg)), rotation)

    result = node.transform.copy()
    result.rotation = quat_multiply(rotation, node.transform.rotation)
    matrix = quat_to_matrix(rotation)
    moved_a = matrix @ (np.asarray(point_a, dtype=np.float64) - node.transform.translation)
    moved_a += node.transform.translation
    result.translation = node.transform.translation + (
        np.asarray(point_b, dtype=np.float64) - moved_a - nb * offset
    )
    return result


def _unit(vector: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    v = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-15 else np.array([0.0, 0.0, 1.0])


def _rotation_between(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Shortest-arc quaternion taking unit vector ``a`` to unit vector ``b``."""
    from xraysim.core.transform import quat_from_axis_angle, quat_identity, quat_normalize

    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return quat_identity()
    if dot < -1.0 + 1e-12:
        # Antiparallel: any perpendicular axis is a valid half turn.
        perpendicular = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if float(np.linalg.norm(perpendicular)) < 1e-9:
            perpendicular = np.cross(a, np.array([0.0, 1.0, 0.0]))
        return quat_from_axis_angle(perpendicular, np.pi)
    axis = np.cross(a, b)
    return quat_normalize(
        np.array([1.0 + dot, axis[0], axis[1], axis[2]], dtype=np.float64)
    )


def upright_by_principal_axes(node: Node) -> Transform:
    """Rotate the node so its principal axes line up with the world axes (PCA)."""
    from xraysim.core.pivot import principal_axes
    from xraysim.core.transform import quat_from_matrix

    points = _world_points(node)
    centre, basis = principal_axes(points)
    correction = quat_from_matrix(basis.T)
    from xraysim.core.transform import quat_multiply

    result = node.transform.copy()
    result.rotation = quat_multiply(correction, node.transform.rotation)
    rotated_centre = quat_to_matrix(correction) @ (centre - node.transform.translation)
    result.translation = node.transform.translation + (
        centre - node.transform.translation - rotated_centre
    )
    return result


def align_volume_to_patient(node: Node) -> Transform:
    """Reset a volume's transform to the orientation implied by its stored affine.

    Undoes any manual rotation and puts the volume back in the patient coordinate system
    the source study defined. The convention (LPS or RAS) is on the node and is reported
    to the user rather than assumed: getting it wrong produces silently mirrored anatomy.
    """
    from xraysim.core.transform import quat_from_matrix

    affine = getattr(node, "affine", None)
    result = node.transform.copy()
    if affine is None:
        result.rotation = np.array([1.0, 0.0, 0.0, 0.0])
        return result
    basis = np.asarray(affine, dtype=np.float64)[:3, :3]
    norms = np.linalg.norm(basis, axis=0)
    norms[norms < 1e-12] = 1.0
    rotation = basis / norms
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] = -rotation[:, 0]
    result.rotation = quat_from_matrix(rotation)
    return result


# --------------------------------------------------------------------------- radiographic
STANDARD_PROJECTIONS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "PA": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "AP": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "Left lateral": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "Right lateral": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "Axial": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
}
"""Beam direction (source to detector) and detector up, in the scene's LPS convention.

+X patient left, +Y patient posterior, +Z patient superior, so a PA projection travels
from posterior (+Y) toward anterior (-Y).
"""


class Lock(enum.Enum):
    """What stays fixed when the source--isocenter--detector chain is re-solved."""

    SID = "sid"
    """Keep the source-to-image distance; move both source and detector."""

    SOD = "sod"
    """Keep the source-to-object distance; move the detector only."""

    DETECTOR = "detector"
    """Keep the detector where it is; move the source only."""


@dataclass(frozen=True)
class GeometryReport:
    """The numbers a user must be able to check rather than trust (section 8.3)."""

    sid_mm: float
    sod_mm: float
    magnification: float
    field_at_detector_mm: tuple[float, float]
    detector_size_mm: tuple[float, float]
    coverage_fraction: float

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"SID {self.sid_mm:.1f} mm | SOD {self.sod_mm:.1f} mm | "
            f"mag {self.magnification:.3f} | field "
            f"{self.field_at_detector_mm[0]:.0f}x{self.field_at_detector_mm[1]:.0f} mm "
            f"on {self.detector_size_mm[0]:.0f}x{self.detector_size_mm[1]:.0f} mm "
            f"({self.coverage_fraction * 100:.0f}% coverage)"
        )


def geometry_report(scene: Scene, isocenter: NDArray[np.float64] | None = None) -> GeometryReport:
    """Measure the current projection geometry.

    Shown before and after every radiographic operation, so the user can verify the
    geometry numerically instead of eyeballing a viewport.
    """
    source = scene.source_node
    detector = scene.detector_node
    if source is None or detector is None or detector.detector is None:
        return GeometryReport(float("nan"), float("nan"), float("nan"), (0.0, 0.0), (0.0, 0.0), 0.0)

    centre = scene_isocenter(scene) if isocenter is None else np.asarray(isocenter, float)
    sid = float(np.linalg.norm(detector.transform.translation - source.transform.translation))
    sod = float(np.linalg.norm(centre - source.transform.translation))
    magnification = sid / sod if sod > 1e-9 else float("nan")

    collimation = getattr(source.source, "collimation", None)
    size = detector.detector.geometry.size_mm
    panel: tuple[float, float] = (float(size[0]), float(size[1]))
    field: tuple[float, float]
    if collimation is None:
        field = panel
    else:
        reference = float(getattr(collimation, "reference_distance_mm", sid) or sid)
        scale = sid / reference if reference > 1e-9 else 1.0
        field = (
            float(collimation.width_mm) * scale,
            float(collimation.height_mm) * scale,
        )
    coverage = 0.0
    if panel[0] > 0 and panel[1] > 0:
        coverage = min(field[0] / panel[0], 1.0) * min(field[1] / panel[1], 1.0)
    return GeometryReport(sid, sod, magnification, field, panel, coverage)


def radiographic_setup(
    scene: Scene,
    projection: str,
    *,
    sid_mm: float,
    sod_mm: float | None = None,
    isocenter: NDArray[np.float64] | None = None,
    oblique_deg: float = 0.0,
) -> dict[str, Transform]:
    """Place source and detector for a standard projection (section 8.3).

    Returns ``{node_id: transform}`` for the source and detector: collinear through the
    isocenter, detector plane perpendicular to the central ray, patient axis correctly
    oriented.

    ``oblique_deg`` rotates the beam about the patient's superior-inferior axis, which is
    what "RAO 45" means and what a generic Align dialog cannot express.
    """
    source = scene.source_node
    detector = scene.detector_node
    if source is None or detector is None:
        raise ValueError("the scene needs both a source and a detector")
    if projection not in STANDARD_PROJECTIONS:
        raise ValueError(
            f"unknown projection {projection!r}; "
            f"available: {', '.join(STANDARD_PROJECTIONS)}"
        )

    direction, up = STANDARD_PROJECTIONS[projection]
    d = np.asarray(direction, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    if abs(oblique_deg) > 1e-12:
        d = _rotate_about(d, u, np.radians(oblique_deg))

    centre = scene_isocenter(scene) if isocenter is None else np.asarray(isocenter, float)
    object_distance = sod_mm if sod_mm is not None else max(sid_mm - 150.0, 0.5 * sid_mm)

    source_transform = source.transform.copy()
    source_transform.translation = centre - d * object_distance
    source_transform.rotation = look_at_rotation(d, u)

    detector_transform = detector.transform.copy()
    detector_transform.translation = centre + d * (sid_mm - object_distance)
    # The panel's +Z normal points back toward the source.
    detector_transform.rotation = look_at_rotation(-d, u)

    return {
        source.node_id: source_transform,
        detector.node_id: detector_transform,
    }


def _rotate_about(
    vector: NDArray[np.float64], axis: NDArray[np.float64], angle_rad: float
) -> NDArray[np.float64]:
    """Rodrigues rotation of ``vector`` about ``axis``."""
    a = _unit(axis)
    v = np.asarray(vector, dtype=np.float64)
    rotated = (
        v * np.cos(angle_rad)
        + np.cross(a, v) * np.sin(angle_rad)
        + a * float(np.dot(a, v)) * (1.0 - np.cos(angle_rad))
    )
    return np.asarray(rotated, dtype=np.float64)


def constrain_collinear(
    scene: Scene,
    *,
    lock: Lock = Lock.SID,
    isocenter: NDArray[np.float64] | None = None,
) -> dict[str, Transform]:
    """Re-solve source--isocenter--detector so the three are collinear (section 8.3).

    Which of the three moves is the user's choice, not the code's: keeping SID fixed is
    right when a technique chart specifies it, keeping the detector fixed is right when
    the panel is physically bolted down.
    """
    source = scene.source_node
    detector = scene.detector_node
    if source is None or detector is None:
        raise ValueError("the scene needs both a source and a detector")

    centre = scene_isocenter(scene) if isocenter is None else np.asarray(isocenter, float)
    to_detector = detector.transform.translation - source.transform.translation
    distance = float(np.linalg.norm(to_detector))
    if distance < 1e-9:
        raise ValueError("source and detector are coincident")
    direction = to_detector / distance
    sod = float(np.linalg.norm(centre - source.transform.translation))
    up = np.array([0.0, 0.0, 1.0])

    source_transform = source.transform.copy()
    detector_transform = detector.transform.copy()

    if lock is Lock.DETECTOR:
        # Keep the panel; put the source on the far side of the isocenter from it.
        axis = detector.transform.translation - centre
        axis_length = float(np.linalg.norm(axis))
        if axis_length < 1e-9:
            raise ValueError("the detector sits on the isocenter")
        direction = axis / axis_length
        source_transform.translation = centre - direction * max(sod, 1e-3)
    elif lock is Lock.SOD:
        source_transform.translation = centre - direction * sod
        detector_transform.translation = centre + direction * max(distance - sod, 1e-3)
    else:  # Lock.SID
        source_transform.translation = centre - direction * sod
        detector_transform.translation = centre + direction * (distance - sod)

    source_transform.rotation = look_at_rotation(direction, up)
    detector_transform.rotation = look_at_rotation(-direction, up)
    return {
        source.node_id: source_transform,
        detector.node_id: detector_transform,
    }


def orthogonalise_detector(scene: Scene) -> dict[str, Transform]:
    """One-click re-orthogonalisation of the detector to the central ray."""
    source = scene.source_node
    detector = scene.detector_node
    if source is None or detector is None:
        raise ValueError("the scene needs both a source and a detector")
    direction = detector.transform.translation - source.transform.translation
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        raise ValueError("source and detector are coincident")
    transform = detector.transform.copy()
    transform.rotation = look_at_rotation(-direction / norm, np.array([0.0, 0.0, 1.0]))
    return {detector.node_id: transform}


def center_at_isocenter(
    node: Node, scene: Scene, isocenter: NDArray[np.float64] | None = None
) -> Transform:
    """Move an object so its exact bbox centre sits on the isocenter."""
    centre = scene_isocenter(scene) if isocenter is None else np.asarray(isocenter, float)
    return center_at(node, centre)
