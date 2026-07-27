"""Pivot quick operations (spec v2 section 7.4).

Each function computes a **target pivot frame in world space** for a node. Nothing here
mutates a scene: the caller wraps the result in a
:class:`~xraysim.core.commands.SetPivotCommand`, so every pivot edit is undoable and
serialisable like any other scene mutation (spec v2 section 0, rule 2).

The generic operations are the Max set. The domain-specific ones below them are the point
of the feature for this application:

* **Pivot to beam isocenter.** Rotating a patient volume about the isocenter is precisely
  the operation needed to generate controlled-rotation radiographs. Without it, every
  rotation also translates the anatomy through the beam, and the resulting dataset
  confounds rotation with translation.
* **Pivot to detector normal**, so one pivot axis *is* the central ray.
* **Pivot to principal axes**, a one-click upright for an arbitrarily oriented
  segmentation.

This module never imports Qt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.pivot import (
    basis_to_rotation,
    look_along,
    mesh_volume_centroid,
    pivot_world,
    principal_axes,
    scene_isocenter,
)
from xraysim.core.transform import Transform, quat_identity

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.nodes import Node
    from xraysim.core.scene import Scene

__all__ = [
    "PIVOT_OPERATIONS",
    "pivot_align_to_object",
    "pivot_align_to_world",
    "pivot_to_bbox_center",
    "pivot_to_bbox_extreme",
    "pivot_to_detector_normal",
    "pivot_to_isocenter",
    "pivot_to_point",
    "pivot_to_principal_axes",
    "pivot_to_selection_center",
    "pivot_to_volume_centroid",
    "pivot_to_volume_origin",
    "pivot_to_world_origin",
    "reset_pivot",
]

logger = get_logger(__name__)


def _frame(position: NDArray[np.float64], rotation: NDArray[np.float64] | None = None) -> Transform:
    """A rigid pivot frame at ``position`` with the given rotation (world axes by default)."""
    return Transform(
        translation=np.asarray(position, dtype=np.float64).reshape(3),
        rotation=quat_identity() if rotation is None else rotation,
    )


def _keep_rotation(node: Node, position: NDArray[np.float64]) -> Transform:
    """Move the pivot to ``position`` without changing its orientation."""
    return _frame(position, pivot_world(node).rotation.copy())


# --------------------------------------------------------------------------- generic
def pivot_to_bbox_center(node: Node) -> Transform:
    """Centre the pivot on the object's world bounding box."""
    lo, hi = node.bounds_world_exact()
    return _keep_rotation(node, 0.5 * (lo + hi))


def pivot_to_volume_centroid(node: Node) -> Transform:
    """Centre the pivot on the mesh's *volume* centroid (divergence theorem).

    For asymmetric organs this differs noticeably from the bounding-box centre, and it is
    the centre that means something. A non-watertight mesh has no well-defined interior,
    so this falls back to the bounding-box centre and says so in the log rather than
    returning a confidently wrong point.
    """
    vertices = getattr(node, "vertices", None)
    faces = getattr(node, "faces", None)
    if vertices is None or faces is None or len(faces) == 0:
        return pivot_to_bbox_center(node)
    centroid_local, volume = mesh_volume_centroid(vertices, faces)
    if abs(volume) < 1e-9 or not getattr(node, "is_watertight", False):
        logger.warning(
            "%s is not watertight, so it has no well-defined volume centroid; "
            "using the bounding-box centre instead",
            node.name,
        )
        return pivot_to_bbox_center(node)
    return _keep_rotation(node, node.transform.transform_point(centroid_local))


def pivot_align_to_object(node: Node) -> Transform:
    """Give the pivot the object's own local axes, keeping its position."""
    return _frame(pivot_world(node).translation.copy(), node.transform.rotation.copy())


def pivot_align_to_world(node: Node) -> Transform:
    """Give the pivot world axes, keeping its position."""
    return _frame(pivot_world(node).translation.copy())


def pivot_align_to_parent(node: Node, parent: Node | None) -> Transform:
    """Give the pivot the parent's axes; with no parent this is Align to World."""
    if parent is None:
        return pivot_align_to_world(node)
    return _frame(pivot_world(node).translation.copy(), parent.transform.rotation.copy())


def pivot_to_bbox_extreme(node: Node, axis: int, maximum: bool = False) -> Transform:
    """Put the pivot on the object's bbox minimum or maximum along one world axis.

    "Place on ground" is this with ``axis=2, maximum=False``: the pivot lands on the
    object's lowest point, so a subsequent move to z=0 seats it exactly on the grid.
    """
    lo, hi = node.bounds_world_exact()
    centre = 0.5 * (lo + hi)
    centre[axis] = hi[axis] if maximum else lo[axis]
    return _keep_rotation(node, centre)


def pivot_to_world_origin(node: Node) -> Transform:
    """Move the pivot to the world origin, keeping its orientation."""
    return _keep_rotation(node, np.zeros(3))


def pivot_to_point(node: Node, point: NDArray[np.float64]) -> Transform:
    """Snap the pivot to an arbitrary world point (a vertex, edge midpoint, face centre).

    The caller supplies the point from the same ray query the viewport uses for hover
    picking, which already returns the hit position and surface normal.
    """
    return _keep_rotation(node, np.asarray(point, dtype=np.float64).reshape(3))


def pivot_to_selection_center(nodes: list[Node]) -> Transform:
    """The centre of a multi-object selection's combined bounding box."""
    if not nodes:
        return Transform()
    boxes = [n.bounds_world_exact() for n in nodes]
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    return _frame(0.5 * (lo + hi))


def reset_pivot(node: Node) -> Transform:
    """Return the pivot to the object's own origin and axes -- ``P_offset = I``."""
    from xraysim.core.pivot import rigid_part

    return rigid_part(node.transform)


# --------------------------------------------------------------------------- domain
def pivot_to_isocenter(node: Node, scene: Scene) -> Transform:
    """Put the pivot on the beam isocenter, oriented to the central ray.

    This is the operation that makes a controlled-rotation dataset possible: rotate the
    patient about *this* frame and the projected anatomy spins in place instead of
    sweeping across the detector.
    """
    centre = scene_isocenter(scene)
    source = scene.source_node
    if source is None:
        return _keep_rotation(node, centre)
    return _frame(centre, look_along(source.direction, np.array([0.0, 0.0, 1.0])))


def pivot_to_detector_normal(node: Node, scene: Scene) -> Transform:
    """Orient the pivot so its -Z axis is the central ray, keeping its position."""
    source = scene.source_node
    detector = scene.detector_node
    if source is None or detector is None:
        return pivot_align_to_world(node)
    direction = detector.transform.translation - source.transform.translation
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return pivot_align_to_world(node)
    return _frame(
        pivot_world(node).translation.copy(),
        look_along(direction / norm, np.array([0.0, 0.0, 1.0])),
    )


def pivot_to_volume_origin(node: Node) -> Transform:
    """Put the pivot on a volume's stored DICOM/NIfTI origin, with patient axes.

    Not the same as the bounding-box centre: the origin is the point the source image's
    affine is written about, so a pose expressed relative to it is comparable with the
    original study.
    """
    origin_local = np.asarray(getattr(node, "origin_mm", np.zeros(3)), dtype=np.float64)
    return _frame(
        node.transform.transform_point(origin_local), node.transform.rotation.copy()
    )


def pivot_to_volume_center(node: Node) -> Transform:
    """Centre of a volume's voxel grid, with the volume's own axes."""
    lo, hi = node.bounds_local()
    return _frame(
        node.transform.transform_point(0.5 * (lo + hi)), node.transform.rotation.copy()
    )


def pivot_to_principal_axes(node: Node, threshold_density: float = 0.2) -> Transform:
    """PCA of the mesh vertices, or of a volume's thresholded mass distribution.

    ``threshold_density`` excludes air from a CT volume before the moment computation; a
    chest volume is mostly air, and including it drags the principal axes toward the
    scanner's field of view rather than the patient's.
    """
    vertices = getattr(node, "vertices", None)
    if vertices is not None and len(vertices):
        centre_local, basis_local = principal_axes(np.asarray(vertices, dtype=np.float64))
    else:
        density = getattr(node, "density", None)
        if density is None or density.size == 0:
            return pivot_align_to_object(node)
        centre_local, basis_local = _volume_principal_axes(node, threshold_density)

    world_basis = node.transform.matrix()[:3, :3] @ basis_local
    world_basis /= np.linalg.norm(world_basis, axis=0, keepdims=True)
    return _frame(
        node.transform.transform_point(centre_local), basis_to_rotation(world_basis)
    )


def _volume_principal_axes(
    node: Any, threshold_density: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mass-weighted principal axes of a voxel volume, in its local frame.

    Subsampled on a stride so a 512^3 study does not build a 134-million-row point set
    just to find an orientation; the axes of a mass distribution are not sensitive to
    that.
    """
    density = np.asarray(node.density, dtype=np.float32)
    stride = max(1, round((density.size / 2.0e6) ** (1.0 / 3.0)))
    sub = density[::stride, ::stride, ::stride]
    mask = sub > threshold_density
    if not mask.any():
        return np.zeros(3), np.eye(3)
    zi, yi, xi = np.nonzero(mask)
    weights = sub[zi, yi, xi].astype(np.float64)
    voxels = np.stack([xi, yi, zi], axis=1).astype(np.float64) * stride
    points = node.origin_mm + voxels * node.spacing_mm
    return principal_axes(points, weights)


PIVOT_OPERATIONS: dict[str, str] = {
    "center_bbox": "Center to Object (bounding box)",
    "center_volume": "Center to Object (volume centroid)",
    "align_object": "Align to Object",
    "align_world": "Align to World",
    "align_parent": "Align to Parent",
    "place_on_ground": "Move to bbox Minimum (place on ground)",
    "world_origin": "Move to World Origin",
    "reset": "Reset Pivot",
    "selection_center": "Pivot to Selection Centre",
    "isocenter": "Pivot to Beam Isocenter",
    "detector_normal": "Pivot to Detector Normal",
    "volume_center": "Pivot to Volume Centre",
    "volume_origin": "Pivot to DICOM Origin",
    "principal_axes": "Pivot to Principal Axes (PCA)",
}
"""Operation id to menu label, so the GUI enumerates these rather than hard-coding them."""


def apply_operation(
    operation: str, node: Node, scene: Scene, *, selection: list[Node] | None = None
) -> Transform:
    """Dispatch a named quick operation, returning the target pivot frame."""
    if operation == "center_bbox":
        return pivot_to_bbox_center(node)
    if operation == "center_volume":
        return pivot_to_volume_centroid(node)
    if operation == "align_object":
        return pivot_align_to_object(node)
    if operation == "align_world":
        return pivot_align_to_world(node)
    if operation == "align_parent":
        return pivot_align_to_parent(node, None)
    if operation == "place_on_ground":
        return pivot_to_bbox_extreme(node, axis=2, maximum=False)
    if operation == "world_origin":
        return pivot_to_world_origin(node)
    if operation == "reset":
        return reset_pivot(node)
    if operation == "selection_center":
        return pivot_to_selection_center(selection or [node])
    if operation == "isocenter":
        return pivot_to_isocenter(node, scene)
    if operation == "detector_normal":
        return pivot_to_detector_normal(node, scene)
    if operation == "volume_center":
        return pivot_to_volume_center(node)
    if operation == "volume_origin":
        return pivot_to_volume_origin(node)
    if operation == "principal_axes":
        return pivot_to_principal_axes(node)
    raise ValueError(f"unknown pivot operation {operation!r}")
