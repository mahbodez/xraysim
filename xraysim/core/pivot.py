r"""Pivot points (spec v2 section 7).

Every node carries **two** rigid transforms plus its scale:

.. math:: M_{geom} = M_{pivot} \cdot P_{offset} \cdot S

* :math:`M_{pivot}` -- the world transform of the pivot frame. This is what the transform
  tools manipulate.
* :math:`P_{offset}` -- a *rigid* transform from the pivot frame to the geometry frame.
* :math:`S` -- the node's scale, applied **innermost**, in the geometry's own frame.

The invariant
-------------

Moving the pivot by :math:`\Delta P` (expressed in the pivot frame) while leaving the
geometry where it is:

.. math::
    M_{pivot}' = M_{pivot} \cdot \Delta P \qquad
    P_{offset}' = \Delta P^{-1} \cdot P_{offset}

so that :math:`M_{pivot}' \cdot P_{offset}' = M_{pivot} \cdot P_{offset}` -- the geometry
does not move. :func:`move_pivot` implements exactly that, and
``tests/unit/test_pivot.py`` asserts it to 1e-9 over a thousand randomised
:math:`\Delta P` before any of the operations below are trusted.

Storage
-------

The node keeps ``transform`` (:math:`M_{geom}`, unchanged in meaning from before pivots
existed) and ``pivot_offset`` (:math:`P_{offset}`). :math:`M_{pivot}` is derived. That
choice matters: the renderer, the render cache, the AOVs and the scene file all consume
``node.transform``, and none of them had to change. A scene written before pivots existed
loads with :math:`P_{offset} = I` and renders identically.

Why no shear (section 7.2)
--------------------------

A rotated pivot combined with non-uniform scale produces shear, which no TRS
decomposition can represent and which would silently corrupt every subsequent transform.
This module avoids the problem by construction rather than by restricting the user: the
scale is applied **innermost**, in the geometry's own frame, so the world matrix is always
``(rigid) x (diagonal)`` -- a rotation *of* a scaled object, never a scaling *of* a
rotated one. ``P_offset`` is forced rigid for the same reason. See
``docs/limitations.md``.

This module never imports Qt.
"""

from __future__ import annotations

import enum
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.transform import (
    Transform,
    look_at_rotation,
    quat_from_matrix,
    quat_identity,
    quat_to_matrix,
)

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.nodes import Node
    from xraysim.core.scene import Scene

__all__ = [
    "PivotMode",
    "align_pivot_to_world",
    "compose_rigid",
    "geometry_from_pivot",
    "invert_rigid",
    "mesh_volume_centroid",
    "move_pivot",
    "pivot_world",
    "principal_axes",
    "rigid_part",
    "set_pivot_world",
    "transform_about_pivot",
]

logger = get_logger(__name__)


class PivotMode(enum.Enum):
    """What the transform gizmo edits (section 7.3, the Max Hierarchy tab equivalent).

    A user stuck in ``AFFECT_PIVOT`` who thinks they are moving objects is a guaranteed
    bug report, so the viewport draws the pivot gizmo in a distinct style and shows a
    persistent badge whenever the mode is not :attr:`NORMAL`.
    """

    NORMAL = "normal"
    """Gizmo moves pivot and geometry together -- the ordinary case."""

    AFFECT_PIVOT = "pivot"
    """Gizmo edits ``M_pivot``; the geometry stays exactly where it is."""

    AFFECT_OBJECT = "object"
    """Gizmo edits ``P_offset``; the pivot stays exactly where it is."""

    AFFECT_HIERARCHY = "hierarchy"
    """Edits propagate to children's frames without moving their geometry."""

    @property
    def label(self) -> str:
        """Badge text for the viewport."""
        return {
            PivotMode.NORMAL: "",
            PivotMode.AFFECT_PIVOT: "AFFECT PIVOT ONLY",
            PivotMode.AFFECT_OBJECT: "AFFECT OBJECT ONLY",
            PivotMode.AFFECT_HIERARCHY: "AFFECT HIERARCHY ONLY",
        }[self]


# --------------------------------------------------------------------------- rigid algebra
def rigid_part(transform: Transform) -> Transform:
    """``transform`` with its scale dropped -- the rigid frame it defines."""
    return Transform(
        translation=transform.translation.copy(), rotation=transform.rotation.copy()
    )


def compose_rigid(a: Transform, b: Transform) -> Transform:
    """``a . b`` for two rigid transforms, exactly (no matrix decomposition round-trip).

    Composing through 4x4 matrices and re-decomposing loses a little precision every
    time, and pivot edits compose repeatedly during a drag. Quaternion composition does
    not drift the same way.
    """
    from xraysim.core.transform import quat_multiply, quat_normalize

    rotation = quat_normalize(quat_multiply(a.rotation, b.rotation))
    translation = a.translation + quat_to_matrix(a.rotation) @ b.translation
    return Transform(translation=translation, rotation=rotation)


def invert_rigid(transform: Transform) -> Transform:
    """Inverse of a rigid transform."""
    from xraysim.core.transform import quat_conjugate

    inverse_rotation = quat_conjugate(transform.rotation)
    return Transform(
        translation=-(quat_to_matrix(inverse_rotation) @ transform.translation),
        rotation=inverse_rotation,
    )


# --------------------------------------------------------------------------- accessors
def pivot_world(node: Node) -> Transform:
    """The node's pivot frame in world space, :math:`M_{pivot}`.

    Derived rather than stored: ``M_pivot = rigid(M_geom) . P_offset^-1``.
    """
    return compose_rigid(rigid_part(node.transform), invert_rigid(node.pivot_offset))


def geometry_from_pivot(
    pivot: Transform, offset: Transform, scale: NDArray[np.float64]
) -> Transform:
    """Rebuild :math:`M_{geom}` from a pivot frame, an offset and a scale."""
    rigid = compose_rigid(rigid_part(pivot), rigid_part(offset))
    return Transform(
        translation=rigid.translation, rotation=rigid.rotation, scale=np.asarray(scale).copy()
    )


def set_pivot_world(node: Node, pivot: Transform) -> Transform:
    """The ``pivot_offset`` that puts the pivot frame at ``pivot`` without moving geometry.

    Returns the new offset; it does *not* mutate the node, because every scene mutation
    has to go through a command (spec v2 section 0, rule 2).
    """
    return compose_rigid(invert_rigid(rigid_part(pivot)), rigid_part(node.transform))


def move_pivot(node: Node, delta_in_pivot_frame: Transform) -> Transform:
    """New ``pivot_offset`` after moving the pivot by ``ΔP``, geometry fixed.

    This is the identity from section 7.1 written out: ``P_offset' = ΔP^-1 . P_offset``.
    ``M_geom`` is untouched, which in this storage means ``node.transform`` does not
    change at all.
    """
    return compose_rigid(invert_rigid(rigid_part(delta_in_pivot_frame)), node.pivot_offset)


def transform_about_pivot(node: Node, delta_in_pivot_frame: Transform) -> Transform:
    """New ``transform`` after applying ``Δ`` in the pivot frame (the ordinary case).

    ``M_pivot' = M_pivot . Δ`` with ``P_offset`` unchanged, so the geometry rotates and
    translates *about the pivot* -- which is the entire reason pivots exist. Scale rides
    along untouched, applied innermost.
    """
    new_pivot = compose_rigid(pivot_world(node), rigid_part(delta_in_pivot_frame))
    return geometry_from_pivot(new_pivot, node.pivot_offset, node.transform.scale)


def offset_about_pivot(node: Node, delta_in_pivot_frame: Transform) -> tuple[Transform, Transform]:
    """"Affect Object Only": move the geometry, leave the pivot frame alone.

    Returns ``(new transform, new pivot_offset)``.
    """
    new_offset = compose_rigid(rigid_part(delta_in_pivot_frame), node.pivot_offset)
    pivot = pivot_world(node)
    return (
        geometry_from_pivot(pivot, new_offset, node.transform.scale),
        new_offset,
    )


# --------------------------------------------------------------------------- geometry
def mesh_volume_centroid(
    vertices: NDArray[np.floating[Any]], faces: NDArray[np.integer[Any]]
) -> tuple[NDArray[np.float64], float]:
    r"""Centroid and signed volume of a closed triangle mesh, by the divergence theorem.

    .. math:: V = \tfrac{1}{6} \sum_t v_0 \cdot (v_1 \times v_2)

    with the centroid from the analogous first-moment sum over the tetrahedra formed with
    the origin. For anatomical meshes this is the *meaningful* centre and differs
    noticeably from the bounding-box centre for asymmetric organs -- a liver's bbox centre
    sits in a region the liver does not occupy.

    Returns ``(centroid, signed volume)``. The volume is signed, so a caller can detect an
    inside-out mesh; :func:`pivot_to_volume_centroid` treats a near-zero volume as a
    non-watertight mesh and falls back to the bounding-box centre with a warning.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.size == 0 or f.size == 0:
        return np.zeros(3), 0.0
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    # Signed volume of the tetrahedron (origin, a, b, c), six times.
    six_volumes = np.einsum("ij,ij->i", a, np.cross(b, c))
    total = float(six_volumes.sum())
    if abs(total) < 1e-12:
        return v.mean(axis=0), 0.0
    centroids = (a + b + c) * 0.25  # the fourth vertex is the origin
    centroid = (six_volumes[:, None] * centroids).sum(axis=0) / total
    return centroid, total / 6.0


def principal_axes(
    points: NDArray[np.floating[Any]], weights: NDArray[np.floating[Any]] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Centre of mass and a right-handed principal-axis basis (PCA).

    The columns of the returned matrix are the eigenvectors of the weighted covariance,
    ordered by descending eigenvalue and flipped as needed to form a right-handed frame.
    A one-click upright for an arbitrarily oriented segmentation.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] < 3:
        return (p.mean(axis=0) if p.size else np.zeros(3)), np.eye(3)
    w = None if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if w is not None and w.sum() > 0:
        centre = (p * w[:, None]).sum(axis=0) / w.sum()
        centred = p - centre
        covariance = (centred * w[:, None]).T @ centred / w.sum()
    else:
        centre = p.mean(axis=0)
        centred = p - centre
        covariance = centred.T @ centred / max(p.shape[0] - 1, 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    basis = vectors[:, order]
    if np.linalg.det(basis) < 0:
        basis[:, 2] = -basis[:, 2]
    return centre, basis


def align_pivot_to_world(node: Node) -> Transform:
    """``pivot_offset`` that leaves the pivot at its current position with world axes."""
    pivot = pivot_world(node)
    upright = Transform(translation=pivot.translation.copy(), rotation=quat_identity())
    return set_pivot_world(node, upright)


def basis_to_rotation(basis: NDArray[np.float64]) -> NDArray[np.float64]:
    """Quaternion for a 3x3 matrix whose columns are the target frame's axes."""
    return quat_from_matrix(np.asarray(basis, dtype=np.float64))


def look_along(direction: NDArray[np.float64], up: NDArray[np.float64]) -> NDArray[np.float64]:
    """Quaternion aiming local -Z along ``direction`` -- the source/detector convention."""
    return look_at_rotation(
        np.asarray(direction, dtype=np.float64), np.asarray(up, dtype=np.float64)
    )


def scene_isocenter(scene: Scene) -> NDArray[np.float64]:
    """The point the beam passes through.

    An explicitly placed isocenter (``scene.metadata["isocenter_mm"]``) wins; otherwise
    the central ray's closest approach to the scene centre is used. Rotating a patient
    volume about *this* point is what produces a controlled-rotation dataset; rotating
    about anything else confounds rotation with translation.
    """
    explicit = scene.metadata.get("isocenter_mm")
    if explicit is not None:
        return np.asarray(explicit, dtype=np.float64).reshape(3)
    source = scene.source_node
    if source is None:
        return scene.center()
    origin = source.transform.translation
    direction = source.direction
    to_centre = scene.center() - origin
    distance = float(np.dot(to_centre, direction))
    return origin + direction * max(distance, 0.0)
