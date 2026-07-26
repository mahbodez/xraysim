"""Mandatory mesh repair pipeline (specification section 6.2).

Runs on import; results are cached. The steps, in order:

1. Merge duplicate vertices (tolerance = 1e-4 x bbox diagonal).
2. Remove degenerate and duplicate faces.
3. Make normals consistent and outward-facing (checked by signed volume).
4. Watertightness test; if it fails, attempt repair with ``manifold3d`` (Apache-2.0).
5. Self-intersection test -- **reported, never auto-fixed**. A ``manifold3d`` union is
   offered as an explicit user action because it can silently destroy thin structures.

Why this is mandatory rather than optional: the all-hits interval sweep decides "inside"
from entry/exit parity. A hole in the surface means a missing exit, which makes the object
appear to extend to infinity along that ray -- a bright streak that looks like a rendering
bug but is really a data problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.geometry.mesh_health import MeshHealth, assess_mesh, signed_volume

__all__ = ["MERGE_TOLERANCE_FRACTION", "RepairResult", "repair_mesh", "union_self_intersections"]

logger = get_logger(__name__)

MERGE_TOLERANCE_FRACTION = 1e-4
"""Section 6.2 step 1: vertex merge tolerance as a fraction of the bbox diagonal."""


@dataclass
class RepairResult:
    """Outcome of the repair pipeline."""

    vertices: NDArray[np.float32]
    faces: NDArray[np.int32]
    health: MeshHealth

    @property
    def n_triangles(self) -> int:
        """Triangle count after repair."""
        return int(self.faces.shape[0])


def _merge_duplicate_vertices(
    vertices: NDArray[np.float64], faces: NDArray[np.int64], tol: float
) -> tuple[NDArray[np.float64], NDArray[np.int64], int]:
    """Weld vertices closer than ``tol`` by quantising onto a grid of that size."""
    if tol <= 0.0 or vertices.shape[0] == 0:
        return vertices, faces, 0
    quantised = np.round(vertices / tol).astype(np.int64)
    _, unique_idx, inverse = np.unique(quantised, axis=0, return_index=True, return_inverse=True)
    merged = vertices[unique_idx]
    remapped = inverse[faces]
    return merged, remapped, int(vertices.shape[0] - merged.shape[0])


def _drop_degenerate_and_duplicate_faces(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> tuple[NDArray[np.int64], int, int]:
    """Remove zero-area faces, faces with repeated indices, and duplicate faces."""
    if faces.size == 0:
        return faces, 0, 0

    # Repeated vertex index within a face -> degenerate by construction.
    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    tri = vertices[faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    keep = distinct & (area2 > 1e-14)
    n_degenerate = int(np.count_nonzero(~keep))
    faces = faces[keep]

    if faces.size == 0:
        return faces, n_degenerate, 0

    # Duplicates, ignoring winding.
    key = np.sort(faces, axis=1)
    _, first_idx = np.unique(key, axis=0, return_index=True)
    first_idx = np.sort(first_idx)
    n_duplicate = int(faces.shape[0] - first_idx.size)
    return faces[first_idx], n_degenerate, n_duplicate


def _orient_outward(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> tuple[NDArray[np.int64], bool]:
    """Flip winding if the signed volume says normals point inward."""
    if signed_volume(vertices, faces) < 0.0:
        return faces[:, ::-1].copy(), True
    return faces, False


def _try_manifold_repair(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.int64]] | None:
    """Attempt a watertight reconstruction with ``manifold3d`` (Apache-2.0)."""
    try:
        import manifold3d
    except ImportError:  # pragma: no cover - optional dependency
        logger.warning("manifold3d not installed; cannot repair non-watertight mesh")
        return None
    try:
        mesh = manifold3d.Mesh(
            vert_properties=np.asarray(vertices, dtype=np.float32),
            tri_verts=np.asarray(faces, dtype=np.uint32),
        )
        man = manifold3d.Manifold(mesh)
        if man.is_empty():
            return None
        # as_original() collapses the manifold back to a mesh with a valid topology.
        out = man.to_mesh()
        return (
            np.asarray(out.vert_properties, dtype=np.float64)[:, :3],
            np.asarray(out.tri_verts, dtype=np.int64),
        )
    except Exception as exc:
        logger.warning("manifold3d repair failed: %s", exc)
        return None


def repair_mesh(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    *,
    name: str = "mesh",
    attempt_manifold_repair: bool = True,
    check_self_intersections: bool = True,
) -> RepairResult:
    """Run the full section 6.2 pipeline and return repaired geometry plus a report."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    repairs: list[str] = []

    if f.size == 0:
        health = assess_mesh(v, f, check_self_intersections=False)
        health.notes.append("mesh has no faces")
        return RepairResult(v.astype(np.float32), f.astype(np.int32), health)

    # 1. merge duplicate vertices
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0))) if v.shape[0] else 0.0
    tol = MERGE_TOLERANCE_FRACTION * diag
    v, f, n_merged = _merge_duplicate_vertices(v, f, tol)
    if n_merged:
        repairs.append(f"merged {n_merged} duplicate vertices (tol {tol:.4g} mm)")

    # 2. degenerate / duplicate faces
    f, n_degenerate, n_duplicate = _drop_degenerate_and_duplicate_faces(v, f)
    if n_degenerate:
        repairs.append(f"removed {n_degenerate} degenerate faces")
    if n_duplicate:
        repairs.append(f"removed {n_duplicate} duplicate faces")

    # 3. consistent outward orientation
    f, flipped = _orient_outward(v, f)
    if flipped:
        repairs.append("flipped winding so normals face outward")

    # 4. watertightness, with manifold3d as the fallback
    health = assess_mesh(v, f, check_self_intersections=False)
    if not health.watertight and attempt_manifold_repair:
        logger.info(
            "%s: not watertight (%d boundary, %d non-manifold edges); "
            "attempting manifold3d repair",
            name,
            health.n_boundary_edges,
            health.n_nonmanifold_edges,
        )
        repaired = _try_manifold_repair(v, f)
        if repaired is not None:
            v2, f2 = repaired
            health2 = assess_mesh(v2, f2, check_self_intersections=False)
            if health2.watertight:
                v, f = v2, f2
                repairs.append("rebuilt with manifold3d to obtain a watertight mesh")
            else:
                repairs.append("manifold3d repair did not achieve watertightness")

    # 5. final assessment, including the (reported, unfixed) self-intersection count
    health = assess_mesh(v, f, check_self_intersections=check_self_intersections)
    health.repairs_applied = repairs
    if not health.watertight:
        health.notes.append(
            "not watertight: renderer will use the robust fallback of section 6.4 "
            "(unmatched exits ignored, open intervals force-closed at the last hit)"
        )
    if health.n_self_intersections > 0:
        health.notes.append(
            f"{health.n_self_intersections} self-intersecting triangle pair(s); not "
            "auto-fixed -- a boolean union can silently destroy thin structures"
        )

    logger.info("%s: %s", name, health.summary())
    for r in repairs:
        logger.info("  repair: %s", r)

    return RepairResult(v.astype(np.float32), f.astype(np.int32), health)


def union_self_intersections(
    vertices: NDArray[np.floating], faces: NDArray[np.integer]
) -> tuple[NDArray[np.float32], NDArray[np.int32]] | None:
    """Resolve self-intersections with a ``manifold3d`` union.

    Exposed as an **explicit user action** (section 6.2 item 5), never run automatically:
    a union can delete thin structures such as a 0.5 mm cortical shell without warning.
    """
    try:
        import manifold3d
    except ImportError:  # pragma: no cover
        logger.warning("manifold3d not installed; cannot perform union")
        return None
    try:
        mesh = manifold3d.Mesh(
            vert_properties=np.asarray(vertices, dtype=np.float32),
            tri_verts=np.asarray(faces, dtype=np.uint32),
        )
        man = manifold3d.Manifold(mesh)
        result = man + man  # union with itself resolves self-intersections
        out = result.to_mesh()
        return (
            np.asarray(out.vert_properties, dtype=np.float32)[:, :3],
            np.asarray(out.tri_verts, dtype=np.int32),
        )
    except Exception as exc:
        logger.warning("manifold3d union failed: %s", exc)
        return None
