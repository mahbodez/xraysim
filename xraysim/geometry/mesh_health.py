"""Mesh health reporting (specification section 6.2).

Segmentation meshes from marching cubes are routinely non-manifold, self-intersecting and
inconsistently oriented. The all-hits parity logic of section 6.4 breaks on all three, so
every imported mesh is measured and the result surfaced in the UI. Objects failing
watertightness render with a warning badge and switch the renderer to the robust fallback.

This module only *measures*; :mod:`xraysim.geometry.mesh_repair` fixes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["MeshHealth", "assess_mesh"]


@dataclass
class MeshHealth:
    """Per-object mesh quality report (section 6.2).

    Attributes
    ----------
    watertight
        Every edge shared by exactly two faces. Required for the parity-based inside test.
    n_components
        Connected components. More than one is fine (e.g. paired structures) but worth
        surfacing.
    n_boundary_edges
        Edges used by exactly one face -- holes.
    n_nonmanifold_edges
        Edges used by three or more faces.
    n_self_intersections
        Reported, never auto-fixed: a boolean union can silently destroy thin structures
        (section 6.2 item 5).
    volume_mm3
        Signed volume via the divergence theorem; negative means inward-facing normals.
    """

    n_vertices: int = 0
    n_triangles: int = 0
    watertight: bool = False
    n_components: int = 1
    n_boundary_edges: int = 0
    n_nonmanifold_edges: int = 0
    n_duplicate_faces: int = 0
    n_degenerate_faces: int = 0
    n_self_intersections: int = -1
    volume_mm3: float = 0.0
    surface_area_mm2: float = 0.0
    normals_outward: bool = True
    repairs_applied: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when the mesh is safe for the fast parity path."""
        return self.watertight and self.n_nonmanifold_edges == 0 and self.normals_outward

    @property
    def severity(self) -> str:
        """``"ok"``, ``"warning"`` or ``"error"``, for the UI badge."""
        if self.ok and self.n_self_intersections in (0, -1):
            return "ok"
        if not self.watertight or self.n_nonmanifold_edges > 0:
            return "error"
        return "warning"

    def summary(self) -> str:
        """One-line human summary for the log and the Mesh Health panel."""
        wt = "watertight" if self.watertight else "NOT watertight"
        si = "?" if self.n_self_intersections < 0 else str(self.n_self_intersections)
        return (
            f"{self.n_triangles} tris, {wt}, {self.n_components} component(s), "
            f"{self.n_boundary_edges} boundary edge(s), "
            f"{self.n_nonmanifold_edges} non-manifold edge(s), "
            f"{si} self-intersection(s), volume {self.volume_mm3:.1f} mm^3"
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form for the sidecar and the scene file."""
        return {
            "n_vertices": self.n_vertices,
            "n_triangles": self.n_triangles,
            "watertight": self.watertight,
            "n_components": self.n_components,
            "n_boundary_edges": self.n_boundary_edges,
            "n_nonmanifold_edges": self.n_nonmanifold_edges,
            "n_duplicate_faces": self.n_duplicate_faces,
            "n_degenerate_faces": self.n_degenerate_faces,
            "n_self_intersections": self.n_self_intersections,
            "volume_mm3": self.volume_mm3,
            "surface_area_mm2": self.surface_area_mm2,
            "normals_outward": self.normals_outward,
            "repairs_applied": list(self.repairs_applied),
            "notes": list(self.notes),
            "severity": self.severity,
        }


def signed_volume(vertices: NDArray[np.floating], faces: NDArray[np.integer]) -> float:
    r"""Signed volume [mm^3] via the divergence theorem.

    .. math:: V = \frac{1}{6}\sum_{\rm tri} (v_0 \times v_1)\cdot v_2

    Positive for consistently outward-facing normals. This is the cheapest reliable
    orientation test (section 6.2 item 3) and needs no ray casting.
    """
    if faces.size == 0:
        return 0.0
    v = np.asarray(vertices, dtype=np.float64)
    tri = v[np.asarray(faces, dtype=np.int64)]
    cross = np.cross(tri[:, 0], tri[:, 1])
    return float(np.einsum("ij,ij->i", cross, tri[:, 2]).sum() / 6.0)


def assess_mesh(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    *,
    check_self_intersections: bool = True,
) -> MeshHealth:
    """Measure a mesh and return its :class:`MeshHealth` report.

    Uses ``trimesh`` where it is available and cheap, and falls back to direct edge
    bookkeeping so the core does not hard-depend on any one mesh library's behaviour.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)

    health = MeshHealth(n_vertices=int(v.shape[0]), n_triangles=int(f.shape[0]))
    if f.size == 0:
        health.notes.append("empty mesh")
        return health

    # ---- edge bookkeeping: boundary and non-manifold edges -------------------
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    edges_sorted = np.sort(edges, axis=1)
    _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    health.n_boundary_edges = int(np.count_nonzero(counts == 1))
    health.n_nonmanifold_edges = int(np.count_nonzero(counts > 2))
    health.watertight = health.n_boundary_edges == 0 and health.n_nonmanifold_edges == 0

    # ---- degenerate and duplicate faces --------------------------------------
    tri = v[f]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    health.n_degenerate_faces = int(np.count_nonzero(area2 <= 1e-12))
    health.surface_area_mm2 = float(0.5 * area2.sum())
    faces_key = np.sort(f, axis=1)
    _, uniq_counts = np.unique(faces_key, axis=0, return_counts=True)
    health.n_duplicate_faces = int((uniq_counts - 1).sum())

    # ---- volume and orientation ----------------------------------------------
    vol = signed_volume(v, f)
    health.volume_mm3 = abs(vol)
    health.normals_outward = vol >= 0.0
    if not health.normals_outward:
        health.notes.append("signed volume negative: normals point inward")

    # ---- components and self-intersections -----------------------------------
    try:
        import trimesh

        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False, validate=False)
        health.n_components = len(mesh.split(only_watertight=False))
        if check_self_intersections:
            health.n_self_intersections = _count_self_intersections(mesh)
    except Exception as exc:  # pragma: no cover - trimesh optional at this layer
        health.notes.append(f"component/self-intersection analysis unavailable: {exc}")

    return health


def _count_self_intersections(mesh: Any) -> int:
    """Count self-intersecting triangle pairs.

    Uses a broad-phase AABB overlap query on the mesh's own R-tree and a narrow-phase
    triangle-triangle test, skipping pairs that merely share a vertex or an edge (those
    "intersect" trivially and are not defects). Returns ``-1`` if unavailable.
    """
    try:
        import trimesh
    except ImportError:  # pragma: no cover
        return -1

    faces = np.asarray(mesh.faces)
    if faces.shape[0] == 0:
        return 0
    # Cap the work: a full pairwise test on a 500k-triangle organ mesh is not something
    # to run synchronously on import.
    MAX_TRIS_FOR_EXACT = 200_000
    if faces.shape[0] > MAX_TRIS_FOR_EXACT:
        return -1

    try:
        tree = mesh.triangles_tree
    except Exception:  # pragma: no cover
        return -1

    tri = np.asarray(mesh.triangles)
    count = 0
    seen: set[tuple[int, int]] = set()
    for i, bounds in enumerate(np.hstack([tri.min(axis=1), tri.max(axis=1)])):
        for j in tree.intersection(bounds):
            j = int(j)
            if j <= i:
                continue
            if np.intersect1d(faces[i], faces[j]).size > 0:
                continue  # shares a vertex or edge: not a defect
            key = (i, j)
            if key in seen:
                continue
            seen.add(key)
            if _tri_tri_intersect(tri[i], tri[j]):
                count += 1
    del trimesh  # imported only to assert availability
    return count


def _tri_tri_intersect(t0: NDArray[np.float64], t1: NDArray[np.float64]) -> bool:
    """Moller's triangle-triangle overlap test (no coplanar handling).

    Coplanar overlaps are rare in marching-cubes output and are treated as non-intersecting
    here; the count is a *diagnostic*, not a proof of manifoldness.
    """

    def signed_dists(tri: NDArray[np.float64], other: NDArray[np.float64]) -> tuple[
        NDArray[np.float64], NDArray[np.float64]
    ]:
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        d = -np.dot(n, tri[0])
        return n, np.array([np.dot(n, p) + d for p in other])

    n0, d1 = signed_dists(t0, t1)
    if np.all(d1 > 1e-12) or np.all(d1 < -1e-12):
        return False
    n1, d0 = signed_dists(t1, t0)
    if np.all(d0 > 1e-12) or np.all(d0 < -1e-12):
        return False

    direction = np.cross(n0, n1)
    if np.linalg.norm(direction) < 1e-15:
        return False  # coplanar: not handled
    axis = int(np.argmax(np.abs(direction)))

    def interval(tri: NDArray[np.float64], d: NDArray[np.float64]) -> tuple[float, float]:
        p = tri[:, axis]
        vals: list[float] = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if d[a] * d[b] < 0:
                t = d[a] / (d[a] - d[b])
                vals.append(float(p[a] + t * (p[b] - p[a])))
        if len(vals) < 2:
            # A vertex lies exactly on the other plane.
            for k in range(3):
                if abs(d[k]) <= 1e-12:
                    vals.append(float(p[k]))
        if len(vals) < 2:
            return (0.0, -1.0)  # empty interval
        return (min(vals), max(vals))

    lo0, hi0 = interval(t0, d0)
    lo1, hi1 = interval(t1, d1)
    return not (hi0 < lo1 or hi1 < lo0)
