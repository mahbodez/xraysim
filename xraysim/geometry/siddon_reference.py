"""Siddon exact voxel traversal -- **validation reference only** (specification section 5.3).

This computes the *exact* intersection length of a ray with every voxel it crosses, using
Siddon's parametric method. It is not used for rendering: it is the ground truth against
which the fixed-step ray march of the Warp kernels is checked (validation test V4, which
requires first-order convergence of the march toward this result as the step size halves).

Reference
---------
R. L. Siddon, "Fast calculation of the exact radiological path for a three-dimensional
CT array", Medical Physics 12(2):252-255, 1985.

The method notes that the intersections of a ray with a regular grid form three
arithmetic sequences (one per axis). Merging those sorted sequences gives the voxel
boundary crossings directly, with no stepping and no interpolation, so the path lengths
are exact to floating point.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from xraysim.core.units import mass_thickness

__all__ = ["siddon_mass_thickness", "siddon_path", "siddon_projection"]


def siddon_path(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    origin_mm: NDArray[np.float64],
    spacing_mm: NDArray[np.float64],
    shape_zyx: tuple[int, int, int],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Exact voxel indices and intersection lengths along one ray.

    Parameters
    ----------
    source, target
        Ray endpoints in the volume's local frame [mm].
    origin_mm
        Position of the **corner** of voxel ``[0,0,0]`` (not its centre).
    spacing_mm
        Voxel size ``(x, y, z)``.
    shape_zyx
        Voxel counts ``(nz, ny, nx)``.

    Returns
    -------
    indices, lengths
        ``(n, 3)`` array of ``(iz, iy, ix)`` and ``(n,)`` path lengths [mm]. Empty if the
        ray misses the volume.
    """
    p1 = np.asarray(source, dtype=np.float64)
    p2 = np.asarray(target, dtype=np.float64)
    org = np.asarray(origin_mm, dtype=np.float64)
    dx = np.asarray(spacing_mm, dtype=np.float64)
    nz, ny, nx = shape_zyx
    n_xyz = np.array([nx, ny, nz], dtype=np.int64)

    d = p2 - p1
    length = float(np.linalg.norm(d))
    if length < 1e-12:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float64)

    # Parametric range [alpha_min, alpha_max] where the ray is inside the grid.
    alpha_min, alpha_max = 0.0, 1.0
    for axis in range(3):
        if abs(d[axis]) < 1e-12:
            # Ray is parallel to this axis: it must already be inside the slab.
            lo = org[axis]
            hi = org[axis] + n_xyz[axis] * dx[axis]
            if not (lo <= p1[axis] <= hi):
                return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float64)
            continue
        a0 = (org[axis] - p1[axis]) / d[axis]
        a1 = (org[axis] + n_xyz[axis] * dx[axis] - p1[axis]) / d[axis]
        alpha_min = max(alpha_min, min(a0, a1))
        alpha_max = min(alpha_max, max(a0, a1))

    if alpha_max <= alpha_min:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float64)

    # Collect the plane-crossing parameters on each axis within [alpha_min, alpha_max].
    alphas = [np.array([alpha_min, alpha_max], dtype=np.float64)]
    for axis in range(3):
        if abs(d[axis]) < 1e-12:
            continue
        planes = org[axis] + np.arange(n_xyz[axis] + 1, dtype=np.float64) * dx[axis]
        a = (planes - p1[axis]) / d[axis]
        alphas.append(a[(a >= alpha_min) & (a <= alpha_max)])

    merged = np.unique(np.concatenate(alphas))
    if merged.size < 2:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float64)

    seg_len = np.diff(merged) * length
    mid = 0.5 * (merged[:-1] + merged[1:])
    points = p1[None, :] + mid[:, None] * d[None, :]

    idx_xyz = np.floor((points - org[None, :]) / dx[None, :]).astype(np.int64)
    valid = np.all((idx_xyz >= 0) & (idx_xyz < n_xyz[None, :]), axis=1) & (seg_len > 1e-12)
    idx_xyz = idx_xyz[valid]
    seg_len = seg_len[valid]

    # Reorder (ix, iy, iz) -> (iz, iy, ix) to match the [Z, Y, X] array layout.
    return idx_xyz[:, ::-1].copy(), seg_len


def siddon_mass_thickness(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    density: NDArray[np.floating],
    material: NDArray[np.integer],
    origin_mm: NDArray[np.float64],
    spacing_mm: NDArray[np.float64],
    n_materials: int,
) -> NDArray[np.float64]:
    r"""Exact mass thickness per material along one ray [g/cm^2].

    .. math:: \Lambda_m = \sum_{\rm voxels} \rho_v\,\ell_v\,[\,{\rm mat}_v = m\,] / 10
    """
    idx, lengths = siddon_path(
        source, target, origin_mm, spacing_mm, (
            int(density.shape[0]), int(density.shape[1]), int(density.shape[2])
        )
    )
    out = np.zeros(n_materials, dtype=np.float64)
    if idx.shape[0] == 0:
        return out
    rho = np.asarray(density, dtype=np.float64)[idx[:, 0], idx[:, 1], idx[:, 2]]
    mat = np.asarray(material)[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.int64)
    contrib = mass_thickness(rho, lengths)
    np.add.at(out, mat, contrib)
    return out


def siddon_projection(
    source: NDArray[np.float64],
    pixel_positions: NDArray[np.float64],
    density: NDArray[np.floating],
    material: NDArray[np.integer],
    origin_mm: NDArray[np.float64],
    spacing_mm: NDArray[np.float64],
    n_materials: int,
) -> NDArray[np.float64]:
    """Reference ``Lambda`` buffer for a whole detector, one ray at a time.

    Deliberately a plain Python loop: this is a correctness reference, and clarity is
    worth more here than speed. Expect it to be several orders of magnitude slower than
    the Warp kernel, and size validation images accordingly.
    """
    pix = np.asarray(pixel_positions, dtype=np.float64)
    flat = pix.reshape(-1, 3)
    out = np.zeros((flat.shape[0], n_materials), dtype=np.float64)
    for i, target in enumerate(flat):
        out[i] = siddon_mass_thickness(
            source, target, density, material, origin_mm, spacing_mm, n_materials
        )
    return out.reshape(*pix.shape[:-1], n_materials)
