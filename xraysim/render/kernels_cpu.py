"""Pure-NumPy geometry pass -- correctness reference and last-resort fallback.

Two reasons this exists beyond "CPU fallback":

1. It is a second, independent implementation of the section 6.4 priority sweep and the
   section 5.3 ray march. When the Warp kernel and this disagree, one of them is wrong,
   and that is exactly the kind of bug that otherwise produces plausible-looking images.
2. It runs where Warp cannot (no CUDA toolkit, unusual platforms), so ``import xraysim``
   never hard-fails on a machine that merely wants to inspect materials and spectra.

It is genuinely slow -- a Python loop per ray for the mesh sweep. Size validation images
accordingly. Warp's own CPU device (``backend="warp-cpu"``) is the fast CPU path; this is
the readable one.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.units import mass_thickness
from xraysim.render.aov import AOVSet

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene
    from xraysim.render.pass_geometry import RayBundle

__all__ = ["NumpyBackend"]

logger = get_logger(__name__)

MAX_HITS = 64
VOLUME_STEP_FRACTION = 0.5


class NumpyBackend:
    """Reference geometry pass in NumPy."""

    name = "numpy"

    def is_available(self) -> bool:
        """Always available."""
        return True

    def device_description(self) -> str:
        """Human-readable device name."""
        return "CPU (NumPy reference)"

    def clear_caches(self) -> None:
        """No device buffers to release."""

    def invalidate_node(self, node_id: str) -> None:
        """No device buffers to release."""

    def geometry_pass(self, scene: Scene, rays: RayBundle) -> AOVSet:
        """Compute ``Lambda`` and AOVs (see :meth:`WarpBackend.geometry_pass`)."""
        t_start = time.perf_counter()
        n_materials = max(len(scene.materials), 1)
        meshes = scene.renderable_meshes
        volumes = scene.renderable_volumes

        origins = np.asarray(rays.origins, dtype=np.float64).reshape(-1, 3)
        targets = np.asarray(rays.targets, dtype=np.float64).reshape(-1, 3)
        n_rays = targets.shape[0]
        per_ray_origin = origins.shape[0] > 1

        lam = np.zeros((n_rays, n_materials), dtype=np.float64)
        depth_first = np.full(n_rays, -1.0, dtype=np.float64)
        depth_weighted = np.zeros(n_rays, dtype=np.float64)
        object_id = np.full(n_rays, -1, dtype=np.int32)
        overflow = np.zeros(n_rays, dtype=np.uint8)
        path_length = np.zeros(n_rays, dtype=np.float64)

        mesh_data = [
            (
                node,
                node.transform.inverse_matrix(),
                int(node.material_index),
                int(node.priority),
                float(scene.materials[node.material_index].density),
            )
            for node in meshes
        ]
        intersectors = [self._make_intersector(node) for node in meshes]

        rng_seed = int(rays.jitter_seed)
        for i in range(n_rays):
            origin = origins[i] if per_ray_origin else origins[0]
            target = targets[i]
            delta = target - origin
            total = float(np.linalg.norm(delta))
            if total < 1e-9:
                continue
            direction = delta / total

            hits: list[tuple[float, int, int]] = []
            for obj, (node, inv, _mat, _pri, _den) in enumerate(mesh_data):
                o_local = inv[:3, :3] @ origin + inv[:3, 3]
                d_local = inv[:3, :3] @ direction
                ts, signs = intersectors[obj](o_local, d_local, total)
                for t_hit, s in zip(ts, signs):
                    if len(hits) >= MAX_HITS:
                        overflow[i] = 1
                        break
                    hits.append((float(t_hit), obj, int(s)))
                del node

            hits.sort(key=lambda h: h[0])

            depth = np.zeros(len(mesh_data), dtype=np.int32)
            weighted_sum = 0.0
            weight_total = 0.0
            for k, (t_k, obj_k, sign_k) in enumerate(hits):
                if k > 0:
                    seg = t_k - hits[k - 1][0]
                    if seg > 0:
                        inside = np.nonzero(depth > 0)[0]
                        if inside.size:
                            winner = int(
                                inside[np.argmax([mesh_data[o][3] for o in inside])]
                            )
                            _n, _inv, mat, _pri, den = mesh_data[winner]
                            contrib = mass_thickness(den, seg)
                            lam[i, mat] += contrib
                            weighted_sum += contrib * 0.5 * (t_k + hits[k - 1][0])
                            weight_total += contrib
                            path_length[i] += seg
                if sign_k > 0:
                    depth[obj_k] += 1
                    if object_id[i] < 0:
                        object_id[i] = obj_k
                        depth_first[i] = t_k
                elif depth[obj_k] > 0:
                    depth[obj_k] -= 1

            for vol_index, vnode in enumerate(volumes):
                contrib_first, w_sum, w_tot, marched = self._march_volume(
                    vnode, origin, direction, total, lam[i], hits, mesh_data, rng_seed, i
                )
                path_length[i] += marched
                w_sum_total = w_sum
                if w_tot > 0:
                    weighted_sum += w_sum_total
                    weight_total += w_tot
                if contrib_first >= 0 and (depth_first[i] < 0 or contrib_first < depth_first[i]):
                    depth_first[i] = contrib_first
                    object_id[i] = len(mesh_data) + vol_index

            if weight_total > 0:
                depth_weighted[i] = weighted_sum / weight_total

        h, w = rays.shape_hw
        n_sub = rays.subsamples
        if n_sub > 1:
            lam_i = lam.reshape(h, w, n_sub * n_sub, n_materials).mean(axis=2)
            df_i = depth_first.reshape(h, w, n_sub * n_sub).max(axis=2)
            dw_i = depth_weighted.reshape(h, w, n_sub * n_sub).mean(axis=2)
            oid_i = object_id.reshape(h, w, n_sub * n_sub)[:, :, 0]
            ov_i = overflow.reshape(h, w, n_sub * n_sub).max(axis=2)
            pl_i = path_length.reshape(h, w, n_sub * n_sub).mean(axis=2)
        else:
            lam_i = lam.reshape(h, w, n_materials)
            df_i = depth_first.reshape(h, w)
            dw_i = depth_weighted.reshape(h, w)
            oid_i = object_id.reshape(h, w)
            ov_i = overflow.reshape(h, w)
            pl_i = path_length.reshape(h, w)

        elapsed = time.perf_counter() - t_start
        logger.info("numpy geometry pass: %d rays in %.2f s", n_rays, elapsed)
        return AOVSet(
            lambda_=lam_i.astype(np.float32),
            depth_first=df_i.astype(np.float32),
            depth_weighted=dw_i.astype(np.float32),
            object_id=oid_i.astype(np.int32),
            overflow=ov_i.astype(np.uint8),
            path_length=pl_i.astype(np.float32),
            material_names=list(scene.materials.names),
            object_ids=[n.node_id for n in meshes] + [v.node_id for v in volumes],
            metadata={
                "backend": self.name,
                "device": self.device_description(),
                "geometry_pass_seconds": elapsed,
                "n_rays": n_rays,
            },
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _make_intersector(
        node: Any,
    ) -> Callable[[NDArray[np.float64], NDArray[np.float64], float],
                 tuple[NDArray[np.float64], NDArray[np.int64]]]:
        """Build a per-mesh all-hits ray intersector using trimesh's BVH."""
        import trimesh

        mesh = trimesh.Trimesh(
            vertices=np.asarray(node.vertices, dtype=np.float64),  # type: ignore[attr-defined]
            faces=np.asarray(node.faces, dtype=np.int64),  # type: ignore[attr-defined]
            process=False,
        )
        normals = np.asarray(mesh.face_normals, dtype=np.float64)

        def intersect(
            origin: NDArray[np.float64], direction: NDArray[np.float64], t_max: float
        ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
            locations, _ray_idx, tri_idx = mesh.ray.intersects_location(
                ray_origins=origin[None, :], ray_directions=direction[None, :], multiple_hits=True
            )
            if locations.shape[0] == 0:
                return np.zeros(0), np.zeros(0, dtype=np.int64)
            d_len2 = float(direction @ direction)
            ts = ((locations - origin[None, :]) @ direction) / max(d_len2, 1e-30)
            keep = (ts > 0) & (ts <= t_max)
            ts = ts[keep]
            tri = tri_idx[keep]
            # +1 entering, -1 exiting (section 6.4).
            facing = normals[tri] @ direction
            signs = np.where(facing < 0, 1, -1).astype(np.int64)
            order = np.argsort(ts)
            return ts[order], signs[order]

        return intersect

    @staticmethod
    def _march_volume(
        vnode: Any,
        origin: NDArray[np.float64],
        direction: NDArray[np.float64],
        total: float,
        lam_row: NDArray[np.float64],
        hits: list[tuple[float, int, int]],
        mesh_data: list[Any],
        seed: int,
        ray_index: int,
    ) -> tuple[float, float, float, float]:
        """Fixed-step march for one volume; mirrors ``volume_march_kernel``."""
        inv = vnode.transform.inverse_matrix()
        o_local = inv[:3, :3] @ origin + inv[:3, 3]
        d_local = inv[:3, :3] @ direction
        d_len = float(np.linalg.norm(d_local))
        if d_len < 1e-12:
            return -1.0, 0.0, 0.0, 0.0

        nz, ny, nx = vnode.shape_zyx
        spacing = vnode.spacing_mm
        lo = vnode.origin_mm - 0.5 * spacing
        hi = lo + np.asarray([nx, ny, nz], dtype=np.float64) * spacing

        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (lo - o_local) / d_local
            t1 = (hi - o_local) / d_local
        t_lo = np.where(np.isnan(t0), -np.inf, np.minimum(t0, t1))
        t_hi = np.where(np.isnan(t1), np.inf, np.maximum(t0, t1))
        t_enter = max(float(np.max(t_lo)), 0.0)
        t_exit = min(float(np.min(t_hi)), total)
        if t_exit <= t_enter:
            return -1.0, 0.0, 0.0, 0.0

        step = VOLUME_STEP_FRACTION * vnode.min_spacing_mm
        dt = step / d_len
        rng = np.random.default_rng(np.random.SeedSequence([seed, ray_index]))
        t = t_enter + float(rng.random()) * dt

        density = np.asarray(vnode.density, dtype=np.float64)
        material = np.asarray(vnode.material)
        priorities = [m[3] for m in mesh_data]

        first = -1.0
        w_sum = 0.0
        w_tot = 0.0
        marched = 0.0
        ptr = 0
        depth = np.zeros(len(mesh_data), dtype=np.int32)

        while t < t_exit:
            while ptr < len(hits) and hits[ptr][0] <= t:
                _t_h, obj_h, sign_h = hits[ptr]
                if sign_h > 0:
                    depth[obj_h] += 1
                elif depth[obj_h] > 0:
                    depth[obj_h] -= 1
                ptr += 1

            inside = np.nonzero(depth > 0)[0]
            best = max((priorities[o] for o in inside), default=-(2**31))

            if best <= vnode.priority:
                p = o_local + d_local * t
                g = (p - vnode.origin_mm) / spacing
                if np.all(g >= -0.5) and g[0] <= nx - 0.5 and g[1] <= ny - 0.5 and g[2] <= nz - 0.5:
                    rho = _trilinear(density, g)
                    if rho > 0:
                        idx = np.clip(np.round(g).astype(int), 0, [nx - 1, ny - 1, nz - 1])
                        mat = int(material[idx[2], idx[1], idx[0]])
                        contrib = mass_thickness(rho, dt)
                        lam_row[mat] += contrib
                        w_sum += contrib * t
                        w_tot += contrib
                        if first < 0:
                            first = t
                    marched += dt
            t += dt
        return first, w_sum, w_tot, marched


def _trilinear(volume: NDArray[np.float64], g: NDArray[np.float64]) -> float:
    """Trilinear sample at continuous voxel coordinates ``g = (gx, gy, gz)``."""
    nz, ny, nx = volume.shape
    x0, y0, z0 = (int(np.floor(v)) for v in g)
    fx, fy, fz = (g[i] - np.floor(g[i]) for i in range(3))
    x1, y1, z1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1), min(z0 + 1, nz - 1)
    x0, y0, z0 = max(min(x0, nx - 1), 0), max(min(y0, ny - 1), 0), max(min(z0, nz - 1), 0)
    c00 = volume[z0, y0, x0] * (1 - fx) + volume[z0, y0, x1] * fx
    c10 = volume[z0, y1, x0] * (1 - fx) + volume[z0, y1, x1] * fx
    c01 = volume[z1, y0, x0] * (1 - fx) + volume[z1, y0, x1] * fx
    c11 = volume[z1, y1, x0] * (1 - fx) + volume[z1, y1, x1] * fx
    return float(
        (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz
    )
