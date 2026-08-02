"""Pass A: geometry -> mass thickness (specification sections 0.2 and 7.2).

This is the expensive, cached half of the renderer. Its output is a mass-thickness buffer
``Lambda[H, W, M]`` in g/cm^2 plus AOVs. **No energy, coefficient or intensity appears
anywhere in this pass** -- that is the entire point of the two-pass split: the geometry
cost is independent of the number of energy bins, so changing kVp, filtration, mAs or a
material's composition re-runs only the microsecond-scale spectral pass.

Ray bundles are processed in chunks so the per-ray hit scratch stays bounded. At the
default 65536 rays per chunk the scratch is about 36 MB, which leaves room on an 8 GB
laptop GPU that is also driving a display.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import MeshNode, VolumeNode
from xraysim.render.aov import AOVSet
from xraysim.render.mpi import MPIBins

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene

__all__ = ["DEFAULT_CHUNK_RAYS", "MAX_HITS", "RayBundle", "WarpBackend"]

logger = get_logger(__name__)

MAX_HITS = 64
"""Mirror of the compile-time constant in :mod:`xraysim.render.kernels_warp`."""

MAX_OBJECTS = 64
DEFAULT_CHUNK_RAYS = 1 << 16
VOLUME_STEP_FRACTION = 0.5
"""Section 5.3: march step as a fraction of the smallest voxel dimension."""


@dataclass
class RayBundle:
    """The rays for one geometry pass.

    Attributes
    ----------
    origins
        Either ``(1, 3)`` for a point source or ``(N, 3)`` for per-ray origins (used by
        the accurate focal-spot mode, which supersamples the spot).
    targets
        ``(N, 3)`` world-space ray endpoints -- detector pixel centres, possibly jittered
        for pixel supersampling.
    shape_hw
        Image shape the flat ray list reshapes to.
    mpi_bins
        When set, the geometry pass additionally partitions ``Lambda`` across these depth
        planes into the ``lambda_bins`` AOV. ``None`` leaves the pass exactly as it was.
    """

    origins: NDArray[np.float64]
    targets: NDArray[np.float64]
    shape_hw: tuple[int, int]
    subsamples: int = 1
    jitter_seed: int = 0
    mpi_bins: MPIBins | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_rays(self) -> int:
        """Number of rays in the bundle."""
        return int(self.targets.reshape(-1, 3).shape[0])

    @property
    def origin_is_per_ray(self) -> bool:
        """True when each ray has its own origin."""
        return self.origins.reshape(-1, 3).shape[0] > 1


class WarpBackend:
    """NVIDIA Warp backend, running on CUDA or on Warp's CPU device.

    Section 13.4: Warp has no Metal backend, so on macOS this always runs on the CPU --
    one to two orders of magnitude slower. That is a documented platform limitation, not
    a bug to work around.
    """

    def __init__(self, device: str = "cuda", chunk_rays: int = DEFAULT_CHUNK_RAYS) -> None:
        self.requested_device = device
        self.chunk_rays = int(chunk_rays)
        self.name = f"warp-{device}"
        self._device: Any = None
        self._mesh_cache: dict[str, Any] = {}
        self._volume_cache: dict[str, tuple[Any, Any]] = {}
        self._scratch: dict[str, Any] = {}

    # ------------------------------------------------------------------ device
    def _warp(self) -> Any:
        """Import and initialise Warp lazily, so ``import xraysim`` stays cheap."""
        import warp as wp

        wp.init()
        return wp

    def is_available(self) -> bool:
        """True when the requested device exists."""
        try:
            wp = self._warp()
        except Exception:  # pragma: no cover - warp missing
            return False
        if self.requested_device == "cpu":
            return True
        return bool(wp.is_cuda_available())

    def device(self) -> Any:
        """Resolve and cache the Warp device."""
        if self._device is None:
            wp = self._warp()
            if self.requested_device == "cpu":
                self._device = "cpu"
            else:
                if not wp.is_cuda_available():
                    raise RuntimeError("CUDA requested but not available to Warp")
                self._device = "cuda:0"
        return self._device

    def device_description(self) -> str:
        """Human-readable device name for the status bar and the sidecar."""
        try:
            wp = self._warp()
            dev = wp.get_device(self.device())
            return f"{dev.name} ({self.device()})"
        except Exception:  # pragma: no cover
            return self.requested_device

    # ------------------------------------------------------------------ uploads
    def _mesh_key(self, node: MeshNode) -> str:
        """Cache key that changes when the *geometry* changes, but not the pose.

        The pose is applied by transforming the ray, so moving an object never rebuilds
        its BVH -- which is what makes dragging a 500k-triangle mesh interactive.
        """
        return f"{node.node_id}:{node.vertices.shape[0]}:{node.faces.shape[0]}"

    def _get_mesh(self, node: MeshNode) -> Any:
        """Upload (or fetch cached) a Warp mesh for a node."""
        wp = self._warp()
        key = self._mesh_key(node)
        cached = self._mesh_cache.get(key)
        if cached is not None:
            return cached
        mesh = wp.Mesh(
            points=wp.array(node.vertices.astype(np.float32), dtype=wp.vec3, device=self.device()),
            indices=wp.array(
                node.faces.astype(np.int32).flatten(), dtype=wp.int32, device=self.device()
            ),
        )
        self._mesh_cache[key] = mesh
        logger.debug("uploaded mesh %s (%d tris)", node.name, node.n_triangles)
        return mesh

    def _get_volume(self, node: VolumeNode) -> tuple[Any, Any]:
        """Upload (or fetch cached) density and material volumes."""
        wp = self._warp()
        key = f"{node.node_id}:{node.density.shape}"
        cached = self._volume_cache.get(key)
        if cached is not None:
            return cached
        dens = wp.array(
            np.ascontiguousarray(node.density, dtype=np.float16),
            dtype=wp.float16,
            device=self.device(),
        )
        mat = wp.array(
            np.ascontiguousarray(node.material, dtype=np.uint8),
            dtype=wp.uint8,
            device=self.device(),
        )
        self._volume_cache[key] = (dens, mat)
        mb = node.density.nbytes / 1e6 + node.material.nbytes / 1e6
        logger.debug("uploaded volume %s %s (%.1f MB)", node.name, node.density.shape, mb)
        return dens, mat

    def invalidate_node(self, node_id: str) -> None:
        """Drop cached device buffers for one node (geometry edit, or removal)."""
        for cache in (self._mesh_cache, self._volume_cache):
            for key in [k for k in cache if k.startswith(f"{node_id}:")]:
                del cache[key]

    def clear_caches(self) -> None:
        """Drop every device buffer."""
        self._mesh_cache.clear()
        self._volume_cache.clear()
        self._scratch.clear()

    # ------------------------------------------------------------------ scratch
    def _get_scratch(self, n_rays: int, n_materials: int, n_bins: int = 0) -> dict[str, Any]:
        """Allocate (or reuse) the per-chunk scratch buffers.

        The depth-bin buffer is ``n_bins`` times the size of ``lambda`` and is the only
        allocation here that scales with a user-facing knob, so it is keyed like the rest
        and sized to one, not zero, when MPI is off -- Warp rejects null arrays.
        """
        wp = self._warp()
        key = f"{n_rays}:{n_materials}:{n_bins}"
        if self._scratch.get("_key") == key:
            return self._scratch
        dev = self.device()
        self._scratch = {
            "_key": key,
            # K times the size of `lambda`, so it dominates this pass's memory traffic
            # whenever MPI is on. float32 deliberately: float64 was measured to change the
            # sum-constraint residual by zero bits and cost 30%.
            "lambda_bins": wp.zeros(
                (n_rays, n_materials * n_bins if n_bins else 1), dtype=wp.float32, device=dev
            ),
            "hits_t": wp.zeros((n_rays, MAX_HITS), dtype=wp.float32, device=dev),
            "hits_obj": wp.zeros((n_rays, MAX_HITS), dtype=wp.int32, device=dev),
            "hits_sign": wp.zeros((n_rays, MAX_HITS), dtype=wp.int32, device=dev),
            "hits_count": wp.zeros(n_rays, dtype=wp.int32, device=dev),
            "depth": wp.zeros((n_rays, MAX_OBJECTS), dtype=wp.int32, device=dev),
            "lambda": wp.zeros((n_rays, n_materials), dtype=wp.float32, device=dev),
            "depth_first": wp.zeros(n_rays, dtype=wp.float32, device=dev),
            "depth_weighted": wp.zeros(n_rays, dtype=wp.float32, device=dev),
            "object_id": wp.zeros(n_rays, dtype=wp.int32, device=dev),
            "overflow": wp.zeros(n_rays, dtype=wp.uint8, device=dev),
            "path_length": wp.zeros(n_rays, dtype=wp.float32, device=dev),
        }
        return self._scratch

    # ------------------------------------------------------------------ main entry
    def geometry_pass(self, scene: Scene, rays: RayBundle) -> AOVSet:
        """Compute ``Lambda`` and the AOVs for ``rays`` (section 7.2)."""
        import warp as wp

        from xraysim.render import kernels_warp as K

        t_start = time.perf_counter()
        dev = self.device()
        n_materials = max(len(scene.materials), 1)

        meshes = scene.renderable_meshes
        volumes = scene.renderable_volumes
        if len(meshes) > MAX_OBJECTS:
            raise ValueError(
                f"{len(meshes)} mesh objects exceeds MAX_OBJECTS={MAX_OBJECTS}. "
                "Raise the constant and rebuild, or merge objects that share a material "
                "and a priority."
            )

        # ---- per-object device data (small; rebuilt each pass) ----------------
        mesh_ids: list[int] = []
        inv_xforms: list[NDArray[np.float32]] = []
        materials: list[int] = []
        priorities: list[int] = []
        densities: list[float] = []
        watertight: list[int] = []
        for node in meshes:
            mesh_ids.append(self._get_mesh(node).id)
            inv_xforms.append(node.transform.inverse_matrix().astype(np.float32))
            materials.append(int(node.material_index))
            priorities.append(int(node.priority))
            densities.append(float(scene.materials[node.material_index].density))
            watertight.append(1 if node.is_watertight else 0)

        n_meshes = len(meshes)
        if n_meshes:
            d_mesh_ids: Any = wp.array(
                np.asarray(mesh_ids, dtype=np.uint64), dtype=wp.uint64, device=dev
            )
            d_inv: Any = wp.array(np.stack(inv_xforms), dtype=wp.mat44, device=dev)
            d_mat: Any = wp.array(np.asarray(materials, dtype=np.int32), dtype=wp.int32, device=dev)
            d_pri: Any = wp.array(
                np.asarray(priorities, dtype=np.int32), dtype=wp.int32, device=dev
            )
            d_den: Any = wp.array(
                np.asarray(densities, dtype=np.float32), dtype=wp.float32, device=dev
            )
            d_wt: Any = wp.array(np.asarray(watertight, dtype=np.int32), dtype=wp.int32, device=dev)
        else:
            # Warp requires non-null arrays even when the loop bound is zero.
            d_mesh_ids = wp.zeros(1, dtype=wp.uint64, device=dev)
            d_inv = wp.zeros(1, dtype=wp.mat44, device=dev)
            d_mat = wp.zeros(1, dtype=wp.int32, device=dev)
            d_pri = wp.zeros(1, dtype=wp.int32, device=dev)
            d_den = wp.zeros(1, dtype=wp.float32, device=dev)
            d_wt = wp.zeros(1, dtype=wp.int32, device=dev)

        origins_all = np.ascontiguousarray(rays.origins.reshape(-1, 3), dtype=np.float32)
        targets_all = np.ascontiguousarray(rays.targets.reshape(-1, 3), dtype=np.float32)
        n_rays_total = targets_all.shape[0]
        per_ray_origin = 1 if rays.origin_is_per_ray else 0

        out_lambda = np.zeros((n_rays_total, n_materials), dtype=np.float32)
        out_depth_first = np.full(n_rays_total, -1.0, dtype=np.float32)
        out_depth_weighted = np.zeros(n_rays_total, dtype=np.float32)
        out_object_id = np.full(n_rays_total, -1, dtype=np.int32)
        out_overflow = np.zeros(n_rays_total, dtype=np.uint8)
        out_path = np.zeros(n_rays_total, dtype=np.float32)

        # ---- MPI depth binning -------------------------------------------------
        bins = rays.mpi_bins
        n_bins = bins.n_planes if bins is not None else 0
        out_lambda_bins: NDArray[np.float32] | None = None
        if bins is not None:
            bin_axis = wp.vec3(*[float(v) for v in bins.axis_world])
            bin_z_near = float(bins.z_edges_mm[0])
            bin_dz = float(bins.dz_mm)
            host_bins = np.zeros((n_rays_total, n_materials * n_bins), dtype=np.float32)
            out_lambda_bins = host_bins
            # Logged because this is the one allocation here that scales with a
            # user-facing knob: K times the size of Lambda, and quadratic in resolution.
            logger.info(
                "MPI binning enabled: %d planes over %.1f mm, host buffer %.1f MB",
                n_bins,
                bins.thickness_mm,
                host_bins.nbytes / 1e6,
            )
        else:
            bin_axis = wp.vec3(0.0, 0.0, 1.0)
            bin_z_near = 0.0
            bin_dz = 0.0

        chunk = min(self.chunk_rays, max(n_rays_total, 1))
        scratch = self._get_scratch(chunk, n_materials, n_bins)

        for start in range(0, n_rays_total, chunk):
            stop = min(start + chunk, n_rays_total)
            n = stop - start

            # Reset only the outputs; the hit scratch is fully rewritten per ray.
            for key in ("lambda", "depth_weighted", "path_length", "overflow", "hits_count"):
                scratch[key].zero_()
            if n_bins:
                scratch["lambda_bins"].zero_()
            scratch["depth_first"].fill_(-1.0)
            scratch["object_id"].fill_(-1)

            d_targets: Any = wp.array(targets_all[start:stop], dtype=wp.vec3, device=dev)
            if per_ray_origin:
                d_origins: Any = wp.array(origins_all[start:stop], dtype=wp.vec3, device=dev)
            else:
                d_origins = wp.array(origins_all[:1], dtype=wp.vec3, device=dev)

            wp.launch(
                K.mesh_all_hits_kernel,
                dim=n,
                inputs=[
                    d_origins,
                    d_targets,
                    per_ray_origin,
                    d_mesh_ids,
                    d_inv,
                    d_mat,
                    d_pri,
                    d_den,
                    d_wt,
                    n_meshes,
                    scratch["hits_t"],
                    scratch["hits_obj"],
                    scratch["hits_sign"],
                    scratch["hits_count"],
                    scratch["depth"],
                    scratch["lambda"],
                    scratch["depth_first"],
                    scratch["depth_weighted"],
                    scratch["object_id"],
                    scratch["overflow"],
                    scratch["path_length"],
                    n_materials,
                    scratch["lambda_bins"],
                    bin_axis,
                    bin_z_near,
                    bin_dz,
                    n_bins,
                ],
                device=dev,
            )

            for vol_index, vnode in enumerate(volumes):
                dens, mat = self._get_volume(vnode)
                step = VOLUME_STEP_FRACTION * vnode.min_spacing_mm
                inv = vnode.transform.inverse_matrix().astype(np.float32)
                wp.launch(
                    K.volume_march_kernel,
                    dim=n,
                    inputs=[
                        d_origins,
                        d_targets,
                        per_ray_origin,
                        dens,
                        mat,
                        wp.mat44(inv.flatten().tolist()),
                        wp.vec3(*[float(v) for v in vnode.origin_mm]),
                        wp.vec3(*[float(v) for v in vnode.spacing_mm]),
                        int(vnode.priority),
                        float(step),
                        int(rays.jitter_seed),
                        scratch["hits_t"],
                        scratch["hits_obj"],
                        scratch["hits_sign"],
                        scratch["hits_count"],
                        scratch["depth"],
                        d_pri,
                        n_meshes,
                        scratch["lambda"],
                        scratch["depth_first"],
                        scratch["depth_weighted"],
                        scratch["object_id"],
                        scratch["path_length"],
                        n_meshes + vol_index,
                        n_materials,
                        scratch["lambda_bins"],
                        bin_axis,
                        bin_z_near,
                        bin_dz,
                        n_bins,
                    ],
                    device=dev,
                )

            wp.synchronize_device(dev)
            out_lambda[start:stop] = scratch["lambda"].numpy()[:n]
            out_depth_first[start:stop] = scratch["depth_first"].numpy()[:n]
            out_depth_weighted[start:stop] = scratch["depth_weighted"].numpy()[:n]
            out_object_id[start:stop] = scratch["object_id"].numpy()[:n]
            out_overflow[start:stop] = scratch["overflow"].numpy()[:n]
            out_path[start:stop] = scratch["path_length"].numpy()[:n]
            if out_lambda_bins is not None:
                out_lambda_bins[start:stop] = scratch["lambda_bins"].numpy()[:n]

        h, w = rays.shape_hw
        n_sub = rays.subsamples
        if n_sub > 1:
            # Average the N_sub x N_sub stratified samples per pixel (section 7.5).
            # Averaging Lambda across sub-samples is legitimate -- they are different rays
            # through the same pixel, not a blur of one ray's result.
            def collapse(a: NDArray[Any], *rest: int) -> NDArray[Any]:
                return a.reshape(h, w, n_sub * n_sub, *rest)

            out_lambda_i = collapse(out_lambda, n_materials).mean(axis=2)
            # Averaging the depth bins across sub-samples is the same operation applied to
            # Lambda, and averaging is linear, so the sum constraint survives it exactly.
            bins_i = (
                collapse(out_lambda_bins, n_materials * n_bins).mean(axis=2)
                if out_lambda_bins is not None
                else None
            )
            depth_first_i = np.where((dfr := collapse(out_depth_first)) < 0, np.nan, dfr)
            with np.errstate(invalid="ignore"):
                depth_first_i = np.nan_to_num(np.nanmean(depth_first_i, axis=2), nan=-1.0)
            depth_weighted_i = collapse(out_depth_weighted).mean(axis=2)
            object_id_i = collapse(out_object_id)[:, :, 0]
            overflow_i = collapse(out_overflow).max(axis=2)
            path_i = collapse(out_path).mean(axis=2)
        else:
            out_lambda_i = out_lambda.reshape(h, w, n_materials)
            bins_i = (
                out_lambda_bins.reshape(h, w, n_materials * n_bins)
                if out_lambda_bins is not None
                else None
            )
            depth_first_i = out_depth_first.reshape(h, w)
            depth_weighted_i = out_depth_weighted.reshape(h, w)
            object_id_i = out_object_id.reshape(h, w)
            overflow_i = out_overflow.reshape(h, w)
            path_i = out_path.reshape(h, w)

        object_ids = [n.node_id for n in meshes] + [v.node_id for v in volumes]
        aovs = AOVSet(
            lambda_=np.ascontiguousarray(out_lambda_i, dtype=np.float32),
            depth_first=np.ascontiguousarray(depth_first_i, dtype=np.float32),
            depth_weighted=np.ascontiguousarray(depth_weighted_i, dtype=np.float32),
            object_id=np.ascontiguousarray(object_id_i, dtype=np.int32),
            overflow=np.ascontiguousarray(overflow_i, dtype=np.uint8),
            path_length=np.ascontiguousarray(path_i, dtype=np.float32),
            lambda_bins=(
                np.ascontiguousarray(bins_i.reshape(h, w, n_materials, n_bins), dtype=np.float32)
                if bins_i is not None
                else None
            ),
            material_names=list(scene.materials.names),
            object_ids=object_ids,
        )
        elapsed = time.perf_counter() - t_start
        aovs.metadata.update(
            {
                "backend": self.name,
                "device": self.device_description(),
                "geometry_pass_seconds": elapsed,
                "n_rays": n_rays_total,
                "n_meshes": n_meshes,
                "n_volumes": len(volumes),
            }
        )

        if aovs.overflow_count:
            # Section 6.4: never let this pass silently.
            logger.warning(
                "MAX_HITS (%d) exceeded on %d of %d pixels. Those pixels are physically "
                "wrong. Inspect the 'overflow' AOV; raise MAX_HITS in kernels_warp.py if "
                "the scene genuinely has that much nested geometry.",
                MAX_HITS,
                aovs.overflow_count,
                n_rays_total,
            )
        logger.info(
            "geometry pass: %d rays, %d mesh(es), %d volume(s) in %.1f ms on %s",
            n_rays_total,
            n_meshes,
            len(volumes),
            elapsed * 1e3,
            self.device_description(),
        )
        return aovs
