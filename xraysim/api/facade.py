"""The headless render API (specification section 11.1) -- the primary deliverable.

``import xraysim`` must not import PySide6 (validation test V14), so nothing in this
module or anything it imports may touch Qt.

This is where the two passes, the detector chain and the cosmetic chain are wired
together in the order section 9.1 mandates.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.detector.postproc import PostProcessConfig, apply_postprocessing
from xraysim.detector.response import DetectorGeometryContext, apply_detector_response
from xraysim.detector.scatter import NoScatter, ScatterModel, scatter_to_primary_ratio
from xraysim.render.aov import AOVSet
from xraysim.render.backend import get_backend
from xraysim.render.cache import RenderCache
from xraysim.render.pass_geometry import RayBundle
from xraysim.render.pass_spectral import SpectralPassConfig, spectral_pass
from xraysim.source.heel import heel_angles_for_detector

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene

__all__ = ["RenderResult", "RenderSettings", "auto_exposure", "build_ray_bundle", "render"]

logger = get_logger(__name__)

N_HEEL_BINS = 256
"""Heel transmission is tabulated against emission angle rather than stored per pixel: a
full ``H x W x n_E`` cube is 840 MB at 1024^2."""


@dataclass
class RenderSettings:
    """Everything that is not part of the scene itself."""

    aovs: tuple[str, ...] = ("intensity",)
    backend: str = "auto"
    subsamples: int = 1
    """``N_sub x N_sub`` stratified pixel supersampling (section 7.5)."""

    resolution_scale: float = 1.0
    """<1 renders at reduced resolution for interactive preview (section 7.4)."""

    focal_spot_mode: str = "fast"
    """``"fast"`` (section 2.4 convolution) or ``"accurate"`` (supersampled source)."""

    focal_spot_samples: int = 9
    apply_noise: bool = True
    apply_mtf: bool = True
    apply_postproc: bool = True
    postproc: PostProcessConfig = field(default_factory=PostProcessConfig)
    scatter_model: ScatterModel = field(default_factory=NoScatter)
    seed: int = 0
    photon_counting: bool | None = None
    digitize: bool = True


@dataclass
class RenderResult:
    """A rendered radiograph plus everything needed to reproduce it."""

    intensity: NDArray[np.float64]
    """Final image. Post-processed if enabled, otherwise the digitised detector output."""

    intensity_raw: NDArray[np.float64]
    """Noise-free, unprocessed mean detector signal."""

    aovs: AOVSet
    spectral: Any = None
    response: Any = None
    sidecar: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        """Image shape ``(H, W)``."""
        return (int(self.intensity.shape[0]), int(self.intensity.shape[1]))

    def __getitem__(self, key: str) -> NDArray[Any]:
        """Access any output by name: ``"intensity"``, ``"lambda"``, ``"object_mask"``..."""
        if key in ("intensity", "intensity_postproc"):
            return self.intensity
        if key == "intensity_raw":
            return self.intensity_raw
        if key == "mean_energy" and self.spectral is not None:
            return self.spectral.mean_transmitted_energy_kev  # type: ignore[no-any-return]
        if key == "n_eff" and self.response is not None:
            return self.response.n_eff  # type: ignore[no-any-return]
        return self.aovs[key]

    def save(
        self,
        path: str | Path,
        *,
        sidecar: bool = True,
        aovs: tuple[str, ...] | None = None,
        normalize: bool = False,
    ) -> Path:
        """Write the image (and optionally its sidecar and AOVs) to disk.

        The sidecar records the **complete resolved parameter set**, the library version
        and the git commit hash. Section 11.2 makes this non-negotiable: an image whose
        provenance is not recorded cannot be used as research data.
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_image(out, self.intensity, normalize=normalize)

        if aovs:
            for name in aovs:
                data = self[name]
                aov_path = out.with_name(f"{out.stem}_{name}.npy")
                np.save(aov_path, data)

        if sidecar:
            side = out.with_suffix(".json")
            side.write_text(json.dumps(self.sidecar, indent=2, default=_json_default), "utf-8")
        return out


def _json_default(obj: Any) -> Any:
    """JSON encoder fallback for numpy scalars and arrays."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _write_image(path: Path, image: NDArray[np.float64], *, normalize: bool) -> None:
    """Write a 2-D array as TIFF/PNG, preserving bit depth where the format allows."""
    suffix = path.suffix.lower()
    data = np.asarray(image)
    if normalize:
        lo, hi = float(data.min()), float(data.max())
        data = (data - lo) / max(hi - lo, 1e-12)
        data = data * 65535.0

    if suffix in (".tif", ".tiff"):
        import tifffile

        tifffile.imwrite(str(path), np.clip(data, 0, 65535).astype(np.uint16))
    elif suffix == ".npy":
        np.save(path, data)
    else:
        from PIL import Image as PILImage

        arr = np.clip(data, 0, 65535)
        if arr.max() > 255:
            arr = arr / max(arr.max(), 1e-12) * 255.0
        PILImage.fromarray(arr.astype(np.uint8)).save(path)


def _git_commit() -> str | None:
    """Current git commit hash, or ``None`` outside a repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parent.parent.parent,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:  # pragma: no cover
        pass
    return None


def build_ray_bundle(
    scene: Scene,
    *,
    subsamples: int = 1,
    resolution_scale: float = 1.0,
    seed: int = 0,
    source_offsets_mm: NDArray[np.float64] | None = None,
) -> RayBundle:
    """Generate the detector ray bundle (section 7.5).

    For pixel ``(u, v)``, ``dir = normalize(pixel_center - source)``. With
    ``subsamples > 1`` each pixel is split into ``N_sub x N_sub`` stratified sub-pixels
    with jitter, which is what removes the staircase on high-contrast edges.
    """
    det_node = scene.detector_node
    src_node = scene.source_node
    if det_node is None or det_node.detector is None:
        raise ValueError("scene has no detector")
    if src_node is None:
        raise ValueError("scene has no source")

    det = det_node.detector
    nx, ny = det.geometry.pixels
    if resolution_scale != 1.0:
        nx = max(round(nx * resolution_scale), 1)
        ny = max(round(ny * resolution_scale), 1)

    du = det.geometry.size_mm[0] / nx
    dv = det.geometry.size_mm[1] / ny
    u, v = det.geometry.pixel_axes_local((nx, ny))

    if subsamples > 1:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0xA0F]))
        k = subsamples
        # Stratified offsets within the pixel, in units of pixel pitch.
        offs = (np.arange(k) + 0.5) / k - 0.5
        ou, ov = np.meshgrid(offs, offs, indexing="xy")
        jitter = (rng.random((k * k, 2)) - 0.5) / k
        sub_u = (ou.ravel() + jitter[:, 0]) * du
        sub_v = (ov.ravel() + jitter[:, 1]) * dv
        uu = u[None, :, None] + sub_u[None, None, :]
        vv = v[:, None, None] + sub_v[None, None, :]
        uu = np.broadcast_to(uu, (ny, nx, k * k))
        vv = np.broadcast_to(vv, (ny, nx, k * k))
        local = np.stack([uu, vv, np.zeros_like(uu)], axis=-1).reshape(-1, 3)
    else:
        uu, vv = np.meshgrid(u, v, indexing="xy")
        local = np.stack([uu, vv, np.zeros_like(uu)], axis=-1).reshape(-1, 3)

    m = det_node.transform.matrix()
    targets = local @ m[:3, :3].T + m[:3, 3]

    if source_offsets_mm is None:
        origins = src_node.transform.translation.reshape(1, 3)
    else:
        origins = np.asarray(source_offsets_mm, dtype=np.float64).reshape(-1, 3)

    return RayBundle(
        origins=origins,
        targets=targets,
        shape_hw=(ny, nx),
        subsamples=subsamples,
        jitter_seed=seed,
    )


def _geometry_terms(scene: Scene, shape_hw: tuple[int, int]) -> dict[str, Any]:
    """Per-pixel geometry that depends only on Pass-A-invalidating state (section 7.3).

    Pixel positions, source distances, obliquity cosines, heel emission angles and
    collimator transmission all change only when the source or detector moves or the
    detector is re-sized. Recomputing them when the user merely nudges kVp would put an
    O(pixels) cost back into the pass whose whole point is to be independent of it.
    """
    det_node = scene.detector_node
    src_node = scene.source_node
    assert det_node is not None and det_node.detector is not None and src_node is not None
    det = det_node.detector

    h, w = shape_hw
    nx, ny = w, h
    du = det.geometry.size_mm[0] / nx
    dv = det.geometry.size_mm[1] / ny
    local = det.geometry.pixel_centers_local((nx, ny))
    m = det_node.transform.matrix()
    pixel_world = local @ m[:3, :3].T + m[:3, 3]

    source_pos = src_node.transform.translation
    delta = pixel_world - source_pos
    distances = np.linalg.norm(delta, axis=-1)
    directions = delta / np.maximum(distances, 1e-12)[..., None]
    normal = m[:3, 2] / max(float(np.linalg.norm(m[:3, 2])), 1e-12)
    cos_gamma = np.abs(directions @ normal)

    # The anode-cathode axis is the detector's local +Y by convention.
    anode_axis = m[:3, 1] / max(float(np.linalg.norm(m[:3, 1])), 1e-12)
    theta = heel_angles_for_detector(
        pixel_world, source_pos, src_node.direction, anode_axis
    )

    sid = float(np.linalg.norm(det_node.transform.translation - source_pos))
    return {
        "pixel_world": pixel_world,
        "distances": distances,
        "cos_gamma": cos_gamma,
        "theta": theta,
        "matrix": m,
        "source_pos": source_pos,
        "detector_center": det_node.transform.translation,
        "grid_axis": m[:3, 0],
        "pitch_mm": (du, dv),
        "sid_mm": sid,
    }


def _spectral_config(
    scene: Scene,
    shape_hw: tuple[int, int],
    settings: RenderSettings,
    geometry: dict[str, Any] | None = None,
) -> tuple[SpectralPassConfig, dict[str, Any]]:
    """Assemble the per-pixel geometry and response terms Pass B needs."""
    from xraysim.materials.presets import get_preset
    from xraysim.materials.xcom import mu_over_rho_compound

    det_node = scene.detector_node
    src_node = scene.source_node
    assert det_node is not None and det_node.detector is not None and src_node is not None
    det = det_node.detector
    src = src_node.source
    assert src is not None

    geo = geometry if geometry is not None else _geometry_terms(scene, shape_hw)
    pixel_world = geo["pixel_world"]
    distances = geo["distances"]
    cos_gamma = geo["cos_gamma"]
    m = geo["matrix"]
    du, dv = geo["pitch_mm"]

    spectrum = src.spectrum()

    # ---- heel effect, tabulated against emission angle -----------------------
    heel_index: NDArray[np.int64] | None = None
    heel_lut: NDArray[np.float64] | None = None
    if src.heel_enabled:
        theta = geo["theta"]
        theta_lo, theta_hi = float(theta.min()), float(theta.max())
        if theta_hi - theta_lo > 1e-9:
            grid = np.linspace(theta_lo, theta_hi, N_HEEL_BINS)
            heel_lut = src.heel_transmission(grid, field_half_angle_rad=max(abs(theta_hi), 1e-3))
            heel_index = np.clip(
                np.searchsorted(grid, theta.ravel()), 0, N_HEEL_BINS - 1
            ).astype(np.int64)

    # ---- collimation ---------------------------------------------------------
    collimator_t = None
    if not src.collimation.is_open:
        # In-plane coordinates measured on the detector, at its own distance.
        rel = pixel_world - det_node.transform.translation
        axis_u = m[:3, 0] / max(float(np.linalg.norm(m[:3, 0])), 1e-12)
        axis_v = m[:3, 1] / max(float(np.linalg.norm(m[:3, 1])), 1e-12)
        collimator_t = src.collimation.transmission(
            rel @ axis_u, rel @ axis_v, geo["sid_mm"]
        )

    scint = get_preset(det.scintillator)
    config = SpectralPassConfig(
        distances_mm=distances,
        cos_gamma=cos_gamma,
        reference_distance_mm=spectrum.reference_distance_mm,
        pixel_area_mm2=du * dv,
        detector_mu_over_rho=mu_over_rho_compound(scint.composition, spectrum.energies_kev),
        detector_density=scint.density,
        detector_thickness_mm=det.thickness_mm,
        energy_integrating=(
            not src.photon_counting
            if settings.photon_counting is None
            else not settings.photon_counting
        ),
        heel_index=heel_index,
        heel_lut=heel_lut,
        collimator_transmission=collimator_t,
    )
    context = {**geo, "spectrum": spectrum}
    return config, context


def render(
    scene: Scene,
    aovs: list[str] | tuple[str, ...] = ("intensity",),
    *,
    settings: RenderSettings | None = None,
    cache: RenderCache | None = None,
    **kwargs: Any,
) -> RenderResult:
    """Render a radiograph (section 11.1).

    Parameters
    ----------
    aovs
        Which outputs to compute. ``"object_mask"`` is expensive and only produced on
        request; everything else comes out of the geometry pass anyway.
    settings
        Full control; ``**kwargs`` is a shorthand that sets fields on a default instance.
    cache
        Reuse a :class:`~xraysim.render.cache.RenderCache` across calls to skip whichever
        passes are still valid (section 7.3).
    """
    cfg = settings or RenderSettings()
    for key, value in kwargs.items():
        if not hasattr(cfg, key):
            raise TypeError(f"unknown render setting {key!r}")
        setattr(cfg, key, value)
    cfg.aovs = tuple(aovs)

    det_node = scene.detector_node
    src_node = scene.source_node
    if det_node is None or det_node.detector is None:
        raise ValueError("scene has no detector; call scene.add_detector(...)")
    if src_node is None or src_node.source is None:
        raise ValueError("scene has no source; call scene.add_source(...)")
    det = det_node.detector
    src = src_node.source

    t0 = time.perf_counter()
    cache = cache or RenderCache()
    backend = get_backend(cfg.backend)

    nx, ny = det.geometry.pixels
    if cfg.resolution_scale != 1.0:
        nx = max(round(nx * cfg.resolution_scale), 1)
        ny = max(round(ny * cfg.resolution_scale), 1)
    shape_hw = (ny, nx)
    cache.check_geometry_key(scene, shape_hw, cfg.subsamples)

    # ---------------------------------------------------------------- Pass A
    if cache.needs_geometry:
        cache.stats.pop("geometry_terms", None)
        if cfg.focal_spot_mode == "accurate" and cfg.focal_spot_samples > 1:
            aov_set = _accurate_focal_spot_pass(scene, backend, cfg, shape_hw)
        else:
            rays = build_ray_bundle(
                scene,
                subsamples=cfg.subsamples,
                resolution_scale=cfg.resolution_scale,
                seed=cfg.seed,
            )
            aov_set = backend.geometry_pass(scene, rays)
        cache.aovs = aov_set
    assert cache.aovs is not None
    aov_set = cache.aovs
    t_geom = time.perf_counter()

    # ---------------------------------------------------------------- Pass B
    # The per-pixel geometry rides along with the Pass-A cache: it is invalidated by
    # exactly the same events (section 7.3).
    geometry_terms = cache.stats.get("geometry_terms")
    if geometry_terms is None or geometry_terms.get("_shape") != shape_hw:
        geometry_terms = {**_geometry_terms(scene, shape_hw), "_shape": shape_hw}
        cache.stats["geometry_terms"] = geometry_terms
    spec_config, ctx = _spectral_config(scene, shape_hw, cfg, geometry_terms)
    spectrum = ctx["spectrum"]
    spectral = spectral_pass(
        aov_set.lambda_,
        scene.materials.mu_over_rho_matrix(),
        spectrum.fluence,
        spectrum.energies_kev,
        spec_config,
    )
    cache.spectral = spectral
    t_spec = time.perf_counter()

    # ---------------------------------------------------------------- scatter hook
    scatter_img = None
    scatter_stats: dict[str, float] = {}
    if not isinstance(cfg.scatter_model, NoScatter):
        scatter_img = cfg.scatter_model.estimate(
            aov_set.lambda_, spectral.signal, {"pitch_mm": ctx["pitch_mm"]}
        )
        scatter_stats = scatter_to_primary_ratio(scatter_img, spectral.signal)

    # ---------------------------------------------------------------- detector chain
    depth_w = aov_set.depth_weighted
    valid = depth_w > 0
    sod_eff = float(depth_w[valid].mean()) if np.any(valid) else ctx["sid_mm"] * 0.5
    geometry_ctx = DetectorGeometryContext(
        sid_mm=ctx["sid_mm"],
        sod_eff_mm=sod_eff,
        pitch_mm=ctx["pitch_mm"],
        pixel_positions_mm=ctx["pixel_world"],
        source_position_mm=ctx["source_pos"],
        detector_center_mm=ctx["detector_center"],
        grid_axis_mm=ctx["grid_axis"],
    )
    response = apply_detector_response(
        spectral,
        det,
        src,
        geometry_ctx,
        scatter=scatter_img,
        focal_blur=(cfg.focal_spot_mode == "fast"),
        apply_noise=cfg.apply_noise,
        apply_mtf_stage=cfg.apply_mtf,
        digitize=cfg.digitize,
        energy_integrating=(None if cfg.photon_counting is None else not cfg.photon_counting),
    )
    cache.response = response

    # ---------------------------------------------------------------- cosmetic
    final = response.digital
    post_record: dict[str, Any] = {"enabled": False}
    if cfg.apply_postproc:
        post = apply_postprocessing(response.digital, cfg.postproc)
        final = post.image
        post_record = {"enabled": True, "stages": post.stages, "config": post.config}

    cache.mark_clean()
    t_end = time.perf_counter()

    # ---------------------------------------------------------------- object masks
    if "object_mask" in cfg.aovs:
        aov_set.object_mask = _object_masks(aov_set)

    from xraysim import __version__
    from xraysim.spectra.hvl import beam_quality

    quality = beam_quality(spectrum)
    sidecar = {
        "xraysim_version": __version__,
        "git_commit": _git_commit(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "scene": scene.to_dict(),
        "source": src.to_dict(),
        "detector": det.to_dict(),
        "beam_quality": quality.to_dict(),
        "geometry": {
            "sid_mm": ctx["sid_mm"],
            "sod_eff_mm": sod_eff,
            "magnification": scene.magnification,
            "pitch_mm": list(ctx["pitch_mm"]),
            "shape_hw": list(shape_hw),
        },
        "render_settings": {
            "backend": backend.name,
            "device": backend.device_description(),
            "subsamples": cfg.subsamples,
            "resolution_scale": cfg.resolution_scale,
            "focal_spot_mode": cfg.focal_spot_mode,
            "focal_spot_samples": cfg.focal_spot_samples,
            "apply_noise": cfg.apply_noise,
            "apply_mtf": cfg.apply_mtf,
            "seed": cfg.seed,
            "aovs": list(cfg.aovs),
        },
        "detector_chain": response.stages,
        "postprocessing": post_record,
        "scatter": {
            "model": cfg.scatter_model.name,
            **scatter_stats,
            "_warning": (
                "scatter disabled: chest radiographs will have unrealistically high "
                "contrast. Typical clinical SPR for an adult chest without a grid is 2-5."
            )
            if isinstance(cfg.scatter_model, NoScatter)
            else "approximate kernel model, not a transport calculation",
        },
        "aov_summary": aov_set.summary(),
        # Spec v2 section 5.8: the fully resolved settings, so a dataset is reproducible
        # from its metadata alone rather than from the config files that produced it.
        "settings": _resolved_settings(),
        "timing_seconds": {
            "geometry_pass": t_geom - t0,
            "spectral_pass": t_spec - t_geom,
            "detector_and_post": t_end - t_spec,
            "total": t_end - t0,
        },
    }

    logger.info(
        "render %dx%d: geometry %.1f ms, spectral %.1f ms, detector+post %.1f ms",
        shape_hw[1], shape_hw[0],
        (t_geom - t0) * 1e3, (t_spec - t_geom) * 1e3, (t_end - t_spec) * 1e3,
    )

    return RenderResult(
        intensity=final,
        intensity_raw=response.raw,
        aovs=aov_set,
        spectral=spectral,
        response=response,
        sidecar=sidecar,
    )


def _resolved_settings() -> dict[str, Any]:
    """Every effective setting, flat, for the sidecar (spec v2 section 5.8)."""
    from xraysim.core.settings import settings

    return dict(settings().resolved())


def _object_masks(aovs: AOVSet) -> NDArray[np.uint8]:
    """Per-object first-hit coverage masks, as ground truth for segmentation training."""
    n_obj = len(aovs.object_ids)
    h, w = aovs.shape_hw
    masks = np.zeros((h, w, max(n_obj, 1)), dtype=np.uint8)
    for i in range(n_obj):
        masks[:, :, i] = (aovs.object_id == i).astype(np.uint8)
    return masks


def _accurate_focal_spot_pass(
    scene: Scene, backend: Any, cfg: RenderSettings, shape_hw: tuple[int, int]
) -> AOVSet:
    """Accurate focal-spot mode: supersample the source, average the images (section 2.4).

    Costs ``N_s x`` Pass A. Note this averages the *Lambda* buffers across source
    positions, which is legitimate -- they are genuinely different rays -- and is not the
    forbidden "blur Lambda" of section 0.2, which would mix neighbouring pixels of a
    single ray set.
    """
    src_node = scene.source_node
    assert src_node is not None and src_node.source is not None
    spot = src_node.source.focal_spot
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 0xF0CA1]))
    offsets_2d = spot.samples(cfg.focal_spot_samples, rng)

    m = src_node.transform.matrix()
    axis_u = m[:3, 0]
    axis_v = m[:3, 1]
    base = src_node.transform.translation

    accum: AOVSet | None = None
    for i, (ou, ov) in enumerate(offsets_2d):
        position = base + axis_u * ou + axis_v * ov
        rays = build_ray_bundle(
            scene,
            subsamples=cfg.subsamples,
            resolution_scale=cfg.resolution_scale,
            seed=cfg.seed + i,
        )
        rays.origins = position.reshape(1, 3)
        result = backend.geometry_pass(scene, rays)
        if accum is None:
            accum = result
            accum.lambda_ = accum.lambda_.astype(np.float64)  # type: ignore[assignment]
        else:
            accum.lambda_ += result.lambda_
            accum.depth_weighted += result.depth_weighted
            accum.path_length += result.path_length
            accum.overflow = np.maximum(accum.overflow, result.overflow)
    assert accum is not None
    n = len(offsets_2d)
    accum.lambda_ = (accum.lambda_ / n).astype(np.float32)
    accum.depth_weighted = (accum.depth_weighted / n).astype(np.float32)
    accum.path_length = (accum.path_length / n).astype(np.float32)
    accum.metadata["focal_spot_samples"] = n
    return accum


def auto_exposure(
    scene: Scene,
    *,
    target_kerma_ugy: float = 2.5,
    roi: tuple[slice, slice] | None = None,
    max_iterations: int = 12,
    tolerance: float = 0.01,
    settings: RenderSettings | None = None,
) -> float:
    """AEC-like mode: solve for the mAs that hits a target detector air kerma (section 4.3).

    Cheap because fluence is linear in mAs and only Pass B depends on it: the geometry
    pass runs once and every iteration reuses it.

    Returns
    -------
    The solved mAs, which is also written back to the scene's source.
    """
    src_node = scene.source_node
    if src_node is None or src_node.source is None:
        raise ValueError("scene has no source")
    src = src_node.source

    cfg = settings or RenderSettings(apply_noise=False, apply_postproc=False, digitize=False)
    cache = RenderCache()

    from xraysim.spectra.hvl import KEV_PER_MM2_TIMES_CM2_PER_G_TO_UGY, air_kerma_weights

    result = render(scene, ("intensity",), settings=cfg, cache=cache)
    spectrum = src.spectrum()
    weights = air_kerma_weights(spectrum.energies_kev)

    # Air kerma at the detector, from the primary fluence spectrum shape.
    def kerma_for(mas: float) -> float:
        scale = mas / src.mas
        fluence = result.spectral.primary_fluence * scale
        sel = fluence[roi] if roi is not None else fluence
        mean_fluence = float(np.mean(sel))
        norm = float((spectrum.fluence * weights).sum() / max(spectrum.fluence.sum(), 1e-30))
        return mean_fluence * norm * KEV_PER_MM2_TIMES_CM2_PER_G_TO_UGY

    current = kerma_for(src.mas)
    if current <= 0:
        logger.warning("auto_exposure: no signal reaching the detector; mAs unchanged")
        return src.mas

    # Linear in mAs, so one step is exact; iterate anyway to absorb any nonlinearity a
    # future response model might introduce.
    mas = src.mas
    for _ in range(max_iterations):
        k = kerma_for(mas)
        if abs(k - target_kerma_ugy) / target_kerma_ugy < tolerance:
            break
        mas *= target_kerma_ugy / max(k, 1e-12)
        mas = float(np.clip(mas, 0.01, 2000.0))

    src.mas = mas
    src.invalidate()
    logger.info(
        "auto_exposure: %.3f mAs for %.2f uGy detector air kerma", mas, target_kerma_ugy
    )
    return mas
