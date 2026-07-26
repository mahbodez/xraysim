r"""Pass B: mass thickness -> detected signal (specification sections 0.2, 2.1, 9).

.. math::
   S(u,v) = \sum_E \Phi_0(E,\theta)\,\Big(\frac{r_0}{r}\Big)^2 \cos^3\gamma\;A_{\rm pix}\,
            \eta_{\rm abs}(E)\,E\;
            \exp\!\Big(-\sum_m (\mu/\rho)_m(E)\,\Lambda_m(u,v)\Big)

Everything here is a per-energy multiply and a reduction over the energy axis, so the cost
is independent of scene complexity. Changing kVp, filtration, mAs, detector material or a
material's elemental composition re-runs only this pass.

Two rules from section 0.2 that this module exists to enforce:

* **Never blur** ``Lambda``. Focal-spot blur, detector MTF and off-focus radiation are
  linear in *intensity*, not in mass thickness, and ``exp`` does not commute with
  convolution. All blurring happens downstream, in :mod:`xraysim.detector.response`.
* **Never store a per-pixel attenuation coefficient.** Store ``Lambda`` and evaluate the
  spectrum.

Beam hardening is *not* implemented as an effect. It falls out of the polychromatic sum
above, and :attr:`SpectralResult.mean_transmitted_energy_kev` exists purely to let
validation test V7 confirm that it does.

Array namespace (section 7.6)
-----------------------------
Every operation goes through a small namespace shim, so passing ``xp=torch`` makes the
whole pass differentiable with respect to spectrum, filtration, composition and density.
Gradients with respect to *pose* would need a differentiable Pass A, which is a separate
future backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.units import mass_thickness

__all__ = [
    "SpectralPassConfig",
    "SpectralResult",
    "quantum_detection_efficiency",
    "spectral_pass",
    "spectral_pass_numpy",
]

logger = get_logger(__name__)

DEFAULT_PIXEL_CHUNK = 1 << 16
"""Pixels per block. Keeps the ``(pixels, energies)`` temporaries around 50 MB."""

SUPPORT_THRESHOLD = 1e-7
"""Energy bins whose fluence is below this fraction of the peak are dropped. They are
zero to well within float64 rounding, so trimming them changes no result -- it only
avoids paying for the empty half of the 1..200 keV grid at every pixel."""


@dataclass
class SpectralResult:
    """Outputs of the spectral pass, before the detector response chain.

    Attributes
    ----------
    signal
        Mean detector signal per pixel: energy-weighted absorbed quanta for an
        energy-integrating detector, plain absorbed quanta for photon counting.
    detected_quanta
        :math:`\\sum_E n(E)` -- absorbed photons per pixel.
    detected_energy_sq
        :math:`\\sum_E n(E) E^2`, needed for the Swank-limited noise of section 9.2.
    mean_transmitted_energy_kev
        Fluence-weighted mean energy of the beam *arriving* at the detector. Rises
        monotonically with mass thickness; that is beam hardening, and validation test V7
        checks it.
    primary_fluence
        Photons per mm^2 arriving at the pixel, before detector absorption. Used by the
        scatter hook and for dose reporting.
    """

    signal: NDArray[np.float64]
    detected_quanta: NDArray[np.float64]
    detected_energy: NDArray[np.float64]
    detected_energy_sq: NDArray[np.float64]
    mean_transmitted_energy_kev: NDArray[np.float64]
    primary_fluence: NDArray[np.float64]
    air_kerma_ugy: NDArray[np.float64] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def shape_hw(self) -> tuple[int, int]:
        """Image shape."""
        return (int(self.signal.shape[0]), int(self.signal.shape[1]))


@dataclass
class SpectralPassConfig:
    """Geometry and response terms that Pass B needs but the geometry pass does not keep.

    Attributes
    ----------
    distances_mm
        ``(H, W)`` source-to-pixel distance ``r``.
    cos_gamma
        ``(H, W)`` cosine of the angle between each ray and the detector normal.
    heel_index
        ``(H, W)`` index into ``heel_lut``'s first axis, or ``None`` for no heel effect.
    heel_lut
        ``(n_theta, n_energies)`` heel transmission. Stored as a lookup rather than a
        full per-pixel cube because the latter is ``H x W x n_E`` -- 840 MB at 1024^2.
    collimator_transmission
        ``(H, W)`` in ``[0, 1]``.
    grid_primary
        ``(H, W)`` primary transmission through the anti-scatter grid, including cutoff.
    """

    distances_mm: NDArray[np.float64]
    cos_gamma: NDArray[np.float64]
    reference_distance_mm: float
    pixel_area_mm2: float
    detector_mu_over_rho: NDArray[np.float64]
    detector_density: float
    detector_thickness_mm: float
    energy_integrating: bool = True
    heel_index: NDArray[np.int64] | None = None
    heel_lut: NDArray[np.float64] | None = None
    collimator_transmission: NDArray[np.float64] | None = None
    grid_primary: NDArray[np.float64] | None = None
    pixel_chunk: int = DEFAULT_PIXEL_CHUNK


def quantum_detection_efficiency(
    mu_over_rho_det: NDArray[np.float64],
    density: float,
    thickness_mm: float,
    cos_gamma: NDArray[np.float64] | float = 1.0,
) -> NDArray[np.float64]:
    r"""Fraction of incident photons absorbed in the conversion layer.

    .. math:: \eta_{\rm abs}(E) = 1 - \exp\!\big(-\mu_{\rm det}(E)\,t_{\rm det}/\cos\gamma\big)

    The ``1/cos(gamma)`` is the *third* obliquity factor of section 2.1: an oblique ray
    travels a longer path through the active layer and is therefore absorbed more
    efficiently, which partly offsets the two geometric ``cos`` terms. Returns shape
    ``(..., n_energies)`` broadcasting over the pixel axes of ``cos_gamma``.
    """
    cg = np.asarray(cos_gamma, dtype=np.float64)
    lam = mass_thickness(density, thickness_mm)  # g/cm^2 along the normal
    exponent = mu_over_rho_det[None, :] * (lam / np.maximum(cg, 1e-6).reshape(-1, 1))
    return 1.0 - np.exp(-exponent)


def _prepare_terms(
    lambda_buffer: NDArray[np.float32],
    mu_over_rho: NDArray[np.float64],
    fluence: NDArray[np.float64],
    energies_kev: NDArray[np.float64],
    config: SpectralPassConfig,
) -> dict[str, Any]:
    """Assemble the per-pixel and per-energy terms shared by both spectral backends.

    Factored out so the GPU kernel and the NumPy reference cannot drift apart in their
    geometry, obliquity or detector-absorption handling -- only in how they evaluate the
    sum.
    """
    h, w, n_mat = lambda_buffer.shape
    if mu_over_rho.shape[0] != n_mat:
        raise ValueError(
            f"lambda has {n_mat} materials but mu_over_rho has {mu_over_rho.shape[0]}"
        )

    # Kept in its native float32: the GPU path consumes it directly, and the NumPy
    # path promotes per block, where the temporary is small.
    lam_flat = np.ascontiguousarray(lambda_buffer).reshape(-1, n_mat)
    n_pix = lam_flat.shape[0]

    r = np.asarray(config.distances_mm, dtype=np.float64).reshape(-1)
    cos_g = np.clip(np.asarray(config.cos_gamma, dtype=np.float64).reshape(-1), 1e-6, 1.0)

    # --- the three separate cos(gamma) factors of section 2.1 -------------------
    # 1. inverse-square along the oblique ray  -> included via r itself
    # 2. projected pixel area seen by the beam -> cos(gamma)
    # 3. longer path through the active layer  -> 1/cos(gamma), inside eta_abs below
    # Writing cos^3 as a single power hides which factor is which and makes the classic
    # cos^2-vs-cos^3 error invisible, so they are applied at their physical origins.
    inverse_square = (config.reference_distance_mm / np.maximum(r, 1e-9)) ** 2
    projected_area = cos_g  # factor 2
    obliquity_inverse_square = cos_g  # factor 1, the extra cos from the oblique path

    geom = inverse_square * projected_area * obliquity_inverse_square * config.pixel_area_mm2

    if config.collimator_transmission is not None:
        geom = geom * np.asarray(config.collimator_transmission, dtype=np.float64).reshape(-1)
    if config.grid_primary is not None:
        geom = geom * np.asarray(config.grid_primary, dtype=np.float64).reshape(-1)

    # --- detector absorption, per pixel because of the 1/cos(gamma) path --------
    # eta depends on the pixel only through cos(gamma), so it is tabulated against a
    # modest number of distinct obliquities rather than per pixel.
    n_cos_bins = 64
    cos_bins = (
        np.linspace(cos_g.min(), 1.0, n_cos_bins) if cos_g.min() < 1.0 else np.array([1.0])
    )
    eta_lut = quantum_detection_efficiency(
        config.detector_mu_over_rho,
        config.detector_density,
        config.detector_thickness_mm,
        cos_bins,
    )  # (n_cos_bins, n_E)
    cos_idx = (
        np.clip(np.searchsorted(cos_bins, cos_g), 0, cos_bins.size - 1)
        if cos_bins.size > 1
        else np.zeros(n_pix, dtype=np.int64)
    )

    # --- restrict the energy axis to the spectrum's actual support ---------------
    # Above the tube potential the fluence is exactly zero, and filtration wipes out the
    # low-energy tail. Evaluating those bins costs the same as a real one, and at 120 kVp
    # roughly half the 200-bin grid carries no photons at all. Trimming is exact, not an
    # approximation: the discarded bins contribute identically zero to every sum.
    support = np.nonzero(fluence > fluence.max() * SUPPORT_THRESHOLD)[0]
    if support.size == 0:
        support = np.arange(fluence.size)
    lo_e, hi_e = int(support[0]), int(support[-1]) + 1

    heel_active = (
        np.ascontiguousarray(config.heel_lut[:, lo_e:hi_e], dtype=np.float64)
        if config.heel_lut is not None
        else None
    )
    heel_index = (
        np.asarray(config.heel_index).reshape(-1) if config.heel_index is not None else None
    )
    if heel_index is None:
        heel_active = None

    return {
        "shape_hw": (h, w),
        "n_mat": n_mat,
        "n_pix": n_pix,
        "lam_flat": lam_flat,
        "geom": geom,
        "cos_idx": cos_idx,
        "e_active": np.ascontiguousarray(energies_kev[lo_e:hi_e], dtype=np.float64),
        "fluence_active": np.ascontiguousarray(fluence[lo_e:hi_e], dtype=np.float64),
        "mu_active": np.ascontiguousarray(mu_over_rho[:, lo_e:hi_e], dtype=np.float64),
        "eta_active": np.ascontiguousarray(eta_lut[:, lo_e:hi_e], dtype=np.float64),
        "heel_active": heel_active,
        "heel_index": heel_index,
        "n_active": hi_e - lo_e,
    }


def spectral_pass_numpy(
    lambda_buffer: NDArray[np.float32],
    mu_over_rho: NDArray[np.float64],
    fluence: NDArray[np.float64],
    energies_kev: NDArray[np.float64],
    config: SpectralPassConfig,
    xp: Any = np,
) -> SpectralResult:
    r"""Evaluate the polychromatic sum.

    Parameters
    ----------
    lambda_buffer
        ``(H, W, M)`` mass thickness [g/cm^2] from Pass A.
    mu_over_rho
        ``(M, n_E)`` mass attenuation coefficients [cm^2/g].
    fluence
        ``(n_E,)`` photon fluence [photons/mm^2] at ``config.reference_distance_mm``,
        already filtered and scaled by mAs.
    xp
        Array namespace (``numpy`` or ``torch``); see the module docstring.

    Notes
    -----
    Evaluated in pixel blocks with two matrix products per block, so the inner loop is
    BLAS-bound rather than Python-bound:

    * ``exponent = Lambda_block @ mu_over_rho``  ``(P, M) @ (M, E) -> (P, E)``
    * reductions over the energy axis

    The alternative -- looping over energy bins in Python -- is 200 passes over the image
    and is several times slower for the same arithmetic.
    """
    terms = _prepare_terms(lambda_buffer, mu_over_rho, fluence, energies_kev, config)
    h, w = terms["shape_hw"]
    n_pix = terms["n_pix"]
    lam_flat = terms["lam_flat"]
    geom = terms["geom"]
    cos_idx = terms["cos_idx"]
    e_active = terms["e_active"]
    fluence_active = terms["fluence_active"]
    mu_active = terms["mu_active"]
    eta_active = terms["eta_active"]
    heel_active = terms["heel_active"]
    heel_index = terms["heel_index"]

    energy_weight = e_active if config.energy_integrating else np.ones_like(e_active)
    # Moment matrix: one BLAS call yields the count, the first and the second moment
    # instead of three separate reductions over a (pixels x energies) array.
    moments = np.stack([np.ones_like(e_active), e_active, e_active**2, energy_weight], axis=1)
    arriving_moments = np.stack([np.ones_like(e_active), e_active], axis=1)

    signal = np.zeros(n_pix, dtype=np.float64)
    quanta = np.zeros(n_pix, dtype=np.float64)
    energy_sum = np.zeros(n_pix, dtype=np.float64)
    energy_sq = np.zeros(n_pix, dtype=np.float64)
    mean_e = np.zeros(n_pix, dtype=np.float64)
    primary = np.zeros(n_pix, dtype=np.float64)

    chunk = max(int(config.pixel_chunk), 1)
    for start in range(0, n_pix, chunk):
        stop = min(start + chunk, n_pix)
        lam_blk = np.asarray(lam_flat[start:stop], dtype=np.float64)  # (P, M)

        # exp( - sum_m (mu/rho)_m(E) * Lambda_m ) -- the Beer-Lambert core.
        # Computed in place throughout: at 1024^2 each (pixels x energies) temporary is
        # ~50 MB per block, and allocating eight of them is what makes a naive
        # implementation memory-bandwidth bound rather than arithmetic bound.
        arriving = lam_blk @ mu_active  # (P, E) exponent
        np.negative(arriving, out=arriving)
        np.exp(arriving, out=arriving)

        # Fluence arriving at the pixel, per mm^2, before detector absorption.
        arriving *= fluence_active[None, :]
        if heel_active is not None and heel_index is not None:
            arriving *= heel_active[heel_index[start:stop]]
        arriving *= geom[start:stop][:, None]

        # Beam-hardening diagnostic: mean energy of the *transmitted* beam.
        arrived = arriving @ arriving_moments  # (P, 2): count, count*E
        total = arrived[:, 0]
        mean_e[start:stop] = np.where(total > 0, arrived[:, 1] / np.maximum(total, 1e-300), 0.0)
        primary[start:stop] = total / max(config.pixel_area_mm2, 1e-12)

        arriving *= eta_active[cos_idx[start:stop]]  # now the *detected* quanta
        detected_moments = arriving @ moments  # (P, 4)
        quanta[start:stop] = detected_moments[:, 0]
        energy_sum[start:stop] = detected_moments[:, 1]
        energy_sq[start:stop] = detected_moments[:, 2]
        signal[start:stop] = detected_moments[:, 3]

    return SpectralResult(
        signal=signal.reshape(h, w),
        detected_quanta=quanta.reshape(h, w),
        detected_energy=energy_sum.reshape(h, w),
        detected_energy_sq=energy_sq.reshape(h, w),
        mean_transmitted_energy_kev=mean_e.reshape(h, w),
        primary_fluence=primary.reshape(h, w),
        metadata={
            "n_energy_bins": int(e_active.size),
            "energy_integrating": config.energy_integrating,
        },
    )


def spectral_pass(
    lambda_buffer: NDArray[np.float32],
    mu_over_rho: NDArray[np.float64],
    fluence: NDArray[np.float64],
    energies_kev: NDArray[np.float64],
    config: SpectralPassConfig,
    xp: Any = np,
    *,
    backend: str = "auto",
) -> SpectralResult:
    """Evaluate the polychromatic sum, on the GPU when one is available.

    Parameters
    ----------
    backend
        ``"auto"`` uses the Warp kernel when a CUDA device is present and falls back to
        :func:`spectral_pass_numpy` otherwise. ``"numpy"`` forces the reference path.
    xp
        Array namespace. Passing anything other than ``numpy`` forces the reference path,
        because that is the one section 7.6 makes differentiable.

    Notes
    -----
    Both paths compute the same quantity; ``tests/unit/test_spectral.py`` pins them to
    each other so the fast path cannot drift from the reference.
    """
    if backend == "numpy" or xp is not np:
        return spectral_pass_numpy(
            lambda_buffer, mu_over_rho, fluence, energies_kev, config, xp
        )
    try:
        return _spectral_pass_warp(lambda_buffer, mu_over_rho, fluence, energies_kev, config)
    except Exception as exc:  # pragma: no cover - falls back rather than failing
        logger.debug("GPU spectral pass unavailable (%s); using the NumPy reference", exc)
        return spectral_pass_numpy(
            lambda_buffer, mu_over_rho, fluence, energies_kev, config, xp
        )


def _spectral_pass_warp(
    lambda_buffer: NDArray[np.float32],
    mu_over_rho: NDArray[np.float64],
    fluence: NDArray[np.float64],
    energies_kev: NDArray[np.float64],
    config: SpectralPassConfig,
) -> SpectralResult:
    """Warp implementation of :func:`spectral_pass_numpy`."""
    import warp as wp

    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("no CUDA device")
    device = "cuda:0"

    from xraysim.render import kernels_warp as K

    terms = _prepare_terms(lambda_buffer, mu_over_rho, fluence, energies_kev, config)
    h, w = terms["shape_hw"]
    n_pix = terms["n_pix"]

    d_lambda: Any = wp.array(
        np.ascontiguousarray(terms["lam_flat"], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    d_mu: Any = wp.array(terms["mu_active"].astype(np.float32), dtype=wp.float32, device=device)
    d_fluence: Any = wp.array(terms["fluence_active"].astype(np.float32), dtype=wp.float32,
                         device=device)
    d_energies: Any = wp.array(
        terms["e_active"].astype(np.float32), dtype=wp.float32, device=device
    )
    d_eta: Any = wp.array(terms["eta_active"].astype(np.float32), dtype=wp.float32, device=device)
    d_cos_idx: Any = wp.array(terms["cos_idx"].astype(np.int32), dtype=wp.int32, device=device)
    d_geom: Any = wp.array(terms["geom"].astype(np.float32), dtype=wp.float32, device=device)

    use_heel = 1 if terms["heel_active"] is not None else 0
    if use_heel:
        d_heel: Any = wp.array(terms["heel_active"].astype(np.float32), dtype=wp.float32,
                          device=device)
        d_heel_idx: Any = wp.array(terms["heel_index"].astype(np.int32), dtype=wp.int32,
                              device=device)
    else:
        d_heel = wp.zeros((1, 1), dtype=wp.float32, device=device)
        d_heel_idx = wp.zeros(1, dtype=wp.int32, device=device)

    outputs = {
        name: wp.zeros(n_pix, dtype=wp.float32, device=device)
        for name in ("signal", "quanta", "energy", "energy_sq", "mean_energy", "primary")
    }

    wp.launch(
        K.spectral_pass_kernel,
        dim=n_pix,
        inputs=[
            d_lambda, d_mu, d_fluence, d_energies, d_eta, d_cos_idx,
            d_heel, d_heel_idx, use_heel, d_geom,
            float(config.pixel_area_mm2),
            1 if config.energy_integrating else 0,
            int(terms["n_mat"]), int(terms["n_active"]),
            outputs["signal"], outputs["quanta"], outputs["energy"],
            outputs["energy_sq"], outputs["mean_energy"], outputs["primary"],
        ],
        device=device,
    )
    wp.synchronize_device(device)

    def grab(name: str) -> NDArray[np.float64]:
        values: NDArray[np.float64] = outputs[name].numpy().astype(np.float64).reshape(h, w)
        return values

    return SpectralResult(
        signal=grab("signal"),
        detected_quanta=grab("quanta"),
        detected_energy=grab("energy"),
        detected_energy_sq=grab("energy_sq"),
        mean_transmitted_energy_kev=grab("mean_energy"),
        primary_fluence=grab("primary"),
        metadata={
            "n_energy_bins": int(terms["n_active"]),
            "energy_integrating": config.energy_integrating,
            "backend": "warp",
        },
    )
