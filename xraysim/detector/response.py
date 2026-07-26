"""The detector response chain (specification section 9.1).

The pipeline order **is** the physics and must not be rearranged::

    1. Pass B      -> mean detected quanta and energy-weighted signal
    2. heel / inverse-square / obliquity          (already inside Pass B)
    3. focal spot blur                            (convolution, on intensity)
    4. off-focus halo                             (add wide-blurred copy)
    5. anti-scatter grid                          (primary T_p, scatter T_s)
    6. [optional] scatter addition
    7. quantum noise                              (Poisson / Swank-limited, on quanta)
    8. detector stochastic blur (MTF)             (AFTER noise -- see below)
    9. pixel aperture                             (sinc, part of the MTF)
    10. electronic noise                          (additive Gaussian, uncorrelated)
    11. gain/offset, saturation, ADC quantisation
    12. [optional] cosmetic post-processing

**Step 8 comes after step 7 deliberately.** Scintillator light spread blurs the quantum
noise as well as the signal, which is why real radiographs have *correlated* noise.
Blurring first and adding white noise afterwards is the common shortcut and produces a
visibly wrong -- too grainy, too white -- noise texture. Step 10 is after step 8 for the
opposite reason: readout noise is generated per pixel and is genuinely uncorrelated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.detector.detector import Detector
from xraysim.detector.mtf import apply_mtf, gaussian_blur
from xraysim.detector.noise import (
    apply_electronic_noise,
    apply_quantum_noise,
    effective_quanta,
)
from xraysim.render.pass_spectral import SpectralResult
from xraysim.source.source import XRaySource

__all__ = ["DetectorGeometryContext", "ResponseResult", "apply_detector_response"]

logger = get_logger(__name__)


@dataclass
class DetectorGeometryContext:
    """Geometry the response chain needs but the detector object does not own."""

    sid_mm: float
    sod_eff_mm: float
    pitch_mm: tuple[float, float]
    pixel_positions_mm: NDArray[np.float64] | None = None
    source_position_mm: NDArray[np.float64] | None = None
    detector_center_mm: NDArray[np.float64] | None = None
    grid_axis_mm: NDArray[np.float64] | None = None

    @property
    def oid_eff_mm(self) -> float:
        """Effective object-to-image distance."""
        return max(self.sid_mm - self.sod_eff_mm, 0.0)

    @property
    def m_eff(self) -> float:
        r"""Effective focal-spot magnification :math:`m_{\rm eff} = OID_{\rm eff}/SOD_{\rm eff}`.

        Section 2.4: this is the *approximation* in the fast focal-blur mode. The blur is
        genuinely depth dependent, and collapsing the object to one representative plane
        is what makes the fast mode fast. The accurate mode supersamples the spot instead.
        """
        if self.sod_eff_mm <= 1e-6:
            return 0.0
        return self.oid_eff_mm / self.sod_eff_mm


@dataclass
class ResponseResult:
    """Detector chain output, with every intermediate the sidecar needs to be honest."""

    raw: NDArray[np.float64]
    """Signal after step 6, before any noise. The noise-free ground truth."""

    noisy: NDArray[np.float64]
    """Signal after steps 7-10."""

    digital: NDArray[np.float64]
    """Final ADC output after step 11, in ADU."""

    n_eff: NDArray[np.float64]
    """Swank-limited effective quanta per pixel."""

    saturated_fraction: float = 0.0
    stages: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def apply_detector_response(
    spectral: SpectralResult,
    detector: Detector,
    source: XRaySource,
    geometry: DetectorGeometryContext,
    *,
    scatter: NDArray[np.float64] | None = None,
    focal_blur: bool = True,
    off_focus: bool = True,
    apply_noise: bool = True,
    apply_mtf_stage: bool = True,
    digitize: bool = True,
    energy_integrating: bool | None = None,
) -> ResponseResult:
    """Run the section 9.1 chain on a spectral-pass result.

    Parameters
    ----------
    energy_integrating
        Overrides ``detector.energy_integrating`` for this render. The Swank-limited
        ``N_eff`` of section 9.2 differs between the two modes, so a render-time
        photon-counting switch must reach the noise model as well as the spectral pass --
        otherwise the image is photon-counting but its noise is not.
    """
    stages: list[str] = []
    signal = np.array(spectral.signal, dtype=np.float64, copy=True)
    quanta = np.array(spectral.detected_quanta, dtype=np.float64, copy=True)
    energy = np.array(spectral.detected_energy, dtype=np.float64, copy=True)
    energy_sq = np.array(spectral.detected_energy_sq, dtype=np.float64, copy=True)

    du, dv = geometry.pitch_mm

    # The quanta / energy / energy^2 moments exist only to feed the Swank-limited noise
    # of section 9.2. When noise is disabled -- interactive preview, or a deliberately
    # noise-free ground-truth render -- blurring them is three quarters of the work in
    # this function for no observable effect.
    moment_buffers = [quanta, energy, energy_sq] if apply_noise else []
    blur_targets = [signal, *moment_buffers]

    # ---- 3. focal spot blur (on intensity, never on Lambda) -------------------
    if focal_blur:
        spot = source.focal_spot
        m_eff = geometry.m_eff
        # Blur width at the detector = spot extent x magnification of the spot.
        sigma_u_mm = spot.width_mm * m_eff / 2.3548
        sigma_v_mm = spot.length_mm * m_eff / 2.3548
        sigma_px = (sigma_u_mm / max(du, 1e-9), sigma_v_mm / max(dv, 1e-9))
        if max(sigma_px) > 0.01:
            for buf in blur_targets:
                buf[...] = gaussian_blur(buf, sigma_px)
            stages.append(
                f"focal_spot_blur(sigma_px={sigma_px[0]:.2f},{sigma_px[1]:.2f}, "
                f"m_eff={m_eff:.3f})"
            )

    # ---- 4. off-focus halo -----------------------------------------------------
    if off_focus and source.off_focus_fraction > 0.0:
        sigma_px = (
            source.off_focus_sigma_mm / max(du, 1e-9),
            source.off_focus_sigma_mm / max(dv, 1e-9),
        )
        k = source.off_focus_fraction
        # Phenomenological (section 2.5): electrons backscattered off the anode land
        # elsewhere on the target and emit a broad, low-amplitude halo. This reduces
        # edge contrast and puts signal outside the collimated field, both of which are
        # real features of clinical radiographs.
        for buf in blur_targets:
            buf += k * gaussian_blur(buf, sigma_px, coarse=True)
        stages.append(f"off_focus(k={k:.3f}, sigma_mm={source.off_focus_sigma_mm:.1f})")

    # ---- 5. anti-scatter grid --------------------------------------------------
    grid = detector.grid
    if grid is not None and grid.enabled:
        t_p = grid.primary_transmission
        cutoff = np.ones_like(signal)
        if (
            geometry.pixel_positions_mm is not None
            and geometry.source_position_mm is not None
            and geometry.detector_center_mm is not None
            and geometry.grid_axis_mm is not None
        ):
            cutoff = grid.cutoff_factor(
                geometry.pixel_positions_mm,
                geometry.source_position_mm,
                geometry.detector_center_mm,
                geometry.grid_axis_mm,
            )
        moire = grid.moire_pattern(signal.shape, geometry.pitch_mm)
        factor = t_p * cutoff * moire
        for buf in (signal, *moment_buffers):
            buf *= factor
        stages.append(
            f"grid(ratio={grid.ratio:.0f}:1, T_p={t_p:.3f}, "
            f"min_cutoff={float(cutoff.min()):.3f})"
        )

    # ---- 6. optional scatter ---------------------------------------------------
    if scatter is not None:
        t_s = grid.scatter_transmission if (grid is not None and grid.enabled) else 1.0
        added = np.asarray(scatter, dtype=np.float64) * t_s
        signal = signal + added
        # Scattered photons carry quanta too, and they are what destroys contrast.
        mean_signal = float(np.mean(signal))
        mean_quanta = float(np.mean(quanta))
        signal_per_quantum = max(mean_signal / max(mean_quanta, 1e-30), 1e-30)
        quanta = quanta + added / signal_per_quantum
        mean_spr = float(added.mean() / max(signal.mean(), 1e-30))
        stages.append(f"scatter(T_s={t_s:.3f}, mean_SPR={mean_spr:.3f})")

    raw = signal.copy()

    # ---- 7. quantum noise ------------------------------------------------------
    n_eff = effective_quanta(
        quanta,
        energy,
        energy_sq,
        energy_integrating=(
            detector.energy_integrating if energy_integrating is None else energy_integrating
        ),
        swank_factor=detector.swank_factor,
    )
    if apply_noise and detector.noise.quantum:
        signal = apply_quantum_noise(signal, n_eff, detector.noise.rng(extra=1))
        stages.append(
            f"quantum_noise(median_N_eff={float(np.median(n_eff)):.1f}, "
            f"A_S={detector.swank_factor:.2f})"
        )

    # ---- 8/9. detector MTF, including the pixel aperture -----------------------
    # Applied AFTER the noise so the noise is correlated, as it is in a real system.
    if apply_mtf_stage and detector.mtf.enabled:
        signal = apply_mtf(signal, detector.mtf, geometry.pitch_mm, detector.fill_factor)
        stages.append(
            f"mtf(f0={detector.mtf.f0_lp_mm:.2f} lp/mm, n={detector.mtf.n:.2f}, "
            f"aperture={detector.fill_factor:.2f}x pitch)"
        )

    # ---- 10. electronic noise (uncorrelated, hence after the MTF) --------------
    if apply_noise and detector.noise.electronic:
        signal = apply_electronic_noise(
            signal, detector.noise.electronic_sigma, detector.noise.rng(extra=2)
        )
        stages.append(f"electronic_noise(sigma={detector.noise.electronic_sigma:.1f})")

    noisy = signal.copy()

    # ---- 11. gain / offset / saturation / ADC ----------------------------------
    digital = signal
    saturated_fraction = 0.0
    if digitize:
        digital = digital * detector.gain + detector.offset
        if detector.saturate:
            n_sat = int(np.count_nonzero(digital > detector.full_well))
            saturated_fraction = n_sat / max(digital.size, 1)
            digital = np.minimum(digital, detector.full_well)
            if saturated_fraction > 0.001:
                logger.warning(
                    "%.2f%% of pixels saturated at full well %.3g; reduce mAs or gain",
                    100 * saturated_fraction, detector.full_well,
                )
        scale = detector.max_adu / max(detector.full_well, 1e-30)
        digital = np.clip(np.floor(digital * scale), 0, detector.max_adu)
        stages.append(
            f"adc(bit_depth={detector.bit_depth}, full_well={detector.full_well:.3g}, "
            f"saturated={saturated_fraction * 100:.3f}%)"
        )

    return ResponseResult(
        raw=raw,
        noisy=noisy,
        digital=digital,
        n_eff=n_eff,
        saturated_fraction=saturated_fraction,
        stages=stages,
        metadata={
            "m_eff": geometry.m_eff,
            "sid_mm": geometry.sid_mm,
            "sod_eff_mm": geometry.sod_eff_mm,
            "median_n_eff": float(np.median(n_eff)),
        },
    )
