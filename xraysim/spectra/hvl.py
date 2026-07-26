"""Half-value layer and beam quality metrics (specification section 4.2).

These are the numbers a medical physicist uses to check the tool, so they must be
computed the way a physicist measures them.

The critical detail: **HVL is defined on air kerma, not on photon count.** The half-value
layer is the absorber thickness that halves the *air kerma* of the beam, so the spectrum
must be weighted by :math:`E\\,(\\mu_{en}/\\rho)_{\\rm air}(E)` before the reduction is
evaluated. Halving photon number instead gives an answer several percent adrift, in a way
that looks entirely plausible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from xraysim.core.units import mass_thickness
from xraysim.materials.material import Material
from xraysim.materials.presets import get_preset
from xraysim.materials.xcom import mu_en_over_rho_compound, mu_over_rho_compound
from xraysim.spectra.tube import Spectrum

__all__ = [
    "BeamQuality",
    "air_kerma_weights",
    "beam_quality",
    "half_value_layer",
    "relative_air_kerma",
]

# Conversion from (keV/mm^2) * (cm^2/g) to uGy:
#   1 keV = 1.602176634e-16 J; per mm^2 -> per cm^2 is x100; per g -> per kg is x1000
#   1 Gy = 1 J/kg, 1 uGy = 1e-6 Gy
KEV_PER_MM2_TIMES_CM2_PER_G_TO_UGY = 1.602_176_634e-16 * 100.0 * 1000.0 * 1e6


def air_kerma_weights(energies_kev: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Per-photon air kerma weight :math:`E\,(\mu_{en}/\rho)_{\rm air}(E)`.

    Multiplying a fluence spectrum by this and summing gives air kerma up to the unit
    conversion in :func:`air_kerma_ugy`.
    """
    air = get_preset("Air")
    return energies_kev * mu_en_over_rho_compound(air.composition, energies_kev)


def air_kerma_ugy(spectrum: Spectrum) -> float:
    """Air kerma [uGy] of a spectrum whose fluence is in photons/mm^2."""
    weights = air_kerma_weights(spectrum.energies_kev)
    return float((spectrum.fluence * weights).sum() * KEV_PER_MM2_TIMES_CM2_PER_G_TO_UGY)


def relative_air_kerma(
    spectrum: Spectrum, absorber: Material, thickness_mm: float
) -> float:
    """Air kerma after ``thickness_mm`` of ``absorber``, relative to the unattenuated beam."""
    mu_rho = mu_over_rho_compound(absorber.composition, spectrum.energies_kev)
    transmission = np.exp(-mu_rho * mass_thickness(absorber.density, thickness_mm))
    weights = air_kerma_weights(spectrum.energies_kev)
    k0 = float((spectrum.fluence * weights).sum())
    if k0 <= 0.0:
        return 0.0
    return float((spectrum.fluence * transmission * weights).sum() / k0)


def half_value_layer(
    spectrum: Spectrum,
    absorber: Material | str = "Aluminium",
    *,
    order: int = 1,
    max_thickness_mm: float = 200.0,
    tol_mm: float = 1e-6,
) -> float:
    """Half-value layer [mm] of ``absorber``.

    Parameters
    ----------
    order
        1 for HVL1 (kerma reduced to 1/2), 2 for HVL2 (the *additional* thickness that
        takes it from 1/2 to 1/4). HVL2 is reported as the increment, matching the
        convention used by dosimetry references and by SpekPy.

    Notes
    -----
    Solved by bisection on absorber thickness. The transmission curve is strictly
    monotone decreasing in thickness, so bisection is unconditionally convergent; the
    beam hardens as it goes, which is exactly why HVL2 > HVL1 and why the homogeneity
    coefficient is below 1.
    """
    mat = absorber if isinstance(absorber, Material) else get_preset(absorber)
    target = 0.5 ** order

    def f(t: float) -> float:
        return relative_air_kerma(spectrum, mat, t) - target

    lo, hi = 0.0, 1.0
    while f(hi) > 0.0:
        hi *= 2.0
        if hi > max_thickness_mm:
            raise ValueError(
                f"HVL{order} exceeds {max_thickness_mm} mm of {mat.name}; "
                "spectrum may be empty or absurdly hard"
            )
    while hi - lo > tol_mm:
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    total = 0.5 * (lo + hi)
    if order == 1:
        return total
    # HVL2 is conventionally the increment beyond HVL1.
    return total - half_value_layer(spectrum, mat, order=1, tol_mm=tol_mm)


@dataclass(frozen=True)
class BeamQuality:
    """Beam-quality summary shown in the UI and written to the sidecar."""

    hvl1_mm_al: float
    hvl2_mm_al: float
    homogeneity_coefficient: float
    mean_energy_kev: float
    effective_energy_kev: float
    air_kerma_ugy: float
    total_fluence_per_mm2: float

    def to_dict(self) -> dict[str, float]:
        """JSON-friendly form."""
        return {
            "hvl1_mm_al": self.hvl1_mm_al,
            "hvl2_mm_al": self.hvl2_mm_al,
            "homogeneity_coefficient": self.homogeneity_coefficient,
            "mean_energy_kev": self.mean_energy_kev,
            "effective_energy_kev": self.effective_energy_kev,
            "air_kerma_ugy": self.air_kerma_ugy,
            "total_fluence_per_mm2": self.total_fluence_per_mm2,
        }


def beam_quality(spectrum: Spectrum) -> BeamQuality:
    """Compute the full beam-quality report for a (filtered) spectrum.

    The homogeneity coefficient ``HVL1/HVL2`` is 1 for a monochromatic beam and falls
    below 1 as the spectrum broadens; clinical diagnostic beams sit around 0.6-0.8.
    """
    h1 = half_value_layer(spectrum, "Aluminium", order=1)
    h2 = half_value_layer(spectrum, "Aluminium", order=2)
    return BeamQuality(
        hvl1_mm_al=h1,
        hvl2_mm_al=h2,
        homogeneity_coefficient=h1 / h2 if h2 > 0 else float("nan"),
        mean_energy_kev=spectrum.mean_energy_kev,
        effective_energy_kev=spectrum.effective_energy_kev,
        air_kerma_ugy=air_kerma_ugy(spectrum),
        total_fluence_per_mm2=spectrum.total_fluence,
    )
