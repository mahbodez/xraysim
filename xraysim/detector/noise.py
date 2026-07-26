r"""Detector noise (specification sections 9.1 and 9.2).

Swank-limited effective quanta
------------------------------
For a polychromatic *energy-integrating* detector the signal variance is not simply
"Poisson on the photon count": each photon contributes a different amount of signal, so
the variance is inflated by the spread of the energy-deposition distribution. The
effective number of quanta per pixel is

.. math::
   N_{\rm eff} = \frac{\left(\sum_E n(E)\,E\right)^2}{\sum_E n(E)\,E^2}

and the relative variance of the signal is :math:`1/N_{\rm eff}`. An additional
user-settable Swank factor :math:`A_S \in (0, 1]` accounts for conversion-gain
fluctuation in the scintillator (0.85 default for CsI).

Sampling strategy (section 9.2): for :math:`N_{\rm eff} > 50` the Poisson distribution is
well approximated by a Gaussian, so sample :math:`S' = \bar S (1 + Z/\sqrt{N_{\rm eff}})`;
below that, sample an actual Poisson variate and rescale. The threshold matters -- a
Gaussian approximation in the very low-count regime produces negative pixel values, which
then survive the log transform as NaNs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["NoiseModel", "apply_electronic_noise", "apply_quantum_noise", "effective_quanta"]

GAUSSIAN_APPROX_THRESHOLD = 50.0
"""Section 9.2: above this many effective quanta, use the Gaussian approximation."""


@dataclass
class NoiseModel:
    """Noise configuration.

    Attributes
    ----------
    quantum
        Enable Poisson / Swank-limited quantum noise.
    electronic
        Enable additive Gaussian electronic noise.
    electronic_sigma
        Standard deviation of the readout noise, **in the same units as the detector
        signal** (see :attr:`~xraysim.detector.detector.Detector.full_well`), added
        *after* the MTF because readout noise is uncorrelated between pixels
        (section 9.1 step 10). The default corresponds to roughly 400 detected quanta
        for an energy-integrating detector -- a realistic flat-panel readout floor.
    seed
        RNG seed. Changing it invalidates post-processing only (section 7.3), which is
        why it is a separate field.
    """

    quantum: bool = True
    electronic: bool = True
    electronic_sigma: float = 2.5e4
    seed: int = 0

    def rng(self, extra: int = 0) -> np.random.Generator:
        """Deterministic generator for this model.

        ``extra`` decorrelates independent noise stages while keeping the whole render
        reproducible from one seed (validation test V12 requires bit-identical output for
        a fixed seed).
        """
        return np.random.default_rng(np.random.SeedSequence([self.seed, extra]))

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return {
            "quantum": self.quantum,
            "electronic": self.electronic,
            "electronic_sigma": self.electronic_sigma,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NoiseModel:
        """Inverse of :meth:`to_dict`."""
        return cls(
            quantum=bool(d.get("quantum", True)),
            electronic=bool(d.get("electronic", True)),
            electronic_sigma=float(d.get("electronic_sigma", 2.5e4)),
            seed=int(d.get("seed", 0)),
        )


def effective_quanta(
    detected_quanta: NDArray[np.float64],
    detected_energy: NDArray[np.float64],
    detected_energy_sq: NDArray[np.float64],
    *,
    energy_integrating: bool = True,
    swank_factor: float = 0.85,
) -> NDArray[np.float64]:
    r"""Swank-limited effective quanta per pixel.

    Parameters
    ----------
    detected_quanta
        :math:`\sum_E n(E)` -- absorbed photon count per pixel.
    detected_energy
        :math:`\sum_E n(E) E`.
    detected_energy_sq
        :math:`\sum_E n(E) E^2`.
    energy_integrating
        For a photon-counting detector every photon contributes equally, so
        :math:`N_{\rm eff}` reduces to the plain photon count.
    swank_factor
        Multiplicative conversion-gain factor :math:`A_S`.

    Returns
    -------
    ``N_eff`` per pixel, always finite and non-negative.
    """
    if energy_integrating:
        denom = np.maximum(detected_energy_sq, 1e-30)
        n_eff = np.square(detected_energy) / denom
    else:
        n_eff = np.asarray(detected_quanta, dtype=np.float64)
    return np.maximum(n_eff * swank_factor, 0.0)


def apply_quantum_noise(
    mean_signal: NDArray[np.float64],
    n_eff: NDArray[np.float64],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    r"""Add Swank-limited quantum noise to a mean signal image.

    The signal is scaled, not replaced: the pixel keeps its mean value ``S`` and acquires
    relative variance :math:`1/N_{\rm eff}`.
    """
    out = np.array(mean_signal, dtype=np.float64, copy=True)
    hi = n_eff > GAUSSIAN_APPROX_THRESHOLD
    lo = ~hi & (n_eff > 0.0)

    if np.any(hi):
        z = rng.standard_normal(int(np.count_nonzero(hi)))
        out[hi] = mean_signal[hi] * (1.0 + z / np.sqrt(n_eff[hi]))

    if np.any(lo):
        # Low count: sample an actual Poisson variate in quanta and rescale to signal.
        counts = rng.poisson(n_eff[lo]).astype(np.float64)
        scale = mean_signal[lo] / np.maximum(n_eff[lo], 1e-30)
        out[lo] = counts * scale

    # A Gaussian tail can push a pixel below zero where N_eff is marginal; clamp, since
    # negative detected signal is unphysical and poisons the later log transform.
    return np.maximum(out, 0.0)


def apply_electronic_noise(
    image: NDArray[np.float64], sigma: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Add uncorrelated Gaussian readout noise (section 9.1 step 10)."""
    if sigma <= 0.0:
        return image
    return image + rng.standard_normal(image.shape) * sigma
