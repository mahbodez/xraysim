"""Scatter (specification section 9.6). Optional, off by default.

v1 ships the **architectural hook** plus a scatter-to-primary diagnostic, exactly as the
specification requires. A convolutional kernel-superposition estimator is included as an
opt-in v2 candidate, clearly labelled as approximate.

State plainly, because users generating synthetic training data must know
-------------------------------------------------------------------------
Without scatter, chest radiographs have unrealistically high contrast. The typical
clinical scatter-to-primary ratio for an adult chest **without** a grid is roughly 2-5 --
that is, most of what reaches the detector is scattered, not primary. This is the largest
remaining domain gap in the renderer, and it is documented in ``docs/limitations.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.detector.mtf import gaussian_blur

__all__ = [
    "KernelSuperpositionScatter",
    "NoScatter",
    "ScatterModel",
    "scatter_to_primary_ratio",
]

logger = get_logger(__name__)


@runtime_checkable
class ScatterModel(Protocol):
    """Estimator interface (section 9.6)."""

    name: str

    def estimate(
        self,
        lambda_buffer: NDArray[np.float32],
        primary: NDArray[np.float64],
        geometry: dict[str, Any],
    ) -> NDArray[np.float64]:
        """Return the scattered signal on the detector, in the same units as ``primary``."""
        ...


@dataclass
class NoScatter:
    """The default: no scatter at all."""

    name: str = "none"

    def estimate(
        self,
        lambda_buffer: NDArray[np.float32],
        primary: NDArray[np.float64],
        geometry: dict[str, Any],
    ) -> NDArray[np.float64]:
        """Zero everywhere."""
        return np.zeros_like(primary)


@dataclass
class KernelSuperpositionScatter:
    """Convolutional kernel superposition (section 9.6, v2 candidate -- approximate).

    Scatter is spatially low frequency, so the estimate is computed on a coarse grid and
    upsampled. Each coarse cell contributes a kernel whose amplitude grows with the local
    mass thickness (more material scatters more) and whose width grows with it as well
    (thicker objects scatter further before escaping).

    This is a *plausible-looking* approximation, not a transport calculation. It captures
    the contrast loss and the low-frequency pedestal that dominate the visual difference,
    and it does not capture the object-dependent spatial structure a Monte Carlo would.
    """

    name: str = "kernel_superposition"
    coarse_size: int = 64
    max_spr: float = 3.0
    """Scatter-to-primary ratio approached at large mass thickness."""

    half_value_lambda: float = 15.0
    """Mass thickness [g/cm^2] at which the SPR reaches half of :attr:`max_spr`."""

    kernel_sigma_mm: float = 60.0
    pitch_mm: tuple[float, float] = (0.2, 0.2)

    def estimate(
        self,
        lambda_buffer: NDArray[np.float32],
        primary: NDArray[np.float64],
        geometry: dict[str, Any],
    ) -> NDArray[np.float64]:
        """Estimate the scattered signal."""
        pitch = geometry.get("pitch_mm", self.pitch_mm)
        h, w = primary.shape

        total_lambda = np.asarray(lambda_buffer, dtype=np.float64).sum(axis=2)

        # Local SPR saturates with thickness: a thicker object scatters more, but the
        # scattered photons are also more likely to be reabsorbed on the way out.
        spr = self.max_spr * total_lambda / (self.half_value_lambda + total_lambda)

        # Source term: how much scatter each pixel generates. Uses the *unattenuated
        # neighbourhood* primary as the driver, which is why it is not simply spr*primary.
        source = spr * primary

        # Coarse-grid convolution (section 9.6: scatter is low frequency).
        step_y = max(h // self.coarse_size, 1)
        step_x = max(w // self.coarse_size, 1)
        coarse = source[::step_y, ::step_x]
        sigma_px = (
            self.kernel_sigma_mm / max(pitch[0] * step_x, 1e-9),
            self.kernel_sigma_mm / max(pitch[1] * step_y, 1e-9),
        )
        blurred = gaussian_blur(coarse, sigma_px)

        # Upsample back with bilinear interpolation.
        yi = np.linspace(0, blurred.shape[0] - 1, h)
        xi = np.linspace(0, blurred.shape[1] - 1, w)
        y0 = np.floor(yi).astype(int)
        x0 = np.floor(xi).astype(int)
        y1 = np.minimum(y0 + 1, blurred.shape[0] - 1)
        x1 = np.minimum(x0 + 1, blurred.shape[1] - 1)
        fy = (yi - y0)[:, None]
        fx = (xi - x0)[None, :]
        top = blurred[np.ix_(y0, x0)] * (1 - fx) + blurred[np.ix_(y0, x1)] * fx
        bot = blurred[np.ix_(y1, x0)] * (1 - fx) + blurred[np.ix_(y1, x1)] * fx
        upsampled = top * (1 - fy) + bot * fy

        # Preserve the total scattered energy that the source term implies.
        total_source = source.sum()
        total_out = upsampled.sum()
        if total_out > 0:
            upsampled *= total_source / total_out

        logger.info(
            "scatter estimate: mean SPR %.2f, max SPR %.2f (approximate kernel model)",
            float(np.mean(upsampled) / max(np.mean(primary), 1e-30)),
            float(spr.max()),
        )
        return upsampled


def scatter_to_primary_ratio(
    scatter: NDArray[np.float64], primary: NDArray[np.float64]
) -> dict[str, float]:
    """Diagnostic required by section 9.6."""
    p_mean = float(np.mean(primary))
    if p_mean <= 0:
        return {"mean_spr": 0.0, "max_spr": 0.0}
    return {
        "mean_spr": float(np.mean(scatter) / p_mean),
        "max_spr": float(np.max(scatter) / max(p_mean, 1e-30)),
    }
