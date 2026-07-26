r"""Detector modulation transfer function (specification section 9.3).

.. math::
   \mathrm{MTF}_{\rm total}(f) &= \mathrm{MTF}_{\rm scint}(f)\cdot|\mathrm{sinc}(\pi a f)| \\
   \mathrm{MTF}_{\rm scint}(f) &= \frac{1}{1 + (f/f_0)^n}

Defaults (section 9.3): CsI 500 um -> ``f0 = 1.8 lp/mm, n = 2.4``; Gd2O2S 200 um ->
``f0 = 2.6, n = 2.0``. ``a`` is the pixel aperture, by default pitch x fill factor.

Two implementation details that are easy to get wrong:

* The MTF is applied **after** quantum noise (section 9.1 step 8). Scintillator light
  spread blurs the noise as well as the signal, which is why real radiographs have
  *correlated* noise. Blurring first and adding white noise afterwards gives a visibly
  wrong, too-grainy texture.
* The transform is done with ``rfft`` on a **symmetrically padded** array. Without
  padding, the periodic assumption of the FFT wraps bright anatomy at one edge of the
  image into the opposite edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["SCINTILLATOR_MTF_PRESETS", "MTFModel", "apply_mtf", "gaussian_blur"]

# name -> (f0 [lp/mm], n)
SCINTILLATOR_MTF_PRESETS: dict[str, tuple[float, float]] = {
    "CsI_500um": (1.8, 2.4),
    "Gd2O2S_200um": (2.6, 2.0),
    "ideal": (1e6, 2.0),
}


@dataclass
class MTFModel:
    """Scintillator + aperture MTF.

    Attributes
    ----------
    f0_lp_mm, n
        Lorentzian-like scintillator MTF parameters.
    aperture_mm
        Pixel aperture ``a``. ``None`` means "pitch x fill factor", resolved at apply time.
    measured_csv
        Optional path to a measured MTF curve (two columns: ``f [lp/mm], MTF``). When
        set it replaces the parametric scintillator term entirely; the aperture sinc is
        *not* re-applied, because a measured presampled MTF already contains it.
    enabled
        Master switch, so the interactive preview can skip it.
    """

    f0_lp_mm: float = 1.8
    n: float = 2.4
    aperture_mm: float | None = None
    measured_csv: str | None = None
    enabled: bool = True
    _measured: tuple[NDArray[np.float64], NDArray[np.float64]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @classmethod
    def from_preset(cls, name: str) -> MTFModel:
        """Build from a named scintillator preset."""
        if name not in SCINTILLATOR_MTF_PRESETS:
            raise KeyError(
                f"unknown MTF preset {name!r}. Available: {', '.join(SCINTILLATOR_MTF_PRESETS)}"
            )
        f0, n = SCINTILLATOR_MTF_PRESETS[name]
        return cls(f0_lp_mm=f0, n=n)

    def _load_measured(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Load and cache the measured MTF curve."""
        if self._measured is None:
            assert self.measured_csv is not None
            data = np.loadtxt(Path(self.measured_csv), delimiter=",", skiprows=0, ndmin=2)
            if data.shape[1] < 2:
                raise ValueError(f"{self.measured_csv}: expected two columns (f, MTF)")
            self._measured = (data[:, 0].astype(np.float64), data[:, 1].astype(np.float64))
        return self._measured

    def scintillator_mtf(self, f_lp_mm: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        """``1 / (1 + (f/f0)^n)``, or the measured curve if one is configured."""
        f = np.abs(np.asarray(f_lp_mm, dtype=np.float64))
        if self.measured_csv:
            fm, mm = self._load_measured()
            return np.interp(f, fm, mm, left=float(mm[0]), right=0.0)
        return 1.0 / (1.0 + (f / max(self.f0_lp_mm, 1e-9)) ** self.n)

    def aperture_mtf(
        self, f_lp_mm: NDArray[np.floating[Any]], aperture_mm: float
    ) -> NDArray[np.float64]:
        r"""``|sinc(pi a f)|`` -- the finite pixel aperture (section 9.3, step 9).

        ``numpy.sinc`` is the normalised sinc ``sin(pi x)/(pi x)``, so the argument is
        ``a f`` and not ``pi a f``.
        """
        return np.abs(np.sinc(aperture_mm * np.asarray(f_lp_mm, dtype=np.float64)))

    def total_mtf(
        self, f_lp_mm: NDArray[np.floating[Any]], pitch_mm: float, fill_factor: float
    ) -> NDArray[np.float64]:
        """Full MTF including the aperture term."""
        scint = self.scintillator_mtf(f_lp_mm)
        if self.measured_csv:
            # A measured presampled MTF already includes the aperture.
            return scint
        a = self.aperture_mm if self.aperture_mm is not None else pitch_mm * fill_factor
        return scint * self.aperture_mtf(f_lp_mm, a)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return {
            "f0_lp_mm": self.f0_lp_mm,
            "n": self.n,
            "aperture_mm": self.aperture_mm,
            "measured_csv": self.measured_csv,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MTFModel:
        """Inverse of :meth:`to_dict`."""
        return cls(
            f0_lp_mm=float(d.get("f0_lp_mm", 1.8)),
            n=float(d.get("n", 2.4)),
            aperture_mm=None if d.get("aperture_mm") is None else float(d["aperture_mm"]),
            measured_csv=d.get("measured_csv"),
            enabled=bool(d.get("enabled", True)),
        )


def _pad_symmetric(image: NDArray[np.float64], pad: int) -> NDArray[np.float64]:
    """Symmetric (mirror) padding, to keep FFT wrap-around out of the image."""
    return np.pad(image, ((pad, pad), (pad, pad)), mode="symmetric")


def apply_mtf(
    image: NDArray[np.float64],
    mtf: MTFModel,
    pitch_mm: tuple[float, float],
    fill_factor: float = 0.8,
) -> NDArray[np.float64]:
    """Filter ``image`` by the detector MTF.

    Parameters
    ----------
    image
        ``(H, W)`` intensity image, already carrying quantum noise (section 9.1).
    pitch_mm
        ``(du, dv)`` pixel pitch, allowing anisotropic pixels.

    Notes
    -----
    The MTF is separable in the two axes here, which is exact for the aperture term and a
    standard approximation for the scintillator term.
    """
    if not mtf.enabled:
        return image
    h, w = image.shape
    # The scintillator MTF and the pixel aperture are both narrow kernels, so a modest
    # fixed pad suffices; scaling the pad with image size only inflates the transform.
    pad = min(max(8, int(0.05 * max(h, w))), 64)
    padded = _pad_symmetric(image, pad).astype(np.float32, copy=False)
    ph, pw = padded.shape

    du, dv = pitch_mm
    # Spatial frequency axes in lp/mm (cycles per mm).
    fx = np.fft.rfftfreq(pw, d=du).astype(np.float32)
    fy = np.fft.fftfreq(ph, d=dv).astype(np.float32)

    mtf_x = mtf.total_mtf(fx, du, fill_factor)
    mtf_y = mtf.total_mtf(np.abs(fy), dv, fill_factor)

    spec = np.fft.rfft2(padded)
    spec *= mtf_y[:, None] * mtf_x[None, :]
    out = np.fft.irfft2(spec, s=(ph, pw))
    return out[pad : pad + h, pad : pad + w]


COARSE_BLUR_SIGMA_PX = 8.0
"""Above this width a blur is evaluated on a decimated grid (see :func:`gaussian_blur`)."""


def gaussian_blur(
    image: NDArray[np.float64],
    sigma_px: tuple[float, float] | float,
    *,
    coarse: bool = False,
) -> NDArray[np.float64]:
    """FFT Gaussian blur with symmetric padding.

    Used for focal-spot and off-focus blurring (sections 2.4 and 2.5), both of which act
    on intensity. Padding matters most here: the off-focus kernel is deliberately very
    wide, so wrap-around would smear the whole field.

    Parameters
    ----------
    coarse
        Evaluate a very wide blur on a decimated grid and interpolate back. The off-focus
        halo has ``sigma ~ 10-30 mm`` at the detector -- roughly 100 pixels -- so it
        contains no detail above the decimated Nyquist frequency by construction, and
        transforming the full-resolution array only to throw the high frequencies away is
        pure waste. Never use this for the focal spot or the MTF, which are the terms that
        actually set the resolution.
    """
    sx, sy = (sigma_px, sigma_px) if isinstance(sigma_px, (int, float)) else sigma_px
    if sx <= 0 and sy <= 0:
        return image

    h, w = image.shape
    if coarse and min(sx, sy) > COARSE_BLUR_SIGMA_PX:
        step = max(1, int(min(sx, sy) / COARSE_BLUR_SIGMA_PX))
        if step > 1:
            small = image[::step, ::step]
            blurred = gaussian_blur(small, (sx / step, sy / step))
            yi = np.minimum((np.arange(h) // step), blurred.shape[0] - 1)
            xi = np.minimum((np.arange(w) // step), blurred.shape[1] - 1)
            return blurred[np.ix_(yi, xi)]

    pad = max(8, int(np.ceil(3.0 * max(sx, sy))))
    pad = min(pad, 4 * max(h, w))
    padded = _pad_symmetric(image, pad).astype(np.float32, copy=False)
    ph, pw = padded.shape

    fx = np.fft.rfftfreq(pw).astype(np.float32)
    fy = np.fft.fftfreq(ph).astype(np.float32)
    # Fourier transform of a Gaussian is a Gaussian: exp(-2 pi^2 sigma^2 f^2)
    gx = np.exp(-2.0 * (np.pi * sx * fx) ** 2)
    gy = np.exp(-2.0 * (np.pi * sy * fy) ** 2)

    spec = np.fft.rfft2(padded)
    spec *= gy[:, None] * gx[None, :]
    out = np.fft.irfft2(spec, s=(ph, pw))
    return np.asarray(out[pad : pad + h, pad : pad + w], dtype=np.float64)
