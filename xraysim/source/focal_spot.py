"""Focal spot models (specification section 2.4).

Real focal spots are not uniform squares. Electron optics concentrate current toward the
edges of the spot along the cathode-anode axis, giving the classic **bimodal
("double-banana") distribution**; across that axis the profile is closer to a single
Gaussian. This matters because the focal spot is convolved into every image: a square
kernel produces subtly wrong edge profiles, and a single Gaussian underestimates the
low-level wings.

Two blur modes are provided, per section 2.4:

**Fast** (default, interactive)
    Convolve the Pass-B *intensity* image with the spot distribution scaled by an
    effective magnification. Approximate, because the blur is depth dependent and this
    uses a single representative depth.

**Accurate** (batch/offline)
    Supersample the spot with N stratified source positions and average the resulting
    images. Costs N x Pass A, and is exact up to the sampling.

Both operate on intensity, never on mass thickness -- ``exp`` does not commute with
convolution (section 0.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["FOCAL_SPOT_PRESETS", "FocalSpot", "focal_spot_preset"]


@dataclass(frozen=True)
class FocalSpot:
    """Focal spot size and shape.

    Attributes
    ----------
    nominal_size_mm
        IEC nominal focal spot size (0.6, 1.2, ...). Used for labelling; the actual
        extent comes from ``width_mm``/``length_mm``.
    width_mm
        Physical extent across the cathode-anode axis.
    length_mm
        Physical extent along the cathode-anode axis (the axis that shows the bimodal
        structure and the heel effect).
    bimodal
        Use the double-Gaussian profile along the length axis.
    bimodal_separation
        Distance between the two lobes as a fraction of ``length_mm``.
    lobe_sigma_frac
        Width of each lobe as a fraction of ``length_mm``.
    angle_rad
        Rotation of the spot's length axis in the detector plane.
    """

    nominal_size_mm: float = 0.6
    width_mm: float = 0.6
    length_mm: float = 0.6
    bimodal: bool = True
    bimodal_separation: float = 0.55
    lobe_sigma_frac: float = 0.16
    angle_rad: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)

    def profile(self, n: int = 65, extent_scale: float = 1.6) -> tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
    ]:
        """Sample the 2-D spot intensity distribution.

        Returns
        -------
        u_mm, v_mm, weights
            Coordinate axes [mm] (``u`` across, ``v`` along the cathode-anode axis) and a
            normalised ``(n, n)`` weight image summing to 1.
        """
        half_u = 0.5 * self.width_mm * extent_scale
        half_v = 0.5 * self.length_mm * extent_scale
        u = np.linspace(-half_u, half_u, n)
        v = np.linspace(-half_v, half_v, n)
        uu, vv = np.meshgrid(u, v, indexing="xy")

        # Across the cathode-anode axis: single Gaussian whose FWHM matches width_mm.
        sigma_u = self.width_mm / 2.3548
        across = np.exp(-0.5 * (uu / max(sigma_u, 1e-9)) ** 2)

        if self.bimodal:
            sep = 0.5 * self.bimodal_separation * self.length_mm
            sigma_v = max(self.lobe_sigma_frac * self.length_mm, 1e-9)
            along = np.exp(-0.5 * ((vv - sep) / sigma_v) ** 2) + np.exp(
                -0.5 * ((vv + sep) / sigma_v) ** 2
            )
        else:
            sigma_v = self.length_mm / 2.3548
            along = np.exp(-0.5 * (vv / max(sigma_v, 1e-9)) ** 2)

        w = across * along
        if self.angle_rad != 0.0:
            w = _rotate_bilinear(w, self.angle_rad)
        total = w.sum()
        if total > 0:
            w = w / total
        return u, v, w

    def samples(self, n_samples: int, rng: np.random.Generator) -> NDArray[np.float64]:
        """Stratified source offsets [mm] for the accurate (supersampled) mode.

        Draws ``n_samples`` positions distributed according to the spot profile, using
        stratified sampling of the CDF so that even 4 samples cover the spot evenly
        rather than clumping. Returns ``(n_samples, 2)`` offsets in the ``(u, v)`` plane.
        """
        u, v, w = self.profile(n=65)
        flat = w.ravel()
        cdf = np.cumsum(flat)
        cdf /= cdf[-1]
        # Stratified uniforms: one per equal-probability stratum, jittered inside it.
        strata = (np.arange(n_samples) + rng.random(n_samples)) / n_samples
        idx = np.searchsorted(cdf, strata)
        idx = np.clip(idx, 0, flat.size - 1)
        iv, iu = np.unravel_index(idx, w.shape)
        du = (u[1] - u[0]) if u.size > 1 else 0.0
        dv = (v[1] - v[0]) if v.size > 1 else 0.0
        # Jitter within the cell so samples are not stuck on the profile grid.
        offs = np.stack(
            [
                u[iu] + (rng.random(n_samples) - 0.5) * du,
                v[iv] + (rng.random(n_samples) - 0.5) * dv,
            ],
            axis=1,
        )
        return offs

    def effective_size_mm(self) -> float:
        """Equivalent Gaussian FWHM [mm], for reporting and for MTF estimates."""
        return float(np.hypot(self.width_mm, self.length_mm) / np.sqrt(2.0))

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return {
            "nominal_size_mm": self.nominal_size_mm,
            "width_mm": self.width_mm,
            "length_mm": self.length_mm,
            "bimodal": self.bimodal,
            "bimodal_separation": self.bimodal_separation,
            "lobe_sigma_frac": self.lobe_sigma_frac,
            "angle_deg": float(np.degrees(self.angle_rad)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FocalSpot:
        """Inverse of :meth:`to_dict`."""
        return cls(
            nominal_size_mm=float(d.get("nominal_size_mm", 0.6)),
            width_mm=float(d.get("width_mm", 0.6)),
            length_mm=float(d.get("length_mm", 0.6)),
            bimodal=bool(d.get("bimodal", True)),
            bimodal_separation=float(d.get("bimodal_separation", 0.55)),
            lobe_sigma_frac=float(d.get("lobe_sigma_frac", 0.16)),
            angle_rad=float(np.radians(d.get("angle_deg", 0.0))),
        )


def _rotate_bilinear(img: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    """Rotate a square image about its centre with bilinear sampling (no SciPy needed)."""
    n = img.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    ca, sa = np.cos(-angle_rad), np.sin(-angle_rad)
    xs = ca * (xx - c) - sa * (yy - c) + c
    ys = sa * (xx - c) + ca * (yy - c) + c
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx = xs - x0
    fy = ys - y0
    out = np.zeros_like(img)
    for dy in (0, 1):
        for dx in (0, 1):
            xi = np.clip(x0 + dx, 0, n - 1)
            yi = np.clip(y0 + dy, 0, n - 1)
            wgt = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            inside = (xs >= 0) & (xs <= n - 1) & (ys >= 0) & (ys <= n - 1)
            out += np.where(inside, img[yi, xi] * wgt, 0.0)
    return out


# IEC nominal focal spot presets. The IEC 60336 nominal value is a label, not a
# measurement: a "0.6" spot may legally measure up to 0.9 mm. The physical extents here
# are typical measured values for the nominal size.
FOCAL_SPOT_PRESETS: dict[str, FocalSpot] = {
    "fine_0.6": FocalSpot(nominal_size_mm=0.6, width_mm=0.6, length_mm=0.9, bimodal=True),
    "broad_1.2": FocalSpot(nominal_size_mm=1.2, width_mm=1.2, length_mm=1.7, bimodal=True),
    "micro_0.3": FocalSpot(nominal_size_mm=0.3, width_mm=0.3, length_mm=0.45, bimodal=True),
    "point": FocalSpot(nominal_size_mm=0.0, width_mm=1e-4, length_mm=1e-4, bimodal=False),
}


def focal_spot_preset(name: str) -> FocalSpot:
    """Look up a focal spot preset by name."""
    if name not in FOCAL_SPOT_PRESETS:
        raise KeyError(
            f"unknown focal spot {name!r}. Available: {', '.join(FOCAL_SPOT_PRESETS)}"
        )
    return FOCAL_SPOT_PRESETS[name]
