"""Flat-panel detector geometry and configuration (specification sections 7.5 and 9).

The detector defines the ray bundle for the geometry pass and the response model for the
spectral pass. Its local frame is:

* local ``+X`` -> image column axis ``u`` (column 0 at -u)
* local ``+Y`` -> panel *up*; the image row axis runs the other way, so **row 0 is the
  top of the image** and lies at +v (see :meth:`DetectorGeometry.pixel_axes_local`)
* local ``+Z`` -> panel normal (conventionally pointing back toward the source)

Pixel ``(row, col)`` centres are laid out symmetrically about the panel centre, so a
detector with an even pixel count has no pixel exactly on the central axis -- which is
correct, and which is why the centre pixel of a rendered image is not exactly the
principal point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.transform import Transform
from xraysim.detector.grid import AntiScatterGrid
from xraysim.detector.mtf import MTFModel
from xraysim.detector.noise import NoiseModel

__all__ = ["Detector", "DetectorGeometry"]


@dataclass
class DetectorGeometry:
    """Physical panel layout.

    Attributes
    ----------
    size_mm
        Active area ``(width, height)`` in mm.
    pixels
        Pixel counts ``(n_cols, n_rows)``.
    """

    size_mm: tuple[float, float] = (430.0, 430.0)
    pixels: tuple[int, int] = (1024, 1024)

    @property
    def pitch_mm(self) -> tuple[float, float]:
        """Pixel pitch ``(du, dv)`` [mm], derived from size and pixel count."""
        return (self.size_mm[0] / self.pixels[0], self.size_mm[1] / self.pixels[1])

    @property
    def pixel_area_mm2(self) -> float:
        """Area of one pixel [mm^2] -- the ``A_pix`` factor of section 2.1."""
        du, dv = self.pitch_mm
        return du * dv

    @property
    def shape_hw(self) -> tuple[int, int]:
        """Image shape as ``(height, width)`` = ``(n_rows, n_cols)``."""
        return (self.pixels[1], self.pixels[0])

    def pixel_axes_local(
        self, pixels: tuple[int, int] | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Local ``(u, v)`` coordinates [mm] of the pixel centres along each axis.

        ``pixels`` overrides the panel's own count, which is what a reduced-resolution
        preview render needs; the physical size is unchanged, so the pitch grows.

        **Row 0 is the top of the image.** The row index therefore runs along local *-Y*
        while local +Y remains the panel's up direction -- the ordinary image convention,
        where the row axis points down the picture. Building the lattice the other way
        round renders every projection vertically mirrored, which is not obvious on a
        chest but is an outright diagnostic error on a limb, and no downstream stage can
        detect it.
        """
        nx, ny = pixels if pixels is not None else self.pixels
        du = self.size_mm[0] / nx
        dv = self.size_mm[1] / ny
        u = (np.arange(nx, dtype=np.float64) + 0.5 - 0.5 * nx) * du
        v = (0.5 * ny - 0.5 - np.arange(ny, dtype=np.float64)) * dv
        return u, v

    def pixel_centers_local(
        self, pixels: tuple[int, int] | None = None
    ) -> NDArray[np.float64]:
        """``(H, W, 3)`` pixel centres in the detector's local frame [mm]."""
        u, v = self.pixel_axes_local(pixels)
        uu, vv = np.meshgrid(u, v, indexing="xy")
        return np.stack([uu, vv, np.zeros_like(uu)], axis=-1)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return {"size_mm": list(self.size_mm), "pixels": list(self.pixels)}


@dataclass
class Detector:
    """A full detector: geometry, conversion layer, and the section 9 response chain.

    Attributes
    ----------
    scintillator
        Material name of the conversion layer (``"CsI"``, ``"Gd2O2S"``, ...).
    thickness_mm
        Active layer thickness; sets the quantum detection efficiency.
    fill_factor
        Fraction of the pixel that is photosensitive; sets the aperture width in the MTF.
    energy_integrating
        True for a conventional detector (signal weighted by photon energy), False for
        photon counting (section 2.1).
    swank_factor
        Additional conversion-gain fluctuation factor ``A_S`` in ``(0, 1]``
        (section 9.2). 0.85 is typical for CsI.
    full_well
        Saturation level **in the same units as the detector signal**, before the ADC.
        For the default energy-integrating detector the signal is energy-weighted
        (roughly ``detected quanta x mean detected energy in keV``), so the value is
        ~60x larger than a photon count would suggest. A photon-counting detector's
        signal is a plain count and needs a correspondingly smaller full well --
        see :attr:`energy_integrating`.
    bit_depth
        ADC resolution (section 9.1 step 11).
    """

    geometry: DetectorGeometry = field(default_factory=DetectorGeometry)
    scintillator: str = "CsI"
    thickness_mm: float = 0.5
    fill_factor: float = 0.8
    energy_integrating: bool = True
    swank_factor: float = 0.85
    mtf: MTFModel = field(default_factory=MTFModel)
    noise: NoiseModel = field(default_factory=NoiseModel)
    grid: AntiScatterGrid | None = None
    gain: float = 1.0
    offset: float = 0.0
    full_well: float = 1.0e8
    bit_depth: int = 14
    saturate: bool = True

    # ------------------------------------------------------------------ shortcuts
    @property
    def shape_hw(self) -> tuple[int, int]:
        """Image shape ``(H, W)``."""
        return self.geometry.shape_hw

    @property
    def size_mm(self) -> tuple[float, float]:
        """Active area ``(width, height)`` [mm]."""
        return self.geometry.size_mm

    @property
    def pitch_mm(self) -> tuple[float, float]:
        """Pixel pitch ``(du, dv)`` [mm]."""
        return self.geometry.pitch_mm

    @property
    def pixel_area_mm2(self) -> float:
        """Pixel area [mm^2]."""
        return self.geometry.pixel_area_mm2

    @property
    def max_adu(self) -> int:
        """Largest ADC output value."""
        return (1 << self.bit_depth) - 1

    # ------------------------------------------------------------------ geometry
    def pixel_centers_world(self, transform: Transform) -> NDArray[np.float64]:
        """``(H, W, 3)`` world-space pixel centres."""
        local = self.geometry.pixel_centers_local()
        m = transform.matrix()
        return local @ m[:3, :3].T + m[:3, 3]

    def normal_world(self, transform: Transform) -> NDArray[np.float64]:
        """Unit panel normal in world space."""
        n = transform.matrix()[:3, 2]
        return n / max(float(np.linalg.norm(n)), 1e-12)

    def ray_directions(
        self, transform: Transform, source_position: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Unit ray directions and source-to-pixel distances.

        Returns
        -------
        directions, distances
            ``(H, W, 3)`` unit vectors from the focal spot to each pixel centre, and the
            ``(H, W)`` distances ``r`` used by the inverse-square term.
        """
        centers = self.pixel_centers_world(transform)
        delta = centers - np.asarray(source_position, dtype=np.float64)
        dist = np.linalg.norm(delta, axis=-1)
        return delta / np.maximum(dist, 1e-12)[..., None], dist

    def obliquity_cos(
        self, transform: Transform, source_position: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        r"""``cos(gamma)`` per pixel, where gamma is the angle to the panel normal.

        Section 2.1 requires ``cos^3(gamma)``, assembled from three separate physical
        effects; this returns the single cosine and the spectral pass cubes it, with each
        factor commented at the point of use.
        """
        directions, _ = self.ray_directions(transform, source_position)
        n = self.normal_world(transform)
        return np.abs(directions @ n)

    # ------------------------------------------------------------------ (de)serialise
    def to_dict(self) -> dict[str, Any]:
        """Complete parameter record for the scene file and output sidecar."""
        return {
            "geometry": self.geometry.to_dict(),
            "scintillator": self.scintillator,
            "thickness_mm": self.thickness_mm,
            "fill_factor": self.fill_factor,
            "energy_integrating": self.energy_integrating,
            "swank_factor": self.swank_factor,
            "mtf": self.mtf.to_dict(),
            "noise": self.noise.to_dict(),
            "grid": None if self.grid is None else self.grid.to_dict(),
            "gain": self.gain,
            "offset": self.offset,
            "full_well": self.full_well,
            "bit_depth": self.bit_depth,
            "saturate": self.saturate,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Detector:
        """Inverse of :meth:`to_dict`."""
        geo = d.get("geometry", {})
        return cls(
            geometry=DetectorGeometry(
                size_mm=tuple(geo.get("size_mm", (430.0, 430.0))),  # type: ignore[arg-type]
                pixels=tuple(geo.get("pixels", (1024, 1024))),  # type: ignore[arg-type]
            ),
            scintillator=str(d.get("scintillator", "CsI")),
            thickness_mm=float(d.get("thickness_mm", 0.5)),
            fill_factor=float(d.get("fill_factor", 0.8)),
            energy_integrating=bool(d.get("energy_integrating", True)),
            swank_factor=float(d.get("swank_factor", 0.85)),
            mtf=MTFModel.from_dict(d.get("mtf", {})),
            noise=NoiseModel.from_dict(d.get("noise", {})),
            grid=None if d.get("grid") is None else AntiScatterGrid.from_dict(d["grid"]),
            gain=float(d.get("gain", 1.0)),
            offset=float(d.get("offset", 0.0)),
            full_well=float(d.get("full_well", 1.0e8)),
            bit_depth=int(d.get("bit_depth", 14)),
            saturate=bool(d.get("saturate", True)),
        )
