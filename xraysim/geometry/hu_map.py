"""Schneider-style HU -> (material, density) mapping (specification section 5.2).

Import produces **two** derived volumes rather than one:

* ``density_volume``  float16 [g/cm^3], from a piecewise-linear HU->rho curve
* ``material_volume`` uint8, index into the scene material table

Known artefact -- deliberate, documented, not an oversight
----------------------------------------------------------
Trilinear interpolation of HU across a lung/bone interface passes through soft-tissue
values, creating a thin soft-tissue shell that does not exist in the patient. The
mitigation required by section 5.2 is to interpolate **density trilinearly** but take
**material by nearest neighbour**. Interpolating a material *index* is meaningless
anyway (halfway between index 3 and index 7 is not a material), so the nearest-neighbour
choice is forced; the point is that the two volumes are sampled by different rules, and
that this is intentional. See ``docs/limitations.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger, log_assumption

__all__ = ["SCHNEIDER_DEFAULT", "HUMap", "HUSegment", "default_hu_map", "hu_maps"]

logger = get_logger(__name__)


@dataclass(frozen=True)
class HUSegment:
    """One piece of the piecewise HU mapping.

    Attributes
    ----------
    hu_min, hu_max
        Half-open HU interval ``[hu_min, hu_max)``.
    material
        Material preset name assigned to voxels in this interval.
    density_min, density_max
        Density [g/cm^3] at ``hu_min`` and ``hu_max``; linearly interpolated between.
        Setting them equal gives a constant-density segment.
    """

    hu_min: float
    hu_max: float
    material: str
    density_min: float
    density_max: float

    def density_at(self, hu: NDArray[np.float64]) -> NDArray[np.float64]:
        """Linear density interpolation within this segment."""
        span = self.hu_max - self.hu_min
        if not np.isfinite(span) or span <= 0:
            return np.full_like(hu, self.density_min, dtype=np.float64)
        t = np.clip((hu - self.hu_min) / span, 0.0, 1.0)
        return self.density_min + t * (self.density_max - self.density_min)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form; infinities become ``null``."""
        return {
            "hu_min": None if not np.isfinite(self.hu_min) else self.hu_min,
            "hu_max": None if not np.isfinite(self.hu_max) else self.hu_max,
            "material": self.material,
            "density_min": self.density_min,
            "density_max": self.density_max,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> HUSegment:
        """Inverse of :meth:`to_dict`."""
        lo = d.get("hu_min")
        hi = d.get("hu_max")
        return cls(
            hu_min=-np.inf if lo is None else float(lo),
            hu_max=np.inf if hi is None else float(hi),
            material=str(d["material"]),
            density_min=float(d["density_min"]),
            density_max=float(d["density_max"]),
        )


@dataclass
class HUMap:
    """An ordered, contiguous set of :class:`HUSegment` covering all of HU space."""

    name: str
    segments: list[HUSegment] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.segments = sorted(self.segments, key=lambda s: s.hu_min)
        for a, b in zip(self.segments, self.segments[1:]):
            if not np.isclose(a.hu_max, b.hu_min):
                raise ValueError(
                    f"HU map {self.name!r} has a gap or overlap between "
                    f"{a.material} (ends {a.hu_max}) and {b.material} (starts {b.hu_min})"
                )

    @property
    def material_names(self) -> list[str]:
        """Distinct material names used, in segment order."""
        seen: list[str] = []
        for s in self.segments:
            if s.material not in seen:
                seen.append(s.material)
        return seen

    def apply(
        self, hu: NDArray[np.floating], material_indices: dict[str, int]
    ) -> tuple[NDArray[np.float16], NDArray[np.uint8]]:
        """Map an HU volume to ``(density_volume, material_volume)``.

        Parameters
        ----------
        hu
            HU volume of any shape (already rescaled by slope/intercept).
        material_indices
            Material name -> index in the scene material table.

        Returns
        -------
        density [g/cm^3] as float16, material index as uint8.
        """
        hu64 = np.asarray(hu, dtype=np.float64)
        density = np.zeros(hu64.shape, dtype=np.float64)
        material = np.zeros(hu64.shape, dtype=np.uint8)

        for seg in self.segments:
            if seg.material not in material_indices:
                raise KeyError(
                    f"HU map {self.name!r} references material {seg.material!r}, which is "
                    "not in the scene material table"
                )
            mask = (hu64 >= seg.hu_min) & (hu64 < seg.hu_max)
            if not mask.any():
                continue
            density[mask] = seg.density_at(hu64[mask])
            material[mask] = material_indices[seg.material]

        # Clamp: float16 saturates around 65504, and negative density is unphysical.
        density = np.clip(density, 0.0, 6.5e4)
        log_assumption(
            logger,
            "HU mapping %r applied: density trilinear, material nearest-neighbour "
            "(section 5.2 interface artefact is expected and documented)",
            self.name,
        )
        return density.astype(np.float16), material

    def hu_from_density(
        self,
        density: NDArray[np.floating],
        hu_floor: float = -1024.0,
        hu_ceiling: float = 3000.0,
    ) -> NDArray[np.float64]:
        """Invert the HU -> density curve.

        A :class:`~xraysim.core.nodes.VolumeNode` stores density, not HU: the Hounsfield
        volume is consumed by :meth:`apply` at import and never kept, because a second
        full-size copy of a chest CT costs hundreds of megabytes. The viewport's colour
        LUT is written in HU, though -- that is the unit a user thinks in -- so the two
        have to be reconciled somewhere, and inverting the curve is far cheaper than
        keeping the HU volume: the caller inverts a few hundred ramp values to build a
        palette texture, not one value per voxel.

        The inverse is exact wherever the curve is strictly increasing. Where a segment is
        *flat* -- the default map assigns every HU below -950 the density of air -- the
        inverse is genuinely ambiguous, and the **highest** HU in the flat run is
        returned. The practical consequence is that a preview cannot distinguish air from
        -1000 HU lung; that is a property of what the scene stores, not of the LUT.

        Parameters
        ----------
        density
            Densities [g/cm^3], any shape.
        hu_floor, hu_ceiling
            Finite stand-ins for the ``-inf`` / ``+inf`` bounds of the open-ended first
            and last segments.

        Returns
        -------
        HU values with the same shape as ``density``.
        """
        knots_hu: list[float] = []
        knots_rho: list[float] = []
        for seg in self.segments:
            lo = hu_floor if not np.isfinite(seg.hu_min) else float(seg.hu_min)
            hi = hu_ceiling if not np.isfinite(seg.hu_max) else float(seg.hu_max)
            knots_hu += [lo, hi]
            knots_rho += [float(seg.density_min), float(seg.density_max)]

        # np.interp needs a non-decreasing x, and here x is *density*: this is the
        # inverse, so the roles are swapped. The curve is monotone by construction for
        # every shipped map; a hand-written map that is not would silently produce
        # nonsense, so monotonicity is imposed rather than assumed.
        rho = np.maximum.accumulate(np.asarray(knots_rho, dtype=np.float64))
        hu = np.asarray(knots_hu, dtype=np.float64)
        return np.interp(np.asarray(density, dtype=np.float64), rho, hu)

    def copy(self) -> HUMap:
        """An independent copy. Segments are frozen, so the list is the only shared state."""
        return HUMap(name=self.name, segments=list(self.segments))

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form, saved with the scene so imports stay reproducible."""
        return {"name": self.name, "segments": [s.to_dict() for s in self.segments]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> HUMap:
        """Inverse of :meth:`to_dict`."""
        return cls(
            name=str(d.get("name", "custom")),
            segments=[HUSegment.from_dict(s) for s in d["segments"]],
        )


# Default breakpoints from specification section 5.2. User-editable and saved with the
# scene. Note the deliberate density discontinuities at segment joins are absent: each
# segment's endpoints line up with its neighbour's, so rho(HU) is continuous.
SCHNEIDER_DEFAULT = HUMap(
    name="schneider_default",
    segments=[
        HUSegment(-np.inf, -950.0, "Air", 0.0012, 0.0012),
        HUSegment(-950.0, -120.0, "ICRU-44 Lung (inflated)", 0.0012, 0.93),
        HUSegment(-120.0, -20.0, "ICRU-44 Adipose", 0.93, 0.98),
        HUSegment(-20.0, 80.0, "ICRU-44 Soft Tissue", 0.98, 1.06),
        HUSegment(80.0, 300.0, "ICRU-44 Spongiosa", 1.06, 1.30),
        HUSegment(300.0, 2000.0, "ICRU-44 Cortical Bone", 1.30, 1.92),
        HUSegment(2000.0, np.inf, "Titanium", 1.92, 4.54),
    ],
)
"""The default Schneider-style map (section 5.2 table)."""


WATER_ONLY = HUMap(
    name="water_only",
    segments=[
        # Single-material map: everything is water at the density implied by
        # rho = 1 + HU/1000. Useful for validation, where a known analytic answer is
        # wanted rather than realistic tissue segmentation.
        HUSegment(-np.inf, -1000.0, "Water", 0.0, 0.0),
        HUSegment(-1000.0, 3000.0, "Water", 0.0, 4.0),
        HUSegment(3000.0, np.inf, "Water", 4.0, 4.0),
    ],
)
"""Single-material water map, for validation tests V2 and V4."""


hu_maps: dict[str, HUMap] = {
    "schneider_default": SCHNEIDER_DEFAULT,
    "water_only": WATER_ONLY,
}
"""Registry of named HU maps, exposed to the API as ``xs.hu_maps``."""


def default_hu_map() -> HUMap:
    """A fresh copy of the Schneider default.

    An import-options default must not hand out the shared module-level map: an HU map is
    editable, and one edited import would silently change the default for every later one.
    """
    return SCHNEIDER_DEFAULT.copy()
