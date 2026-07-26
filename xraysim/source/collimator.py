"""Beam collimation (specification section 8).

Collimation must be modelled because it defines the field edge, and because off-focus
radiation *outside* the collimated field is a real and visible feature of clinical
radiographs (section 2.5). Without a collimator there is no field edge for the off-focus
halo to spill past, and the effect becomes invisible.

The field is a rectangle specified either at the detector plane (mm) or as a pair of
half-angles (degrees in the UI, radians internally).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["Collimator"]


@dataclass(frozen=True)
class Collimator:
    """A rectangular collimated field.

    Attributes
    ----------
    width_mm, height_mm
        Field size **at the reference distance** ``reference_distance_mm``. Set both to
        ``inf`` for an open beam.
    reference_distance_mm
        Distance from the focal spot at which the field size is specified (normally SID).
    penumbra_mm
        Soft edge width at the reference distance, from the finite focal spot seen past
        the collimator blades. A hard-edged field is an idealisation that produces
        aliased, obviously synthetic borders.
    offset_mm
        In-plane shift of the field centre, for asymmetric collimation.
    """

    width_mm: float = float("inf")
    height_mm: float = float("inf")
    reference_distance_mm: float = 1000.0
    penumbra_mm: float = 2.0
    offset_mm: tuple[float, float] = (0.0, 0.0)

    @property
    def is_open(self) -> bool:
        """True when the collimator does not restrict the beam."""
        return not np.isfinite(self.width_mm) and not np.isfinite(self.height_mm)

    def half_angles_rad(self) -> tuple[float, float]:
        """Half-angles of the field as ``(x, y)`` [rad]."""
        if self.is_open:
            return (np.pi / 2, np.pi / 2)
        return (
            float(np.arctan(0.5 * self.width_mm / self.reference_distance_mm)),
            float(np.arctan(0.5 * self.height_mm / self.reference_distance_mm)),
        )

    def transmission(
        self, u_mm: NDArray[np.float64], v_mm: NDArray[np.float64], distance_mm: float
    ) -> NDArray[np.float64]:
        """Fraction of the beam passing the collimator at in-plane coordinates.

        Parameters
        ----------
        u_mm, v_mm
            In-plane coordinates at ``distance_mm`` from the focal spot, measured from
            the central axis.
        distance_mm
            Distance from the focal spot to the plane being evaluated.

        Returns
        -------
        Values in ``[0, 1]``: 1 inside the field, 0 outside, with a linear penumbra ramp
        across the edge.
        """
        if self.is_open:
            return np.ones(np.broadcast(u_mm, v_mm).shape, dtype=np.float64)

        scale = distance_mm / self.reference_distance_mm
        half_w = 0.5 * self.width_mm * scale
        half_h = 0.5 * self.height_mm * scale
        pen = max(self.penumbra_mm * scale, 1e-6)
        cu, cv = self.offset_mm[0] * scale, self.offset_mm[1] * scale

        def edge(coord: NDArray[np.float64], centre: float, half: float) -> NDArray[np.float64]:
            if not np.isfinite(half):
                return np.ones_like(coord)
            # 1 well inside, 0 well outside, linear across the penumbra.
            return np.clip((half + 0.5 * pen - np.abs(coord - centre)) / pen, 0.0, 1.0)

        return edge(np.asarray(u_mm, np.float64), cu, half_w) * edge(
            np.asarray(v_mm, np.float64), cv, half_h
        )

    def field_size_at(self, distance_mm: float) -> tuple[float, float]:
        """Field size ``(width, height)`` [mm] at an arbitrary distance."""
        scale = distance_mm / self.reference_distance_mm
        return (self.width_mm * scale, self.height_mm * scale)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form; ``inf`` is serialised as ``null``."""
        return {
            "width_mm": None if not np.isfinite(self.width_mm) else self.width_mm,
            "height_mm": None if not np.isfinite(self.height_mm) else self.height_mm,
            "reference_distance_mm": self.reference_distance_mm,
            "penumbra_mm": self.penumbra_mm,
            "offset_mm": list(self.offset_mm),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Collimator:
        """Inverse of :meth:`to_dict`."""
        w = d.get("width_mm")
        h = d.get("height_mm")
        off = d.get("offset_mm", [0.0, 0.0])
        return cls(
            width_mm=float("inf") if w is None else float(w),
            height_mm=float("inf") if h is None else float(h),
            reference_distance_mm=float(d.get("reference_distance_mm", 1000.0)),
            penumbra_mm=float(d.get("penumbra_mm", 2.0)),
            offset_mm=(float(off[0]), float(off[1])),
        )
