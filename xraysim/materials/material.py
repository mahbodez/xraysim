"""The :class:`Material` model (specification section 3.2).

A material is an elemental composition plus a density plus rendering metadata. The
derived attenuation curve is cached, keyed on composition alone -- *not* on density --
because section 7.3 requires that changing composition and changing density invalidate
different render passes:

* ``mu/rho`` depends only on composition  -> spectral pass (Pass B)
* ``rho`` scales the mass thickness       -> geometry pass (Pass A)

Keeping the cache key composition-only is what makes that split cheap and correct.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.materials import xcom

__all__ = ["CompositionError", "Material"]

COMPOSITION_SUM_TOLERANCE = 1e-6
"""Section 3.2: mass fractions must sum to 1 +/- 1e-6."""

# Cache of composition -> mu/rho on the canonical grid. Keyed by a canonical, hashable
# form of the composition so that two materials differing only in density share one entry.
_MU_CACHE: dict[tuple[tuple[str, float], ...], NDArray[np.float64]] = {}
_MU_EN_CACHE: dict[tuple[tuple[str, float], ...], NDArray[np.float64]] = {}


class CompositionError(ValueError):
    """Raised for a composition that is empty, negative, or does not sum to 1."""


def _canonical(composition: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    """Hashable canonical form of a composition, for use as a cache key."""
    return tuple(sorted((str(k), float(v)) for k, v in composition.items()))


@dataclass(frozen=True)
class Material:
    """An X-ray attenuating medium.

    Attributes
    ----------
    name
        Unique display name; also the key used in scene files.
    composition
        Element symbol -> mass fraction. Must sum to 1 within
        :data:`COMPOSITION_SUM_TOLERANCE`.
    density
        Mass density in g/cm^3.
    priority
        Overlap resolution rank (section 6.3); higher wins where objects overlap.
    color
        RGB in 0..1, for the OpenGL viewport preview only. Never used by the X-ray
        renderer -- there is no visible-light shading in the physics path.
    source
        Free-text provenance for the composition (which NIST table, ASTM standard, ...).
    """

    name: str
    composition: dict[str, float]
    density: float
    priority: int = 0
    color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    source: str = ""
    _extra: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.composition:
            raise CompositionError(f"material {self.name!r} has an empty composition")
        table = xcom.get_table()
        for sym, w in self.composition.items():
            if w < 0.0:
                raise CompositionError(
                    f"material {self.name!r}: negative mass fraction for {sym}: {w}"
                )
            table.z_of(sym)  # raises KeyError for an unknown symbol
        total = sum(self.composition.values())
        if abs(total - 1.0) > COMPOSITION_SUM_TOLERANCE:
            raise CompositionError(
                f"material {self.name!r}: mass fractions sum to {total!r}, "
                f"expected 1 +/- {COMPOSITION_SUM_TOLERANCE}"
            )
        if self.density < 0.0:
            raise CompositionError(f"material {self.name!r}: negative density {self.density}")

    # ------------------------------------------------------------------ derived
    @property
    def mu_over_rho(self) -> NDArray[np.float64]:
        """``mu/rho`` [cm^2/g] on the canonical 1 keV grid. Cached by composition."""
        key = _canonical(self.composition)
        cached = _MU_CACHE.get(key)
        if cached is None:
            cached = xcom.mu_over_rho_compound(self.composition)
            cached.flags.writeable = False
            _MU_CACHE[key] = cached
        return cached

    @property
    def mu_en_over_rho(self) -> NDArray[np.float64]:
        """Mass energy-absorption coefficient [cm^2/g] on the canonical grid."""
        key = _canonical(self.composition)
        cached = _MU_EN_CACHE.get(key)
        if cached is None:
            cached = xcom.mu_en_over_rho_compound(self.composition)
            cached.flags.writeable = False
            _MU_EN_CACHE[key] = cached
        return cached

    @property
    def mu(self) -> NDArray[np.float64]:
        """Linear attenuation coefficient ``mu = (mu/rho) * rho`` [1/cm]."""
        return self.mu_over_rho * self.density

    @property
    def effective_z(self) -> float:
        """Photoelectric effective atomic number (material editor diagnostic)."""
        return xcom.effective_z(self.composition)

    @property
    def electron_density_per_g(self) -> float:
        """Electrons per gram."""
        return xcom.electron_density_per_g(self.composition)

    @property
    def electron_density_per_cm3(self) -> float:
        """Electrons per cm^3 (this one *does* depend on density)."""
        return self.electron_density_per_g * self.density

    def mu_at(self, energy_kev: float) -> float:
        """Linear attenuation coefficient [1/cm] at one energy."""
        return float(
            xcom.mu_over_rho_compound(self.composition, np.array([energy_kev]))[0] * self.density
        )

    def transmission(
        self, energy_kev: NDArray[np.float64], thickness_mm: float
    ) -> NDArray[np.float64]:
        r"""Beer-Lambert transmission :math:`\exp(-(\mu/\rho)\,\rho\,L/10)` through a slab.

        The ``/10`` is delegated to :func:`xraysim.core.units.mass_thickness`.
        """
        from xraysim.core.units import mass_thickness

        mu_rho = xcom.mu_over_rho_compound(self.composition, energy_kev)
        return np.exp(-mu_rho * mass_thickness(self.density, thickness_mm))

    # ------------------------------------------------------------------ editing
    def with_density(self, density: float) -> Material:
        """Copy with a new density. Invalidates Pass A only (section 7.3)."""
        return replace(self, density=density)

    def with_composition(self, composition: Mapping[str, float]) -> Material:
        """Copy with a new composition. Invalidates Pass B only (section 7.3)."""
        return replace(self, composition=dict(composition))

    def with_priority(self, priority: int) -> Material:
        """Copy with a new overlap priority."""
        return replace(self, priority=priority)

    # ------------------------------------------------------------------ (de)serialise
    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation."""
        return {
            "name": self.name,
            "composition": dict(self.composition),
            "density": self.density,
            "priority": self.priority,
            "color": list(self.color),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Material:
        """Inverse of :meth:`to_dict`."""
        color = d.get("color", (0.8, 0.8, 0.8))
        return cls(
            name=str(d["name"]),
            composition={str(k): float(v) for k, v in d["composition"].items()},
            density=float(d["density"]),
            priority=int(d.get("priority", 0)),
            color=(float(color[0]), float(color[1]), float(color[2])),
            source=str(d.get("source", "")),
        )

    def __hash__(self) -> int:
        return hash((self.name, _canonical(self.composition), self.density, self.priority))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Material):
            return NotImplemented
        return (
            self.name == other.name
            and _canonical(self.composition) == _canonical(other.composition)
            and self.density == other.density
            and self.priority == other.priority
        )
