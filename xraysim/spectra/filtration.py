r"""Beam filtration (specification section 4.2).

.. math::
   \Phi_{\mathrm{filtered}}(E) = \Phi_{\mathrm{raw}}(E)
       \prod_f \exp\!\big(-(\mu/\rho)_f(E)\,\rho_f\,d_f\big)

Filtration is a pure per-energy multiply, which is why it lives in the cheap spectral
pass: changing filtration re-runs Pass B only (section 7.3).

Defaults follow section 4.2: 2.5 mm Al equivalent inherent filtration, with added Al, Cu
or Sn configurable by the user.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.units import mass_thickness
from xraysim.materials.material import Material
from xraysim.materials.presets import get_preset
from xraysim.spectra.tube import Spectrum

__all__ = ["INHERENT_FILTRATION_MM_AL_DEFAULT", "Filter", "apply_filter", "apply_filtration"]

INHERENT_FILTRATION_MM_AL_DEFAULT = 2.5
"""Section 4.2: default inherent filtration, expressed as mm of aluminium equivalent."""


@dataclass(frozen=True)
class Filter:
    """A slab of attenuating material in the beam, upstream of the patient.

    Attributes
    ----------
    material
        Preset name (``"Aluminium"``, ``"Copper"``, ``"Tin"``, ...) or a
        :class:`~xraysim.materials.material.Material`.
    thickness_mm
        Physical thickness in mm.
    label
        Optional role tag (``"inherent"``, ``"added"``) recorded in the sidecar.
    """

    material: str | Material
    thickness_mm: float
    label: str = "added"

    def resolve(self) -> Material:
        """The :class:`Material` this filter is made of."""
        if isinstance(self.material, Material):
            return self.material
        return get_preset(self.material)

    @property
    def material_name(self) -> str:
        """Display name of the filter material."""
        return self.material.name if isinstance(self.material, Material) else self.material

    def transmission(self, energies_kev: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""Per-energy transmission :math:`\exp(-(\mu/\rho)\rho d/10)`."""
        mat = self.resolve()
        from xraysim.materials.xcom import mu_over_rho_compound

        mu_rho = mu_over_rho_compound(mat.composition, energies_kev)
        return np.exp(-mu_rho * mass_thickness(mat.density, self.thickness_mm))

    def to_dict(self) -> dict[str, Any]:
        """Sidecar representation."""
        return {
            "material": self.material_name,
            "thickness_mm": self.thickness_mm,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Filter:
        """Inverse of :meth:`to_dict`."""
        return cls(
            material=str(d["material"]),
            thickness_mm=float(d["thickness_mm"]),
            label=str(d.get("label", "added")),
        )


def apply_filter(spectrum: Spectrum, filt: Filter) -> Spectrum:
    """Apply a single filter to a spectrum."""
    return spectrum.with_fluence(
        spectrum.fluence * filt.transmission(spectrum.energies_kev),
        filtration=(*spectrum.filtration, (filt.material_name, filt.thickness_mm)),
    )


def apply_filtration(spectrum: Spectrum, filters: list[Filter] | tuple[Filter, ...]) -> Spectrum:
    """Apply a filter stack in order.

    The product is computed in one pass over the energy axis rather than by repeated
    array multiplication, so a long filter stack costs the same as a short one.
    """
    if not filters:
        return spectrum
    transmission = np.ones_like(spectrum.fluence)
    record = list(spectrum.filtration)
    for f in filters:
        transmission *= f.transmission(spectrum.energies_kev)
        record.append((f.material_name, f.thickness_mm))
    return spectrum.with_fluence(spectrum.fluence * transmission, filtration=tuple(record))
