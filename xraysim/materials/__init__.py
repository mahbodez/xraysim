"""Materials subsystem: NIST attenuation data, compositions, and the scene material table."""

from __future__ import annotations

from xraysim.materials.database import MaterialDatabase
from xraysim.materials.material import CompositionError, Material
from xraysim.materials.presets import get_preset, preset_materials, preset_names
from xraysim.materials.xcom import (
    effective_z,
    electron_density_per_g,
    mu_over_rho_compound,
    mu_over_rho_element,
)

__all__ = [
    "CompositionError",
    "Material",
    "MaterialDatabase",
    "effective_z",
    "electron_density_per_g",
    "get_preset",
    "mu_over_rho_compound",
    "mu_over_rho_element",
    "preset_materials",
    "preset_names",
]
