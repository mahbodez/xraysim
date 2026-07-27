"""Global unit conventions and conversions (specification section 0.3).

Units are enforced *globally, without exception*:

===========================  ==================  ===================================
Quantity                     Unit                Notes
===========================  ==================  ===================================
Length (scene, geometry)     mm                  matches DICOM / NIfTI
Energy                       keV                 1 keV bins
Density (rho)                g/cm^3
Mass attenuation (mu/rho)    cm^2/g              NIST convention
Mass thickness (lambda)      g/cm^2              lambda = rho[g/cm^3] * L[mm] / 10
Angle                        radians internally  degrees in UI / JSON only
Fluence (Phi)                photons/mm^2
Air kerma                    uGy
Tube current-time            mAs
===========================  ==================  ===================================

The ``rho * L / 10`` conversion exists in exactly one place -- :func:`mass_thickness` --
because a stray factor of ten here is invisible in a rendered image (it merely looks
like a different exposure) while being catastrophically wrong quantitatively.
"""

from __future__ import annotations

import math
from typing import Any, TypeVar, overload

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "AIR_DENSITY_G_CM3",
    "ANGLE_UNITS_DEG",
    "CM_PER_MM",
    "ENERGY_GRID_KEV",
    "E_MAX_KEV",
    "E_MIN_KEV",
    "E_STEP_KEV",
    "KEV_TO_JOULE",
    "LENGTH_UNITS_MM",
    "MM_PER_CM",
    "N_ENERGY_BINS",
    "UNIT_FAMILIES",
    "WATER_DENSITY_G_CM3",
    "cm_to_mm",
    "convert_unit",
    "deg_to_rad",
    "energy_index",
    "length_from_mass_thickness",
    "mass_thickness",
    "mm_to_cm",
    "rad_to_deg",
    "split_unit_suffix",
    "unit_family",
]

# --------------------------------------------------------------------------- length
MM_PER_CM: float = 10.0
"""Millimetres per centimetre. The *only* legitimate source of the factor 10."""

CM_PER_MM: float = 1.0 / MM_PER_CM

# --------------------------------------------------------------------------- energy
E_MIN_KEV: int = 1
"""Lowest tabulated photon energy [keV]."""

E_MAX_KEV: int = 200
"""Highest tabulated photon energy [keV]. Covers all diagnostic kVp settings."""

E_STEP_KEV: int = 1
"""Energy bin width [keV] (specification section 1: 1 keV bins)."""

ENERGY_GRID_KEV: NDArray[np.float64] = np.arange(
    E_MIN_KEV, E_MAX_KEV + E_STEP_KEV, E_STEP_KEV, dtype=np.float64
)
"""The canonical energy grid, 1..200 keV inclusive, in 1 keV steps."""

N_ENERGY_BINS: int = int(ENERGY_GRID_KEV.size)

KEV_TO_JOULE: float = 1.602_176_634e-16
"""Exact, from the SI definition of the elementary charge (2019 SI redefinition)."""

# --------------------------------------------------------------------------- misc
AIR_DENSITY_G_CM3: float = 1.205e-3
"""Dry air at 20 degC, 101.325 kPa (NIST)."""

WATER_DENSITY_G_CM3: float = 1.0

# Air kerma per unit fluence conversion uses mu_en/rho; see detector.response.
GRAY_TO_MICROGRAY: float = 1.0e6

FloatT = TypeVar("FloatT", float, NDArray[np.float64], NDArray[np.float32])


@overload
def mass_thickness(rho_g_cm3: float, length_mm: float) -> float: ...


@overload
def mass_thickness(
    rho_g_cm3: float | NDArray[np.floating[Any]],
    length_mm: NDArray[np.floating[Any]],
) -> NDArray[np.floating[Any]]: ...


@overload
def mass_thickness(
    rho_g_cm3: NDArray[np.floating[Any]],
    length_mm: float | NDArray[np.floating[Any]],
) -> NDArray[np.floating[Any]]: ...


def mass_thickness(
    rho_g_cm3: float | NDArray[np.floating[Any]],
    length_mm: float | NDArray[np.floating[Any]],
) -> float | NDArray[np.floating[Any]]:
    r"""Convert a density and a geometric path length into mass thickness.

    .. math:: \lambda\;[\mathrm{g/cm^2}] = \rho\;[\mathrm{g/cm^3}]
              \times \frac{L\;[\mathrm{mm}]}{10\;[\mathrm{mm/cm}]}

    This is the single definition of the mm->cm conversion in the entire project
    (specification section 0.3). Scene lengths are millimetres; NIST mass attenuation
    coefficients are cm^2/g; the product ``(mu/rho) * lambda`` must be dimensionless.

    Parameters
    ----------
    rho_g_cm3
        Mass density in g/cm^3.
    length_mm
        Geometric path length in mm.

    Returns
    -------
    Mass thickness in g/cm^2.
    """
    return rho_g_cm3 * length_mm / MM_PER_CM


def length_from_mass_thickness(lambda_g_cm2: FloatT, rho_g_cm3: FloatT) -> FloatT:
    """Inverse of :func:`mass_thickness`: recover geometric length [mm]."""
    return lambda_g_cm2 / rho_g_cm3 * MM_PER_CM  # type: ignore[return-value]


def mm_to_cm(x_mm: FloatT) -> FloatT:
    """Millimetres -> centimetres."""
    return x_mm * CM_PER_MM  # type: ignore[return-value]


def cm_to_mm(x_cm: FloatT) -> FloatT:
    """Centimetres -> millimetres."""
    return x_cm * MM_PER_CM  # type: ignore[return-value]


def deg_to_rad(x_deg: FloatT) -> FloatT:
    """Degrees -> radians. Degrees appear only in the UI and JSON layers."""
    return x_deg * (math.pi / 180.0)  # type: ignore[return-value]


def rad_to_deg(x_rad: FloatT) -> FloatT:
    """Radians -> degrees."""
    return x_rad * (180.0 / math.pi)  # type: ignore[return-value]


# --------------------------------------------------------------------------- unit table
# Spec v2 section 4.3: numeric fields accept unit-suffixed input ("5cm" in a millimetre
# field yields 50). The table lives here, in the core, so the headless API and the GUI
# widgets agree on exactly one set of conversions.

LENGTH_UNITS_MM: dict[str, float] = {
    "nm": 1e-6,
    "um": 1e-3,
    "µm": 1e-3,
    "mm": 1.0,
    "cm": 10.0,
    "dm": 100.0,
    "m": 1000.0,
    "in": 25.4,
    "inch": 25.4,
    '"': 25.4,
    "ft": 304.8,
}
"""Length units expressed in millimetres, the scene unit (section 0.3)."""

ANGLE_UNITS_DEG: dict[str, float] = {
    "deg": 1.0,
    "°": 1.0,
    "rad": 180.0 / math.pi,
    "grad": 0.9,
    "turn": 360.0,
    "rev": 360.0,
}
"""Angle units expressed in degrees, the UI unit."""

TIME_UNITS_MS: dict[str, float] = {"us": 1e-3, "ms": 1.0, "s": 1000.0, "sec": 1000.0}

UNIT_FAMILIES: dict[str, dict[str, float]] = {
    "length": LENGTH_UNITS_MM,
    "angle": ANGLE_UNITS_DEG,
    "time": TIME_UNITS_MS,
}
"""Named conversion families. Conversion across families is refused, not fudged."""


def unit_family(unit: str) -> str | None:
    """The family a unit symbol belongs to, or ``None`` if it is not a convertible unit.

    Units that name a quantity with no scaling relatives -- ``kVp``, ``mAs``, ``HU``,
    ``px``, ``g/cm3`` -- deliberately return ``None``: there is nothing to convert them
    to, and pretending otherwise would let "5cm" silently become a tube voltage.
    """
    key = unit.strip()
    for name, table in UNIT_FAMILIES.items():
        if key in table or key.lower() in table:
            return name
    return None


def convert_unit(value: float, from_unit: str, to_unit: str) -> float:
    """Convert ``value`` between two units of the same family.

    Raises
    ------
    ValueError
        If the units belong to different families, or either is not a known unit.
    """
    source, target = from_unit.strip(), to_unit.strip()
    if source == target:
        return value
    family = unit_family(source)
    if family is None or family != unit_family(target):
        raise ValueError(f"cannot convert {source or '(none)'} to {target or '(none)'}")
    table = UNIT_FAMILIES[family]
    scale_in = table.get(source, table.get(source.lower(), 1.0))
    scale_out = table.get(target, table.get(target.lower(), 1.0))
    return value * scale_in / scale_out


def split_unit_suffix(text: str) -> tuple[str, str]:
    """Split ``"1.8m"`` into ``("1.8", "m")``; returns ``(text, "")`` when there is none.

    Only a *trailing* alphabetic (or degree/quote) run is considered a unit, and only
    when something remains in front of it, so ``sqrt(2)`` and ``pi`` are left alone.
    """
    stripped = text.strip()
    if not stripped:
        return stripped, ""
    index = len(stripped)
    while index > 0 and (stripped[index - 1].isalpha() or stripped[index - 1] in "°\"'"):
        index -= 1
    suffix = stripped[index:]
    body = stripped[:index].strip()
    if not suffix or not body:
        return stripped, ""
    return body, suffix


def energy_index(energy_kev: float) -> int:
    """Index of ``energy_kev`` in :data:`ENERGY_GRID_KEV`.

    Raises
    ------
    ValueError
        If the energy lies outside the tabulated range.
    """
    if not (E_MIN_KEV <= energy_kev <= E_MAX_KEV):
        raise ValueError(
            f"energy {energy_kev} keV outside tabulated range "
            f"[{E_MIN_KEV}, {E_MAX_KEV}] keV"
        )
    return round((energy_kev - E_MIN_KEV) / E_STEP_KEV)
