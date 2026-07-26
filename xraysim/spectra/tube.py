"""X-ray tube spectra (specification section 4).

The shipped table ``xraysim/data/spectra_w.npz`` holds *unfiltered* tungsten-anode
spectra for 40-150 kVp in 1 kV steps, on the canonical 1 keV grid, normalised to
photons mm^-2 mAs^-1 at 1000 mm for a 12 degree reference anode angle. It is generated
by ``tools/build_spectra.py``; see that file for provenance and citations.

Filtration is deliberately *not* baked in: section 4.2 requires inherent and added
filtration to stay user-editable, and both are cheap to apply at runtime because they are
a per-energy multiply. Applying filtration is a Pass-B operation (section 7.3).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.units import ENERGY_GRID_KEV

__all__ = ["KVP_MAX", "KVP_MIN", "Spectrum", "SpectrumTable", "get_spectrum_table", "tube_spectrum"]

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "spectra_w.npz"

KVP_MIN = 40.0
KVP_MAX = 150.0
REFERENCE_DISTANCE_MM = 1000.0


@dataclass(frozen=True)
class Spectrum:
    """A photon fluence spectrum on the canonical 1 keV grid.

    Attributes
    ----------
    energies_kev
        Bin centres [keV]; a grid point ``E`` represents the bin ``[E-0.5, E+0.5)``.
    fluence
        Photons per mm^2 per bin, at :attr:`reference_distance_mm`, for the tube load
        recorded in :attr:`mas`.
    kvp, mas
        The technique factors that produced it.
    reference_distance_mm
        Distance at which ``fluence`` is normalised. The inverse-square scaling to the
        actual source-detector geometry happens in the spectral pass, not here.
    filtration
        Human-readable record of every filter already applied, for the sidecar JSON.
    """

    energies_kev: NDArray[np.float64]
    fluence: NDArray[np.float64]
    kvp: float
    mas: float = 1.0
    reference_distance_mm: float = REFERENCE_DISTANCE_MM
    anode_angle_deg: float = 12.0
    filtration: tuple[tuple[str, float], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)

    # ------------------------------------------------------------------ derived
    @property
    def total_fluence(self) -> float:
        """Total photons mm^-2 at the reference distance."""
        return float(self.fluence.sum())

    @property
    def mean_energy_kev(self) -> float:
        r"""Fluence-weighted mean energy :math:`\langle E\rangle = \sum E n(E)/\sum n(E)`."""
        total = self.fluence.sum()
        if total <= 0.0:
            return 0.0
        return float((self.energies_kev * self.fluence).sum() / total)

    @property
    def effective_energy_kev(self) -> float:
        """Energy-fluence-weighted mean energy (the "effective" energy of the beam)."""
        w = self.fluence * self.energies_kev
        total = w.sum()
        if total <= 0.0:
            return 0.0
        return float((self.energies_kev * w).sum() / total)

    @property
    def energy_fluence(self) -> NDArray[np.float64]:
        """Energy fluence per bin [keV mm^-2]."""
        return self.fluence * self.energies_kev

    def scaled(self, mas: float) -> Spectrum:
        """Return the spectrum for a different tube load. Fluence scales linearly in mAs."""
        if self.mas <= 0.0:
            raise ValueError("cannot rescale a spectrum with non-positive mAs")
        factor = mas / self.mas
        return Spectrum(
            energies_kev=self.energies_kev,
            fluence=self.fluence * factor,
            kvp=self.kvp,
            mas=mas,
            reference_distance_mm=self.reference_distance_mm,
            anode_angle_deg=self.anode_angle_deg,
            filtration=self.filtration,
            metadata=dict(self.metadata),
        )

    def with_fluence(
        self,
        fluence: NDArray[np.float64],
        *,
        filtration: tuple[tuple[str, float], ...] | None = None,
    ) -> Spectrum:
        """Copy carrying a new fluence array (used by the filtration chain)."""
        return Spectrum(
            energies_kev=self.energies_kev,
            fluence=fluence,
            kvp=self.kvp,
            mas=self.mas,
            reference_distance_mm=self.reference_distance_mm,
            anode_angle_deg=self.anode_angle_deg,
            filtration=self.filtration if filtration is None else filtration,
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        """Summary for the output sidecar (not the full array)."""
        return {
            "kvp": self.kvp,
            "mas": self.mas,
            "anode_angle_deg": self.anode_angle_deg,
            "reference_distance_mm": self.reference_distance_mm,
            "filtration": [{"material": m, "thickness_mm": t} for m, t in self.filtration],
            "total_fluence_per_mm2": self.total_fluence,
            "mean_energy_kev": self.mean_energy_kev,
        }


class SpectrumTable:
    """The shipped tungsten spectrum table."""

    def __init__(self, path: Path | None = None) -> None:
        path = path or DATA_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"tube spectrum table not found at {path}.\n"
                "Generate it with:  pip install spekpy && python tools/build_spectra.py"
            )
        with np.load(path, allow_pickle=False) as npz:
            self.kvp_grid: NDArray[np.int32] = npz["kvp"]
            self.energy_grid_kev: NDArray[np.float64] = npz["energy_grid_kev"]
            self.fluence: NDArray[np.float64] = npz["fluence"]
            self.hvl1_ref_mm_al: NDArray[np.float64] = npz["hvl1_ref_mm_al"]
            self.hvl2_ref_mm_al: NDArray[np.float64] = npz["hvl2_ref_mm_al"]
            self.reference_anode_angle_deg = float(npz["reference_anode_angle_deg"])
            self.reference_distance_mm = float(npz["reference_distance_mm"])
            self.reference_hvl_filtration_mm_al = float(npz["reference_hvl_filtration_mm_al"])
            self.units = str(npz["units"])
            self.generator = str(npz["generator"])

    def raw_fluence(self, kvp: float) -> NDArray[np.float64]:
        """Unfiltered fluence [photons mm^-2 mAs^-1] at ``kvp``, linearly interpolated.

        The table is on a 1 kV grid, so interpolation only ever spans 1 kV. Linear
        interpolation of the *fluence* (rather than of the log) is correct here because
        the endpoint energy moves with kVp: the spectrum grows a new high-energy tail,
        it does not merely rescale.
        """
        if not (KVP_MIN <= kvp <= KVP_MAX):
            raise ValueError(
                f"kVp {kvp} outside the tabulated range [{KVP_MIN}, {KVP_MAX}] kV"
            )
        lo = int(np.floor(kvp))
        hi = int(np.ceil(kvp))
        i_lo = int(np.searchsorted(self.kvp_grid, lo))
        if lo == hi:
            row: NDArray[np.float64] = self.fluence[i_lo].copy()
            return row
        i_hi = int(np.searchsorted(self.kvp_grid, hi))
        t = kvp - lo
        blended: NDArray[np.float64] = (
            (1.0 - t) * self.fluence[i_lo] + t * self.fluence[i_hi]
        )
        return blended

    def reference_hvl(self, kvp: float) -> tuple[float, float]:
        """SpekPy's HVL1/HVL2 [mm Al] at ``kvp`` for the reference 2.5 mm Al filtration.

        This is the independent reference used by validation test V6.
        """
        return (
            float(np.interp(kvp, self.kvp_grid, self.hvl1_ref_mm_al)),
            float(np.interp(kvp, self.kvp_grid, self.hvl2_ref_mm_al)),
        )


@functools.lru_cache(maxsize=1)
def get_spectrum_table() -> SpectrumTable:
    """Process-wide singleton spectrum table."""
    return SpectrumTable()


def tube_spectrum(kvp: float, mas: float = 1.0, *, anode_angle_deg: float = 12.0) -> Spectrum:
    """Unfiltered tungsten-anode spectrum for the given technique factors.

    Parameters
    ----------
    kvp
        Tube potential [kV], 40-150.
    mas
        Tube current-time product. Fluence scales linearly (section 4.3).
    anode_angle_deg
        Recorded for the heel-effect model. The tabulated spectrum is for the reference
        angle; the angular dependence is applied separately by
        :mod:`xraysim.source.heel`, which is energy-dependent and therefore belongs in
        Pass B rather than as a post-multiply.
    """
    table = get_spectrum_table()
    fluence = table.raw_fluence(kvp) * mas
    return Spectrum(
        energies_kev=ENERGY_GRID_KEV,
        fluence=fluence,
        kvp=kvp,
        mas=mas,
        reference_distance_mm=table.reference_distance_mm,
        anode_angle_deg=anode_angle_deg,
        filtration=(),
        metadata={"generator": table.generator},
    )
