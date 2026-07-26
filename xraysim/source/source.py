"""The X-ray source model (specification section 8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.units import deg_to_rad
from xraysim.source.collimator import Collimator
from xraysim.source.focal_spot import FocalSpot
from xraysim.source.heel import solve_t_f
from xraysim.spectra.filtration import Filter, apply_filtration
from xraysim.spectra.tube import Spectrum, tube_spectrum

__all__ = ["XRaySource"]


@dataclass
class XRaySource:
    """A diagnostic X-ray tube.

    Pose (position and central-axis direction) lives on the owning
    :class:`~xraysim.core.nodes.SourceNode`; this object holds the physics.

    Attributes
    ----------
    kvp, mas
        Technique factors. ``mas`` scales fluence linearly (section 4.3).
    anode_angle_deg
        Target inclination; drives the heel effect and the usable field size.
    heel_anode_edge_fraction
        User-facing heel parameter: spectrum-weighted intensity at the anode-side field
        edge, relative to the central axis. ``t_f`` is solved for from this.
    inherent_filtration_mm_al
        Aluminium-equivalent inherent filtration (tube housing, oil, window).
    added_filters
        User-configurable added filtration (Al, Cu, Sn, ...).
    off_focus_fraction, off_focus_sigma_mm
        Phenomenological off-focus radiation parameters (section 2.5).
    photon_counting
        When True the detector does not weight by photon energy (section 2.1).
    """

    kvp: float = 120.0
    mas: float = 2.0
    anode_angle_deg: float = 12.0
    anode_material: str = "Tungsten"
    heel_anode_edge_fraction: float = 0.75
    heel_enabled: bool = True
    inherent_filtration_mm_al: float = 2.5
    added_filters: list[Filter] = field(default_factory=list)
    focal_spot: FocalSpot = field(default_factory=FocalSpot)
    off_focus_fraction: float = 0.05
    off_focus_sigma_mm: float = 20.0
    collimation: Collimator = field(default_factory=Collimator)
    photon_counting: bool = False

    # Cached derived quantities.
    _t_f_mm: float | None = field(default=None, init=False, repr=False, compare=False)
    _spectrum_cache: tuple[Any, Spectrum] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    # ------------------------------------------------------------------ angles
    @property
    def anode_angle_rad(self) -> float:
        """Anode inclination [rad]."""
        return deg_to_rad(self.anode_angle_deg)

    # ------------------------------------------------------------------ spectrum
    @property
    def filters(self) -> list[Filter]:
        """The full filter stack: inherent aluminium first, then added filters."""
        inherent = Filter("Aluminium", self.inherent_filtration_mm_al, label="inherent")
        return [inherent, *self.added_filters]

    def spectrum(self, *, mas: float | None = None) -> Spectrum:
        """The filtered spectrum at the reference distance, per section 4.

        Cached on the technique factors so that repeated Pass-B evaluations (for example
        while dragging an exposure slider) do not re-run the filtration chain.
        """
        load = self.mas if mas is None else mas
        key = (
            self.kvp,
            load,
            self.anode_angle_deg,
            self.inherent_filtration_mm_al,
            tuple((f.material_name, f.thickness_mm) for f in self.added_filters),
        )
        if self._spectrum_cache is not None and self._spectrum_cache[0] == key:
            return self._spectrum_cache[1]
        raw = tube_spectrum(self.kvp, load, anode_angle_deg=self.anode_angle_deg)
        filtered = apply_filtration(raw, self.filters)
        self._spectrum_cache = (key, filtered)
        return filtered

    def invalidate(self) -> None:
        """Drop cached spectrum and heel solution after a parameter edit."""
        self._spectrum_cache = None
        self._t_f_mm = None

    # ------------------------------------------------------------------ heel
    def t_f_mm(self, field_half_angle_rad: float | None = None) -> float:
        """Effective electron penetration depth [mm], solved from the UI parameter.

        Parameters
        ----------
        field_half_angle_rad
            Half-angle of the anode-side field edge. Defaults to the collimated field's
            half-angle, or 15 degrees for an open beam.
        """
        if self._t_f_mm is not None:
            return self._t_f_mm
        if field_half_angle_rad is None:
            _, hy = self.collimation.half_angles_rad()
            field_half_angle_rad = min(hy, np.radians(15.0))
        field_half_angle_rad = float(
            np.clip(field_half_angle_rad, np.radians(0.5), self.anode_angle_rad * 0.95)
        )
        spec = self.spectrum()
        self._t_f_mm = solve_t_f(
            anode_angle_rad=self.anode_angle_rad,
            edge_angle_rad=field_half_angle_rad,
            edge_intensity_fraction=self.heel_anode_edge_fraction,
            energies_kev=spec.energies_kev,
            weights=spec.fluence,
            anode_material=self.anode_material,
        )
        return self._t_f_mm

    def heel_transmission(
        self, theta_rad: NDArray[np.float64], field_half_angle_rad: float | None = None
    ) -> NDArray[np.float64]:
        """``(n_theta, n_energies)`` heel transmission; identity when disabled."""
        from xraysim.source.heel import heel_transmission as _heel

        theta = np.atleast_1d(np.asarray(theta_rad, dtype=np.float64))
        spec = self.spectrum()
        if not self.heel_enabled:
            return np.ones((theta.size, spec.energies_kev.size), dtype=np.float64)
        return _heel(
            theta,
            anode_angle_rad=self.anode_angle_rad,
            t_f_mm=self.t_f_mm(field_half_angle_rad),
            energies_kev=spec.energies_kev,
            anode_material=self.anode_material,
        )

    # ------------------------------------------------------------------ (de)serialise
    def to_dict(self) -> dict[str, Any]:
        """Complete parameter record for the scene file and output sidecar."""
        return {
            "kvp": self.kvp,
            "mas": self.mas,
            "anode_angle_deg": self.anode_angle_deg,
            "anode_material": self.anode_material,
            "heel_anode_edge_fraction": self.heel_anode_edge_fraction,
            "heel_enabled": self.heel_enabled,
            "inherent_filtration_mm_al": self.inherent_filtration_mm_al,
            "added_filters": [f.to_dict() for f in self.added_filters],
            "focal_spot": self.focal_spot.to_dict(),
            "off_focus_fraction": self.off_focus_fraction,
            "off_focus_sigma_mm": self.off_focus_sigma_mm,
            "collimation": self.collimation.to_dict(),
            "photon_counting": self.photon_counting,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> XRaySource:
        """Inverse of :meth:`to_dict`."""
        return cls(
            kvp=float(d.get("kvp", 120.0)),
            mas=float(d.get("mas", 2.0)),
            anode_angle_deg=float(d.get("anode_angle_deg", 12.0)),
            anode_material=str(d.get("anode_material", "Tungsten")),
            heel_anode_edge_fraction=float(d.get("heel_anode_edge_fraction", 0.75)),
            heel_enabled=bool(d.get("heel_enabled", True)),
            inherent_filtration_mm_al=float(d.get("inherent_filtration_mm_al", 2.5)),
            added_filters=[Filter.from_dict(f) for f in d.get("added_filters", [])],
            focal_spot=FocalSpot.from_dict(d.get("focal_spot", {})),
            off_focus_fraction=float(d.get("off_focus_fraction", 0.05)),
            off_focus_sigma_mm=float(d.get("off_focus_sigma_mm", 20.0)),
            collimation=Collimator.from_dict(d.get("collimation", {})),
            photon_counting=bool(d.get("photon_counting", False)),
        )
