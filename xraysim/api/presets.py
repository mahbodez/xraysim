"""Named clinical presets (specification sections 4.3 and 11.1).

Technique presets pair a source configuration with an SID and a grid; detector presets
describe common flat panels. They are starting points for experiments, not a claim that
any particular department uses exactly these numbers -- every field stays editable, and
the resolved values are written to the output sidecar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from xraysim.detector.detector import Detector, DetectorGeometry
from xraysim.detector.mtf import MTFModel
from xraysim.detector.noise import NoiseModel
from xraysim.source.collimator import Collimator
from xraysim.source.focal_spot import focal_spot_preset
from xraysim.source.source import XRaySource
from xraysim.spectra.filtration import Filter

__all__ = [
    "ABDOMEN_AP",
    "CHEST_LATERAL",
    "CHEST_PA",
    "DETECTORS",
    "EXTREMITY",
    "PEDIATRIC_CHEST",
    "TECHNIQUES",
    "DR_CSI_43x43",
    "DR_GOS_43x43",
    "TechniquePreset",
    "detector",
    "technique",
]


@dataclass(frozen=True)
class TechniquePreset:
    """A complete acquisition technique (section 4.3 table).

    Attributes
    ----------
    target_detector_kerma_ugy
        Detector air-kerma target used by the AEC-like mode. 2.5 uGy is the chest default
        of section 4.3.
    """

    name: str
    kvp: float
    mas: float
    sid_mm: float
    grid: str
    added_filters: tuple[tuple[str, float], ...] = ()
    inherent_filtration_mm_al: float = 2.5
    focal_spot: str = "fine_0.6"
    field_mm: tuple[float, float] = (350.0, 430.0)
    view: str = "PA"
    target_detector_kerma_ugy: float = 2.5
    notes: str = ""

    def make_source(self, **overrides: Any) -> XRaySource:
        """Build a configured :class:`~xraysim.source.source.XRaySource`."""
        params: dict[str, Any] = {
            "kvp": self.kvp,
            "mas": self.mas,
            "inherent_filtration_mm_al": self.inherent_filtration_mm_al,
            "added_filters": [
                Filter(m, t, label="added") for m, t in self.added_filters
            ],
            "focal_spot": focal_spot_preset(self.focal_spot),
            "collimation": Collimator(
                width_mm=self.field_mm[0],
                height_mm=self.field_mm[1],
                reference_distance_mm=self.sid_mm,
            ),
        }
        params.update(overrides)
        return XRaySource(**params)

    def to_dict(self) -> dict[str, Any]:
        """Sidecar record."""
        return {
            "name": self.name,
            "kvp": self.kvp,
            "mas": self.mas,
            "sid_mm": self.sid_mm,
            "grid": self.grid,
            "added_filters": [{"material": m, "thickness_mm": t} for m, t in self.added_filters],
            "inherent_filtration_mm_al": self.inherent_filtration_mm_al,
            "focal_spot": self.focal_spot,
            "field_mm": list(self.field_mm),
            "view": self.view,
            "target_detector_kerma_ugy": self.target_detector_kerma_ugy,
        }


# Section 4.3 table.
CHEST_PA = TechniquePreset(
    name="Chest PA (upright)",
    kvp=120.0, mas=2.0, sid_mm=1800.0, grid="10:1",
    added_filters=(("Copper", 0.1),),
    field_mm=(350.0, 430.0), view="PA",
    notes="High kVp keeps the ribs from overwhelming the lung fields.",
)

CHEST_LATERAL = TechniquePreset(
    name="Chest lateral",
    kvp=125.0, mas=8.0, sid_mm=1800.0, grid="10:1",
    added_filters=(("Copper", 0.1),),
    field_mm=(350.0, 430.0), view="LATERAL",
)

ABDOMEN_AP = TechniquePreset(
    name="Abdomen AP",
    kvp=80.0, mas=25.0, sid_mm=1000.0, grid="12:1",
    field_mm=(350.0, 430.0), view="AP",
    target_detector_kerma_ugy=3.5,
)

EXTREMITY = TechniquePreset(
    name="Extremity",
    kvp=55.0, mas=4.0, sid_mm=1000.0, grid="none",
    focal_spot="micro_0.3",
    field_mm=(240.0, 300.0), view="AP",
    target_detector_kerma_ugy=5.0,
)

PEDIATRIC_CHEST = TechniquePreset(
    name="Pediatric chest",
    kvp=65.0, mas=1.0, sid_mm=1500.0, grid="none",
    added_filters=(("Copper", 0.1),),
    field_mm=(240.0, 300.0), view="PA",
    target_detector_kerma_ugy=2.0,
    notes="No grid: scatter is lower in a small patient and dose matters more.",
)

TECHNIQUES: dict[str, TechniquePreset] = {
    "CHEST_PA": CHEST_PA,
    "CHEST_LATERAL": CHEST_LATERAL,
    "ABDOMEN_AP": ABDOMEN_AP,
    "EXTREMITY": EXTREMITY,
    "PEDIATRIC_CHEST": PEDIATRIC_CHEST,
}


@dataclass(frozen=True)
class DetectorPreset:
    """A flat-panel detector configuration."""

    name: str
    size_mm: tuple[float, float]
    pixels: tuple[int, int]
    scintillator: str
    thickness_mm: float
    mtf_preset: str
    swank_factor: float = 0.85
    electronic_sigma: float = 2.5e4
    full_well: float = 1.0e8
    bit_depth: int = 14
    extra: dict[str, Any] = field(default_factory=dict)

    def make(self, **overrides: Any) -> Detector:
        """Build a configured :class:`~xraysim.detector.detector.Detector`."""
        det = Detector(
            geometry=DetectorGeometry(size_mm=self.size_mm, pixels=self.pixels),
            scintillator=self.scintillator,
            thickness_mm=self.thickness_mm,
            mtf=MTFModel.from_preset(self.mtf_preset),
            noise=NoiseModel(electronic_sigma=self.electronic_sigma),
            swank_factor=self.swank_factor,
            full_well=self.full_well,
            bit_depth=self.bit_depth,
        )
        for key, value in overrides.items():
            setattr(det, key, value)
        return det


DR_CSI_43x43 = DetectorPreset(
    name="DR CsI 43x43",
    size_mm=(430.0, 430.0),
    pixels=(2048, 2048),
    scintillator="CsI",
    thickness_mm=0.5,
    mtf_preset="CsI_500um",
    swank_factor=0.85,
)

DR_GOS_43x43 = DetectorPreset(
    name="DR Gd2O2S 43x43",
    size_mm=(430.0, 430.0),
    pixels=(2048, 2048),
    scintillator="Gd2O2S",
    thickness_mm=0.2,
    mtf_preset="Gd2O2S_200um",
    swank_factor=0.75,
)

DETECTORS: dict[str, DetectorPreset] = {
    "DR_CSI_43x43": DR_CSI_43x43,
    "DR_GOS_43x43": DR_GOS_43x43,
}


def technique(name: str) -> TechniquePreset:
    """Look up a technique preset by name."""
    key = name.upper().replace(" ", "_")
    if key not in TECHNIQUES:
        raise KeyError(f"unknown technique {name!r}. Available: {', '.join(TECHNIQUES)}")
    return TECHNIQUES[key]


def detector(name: str) -> DetectorPreset:
    """Look up a detector preset by name."""
    key = name.upper().replace(" ", "_").replace("X", "x")
    for candidate in DETECTORS:
        if candidate.upper() == key.upper():
            return DETECTORS[candidate]
    raise KeyError(f"unknown detector {name!r}. Available: {', '.join(DETECTORS)}")
