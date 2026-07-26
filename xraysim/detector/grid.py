"""Anti-scatter grid (specification section 9.4).

A grid is a set of thin lead strips separated by a low-attenuation interspace. It removes
most scattered radiation and some primary. Parameters: ratio ``r`` (strip height /
interspace width), strip frequency, interspace material, focused or parallel, and the
grid's focal distance.

**Grid cutoff** is modelled: when a focused grid is used at an SID different from its
focal distance, the diverging primary beam no longer lines up with the tilted strips and
the periphery of the image darkens. Clinicians recognise this artefact immediately, and
simulating it is one of the cheapest ways to make a synthetic radiograph look real.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["GRID_PRESETS", "AntiScatterGrid", "grid_preset"]


@dataclass
class AntiScatterGrid:
    """An anti-scatter grid.

    Attributes
    ----------
    ratio
        Grid ratio ``r`` (e.g. 10 for a 10:1 grid).
    strips_per_cm
        Strip frequency (lines/cm).
    primary_transmission, scatter_transmission
        ``T_p`` and ``T_s`` (defaults 0.72 and 0.15, section 9.4).
    focused
        Focused grids have angled strips; parallel grids do not and suffer cutoff at
        short SIDs regardless.
    focal_distance_mm
        Distance at which a focused grid's strips converge.
    strip_material, interspace_material
        Used for the optional Moire pattern and for reporting.
    moire
        Render the strip pattern itself. Off by default: at typical pixel pitches the
        strip frequency is near or above Nyquist, and the resulting aliasing is a real
        effect but an easily misinterpreted one.
    """

    ratio: float = 10.0
    strips_per_cm: float = 40.0
    primary_transmission: float = 0.72
    scatter_transmission: float = 0.15
    focused: bool = True
    focal_distance_mm: float = 1800.0
    strip_material: str = "Lead"
    interspace_material: str = "Aluminium"
    moire: bool = False
    enabled: bool = True

    def cutoff_factor(
        self,
        pixel_positions_mm: NDArray[np.float64],
        source_position_mm: NDArray[np.float64],
        detector_center_mm: NDArray[np.float64],
        grid_axis_mm: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        r"""Primary transmission falloff from grid misalignment.

        For a focused grid at distance :math:`d` from the source whose focal distance is
        :math:`f`, a point at lateral offset :math:`x` from the centre sees a mismatch
        between the incident ray angle :math:`\arctan(x/d)` and the strip angle
        :math:`\arctan(x/f)`. The lateral displacement of the ray across a strip of
        height :math:`h = r \cdot w` (with ``w`` the interspace width) is
        :math:`\Delta = h\,|\tan\theta_{\rm ray} - \tan\theta_{\rm strip}|`, and the
        fraction of the interspace still open is :math:`\max(0, 1 - \Delta/w)`.

        Parameters
        ----------
        grid_axis_mm
            Unit vector along which the grid *lines* run. Cutoff varies across this axis
            only, since a 1-D grid does not restrict rays travelling along the strips.
        """
        # A parallel grid's strips are all vertical, so the mismatch angle is the full
        # ray divergence angle; a focused grid's strips converge at focal_distance_mm.
        f_inv = 1.0 / max(self.focal_distance_mm, 1e-6) if self.focused else 0.0

        pos = np.asarray(pixel_positions_mm, dtype=np.float64)
        src = np.asarray(source_position_mm, dtype=np.float64)
        ctr = np.asarray(detector_center_mm, dtype=np.float64)
        axis = np.asarray(grid_axis_mm, dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)

        # Lateral offset perpendicular to the grid lines, in the detector plane.
        rel = pos - ctr
        perp = rel - (rel @ axis)[..., None] * axis
        x = np.linalg.norm(perp, axis=-1)

        d = float(np.linalg.norm(ctr - src))
        interspace_w = 10.0 / max(self.strips_per_cm, 1e-6)  # mm
        h = self.ratio * interspace_w

        delta = h * np.abs(x / max(d, 1e-6) - x * f_inv)
        return np.clip(1.0 - delta / max(interspace_w, 1e-9), 0.0, 1.0)

    def moire_pattern(
        self, shape_hw: tuple[int, int], pitch_mm: tuple[float, float], axis: int = 1
    ) -> NDArray[np.float64]:
        """Multiplicative strip pattern, if :attr:`moire` is enabled.

        The pattern is sampled at pixel centres, so when the strip frequency exceeds the
        pixel Nyquist frequency it aliases -- which is exactly how Moire artefacts arise
        on real digital systems.
        """
        if not self.moire:
            return np.ones(shape_hw, dtype=np.float64)
        h, w = shape_hw
        du, dv = pitch_mm
        n = w if axis == 1 else h
        pitch = du if axis == 1 else dv
        coords = (np.arange(n, dtype=np.float64) + 0.5) * pitch  # mm
        # Duty cycle: strips occupy a small fraction of each period.
        period_mm = 10.0 / max(self.strips_per_cm, 1e-6)
        phase = np.mod(coords, period_mm) / period_mm
        strip_frac = 0.15
        line = np.where(phase < strip_frac, 1.0 - 0.85, 1.0)
        # Renormalise so the mean transmission is unchanged (T_p already accounts for it).
        line = line / line.mean()
        return np.tile(line[None, :], (h, 1)) if axis == 1 else np.tile(line[:, None], (1, w))

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return {
            "ratio": self.ratio,
            "strips_per_cm": self.strips_per_cm,
            "primary_transmission": self.primary_transmission,
            "scatter_transmission": self.scatter_transmission,
            "focused": self.focused,
            "focal_distance_mm": self.focal_distance_mm,
            "strip_material": self.strip_material,
            "interspace_material": self.interspace_material,
            "moire": self.moire,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AntiScatterGrid:
        """Inverse of :meth:`to_dict`."""
        return cls(
            ratio=float(d.get("ratio", 10.0)),
            strips_per_cm=float(d.get("strips_per_cm", 40.0)),
            primary_transmission=float(d.get("primary_transmission", 0.72)),
            scatter_transmission=float(d.get("scatter_transmission", 0.15)),
            focused=bool(d.get("focused", True)),
            focal_distance_mm=float(d.get("focal_distance_mm", 1800.0)),
            strip_material=str(d.get("strip_material", "Lead")),
            interspace_material=str(d.get("interspace_material", "Aluminium")),
            moire=bool(d.get("moire", False)),
            enabled=bool(d.get("enabled", True)),
        )


GRID_PRESETS: dict[str, AntiScatterGrid] = {
    "none": AntiScatterGrid(enabled=False, primary_transmission=1.0, scatter_transmission=1.0),
    "8:1": AntiScatterGrid(ratio=8.0, strips_per_cm=40.0, primary_transmission=0.74,
                           scatter_transmission=0.20),
    "10:1": AntiScatterGrid(ratio=10.0, strips_per_cm=40.0, primary_transmission=0.72,
                            scatter_transmission=0.15),
    "12:1": AntiScatterGrid(ratio=12.0, strips_per_cm=44.0, primary_transmission=0.70,
                            scatter_transmission=0.12),
}


def grid_preset(name: str) -> AntiScatterGrid | None:
    """Look up a grid preset; ``"none"`` returns ``None``."""
    if name in ("none", "None", None):
        return None
    if name not in GRID_PRESETS:
        raise KeyError(f"unknown grid {name!r}. Available: {', '.join(GRID_PRESETS)}")
    return GRID_PRESETS[name]
