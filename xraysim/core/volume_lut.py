"""HU -> tissue colour lookup tables for the voxel preview (spec v2 section 3).

This is a **lookup table**, in the manner of 3D Slicer's volume presets, and deliberately
not a transfer function. There is no gradient magnitude, no lighting term and no opacity
correction for step size: the user names an HU range, gives it a colour, and that is the
whole model. A physically-motivated transfer function would invite exactly the confusion
section 0.4 forbids -- that the viewport preview is some kind of render. It is not; a
corner badge says so on screen whenever a volume is drawn as anything but a bounding box.

Bands are ordered and non-overlapping. Between them the sampler **interpolates**: the
colour and opacity are exact at each band's centre and ramp linearly to the neighbouring
band's centre. Hard steps at the boundaries were the first design and were rejected --
CT tissue boundaries are not sharp in the data either, and a stepped LUT turns the
partial-volume voxels at every lung/soft-tissue interface into a visible contour that
looks like a segmentation result rather than what it is.

This module never imports Qt, moderngl, or anything outside numpy: validation test V14
requires ``import xraysim`` to work with nothing but numpy present.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "CUSTOM_LUT_NAME",
    "LUT_PRESETS",
    "TissueBand",
    "VolumeLUT",
    "bands_from_records",
    "bands_to_records",
    "preset_names",
    "resolve_lut",
]

CUSTOM_LUT_NAME = "Custom"
"""The preset name that means "use ``viewport.volume.lut_bands`` verbatim"."""


def _rgb01(color: str) -> tuple[float, float, float]:
    """``#rrggbb`` to a 0..1 triple. Raises on anything else."""
    text = str(color).strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"{color!r} is not a #rrggbb colour")
    try:
        return tuple(int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError as exc:
        raise ValueError(f"{color!r} is not a #rrggbb colour") from exc


@dataclass(frozen=True)
class TissueBand:
    """One HU interval and the colour it is drawn in.

    Attributes
    ----------
    name
        Human-readable tissue name. Shown in the editor; never used as a key.
    hu_min, hu_max
        Closed HU interval. ``hu_min < hu_max``.
    color
        ``#rrggbb``.
    opacity
        0..1, multiplied by ``viewport.volume.opacity_scale`` at draw time.
    """

    name: str
    hu_min: float
    hu_max: float
    color: str
    opacity: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.hu_min) or not np.isfinite(self.hu_max):
            raise ValueError(f"band {self.name!r} has a non-finite HU bound")
        if self.hu_min >= self.hu_max:
            raise ValueError(
                f"band {self.name!r}: hu_min ({self.hu_min}) must be below "
                f"hu_max ({self.hu_max})"
            )
        _rgb01(self.color)
        if not 0.0 <= self.opacity <= 1.0:
            raise ValueError(f"band {self.name!r}: opacity {self.opacity} is outside 0..1")

    @property
    def hu_center(self) -> float:
        """Midpoint of the interval -- where this band's colour is exact."""
        return 0.5 * (self.hu_min + self.hu_max)

    @property
    def rgb(self) -> tuple[float, float, float]:
        """The colour as a 0..1 triple."""
        return _rgb01(self.color)

    def to_record(self) -> dict[str, Any]:
        """JSON-friendly form, as stored in ``viewport.volume.lut_bands``."""
        return {
            "name": self.name,
            "hu_min": float(self.hu_min),
            "hu_max": float(self.hu_max),
            "color": str(self.color).lower(),
            "opacity": float(self.opacity),
        }

    @classmethod
    def from_record(cls, record: Any) -> TissueBand:
        """Inverse of :meth:`to_record`, tolerant of missing optional keys."""
        if not isinstance(record, dict):
            raise ValueError(f"band record must be a mapping, got {record!r}")
        return cls(
            name=str(record.get("name", "Band")),
            hu_min=float(record["hu_min"]),
            hu_max=float(record["hu_max"]),
            color=str(record.get("color", "#ffffff")),
            opacity=float(record.get("opacity", 1.0)),
        )


@dataclass(frozen=True)
class VolumeLUT:
    """An ordered, non-overlapping set of :class:`TissueBand`.

    Sampling is piecewise linear between band *centres*. Below the first centre and above
    the last, the end band's colour and opacity are held -- clamping rather than fading to
    transparent, so that a volume whose HU range runs past the table does not develop a
    hole where its densest part is.
    """

    name: str
    bands: tuple[TissueBand, ...]

    def __post_init__(self) -> None:
        if not self.bands:
            raise ValueError(f"LUT {self.name!r} has no bands")
        for a, b in zip(self.bands, self.bands[1:]):
            if b.hu_min < a.hu_max:
                raise ValueError(
                    f"LUT {self.name!r}: band {b.name!r} starts at {b.hu_min} HU, "
                    f"inside {a.name!r} which ends at {a.hu_max} HU. Bands must be "
                    "ordered and non-overlapping."
                )

    # ------------------------------------------------------------------ sampling
    @property
    def hu_range(self) -> tuple[float, float]:
        """The HU interval the bands span."""
        return float(self.bands[0].hu_min), float(self.bands[-1].hu_max)

    def sample(self, hu: Any) -> NDArray[np.float32]:
        """Colour and opacity for an array of HU values.

        Returns ``(..., 4)`` float32 RGBA with the input's leading shape. Opacity is the
        band opacity alone; ``viewport.volume.opacity_scale`` is applied by the caller so
        that changing it does not force the table to be rebuilt.
        """
        values = np.asarray(hu, dtype=np.float64)
        centers = np.array([b.hu_center for b in self.bands], dtype=np.float64)
        colors = np.array([b.rgb for b in self.bands], dtype=np.float64)
        alphas = np.array([b.opacity for b in self.bands], dtype=np.float64)

        out = np.empty((*values.shape, 4), dtype=np.float32)
        # np.interp clamps to the end values outside the control points, which is the
        # hold-the-end-band behaviour documented above -- no special-casing needed.
        for channel in range(3):
            out[..., channel] = np.interp(values, centers, colors[:, channel])
        out[..., 3] = np.interp(values, centers, alphas)
        return out

    def to_texture(
        self, hu_min: float | None = None, hu_max: float | None = None, size: int = 256
    ) -> NDArray[np.float32]:
        """A ``(size, 4)`` float32 RGBA ramp across an HU range.

        Defaults to the LUT's own span. Used for the editor's preview strip; the viewport
        builds its GL texture indexed by *density* instead, because that is what a
        :class:`~xraysim.core.nodes.VolumeNode` actually stores.
        """
        lo, hi = self.hu_range
        lo = float(lo if hu_min is None else hu_min)
        hi = float(hi if hu_max is None else hu_max)
        if hi <= lo:
            hi = lo + 1.0
        return self.sample(np.linspace(lo, hi, max(int(size), 2)))

    # ------------------------------------------------------------------ editing
    def with_bands(self, bands: Any) -> VolumeLUT:
        """A copy carrying different bands, named :data:`CUSTOM_LUT_NAME`.

        Editing a shipped preset produces a custom table rather than mutating the preset:
        the presets are module-level singletons and one edited scene would otherwise
        change what every later scene means by "CT-Bone".
        """
        return VolumeLUT(name=CUSTOM_LUT_NAME, bands=tuple(bands))

    def renamed(self, name: str) -> VolumeLUT:
        """A copy under a different name."""
        return replace(self, name=str(name))

    def to_records(self) -> list[dict[str, Any]]:
        """The bands as the list of dicts stored in ``viewport.volume.lut_bands``."""
        return bands_to_records(self.bands)


# --------------------------------------------------------------------------- records
def bands_to_records(bands: Any) -> list[dict[str, Any]]:
    """Bands to the JSON-friendly list a ``Kind.LIST`` setting holds."""
    return [b.to_record() for b in bands]


def bands_from_records(records: Any) -> tuple[TissueBand, ...]:
    """Inverse of :func:`bands_to_records`, sorted and validated.

    Records arrive from a scene file or a preferences import, so they are ordered here
    rather than trusted: an out-of-order list is a plausible hand edit, and sorting it is
    a better answer than refusing to open the scene.
    """
    bands = [TissueBand.from_record(r) for r in (records or ())]
    return tuple(sorted(bands, key=lambda b: b.hu_min))


# --------------------------------------------------------------------------- presets
# Colours are the conventional radiological ones -- bone ivory, fat yellow, muscle
# red-brown -- rather than a perceptual ramp. Recognising tissue at a glance is the whole
# job here, and a viewer already knows what these look like.
_AIR = TissueBand("Air", -1024.0, -950.0, "#0b0e12", 0.0)

LUT_PRESETS: dict[str, VolumeLUT] = {
    "CT-Air-Lung": VolumeLUT(
        name="CT-Air-Lung",
        bands=(
            _AIR,
            TissueBand("Lung parenchyma", -950.0, -600.0, "#d98d7a", 0.10),
            TissueBand("Airway wall", -600.0, -250.0, "#e8b39c", 0.22),
            TissueBand("Soft tissue", -250.0, 200.0, "#b4675e", 0.06),
            TissueBand("Bone", 200.0, 3000.0, "#f2ead6", 0.35),
        ),
    ),
    "CT-Soft-Tissue": VolumeLUT(
        name="CT-Soft-Tissue",
        bands=(
            _AIR,
            TissueBand("Lung", -950.0, -200.0, "#3a2f2c", 0.02),
            TissueBand("Fat", -200.0, -30.0, "#e3d08a", 0.30),
            TissueBand("Muscle", -30.0, 90.0, "#b4675e", 0.65),
            TissueBand("Vessel / contrast", 90.0, 300.0, "#a52a2a", 0.75),
            TissueBand("Bone", 300.0, 3000.0, "#f2ead6", 0.45),
        ),
    ),
    "CT-Bone": VolumeLUT(
        name="CT-Bone",
        bands=(
            _AIR,
            TissueBand("Soft tissue", -950.0, 150.0, "#8a5c55", 0.03),
            TissueBand("Spongiosa", 150.0, 500.0, "#e8dcbc", 0.45),
            TissueBand("Cortical bone", 500.0, 1800.0, "#fffaf0", 0.90),
            TissueBand("Metal", 1800.0, 3000.0, "#c8ccdc", 1.00),
        ),
    ),
    "CT-All": VolumeLUT(
        name="CT-All",
        bands=(
            _AIR,
            TissueBand("Lung", -950.0, -400.0, "#d98d7a", 0.08),
            TissueBand("Fat", -400.0, -30.0, "#e3d08a", 0.25),
            TissueBand("Soft tissue", -30.0, 120.0, "#b4675e", 0.45),
            TissueBand("Spongiosa", 120.0, 400.0, "#e8dcbc", 0.60),
            TissueBand("Cortical bone", 400.0, 3000.0, "#fffaf0", 0.85),
        ),
    ),
}
"""Shipped presets. ``Custom`` is not here: it means "read ``lut_bands`` instead"."""


def preset_names() -> tuple[str, ...]:
    """Preset names plus ``Custom``, in the order the settings enum offers them."""
    return (*LUT_PRESETS, CUSTOM_LUT_NAME)


def resolve_lut(preset: str, bands: Any = ()) -> VolumeLUT:
    """The table named by ``viewport.volume.lut_preset``.

    ``Custom`` builds from ``bands``; an empty custom list falls back to ``CT-All``
    rather than raising, because a LUT with no bands cannot be drawn and a scene that
    happens to contain one should still open.
    """
    if preset != CUSTOM_LUT_NAME:
        shipped = LUT_PRESETS.get(preset)
        if shipped is not None:
            return shipped
        return LUT_PRESETS["CT-All"]
    parsed = bands_from_records(bands)
    if not parsed:
        return LUT_PRESETS["CT-All"]
    return VolumeLUT(name=CUSTOM_LUT_NAME, bands=parsed)
