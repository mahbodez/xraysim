"""Cosmetic post-processing (specification section 9.5).

Real clinical radiographs are heavily processed; a physically perfect primary image still
will not look like a PACS image. This chain closes that gap -- and it is **non-physical /
appearance only**, which the UI must say and which every sidecar records.

Order:

1. Log transform / signal-to-density conversion
2. Multi-scale contrast enhancement (Laplacian pyramid, per-level gain)
3. Unsharp masking
4. Dynamic range compression (soft-shoulder tone curve)
5. Window/level, output bit depth

**Every parameter is written to the output sidecar.** If these images ever train a model,
undocumented cosmetic processing is a silent confound: two datasets rendered with
identical physics and different tone curves are not the same dataset, and nothing in the
pixels says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.detector.mtf import gaussian_blur

__all__ = ["PostProcessConfig", "PostProcessResult", "apply_postprocessing"]


@dataclass
class PostProcessConfig:
    """Cosmetic processing parameters. Serialised in full to the sidecar.

    Attributes
    ----------
    log_transform
        Convert detector signal to an optical-density-like scale. Radiographs are
        conventionally displayed this way, and it is what makes soft tissue and bone
        visible in the same image.
    invert
        Display convention: dense structures bright (radiographic positive).
    pyramid_gains
        Per-level gain for the Laplacian pyramid, coarse level last. Values above 1 boost
        that spatial-frequency band.
    unsharp_radius_px, unsharp_amount
        Classic unsharp mask.
    shoulder
        Strength of the soft-shoulder tone curve, 0 disables.
    window, level
        Display window in normalised units after the above; ``None`` auto-windows to the
        1st-99th percentile.
    output_bit_depth
        Bit depth of the returned image.
    """

    enabled: bool = True
    log_transform: bool = True
    invert: bool = True
    pyramid_levels: int = 4
    pyramid_gains: tuple[float, ...] = (1.0, 1.25, 1.35, 1.15)
    unsharp_radius_px: float = 2.0
    unsharp_amount: float = 0.35
    shoulder: float = 0.35
    window: float | None = None
    level: float | None = None
    output_bit_depth: int = 12
    clip_percentiles: tuple[float, float] = (0.5, 99.5)

    def to_dict(self) -> dict[str, Any]:
        """Complete record for the sidecar (section 9.5)."""
        return {
            "enabled": self.enabled,
            "log_transform": self.log_transform,
            "invert": self.invert,
            "pyramid_levels": self.pyramid_levels,
            "pyramid_gains": list(self.pyramid_gains),
            "unsharp_radius_px": self.unsharp_radius_px,
            "unsharp_amount": self.unsharp_amount,
            "shoulder": self.shoulder,
            "window": self.window,
            "level": self.level,
            "output_bit_depth": self.output_bit_depth,
            "clip_percentiles": list(self.clip_percentiles),
            "_warning": "non-physical, appearance only (specification section 9.5)",
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PostProcessConfig:
        """Inverse of :meth:`to_dict`."""
        return cls(
            enabled=bool(d.get("enabled", True)),
            log_transform=bool(d.get("log_transform", True)),
            invert=bool(d.get("invert", True)),
            pyramid_levels=int(d.get("pyramid_levels", 4)),
            pyramid_gains=tuple(d.get("pyramid_gains", (1.0, 1.25, 1.35, 1.15))),
            unsharp_radius_px=float(d.get("unsharp_radius_px", 2.0)),
            unsharp_amount=float(d.get("unsharp_amount", 0.35)),
            shoulder=float(d.get("shoulder", 0.35)),
            window=d.get("window"),
            level=d.get("level"),
            output_bit_depth=int(d.get("output_bit_depth", 12)),
            clip_percentiles=tuple(d.get("clip_percentiles", (0.5, 99.5))),
        )


@dataclass
class PostProcessResult:
    """Processed image plus the log of what was done to it."""

    image: NDArray[np.float64]
    stages: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)


def _downsample(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Blur then decimate by 2 (Gaussian pyramid reduce)."""
    blurred = gaussian_blur(a, 1.0)
    return blurred[::2, ::2]


def _upsample(a: NDArray[np.float64], shape: tuple[int, int]) -> NDArray[np.float64]:
    """Nearest-neighbour expand to ``shape``, then smooth (pyramid expand)."""
    h, w = shape
    out = np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)
    out = out[:h, :w]
    if out.shape != shape:  # odd dimensions
        pad_h = h - out.shape[0]
        pad_w = w - out.shape[1]
        out = np.pad(out, ((0, max(pad_h, 0)), (0, max(pad_w, 0))), mode="edge")[:h, :w]
    return gaussian_blur(out, 1.0)


def _laplacian_enhance(
    image: NDArray[np.float64], levels: int, gains: tuple[float, ...]
) -> NDArray[np.float64]:
    """Multi-scale contrast enhancement via a Laplacian pyramid.

    Each band is scaled by its gain and the pyramid is collapsed. This is the mechanism
    behind vendor "tissue equalisation" processing: it lifts low-contrast detail in thick
    regions without blowing out the lungs.
    """
    if levels < 1:
        return image
    current = image
    laplacians: list[NDArray[np.float64]] = []
    shapes: list[tuple[int, int]] = []
    for _ in range(levels):
        if min(current.shape) < 8:
            break
        shapes.append((current.shape[0], current.shape[1]))
        down = _downsample(current)
        up = _upsample(down, (current.shape[0], current.shape[1]))
        laplacians.append(current - up)
        current = down

    out = current
    for i in range(len(laplacians) - 1, -1, -1):
        gain = gains[i] if i < len(gains) else 1.0
        out = _upsample(out, shapes[i]) + gain * laplacians[i]
    return out


def apply_postprocessing(
    image: NDArray[np.float64], config: PostProcessConfig | None = None
) -> PostProcessResult:
    """Run the cosmetic chain. Returns the image and a full record of the stages."""
    cfg = config or PostProcessConfig()
    stages: list[str] = []
    out = np.asarray(image, dtype=np.float64)

    if not cfg.enabled:
        return PostProcessResult(image=out.copy(), stages=["disabled"], config=cfg.to_dict())

    # ---- 1. log transform -----------------------------------------------------
    if cfg.log_transform:
        floor = max(float(np.percentile(out[out > 0], 0.01)) if np.any(out > 0) else 1.0, 1e-6)
        out = np.log10(np.maximum(out, floor) / floor)
        stages.append(f"log10(signal/{floor:.4g})")

    if cfg.invert:
        out = out.max() - out
        stages.append("invert (dense structures bright)")

    # Normalise to 0..1 so the later stages have scale-free parameters.
    lo, hi = np.percentile(out, cfg.clip_percentiles)
    if hi - lo < 1e-12:
        hi = lo + 1.0
    out = np.clip((out - lo) / (hi - lo), 0.0, 1.0)
    stages.append(
        f"normalise(p{cfg.clip_percentiles[0]}={lo:.4g}, "
        f"p{cfg.clip_percentiles[1]}={hi:.4g})"
    )

    # ---- 2. multi-scale contrast ---------------------------------------------
    if cfg.pyramid_levels > 0 and any(g != 1.0 for g in cfg.pyramid_gains):
        out = _laplacian_enhance(out, cfg.pyramid_levels, cfg.pyramid_gains)
        stages.append(f"laplacian_pyramid(levels={cfg.pyramid_levels}, gains={cfg.pyramid_gains})")

    # ---- 3. unsharp mask ------------------------------------------------------
    if cfg.unsharp_amount > 0.0 and cfg.unsharp_radius_px > 0.0:
        blurred = gaussian_blur(out, cfg.unsharp_radius_px)
        out = out + cfg.unsharp_amount * (out - blurred)
        stages.append(
            f"unsharp(radius={cfg.unsharp_radius_px:.2f}px, amount={cfg.unsharp_amount:.2f})"
        )

    # ---- 4. dynamic range compression ----------------------------------------
    if cfg.shoulder > 0.0:
        # Soft shoulder: s-curve that compresses the extremes and keeps the midtones
        # roughly linear, mimicking a film characteristic curve.
        x = np.clip(out, 0.0, 1.0)
        out = x + cfg.shoulder * (x * x * (3.0 - 2.0 * x) - x)
        stages.append(f"shoulder(strength={cfg.shoulder:.2f})")

    # ---- 5. window/level and output bit depth --------------------------------
    if cfg.window is not None and cfg.level is not None:
        lo_w = cfg.level - 0.5 * cfg.window
        out = np.clip((out - lo_w) / max(cfg.window, 1e-9), 0.0, 1.0)
        stages.append(f"window_level(w={cfg.window:.3f}, l={cfg.level:.3f})")
    else:
        out = np.clip(out, 0.0, 1.0)

    max_val = (1 << cfg.output_bit_depth) - 1
    out = np.floor(out * max_val)
    stages.append(f"quantise({cfg.output_bit_depth} bit)")

    return PostProcessResult(image=out, stages=stages, config=cfg.to_dict())
