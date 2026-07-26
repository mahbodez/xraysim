"""X-ray source: spectrum, focal spot, heel effect and collimation."""

from __future__ import annotations

from xraysim.source.collimator import Collimator
from xraysim.source.focal_spot import FocalSpot, focal_spot_preset
from xraysim.source.source import XRaySource

__all__ = ["Collimator", "FocalSpot", "XRaySource", "focal_spot_preset"]
