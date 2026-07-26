"""Detector: geometry, response chain, MTF, noise, grid, post-processing and scatter."""

from __future__ import annotations

from xraysim.detector.detector import Detector, DetectorGeometry
from xraysim.detector.grid import AntiScatterGrid, grid_preset
from xraysim.detector.mtf import MTFModel
from xraysim.detector.noise import NoiseModel
from xraysim.detector.postproc import PostProcessConfig

__all__ = [
    "AntiScatterGrid",
    "Detector",
    "DetectorGeometry",
    "MTFModel",
    "NoiseModel",
    "PostProcessConfig",
    "grid_preset",
]
