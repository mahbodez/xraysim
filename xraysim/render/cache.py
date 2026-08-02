"""Render cache and invalidation graph (specification section 7.3).

This is the machinery that makes the two-pass split pay off. The table it implements:

===============================================  =========================
Change                                           Invalidates
===============================================  =========================
Object transform, add/remove, mesh edit          Pass A
Material *assignment* or priority                Pass A
Detector position/orientation/size/pixel count   Pass A
Source position                                  Pass A
Material *composition*                           Pass B  (mu changes)
Material *density*                               Pass A  (Lambda changes)
kVp, filtration, mAs, spectrum                   Pass B
Detector material/thickness/response, MTF, grid  Pass B or post
Noise seed, post-processing                      Post only
===============================================  =========================

Note the split on material density versus composition. They arrive as *separate* events
(:class:`~xraysim.core.events.ChangeKind`) precisely so that editing an elemental
composition in the Material Editor does not trigger a geometry re-render. Implementing
dirty flags at object granularity instead of field granularity would silently undo that,
and the symptom -- "the material editor is slow" -- would not obviously point at the
cause.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from xraysim.core.events import ChangeKind, SceneChanged
from xraysim.core.logging_config import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene
    from xraysim.render.aov import AOVSet
    from xraysim.render.mpi import MPIBins

__all__ = ["INVALIDATION_TABLE", "DirtyLevel", "RenderCache"]

logger = get_logger(__name__)


class DirtyLevel(enum.IntEnum):
    """How much of the pipeline a change invalidates. Ordered: higher subsumes lower."""

    CLEAN = 0
    POST = 1
    """Noise seed, cosmetic processing. Reuse Pass A and Pass B."""

    SPECTRAL = 2
    """kVp, filtration, mAs, material composition, detector response. Reuse Pass A."""

    GEOMETRY = 3
    """Anything that moves, adds, removes or rescales matter. Re-run everything."""


INVALIDATION_TABLE: dict[ChangeKind, DirtyLevel] = {
    # ---- geometry pass ----
    ChangeKind.OBJECT_ADDED: DirtyLevel.GEOMETRY,
    ChangeKind.OBJECT_REMOVED: DirtyLevel.GEOMETRY,
    ChangeKind.OBJECT_TRANSFORM: DirtyLevel.GEOMETRY,
    ChangeKind.OBJECT_GEOMETRY: DirtyLevel.GEOMETRY,
    ChangeKind.MATERIAL_ASSIGNMENT: DirtyLevel.GEOMETRY,
    ChangeKind.OBJECT_PRIORITY: DirtyLevel.GEOMETRY,
    ChangeKind.OBJECT_VISIBILITY: DirtyLevel.GEOMETRY,
    ChangeKind.DETECTOR_GEOMETRY: DirtyLevel.GEOMETRY,
    ChangeKind.SOURCE_POSITION: DirtyLevel.GEOMETRY,
    # Density scales Lambda itself, so it is a geometry-pass change even though it lives
    # on the same object as composition.
    ChangeKind.MATERIAL_DENSITY: DirtyLevel.GEOMETRY,
    # ---- spectral pass ----
    ChangeKind.MATERIAL_COMPOSITION: DirtyLevel.SPECTRAL,
    ChangeKind.SOURCE_SPECTRUM: DirtyLevel.SPECTRAL,
    ChangeKind.DETECTOR_RESPONSE: DirtyLevel.SPECTRAL,
    # ---- post only ----
    ChangeKind.NOISE_SEED: DirtyLevel.POST,
    ChangeKind.POSTPROCESS: DirtyLevel.POST,
    # ---- no render impact ----
    ChangeKind.SELECTION: DirtyLevel.CLEAN,
    ChangeKind.NAME: DirtyLevel.CLEAN,
    ChangeKind.SCENE_LOADED: DirtyLevel.GEOMETRY,
}


@dataclass
class RenderCache:
    """Caches Pass A and Pass B results and tracks what is stale.

    Subscribe :meth:`on_scene_changed` to a scene's ``changed`` signal and the cache
    maintains itself.
    """

    aovs: AOVSet | None = None
    spectral: Any = None
    response: Any = None
    dirty: DirtyLevel = DirtyLevel.GEOMETRY
    dirty_nodes: set[str] = field(default_factory=set)
    key: tuple[Any, ...] | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ signals
    def on_scene_changed(self, event: SceneChanged) -> None:
        """Scene change listener. Raises the dirty level; never lowers it."""
        level = INVALIDATION_TABLE.get(event.kind, DirtyLevel.GEOMETRY)
        if level > self.dirty:
            self.dirty = level
        if event.node_id:
            self.dirty_nodes.add(event.node_id)
        logger.debug("cache: %s -> dirty=%s", event.kind.name, self.dirty.name)

    def invalidate(self, level: DirtyLevel = DirtyLevel.GEOMETRY) -> None:
        """Force a dirty level."""
        if level > self.dirty:
            self.dirty = level

    def mark_clean(self) -> None:
        """Called after a full render."""
        self.dirty = DirtyLevel.CLEAN
        self.dirty_nodes.clear()

    # ------------------------------------------------------------------ queries
    @property
    def needs_geometry(self) -> bool:
        """True when Pass A must run."""
        return self.dirty >= DirtyLevel.GEOMETRY or self.aovs is None

    @property
    def needs_spectral(self) -> bool:
        """True when Pass B must run."""
        return self.dirty >= DirtyLevel.SPECTRAL or self.spectral is None

    @property
    def needs_post(self) -> bool:
        """True when the detector/post chain must re-run."""
        return self.dirty >= DirtyLevel.POST or self.response is None

    def geometry_key(
        self,
        scene: Scene,
        shape_hw: tuple[int, int],
        subsamples: int,
        mpi_bins: MPIBins | None = None,
    ) -> tuple[Any, ...]:
        """Key describing everything Pass A depends on.

        Used to detect that a *different* render was requested (a resolution change, say)
        even when no scene change event fired.

        The MPI depth bins belong here rather than in a second, parallel check: they are a
        genuine Pass-A input, so turning MPI on, changing ``n_planes`` or moving a fixed
        span must re-run the geometry pass through the same mechanism everything else
        uses. ``None`` keys as ``None``, so an ordinary render's key is unchanged and
        caches created before MPI existed still match.
        """
        parts: list[Any] = [shape_hw, subsamples, len(scene.materials)]
        if mpi_bins is not None:
            parts.append(
                (
                    mpi_bins.n_planes,
                    round(float(mpi_bins.z_edges_mm[0]), 6),
                    round(float(mpi_bins.z_edges_mm[-1]), 6),
                    tuple(np.round(mpi_bins.axis_world, 8)),
                )
            )
        src = scene.source_node
        det = scene.detector_node
        if src is not None:
            parts.append(tuple(np.round(src.transform.translation, 6)))
        if det is not None and det.detector is not None:
            parts.append(tuple(np.round(det.transform.translation, 6)))
            parts.append(tuple(np.round(det.transform.rotation, 8)))
            parts.append(det.detector.geometry.size_mm)
            parts.append(det.detector.geometry.pixels)
        for node in scene.nodes:
            if node.kind.value in ("mesh", "volume"):
                parts.append(
                    (
                        node.node_id,
                        node.visible,
                        node.renderable,
                        node.priority,
                        getattr(node, "material_index", -1),
                        tuple(np.round(node.transform.translation, 6)),
                        tuple(np.round(node.transform.rotation, 8)),
                        tuple(np.round(node.transform.scale, 8)),
                    )
                )
        for material in scene.materials:
            parts.append((material.name, material.density))
        return tuple(parts)

    def check_geometry_key(
        self,
        scene: Scene,
        shape_hw: tuple[int, int],
        subsamples: int,
        mpi_bins: MPIBins | None = None,
    ) -> None:
        """Invalidate Pass A if the geometry key changed since the last render."""
        key = self.geometry_key(scene, shape_hw, subsamples, mpi_bins)
        if self.key is not None and key != self.key:
            self.invalidate(DirtyLevel.GEOMETRY)
        self.key = key
