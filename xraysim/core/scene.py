"""The scene graph (specification sections 1, 10.4 and 11.1).

A :class:`Scene` owns objects, the material table, a source and a detector, and emits
typed change signals that the render cache subscribes to (section 7.3).

Mutation policy
---------------
The GUI must never mutate a scene directly -- every change goes through a
:class:`~xraysim.core.commands.Command` on the
:class:`~xraysim.core.commands.CommandStack` (section 10.4). The plain mutators here are
what commands are built from, and what the headless API uses directly; scripts have no
undo stack to corrupt.

This module never imports Qt (validation test V14).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.events import ChangeKind, SceneChanged, Signal
from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import DetectorNode, MeshNode, Node, SourceNode, VolumeNode
from xraysim.core.transform import Transform, look_at_rotation
from xraysim.materials.database import MaterialDatabase
from xraysim.materials.material import Material

__all__ = ["SCENE_FORMAT_VERSION", "VIEW_DIRECTIONS", "Scene"]

logger = get_logger(__name__)

SCENE_FORMAT_VERSION = 2
"""Scene-file schema version.

* 1 -- original format.
* 2 -- adds the scene-tier ``settings`` block (spec v2 section 5.1) and the pivot
  fields ``pivot_offset`` on every node (section 7.1). Version 1 files load unchanged:
  a missing ``settings`` block is empty, and a missing pivot offset is the identity.
"""


# Standard radiographic projections as (source-to-detector direction, detector up).
# The scene convention is LPS: +X patient left, +Y patient posterior, +Z patient superior.
# A PA projection therefore travels from posterior (+Y) to anterior (-Y).
VIEW_DIRECTIONS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "PA": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "AP": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "LATERAL": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "LAT": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "RLAT": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "AXIAL": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
}


class Scene:
    """A complete radiographic scene."""

    def __init__(self, materials: MaterialDatabase | None = None) -> None:
        self.materials: MaterialDatabase = materials or MaterialDatabase()
        self._nodes: dict[str, Node] = {}
        self._order: list[str] = []
        self.changed: Signal = Signal()
        self.name: str = "untitled"
        self.source_path: Path | None = None
        self.metadata: dict[str, Any] = {}
        self.settings: dict[str, Any] = {}
        """Scene-tier settings, flat ``{dotted path: value}`` (spec v2 section 5.1).

        Viewport display state, crop boxes, transfer functions and any preference the
        scene *overrides*. Held as plain data rather than as a live settings store so
        that a ``Scene`` stays a pure data object: the GUI syncs this into
        :data:`~xraysim.core.settings.Layer.SCENE` when a scene is opened, and back out
        when it is saved.
        """

    # ------------------------------------------------------------------ container
    def __len__(self) -> int:
        return len(self._nodes)

    def __iter__(self) -> Iterator[Node]:
        return (self._nodes[i] for i in self._order)

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._nodes

    def __getitem__(self, node_id: str) -> Node:
        return self._nodes[node_id]

    @property
    def nodes(self) -> list[Node]:
        """All nodes, in insertion order."""
        return [self._nodes[i] for i in self._order]

    def get(self, node_id: str) -> Node | None:
        """Node by id, or ``None``."""
        return self._nodes.get(node_id)

    def find(self, name: str) -> Node | None:
        """First node with the given display name."""
        for node in self:
            if node.name == name:
                return node
        return None

    def nodes_of_type(self, cls: type) -> list[Node]:
        """All nodes of a given class, in insertion order."""
        return [n for n in self if isinstance(n, cls)]

    @property
    def meshes(self) -> list[MeshNode]:
        """Mesh nodes."""
        return [n for n in self if isinstance(n, MeshNode)]

    @property
    def volumes(self) -> list[VolumeNode]:
        """Volume nodes."""
        return [n for n in self if isinstance(n, VolumeNode)]

    @property
    def renderable_meshes(self) -> list[MeshNode]:
        """Mesh nodes that participate in the X-ray pass."""
        return [n for n in self.meshes if n.visible and n.renderable and n.n_triangles > 0]

    @property
    def renderable_volumes(self) -> list[VolumeNode]:
        """Volume nodes that participate in the X-ray pass."""
        return [n for n in self.volumes if n.visible and n.renderable and n.density.size > 0]

    @property
    def source_node(self) -> SourceNode | None:
        """The first source node, if any."""
        nodes = [n for n in self if isinstance(n, SourceNode)]
        return nodes[0] if nodes else None

    @property
    def detector_node(self) -> DetectorNode | None:
        """The first detector node, if any."""
        nodes = [n for n in self if isinstance(n, DetectorNode)]
        return nodes[0] if nodes else None

    # ------------------------------------------------------------------ mutation
    def add_node(self, node: Node, *, notify: bool = True) -> Node:
        """Insert a node. Invalidates the geometry pass."""
        if node.node_id in self._nodes:
            raise ValueError(f"node id {node.node_id!r} already present")
        self._nodes[node.node_id] = node
        self._order.append(node.node_id)
        if notify:
            self.changed.emit(SceneChanged(ChangeKind.OBJECT_ADDED, node.node_id))
        return node

    def remove_node(self, node_id: str, *, notify: bool = True) -> Node:
        """Remove a node by id and return it."""
        node = self._nodes.pop(node_id)
        self._order.remove(node_id)
        if notify:
            self.changed.emit(SceneChanged(ChangeKind.OBJECT_REMOVED, node_id))
        return node

    def set_transform(self, node_id: str, transform: Transform, *, notify: bool = True) -> None:
        """Replace a node's transform. Invalidates the geometry pass."""
        self._nodes[node_id].transform = transform
        if notify:
            self.changed.emit(
                SceneChanged(ChangeKind.OBJECT_TRANSFORM, node_id, fields=("transform",))
            )

    def set_priority(self, node_id: str, priority: int, *, notify: bool = True) -> None:
        """Set a node's overlap priority (section 6.3)."""
        self._nodes[node_id].priority = priority
        if notify:
            self.changed.emit(
                SceneChanged(ChangeKind.OBJECT_PRIORITY, node_id, fields=("priority",))
            )

    def set_material(self, node_id: str, material: Material | str, *, notify: bool = True) -> None:
        """Assign a material to a mesh node."""
        node = self._nodes[node_id]
        if not isinstance(node, MeshNode):
            raise TypeError(f"node {node_id!r} is not a mesh; only meshes carry one material")
        node.material_index = self.materials.ensure(material)
        if notify:
            self.changed.emit(
                SceneChanged(ChangeKind.MATERIAL_ASSIGNMENT, node_id, fields=("material_index",))
            )

    def update_material(
        self,
        index: int,
        *,
        composition: dict[str, float] | None = None,
        density: float | None = None,
        notify: bool = True,
    ) -> None:
        """Edit a material in place, emitting *field-granular* invalidation.

        Section 7.3 splits these deliberately: composition changes ``mu/rho`` and re-runs
        only the cheap spectral pass, while density scales mass thickness and forces a
        full geometry re-render. Coalescing them into one "material changed" signal would
        throw away the main benefit of the two-pass design.
        """
        current = self.materials[index]
        updated = current
        if composition is not None:
            updated = updated.with_composition(composition)
        if density is not None:
            updated = updated.with_density(density)
        self.materials.replace(index, updated)

        if notify:
            if composition is not None:
                self.changed.emit(
                    SceneChanged(
                        ChangeKind.MATERIAL_COMPOSITION, fields=("composition",),
                        payload={"material_index": index},
                    )
                )
            if density is not None:
                self.changed.emit(
                    SceneChanged(
                        ChangeKind.MATERIAL_DENSITY, fields=("density",),
                        payload={"material_index": index},
                    )
                )

    # ------------------------------------------------------------------ builders
    def add_mesh(
        self,
        path: str | Path,
        *,
        material: str | Material | None = None,
        priority: int | None = None,
        name: str | None = None,
        scale_to_mm: float = 1.0,
        **options: Any,
    ) -> MeshNode:
        """Import a mesh file and add it (section 11.1).

        A multi-object file adds several nodes; the first is returned.
        """
        from xraysim.geometry.mesh_io import MeshImportOptions, load_mesh_file

        opts = MeshImportOptions(scale_to_mm=scale_to_mm, **options)
        nodes = load_mesh_file(path, opts)
        first: MeshNode | None = None
        for node in nodes:
            chosen = material if material is not None else node.metadata.get("material_name")
            node.material_index = self.materials.ensure(chosen or opts.default_material)
            resolved = self.materials[node.material_index]
            node.priority = resolved.priority if priority is None else priority
            if name and len(nodes) == 1:
                node.name = name
            self.add_node(node)
            first = first or node
        assert first is not None
        return first

    def add_volume(
        self,
        path: str | Path,
        *,
        hu_map: Any = None,
        name: str | None = None,
        priority: int | None = None,
        **options: Any,
    ) -> VolumeNode:
        """Import a CT volume and add it (section 11.1).

        The HU map's materials are registered in the scene material table first, so the
        material volume can be built with the correct indices.
        """
        from xraysim.geometry.hu_map import SCHNEIDER_DEFAULT
        from xraysim.geometry.volume_io import VolumeImportOptions, load_volume

        chosen_map = hu_map if hu_map is not None else SCHNEIDER_DEFAULT
        indices = {n: self.materials.ensure(n) for n in chosen_map.material_names}

        opts = VolumeImportOptions(hu_map=chosen_map, **options)
        node, _raw = load_volume(path, opts, name=name, material_indices=indices)
        # Volumes sit below meshes by default so an implant mesh overrides CT voxels
        # (section 6.3).
        node.priority = -1 if priority is None else priority
        self.add_node(node)
        return node

    def add_source(self, source: Any = None, *, name: str = "source", **kwargs: Any) -> SourceNode:
        """Add an X-ray source node."""
        from xraysim.source.source import XRaySource

        if source is None:
            source = XRaySource(**kwargs)
        elif isinstance(source, dict):
            source = XRaySource.from_dict({**source, **kwargs})
        node = SourceNode(name=name, source=source)
        self.add_node(node)
        return node

    def add_detector(
        self,
        detector: Any = None,
        *,
        name: str = "detector",
        pixels: tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> DetectorNode:
        """Add a detector node."""
        from xraysim.detector.detector import Detector

        if detector is None:
            detector = Detector(**kwargs)
        elif isinstance(detector, dict):
            detector = Detector.from_dict(detector)
        if pixels is not None:
            detector.geometry.pixels = (int(pixels[0]), int(pixels[1]))
        node = DetectorNode(name=name, detector=detector)
        self.add_node(node)
        return node

    # ------------------------------------------------------------------ geometry setup
    def place_source_detector(
        self,
        *,
        sid: float,
        view: str = "PA",
        isocenter: NDArray[np.float64] | None = None,
        sod: float | None = None,
        notify: bool = True,
    ) -> None:
        """Position the source and detector for a standard projection (section 11.1).

        Parameters
        ----------
        sid
            Source-to-image distance [mm].
        view
            One of :data:`VIEW_DIRECTIONS` (``"PA"``, ``"AP"``, ``"LATERAL"``, ...).
        isocenter
            Point the beam passes through. Defaults to the centre of the scene contents.
        sod
            Source-to-object distance [mm]; defaults to ``sid - 150``, a typical chest
            geometry. The detector sits ``sid - sod`` beyond the isocentre.
        """
        src = self.source_node
        det = self.detector_node
        if src is None or det is None:
            raise ValueError("scene needs both a source and a detector before placement")

        key = view.upper()
        if key not in VIEW_DIRECTIONS:
            raise ValueError(
                f"unknown view {view!r}; available: {', '.join(sorted(VIEW_DIRECTIONS))}"
            )
        direction, up = VIEW_DIRECTIONS[key]
        d = np.asarray(direction, dtype=np.float64)
        u = np.asarray(up, dtype=np.float64)

        center = (
            np.asarray(isocenter, dtype=np.float64) if isocenter is not None else self.center()
        )
        object_distance = sod if sod is not None else max(sid - 150.0, 0.5 * sid)

        # The beam travels along +d, so the source sits at -d from the isocentre.
        src.transform.translation = center - d * object_distance
        src.transform.rotation = look_at_rotation(d, u)

        det.transform.translation = center + d * (sid - object_distance)
        # ``look_at_rotation`` aims local -Z at its argument, so passing -d puts the
        # panel's local -Z back toward the source and its +Z downstream along the beam.
        # The renderer only uses the panel's XY plane, so the sign of the normal is a
        # display convention, not a physical one -- but it has to be stated, because
        # "the normal" is otherwise ambiguous by exactly a factor of -1.
        det.transform.rotation = look_at_rotation(-d, u)

        if notify:
            self.changed.emit(SceneChanged(ChangeKind.SOURCE_POSITION, src.node_id))
            self.changed.emit(SceneChanged(ChangeKind.DETECTOR_GEOMETRY, det.node_id))

    # ------------------------------------------------------------------ queries
    @property
    def sid_mm(self) -> float:
        """Source-to-image distance [mm]."""
        src, det = self.source_node, self.detector_node
        if src is None or det is None:
            return float("nan")
        return float(np.linalg.norm(det.transform.translation - src.transform.translation))

    @property
    def sod_mm(self) -> float:
        """Source-to-object distance [mm], measured to the centre of scene contents."""
        src = self.source_node
        if src is None:
            return float("nan")
        return float(np.linalg.norm(self.center() - src.transform.translation))

    @property
    def magnification(self) -> float:
        """Geometric magnification ``SID / SOD``."""
        sod = self.sod_mm
        if not np.isfinite(sod) or sod <= 0:
            return float("nan")
        return self.sid_mm / sod

    def bounds(
        self, *, renderable_only: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """World-space AABB of scene contents as ``(min, max)``."""
        boxes = [
            n.bounds_world()
            for n in self
            if isinstance(n, (MeshNode, VolumeNode)) and (n.visible or not renderable_only)
        ]
        if not boxes:
            return np.zeros(3), np.zeros(3)
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        return lo, hi

    def center(self) -> NDArray[np.float64]:
        """Centre of the scene contents' AABB."""
        lo, hi = self.bounds()
        return 0.5 * (lo + hi)

    # ------------------------------------------------------------------ (de)serialise
    def to_dict(self) -> dict[str, Any]:
        """Full scene record. Geometry is referenced by path, never inlined (section 1)."""
        from xraysim.core.settings.storage import unflatten

        record: dict[str, Any] = {
            "format": "xraysim-scene",
            "version": SCENE_FORMAT_VERSION,
            "name": self.name,
            "materials": self.materials.to_dict(),
            "nodes": [n.to_dict() for n in self],
            "metadata": dict(self.metadata),
        }
        if self.settings:
            record["settings"] = unflatten(self.settings)
        return record

    def describe(self) -> str:
        """Multi-line human summary, for the CLI and the log."""
        lines = [f"Scene {self.name!r}: {len(self)} node(s), {len(self.materials)} material(s)"]
        for node in self:
            lines.append(f"  [{node.kind.value:8s}] {node.name}  priority={node.priority}")
        if self.source_node and self.detector_node:
            lines.append(
                f"  SID {self.sid_mm:.1f} mm, SOD {self.sod_mm:.1f} mm, "
                f"magnification {self.magnification:.3f}"
            )
        return "\n".join(lines)
