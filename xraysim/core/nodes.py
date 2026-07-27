"""Scene graph node types.

Every node carries a stable ``node_id`` (used by commands, AOVs and object masks), a
:class:`~xraysim.core.transform.Transform`, and an integer ``priority`` used by the
overlap resolution of specification section 6.3.

The nodes hold *geometry and pose*; they never hold render state. Cached BVHs, uploaded
device buffers and mass-thickness results live in :mod:`xraysim.render.cache`, keyed by
node id, so a node can be freely copied, serialised and undone without dragging GPU
resources along.
"""

from __future__ import annotations

import enum
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.transform import Transform, look_at_rotation, quat_to_matrix

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.detector.detector import Detector
    from xraysim.source.source import XRaySource

__all__ = [
    "DetectorNode",
    "MeshNode",
    "Node",
    "NodeKind",
    "SourceNode",
    "VolumeNode",
    "new_node_id",
]


def new_node_id(prefix: str = "node") -> str:
    """A fresh unique node id."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class NodeKind(enum.Enum):
    """Discriminator for serialisation and UI filtering."""

    MESH = "mesh"
    VOLUME = "volume"
    SOURCE = "source"
    DETECTOR = "detector"


@dataclass
class Node:
    """Base scene node."""

    name: str
    node_id: str = field(default_factory=new_node_id)
    transform: Transform = field(default_factory=Transform)
    """The geometry's object-to-world transform, ``M_geom`` (spec v2 section 7.1).

    Unchanged in meaning from before pivots existed, which is deliberate: the renderer,
    the render cache, the AOVs and the scene file all consume this, and none of them needs
    to know a pivot exists.
    """

    pivot_offset: Transform = field(default_factory=Transform)
    """``P_offset``: the rigid transform from the pivot frame to the geometry frame.

    ``M_geom = M_pivot . P_offset . S``. Identity means "pivot at the object's origin",
    which is what every scene written before pivots existed loads with, and what makes
    those scenes render identically. Always rigid -- see
    :mod:`xraysim.core.pivot` for why a scaled pivot offset would shear the geometry.
    """

    visible: bool = True
    """Hidden nodes are skipped by the X-ray renderer *and* the viewport."""

    renderable: bool = True
    """Section 7.2 "Render Flags": excluded from the X-ray pass but still shown in the
    viewport. Useful for staging geometry such as tables and positioning aids."""

    priority: int = 0
    """Overlap resolution rank (section 6.3). Higher wins."""

    selected: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> NodeKind:
        """Node discriminator."""
        raise NotImplementedError

    def bounds_local(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Axis-aligned bounds in object space as ``(min, max)``."""
        raise NotImplementedError

    def bounds_world(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """World-space AABB of the transformed object-space AABB.

        Computed by transforming all eight corners, which is exact for an AABB under an
        affine map (it is the tight bound of the transformed box's corners).
        """
        lo, hi = self.bounds_local()
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        world = corners @ self.transform.matrix()[:3, :3].T + self.transform.translation
        return world.min(axis=0), world.max(axis=0)

    def bounds_world_exact(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The *tight* world AABB of the actual geometry (spec v2 section 8.1).

        For a rotated object the world AABB of the transformed local AABB corners is a
        strict over-estimate of the true world AABB. Alignment computed from the loose box
        visibly mis-places rotated anatomy, so alignment uses this and viewport culling
        uses :meth:`bounds_world`. Subclasses whose geometry *is* a box -- volumes,
        detector panels -- inherit the corner computation, for which it is exact.
        """
        return self.bounds_world()

    @property
    def center_world(self) -> NDArray[np.float64]:
        """Centre of the world-space bounding box."""
        lo, hi = self.bounds_world()
        return 0.5 * (lo + hi)

    @property
    def pivot_world_position(self) -> NDArray[np.float64]:
        """World position of the pivot frame's origin."""
        from xraysim.core.pivot import pivot_world

        return pivot_world(self).translation

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation (subclasses extend this)."""
        return {
            "kind": self.kind.value,
            "name": self.name,
            "node_id": self.node_id,
            "transform": self.transform.to_dict(),
            "pivot_offset": self.pivot_offset.to_dict(),
            "visible": self.visible,
            "renderable": self.renderable,
            "priority": self.priority,
            "metadata": dict(self.metadata),
        }


@dataclass
class MeshNode(Node):
    """A triangle mesh with a single material assignment.

    Attributes
    ----------
    vertices
        ``(V, 3)`` float32 object-space vertex positions [mm].
    faces
        ``(F, 3)`` int32 triangle indices.
    material_index
        Index into the scene's :class:`~xraysim.materials.database.MaterialDatabase`.
    source_path
        Where the mesh was imported from; scene files reference assets externally
        (section 1) rather than embedding geometry.
    health
        Cached :class:`~xraysim.geometry.mesh_health.MeshHealth` report, if computed.
    """

    vertices: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    faces: NDArray[np.int32] = field(default_factory=lambda: np.zeros((0, 3), np.int32))
    material_index: int = 0
    source_path: str | None = None
    health: Any = None

    @property
    def kind(self) -> NodeKind:
        """Node discriminator."""
        return NodeKind.MESH

    @property
    def n_triangles(self) -> int:
        """Triangle count."""
        return int(self.faces.shape[0])

    @property
    def is_watertight(self) -> bool:
        """True when the cached health report says the mesh is closed.

        Non-watertight meshes force the robust fallback in the all-hits sweep
        (section 6.4), so this flag is consulted by the renderer, not just the UI.
        """
        return bool(getattr(self.health, "watertight", False))

    def bounds_local(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Object-space AABB."""
        if self.vertices.size == 0:
            return np.zeros(3), np.zeros(3)
        return (
            self.vertices.min(axis=0).astype(np.float64),
            self.vertices.max(axis=0).astype(np.float64),
        )

    def bounds_world_exact(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Tight world AABB from the transformed vertices (section 8.1)."""
        if self.vertices.size == 0:
            return self.transform.translation.copy(), self.transform.translation.copy()
        world = (
            self.vertices.astype(np.float64) @ self.transform.matrix()[:3, :3].T
            + self.transform.translation
        )
        return world.min(axis=0), world.max(axis=0)

    def to_dict(self) -> dict[str, Any]:
        """Scene-file record; geometry is referenced by path, never inlined."""
        d = super().to_dict()
        d.update(
            {
                "material_index": self.material_index,
                "source_path": self.source_path,
                "n_triangles": self.n_triangles,
            }
        )
        return d


@dataclass
class VolumeNode(Node):
    """A voxel volume with per-voxel density and material index (section 5).

    Attributes
    ----------
    density
        ``[Z, Y, X]`` float16 density [g/cm^3], interpolated **trilinearly**.
    material
        ``[Z, Y, X]`` uint8 index into the scene material table, sampled by **nearest
        neighbour**. The mismatch is deliberate: see section 5.2 and
        ``docs/limitations.md``. Interpolating material indices is meaningless, and
        interpolating HU before mapping creates a phantom soft-tissue shell at every
        lung/bone interface.
    spacing_mm
        Voxel size along ``(x, y, z)``.
    origin_mm
        Object-space position of the *centre* of voxel ``[0, 0, 0]``.
    affine
        The original 4x4 image-to-world affine as imported, recorded so an exported
        scene can be traced back to the source image (section 5.1).
    """

    density: NDArray[np.float16] = field(
        default_factory=lambda: np.zeros((0, 0, 0), np.float16)
    )
    material: NDArray[np.uint8] = field(
        default_factory=lambda: np.zeros((0, 0, 0), np.uint8)
    )
    spacing_mm: NDArray[np.float64] = field(default_factory=lambda: np.ones(3))
    origin_mm: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    affine: NDArray[np.float64] | None = None
    source_path: str | None = None
    orientation_convention: str = "LPS"
    hu_map_name: str = "schneider_default"

    def __post_init__(self) -> None:
        self.spacing_mm = np.asarray(self.spacing_mm, dtype=np.float64).reshape(3)
        self.origin_mm = np.asarray(self.origin_mm, dtype=np.float64).reshape(3)

    @property
    def kind(self) -> NodeKind:
        """Node discriminator."""
        return NodeKind.VOLUME

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        """Voxel counts as ``(nz, ny, nx)``."""
        return (int(self.density.shape[0]), int(self.density.shape[1]), int(self.density.shape[2]))

    @property
    def extent_mm(self) -> NDArray[np.float64]:
        """Physical size along ``(x, y, z)`` [mm]."""
        nz, ny, nx = self.shape_zyx
        return np.asarray([nx, ny, nz], dtype=np.float64) * self.spacing_mm

    def bounds_local(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Object-space AABB, measured from voxel *faces* not centres."""
        lo = self.origin_mm - 0.5 * self.spacing_mm
        return lo, lo + self.extent_mm

    @property
    def min_spacing_mm(self) -> float:
        """Smallest voxel dimension; sets the ray-march step (section 5.3)."""
        return float(self.spacing_mm.min())

    def to_dict(self) -> dict[str, Any]:
        """Scene-file record; voxel data is referenced by path, never inlined."""
        d = super().to_dict()
        d.update(
            {
                "source_path": self.source_path,
                "spacing_mm": [float(v) for v in self.spacing_mm],
                "origin_mm": [float(v) for v in self.origin_mm],
                "shape_zyx": list(self.shape_zyx),
                "affine": None if self.affine is None else self.affine.tolist(),
                "orientation_convention": self.orientation_convention,
                "hu_map_name": self.hu_map_name,
            }
        )
        return d


@dataclass
class SourceNode(Node):
    """Scene node wrapping an :class:`~xraysim.source.source.XRaySource`.

    The node's transform holds the pose; the payload holds the physics.
    """

    source: XRaySource | None = None

    @property
    def kind(self) -> NodeKind:
        """Node discriminator."""
        return NodeKind.SOURCE

    @property
    def position(self) -> NDArray[np.float64]:
        """Focal-spot position in world mm."""
        return self.transform.translation

    @property
    def direction(self) -> NDArray[np.float64]:
        """Central-axis direction in world space (the node's local -Z)."""
        return -quat_to_matrix(self.transform.rotation)[:, 2]

    def look_at(self, target: NDArray[np.float64]) -> None:
        """Aim the central axis at a world-space point."""
        forward = np.asarray(target, dtype=np.float64) - self.transform.translation
        self.transform.rotation = look_at_rotation(forward, np.array([0.0, 0.0, 1.0]))

    def bounds_local(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """A small box so the source participates sensibly in "zoom extents"."""
        return np.full(3, -10.0), np.full(3, 10.0)

    def to_dict(self) -> dict[str, Any]:
        """Scene-file record."""
        d = super().to_dict()
        d["source"] = None if self.source is None else self.source.to_dict()
        return d


@dataclass
class DetectorNode(Node):
    """Scene node wrapping a :class:`~xraysim.detector.detector.Detector`."""

    detector: Detector | None = None

    @property
    def kind(self) -> NodeKind:
        """Node discriminator."""
        return NodeKind.DETECTOR

    @property
    def normal(self) -> NDArray[np.float64]:
        """Detector surface normal in world space (local +Z)."""
        return quat_to_matrix(self.transform.rotation)[:, 2]

    def bounds_local(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Object-space AABB of the panel (thin in Z)."""
        if self.detector is None:
            return np.zeros(3), np.zeros(3)
        half = 0.5 * np.asarray(self.detector.size_mm, dtype=np.float64)
        return np.array([-half[0], -half[1], -1.0]), np.array([half[0], half[1], 1.0])

    def to_dict(self) -> dict[str, Any]:
        """Scene-file record."""
        d = super().to_dict()
        d["detector"] = None if self.detector is None else self.detector.to_dict()
        return d
