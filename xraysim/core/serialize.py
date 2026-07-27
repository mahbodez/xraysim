"""Scene JSON (de)serialisation (specification section 1: JSON scene graph + external assets).

Geometry is **referenced, never inlined**. A scene file records the path a mesh or volume
came from plus its pose and material assignment; reloading re-imports and re-repairs the
asset. That keeps scene files diff-able and small, and it means a scene stays valid when
its source CT is re-exported.

The consequence, which must be honest in the docs: a scene file is not self-contained.
Moving it without its assets breaks it. :func:`load_scene` says so explicitly rather than
failing deep inside an importer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from xraysim.core.events import ChangeKind, SceneChanged
from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import DetectorNode, MeshNode, SourceNode, VolumeNode
from xraysim.core.scene import SCENE_FORMAT_VERSION, Scene
from xraysim.core.transform import Transform
from xraysim.materials.database import MaterialDatabase

__all__ = ["SCENE_FORMAT_VERSION", "load_scene", "save_scene", "scene_from_dict", "scene_to_dict"]

logger = get_logger(__name__)


class MissingAssetError(FileNotFoundError):
    """Raised when a referenced mesh or volume cannot be found on load."""


def scene_to_dict(scene: Scene) -> dict[str, Any]:
    """Serialise a scene to a JSON-friendly dict."""
    return scene.to_dict()


def save_scene(scene: Scene, path: str | Path) -> Path:
    """Write a scene to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = scene_to_dict(scene)
    out.write_text(json.dumps(data, indent=2, default=_default), encoding="utf-8")
    scene.source_path = out
    logger.info("saved scene to %s (%d nodes)", out, len(scene))
    return out


def _default(obj: Any) -> Any:
    """JSON encoder fallback."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot serialise {type(obj)!r}")


def scene_from_dict(
    data: dict[str, Any], *, base_dir: Path | None = None, strict_assets: bool = True
) -> Scene:
    """Rebuild a scene from its dict form.

    Parameters
    ----------
    base_dir
        Directory that relative asset paths resolve against (normally the scene file's
        own directory).
    strict_assets
        Raise if an asset is missing. With ``False``, the node is created empty and a
        warning is logged, which is useful for inspecting a scene whose data lives
        elsewhere.
    """
    if data.get("format") != "xraysim-scene":
        raise ValueError("not an xraysim scene file")
    version = int(data.get("version", 1))
    if version > SCENE_FORMAT_VERSION:
        logger.warning(
            "scene file version %d is newer than this build understands (%d); "
            "unknown fields will be ignored",
            version, SCENE_FORMAT_VERSION,
        )

    from xraysim.core.settings.storage import flatten

    scene = Scene(materials=MaterialDatabase.from_dict(data.get("materials", {})))
    scene.name = str(data.get("name", "untitled"))
    scene.metadata = dict(data.get("metadata", {}))
    # Scene-tier settings (spec v2 section 5.1). Kept as plain data on the Scene; the
    # GUI pushes them into the SCENE layer of the settings store when it opens a scene.
    settings_block = data.get("settings") or {}
    scene.settings = {
        k: v for k, v in flatten(settings_block).items() if k != "schema_version"
    }
    scene.changed.block(True)
    try:
        for record in data.get("nodes", []):
            node = _node_from_dict(record, base_dir, strict_assets, scene)
            if node is not None:
                scene.add_node(node, notify=False)
    finally:
        scene.changed.block(False)

    scene.changed.emit(SceneChanged(ChangeKind.SCENE_LOADED))
    logger.info("loaded scene %r with %d node(s)", scene.name, len(scene))
    return scene


def _resolve(path_str: str | None, base_dir: Path | None) -> Path | None:
    """Resolve an asset path relative to the scene file."""
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve() if base_dir else p


@dataclass
class _CommonNodeFields:
    """The fields every node record carries.

    A typed record rather than a ``dict`` because these are splatted into node
    constructors: an untyped mapping makes every such call unverifiable, which is exactly
    where a renamed field would slip through unnoticed.
    """

    name: str
    node_id: str
    transform: Transform
    pivot_offset: Transform
    visible: bool
    renderable: bool
    priority: int
    metadata: dict[str, Any]

    @classmethod
    def parse(cls, record: dict[str, Any], transform: Transform) -> _CommonNodeFields:
        """Extract the shared fields from a node record.

        A scene file written before pivots existed has no ``pivot_offset``; it loads with
        the identity, which is exactly "pivot at the object's origin" and renders
        identically (spec v2 section 7.1).
        """
        pivot_record = record.get("pivot_offset")
        pivot = Transform.from_dict(pivot_record) if pivot_record else Transform()
        return cls(
            name=str(record.get("name", "node")),
            node_id=str(record.get("node_id")),
            transform=transform,
            pivot_offset=pivot,
            visible=bool(record.get("visible", True)),
            renderable=bool(record.get("renderable", True)),
            priority=int(record.get("priority", 0)),
            metadata=dict(record.get("metadata", {})),
        )

    def apply_to(self, node: Any) -> None:
        """Copy the shared fields onto an already-constructed node."""
        node.name = self.name
        node.node_id = self.node_id
        node.transform = self.transform
        node.pivot_offset = self.pivot_offset
        node.visible = self.visible
        node.renderable = self.renderable
        node.priority = self.priority
        node.metadata.update(self.metadata)


def _node_from_dict(
    record: dict[str, Any], base_dir: Path | None, strict: bool, scene: Scene
) -> Any:
    """Rebuild one node, re-importing its asset if it has one."""
    kind = record.get("kind")
    transform = Transform.from_dict(record.get("transform", {}))
    common = _CommonNodeFields.parse(record, transform)

    if kind == "mesh":
        path = _resolve(record.get("source_path"), base_dir)
        if path is None or not path.exists():
            msg = f"mesh asset not found: {record.get('source_path')!r}"
            if strict:
                raise MissingAssetError(
                    msg + "\nScene files reference assets externally (specification "
                    "section 1); move the scene and its data together."
                )
            logger.warning("%s -- creating an empty node", msg)
            empty = MeshNode(
                name=common.name, material_index=int(record.get("material_index", 0))
            )
            common.apply_to(empty)
            return empty

        from xraysim.geometry.mesh_io import MeshImportOptions, load_mesh_file

        scale = float(common.metadata.get("scale_to_mm", 1.0))
        nodes = load_mesh_file(path, MeshImportOptions(scale_to_mm=scale))
        # A multi-object file was split into several nodes at import; match by name.
        chosen = next((n for n in nodes if n.name == common.name), nodes[0])
        common.apply_to(chosen)
        chosen.material_index = int(record.get("material_index", 0))
        return chosen

    if kind == "volume":
        path = _resolve(record.get("source_path"), base_dir)
        if path is None or not path.exists():
            msg = f"volume asset not found: {record.get('source_path')!r}"
            if strict:
                raise MissingAssetError(msg)
            logger.warning("%s -- creating an empty node", msg)
            empty_volume = VolumeNode(name=common.name)
            common.apply_to(empty_volume)
            return empty_volume

        from xraysim.geometry.hu_map import hu_maps
        from xraysim.geometry.volume_io import VolumeImportOptions, load_volume

        hu_map = hu_maps.get(str(record.get("hu_map_name", "schneider_default")))
        if hu_map is None:
            hu_map = hu_maps["schneider_default"]
        indices = {n: scene.materials.ensure(n) for n in hu_map.material_names}
        node, _raw = load_volume(
            path,
            VolumeImportOptions(hu_map=hu_map),
            name=common.name,
            material_indices=indices,
        )
        common.apply_to(node)
        return node

    if kind == "source":
        from xraysim.source.source import XRaySource

        payload = record.get("source")
        source_node = SourceNode(
            name=common.name,
            source=XRaySource.from_dict(payload) if payload else XRaySource()
        )
        common.apply_to(source_node)
        return source_node

    if kind == "detector":
        from xraysim.detector.detector import Detector

        payload = record.get("detector")
        detector_node = DetectorNode(
            name=common.name,
            detector=Detector.from_dict(payload) if payload else Detector()
        )
        common.apply_to(detector_node)
        return detector_node

    logger.warning("unknown node kind %r; skipping", kind)
    return None


def load_scene(path: str | Path, *, strict_assets: bool = True) -> Scene:
    """Read a scene from JSON, re-importing every referenced asset."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"scene file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    scene = scene_from_dict(data, base_dir=p.parent, strict_assets=strict_assets)
    scene.source_path = p
    return scene
