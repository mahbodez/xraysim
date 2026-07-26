"""Mesh import (specification section 6.1).

``trimesh`` handles OBJ/STL/PLY. A multi-object OBJ becomes **one scene object per named
group**, because each group needs its own material assignment, its own priority and its
own BVH -- merging them would destroy the overlap resolution that section 6.3 depends on.

Material assignment is inferred from the group name via a configurable regex table and is
always user-overridable. Getting this wrong is cheap to fix in the UI; getting it silently
wrong is not, so every inference is logged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import MeshNode
from xraysim.geometry.mesh_repair import repair_mesh

__all__ = [
    "DEFAULT_NAME_MATERIAL_RULES",
    "MeshImportOptions",
    "infer_material",
    "load_mesh_file",
]

logger = get_logger(__name__)


# Ordered regex -> material name. First match wins, so put specific patterns first.
# Case-insensitive. Users can replace this table entirely.
DEFAULT_NAME_MATERIAL_RULES: list[tuple[str, str]] = [
    (r"\b(implant|screw|plate|rod|prosthe|stent|marker)\b", "Titanium"),
    (r"\b(metal|steel)\b", "316L Stainless Steel"),
    (r"\b(cortical|femur|tibia|humerus|pelvis|skull|rib|vertebra|spine|bone)\b",
     "ICRU-44 Cortical Bone"),
    (r"\b(trabecul|spongio|marrow)\b", "ICRU-44 Spongiosa"),
    (r"\b(lung|pulmon|bronch|airway|trachea)\b", "ICRU-44 Lung (inflated)"),
    (r"\b(fat|adipose|subcutaneous)\b", "ICRU-44 Adipose"),
    (r"\b(muscle|myo|psoas|diaphragm)\b", "ICRU-44 Skeletal Muscle"),
    (r"\b(blood|vessel|aorta|artery|vein|vena|cardiac|heart|ventricle|atrium)\b",
     "ICRU-44 Blood"),
    (r"\b(contrast|iodine|angio)\b", "Iodine Contrast 300"),
    (r"\b(barium|gi[_\- ]?contrast)\b", "Barium Sulfate Suspension"),
    (r"\b(air|gas|bowel[_\- ]?gas|lumen)\b", "Air"),
    (r"\b(liver|hepat|spleen|kidney|renal|pancrea|stomach|bowel|intestin|colon|"
     r"bladder|prostate|uterus|thyroid|brain|skin|body|soft|tissue|organ)\b",
     "ICRU-44 Soft Tissue"),
]


@dataclass
class MeshImportOptions:
    """Import-time behaviour switches.

    Attributes
    ----------
    scale_to_mm
        Multiplier applied to imported coordinates. OBJ and STL carry no units; a file
        authored in metres or centimetres must be scaled here, and the value is recorded
        in the node metadata so it is auditable later.
    default_material
        Material used when no naming rule matches.
    name_rules
        Regex table; defaults to :data:`DEFAULT_NAME_MATERIAL_RULES`.
    repair
        Run the mandatory repair pipeline (section 6.2). Disabling it is for tests only.
    check_self_intersections
        Self-intersection counting is O(n log n) broad-phase but can still be slow on
        very large meshes; it can be deferred.
    """

    scale_to_mm: float = 1.0
    default_material: str = "ICRU-44 Soft Tissue"
    name_rules: list[tuple[str, str]] = field(
        default_factory=lambda: list(DEFAULT_NAME_MATERIAL_RULES)
    )
    repair: bool = True
    check_self_intersections: bool = True
    split_components: bool = False


def infer_material(
    name: str,
    rules: list[tuple[str, str]] | None = None,
    default: str = "ICRU-44 Soft Tissue",
) -> tuple[str, str | None]:
    """Infer a material from an object name.

    Returns
    -------
    material_name, matched_pattern
        ``matched_pattern`` is ``None`` when the default was used, so callers can flag
        un-inferred objects in the UI rather than letting a wrong guess pass silently.
    """
    table = DEFAULT_NAME_MATERIAL_RULES if rules is None else rules
    haystack = name.lower().replace("-", "_")
    for pattern, material in table:
        if re.search(pattern, haystack, flags=re.IGNORECASE):
            return material, pattern
    return default, None


def _iter_geometries(loaded: object, path: Path) -> list[tuple[str, object]]:
    """Flatten a trimesh load result into ``(name, geometry)`` pairs."""
    import trimesh

    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            return []
        return [(str(k), v) for k, v in loaded.geometry.items()]
    return [(path.stem, loaded)]


def load_mesh_file(
    path: str | Path,
    options: MeshImportOptions | None = None,
) -> list[MeshNode]:
    """Load a mesh file into one or more :class:`~xraysim.core.nodes.MeshNode`.

    The returned nodes carry geometry, an inferred material *name* in
    ``metadata["material_name"]`` (resolved to an index by the scene, which owns the
    material table), and a cached :class:`~xraysim.geometry.mesh_health.MeshHealth`.
    """
    import trimesh

    opts = options or MeshImportOptions()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"mesh file not found: {p}")

    loaded = trimesh.load(str(p), process=False, force=None)
    entries = _iter_geometries(loaded, p)
    if not entries:
        raise ValueError(f"{p}: no geometry found")

    nodes: list[MeshNode] = []
    for raw_name, geom in entries:
        if not hasattr(geom, "vertices") or not hasattr(geom, "faces"):
            logger.warning("%s: skipping non-mesh geometry %r", p.name, raw_name)
            continue

        vertices = np.asarray(geom.vertices, dtype=np.float64) * opts.scale_to_mm
        faces = np.asarray(geom.faces, dtype=np.int64)
        if faces.size == 0:
            logger.warning("%s: %r has no faces; skipping", p.name, raw_name)
            continue

        pieces: list[tuple[str, NDArray[np.float64], NDArray[np.int64]]]
        if opts.split_components:
            sub = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).split(
                only_watertight=False
            )
            pieces = [
                (f"{raw_name}_{i}", np.asarray(s.vertices), np.asarray(s.faces))
                for i, s in enumerate(sub)
            ] or [(raw_name, vertices, faces)]
        else:
            pieces = [(raw_name, vertices, faces)]

        for name, v, f in pieces:
            if opts.repair:
                result = repair_mesh(
                    v,
                    f,
                    name=f"{p.name}:{name}",
                    check_self_intersections=opts.check_self_intersections,
                )
                v_out, f_out, health = result.vertices, result.faces, result.health
            else:
                from xraysim.geometry.mesh_health import assess_mesh

                v_out = v.astype(np.float32)
                f_out = f.astype(np.int32)
                health = assess_mesh(v, f, check_self_intersections=False)

            material_name, matched = infer_material(
                name, opts.name_rules, opts.default_material
            )
            if matched is None:
                logger.info(
                    "%s: no naming rule matched %r; assigned default material %r",
                    p.name, name, material_name,
                )
            else:
                logger.info(
                    "%s: %r -> material %r (matched /%s/)", p.name, name, material_name, matched
                )

            node = MeshNode(
                name=name,
                vertices=v_out,
                faces=f_out,
                source_path=str(p),
                health=health,
            )
            node.metadata["material_name"] = material_name
            node.metadata["material_inferred"] = matched is not None
            node.metadata["scale_to_mm"] = opts.scale_to_mm
            nodes.append(node)

    if not nodes:
        raise ValueError(f"{p}: no usable meshes after import")
    return nodes
