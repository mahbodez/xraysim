"""The scene's material table.

The renderer addresses materials by a small integer index -- the ``M`` axis of the
mass-thickness buffer ``Lambda[H, W, M]`` -- so the scene needs a stable, ordered table
mapping index to :class:`~xraysim.materials.material.Material`. That is this class.

Index stability matters: reordering the table invalidates every cached ``Lambda`` buffer
and every material volume in the scene, so indices are only ever appended, never
reassigned, for the lifetime of a scene.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.materials.material import Material
from xraysim.materials.presets import get_preset, preset_materials

__all__ = ["VACUUM_INDEX", "MaterialDatabase"]

logger = get_logger(__name__)

VACUUM_INDEX: int = -1
"""Sentinel for "no material" (vacuum) in the priority sweep of section 6.4."""


class MaterialDatabase:
    """An ordered, append-only table of materials used by one scene.

    Index 0 is always ``Air`` so that "nothing assigned" degrades to something physically
    sensible rather than to vacuum.
    """

    def __init__(self, materials: list[Material] | None = None) -> None:
        self._materials: list[Material] = []
        self._index: dict[str, int] = {}
        if materials is None:
            self.add(get_preset("Air"))
        else:
            for m in materials:
                self.add(m)

    # ------------------------------------------------------------------ container
    def __len__(self) -> int:
        return len(self._materials)

    def __iter__(self) -> Iterator[Material]:
        return iter(self._materials)

    def __getitem__(self, key: int | str) -> Material:
        if isinstance(key, int):
            return self._materials[key]
        return self._materials[self._index[key]]

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._index

    @property
    def names(self) -> list[str]:
        """Material names in index order."""
        return [m.name for m in self._materials]

    # ------------------------------------------------------------------ mutation
    def add(self, material: Material) -> int:
        """Append ``material`` and return its index; a duplicate name returns the existing index."""
        if material.name in self._index:
            existing = self._index[material.name]
            if self._materials[existing] != material:
                logger.debug(
                    "material %r already in table with different parameters; keeping existing",
                    material.name,
                )
            return existing
        self._materials.append(material)
        idx = len(self._materials) - 1
        self._index[material.name] = idx
        return idx

    def add_preset(self, name: str) -> int:
        """Append a shipped preset by name (or alias) and return its index."""
        return self.add(get_preset(name))

    def ensure(self, material: Material | str) -> int:
        """Index of ``material``, adding it if necessary. Accepts a name or an instance."""
        if isinstance(material, str):
            if material in self._index:
                return self._index[material]
            return self.add_preset(material)
        return self.add(material)

    def replace(self, index: int, material: Material) -> Material:
        """Overwrite the entry at ``index`` in place, returning the previous material.

        Used by material-editor commands. The index is preserved so cached buffers that
        reference it stay addressable; the caller is responsible for emitting the right
        invalidation event (density -> Pass A, composition -> Pass B).
        """
        old = self._materials[index]
        if old.name != material.name:
            del self._index[old.name]
            self._index[material.name] = index
        self._materials[index] = material
        return old

    def index_of(self, name: str) -> int:
        """Index of the named material.

        Raises
        ------
        KeyError
            If the material is not in this scene's table.
        """
        if name not in self._index:
            raise KeyError(
                f"material {name!r} not in scene table. Present: {', '.join(self.names)}"
            )
        return self._index[name]

    # ------------------------------------------------------------------ render data
    def mu_over_rho_matrix(self) -> NDArray[np.float64]:
        """``(M, n_energies)`` matrix of ``mu/rho`` [cm^2/g] for the spectral pass.

        This is the entire material dependence of Pass B. It is rebuilt only when a
        composition changes.
        """
        if not self._materials:
            return np.zeros((0, 0), dtype=np.float64)
        return np.stack([m.mu_over_rho for m in self._materials], axis=0)

    def mu_en_over_rho_matrix(self) -> NDArray[np.float64]:
        """``(M, n_energies)`` matrix of ``mu_en/rho`` [cm^2/g]."""
        if not self._materials:
            return np.zeros((0, 0), dtype=np.float64)
        return np.stack([m.mu_en_over_rho for m in self._materials], axis=0)

    def density_array(self) -> NDArray[np.float32]:
        """``(M,)`` densities [g/cm^3] for the geometry pass."""
        return np.asarray([m.density for m in self._materials], dtype=np.float32)

    def priority_array(self) -> NDArray[np.int32]:
        """``(M,)`` default priorities. Per-object priority overrides these."""
        return np.asarray([m.priority for m in self._materials], dtype=np.int32)

    def color_array(self) -> NDArray[np.float32]:
        """``(M, 3)`` viewport preview colours."""
        return np.asarray([m.color for m in self._materials], dtype=np.float32)

    # ------------------------------------------------------------------ (de)serialise
    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation preserving index order."""
        return {"materials": [m.to_dict() for m in self._materials]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MaterialDatabase:
        """Inverse of :meth:`to_dict`."""
        db = cls(materials=[])
        for rec in d.get("materials", []):
            db.add(Material.from_dict(rec))
        if len(db) == 0:
            db.add(get_preset("Air"))
        return db

    @classmethod
    def with_all_presets(cls) -> MaterialDatabase:
        """A table preloaded with every shipped preset (handy for the GUI and tests)."""
        db = cls(materials=[get_preset("Air")])
        for name in sorted(preset_materials()):
            db.add(get_preset(name))
        return db

    def __repr__(self) -> str:
        return f"MaterialDatabase({len(self)} materials: {', '.join(self.names[:6])}...)"
