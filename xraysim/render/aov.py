"""Arbitrary output variables (specification section 7.2).

The geometry pass produces more than an image: it produces the mass-thickness buffer plus
a set of auxiliary buffers that the spectral pass, the UI and the ground-truth exporter
all consume.

=================  ================================  ==========================================
AOV                dtype                             purpose
=================  ================================  ==========================================
``lambda``         ``float32[H, W, M]``              mass thickness per material -- the product
``depth_first``    ``float32[H, W]``                 first hit distance (focal blur, picking)
``depth_weighted`` ``float32[H, W]``                 attenuation-weighted mean depth
``object_id``      ``int32[H, W]``                   first-hit object (masks, picking)
``object_mask``    ``uint8[H, W, N_obj]``            optional per-object ray coverage
``overflow``       ``uint8[H, W]``                   MAX_HITS exceeded
``path_length``    ``float32[H, W]``                 geometric path, for QA
``lambda_bins``    ``float32[H, W, M, K]``           optional depth-binned mass thickness
=================  ================================  ==========================================

``lambda_bins`` is the Multi-Plane Image's raw product: the same line integral as
``lambda``, partitioned across ``K`` fronto-parallel depth planes, so
``lambda_bins.sum(axis=3) == lambda_`` exactly. It is stored ``(H, W, M, K)`` to match
``lambda_``'s layout and the kernel's flat ``material * K + bin`` indexing; the
``(M, K, H, W)`` order of the on-disk format is produced at the output boundary. See
:mod:`xraysim.render.mpi`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

__all__ = ["AOV_NAMES", "AOVSet"]

AOV_NAMES = (
    "lambda",
    "depth_first",
    "depth_weighted",
    "object_id",
    "object_mask",
    "overflow",
    "path_length",
    "lambda_bins",
)


@dataclass
class AOVSet:
    """Geometry-pass outputs for one render.

    Attributes
    ----------
    lambda_
        ``(H, W, M)`` mass thickness [g/cm^2]. Named with a trailing underscore because
        ``lambda`` is a Python keyword; :meth:`__getitem__` accepts the spec's name.
    material_names
        Names for the ``M`` axis, so a saved ``lambda`` buffer is self-describing.
    object_ids
        Node ids for the ``object_id`` values, likewise.
    lambda_bins
        ``(H, W, M, K)`` depth-binned mass thickness, present only when an MPI was
        requested. ``None`` otherwise, so the ordinary render never pays for it.
    """

    lambda_: NDArray[np.float32]
    depth_first: NDArray[np.float32]
    depth_weighted: NDArray[np.float32]
    object_id: NDArray[np.int32]
    overflow: NDArray[np.uint8]
    path_length: NDArray[np.float32]
    object_mask: NDArray[np.uint8] | None = None
    lambda_bins: NDArray[np.float32] | None = None
    material_names: list[str] = field(default_factory=list)
    object_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def shape_hw(self) -> tuple[int, int]:
        """Image shape ``(H, W)``."""
        return (int(self.lambda_.shape[0]), int(self.lambda_.shape[1]))

    @property
    def n_materials(self) -> int:
        """Length of the material axis."""
        return int(self.lambda_.shape[2])

    @property
    def overflow_count(self) -> int:
        """Number of pixels whose hit list overflowed.

        Section 6.4 requires this to be surfaced to the user as a warning, not silently
        ignored: those pixels are wrong, and they do not look wrong.
        """
        return int(np.count_nonzero(self.overflow))

    def __getitem__(self, key: str) -> NDArray[Any]:
        """Access an AOV by its specification name."""
        if key in ("lambda", "lambda_"):
            return self.lambda_
        if key == "object_mask":
            if self.object_mask is None:
                raise KeyError("object_mask was not requested for this render")
            return self.object_mask
        if key == "lambda_bins":
            if self.lambda_bins is None:
                raise KeyError(
                    "lambda_bins was not requested for this render; "
                    "pass aovs=[..., 'mpi'] with an MPIConfig"
                )
            return self.lambda_bins
        try:
            value = getattr(self, key)
        except AttributeError as exc:
            raise KeyError(f"unknown AOV {key!r}; available: {', '.join(AOV_NAMES)}") from exc
        return cast("NDArray[Any]", value)

    def __contains__(self, key: str) -> bool:
        try:
            self[key]
        except KeyError:
            return False
        return True

    def lambda_for(self, material_name: str) -> NDArray[np.float32]:
        """The ``(H, W)`` mass-thickness slice for one named material."""
        if material_name not in self.material_names:
            raise KeyError(
                f"material {material_name!r} not in this render; "
                f"present: {', '.join(self.material_names)}"
            )
        return self.lambda_[:, :, self.material_names.index(material_name)]

    def total_mass_thickness(self) -> NDArray[np.float32]:
        """Sum over materials [g/cm^2]. A QA quantity, never used for attenuation."""
        return cast("NDArray[np.float32]", self.lambda_.sum(axis=2))

    def summary(self) -> dict[str, Any]:
        """Compact statistics for logging and the sidecar."""
        lam = self.total_mass_thickness()
        return {
            "shape": list(self.shape_hw),
            "n_materials": self.n_materials,
            "lambda_max_g_cm2": float(lam.max()) if lam.size else 0.0,
            "lambda_mean_g_cm2": float(lam.mean()) if lam.size else 0.0,
            "overflow_pixels": self.overflow_count,
            "max_path_length_mm": float(self.path_length.max()) if self.path_length.size else 0.0,
        }

    @classmethod
    def empty(cls, shape_hw: tuple[int, int], n_materials: int) -> AOVSet:
        """Allocate a zeroed AOV set."""
        h, w = shape_hw
        return cls(
            lambda_=np.zeros((h, w, n_materials), dtype=np.float32),
            depth_first=np.full((h, w), -1.0, dtype=np.float32),
            depth_weighted=np.zeros((h, w), dtype=np.float32),
            object_id=np.full((h, w), -1, dtype=np.int32),
            overflow=np.zeros((h, w), dtype=np.uint8),
            path_length=np.zeros((h, w), dtype=np.float32),
        )
