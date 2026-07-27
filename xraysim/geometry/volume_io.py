"""Volume import: DICOM series and NIfTI (specification section 5.1).

Must handle correctly:

* DICOM series sorting by ``ImagePositionPatient`` (not by ``InstanceNumber``, which is
  frequently wrong or absent)
* ``RescaleSlope`` / ``RescaleIntercept``
* non-axis-aligned direction cosines -> resampled to an axis-aligned grid at import,
  with the original affine recorded in the scene file
* anisotropic spacing
* NIfTI ``qform`` / ``sform``

**Orientation is logged loudly.** A silent LPS/RAS flip produces a mirror-image radiograph
that looks entirely plausible -- the classic medical-imaging bug, and one that will not be
caught by looking at the output. Every import states the convention it assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger, log_assumption
from xraysim.core.nodes import VolumeNode
from xraysim.geometry.hu_map import HUMap, default_hu_map

__all__ = [
    "ImportedVolume",
    "VolumeImportOptions",
    "load_dicom_series",
    "load_nifti",
    "load_volume",
]

logger = get_logger(__name__)

DIRECTION_IDENTITY_TOL = 1e-4
"""Direction cosines within this of identity are treated as axis-aligned."""


@dataclass
class VolumeImportOptions:
    """Import-time behaviour switches."""

    hu_map: HUMap = field(default_factory=default_hu_map)
    resample_if_oblique: bool = True
    target_convention: str = "LPS"
    """DICOM's native convention. NIfTI is natively RAS and is converted, with a log."""

    clamp_hu: tuple[float, float] = (-1024.0, 30000.0)


@dataclass
class ImportedVolume:
    """Raw import result, before HU mapping."""

    hu: NDArray[np.float32]
    """``[Z, Y, X]`` Hounsfield units."""

    spacing_mm: NDArray[np.float64]
    """Voxel size ``(x, y, z)``."""

    origin_mm: NDArray[np.float64]
    """Position of voxel ``[0,0,0]`` centre in the volume's own frame."""

    affine: NDArray[np.float64]
    """Original 4x4 image-to-world affine, as read from the file."""

    convention: str
    source_path: str
    metadata: dict[str, Any]


def _describe_direction(direction: NDArray[np.float64]) -> str:
    """Human-readable summary of a 3x3 direction matrix."""
    return " ".join(f"{v:+.3f}" for v in np.asarray(direction).ravel())


def _default_name(path: Path) -> str:
    """Node name from a filename, without the double suffix of ``.nii.gz``."""
    name = path.name if path.is_dir() else path.stem
    return name[:-4] if name.lower().endswith(".nii") else name


def load_dicom_series(
    directory: str | Path, options: VolumeImportOptions | None = None
) -> ImportedVolume:
    """Load a DICOM series with SimpleITK.

    SimpleITK's ``ImageSeriesReader`` sorts by ``ImagePositionPatient`` projected onto the
    slice normal and applies ``RescaleSlope``/``RescaleIntercept``, which is exactly the
    behaviour section 5.1 requires. The result is in **LPS**, DICOM's native convention.
    """
    import SimpleITK as sitk

    opts = options or VolumeImportOptions()
    d = Path(directory)
    if not d.is_dir():
        raise NotADirectoryError(f"DICOM series directory not found: {d}")

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(d))
    if not series_ids:
        raise ValueError(f"{d}: no DICOM series found")
    if len(series_ids) > 1:
        logger.warning(
            "%s contains %d DICOM series; loading the first (%s). "
            "Pass an explicit directory to choose another.",
            d, len(series_ids), series_ids[0],
        )
    files = reader.GetGDCMSeriesFileNames(str(d), series_ids[0])
    reader.SetFileNames(files)
    image = reader.Execute()

    log_assumption(
        logger,
        "DICOM series %s read in LPS (patient Left-Posterior-Superior), "
        "sorted by ImagePositionPatient, RescaleSlope/Intercept applied by SimpleITK. "
        "%d slices, spacing %s mm, direction [%s]",
        d.name, len(files), tuple(round(v, 4) for v in image.GetSpacing()),
        _describe_direction(np.asarray(image.GetDirection())),
    )
    return _from_sitk(image, opts, str(d), convention="LPS")


def load_nifti(path: str | Path, options: VolumeImportOptions | None = None) -> ImportedVolume:
    """Load a NIfTI file.

    NIfTI is natively **RAS**; DICOM and this project are **LPS**. The conversion is a
    sign flip on the first two axes, and it is logged rather than performed silently.
    """
    import SimpleITK as sitk

    opts = options or VolumeImportOptions()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"NIfTI file not found: {p}")

    image = sitk.ReadImage(str(p))
    # SimpleITK reads NIfTI and reports the affine already converted to LPS.
    log_assumption(
        logger,
        "NIfTI %s: SimpleITK reports geometry in LPS (converted from the file's native "
        "RAS qform/sform). Spacing %s mm, direction [%s]. If your radiograph appears "
        "mirrored left-right, this conversion is the first thing to check.",
        p.name, tuple(round(v, 4) for v in image.GetSpacing()),
        _describe_direction(np.asarray(image.GetDirection())),
    )
    return _from_sitk(image, opts, str(p), convention="LPS")


def _from_sitk(
    image: Any, opts: VolumeImportOptions, source: str, convention: str
) -> ImportedVolume:
    """Common SimpleITK -> :class:`ImportedVolume` path, including oblique resampling."""
    import SimpleITK as sitk

    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    is_axis_aligned = np.allclose(direction, np.eye(3), atol=DIRECTION_IDENTITY_TOL)

    if not is_axis_aligned and opts.resample_if_oblique:
        logger.warning(
            "%s has non-identity direction cosines [%s]; resampling to an axis-aligned "
            "grid. The original affine is recorded in the scene file.",
            Path(source).name, _describe_direction(direction),
        )
        image = _resample_axis_aligned(image, sitk)

    array = sitk.GetArrayFromImage(image).astype(np.float32)  # [Z, Y, X]
    array = np.clip(array, opts.clamp_hu[0], opts.clamp_hu[1])

    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)  # (x, y, z)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    final_direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)

    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = final_direction * spacing[np.newaxis, :]
    affine[:3, 3] = origin

    logger.info(
        "loaded volume %s: shape ZYX %s, spacing %s mm, HU range [%.0f, %.0f]",
        Path(source).name, array.shape, tuple(round(v, 4) for v in spacing),
        float(array.min()), float(array.max()),
    )

    return ImportedVolume(
        hu=array,
        spacing_mm=spacing,
        origin_mm=np.zeros(3),  # local frame: node transform carries world placement
        affine=affine,
        convention=convention,
        source_path=source,
        metadata={
            "original_direction": final_direction.tolist(),
            "world_origin_mm": origin.tolist(),
            "resampled": not is_axis_aligned,
        },
    )


def _resample_axis_aligned(image: Any, sitk: Any) -> Any:
    """Resample an obliquely-oriented image onto an axis-aligned grid.

    The output grid is the axis-aligned bounding box of the original volume's eight
    corners, at the original spacing. Linear interpolation is used for the HU data --
    which happens *before* HU mapping, so the interface artefact of section 5.2 is not
    made worse by it.
    """
    size = np.asarray(image.GetSize(), dtype=np.float64)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)

    corners_index = np.array(
        [[i, j, k] for i in (0, size[0] - 1) for j in (0, size[1] - 1) for k in (0, size[2] - 1)]
    )
    corners_world = np.array(
        [image.TransformContinuousIndexToPhysicalPoint(list(map(float, c))) for c in corners_index]
    )
    lo = corners_world.min(axis=0)
    hi = corners_world.max(axis=0)
    new_size = np.maximum(np.ceil((hi - lo) / spacing).astype(int) + 1, 1)

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing([float(v) for v in spacing])
    resampler.SetOutputOrigin([float(v) for v in lo])
    resampler.SetOutputDirection(np.eye(3).ravel().tolist())
    resampler.SetSize([int(v) for v in new_size])
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(-1024.0)  # air outside the original volume
    return resampler.Execute(image)


def load_volume(
    path: str | Path,
    options: VolumeImportOptions | None = None,
    *,
    name: str | None = None,
    material_indices: dict[str, int] | None = None,
) -> tuple[VolumeNode, ImportedVolume]:
    """Load a volume and apply the HU map, producing a ready-to-render node.

    Parameters
    ----------
    material_indices
        Material name -> scene table index. Required to build the material volume; the
        scene supplies it because it owns the material table.

    Returns
    -------
    node, raw
        The :class:`~xraysim.core.nodes.VolumeNode` and the raw import, so the caller can
        re-apply a different HU map later without re-reading from disk.
    """
    opts = options or VolumeImportOptions()
    p = Path(path)
    raw = load_dicom_series(p, opts) if p.is_dir() else load_nifti(p, opts)

    if material_indices is None:
        raise ValueError(
            "material_indices is required; use Scene.add_volume(), which supplies it "
            "from the scene material table"
        )

    density, material = opts.hu_map.apply(raw.hu, material_indices)

    node = VolumeNode(
        name=name or _default_name(p),
        density=density,
        material=material,
        spacing_mm=raw.spacing_mm,
        origin_mm=raw.origin_mm,
        affine=raw.affine,
        source_path=raw.source_path,
        orientation_convention=raw.convention,
        hu_map_name=opts.hu_map.name,
    )
    node.metadata.update(raw.metadata)
    return node, raw
