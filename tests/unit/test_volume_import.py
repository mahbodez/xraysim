"""Volume import: NIfTI and DICOM to a ``VolumeNode`` (section 5.1).

These exist because the whole volume path once broke at *import time* -- a mutable
dataclass default in :class:`VolumeImportOptions` made ``xraysim.geometry.volume_io``
unimportable, so every CT import failed with a message about ``default_factory`` that said
nothing about volumes. Nothing in the suite touched the module, so nothing noticed.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

from xraysim.core.scene import Scene
from xraysim.geometry.hu_map import SCHNEIDER_DEFAULT, WATER_ONLY, HUMap, default_hu_map

sitk = pytest.importorskip("SimpleITK")


def write_nifti(
    path: Path,
    hu: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    direction: np.ndarray | None = None,
) -> Path:
    """Write a ``[Z, Y, X]`` HU array as a NIfTI file."""
    image = sitk.GetImageFromArray(np.asarray(hu, dtype=np.int16))
    image.SetSpacing(spacing)
    if direction is not None:
        image.SetDirection([float(v) for v in np.asarray(direction).ravel()])
    sitk.WriteImage(image, str(path))
    return path


@pytest.fixture
def chest_like(tmp_path: Path) -> Path:
    """A tiny volume with one slab per HU band of the default map."""
    hu = np.full((6, 8, 10), -1000.0, dtype=np.int16)
    hu[1] = -800  # lung
    hu[2] = -60  # adipose
    hu[3] = 40  # soft tissue
    hu[4] = 600  # cortical bone
    hu[5] = 2500  # metal
    return write_nifti(tmp_path / "phantom.nii.gz", hu, spacing=(0.5, 0.5, 2.0))


class TestModuleImports:
    """The regression itself: the module and its options must be constructible."""

    def test_volume_io_imports(self) -> None:
        module = importlib.import_module("xraysim.geometry.volume_io")
        assert hasattr(module, "load_volume")

    def test_options_construct_with_defaults(self) -> None:
        from xraysim.geometry.volume_io import VolumeImportOptions

        opts = VolumeImportOptions()
        assert opts.hu_map.name == SCHNEIDER_DEFAULT.name
        assert opts.resample_if_oblique is True

    def test_each_options_object_gets_its_own_hu_map(self) -> None:
        """Editing one import's map must not rewrite the default for the next."""
        from xraysim.geometry.volume_io import VolumeImportOptions

        first = VolumeImportOptions()
        second = VolumeImportOptions()
        assert first.hu_map is not second.hu_map
        assert first.hu_map is not SCHNEIDER_DEFAULT

        first.hu_map.segments = list(WATER_ONLY.segments)
        assert second.hu_map.material_names == SCHNEIDER_DEFAULT.material_names
        assert len(SCHNEIDER_DEFAULT.segments) == 7


class TestHUMapCopy:
    def test_copy_is_independent(self) -> None:
        original = default_hu_map()
        clone = original.copy()
        assert clone is not original
        assert clone.segments == original.segments
        clone.segments = []
        assert original.segments

    def test_copy_preserves_validation(self) -> None:
        with pytest.raises(ValueError, match="gap or overlap"):
            HUMap(name="broken", segments=[s for s in SCHNEIDER_DEFAULT.segments if s.hu_min != -20.0])


class TestNiftiImport:
    def test_scene_add_volume(self, chest_like: Path) -> None:
        scene = Scene()
        node = scene.add_volume(chest_like)

        assert node.shape_zyx == (6, 8, 10)
        assert np.allclose(node.spacing_mm, [0.5, 0.5, 2.0])
        assert node.orientation_convention == "LPS"
        assert node.hu_map_name == "schneider_default"
        assert node.priority == -1, "volumes sit below meshes so an implant mesh wins"
        assert node.density.dtype == np.float16
        assert node.material.dtype == np.uint8

    def test_double_suffix_is_stripped_from_the_name(self, chest_like: Path) -> None:
        """``Path.stem`` alone leaves ``phantom.nii`` for a ``.nii.gz`` file."""
        node = Scene().add_volume(chest_like)
        assert node.name == "phantom"

    def test_hu_bands_map_to_the_expected_densities(self, chest_like: Path) -> None:
        node = Scene().add_volume(chest_like)
        density = node.density.astype(np.float64)

        assert density[0].max() == pytest.approx(0.0012, abs=1e-4)  # air
        assert 0.1 < density[1].mean() < 0.5  # inflated lung
        assert density[3].mean() == pytest.approx(1.02, abs=0.02)  # soft tissue
        assert density[4].mean() == pytest.approx(1.4, abs=0.1)  # cortical bone
        assert density[5].mean() > 1.9  # metal

    def test_materials_are_registered_in_the_scene_table(self, chest_like: Path) -> None:
        scene = Scene()
        node = scene.add_volume(chest_like)
        used = sorted(int(i) for i in np.unique(node.material))
        names = {scene.materials[i].name for i in used}
        assert "Air" in names
        assert any("Cortical Bone" in n for n in names)
        assert len(used) == 6

    def test_alternative_hu_map(self, chest_like: Path) -> None:
        scene = Scene()
        node = scene.add_volume(chest_like, hu_map=WATER_ONLY)
        assert node.hu_map_name == "water_only"
        assert {scene.materials[int(i)].name for i in np.unique(node.material)} == {"Water"}

    def test_affine_and_provenance_are_recorded(self, chest_like: Path) -> None:
        node = Scene().add_volume(chest_like)
        assert node.affine is not None and node.affine.shape == (4, 4)
        assert np.allclose(np.diag(node.affine)[:3], [0.5, 0.5, 2.0])
        assert node.source_path is not None and node.source_path.endswith(".nii.gz")
        assert "world_origin_mm" in node.metadata

    def test_oblique_volume_is_resampled_to_axis_aligned(self, tmp_path: Path) -> None:
        angle = np.radians(20.0)
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        path = write_nifti(
            tmp_path / "oblique.nii.gz",
            np.full((4, 6, 6), 40, dtype=np.int16),
            direction=rotation,
        )
        node = Scene().add_volume(path)
        assert node.metadata["resampled"] is True
        assert np.allclose(np.asarray(node.metadata["original_direction"]), np.eye(3), atol=1e-6)

    def test_missing_file_raises_a_useful_error(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="NIfTI"):
            Scene().add_volume(tmp_path / "nope.nii.gz")

    def test_directory_without_dicom_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no DICOM series"):
            Scene().add_volume(tmp_path)


class TestRendering:
    """A volume that imports but does not attenuate is no better than a failed import."""

    def test_imported_volume_attenuates(self, chest_like: Path) -> None:
        from tests.conftest import exact_settings
        from xraysim.api.facade import render

        scene = Scene()
        scene.add_source(kvp=80.0, mas=1.0, heel_enabled=False, off_focus_fraction=0.0)
        scene.add_detector(pixels=(32, 32))
        det = scene.detector_node
        assert det is not None and det.detector is not None
        det.detector.geometry.size_mm = (60.0, 60.0)
        scene.place_source_detector(sid=1000.0, sod=500.0, view="AP", isocenter=np.zeros(3))
        scene.add_volume(chest_like)

        result = render(scene, ("intensity",), settings=exact_settings(digitize=False))
        image = np.asarray(result.intensity, dtype=np.float64)
        assert np.isfinite(image).all()
        assert image.min() < image.max(), "the volume attenuated nothing"
