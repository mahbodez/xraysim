"""V12, V13, V14 -- determinism, golden-image regression, and Qt independence."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from tests.conftest import GOLDEN_DIR, exact_settings, make_bench_scene, make_mesh_node
from xraysim.api.facade import RenderSettings, render

pytestmark = pytest.mark.validation


class TestV14NoQtImport:
    """V14: ``import xraysim`` must not import PySide6 or moderngl -- acceptance exact.

    Run in a subprocess so the check cannot be contaminated by anything the test session
    has already imported.
    """

    def test_importing_xraysim_does_not_import_qt(self) -> None:
        """The headline V14 criterion."""
        code = (
            "import sys; import xraysim; "
            "bad = [m for m in sys.modules "
            "if m.split('.')[0] in ('PySide6', 'shiboken6', 'moderngl', 'pyqtgraph')]; "
            "print(','.join(sorted(bad)))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        leaked = result.stdout.strip()
        assert leaked == "", f"importing xraysim pulled in GUI modules: {leaked}"

    def test_rendering_does_not_import_qt(self) -> None:
        """Nor does a full headless render."""
        code = (
            "import sys, numpy as np, trimesh\n"
            "import xraysim as xs\n"
            "from xraysim.core.nodes import MeshNode\n"
            "from xraysim.geometry.mesh_health import assess_mesh\n"
            "scene = xs.Scene()\n"
            "i = scene.materials.ensure('Water')\n"
            "box = trimesh.creation.box(extents=[50, 50, 50])\n"
            "n = MeshNode(name='b', vertices=np.asarray(box.vertices, np.float32),\n"
            "             faces=np.asarray(box.faces, np.int32), material_index=i, priority=5)\n"
            "n.health = assess_mesh(n.vertices, n.faces, check_self_intersections=False)\n"
            "scene.add_node(n)\n"
            "scene.add_source(kvp=80, mas=1)\n"
            "scene.add_detector(pixels=(32, 32))\n"
            "scene.place_source_detector(sid=1000, sod=500, view='AP', isocenter=np.zeros(3))\n"
            "xs.render(scene, ('intensity',))\n"
            "bad = [m for m in sys.modules "
            "if m.split('.')[0] in ('PySide6', 'shiboken6', 'moderngl', 'pyqtgraph')]\n"
            # Warp logs to stdout, so the answer is tagged rather than parsed positionally.
            "print('GUI_MODULES:' + ','.join(sorted(bad)))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr[-2000:]
        marker = [
            line for line in result.stdout.splitlines() if line.startswith("GUI_MODULES:")
        ]
        assert marker, f"child produced no result:\n{result.stdout[-2000:]}"
        leaked = marker[-1].removeprefix("GUI_MODULES:").strip()
        assert leaked == "", f"rendering pulled in GUI modules: {leaked}"

    def test_core_modules_do_not_reference_qt(self) -> None:
        """Static check: the core never imports the GUI (section 0.4)."""
        root = Path(__file__).resolve().parent.parent.parent / "xraysim"
        offenders = []
        for path in root.rglob("*.py"):
            if "gui" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for needle in ("PySide6", "moderngl", "pyqtgraph"):
                # Allow the name to appear in prose, but never in an import statement.
                for line in text.splitlines():
                    stripped = line.strip()
                    if (
                        stripped.startswith(("import ", "from "))
                        and needle in stripped
                    ):
                        offenders.append(f"{path.relative_to(root)}: {stripped}")
        assert not offenders, "core imports GUI modules:\n" + "\n".join(offenders)


def _regression_scene(seed: int = 1234):  # type: ignore[no-untyped-def]
    """A small scene exercising meshes, nesting, priority and the full detector chain."""
    scene = make_bench_scene(
        materials=["Water", "ICRU-44 Cortical Bone", "Titanium"],
        pixels=(64, 64),
        detector_size_mm=(200.0, 200.0),
        kvp=80.0,
        mas=2.0,
    )
    body = trimesh.creation.icosphere(subdivisions=4, radius=55.0)
    bone = trimesh.creation.box(extents=[15.0, 15.0, 90.0])
    implant = trimesh.creation.icosphere(subdivisions=3, radius=8.0)
    scene.add_node(make_mesh_node(body, "body", 0, priority=10))
    scene.add_node(make_mesh_node(bone, "bone", 1, priority=25))
    scene.add_node(make_mesh_node(implant, "implant", 2, priority=100))
    det = scene.detector_node
    assert det is not None and det.detector is not None
    det.detector.noise.seed = seed
    return scene


class TestV12Determinism:
    """V12: same seed -> bit-identical output -- acceptance exact."""

    def test_repeated_render_is_bit_identical(self) -> None:
        """Two renders of the same scene with the same seed must match exactly."""
        settings = RenderSettings(seed=4242, apply_noise=True, apply_postproc=True)
        first = render(_regression_scene(), ("intensity",), settings=settings)
        second = render(_regression_scene(), ("intensity",), settings=settings)
        np.testing.assert_array_equal(first.intensity, second.intensity)
        np.testing.assert_array_equal(first.intensity_raw, second.intensity_raw)

    def test_different_seed_changes_the_noise(self) -> None:
        """A different seed must actually change the realisation."""
        a = render(
            _regression_scene(seed=1), ("intensity",),
            settings=RenderSettings(seed=1, apply_noise=True),
        )
        b = render(
            _regression_scene(seed=2), ("intensity",),
            settings=RenderSettings(seed=2, apply_noise=True),
        )
        assert not np.array_equal(a.intensity, b.intensity)

    def test_geometry_pass_is_deterministic(self) -> None:
        """The jittered ray march must be reproducible, not merely stable in the mean."""
        settings = exact_settings()
        a = render(_regression_scene(), ("intensity", "lambda"), settings=settings)
        b = render(_regression_scene(), ("intensity", "lambda"), settings=settings)
        np.testing.assert_array_equal(a.aovs.lambda_, b.aovs.lambda_)

    def test_sweep_sampling_is_index_addressed(self) -> None:
        """Section 11.2: resuming a sweep must reproduce the skipped items' values."""
        from xraysim.api import rand

        dist = rand.Normal(0.0, 5.0, unit="deg")
        first_pass = [dist.sample(1234, i, "object.patient.rotation.z") for i in range(10)]
        # Simulate a resumed run that only draws the tail.
        second_pass = [dist.sample(1234, i, "object.patient.rotation.z") for i in range(5, 10)]
        assert first_pass[5:] == second_pass

    def test_adding_a_parameter_does_not_shift_existing_draws(self) -> None:
        """Parameter values are keyed by name, so a new parameter is non-disturbing."""
        from xraysim.api import rand

        kvp = rand.Uniform(100, 130)
        before = [kvp.sample(7, i, "source.kvp") for i in range(5)]
        # Drawing an unrelated parameter in between must not perturb the stream.
        other = rand.LogUniform(1.0, 4.0)
        for i in range(5):
            other.sample(7, i, "source.mas")
        after = [kvp.sample(7, i, "source.kvp") for i in range(5)]
        assert before == after


class TestV13GoldenImages:
    """V13: golden-image regression on reference scenes -- acceptance SSIM > 0.999.

    Goldens are generated on first run and committed. Regenerate deliberately with
    ``XRAYSIM_UPDATE_GOLDEN=1 pytest -m validation -k golden`` after an intended change.
    """

    SCENES = ("mesh_nested", "mesh_priority", "volume_block", "mixed_composite", "flat_field")

    @staticmethod
    def _build(name: str):  # type: ignore[no-untyped-def]
        """Construct one named reference scene."""
        import numpy as np_

        from xraysim.core.nodes import VolumeNode

        if name == "mesh_nested":
            return _regression_scene()
        if name == "mesh_priority":
            scene = make_bench_scene(
                materials=["Water", "Titanium"], pixels=(48, 48),
                detector_size_mm=(160.0, 160.0), kvp=100.0,
            )
            outer = trimesh.creation.icosphere(subdivisions=4, radius=40.0)
            inner = trimesh.creation.box(extents=[30.0, 30.0, 30.0])
            scene.add_node(make_mesh_node(outer, "outer", 0, priority=10))
            scene.add_node(make_mesh_node(inner, "inner", 1, priority=50))
            return scene
        if name in ("volume_block", "mixed_composite"):
            scene = make_bench_scene(
                materials=["Water", "Titanium"], pixels=(48, 48),
                detector_size_mm=(160.0, 160.0), kvp=90.0,
            )
            n = 48
            shape = (n, n, n)
            density = np_.full(shape, 1.0, dtype=np_.float16)
            material = np_.zeros(shape, dtype=np_.uint8)
            scene.add_node(
                VolumeNode(
                    name="block",
                    density=density,
                    material=material,
                    spacing_mm=np_.full(3, 1.0),
                    origin_mm=np_.full(3, -(n - 1) / 2.0),
                    priority=-1,
                )
            )
            if name == "mixed_composite":
                implant = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
                scene.add_node(make_mesh_node(implant, "implant", 1, priority=100))
            return scene
        if name == "flat_field":
            return make_bench_scene(
                materials=["Air"], pixels=(48, 48), detector_size_mm=(200.0, 200.0),
                kvp=70.0,
            )
        raise ValueError(name)

    @pytest.mark.parametrize("name", SCENES)
    def test_golden(self, name: str) -> None:
        """Compare against the committed golden image."""
        import os

        scene = self._build(name)
        settings = RenderSettings(
            seed=20260101, apply_noise=True, apply_mtf=True, apply_postproc=True
        )
        result = render(scene, ("intensity",), settings=settings)
        image = np.asarray(result.intensity, dtype=np.float64)

        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path = GOLDEN_DIR / f"{name}.npy"

        if os.environ.get("XRAYSIM_UPDATE_GOLDEN") or not path.exists():
            np.save(path, image.astype(np.float32))
            meta = GOLDEN_DIR / f"{name}.json"
            meta.write_text(
                json.dumps(
                    {
                        "shape": list(image.shape),
                        "mean": float(image.mean()),
                        "std": float(image.std()),
                        "seed": settings.seed,
                        "note": "regenerate with XRAYSIM_UPDATE_GOLDEN=1",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            pytest.skip(f"golden {name} generated; re-run to compare")

        reference = np.load(path).astype(np.float64)
        assert reference.shape == image.shape
        score = _ssim(reference, image)
        assert score > 0.999, f"{name}: SSIM {score:.6f}"


def _ssim(a: np.ndarray, b: np.ndarray, *, window: int = 7) -> float:
    """Structural similarity index, computed with a uniform window.

    Implemented locally rather than pulling in scikit-image: it is twenty lines, and the
    dependency budget of section 14 is not spent on a test helper.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    data_range = max(a.max() - a.min(), 1e-12)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    def box(x: np.ndarray) -> np.ndarray:
        """Uniform box filter via a cumulative-sum sliding window."""
        pad = window // 2
        padded = np.pad(x, pad, mode="reflect")
        cumulative = padded.cumsum(axis=0).cumsum(axis=1)
        cumulative = np.pad(cumulative, ((1, 0), (1, 0)), mode="constant")
        total = (
            cumulative[window:, window:]
            - cumulative[:-window, window:]
            - cumulative[window:, :-window]
            + cumulative[:-window, :-window]
        )
        return total / (window * window)

    mu_a, mu_b = box(a), box(b)
    saa = box(a * a) - mu_a * mu_a
    sbb = box(b * b) - mu_b * mu_b
    sab = box(a * b) - mu_a * mu_b
    numerator = (2 * mu_a * mu_b + c1) * (2 * sab + c2)
    denominator = (mu_a**2 + mu_b**2 + c1) * (saa + sbb + c2)
    return float(np.mean(numerator / denominator))


class TestSidecarProvenance:
    """Section 11.2: every image must carry a complete, reproducible parameter record."""

    def test_sidecar_has_version_commit_and_full_settings(self, tmp_path: Path) -> None:
        """The non-negotiable reproducibility fields."""
        scene = _regression_scene()
        result = render(scene, ("intensity",), settings=RenderSettings(seed=5))
        out = result.save(tmp_path / "case.tiff", sidecar=True)
        sidecar = json.loads((out.with_suffix(".json")).read_text(encoding="utf-8"))

        assert sidecar["xraysim_version"]
        assert "git_commit" in sidecar
        assert sidecar["render_settings"]["seed"] == 5
        assert sidecar["source"]["kvp"] == 80.0
        assert sidecar["detector"]["scintillator"]
        assert "hvl1_mm_al" in sidecar["beam_quality"]
        assert "detector_chain" in sidecar
        assert sidecar["scatter"]["model"] == "none"
        assert "_warning" in sidecar["scatter"], "the no-scatter caveat must be recorded"

    def test_postprocessing_parameters_are_recorded(self, tmp_path: Path) -> None:
        """Section 9.5: undocumented cosmetic processing is a silent confound."""
        scene = _regression_scene()
        result = render(
            scene, ("intensity",), settings=RenderSettings(apply_postproc=True)
        )
        post = result.sidecar["postprocessing"]
        assert post["enabled"] is True
        assert post["config"]["unsharp_amount"] is not None
        assert "non-physical" in post["config"]["_warning"]
        assert any("log10" in stage for stage in post["stages"])
