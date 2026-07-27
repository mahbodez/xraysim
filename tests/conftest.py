"""Shared fixtures and scene builders for the test suite."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from xraysim.core.nodes import MeshNode
from xraysim.core.scene import Scene
from xraysim.core.units import ENERGY_GRID_KEV
from xraysim.geometry.mesh_health import assess_mesh
from xraysim.materials.database import MaterialDatabase
from xraysim.materials.presets import get_preset
from xraysim.source.focal_spot import focal_spot_preset
from xraysim.spectra.tube import Spectrum

REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATION_DIR = Path(__file__).resolve().parent / "validation"
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Give every test a fresh settings store.

    The store is a process-wide singleton, and since the viewport became a *writer* of it
    -- shading mode, grid visibility, projection -- a test that changes one of those would
    otherwise leak into every test that runs after it. That is not hypothetical: it showed
    up as a construction-order crash in an unrelated module, reproducible only in a full
    run and never in isolation, which is the worst kind of failure to be handed.

    ``XRAYSIM_CONFIG_DIR`` is redirected too, so nothing here can read or write the
    developer's own preferences file.
    """
    import os

    from xraysim.core.settings import reset_settings

    directory = tmp_path_factory.mktemp("xraysim-config")
    previous = os.environ.get("XRAYSIM_CONFIG_DIR")
    os.environ["XRAYSIM_CONFIG_DIR"] = str(directory)
    reset_settings()
    try:
        yield
    finally:
        reset_settings()
        if previous is None:
            os.environ.pop("XRAYSIM_CONFIG_DIR", None)
        else:
            os.environ["XRAYSIM_CONFIG_DIR"] = previous


@pytest.fixture(scope="session")
def backend_name() -> str:
    """Best backend available on this machine."""
    from xraysim.render.backend import available_backends

    return available_backends()[0]


def make_mesh_node(
    mesh: object, name: str, material_index: int, priority: int = 10
) -> MeshNode:
    """Wrap a trimesh object as a :class:`MeshNode` with a health report."""
    node = MeshNode(
        name=name,
        vertices=np.asarray(mesh.vertices, dtype=np.float32),  # type: ignore[attr-defined]
        faces=np.asarray(mesh.faces, dtype=np.int32),  # type: ignore[attr-defined]
        material_index=material_index,
        priority=priority,
    )
    node.health = assess_mesh(node.vertices, node.faces, check_self_intersections=False)
    return node


def monochromatic_spectrum(energy_kev: float, fluence: float = 1.0e9) -> Spectrum:
    """A delta-function spectrum, for tests with an exact analytic answer."""
    values = np.zeros_like(ENERGY_GRID_KEV)
    values[np.isclose(ENERGY_GRID_KEV, energy_kev)] = fluence
    if values.sum() == 0:
        raise ValueError(f"{energy_kev} keV is not on the 1 keV grid")
    return Spectrum(ENERGY_GRID_KEV, values, kvp=150.0, mas=1.0)


def make_bench_scene(
    *,
    materials: list[str] | None = None,
    pixels: tuple[int, int] = (64, 64),
    detector_size_mm: tuple[float, float] = (100.0, 100.0),
    sid: float = 2000.0,
    sod: float = 1000.0,
    view: str = "AP",
    mono_kev: float | None = None,
    kvp: float = 80.0,
    mas: float = 1.0,
) -> Scene:
    """A minimal, fully-controlled scene: point source, no heel, no off-focus.

    Every non-ideality that would obscure an analytic comparison is switched off, so a
    validation test measures the quantity it claims to measure.
    """
    db = MaterialDatabase([get_preset(m) for m in (materials or ["Water"])])
    scene = Scene(db)

    src_node = scene.add_source(
        kvp=kvp, mas=mas, heel_enabled=False, off_focus_fraction=0.0
    )
    assert src_node.source is not None
    src_node.source.focal_spot = focal_spot_preset("point")
    if mono_kev is not None:
        spec = monochromatic_spectrum(mono_kev)
        src_node.source.spectrum = lambda mas=None, _s=spec: _s  # type: ignore[assignment,method-assign]

    det_node = scene.add_detector(pixels=pixels)
    assert det_node.detector is not None
    det_node.detector.geometry.size_mm = detector_size_mm

    scene.place_source_detector(sid=sid, sod=sod, view=view, isocenter=np.zeros(3))
    return scene


def exact_settings(**overrides: object):  # type: ignore[no-untyped-def]
    """Render settings with every stochastic and cosmetic stage disabled."""
    from xraysim.api.facade import RenderSettings

    settings = RenderSettings(
        apply_noise=False,
        apply_mtf=False,
        apply_postproc=False,
        digitize=False,
        focal_spot_mode="fast",
    )
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


@pytest.fixture
def bench_scene() -> Scene:
    """Default analytic bench scene at 60 keV monochromatic."""
    return make_bench_scene(mono_kev=60.0)
