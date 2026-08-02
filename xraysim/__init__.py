"""xraysim -- a real-time, physically-grounded X-ray projection engine.

This is **not** a ray tracer. There are no secondary rays, no reflection, no refraction,
no recursion and no Monte Carlo integration in the core renderer. At diagnostic X-ray
energies the refractive index is ``n = 1 - delta + i*beta`` with ``delta ~ 1e-6``, so
refraction and specular reflection are physically negligible. Image formation is a **line
integral of attenuation** along straight rays from a source point to detector pixels.

Rendering is split into two decoupled passes (specification section 0.2):

**Pass A -- geometry** (expensive, cached)
    For each detector pixel, the mass-thickness vector
    ``Lambda_m = integral rho(x) chi_m(x) dl`` in g/cm^2.

**Pass B -- spectral** (cheap, re-runnable)
    ``S = sum_E Phi(E) A_pix eta(E) w(E) exp(-sum_m (mu/rho)_m(E) Lambda_m)``.

The geometry cost is independent of the number of energy bins, so changing kVp,
filtration, mAs, detector material or a material's elemental composition re-runs only
Pass B.

Importing this package must never import PySide6 or moderngl (validation test V14).

Quick start
-----------
::

    import xraysim as xs

    scene = xs.Scene()
    scene.add_mesh("phantom.stl", material="Water")
    scene.add_source(xs.presets.CHEST_PA.make_source())
    scene.add_detector(xs.presets.DR_CSI_43x43.make(), pixels=(1024, 1024))
    scene.place_source_detector(sid=1800, view="PA")

    img = xs.render(scene, aovs=["intensity", "lambda"])
    img.save("out/case001.tiff", sidecar=True)
"""

from __future__ import annotations

__version__ = "0.1.0"

from xraysim.api import presets
from xraysim.api.facade import (
    MPIConfig,
    RenderResult,
    RenderSettings,
    auto_exposure,
    build_ray_bundle,
    render,
)
from xraysim.core.logging_config import configure_logging, get_logger
from xraysim.core.scene import Scene
from xraysim.core.transform import Transform
from xraysim.core.units import mass_thickness
from xraysim.geometry.hu_map import HUMap, HUSegment, hu_maps
from xraysim.materials.database import MaterialDatabase
from xraysim.materials.material import Material
from xraysim.materials.presets import get_preset, preset_names
from xraysim.spectra.filtration import Filter
from xraysim.spectra.hvl import beam_quality, half_value_layer
from xraysim.spectra.tube import tube_spectrum

__all__ = [
    "Filter",
    "HUMap",
    "HUSegment",
    "MPIConfig",
    "Material",
    "MaterialDatabase",
    "RenderResult",
    "RenderSettings",
    "Scene",
    "Transform",
    "__version__",
    "auto_exposure",
    "beam_quality",
    "build_ray_bundle",
    "configure_logging",
    "get_logger",
    "get_preset",
    "half_value_layer",
    "hu_maps",
    "mass_thickness",
    "preset_names",
    "presets",
    "render",
    "tube_spectrum",
]


def __getattr__(name: str) -> object:
    """Lazily expose the optional subpackages so importing xraysim stays cheap."""
    if name == "batch":
        from xraysim.api import batch

        return batch
    if name == "rand":
        from xraysim.api import rand

        return rand
    raise AttributeError(f"module 'xraysim' has no attribute {name!r}")
