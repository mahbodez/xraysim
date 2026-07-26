"""Optional REST API (specification section 11.3).

A thin wrapper over :mod:`xraysim.api.facade`. Explicitly deferred to the final
milestone, and optional: FastAPI is an extra (``pip install xraysim[rest]``), and nothing
else in the package imports this module.

Endpoints::

    POST /render      scene JSON -> PNG (or JSON with base64 payload)
    GET  /materials   the shipped material library
    GET  /presets     technique and detector presets
    GET  /health      liveness plus backend/device report

Run with::

    uvicorn xraysim.api.rest:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
import io
from typing import Any

from xraysim.core.logging_config import get_logger

logger = get_logger(__name__)

_IMPORT_ERROR = (
    "FastAPI is not installed. The REST layer is optional:\n"
    "    pip install 'xraysim[rest]'"
)


def create_app() -> Any:
    """Build the FastAPI application.

    Kept as a factory rather than a module-level import so that importing this module
    without FastAPI installed raises a clear message instead of an ImportError from deep
    inside a dependency.
    """
    try:
        from fastapi import Body, FastAPI, HTTPException
        from fastapi.responses import JSONResponse, Response
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(_IMPORT_ERROR) from exc

    import numpy as np

    import xraysim as xs
    from xraysim.api.presets import DETECTORS, TECHNIQUES
    from xraysim.core.serialize import scene_from_dict
    from xraysim.materials.presets import preset_materials
    from xraysim.render.backend import available_backends, get_backend

    app = FastAPI(
        title="xraysim",
        version=xs.__version__,
        description="Physically-grounded X-ray projection rendering.",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Liveness and capability report."""
        backend = get_backend("auto")
        return {
            "status": "ok",
            "version": xs.__version__,
            "backends": available_backends(),
            "device": backend.device_description(),
        }

    @app.get("/materials")
    def materials() -> dict[str, Any]:
        """The shipped material library, with provenance."""
        return {
            name: {
                "density_g_cm3": m.density,
                "composition": m.composition,
                "effective_z": m.effective_z,
                "source": m.source,
            }
            for name, m in preset_materials().items()
        }

    @app.get("/presets")
    def presets() -> dict[str, Any]:
        """Technique and detector presets."""
        return {
            "techniques": {k: v.to_dict() for k, v in TECHNIQUES.items()},
            "detectors": {
                k: {
                    "size_mm": list(v.size_mm),
                    "pixels": list(v.pixels),
                    "scintillator": v.scintillator,
                    "thickness_mm": v.thickness_mm,
                }
                for k, v in DETECTORS.items()
            },
        }

    @app.post("/render")
    def render(payload: dict[str, Any] = Body(...)) -> Response:
        """Render a scene.

        Body::

            {
              "scene":    { ... xraysim scene JSON ... },
              "settings": { "subsamples": 1, "seed": 0, ... },
              "format":   "png" | "json"
            }

        Assets referenced by the scene must exist on the *server's* filesystem; the REST
        layer does not upload geometry.
        """
        try:
            scene = scene_from_dict(payload["scene"])
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid scene: {exc}") from exc

        settings = xs.RenderSettings(**payload.get("settings", {}))
        try:
            result = xs.render(scene, ("intensity",), settings=settings)
        except Exception as exc:
            logger.exception("REST render failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        image = np.asarray(result.intensity, dtype=np.float64)
        lo, hi = float(image.min()), float(image.max())
        norm = ((image - lo) / max(hi - lo, 1e-12) * 65535).astype(np.uint16)

        if payload.get("format", "png") == "json":
            return JSONResponse(
                {
                    "shape": list(norm.shape),
                    "dtype": "uint16",
                    "data_base64": base64.b64encode(norm.tobytes()).decode("ascii"),
                    "sidecar": result.sidecar,
                }
            )

        from PIL import Image as PILImage

        buffer = io.BytesIO()
        PILImage.fromarray((norm >> 8).astype(np.uint8)).save(buffer, format="PNG")
        return Response(content=buffer.getvalue(), media_type="image/png")

    return app


def __getattr__(name: str) -> Any:
    """Lazily build ``app`` so ``uvicorn xraysim.api.rest:app`` works."""
    if name == "app":
        return create_app()
    raise AttributeError(name)
