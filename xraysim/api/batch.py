"""Batch synthetic-radiograph generation (specification section 11.2).

Requirements this module is built around, all of them non-negotiable for a research tool:

* **deterministic given a seed** -- values are drawn per ``(seed, item index, parameter
  name)``, never from a shared advancing stream;
* **``resume=True`` skips completed items** -- and because sampling is index-addressed,
  the resumed run produces exactly the values the interrupted one would have;
* **a manifest CSV** listing every item;
* **a JSON sidecar per sample** carrying the complete resolved parameter set, the library
  version and the git commit hash.

The intended use case in section 11.2: rendering the same CT at controlled rotations with
per-organ projected masks as ground truth. That gives geometrically exact rotated
radiographs rather than approximate 2-D reprojections of a single view.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from xraysim.api.facade import RenderSettings, render
from xraysim.api.rand import Distribution
from xraysim.core.logging_config import get_logger
from xraysim.core.scene import Scene
from xraysim.core.serialize import load_scene
from xraysim.core.transform import quat_from_euler_xyz, quat_multiply

__all__ = ["Sweep", "SweepResult", "apply_parameter"]

logger = get_logger(__name__)

MANIFEST_NAME = "manifest.csv"


def apply_parameter(scene: Scene, path: str, value: Any) -> None:
    """Apply one dotted parameter path to a scene.

    Supported forms::

        object.<name>.rotation.z      rotate a node about world Z [rad]
        object.<name>.translation.x   move a node [mm]
        source.kvp / source.mas / source.<field>
        detector.noise_seed
        detector.<field>
        material.<name>.density

    Unknown paths raise, loudly. A silently ignored sweep parameter produces a dataset
    that looks varied and is not.
    """
    parts = path.split(".")
    root = parts[0]

    if root == "object":
        if len(parts) < 4:
            raise ValueError(f"object parameter needs object.<name>.<field>.<axis>: {path!r}")
        name = parts[1]
        field_name = parts[2]
        axis = parts[3]
        node = scene.find(name) or scene.get(name)
        if node is None:
            raise KeyError(f"sweep references unknown object {name!r}")
        axis_index = {"x": 0, "y": 1, "z": 2}[axis]

        if field_name in ("rotation", "rot"):
            euler = [0.0, 0.0, 0.0]
            euler[axis_index] = float(value)
            delta = quat_from_euler_xyz(*euler)
            node.transform.rotation = quat_multiply(delta, node.transform.rotation)
        elif field_name in ("translation", "position", "pos"):
            node.transform.translation[axis_index] = float(value)
        elif field_name == "scale":
            node.transform.scale[axis_index] = float(value)
        else:
            raise ValueError(f"unknown object field {field_name!r} in {path!r}")
        return

    if root == "source":
        node = scene.source_node
        if node is None or node.source is None:
            raise ValueError("sweep sets a source parameter but the scene has no source")
        attribute = ".".join(parts[1:])
        if not hasattr(node.source, attribute):
            raise AttributeError(f"XRaySource has no attribute {attribute!r}")
        setattr(node.source, attribute, value)
        node.source.invalidate()
        return

    if root == "detector":
        node = scene.detector_node
        if node is None or node.detector is None:
            raise ValueError("sweep sets a detector parameter but the scene has no detector")
        attribute = ".".join(parts[1:])
        if attribute == "noise_seed":
            node.detector.noise.seed = int(value)
            return
        if not hasattr(node.detector, attribute):
            raise AttributeError(f"Detector has no attribute {attribute!r}")
        setattr(node.detector, attribute, value)
        return

    if root == "material":
        if len(parts) < 3:
            raise ValueError(f"material parameter needs material.<name>.<field>: {path!r}")
        name, attribute = parts[1], parts[2]
        index = scene.materials.index_of(name)
        if attribute == "density":
            scene.update_material(index, density=float(value))
            return
        raise ValueError(f"unsupported material field {attribute!r}")

    raise ValueError(
        f"unknown sweep parameter root {root!r} in {path!r}; "
        "expected object/source/detector/material"
    )


@dataclass
class SweepResult:
    """Summary of a completed sweep."""

    out_dir: Path
    n_requested: int
    n_rendered: int
    n_skipped: int
    manifest_path: Path
    elapsed_seconds: float


@dataclass
class Sweep:
    """A declarative parameter sweep.

    Example::

        sweep = xs.batch.Sweep(
            scene_template="chest.json",
            n=5000,
            seed=1234,
            randomize={
                "object.patient.rotation.z": xs.rand.Normal(0, 5, unit="deg"),
                "source.kvp":                xs.rand.Uniform(100, 130),
                "source.mas":                xs.rand.LogUniform(1.0, 4.0),
                "detector.noise_seed":       xs.rand.Seed(),
            },
            outputs=["intensity_postproc", "object_mask"],
            out_dir="dataset/",
        )
        sweep.run(workers=1, resume=True)
    """

    scene_template: str | Path | Scene
    n: int
    seed: int = 0
    randomize: dict[str, Distribution] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=lambda: ["intensity_postproc"])
    out_dir: str | Path = "dataset"
    settings: RenderSettings = field(default_factory=RenderSettings)
    image_format: str = "tiff"
    name_template: str = "case{index:06d}"

    # ------------------------------------------------------------------ helpers
    def _load_scene(self) -> Scene:
        """Fresh scene for one item.

        Reloaded per item so randomised transforms never accumulate across the sweep --
        an easy and very hard-to-spot bug, because the images still look reasonable.
        """
        if isinstance(self.scene_template, Scene):
            raise RuntimeError(
                "pass a scene *file path* to Sweep so each item starts from a clean "
                "scene; reusing one live Scene accumulates randomised transforms"
            )
        return load_scene(self.scene_template)

    def sample_parameters(self, index: int) -> dict[str, Any]:
        """Resolved parameter values for one item."""
        return {
            name: dist.sample(self.seed, index, name)
            for name, dist in sorted(self.randomize.items())
        }

    def item_name(self, index: int) -> str:
        """Output stem for one item."""
        return self.name_template.format(index=index)

    # ------------------------------------------------------------------ main
    def run(self, workers: int = 1, resume: bool = True, progress: bool = True) -> SweepResult:
        """Render the sweep.

        ``workers`` is accepted for API compatibility; rendering is currently serial
        because a single CUDA context is shared and the GPU is the bottleneck anyway.
        Values above 1 log a notice rather than silently doing nothing.
        """
        if workers > 1:
            logger.info(
                "workers=%d requested; rendering serially (one CUDA context, and the "
                "GPU is already the bottleneck). Run several processes for more.",
                workers,
            )

        out = Path(self.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        images_dir = out / "images"
        images_dir.mkdir(exist_ok=True)

        manifest_path = out / MANIFEST_NAME
        done: set[str] = set()
        if resume and manifest_path.exists():
            with manifest_path.open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("status") == "ok":
                        done.add(row["name"])
            logger.info("resuming: %d item(s) already complete", len(done))

        fieldnames = ["index", "name", "image", "status", "seconds", *sorted(self.randomize)]
        write_header = not manifest_path.exists()
        t0 = time.perf_counter()
        n_rendered = 0
        n_skipped = 0

        with manifest_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()

            for index in range(self.n):
                name = self.item_name(index)
                if name in done:
                    n_skipped += 1
                    continue

                t_item = time.perf_counter()
                params = self.sample_parameters(index)
                scene = self._load_scene()
                for key, value in params.items():
                    apply_parameter(scene, key, value)

                settings = _copy_settings(self.settings)
                settings.seed = int(params.get("detector.noise_seed", self.seed + index))

                aov_names = _outputs_to_aovs(self.outputs)
                result = render(scene, aov_names, settings=settings)

                image_path = images_dir / f"{name}.{self.image_format}"
                result.sidecar["sweep"] = {
                    "index": index,
                    "seed": self.seed,
                    "parameters": {k: _jsonable(v) for k, v in params.items()},
                    "distributions": {k: d.to_dict() for k, d in self.randomize.items()},
                    "scene_template": str(self.scene_template),
                }
                result.save(image_path, sidecar=True)

                for output in self.outputs:
                    if output in ("intensity_postproc", "intensity"):
                        continue
                    data = result[_output_key(output)]
                    np.save(images_dir / f"{name}_{output}.npy", data)

                elapsed = time.perf_counter() - t_item
                writer.writerow(
                    {
                        "index": index,
                        "name": name,
                        "image": str(image_path.relative_to(out)),
                        "status": "ok",
                        "seconds": f"{elapsed:.3f}",
                        **{k: _jsonable(v) for k, v in params.items()},
                    }
                )
                fh.flush()
                n_rendered += 1

                if progress and (n_rendered % 10 == 0 or n_rendered == 1):
                    done_total = n_rendered + n_skipped
                    rate = n_rendered / max(time.perf_counter() - t0, 1e-9)
                    remaining = (self.n - done_total) / max(rate, 1e-9)
                    logger.info(
                        "sweep %d/%d (%.2f img/s, ~%.0f s remaining)",
                        done_total, self.n, rate, remaining,
                    )

        total = time.perf_counter() - t0
        logger.info(
            "sweep finished: %d rendered, %d skipped, %.1f s", n_rendered, n_skipped, total
        )
        return SweepResult(
            out_dir=out,
            n_requested=self.n,
            n_rendered=n_rendered,
            n_skipped=n_skipped,
            manifest_path=manifest_path,
            elapsed_seconds=total,
        )

    def dry_run(self, n: int = 5) -> list[dict[str, Any]]:
        """Resolved parameters for the first ``n`` items, without rendering.

        Worth running before a 5000-image sweep: it catches an unknown parameter path or
        a distribution with the wrong units in a second rather than an hour.
        """
        scene = self._load_scene()
        out = []
        for index in range(min(n, self.n)):
            params = self.sample_parameters(index)
            for key, value in params.items():
                apply_parameter(scene, key, value)  # validates the path
            out.append({"index": index, "name": self.item_name(index), **params})
        return out


def _copy_settings(settings: RenderSettings) -> RenderSettings:
    """Shallow copy so per-item seed changes do not leak between items."""
    import copy

    return copy.copy(settings)


def _output_key(output: str) -> str:
    """Map a sweep output name to a :class:`RenderResult` key."""
    return {"intensity_postproc": "intensity", "lambda": "lambda"}.get(output, output)


def _outputs_to_aovs(outputs: list[str]) -> tuple[str, ...]:
    """Which AOVs the geometry pass must produce for the requested outputs."""
    names = {"intensity"}
    for output in outputs:
        if output in ("object_mask", "lambda", "depth_first", "object_id", "path_length"):
            names.add(output)
    return tuple(sorted(names))


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars for CSV/JSON output."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    return value
