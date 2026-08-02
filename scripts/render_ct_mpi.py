"""Template-driven CT rendering with optional MPI export.

This module loads a scene template JSON, swaps the referenced CT volume path, renders
one or many volumes, and can export the MPI result as a compressed NumPy bundle.

It is designed to work both as a CLI and as a programmatic helper.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import xraysim as xs
from xraysim.core.serialize import scene_from_dict

# For use with `from scripts.render_ct_mpi import *`
__all__ = [
    "RenderedCTVolume",
    "TemplateRenderSpec",
    "build_arg_parser",
    "load_template_scene_dict",
    "main",
    "prepare_scene_for_volume",
    "render_many",
    "render_one",
]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _volume_stem(path: Path) -> str:
    name = path.name
    if name.lower().endswith(".nii.gz"):
        return name[:-7]
    return path.stem


def _scene_to_dict(template_scene: str | Path | dict[str, Any] | xs.Scene) -> dict[str, Any]:
    if isinstance(template_scene, xs.Scene):
        return copy.deepcopy(template_scene.to_dict())
    if isinstance(template_scene, (str, Path)):
        return load_template_scene_dict(template_scene)
    return copy.deepcopy(template_scene)


def _resolve_volume_node(scene_data: dict[str, Any], volume_node_name: str | None) -> dict[str, Any]:
    volume_nodes = [node for node in scene_data.get("nodes", []) if node.get("kind") == "volume"]
    if not volume_nodes:
        raise ValueError("template scene does not contain any volume nodes")
    if volume_node_name is None:
        if len(volume_nodes) != 1:
            raise ValueError(
                "template scene contains multiple volume nodes; pass volume_node_name to "
                "choose which one to replace"
            )
        return volume_nodes[0]

    for node in volume_nodes:
        if node.get("name") == volume_node_name:
            return node
    raise KeyError(f"volume node {volume_node_name!r} was not found in the template scene")


def load_template_scene_dict(template_path: str | Path) -> dict[str, Any]:
    """Read the template scene JSON as a mutable dict."""
    path = Path(template_path)
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_scene_for_volume(
    template_scene: str | Path | dict[str, Any] | xs.Scene,
    volume_path: str | Path,
    *,
    volume_node_name: str | None = None,
) -> xs.Scene:
    """Build a fresh scene from a template, swapping in one CT volume.

    Parameters
    ----------
    template_scene
        Scene JSON path, JSON-like dict, or a live :class:`xraysim.Scene` template.
    volume_path
        CT volume file to load in place of the template's referenced volume asset.
    volume_node_name
        Optional name of the volume node to replace when the template has more than one.
    """
    scene_data = _scene_to_dict(template_scene)
    volume_node = _resolve_volume_node(scene_data, volume_node_name)
    volume_node["source_path"] = str(Path(volume_path).expanduser().resolve())

    base_dir = Path(template_scene).expanduser().resolve().parent if isinstance(
        template_scene, (str, Path)
    ) else None
    return scene_from_dict(scene_data, base_dir=base_dir)


def _merge_settings(
    settings: xs.RenderSettings | None,
    mpi: xs.MPIConfig | None,
    aovs: Sequence[str],
) -> xs.RenderSettings:
    cfg = replace(settings) if settings is not None else xs.RenderSettings()
    cfg.aovs = tuple(aovs)
    if mpi is not None:
        cfg.mpi = mpi
    return cfg


def _save_mpi_bundle(result: xs.RenderResult, out_prefix: Path) -> Path | None:
    if result.mpi is None:
        return None

    mpi = result.mpi
    arrays: dict[str, Any] = {
        "planes": mpi.planes,
        "carrier": mpi.carrier,
        "carrier_reference": mpi.carrier_reference,
        "condition": mpi.condition,
        "plane_depths_mm": mpi.plane_depths_mm,
        "plane_magnification": mpi.plane_magnification,
    }
    if mpi.lambda_planes is not None:
        arrays["lambda_planes"] = mpi.lambda_planes

    npz_path = out_prefix.with_suffix(".mpi.npz")
    np.savez_compressed(npz_path, **arrays)
    json_path = out_prefix.with_suffix(".mpi.json")
    json_path.write_text(json.dumps(mpi.to_dict(), indent=2, default=_json_default), encoding="utf-8")
    return npz_path


@dataclass
class RenderedCTVolume:
    """Outputs generated for one source CT volume."""

    volume_path: Path
    scene_path: Path | None
    image_path: Path
    scene_json_path: Path | None
    mpi_bundle_path: Path | None
    result: xs.RenderResult


@dataclass
class TemplateRenderSpec:
    """One or more renders driven by a scene template and CT volume paths."""

    template_scene: str | Path | dict[str, Any] | xs.Scene
    volume_paths: Sequence[str | Path]
    out_dir: str | Path
    volume_node_name: str | None = None
    aovs: Sequence[str] = ("intensity", "mpi")
    settings: xs.RenderSettings | None = None
    mpi: xs.MPIConfig | None = None
    image_format: str = "tiff"
    normalize: bool = False
    write_scene_json: bool = True
    write_mpi_bundle: bool = True
    overwrite: bool = True


def render_one(
    template_scene: str | Path | dict[str, Any] | xs.Scene,
    volume_path: str | Path,
    out_dir: str | Path,
    *,
    volume_node_name: str | None = None,
    aovs: Sequence[str] = ("intensity", "mpi"),
    settings: xs.RenderSettings | None = None,
    mpi: xs.MPIConfig | None = None,
    image_format: str = "tiff",
    normalize: bool = False,
    write_scene_json: bool = True,
    write_mpi_bundle: bool = True,
    overwrite: bool = True,
) -> RenderedCTVolume:
    """Render one CT volume using a scene template."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    volume = Path(volume_path)
    template_path: Path | None = (
        Path(template_scene).expanduser().resolve() if isinstance(template_scene, (str, Path)) else None
    )
    scene = prepare_scene_for_volume(
        template_scene,
        volume,
        volume_node_name=volume_node_name,
    )
    cfg = _merge_settings(settings, mpi, aovs)
    result = xs.render(scene, tuple(aovs), settings=cfg)

    stem = _volume_stem(volume)
    image_path = out_root / f"{stem}.{image_format.lstrip('.')}"
    if image_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {image_path}")

    saved_image = result.save(image_path, sidecar=True, normalize=normalize)

    scene_json_path: Path | None = None
    if write_scene_json:
        scene_json_path = out_root / f"{stem}.scene.json"
        if scene_json_path.exists() and not overwrite:
            raise FileExistsError(f"output already exists: {scene_json_path}")
        scene_json_path.write_text(json.dumps(scene.to_dict(), indent=2, default=_json_default), encoding="utf-8")

    mpi_bundle_path: Path | None = None
    if write_mpi_bundle:
        mpi_bundle_path = _save_mpi_bundle(result, out_root / stem)

    return RenderedCTVolume(
        volume_path=volume,
        scene_path=template_path,
        image_path=saved_image,
        scene_json_path=scene_json_path,
        mpi_bundle_path=mpi_bundle_path,
        result=result,
    )


def render_many(
    template_scene: str | Path | dict[str, Any] | xs.Scene,
    volume_paths: Sequence[str | Path],
    out_dir: str | Path,
    **kwargs: Any,
) -> list[RenderedCTVolume]:
    """Render several CT volumes with the same template and rendering options."""
    return [render_one(template_scene, volume_path, out_dir, **kwargs) for volume_path in volume_paths]


def _parse_aovs(values: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for value in values:
        for part in value.split(","):
            item = part.strip()
            if item:
                out.append(item)
    return tuple(out)


def _build_render_settings(args: argparse.Namespace) -> xs.RenderSettings:
    return xs.RenderSettings(
        backend=args.backend,
        subsamples=args.subsamples,
        resolution_scale=args.resolution_scale,
        focal_spot_mode=args.focal_spot_mode,
        focal_spot_samples=args.focal_spot_samples,
        apply_noise=not args.no_noise,
        apply_mtf=not args.no_mtf,
        apply_postproc=not args.no_postproc,
        seed=args.seed,
        photon_counting=args.photon_counting,
        digitize=not args.no_digitize,
    )


def _build_mpi_config(args: argparse.Namespace) -> xs.MPIConfig | None:
    if not args.enable_mpi:
        return None
    bin_range_mm = None
    if args.mpi_bin_range is not None:
        bin_range_mm = (float(args.mpi_bin_range[0]), float(args.mpi_bin_range[1]))
    return xs.MPIConfig(
        n_planes=args.mpi_planes,
        bin_anchor=args.mpi_bin_anchor,
        bin_range_mm=bin_range_mm,
        bin_spacing=args.mpi_bin_spacing,
        carrier_mode=args.mpi_carrier_mode,
        e_eff_kev=args.mpi_e_eff,
        store_material_planes=args.mpi_store_material_planes,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(
        prog="render_ct_mpi.py",
        description="Render CT volumes from a scene template and optionally export MPI bundles.",
    )
    parser.add_argument("--template", required=True, help="Scene template JSON path")
    parser.add_argument(
        "--volume",
        dest="volumes",
        action="append",
        default=[],
        help="CT volume path to render; repeat for multiple volumes",
    )
    parser.add_argument(
        "--volume-list",
        help="Text file containing one volume path per line; blank lines and # comments ignored",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--volume-node-name", help="Name of the volume node to replace")
    parser.add_argument(
        "--aovs",
        nargs="+",
        default=["intensity", "mpi"],
        help="Requested outputs, e.g. intensity mpi",
    )
    parser.add_argument("--image-format", default="tiff", help="Image format extension")
    parser.add_argument("--normalize", action="store_true", help="Normalize image before save")
    parser.add_argument("--no-scene-json", action="store_true", help="Do not save the resolved scene")
    parser.add_argument("--no-mpi-bundle", action="store_true", help="Do not save the MPI bundle")
    parser.add_argument("--no-overwrite", action="store_true", help="Fail if an output already exists")

    parser.add_argument("--backend", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--subsamples", type=int, default=1)
    parser.add_argument("--resolution-scale", type=float, default=1.0)
    parser.add_argument("--focal-spot-mode", default="fast", choices=("fast", "accurate"))
    parser.add_argument("--focal-spot-samples", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-noise", action="store_true")
    parser.add_argument("--no-mtf", action="store_true")
    parser.add_argument("--no-postproc", action="store_true")
    parser.add_argument(
        "--photon-counting",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the detector's photon-counting mode",
    )
    parser.add_argument("--no-digitize", action="store_true", help="Keep the detector output floating-point")

    parser.add_argument("--enable-mpi", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mpi-planes", type=int, default=32)
    parser.add_argument(
        "--mpi-bin-anchor",
        default="adaptive",
        choices=("adaptive", "fixed"),
    )
    parser.add_argument(
        "--mpi-bin-range",
        nargs=2,
        type=float,
        metavar=("Z_NEAR_MM", "Z_FAR_MM"),
        help="Source-distance range for fixed binning",
    )
    parser.add_argument(
        "--mpi-bin-spacing",
        default="uniform",
        choices=("uniform", "equal_mass"),
    )
    parser.add_argument(
        "--mpi-carrier-mode",
        default="poly_split",
        choices=("mono_consistent", "poly_split"),
    )
    parser.add_argument("--mpi-e-eff", type=float, help="Explicit effective energy [keV]")
    parser.add_argument(
        "--mpi-store-material-planes",
        action="store_true",
        help="Store the per-material MPI planes in the bundle",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def _expand_volume_inputs(args: argparse.Namespace) -> list[Path]:
    volumes = [Path(v) for v in args.volumes]
    if args.volume_list:
        for raw_line in Path(args.volume_list).read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            volumes.append(Path(line))
    return volumes


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    from xraysim.core.logging_config import configure_logging

    configure_logging(args.log_level)

    volume_paths = _expand_volume_inputs(args)
    if not volume_paths:
        parser.error("provide at least one --volume or --volume-list entry")

    spec = TemplateRenderSpec(
        template_scene=Path(args.template),
        volume_paths=volume_paths,
        out_dir=Path(args.out_dir),
        volume_node_name=args.volume_node_name,
        aovs=_parse_aovs(args.aovs),
        settings=_build_render_settings(args),
        mpi=_build_mpi_config(args),
        image_format=args.image_format,
        normalize=args.normalize,
        write_scene_json=not args.no_scene_json,
        write_mpi_bundle=not args.no_mpi_bundle,
        overwrite=not args.no_overwrite,
    )

    results = render_many(
        spec.template_scene,
        spec.volume_paths,
        spec.out_dir,
        volume_node_name=spec.volume_node_name,
        aovs=spec.aovs,
        settings=spec.settings,
        mpi=spec.mpi,
        image_format=spec.image_format,
        normalize=spec.normalize,
        write_scene_json=spec.write_scene_json,
        write_mpi_bundle=spec.write_mpi_bundle,
        overwrite=spec.overwrite,
    )

    for item in results:
        print(f"wrote {item.image_path}")
        if item.scene_json_path is not None:
            print(f"  scene: {item.scene_json_path}")
        if item.mpi_bundle_path is not None:
            print(f"  mpi:   {item.mpi_bundle_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())