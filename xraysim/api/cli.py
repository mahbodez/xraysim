"""Command-line interface.

Covers the milestone-1 requirement for "a CLI that plots mu(E) and spectra", plus scene
rendering, sweeps and a self-check that reports what the install can actually do.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from xraysim.core.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


def _cmd_materials(args: argparse.Namespace) -> int:
    """List presets or print one material's derived quantities."""
    from xraysim.materials.presets import get_preset, preset_names

    if args.name is None:
        for name in preset_names():
            m = get_preset(name)
            print(f"{name:<32s} rho={m.density:<9.4f} Zeff={m.effective_z:6.2f}")
        return 0

    m = get_preset(args.name)
    print(f"{m.name}")
    print(f"  density        {m.density} g/cm3")
    print(f"  composition    {', '.join(f'{k}:{v:.6f}' for k, v in m.composition.items())}")
    print(f"  effective Z    {m.effective_z:.3f}")
    print(f"  electrons/g    {m.electron_density_per_g:.4e}")
    print(f"  provenance     {m.source}")
    print("\n  E [keV]   mu/rho [cm2/g]   mu [1/cm]")
    for e in (20, 30, 40, 50, 60, 80, 100, 120, 150):
        mu_rho = float(m.mu_over_rho[e - 1])
        print(f"  {e:6d}   {mu_rho:12.5f}   {mu_rho * m.density:10.5f}")
    if args.plot:
        _plot_mu(m, args.plot)
    return 0


def _plot_mu(material: object, path: str) -> None:
    """Write a log-log mu/rho plot (section 3.4)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from xraysim.core.units import ENERGY_GRID_KEV

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(ENERGY_GRID_KEV, material.mu_over_rho, label=r"$\mu/\rho$ [cm$^2$/g]")  # type: ignore[attr-defined]
    ax.loglog(ENERGY_GRID_KEV, material.mu, "--", label=r"$\mu$ [1/cm]")  # type: ignore[attr-defined]
    ax.set_xlabel("Energy [keV]")
    ax.set_ylabel("Attenuation")
    ax.set_title(f"{material.name} (NIST-derived)")  # type: ignore[attr-defined]
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


def _cmd_spectrum(args: argparse.Namespace) -> int:
    """Print or plot a tube spectrum and its beam quality."""
    from xraysim.spectra.filtration import Filter
    from xraysim.spectra.hvl import beam_quality
    from xraysim.spectra.tube import tube_spectrum

    filters = [Filter("Aluminium", args.al, "inherent")]
    if args.cu:
        filters.append(Filter("Copper", args.cu))

    from xraysim.spectra.filtration import apply_filtration

    spec = apply_filtration(tube_spectrum(args.kvp, args.mas), filters)
    q = beam_quality(spec)
    print(f"{args.kvp:g} kVp, {args.mas:g} mAs, {args.al:g} mm Al"
          + (f" + {args.cu:g} mm Cu" if args.cu else ""))
    print(f"  total fluence      {q.total_fluence_per_mm2:.4e} photons/mm2 @1000 mm")
    print(f"  air kerma          {q.air_kerma_ugy:.3f} uGy")
    print(f"  mean energy        {q.mean_energy_kev:.2f} keV")
    print(f"  effective energy   {q.effective_energy_kev:.2f} keV")
    print(f"  HVL1               {q.hvl1_mm_al:.4f} mm Al")
    print(f"  HVL2               {q.hvl2_mm_al:.4f} mm Al")
    print(f"  homogeneity coeff  {q.homogeneity_coefficient:.4f}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(spec.energies_kev, spec.fluence)
        ax.set_xlabel("Energy [keV]")
        ax.set_ylabel(r"Fluence [photons mm$^{-2}$ mAs$^{-1}$ keV$^{-1}$]")
        ax.set_title(f"W anode, {args.kvp:g} kVp, HVL1 = {q.hvl1_mm_al:.2f} mm Al")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)
        print(f"wrote {args.plot}")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    """Render a scene file."""
    import xraysim as xs
    from xraysim.core.serialize import load_scene

    scene = load_scene(args.scene)
    settings = xs.RenderSettings(
        backend=args.backend,
        subsamples=args.subsamples,
        seed=args.seed,
        apply_noise=not args.no_noise,
        apply_postproc=not args.no_postproc,
    )
    result = xs.render(scene, tuple(args.aovs), settings=settings)
    out = result.save(args.out, sidecar=True)
    print(f"wrote {out}")
    print(f"  overflow pixels: {result.aovs.overflow_count}")
    print(f"  timing: {result.sidecar['timing_seconds']}")
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    """Run a sweep from a JSON description."""
    import json

    from xraysim.api import rand
    from xraysim.api.batch import Sweep

    spec = json.loads(Path(args.config).read_text(encoding="utf-8"))
    kinds = {
        "uniform": rand.Uniform, "normal": rand.Normal, "loguniform": rand.LogUniform,
        "choice": rand.Choice, "seed": rand.Seed, "constant": rand.Constant,
    }
    randomize = {}
    for key, value in spec.get("randomize", {}).items():
        kind = value.pop("kind")
        randomize[key] = kinds[kind](**value)

    sweep = Sweep(
        scene_template=spec["scene_template"],
        n=int(spec.get("n", 10)),
        seed=int(spec.get("seed", 0)),
        randomize=randomize,
        outputs=spec.get("outputs", ["intensity_postproc"]),
        out_dir=spec.get("out_dir", "dataset"),
    )
    if args.dry_run:
        for row in sweep.dry_run(5):
            print(row)
        return 0
    result = sweep.run(workers=args.workers, resume=not args.no_resume)
    print(f"rendered {result.n_rendered}, skipped {result.n_skipped} -> {result.manifest_path}")
    return 0


def _cmd_settings(args: argparse.Namespace) -> int:
    """Show the resolved settings, or where they come from (spec v2 section 5.4)."""
    from xraysim.core.settings import path_to_env_var, settings

    store = settings()
    if args.paths:
        for pattern in args.paths:
            for path in store.paths(pattern):
                spec = store.spec(path)
                print(f"{path}")
                print(f"  value      {store.get(path)!r}  (from {store.source_layer(path).name})")
                print(f"  default    {spec.default!r}")
                print(f"  label      {spec.label}   [{spec.category}]")
                if spec.choices:
                    print(f"  choices    {', '.join(spec.choices)}")
                if spec.tooltip:
                    print(f"  tooltip    {spec.tooltip}")
                print(f"  env        {path_to_env_var(path)}")
        return 0
    for path, value in store.resolved().items():
        marker = "" if store.source_layer(path).name == "DEFAULT" else " *"
        print(f"{path:<52s} {value!r}{marker}")
    print("\n* = overridden. Precedence: defaults < preferences < scene < env < CLI < API")
    return 0


def _cmd_selfcheck(args: argparse.Namespace) -> int:
    """Report what this installation can do, honestly."""
    import platform

    import xraysim as xs
    from xraysim.render.backend import available_backends

    print(f"xraysim {xs.__version__}")
    print(f"python  {sys.version.split()[0]} on {platform.system()} {platform.machine()}")

    try:
        from xraysim.materials.xcom import get_table

        table = get_table()
        print(f"NIST tables: OK (Z=1..{table.z_max}, {table.energy_grid_kev.size} energies)")
    except Exception as exc:
        print(f"NIST tables: MISSING ({exc})")

    try:
        from xraysim.spectra.tube import get_spectrum_table

        st = get_spectrum_table()
        print(f"spectra:     OK ({st.kvp_grid.min()}-{st.kvp_grid.max()} kVp)")
    except Exception as exc:
        print(f"spectra:     MISSING ({exc})")

    print(f"backends:    {', '.join(available_backends())}")
    try:
        import warp as wp

        wp.init()
        if wp.is_cuda_available():
            print(f"CUDA:        {wp.get_device('cuda:0').name}")
        else:
            print("CUDA:        not available -- CPU only")
    except Exception as exc:
        print(f"warp:        unavailable ({exc})")

    if platform.system() == "Darwin":
        print(
            "\nNOTE: Warp has no Metal backend, so on macOS the renderer runs on the CPU\n"
            "      only -- expect seconds per frame, not 30 fps. macOS is supported as a\n"
            "      functional platform, not a real-time one (specification section 13.4)."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(prog="xraysim", description=__doc__)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="override a setting, e.g. --set viewport.aa.mode=fxaa (spec v2 section 5.4)",
    )
    parser.add_argument(
        "--no-config",
        action="store_true",
        help="ignore the user preferences file and run from schema defaults",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("materials", help="list or inspect materials")
    p.add_argument("name", nargs="?")
    p.add_argument("--plot", help="write a mu(E) plot to this path")
    p.set_defaults(func=_cmd_materials)

    p = sub.add_parser("spectrum", help="tube spectrum and beam quality")
    p.add_argument("--kvp", type=float, default=80.0)
    p.add_argument("--mas", type=float, default=1.0)
    p.add_argument("--al", type=float, default=2.5, help="mm Al inherent filtration")
    p.add_argument("--cu", type=float, default=0.0, help="mm Cu added filtration")
    p.add_argument("--plot", help="write a spectrum plot to this path")
    p.set_defaults(func=_cmd_spectrum)

    p = sub.add_parser("render", help="render a scene file")
    p.add_argument("scene")
    p.add_argument("-o", "--out", default="out/render.tiff")
    p.add_argument("--backend", default="auto")
    p.add_argument("--subsamples", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--aovs", nargs="*", default=["intensity"])
    p.add_argument("--no-noise", action="store_true")
    p.add_argument("--no-postproc", action="store_true")
    p.set_defaults(func=_cmd_render)

    p = sub.add_parser("sweep", help="run a batch sweep from a JSON config")
    p.add_argument("config")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=_cmd_sweep)

    p = sub.add_parser("settings", help="show resolved settings and where they come from")
    p.add_argument("paths", nargs="*", help="dotted paths or globs; omit to list everything")
    p.set_defaults(func=_cmd_settings)

    p = sub.add_parser("selfcheck", help="report installation capabilities")
    p.set_defaults(func=_cmd_selfcheck)

    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    _apply_settings(args)
    result: int = args.func(args)
    return result


def _apply_settings(args: argparse.Namespace) -> None:
    """Load the preference tier and apply ``--set`` overrides, in precedence order."""
    from xraysim.core.settings import load_preferences, settings
    from xraysim.core.settings.spec import SettingsError

    store = settings()
    if not getattr(args, "no_config", False):
        load_preferences(store)
        store.apply_env()
    try:
        store.apply_cli(getattr(args, "overrides", []) or [])
    except SettingsError as exc:
        raise SystemExit(f"xraysim: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
