#!/usr/bin/env python3
"""Build ``xraysim/data/spectra_w.npz`` -- tungsten-anode X-ray tube spectra.

Provenance and licensing
------------------------
Generated with **SpekPy v2** (Bujila, Omar & Poludniowski), which implements the
validated semi-empirical tungsten-anode models of the SpekCalc / TASMIP family:

    G. Poludniowski, A. Omar, R. Bujila, P. Andreo,
    "SpekPy v2.0 -- a software toolkit for modeling x-ray tube spectra",
    Medical Physics 48(7):3630-3637, 2021.

    R. Bujila, A. Omar, G. Poludniowski,
    "A validation of SpekPy: A software toolkit for modelling X-ray tube spectra",
    Physica Medica 75:44-54, 2020.

SpekPy is MIT licensed (verified 2026-07; see docs/DEPENDENCIES.md), which is compatible
with this project's Apache-2.0 release. Specification section 4.1 forbids adding SpekPy
as a *runtime* dependency without a licence check and permits optional integration; it is
used here **at build time only**. Nothing in ``xraysim/`` imports it, and the shipped
``.npz`` is a plain data table.

What is stored
--------------
``fluence`` : ``(n_kvp, n_energy)`` float64
    Photon fluence per 1 keV bin, in **photons mm^-2 mAs^-1 at 1000 mm**, unfiltered
    (no inherent filtration whatsoever), for a 12 degree reference anode angle. This is
    exactly the normalisation required by specification section 4.1; inherent filtration
    is applied at runtime by ``xraysim.spectra.filtration`` so that it stays editable.
``hvl1_ref_mm_al`` / ``hvl2_ref_mm_al`` : ``(n_kvp,)`` float64
    SpekPy's own first and second half-value layers for the reference filtration
    (2.5 mm Al), used as the independent reference for validation test V6. Computing
    these with an independent implementation and comparing against xraysim's own HVL
    routine tests our filtration and HVL code, not just our arithmetic.

Usage
-----
    pip install spekpy        # build-time only
    python tools/build_spectra.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "xraysim" / "data" / "spectra_w.npz"

KVP_MIN = 40
KVP_MAX = 150
KVP_STEP = 1

E_MIN_KEV = 1
E_MAX_KEV = 200
ENERGY_GRID = np.arange(E_MIN_KEV, E_MAX_KEV + 1, dtype=np.float64)

REFERENCE_ANODE_ANGLE_DEG = 12.0
REFERENCE_DISTANCE_CM = 100.0  # = 1000 mm, per specification section 4.1
REFERENCE_HVL_FILTRATION_MM_AL = 2.5

FINE_BIN_KEV = 0.1  # SpekPy sampling, integrated into the 1 keV bins below
CM2_PER_MM2 = 0.01  # photons/cm^2 -> photons/mm^2


def rebin_to_integer_kev(k_fine: np.ndarray, phi_fine: np.ndarray) -> np.ndarray:
    """Integrate a finely sampled differential spectrum into integer-centred 1 keV bins.

    SpekPy returns differential fluence ``dPhi/dE`` [photons cm^-2 keV^-1] at bin
    centres. xraysim's canonical grid point ``E`` represents the bin ``[E-0.5, E+0.5)``,
    so the fluence in that bin is the integral of ``dPhi/dE`` across it. Summing the fine
    samples times their width is that integral to O(dk^2).
    """
    out = np.zeros(ENERGY_GRID.size, dtype=np.float64)
    # Bin index for each fine sample: E in [n-0.5, n+0.5) -> n
    idx = np.rint(k_fine).astype(int) - E_MIN_KEV
    valid = (idx >= 0) & (idx < out.size)
    np.add.at(out, idx[valid], phi_fine[valid] * FINE_BIN_KEV)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--anode-angle", type=float, default=REFERENCE_ANODE_ANGLE_DEG)
    args = ap.parse_args()

    try:
        import spekpy as sp
    except ImportError:
        print(
            "spekpy is required to (re)generate the spectrum tables and is a BUILD-TIME\n"
            "dependency only:  pip install spekpy\n"
            "The shipped xraysim/data/spectra_w.npz already contains the generated data.",
            file=sys.stderr,
        )
        return 1

    kvps = np.arange(KVP_MIN, KVP_MAX + KVP_STEP, KVP_STEP, dtype=np.int32)
    fluence = np.zeros((kvps.size, ENERGY_GRID.size), dtype=np.float64)
    hvl1 = np.zeros(kvps.size, dtype=np.float64)
    hvl2 = np.zeros(kvps.size, dtype=np.float64)

    for i, kvp in enumerate(kvps):
        # Unfiltered spectrum at the reference distance, per mAs.
        spek = sp.Spek(
            kvp=float(kvp),
            th=args.anode_angle,
            dk=FINE_BIN_KEV,
            mas=1.0,
            z=REFERENCE_DISTANCE_CM,
        )
        k_fine, phi_fine = spek.get_spectrum(edges=False)
        fluence[i] = rebin_to_integer_kev(np.asarray(k_fine), np.asarray(phi_fine)) * CM2_PER_MM2

        # Independent HVL reference for validation test V6, at the reference filtration.
        ref = sp.Spek(
            kvp=float(kvp),
            th=args.anode_angle,
            dk=FINE_BIN_KEV,
            mas=1.0,
            z=REFERENCE_DISTANCE_CM,
        )
        ref.filter("Al", REFERENCE_HVL_FILTRATION_MM_AL)
        hvl1[i] = float(ref.get_hvl1())
        hvl2[i] = float(ref.get_hvl2())

        if kvp % 10 == 0:
            total = fluence[i].sum()
            mean_e = float((ENERGY_GRID * fluence[i]).sum() / max(total, 1e-30))
            print(
                f"  {kvp:3d} kVp: {total:.4e} photons/mm2/mAs @1000mm, "
                f"<E>={mean_e:6.2f} keV, HVL1(2.5mmAl)={hvl1[i]:.3f} mm Al",
                file=sys.stderr,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        kvp=kvps,
        energy_grid_kev=ENERGY_GRID,
        fluence=fluence,
        hvl1_ref_mm_al=hvl1,
        hvl2_ref_mm_al=hvl2,
        reference_anode_angle_deg=np.asarray(args.anode_angle),
        reference_distance_mm=np.asarray(REFERENCE_DISTANCE_CM * 10.0),
        reference_hvl_filtration_mm_al=np.asarray(REFERENCE_HVL_FILTRATION_MM_AL),
        units=np.asarray("photons mm^-2 mAs^-1 per 1 keV bin at 1000 mm, unfiltered"),
        generator=np.asarray(
            f"SpekPy {getattr(sp, '__version__', 'v2')} (MIT), physics mode "
            "spekpy-v2-casim. Poludniowski et al., Med Phys 48:3630 (2021); "
            "Bujila et al., Phys Med 75:44 (2020). Build-time dependency only."
        ),
    )
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} kB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
