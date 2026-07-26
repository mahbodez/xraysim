#!/usr/bin/env python3
"""Build ``xraysim/data/nist_xcom.npz`` -- mass attenuation coefficients for Z = 1..92.

Provenance
----------
Source: NIST Standard Reference Database 126, *X-Ray Mass Attenuation Coefficients*,
J. H. Hubbell and S. M. Seltzer (1995, updated 2004), tables of ``mu/rho`` and
``mu_en/rho`` for elements Z = 1 to 92.

    https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z{Z:02d}.html

Those tables are themselves derived from the photon cross-section database XCOM
(Berger, Hubbell et al., NIST SRD 8) combined with the EPDL photoelectric data.
NIST publications are US Government works and are in the public domain
(https://www.nist.gov/disclaimer); the values are redistributed here unmodified apart
from the resampling described below.

What is stored
--------------
Two representations, because they serve different purposes:

``nodes``
    The *raw* NIST tabulation, restricted to <= 200 keV, with absorption edges preserved
    as duplicated energies and an explicit edge-segment index. This is the ground truth
    and is what the edge-aware interpolator in ``xraysim.materials.xcom`` uses.

``mu_rho_grid``
    ``mu/rho`` resampled onto the canonical 1 keV grid (1..200 keV) by log-log
    interpolation *within* edge-delimited segments (specification section 3.1: never
    interpolate across an absorption edge). This is the fast path used by the renderer,
    whose spectra live on the same 1 keV grid.

Note on the 1 keV grid and absorption edges
-------------------------------------------
An absorption edge almost never falls exactly on an integer keV (iodine K is at
33.1694 keV). Sampling a step discontinuity on a 1 keV grid necessarily places the jump
at the nearest bin boundary; each grid point is evaluated using the segment that
actually contains it, which is the best available on that grid. Sub-keV edge placement
requires the ``nodes`` representation.

Usage
-----
    python tools/build_xcom_tables.py [--cache-dir tools/_cache] [--offline]
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "xraysim" / "data" / "nist_xcom.npz"
BASE_URL = "https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z{z:02d}.html"
USER_AGENT = "xraysim-table-builder/0.1 (+https://github.com/mahbodez/xraysim)"

E_MIN_KEV = 1.0
E_MAX_KEV = 200.0
GRID_KEV = np.arange(1, 201, dtype=np.float64)

# Element symbols, Z = 1..92, index 0 unused.
SYMBOLS = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
    "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo",
    "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",
]

# Standard atomic weights (IUPAC 2021), Z = 1..92. Used for compound -> mass-fraction
# helpers and for effective-Z / electron-density diagnostics.
ATOMIC_WEIGHTS = [
    0.0, 1.008, 4.002602, 6.94, 9.0121831, 10.81, 12.011, 14.007, 15.999,
    18.998403163, 20.1797, 22.98976928, 24.305, 26.9815385, 28.085, 30.973761998,
    32.06, 35.45, 39.948, 39.0983, 40.078, 44.955908, 47.867, 50.9415, 51.9961,
    54.938044, 55.845, 58.933194, 58.6934, 63.546, 65.38, 69.723, 72.630, 74.921595,
    78.971, 79.904, 83.798, 85.4678, 87.62, 88.90584, 91.224, 92.90637, 95.95, 98.0,
    101.07, 102.90550, 106.42, 107.8682, 112.414, 114.818, 118.710, 121.760, 127.60,
    126.90447, 131.293, 132.90545196, 137.327, 138.90547, 140.116, 140.90766, 144.242,
    145.0, 150.36, 151.964, 157.25, 158.92535, 162.500, 164.93033, 167.259, 168.93422,
    173.045, 174.9668, 178.49, 180.94788, 183.84, 186.207, 190.23, 192.217, 195.084,
    196.966569, 200.592, 204.38, 207.2, 208.98040, 209.0, 210.0, 222.0, 223.0, 226.0,
    227.0, 232.0377, 231.03588, 238.02891,
]

# Row prefixes NIST uses to mark an absorption edge (the energy is duplicated: the first
# row is the value just below the edge, the flagged row the value just above).
EDGE_LABELS = {"K", "L1", "L2", "L3", "M1", "M2", "M3", "M4", "M5", "N1", "N2", "N3",
               "N4", "N5", "N6", "N7", "O1", "O2", "O3", "O4", "O5", "P1", "P2", "P3"}

ROW_RE = re.compile(
    r"^\s*(?P<edge>[A-Z][0-9]?)?\s*"
    r"(?P<e>\d\.\d+E[+-]\d+)\s+"
    r"(?P<mu>\d\.\d+E[+-]\d+)\s+"
    r"(?P<muen>\d\.\d+E[+-]\d+)\s*$"
)


def fetch(z: int, cache_dir: Path, offline: bool, retries: int = 3) -> str:
    """Return the raw HTML for element ``z``, using ``cache_dir`` as a download cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"z{z:02d}.html"
    if cached.exists():
        return cached.read_text(encoding="utf-8", errors="replace")
    if offline:
        raise SystemExit(f"--offline given but {cached} is missing")
    url = BASE_URL.format(z=z)
    # NIST rejects the default urllib User-Agent with HTTP 403.
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as fh:
                text = fh.read().decode("utf-8", errors="replace")
            cached.write_text(text, encoding="utf-8")
            return text
        except (urllib.error.URLError, TimeoutError) as exc:  # pragma: no cover - network
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise SystemExit(f"failed to download {url}: {last}")


def parse_table(raw_html: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse one NIST element page.

    Returns
    -------
    energy_kev, mu_rho, mu_en_rho, segment
        ``segment`` increments at every absorption edge, so a monotone run of equal
        segment ids is safe to interpolate within.
    """
    text = html.unescape(re.sub(r"<[^>]+>", "", raw_html))
    energies: list[float] = []
    mu: list[float] = []
    mu_en: list[float] = []
    segment: list[int] = []
    seg = 0
    for line in text.splitlines():
        m = ROW_RE.match(line)
        if not m:
            continue
        edge = m.group("edge")
        e_mev = float(m.group("e"))
        e_kev = e_mev * 1000.0
        if edge in EDGE_LABELS:
            # Everything at and above this energy belongs to a new segment.
            seg += 1
        elif edge is not None:
            continue  # unexpected label; skip defensively
        energies.append(e_kev)
        mu.append(float(m.group("mu")))
        mu_en.append(float(m.group("muen")))
        segment.append(seg)

    if not energies:
        raise ValueError("no data rows parsed -- NIST page format may have changed")

    e = np.asarray(energies, dtype=np.float64)
    keep = e <= E_MAX_KEV * 1.0000001
    return (
        e[keep],
        np.asarray(mu, dtype=np.float64)[keep],
        np.asarray(mu_en, dtype=np.float64)[keep],
        np.asarray(segment, dtype=np.int32)[keep],
    )


def resample_log_log(
    e_nodes: np.ndarray, y_nodes: np.ndarray, seg: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    """Log-log interpolate ``y_nodes`` onto ``grid``, never crossing a segment boundary.

    Attenuation is close to a power law between absorption edges, so interpolation is
    performed on ``log(E)`` vs ``log(mu/rho)``. Each grid point is assigned to the
    segment that contains it; points below the first node of their segment (which can
    happen only for the sub-keV region) fall back to the segment's first value.
    """
    out = np.empty(grid.shape, dtype=np.float64)
    log_grid = np.log(grid)

    # Segment boundaries: a segment covers [first energy of segment, first energy of next).
    seg_ids = np.unique(seg)
    seg_start = {int(s): float(e_nodes[seg == s][0]) for s in seg_ids}
    ordered = sorted(seg_ids, key=lambda s: seg_start[int(s)])

    for i, s in enumerate(ordered):
        lo = seg_start[int(s)]
        hi = seg_start[int(ordered[i + 1])] if i + 1 < len(ordered) else np.inf
        mask = (grid >= lo) & (grid < hi)
        if i == 0:
            mask |= grid < lo  # extrapolate the lowest segment downward
        if not mask.any():
            continue
        en = e_nodes[seg == s]
        yn = y_nodes[seg == s]
        if en.size == 1:
            out[mask] = yn[0]
            continue
        out[mask] = np.exp(np.interp(log_grid[mask], np.log(en), np.log(yn)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "tools" / "_cache")
    ap.add_argument("--offline", action="store_true", help="use only cached HTML")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    n_z = 92
    grid_mu = np.zeros((n_z + 1, GRID_KEV.size), dtype=np.float64)
    grid_mu_en = np.zeros((n_z + 1, GRID_KEV.size), dtype=np.float64)

    node_e: list[np.ndarray] = []
    node_mu: list[np.ndarray] = []
    node_mu_en: list[np.ndarray] = []
    node_seg: list[np.ndarray] = []
    node_offsets = [0]

    for z in range(1, n_z + 1):
        raw = fetch(z, args.cache_dir, args.offline)
        e, mu, mu_en, seg = parse_table(raw)
        grid_mu[z] = resample_log_log(e, mu, seg, GRID_KEV)
        grid_mu_en[z] = resample_log_log(e, mu_en, seg, GRID_KEV)
        node_e.append(e)
        node_mu.append(mu)
        node_mu_en.append(mu_en)
        node_seg.append(seg)
        node_offsets.append(node_offsets[-1] + e.size)
        print(f"  Z={z:2d} {SYMBOLS[z]:<2s}  {e.size:3d} nodes, "
              f"{int(seg.max())} edge(s) <= 200 keV", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        energy_grid_kev=GRID_KEV,
        mu_rho_grid=grid_mu.astype(np.float64),
        mu_en_rho_grid=grid_mu_en.astype(np.float64),
        node_energy_kev=np.concatenate(node_e),
        node_mu_rho=np.concatenate(node_mu),
        node_mu_en_rho=np.concatenate(node_mu_en),
        node_segment=np.concatenate(node_seg),
        node_offsets=np.asarray(node_offsets, dtype=np.int64),
        symbols=np.asarray(SYMBOLS[: n_z + 1]),
        atomic_weights=np.asarray(ATOMIC_WEIGHTS[: n_z + 1], dtype=np.float64),
        source=np.asarray(
            "NIST SRD 126, Hubbell & Seltzer, X-Ray Mass Attenuation Coefficients "
            "(public domain). Retrieved from physics.nist.gov/PhysRefData/XrayMassCoef/"
        ),
    )
    size_kb = args.out.stat().st_size / 1024
    print(f"wrote {args.out} ({size_kb:.0f} kB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
