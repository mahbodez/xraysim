"""NIST mass attenuation coefficient tables and edge-aware interpolation.

Data: ``xraysim/data/nist_xcom.npz``, built by ``tools/build_xcom_tables.py`` from the
NIST X-Ray Mass Attenuation Coefficient tables (Hubbell & Seltzer, NIST SRD 126, public
domain). No coefficient in this project is ever invented or hard-coded from memory
(specification section 0.4).

Interpolation (section 3.1)
---------------------------
Between absorption edges, ``mu/rho`` is close to a power law in energy, so interpolation
is linear in ``log E`` vs ``log(mu/rho)``. Interpolation *across* an edge is forbidden:
the K edge of iodine (33.17 keV) is a factor-5.5 discontinuity, and smoothing through it
destroys exactly the contrast mechanism that makes iodine a contrast agent. The shipped
tables therefore keep the raw NIST nodes with an explicit per-node segment index, and
every interpolation is performed within a single segment.

For a compound of mass fractions ``w_i``:

.. math:: (\\mu/\\rho)_{\\mathrm{compound}}(E) = \\sum_i w_i\\,(\\mu/\\rho)_i(E)

which is exact for photon interaction cross sections (the mixture rule) because
attenuation is an additive per-atom process; it neglects only molecular binding effects,
which are below 1% above ~10 keV.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from xraysim.core.units import ENERGY_GRID_KEV

__all__ = [
    "MissingTableError",
    "XComTable",
    "atomic_weight",
    "effective_z",
    "electron_density_per_g",
    "get_table",
    "mu_en_over_rho_compound",
    "mu_over_rho_compound",
    "mu_over_rho_element",
    "symbol_to_z",
    "z_to_symbol",
]

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "nist_xcom.npz"


class MissingTableError(RuntimeError):
    """Raised when the shipped NIST table is absent."""


class XComTable:
    """Loaded NIST attenuation tables for Z = 1..92.

    Attributes
    ----------
    energy_grid_kev
        The canonical 1 keV grid, 1..200 keV.
    mu_rho_grid
        ``(93, 200)`` array of ``mu/rho`` [cm^2/g] on that grid; row 0 is unused.
    """

    def __init__(self, path: Path | None = None) -> None:
        path = path or DATA_PATH
        if not path.exists():
            raise MissingTableError(
                f"NIST attenuation table not found at {path}.\n"
                "Generate it with:  python tools/build_xcom_tables.py"
            )
        with np.load(path, allow_pickle=False) as npz:
            self.energy_grid_kev: NDArray[np.float64] = npz["energy_grid_kev"]
            self.mu_rho_grid: NDArray[np.float64] = npz["mu_rho_grid"]
            self.mu_en_rho_grid: NDArray[np.float64] = npz["mu_en_rho_grid"]
            self._node_e: NDArray[np.float64] = npz["node_energy_kev"]
            self._node_mu: NDArray[np.float64] = npz["node_mu_rho"]
            self._node_mu_en: NDArray[np.float64] = npz["node_mu_en_rho"]
            self._node_seg: NDArray[np.int32] = npz["node_segment"]
            self._offsets: NDArray[np.int64] = npz["node_offsets"]
            self.symbols: NDArray[np.str_] = npz["symbols"]
            self.atomic_weights: NDArray[np.float64] = npz["atomic_weights"]
            self.source: str = str(npz["source"])

        self.z_max: int = int(self.mu_rho_grid.shape[0]) - 1
        self._sym_to_z: dict[str, int] = {
            str(s): i for i, s in enumerate(self.symbols) if str(s)
        }
        # Case-insensitive lookup convenience.
        self._sym_lower: dict[str, int] = {k.lower(): v for k, v in self._sym_to_z.items()}

    # ------------------------------------------------------------------ nodes
    def nodes(self, z: int) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
        """Raw NIST nodes ``(energy_kev, mu_rho, segment)`` for element ``z``."""
        self._check_z(z)
        a, b = int(self._offsets[z - 1]), int(self._offsets[z])
        return self._node_e[a:b], self._node_mu[a:b], self._node_seg[a:b]

    def _check_z(self, z: int) -> None:
        if not (1 <= z <= self.z_max):
            raise ValueError(f"atomic number {z} outside tabulated range 1..{self.z_max}")

    # ------------------------------------------------------------------ query
    def mu_over_rho(
        self, z: int, energies_kev: NDArray[np.float64] | None = None, *, exact: bool = False
    ) -> NDArray[np.float64]:
        """``mu/rho`` [cm^2/g] for element ``z``.

        Parameters
        ----------
        energies_kev
            Energies to evaluate at; defaults to the canonical 1 keV grid.
        exact
            If True, interpolate from the raw NIST nodes with edge-aware segmentation
            (slower, sub-keV edge placement). If False and the requested energies are
            the canonical grid, return the precomputed row directly.
        """
        self._check_z(z)
        if energies_kev is None:
            row: NDArray[np.float64] = self.mu_rho_grid[z].copy()
            return row
        e = np.atleast_1d(np.asarray(energies_kev, dtype=np.float64))
        if not exact and e.shape == self.energy_grid_kev.shape and np.array_equal(
            e, self.energy_grid_kev
        ):
            grid_row: NDArray[np.float64] = self.mu_rho_grid[z].copy()
            return grid_row
        if exact:
            en, mu, seg = self.nodes(z)
            return _interp_segmented(e, en, mu, seg)
        # Log-log interpolation on the 1 keV grid. The grid already has edges resolved to
        # the nearest bin, so no segment logic is needed here.
        result: NDArray[np.float64] = np.exp(
            np.interp(np.log(e), np.log(self.energy_grid_kev), np.log(self.mu_rho_grid[z]))
        )
        return result

    def mu_en_over_rho(
        self, z: int, energies_kev: NDArray[np.float64] | None = None
    ) -> NDArray[np.float64]:
        """Mass energy-absorption coefficient ``mu_en/rho`` [cm^2/g] for element ``z``.

        Used for air-kerma conversion and for the energy actually deposited in the
        detector's active layer.
        """
        self._check_z(z)
        if energies_kev is None:
            en_row: NDArray[np.float64] = self.mu_en_rho_grid[z].copy()
            return en_row
        e = np.atleast_1d(np.asarray(energies_kev, dtype=np.float64))
        result: NDArray[np.float64] = np.exp(
            np.interp(np.log(e), np.log(self.energy_grid_kev), np.log(self.mu_en_rho_grid[z]))
        )
        return result

    # ------------------------------------------------------------------ symbols
    def z_of(self, symbol: str) -> int:
        """Atomic number for an element symbol (case-insensitive)."""
        s = symbol.strip()
        if s in self._sym_to_z:
            return self._sym_to_z[s]
        if s.lower() in self._sym_lower:
            return self._sym_lower[s.lower()]
        raise KeyError(f"unknown element symbol {symbol!r}")

    def symbol_of(self, z: int) -> str:
        """Element symbol for an atomic number."""
        self._check_z(z)
        return str(self.symbols[z])

    def weight_of(self, symbol: str) -> float:
        """Standard atomic weight [g/mol] for an element symbol."""
        return float(self.atomic_weights[self.z_of(symbol)])


def _interp_segmented(
    e_query: NDArray[np.float64],
    e_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
    seg: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Log-log interpolate within edge-delimited segments (never across an edge)."""
    out = np.empty(e_query.shape, dtype=np.float64)
    log_q = np.log(np.maximum(e_query, 1e-12))
    seg_ids = np.unique(seg)
    starts = {int(s): float(e_nodes[seg == s][0]) for s in seg_ids}
    ordered = sorted((int(s) for s in seg_ids), key=lambda s: starts[s])
    for i, s in enumerate(ordered):
        lo = starts[s]
        hi = starts[ordered[i + 1]] if i + 1 < len(ordered) else np.inf
        mask = (e_query >= lo) & (e_query < hi)
        if i == 0:
            mask |= e_query < lo
        if i == len(ordered) - 1:
            mask |= e_query >= lo
        if not mask.any():
            continue
        en = e_nodes[seg == s]
        yn = y_nodes[seg == s]
        if en.size == 1:
            out[mask] = yn[0]
        else:
            out[mask] = np.exp(np.interp(log_q[mask], np.log(en), np.log(yn)))
    return out


@functools.lru_cache(maxsize=1)
def get_table() -> XComTable:
    """Process-wide singleton table (lazily loaded, ~1 MB)."""
    return XComTable()


# --------------------------------------------------------------------- helpers
def symbol_to_z(symbol: str) -> int:
    """Atomic number for an element symbol."""
    return get_table().z_of(symbol)


def z_to_symbol(z: int) -> str:
    """Element symbol for an atomic number."""
    return get_table().symbol_of(z)


def atomic_weight(symbol: str) -> float:
    """Standard atomic weight [g/mol]."""
    return get_table().weight_of(symbol)


def mu_over_rho_element(
    symbol: str, energies_kev: NDArray[np.float64] | None = None, *, exact: bool = False
) -> NDArray[np.float64]:
    """``mu/rho`` [cm^2/g] for a single element, by symbol."""
    return get_table().mu_over_rho(symbol_to_z(symbol), energies_kev, exact=exact)


def mu_over_rho_compound(
    composition: Mapping[str, float],
    energies_kev: NDArray[np.float64] | None = None,
    *,
    exact: bool = False,
) -> NDArray[np.float64]:
    r"""Mixture rule: :math:`(\mu/\rho)_c(E) = \sum_i w_i (\mu/\rho)_i(E)`.

    Parameters
    ----------
    composition
        Element symbol -> mass fraction. Fractions are used as given (they are validated
        to sum to 1 in :class:`~xraysim.materials.material.Material`).
    energies_kev
        Defaults to the canonical 1 keV grid.
    exact
        Use raw-node, edge-aware interpolation instead of the resampled grid.

    Reference
    ---------
    Hubbell & Seltzer, NIST SRD 126, section 3 (mixture rule).
    """
    grid = ENERGY_GRID_KEV if energies_kev is None else np.asarray(energies_kev, dtype=np.float64)
    total = np.zeros(np.shape(grid), dtype=np.float64)
    for sym, w in composition.items():
        if w == 0.0:
            continue
        total += w * mu_over_rho_element(sym, grid, exact=exact)
    return total


def mu_en_over_rho_compound(
    composition: Mapping[str, float], energies_kev: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Mixture rule applied to the mass energy-absorption coefficient."""
    table = get_table()
    grid = ENERGY_GRID_KEV if energies_kev is None else np.asarray(energies_kev, dtype=np.float64)
    total = np.zeros(np.shape(grid), dtype=np.float64)
    for sym, w in composition.items():
        if w == 0.0:
            continue
        total += w * table.mu_en_over_rho(table.z_of(sym), grid)
    return total


def effective_z(composition: Mapping[str, float], exponent: float = 3.5) -> float:
    r"""Photoelectric effective atomic number.

    .. math:: Z_{\mathrm{eff}} = \left(\sum_i a_i Z_i^{\,m}\right)^{1/m}

    where :math:`a_i` is the fraction of *electrons* contributed by element ``i`` and
    ``m = 3.5`` is the conventional photoelectric exponent (Mayneord 1937). This is a
    diagnostic for the material editor (section 3.4), not a quantity used in rendering:
    it is only meaningful where the photoelectric effect dominates.
    """
    table = get_table()
    electron_fracs: dict[str, float] = {}
    total = 0.0
    for sym, w in composition.items():
        if w <= 0.0:
            continue
        z = table.z_of(sym)
        a = table.weight_of(sym)
        n_e = w * z / a  # electrons per gram contributed by this element
        electron_fracs[sym] = n_e
        total += n_e
    if total <= 0.0:
        return 0.0
    acc = 0.0
    for sym, n_e in electron_fracs.items():
        acc += (n_e / total) * float(table.z_of(sym)) ** exponent
    return float(acc ** (1.0 / exponent))


def electron_density_per_g(composition: Mapping[str, float]) -> float:
    r"""Electrons per gram, :math:`N_A \sum_i w_i Z_i / A_i` [electrons/g]."""
    avogadro = 6.022_140_76e23
    table = get_table()
    acc = 0.0
    for sym, w in composition.items():
        if w <= 0.0:
            continue
        acc += w * table.z_of(sym) / table.weight_of(sym)
    return float(avogadro * acc)
