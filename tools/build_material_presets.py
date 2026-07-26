#!/usr/bin/env python3
"""Build ``xraysim/data/materials_icru.json`` -- the shipped material preset library.

Specification section 3.3 lists the presets that must ship. Section 0.4 forbids inventing
attenuation data, and by extension the compositions that feed it, so every entry here has
one of four documented origins recorded per material in the ``provenance`` field:

``nist_tab2``
    Scraped from NIST X-Ray Mass Attenuation Coefficients, Table 2, "Material constants
    and composition assumed in the present evaluations for compounds and mixtures".
    Human tissue compositions there are ICRU Report 44 (1989). Using exactly these
    compositions is what makes validation test V1 meaningful: xraysim computes the
    compound coefficient from *element* tables via the mixture rule and compares against
    NIST's own independently tabulated *compound* values.

``nist_tab1``
    Elemental densities from NIST Table 1.

``stoichiometry``
    Mass fractions computed here from a chemical formula and IUPAC atomic weights
    (CsI, Gd2O2S, BaSO4, ...). Reproducible arithmetic, not recalled numbers.

``astm``
    Alloy compositions taken as the midpoint of the composition range in the cited ASTM
    standard. The range is recorded alongside so the assumption is auditable.

``derived``
    Computed from another material plus a stated rule (e.g. iodine contrast at a given
    concentration mixed into water).

Usage
-----
    python tools/build_material_presets.py [--cache-dir tools/_cache] [--offline]
"""

from __future__ import annotations

import argparse
import html
import json
import re
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "xraysim" / "data" / "materials_icru.json"
TAB1_URL = "https://physics.nist.gov/PhysRefData/XrayMassCoef/tab1.html"
TAB2_URL = "https://physics.nist.gov/PhysRefData/XrayMassCoef/tab2.html"
USER_AGENT = "xraysim-table-builder/0.1 (+https://github.com/mahbodez/xraysim)"

SYMBOLS = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
    "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo",
    "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",
]

ATOMIC_WEIGHTS = {  # IUPAC 2021 standard atomic weights, only what the formulas need
    "H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "Na": 22.98976928,
    "Mg": 24.305, "Al": 26.9815385, "Si": 28.085, "P": 30.973761998, "S": 32.06,
    "Cl": 35.45, "Ar": 39.948, "K": 39.0983, "Ca": 40.078, "Ti": 47.867,
    "Cr": 51.9961, "Mn": 54.938044, "Fe": 55.845, "Co": 58.933194, "Ni": 58.6934,
    "Cu": 63.546, "Zn": 65.38, "Mo": 95.95, "I": 126.90447, "Cs": 132.90545196,
    "Ba": 137.327, "Gd": 157.25, "W": 183.84, "Pb": 207.2,
}

# NIST Table 2 material name -> (xraysim preset name, viewport colour).
TAB2_WANTED = {
    "Adipose Tissue (ICRU-44)": ("ICRU-44 Adipose", [0.95, 0.87, 0.62]),
    "Air, Dry (near sea level)": ("Air", [0.85, 0.92, 1.00]),
    "Blood, Whole (ICRU-44)": ("ICRU-44 Blood", [0.70, 0.10, 0.12]),
    "Bone, Cortical (ICRU-44)": ("ICRU-44 Cortical Bone", [0.95, 0.94, 0.88]),
    "Lung Tissue (ICRU-44)": ("ICRU-44 Lung", [0.85, 0.60, 0.62]),
    "Muscle, Skeletal (ICRU-44)": ("ICRU-44 Skeletal Muscle", [0.72, 0.28, 0.28]),
    "Tissue, Soft (ICRU-44)": ("ICRU-44 Soft Tissue", [0.88, 0.62, 0.55]),
    "Polymethyl Methacrylate": ("PMMA", [0.85, 0.88, 0.90]),
    "Cesium Iodide": ("CsI", [0.75, 0.78, 0.55]),
    "Gadolinium Oxysulfide": ("Gd2O2S", [0.70, 0.75, 0.70]),
    "Water, Liquid": ("Water", [0.55, 0.72, 0.95]),
}

# Pure elements to ship; density comes from NIST Table 1.
ELEMENT_PRESETS = {
    "Aluminium": ("Al", [0.80, 0.82, 0.85]),
    "Copper": ("Cu", [0.80, 0.48, 0.25]),
    "Lead": ("Pb", [0.40, 0.42, 0.48]),
    "Titanium": ("Ti", [0.65, 0.66, 0.70]),
    "Tungsten": ("W", [0.55, 0.55, 0.58]),
}

# Compounds defined by formula. density [g/cm3] with its own citation.
STOICHIOMETRIC = {
    "Barium Sulfate": {
        "formula": {"Ba": 1, "S": 1, "O": 4},
        "density": 4.50,
        "note": "BaSO4 solid, density CRC Handbook 97th ed. Clinical suspensions are "
                "far less dense -- see 'Barium Sulfate Suspension'.",
        "color": [0.94, 0.94, 0.90],
    },
}

# Alloys: midpoint of the standard's composition range, remainder assigned to the base
# element. Ranges are recorded in ``range_wt_percent`` for auditability.
ALLOYS = {
    "316L Stainless Steel": {
        "standard": "ASTM F138-19 (wrought 316L for surgical implants)",
        "range_wt_percent": {
            "Cr": [17.0, 19.0], "Ni": [13.0, 15.0], "Mo": [2.25, 3.0],
            "Mn": [0.0, 2.0], "Si": [0.0, 0.75], "C": [0.0, 0.03],
        },
        "balance": "Fe",
        "density": 8.00,
        "density_note": "ASTM F138 nominal 7.95-8.03 g/cm3",
        "color": [0.72, 0.73, 0.76],
    },
    "CoCrMo": {
        "standard": "ASTM F75-18 (cast Co-28Cr-6Mo alloy for implants)",
        "range_wt_percent": {
            "Cr": [27.0, 30.0], "Mo": [5.0, 7.0], "Ni": [0.0, 0.5],
            "Fe": [0.0, 0.75], "Si": [0.0, 1.0], "Mn": [0.0, 1.0], "C": [0.0, 0.35],
        },
        "balance": "Co",
        "density": 8.30,
        "density_note": "ASTM F75 nominal 8.3 g/cm3",
        "color": [0.68, 0.70, 0.74],
    },
}


def fetch(url: str, cached: Path, offline: bool) -> str:
    """Download ``url`` unless ``cached`` exists."""
    if cached.exists():
        return cached.read_text(encoding="utf-8", errors="replace")
    if offline:
        raise SystemExit(f"--offline given but {cached} is missing")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as fh:
        text = fh.read().decode("utf-8", errors="replace")
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(text, encoding="utf-8")
    return text


def flatten(raw_html: str) -> str:
    """Strip tags and collapse whitespace to single spaces."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw_html))
    return re.sub(r"\s+", " ", text)


def parse_tab1_densities(raw_html: str) -> dict[str, float]:
    """Element symbol -> density [g/cm^3] from NIST Table 1."""
    text = flatten(raw_html)
    out: dict[str, float] = {}
    # "22 Ti Titanium 0.45948 233.0 4.540E+00"
    pattern = re.compile(
        r"\b(\d{1,2})\s+([A-Z][a-z]?)\s+[A-Za-z, ]+?\s+"
        r"(\d\.\d+)\s+(\d+\.\d+)\s+(\d\.\d+E[+-]\d+)"
    )
    for m in pattern.finditer(text):
        z = int(m.group(1))
        sym = m.group(2)
        if 1 <= z <= 92 and SYMBOLS[z] == sym:
            out[sym] = float(m.group(5))
    return out


def parse_tab2(raw_html: str) -> dict[str, dict[str, object]]:
    """NIST Table 2 -> ``{material name: {"density": float, "composition": {sym: w}}}``."""
    text = flatten(raw_html)
    # Each record: <name> <Z/A> <I(eV)> <density> then "Z: fraction" pairs.
    record = re.compile(
        r"([A-Z][A-Za-z0-9,\-\(\)\. /\"]*?)\s+"
        r"(\d\.\d{4,5})\s+(\d+\.\d)\s+(\d\.\d+E[+-]\d+)\s+"
        r"((?:\d{1,2}:\s*\d\.\d+\s*)+)"
    )
    out: dict[str, dict[str, object]] = {}
    for m in record.finditer(text):
        name = m.group(1).strip()
        density = float(m.group(4))
        comp: dict[str, float] = {}
        for zs, frac in re.findall(r"(\d{1,2}):\s*(\d\.\d+)", m.group(5)):
            comp[SYMBOLS[int(zs)]] = float(frac)
        out[name] = {"density": density, "composition": comp}
    return out


def stoichiometric_fractions(formula: dict[str, int]) -> dict[str, float]:
    """Mass fractions from a chemical formula and IUPAC atomic weights."""
    masses = {sym: n * ATOMIC_WEIGHTS[sym] for sym, n in formula.items()}
    total = sum(masses.values())
    return {sym: m / total for sym, m in masses.items()}


def alloy_fractions(spec: dict[str, object]) -> dict[str, float]:
    """Midpoint-of-range alloy composition, remainder to the balance element."""
    ranges: dict[str, list[float]] = spec["range_wt_percent"]  # type: ignore[assignment]
    balance: str = spec["balance"]  # type: ignore[assignment]
    comp = {sym: 0.5 * (lo + hi) / 100.0 for sym, (lo, hi) in ranges.items()}
    comp[balance] = 1.0 - sum(comp.values())
    return {k: v for k, v in comp.items() if v > 0.0}


def mix(base: dict[str, float], base_mass: float,
        added: dict[str, float], added_mass: float) -> dict[str, float]:
    """Mass-weighted mixture of two compositions."""
    total = base_mass + added_mass
    out: dict[str, float] = {}
    for sym, w in base.items():
        out[sym] = out.get(sym, 0.0) + w * base_mass / total
    for sym, w in added.items():
        out[sym] = out.get(sym, 0.0) + w * added_mass / total
    return out


def normalise(comp: dict[str, float]) -> dict[str, float]:
    """Renormalise mass fractions to sum to exactly 1."""
    total = sum(comp.values())
    return {k: v / total for k, v in sorted(comp.items(), key=lambda kv: -kv[1])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "tools" / "_cache")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    tab1 = parse_tab1_densities(fetch(TAB1_URL, args.cache_dir / "tab1.html", args.offline))
    tab2 = parse_tab2(fetch(TAB2_URL, args.cache_dir / "tab2.html", args.offline))
    print(f"parsed {len(tab1)} elements from Table 1, {len(tab2)} compounds from Table 2")

    materials: dict[str, dict[str, object]] = {}

    # ---------------------------------------------------------------- NIST compounds
    for nist_name, (preset_name, color) in TAB2_WANTED.items():
        if nist_name not in tab2:
            raise SystemExit(f"NIST Table 2 entry {nist_name!r} not found (format change?)")
        rec = tab2[nist_name]
        materials[preset_name] = {
            "composition": normalise(rec["composition"]),  # type: ignore[arg-type]
            "density": rec["density"],
            "provenance": "nist_tab2",
            "source": f"NIST XAAMDI Table 2, {nist_name!r}"
                      + (" (ICRU Report 44, 1989)" if "ICRU" in nist_name else ""),
            "color": color,
        }

    # ---------------------------------------------------------------- pure elements
    for preset_name, (sym, color) in ELEMENT_PRESETS.items():
        materials[preset_name] = {
            "composition": {sym: 1.0},
            "density": tab1[sym],
            "provenance": "nist_tab1",
            "source": f"NIST XAAMDI Table 1, element {sym}",
            "color": color,
        }

    # ---------------------------------------------------------------- stoichiometric
    for preset_name, spec in STOICHIOMETRIC.items():
        materials[preset_name] = {
            "composition": normalise(stoichiometric_fractions(spec["formula"])),  # type: ignore[arg-type]
            "density": spec["density"],
            "provenance": "stoichiometry",
            "source": "mass fractions from chemical formula "
                      + "".join(f"{s}{n}" for s, n in spec["formula"].items())  # type: ignore[union-attr]
                      + "; " + str(spec["note"]),
            "color": spec["color"],
        }

    # ---------------------------------------------------------------- alloys
    for preset_name, spec in ALLOYS.items():
        materials[preset_name] = {
            "composition": normalise(alloy_fractions(spec)),
            "density": spec["density"],
            "provenance": "astm",
            "source": f"{spec['standard']}; composition = midpoint of specified range, "
                      f"balance {spec['balance']}. Density: {spec['density_note']}",
            "range_wt_percent": spec["range_wt_percent"],
            "color": spec["color"],
        }

    # ---------------------------------------------------------------- derived
    water = materials["Water"]["composition"]  # type: ignore[index]

    # Iodine contrast, 300 mg I per mL of solution (a standard clinical concentration,
    # e.g. iohexol 300). Modelled as elemental iodine dissolved in water: 1 mL contains
    # 0.300 g I; the remaining volume is water. This ignores the organic carrier
    # molecule, which contributes little attenuation relative to the iodine.
    i_per_ml = 0.300
    water_per_ml = 1.0 - i_per_ml / 4.93  # displace volume using solid iodine density
    materials["Iodine Contrast 300"] = {
        "composition": normalise(mix(water, water_per_ml, {"I": 1.0}, i_per_ml)),
        "density": water_per_ml + i_per_ml,
        "provenance": "derived",
        "source": "300 mg I/mL aqueous solution (e.g. iohexol 300). Iodine modelled as "
                  "the element dissolved in water; the organic carrier is neglected.",
        "color": [0.85, 0.80, 0.35],
    }

    # Barium sulfate suspension: a typical fluoroscopic prep is ~60% w/v BaSO4.
    baso4 = materials["Barium Sulfate"]["composition"]  # type: ignore[index]
    baso4_per_ml = 0.60
    water_ml = 1.0 - baso4_per_ml / 4.50
    materials["Barium Sulfate Suspension"] = {
        "composition": normalise(mix(water, water_ml, baso4, baso4_per_ml)),  # type: ignore[arg-type]
        "density": water_ml + baso4_per_ml,
        "provenance": "derived",
        "source": "60% w/v BaSO4 in water, typical fluoroscopic contrast preparation.",
        "color": [0.92, 0.90, 0.82],
    }

    # ICRU-44 spongiosa is not in NIST Table 2. ICRU Report 46 gives 'Bone, Spongiosa'
    # as a red-marrow / trabecular-bone mixture; it is constructed here as an explicit
    # mass mixture of cortical bone and soft tissue chosen to reproduce the ICRU-46
    # spongiosa density of 1.18 g/cm3, and labelled as such.
    cort = materials["ICRU-44 Cortical Bone"]
    soft = materials["ICRU-44 Soft Tissue"]
    rho_target = 1.18
    rho_c, rho_s = float(cort["density"]), float(soft["density"])  # type: ignore[arg-type]
    vol_frac_bone = (rho_target - rho_s) / (rho_c - rho_s)
    m_bone = vol_frac_bone * rho_c
    m_soft = (1.0 - vol_frac_bone) * rho_s
    materials["ICRU-44 Spongiosa"] = {
        "composition": normalise(
            mix(cort["composition"], m_bone, soft["composition"], m_soft)  # type: ignore[arg-type]
        ),
        "density": rho_target,
        "provenance": "derived",
        "source": "Trabecular/spongy bone. Constructed as a mass mixture of ICRU-44 "
                  "cortical bone and ICRU-44 soft tissue whose bulk density matches the "
                  "ICRU Report 46 spongiosa value of 1.18 g/cm3. This is an explicit "
                  "approximation, not an ICRU-tabulated composition.",
        "color": [0.90, 0.86, 0.75],
    }

    # Inflated lung at the density used by the default HU map (specification section 5.2
    # quotes rho = 0.26 for ICRU-44 inflated lung).
    lung = materials["ICRU-44 Lung"]
    materials["ICRU-44 Lung (inflated)"] = {
        "composition": lung["composition"],
        "density": 0.26,
        "provenance": "derived",
        "source": "ICRU-44 lung tissue composition at the inflated in-vivo density of "
                  "0.26 g/cm3 (NIST Table 2 lists the deflated value of "
                  f"{lung['density']} g/cm3).",
        "color": [0.80, 0.62, 0.64],
    }

    payload = {
        "_provenance": (
            "Generated by tools/build_material_presets.py -- do not edit by hand. "
            "Compositions marked nist_tab1/nist_tab2 are from the NIST X-Ray Mass "
            "Attenuation Coefficients tables (public domain, US Government work); "
            "human tissue compositions therein are ICRU Report 44 (1989)."
        ),
        "materials": materials,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for name, rec in materials.items():
        total = sum(rec["composition"].values())  # type: ignore[union-attr]
        print(f"  {name:<32s} rho={rec['density']:<8} sum(w)={total:.9f} "
              f"[{rec['provenance']}]")
    print(f"wrote {args.out} with {len(materials)} materials")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
