"""V1 and V6 -- the tests that let a physicist trust the materials and spectra.

Specification section 12 singles out V1, V2, V3 and V6 as the ones that establish
trust; V1 and V6 live here and depend on no rendering at all, which is why milestone M1
can be accepted before a single ray is cast.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from xraysim.core.units import ENERGY_GRID_KEV
from xraysim.materials.presets import get_preset
from xraysim.materials.xcom import mu_over_rho_element
from xraysim.spectra.filtration import Filter, apply_filtration
from xraysim.spectra.hvl import beam_quality, half_value_layer
from xraysim.spectra.tube import get_spectrum_table, tube_spectrum

pytestmark = pytest.mark.validation

REFERENCE_PATH = Path(__file__).parent / "nist_reference.json"


@pytest.fixture(scope="module")
def nist_reference() -> dict:
    """Independently sourced NIST values (see tools/build_reference_values.py)."""
    if not REFERENCE_PATH.exists():
        pytest.skip(
            f"{REFERENCE_PATH.name} missing; regenerate with "
            "python tools/build_reference_values.py"
        )
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


def _at(values: np.ndarray, energy_kev: float) -> float:
    """Value on the canonical grid at one energy."""
    return float(np.interp(energy_kev, ENERGY_GRID_KEV, values))


class TestV1MassAttenuation:
    """V1: ``(mu/rho)`` vs NIST reference values -- acceptance < 1% relative error."""

    def test_compounds_match_nist_compound_tables(self, nist_reference: dict) -> None:
        """The mixture rule reproduces NIST's own independently tabulated compounds.

        This is the non-circular half of V1: xraysim computes each compound from the
        *element* tables via the mixture rule, using ICRU-44 compositions, and compares
        against NIST's separately published *compound* tabulation.
        """
        worst = 0.0
        failures = []
        for name, points in nist_reference["compounds"].items():
            material = get_preset(name)
            for energy_str, expected in points.items():
                got = _at(material.mu_over_rho, float(energy_str))
                rel = abs(got - expected) / expected
                worst = max(worst, rel)
                if rel >= 0.01:
                    failures.append(f"{name} @ {energy_str} keV: {got} vs {expected} ({rel:.3%})")
        assert not failures, "V1 compound failures:\n" + "\n".join(failures)
        assert worst < 0.01, f"worst compound error {worst:.4%}"

    def test_elements_match_raw_nist_pages(self, nist_reference: dict) -> None:
        """Element values match the raw NIST tabulation, not the shipped .npz.

        Catches any bug in the table build pipeline: page parsing, edge segmentation or
        log-log resampling.
        """
        failures = []
        for symbol, points in nist_reference["elements"].items():
            for energy_str, expected in points.items():
                got = _at(mu_over_rho_element(symbol), float(energy_str))
                rel = abs(got - expected) / expected
                if rel >= 0.01:
                    failures.append(
                        f"{symbol} @ {energy_str} keV: {got} vs {expected} ({rel:.3%})"
                    )
        assert not failures, "V1 element failures:\n" + "\n".join(failures)

    def test_specification_named_materials(self, nist_reference: dict) -> None:
        """Section 12 names water, cortical bone, air, Ti and I explicitly."""
        for name in ("Water", "Air", "ICRU-44 Cortical Bone"):
            assert name in nist_reference["compounds"]
        for symbol in ("Ti", "I"):
            assert symbol in nist_reference["elements"]

    def test_iodine_k_edge_is_sharp_and_correctly_placed(self) -> None:
        """The iodine K edge (33.17 keV) must be a step, not a smoothed ramp.

        Section 3.1: interpolating across an absorption edge destroys exactly the
        contrast mechanism that makes iodine a contrast agent.
        """
        below = mu_over_rho_element("I", np.array([33.0]), exact=True)[0]
        above = mu_over_rho_element("I", np.array([33.3]), exact=True)[0]
        assert above / below > 4.0, (
            f"K-edge jump only {above / below:.2f}x; the interpolator is smoothing "
            "across the edge"
        )

    def test_barium_k_edge_present(self) -> None:
        """Barium K edge at 37.4 keV, likewise."""
        below = mu_over_rho_element("Ba", np.array([37.0]), exact=True)[0]
        above = mu_over_rho_element("Ba", np.array([37.8]), exact=True)[0]
        assert above / below > 4.0

    def test_compositions_sum_to_one(self) -> None:
        """Every shipped preset satisfies the section 3.2 invariant."""
        from xraysim.materials.presets import preset_materials

        for name, material in preset_materials().items():
            total = sum(material.composition.values())
            assert abs(total - 1.0) < 1e-6, f"{name} sums to {total}"


class TestV6HalfValueLayer:
    """V6: HVL in Al at 80 kVp with 2.5 mm Al -- acceptance within 5%."""

    def test_hvl1_at_80kvp(self) -> None:
        """The headline V6 case from section 12."""
        spectrum = apply_filtration(
            tube_spectrum(80.0, 1.0), [Filter("Aluminium", 2.5, "inherent")]
        )
        got = half_value_layer(spectrum, "Aluminium", order=1)
        reference, _ = get_spectrum_table().reference_hvl(80.0)
        rel = abs(got - reference) / reference
        assert rel < 0.05, f"HVL1 {got:.4f} vs reference {reference:.4f} mm Al ({rel:.2%})"

    @pytest.mark.parametrize("kvp", [50, 60, 70, 80, 90, 100, 120, 140, 150])
    def test_hvl_across_the_range(self, kvp: int) -> None:
        """Our HVL implementation agrees with SpekPy's across the diagnostic range.

        Independent in every respect that matters: different attenuation data (NIST XCOM
        versus PENELOPE), a different HVL solver, and our own filtration chain.
        """
        spectrum = apply_filtration(
            tube_spectrum(float(kvp), 1.0), [Filter("Aluminium", 2.5, "inherent")]
        )
        quality = beam_quality(spectrum)
        ref1, ref2 = get_spectrum_table().reference_hvl(float(kvp))
        assert abs(quality.hvl1_mm_al - ref1) / ref1 < 0.05
        assert abs(quality.hvl2_mm_al - ref2) / ref2 < 0.05

    def test_hvl_is_computed_on_air_kerma_not_photon_count(self) -> None:
        """HVL is defined on air kerma; using photon count gives a different answer.

        If this test ever fails because the two agree, the kerma weighting has been lost.
        """
        spectrum = apply_filtration(
            tube_spectrum(80.0, 1.0), [Filter("Aluminium", 2.5, "inherent")]
        )
        kerma_hvl = half_value_layer(spectrum, "Aluminium", order=1)

        # Photon-count HVL: find where the transmitted *count* halves.
        from xraysim.core.units import mass_thickness
        from xraysim.materials.xcom import mu_over_rho_compound

        al = get_preset("Aluminium")
        mu_rho = mu_over_rho_compound(al.composition, spectrum.energies_kev)
        lo, hi = 0.0, 50.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            t = np.exp(-mu_rho * mass_thickness(al.density, mid))
            frac = (spectrum.fluence * t).sum() / spectrum.fluence.sum()
            if frac > 0.5:
                lo = mid
            else:
                hi = mid
        count_hvl = 0.5 * (lo + hi)
        assert abs(kerma_hvl - count_hvl) > 0.05, (
            "kerma-weighted and count-weighted HVL are suspiciously equal; "
            "the air-kerma weighting may have been dropped"
        )

    def test_homogeneity_coefficient_is_physical(self) -> None:
        """HVL2 > HVL1 for a polychromatic beam: the beam hardens as it is filtered."""
        spectrum = apply_filtration(
            tube_spectrum(100.0, 1.0), [Filter("Aluminium", 2.5, "inherent")]
        )
        quality = beam_quality(spectrum)
        assert quality.hvl2_mm_al > quality.hvl1_mm_al
        assert 0.5 < quality.homogeneity_coefficient < 1.0

    def test_added_copper_hardens_the_beam(self) -> None:
        """Copper filtration raises HVL and lowers fluence -- both, not one."""
        base = apply_filtration(tube_spectrum(120.0, 1.0), [Filter("Aluminium", 2.5)])
        with_cu = apply_filtration(
            tube_spectrum(120.0, 1.0), [Filter("Aluminium", 2.5), Filter("Copper", 0.1)]
        )
        assert half_value_layer(with_cu) > half_value_layer(base)
        assert with_cu.total_fluence < base.total_fluence
        assert with_cu.mean_energy_kev > base.mean_energy_kev
