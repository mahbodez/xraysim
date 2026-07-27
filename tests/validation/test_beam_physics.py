"""V2, V7, V8, V9 -- beam transport, hardening, geometry falloff and noise."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from tests.conftest import (
    exact_settings,
    make_bench_scene,
    make_mesh_node,
    monochromatic_spectrum,
)
from xraysim.api.facade import RenderSettings, render
from xraysim.core.units import ENERGY_GRID_KEV, mass_thickness
from xraysim.materials.presets import get_preset

pytestmark = pytest.mark.validation


def _slab_scene(thickness_mm: float, material: str = "Water", **kwargs: object):  # type: ignore[no-untyped-def]
    """A uniform slab normal to the beam, thick along the AP (+Y) axis."""
    scene = make_bench_scene(materials=[material], **kwargs)  # type: ignore[arg-type]
    box = trimesh.creation.box(extents=[400.0, thickness_mm, 400.0])
    scene.add_node(make_mesh_node(box, "slab", 0, priority=10))
    return scene


class TestV2MonochromaticSlab:
    """V2: monochromatic uniform water slab -- rendered ``I/I0`` vs ``exp(-mu d)``, < 0.1%."""

    @pytest.mark.parametrize("thickness_mm", [10.0, 50.0, 100.0, 200.0])
    @pytest.mark.parametrize("energy_kev", [40.0, 60.0, 100.0])
    def test_beer_lambert(self, thickness_mm: float, energy_kev: float) -> None:
        """The single most important quantitative check in the project."""
        scene = _slab_scene(thickness_mm, mono_kev=energy_kev, pixels=(16, 16),
                            detector_size_mm=(40.0, 40.0))
        settings = exact_settings()
        with_slab = render(scene, ("intensity",), settings=settings)

        slab = scene.find("slab")
        assert slab is not None
        slab.visible = False
        without = render(scene, ("intensity",), settings=settings)

        centre = (8, 8)
        ratio = with_slab.intensity_raw[centre] / without.intensity_raw[centre]

        water = get_preset("Water")
        mu_rho = float(np.interp(energy_kev, ENERGY_GRID_KEV, water.mu_over_rho))
        expected = float(np.exp(-mu_rho * mass_thickness(water.density, thickness_mm)))

        rel = abs(ratio - expected) / expected
        assert rel < 1e-3, f"I/I0 {ratio:.8f} vs exp(-mu d) {expected:.8f} ({rel:.2e})"

    def test_mass_thickness_matches_rho_times_length(self) -> None:
        """``Lambda = rho L / 10`` exactly -- the section 0.3 unit conversion."""
        thickness = 137.0
        scene = _slab_scene(thickness, mono_kev=60.0, pixels=(8, 8),
                            detector_size_mm=(20.0, 20.0))
        result = render(scene, ("intensity", "lambda"), settings=exact_settings())
        water = get_preset("Water")
        expected = mass_thickness(water.density, thickness)
        assert result.aovs.lambda_[4, 4, 0] == pytest.approx(expected, rel=1e-4)


class TestV7BeamHardening:
    """V7: transmitted mean energy increases monotonically with ``Lambda``.

    Section 2.2: beam hardening is *not* implemented as an effect. It emerges from the
    polychromatic sum, and this test is how we know it does.
    """

    def test_mean_energy_is_strictly_monotone_in_thickness(self) -> None:
        """A thicker absorber must always harden the beam, never soften it."""
        energies = []
        for thickness in (0.0, 10.0, 25.0, 50.0, 100.0, 150.0, 200.0, 300.0):
            scene = make_bench_scene(materials=["Water"], pixels=(8, 8),
                                     detector_size_mm=(20.0, 20.0), kvp=120.0)
            if thickness > 0:
                box = trimesh.creation.box(extents=[400.0, thickness, 400.0])
                scene.add_node(make_mesh_node(box, "slab", 0, priority=10))
            result = render(scene, ("intensity",), settings=exact_settings())
            energies.append(float(result.spectral.mean_transmitted_energy_kev[4, 4]))

        diffs = np.diff(energies)
        assert np.all(diffs > 0), f"not strictly monotone: {energies}"

    def test_monochromatic_beam_does_not_harden(self) -> None:
        """A delta-function spectrum cannot harden; if it does, something is wrong."""
        results = []
        for thickness in (10.0, 200.0):
            scene = _slab_scene(thickness, mono_kev=60.0, pixels=(8, 8),
                                detector_size_mm=(20.0, 20.0))
            result = render(scene, ("intensity",), settings=exact_settings())
            results.append(float(result.spectral.mean_transmitted_energy_kev[4, 4]))
        # The pass accumulates in float32, so "unchanged" can only be asserted to within
        # a few ULP at 60 keV (1 ULP is 3.8e-6); a tighter bound is a rounding lottery.
        tolerance = 4.0 * float(np.spacing(np.float32(60.0)))
        assert results[0] == pytest.approx(60.0, abs=tolerance)
        assert results[1] == pytest.approx(60.0, abs=tolerance)

    def test_hardening_is_stronger_for_bone_than_water(self) -> None:
        """Photoelectric absorption is steeper in Z, so bone hardens the beam more."""
        hardening = {}
        for material in ("Water", "ICRU-44 Cortical Bone"):
            scene = make_bench_scene(materials=[material], pixels=(8, 8),
                                     detector_size_mm=(20.0, 20.0), kvp=80.0)
            box = trimesh.creation.box(extents=[400.0, 50.0, 400.0])
            scene.add_node(make_mesh_node(box, "slab", 0, priority=10))
            result = render(scene, ("intensity",), settings=exact_settings())
            hardening[material] = float(result.spectral.mean_transmitted_energy_kev[4, 4])
        assert hardening["ICRU-44 Cortical Bone"] > hardening["Water"]


class TestV8EmptySceneGeometry:
    """V8: empty scene intensity falls as ``1/r^2`` and ``cos^3(gamma)`` -- < 0.5%."""

    def test_inverse_square_and_obliquity(self) -> None:
        """Compare the rendered falloff against the closed-form geometric factor.

        The detector response is energy dependent through ``eta_abs``, which itself has a
        ``1/cos(gamma)`` path term, so the comparison uses the full analytic model rather
        than a bare ``cos^3``.
        """
        scene = make_bench_scene(
            materials=["Air"], pixels=(65, 65), detector_size_mm=(600.0, 600.0),
            sid=1000.0, sod=500.0, mono_kev=60.0,
        )
        # Remove the collimator so the field edge does not confound the falloff.
        src = scene.source_node
        assert src is not None and src.source is not None
        from xraysim.source.collimator import Collimator

        src.source.collimation = Collimator()

        result = render(scene, ("intensity",), settings=exact_settings())
        image = result.intensity_raw

        det = scene.detector_node
        assert det is not None and det.detector is not None
        m = det.transform.matrix()
        centers = det.detector.pixel_centers_world(det.transform)
        source_pos = src.transform.translation
        delta = centers - source_pos
        r = np.linalg.norm(delta, axis=-1)
        directions = delta / r[..., None]
        normal = m[:3, 2] / np.linalg.norm(m[:3, 2])
        cos_gamma = np.abs(directions @ normal)

        # Analytic model: inverse square x cos^2 (two geometric factors) x eta(1/cos).
        from xraysim.materials.presets import get_preset as _get
        from xraysim.materials.xcom import mu_over_rho_compound

        scint = _get(det.detector.scintillator)
        mu_rho = float(
            mu_over_rho_compound(scint.composition, np.array([60.0]))[0]
        )
        lam = mass_thickness(scint.density, det.detector.thickness_mm)
        eta = 1.0 - np.exp(-mu_rho * lam / cos_gamma)

        analytic = (1.0 / r**2) * cos_gamma * cos_gamma * eta
        analytic = analytic / analytic[32, 32]
        rendered = image / image[32, 32]

        rel = np.abs(rendered - analytic) / np.maximum(analytic, 1e-30)
        assert float(rel.max()) < 5e-3, f"max deviation {rel.max():.4%}"

    def test_intensity_scales_as_inverse_square_with_sid(self) -> None:
        """Doubling SID quarters the fluence, to within the obliquity of the field."""
        values = {}
        for sid in (1000.0, 2000.0):
            scene = make_bench_scene(
                materials=["Air"], pixels=(9, 9), detector_size_mm=(20.0, 20.0),
                sid=sid, sod=sid / 2, mono_kev=60.0,
            )
            result = render(scene, ("intensity",), settings=exact_settings())
            values[sid] = float(result.intensity_raw[4, 4])
        assert values[1000.0] / values[2000.0] == pytest.approx(4.0, rel=2e-3)

    def test_mas_scales_fluence_linearly(self) -> None:
        """Section 4.3: mAs scales fluence linearly."""
        scene = make_bench_scene(materials=["Air"], pixels=(9, 9),
                                 detector_size_mm=(20.0, 20.0), kvp=80.0, mas=1.0)
        src = scene.source_node
        assert src is not None and src.source is not None
        low = render(scene, ("intensity",), settings=exact_settings())
        src.source.mas = 4.0
        src.source.invalidate()
        high = render(scene, ("intensity",), settings=exact_settings())
        ratio = high.intensity_raw[4, 4] / low.intensity_raw[4, 4]
        assert ratio == pytest.approx(4.0, rel=1e-6)


class TestV9Noise:
    """V9: pixel variance vs Poisson prediction; ``SNR ~ sqrt(mAs)`` -- slope 0.5 +/- 0.02."""

    @staticmethod
    def _uniform_scene(mas: float, seed: int = 0):  # type: ignore[no-untyped-def]
        """A flat field with a modest absorber, so every pixel has the same statistics."""
        scene = make_bench_scene(
            materials=["Water"], pixels=(64, 64), detector_size_mm=(40.0, 40.0),
            kvp=80.0, mas=mas, sid=1000.0, sod=500.0,
        )
        box = trimesh.creation.box(extents=[400.0, 50.0, 400.0])
        scene.add_node(make_mesh_node(box, "slab", 0, priority=10))
        det = scene.detector_node
        assert det is not None and det.detector is not None
        det.detector.noise.seed = seed
        # Isolate quantum noise: no electronic floor, no MTF correlation, no saturation.
        det.detector.noise.electronic = False
        det.detector.mtf.enabled = False
        det.detector.saturate = False
        return scene

    def test_snr_scales_as_sqrt_mas(self) -> None:
        """The headline V9 criterion, over two decades of mAs."""
        mas_values = np.array([0.5, 1.5, 5.0, 15.0, 50.0])
        snrs = []
        for mas in mas_values:
            scene = self._uniform_scene(float(mas))
            settings = RenderSettings(
                apply_noise=True, apply_mtf=False, apply_postproc=False, digitize=False
            )
            result = render(scene, ("intensity",), settings=settings)
            # Central region only, to avoid the field edge and heel gradient.
            roi = result.intensity[16:48, 16:48]
            snrs.append(float(roi.mean() / roi.std()))

        slope, _ = np.polyfit(np.log(mas_values), np.log(np.asarray(snrs)), 1)
        assert abs(slope - 0.5) < 0.02, f"SNR slope {slope:.4f}, expected 0.5"

    def test_variance_matches_the_swank_prediction(self) -> None:
        """Relative variance must equal ``1/N_eff`` to within sampling error."""
        scene = self._uniform_scene(4.0)
        settings = RenderSettings(
            apply_noise=True, apply_mtf=False, apply_postproc=False, digitize=False
        )
        result = render(scene, ("intensity",), settings=settings)
        roi = result.intensity[16:48, 16:48]
        measured = float((roi.std() / roi.mean()) ** 2)

        n_eff = result.response.n_eff[16:48, 16:48]
        predicted = float(np.mean(1.0 / n_eff))
        # 1024 pixels -> the sample variance itself has ~4% relative uncertainty.
        assert measured == pytest.approx(predicted, rel=0.15), (
            f"relative variance {measured:.3e} vs predicted 1/N_eff {predicted:.3e}"
        )

    def test_noise_free_render_is_seed_independent(self) -> None:
        """With noise disabled the seed must have no effect whatsoever.

        A field with no noise is still not *uniform* -- inverse-square and obliquity
        impose a real gradient across the detector -- so the meaningful test is that the
        image does not depend on the random seed at all.
        """
        scene = self._uniform_scene(4.0, seed=1)
        first = render(scene, ("intensity",), settings=exact_settings())
        det = scene.detector_node
        assert det is not None and det.detector is not None
        det.detector.noise.seed = 987654
        second = render(scene, ("intensity",), settings=exact_settings())
        np.testing.assert_array_equal(first.intensity, second.intensity)

    def test_noise_free_field_has_no_high_frequency_structure(self) -> None:
        """Disabling noise must remove the pixel-to-pixel scatter, not merely reduce it.

        The field is never *uniform* -- inverse-square and obliquity impose a smooth
        gradient -- so the comparison is against the same scene rendered with noise on.
        """
        scene = self._uniform_scene(4.0)
        clean = render(scene, ("intensity",), settings=exact_settings())
        noisy = render(
            scene, ("intensity",),
            settings=RenderSettings(
                apply_noise=True, apply_mtf=False, apply_postproc=False, digitize=False
            ),
        )
        roi = slice(24, 40)
        clean_scatter = float(np.abs(np.diff(clean.intensity[roi, roi], axis=1)).mean())
        noisy_scatter = float(np.abs(np.diff(noisy.intensity[roi, roi], axis=1)).mean())
        assert clean_scatter < noisy_scatter / 100.0, (
            f"noise-free scatter {clean_scatter:.3e} is not negligible against "
            f"{noisy_scatter:.3e}"
        )

    def test_photon_counting_has_lower_variance_than_energy_integrating(self) -> None:
        """Section 9.2: energy weighting inflates variance above the plain photon count.

        This is the Swank effect. If the two ever come out equal, ``N_eff`` has silently
        become the photon count.
        """
        scene = self._uniform_scene(4.0)
        settings = RenderSettings(
            apply_noise=False, apply_mtf=False, apply_postproc=False, digitize=False
        )
        integ = render(scene, ("intensity",), settings=settings)
        settings.photon_counting = True
        counting = render(scene, ("intensity",), settings=settings)

        n_eff_integ = float(np.median(integ.response.n_eff))
        n_eff_count = float(np.median(counting.response.n_eff))
        assert n_eff_count > n_eff_integ


class TestSpectrumIsNotBlurred:
    """Section 0.2 corollary: ``Lambda`` must never be blurred.

    Blur is applied to intensity downstream. If a future change ever smoothed the
    mass-thickness buffer, a sharp edge would leak across pixels *before* the exponential,
    which these tests would catch.
    """

    def test_lambda_edge_stays_sharp(self) -> None:
        """The Lambda buffer of a sharp object has a one-pixel transition."""
        scene = make_bench_scene(materials=["Water"], pixels=(64, 64),
                                 detector_size_mm=(200.0, 200.0), mono_kev=60.0)
        box = trimesh.creation.box(extents=[50.0, 50.0, 400.0])
        scene.add_node(make_mesh_node(box, "block", 0, priority=10))
        # Focal blur would smooth the *intensity*, but not Lambda.
        result = render(scene, ("intensity", "lambda"), settings=exact_settings())
        lam = result.aovs.lambda_[32, :, 0]
        nonzero = np.nonzero(lam > 0.01 * lam.max())[0]
        assert nonzero.size > 0
        # Between fully-outside and fully-inside there should be at most a couple of
        # partially covered pixels, not a smooth ramp.
        interior = lam[nonzero[2:-2]]
        assert float(interior.std() / interior.mean()) < 0.02

    def test_monochromatic_transmission_is_exactly_exponential(self) -> None:
        """Two slabs in series attenuate as the product, never as a sum of blurs."""
        thicknesses = [40.0, 80.0]
        transmissions = []
        for thickness in thicknesses:
            scene = _slab_scene(thickness, mono_kev=60.0, pixels=(8, 8),
                                detector_size_mm=(20.0, 20.0))
            with_slab = render(scene, ("intensity",), settings=exact_settings())
            slab = scene.find("slab")
            assert slab is not None
            slab.visible = False
            empty = render(scene, ("intensity",), settings=exact_settings())
            transmissions.append(
                float(with_slab.intensity_raw[4, 4] / empty.intensity_raw[4, 4])
            )
        # T(2d) must equal T(d)^2 for a monochromatic beam.
        assert transmissions[1] == pytest.approx(transmissions[0] ** 2, rel=1e-4)


class TestMonochromaticHelper:
    """Guard for the test helper itself."""

    def test_delta_spectrum_places_all_fluence_in_one_bin(self) -> None:
        """The monochromatic helper must be a true delta on the 1 keV grid."""
        spectrum = monochromatic_spectrum(60.0, 1.0)
        assert spectrum.fluence.sum() == pytest.approx(1.0)
        assert spectrum.mean_energy_kev == pytest.approx(60.0)
