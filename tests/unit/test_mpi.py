"""Unit tests for the Multi-Plane Image configuration and plane geometry.

These cover the parts that need no renderer: eager validation of :class:`MPIConfig`, the
bin-edge arithmetic, and the linear material collapse. The physics -- that the planes
actually partition the line integral -- is ``tests/validation/test_mpi.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from tests.conftest import make_bench_scene, make_mesh_node
from xraysim.materials.database import MaterialDatabase
from xraysim.materials.presets import get_preset
from xraysim.render.mpi import (
    MPIConfig,
    collapse_material_planes,
    mu_over_rho_at,
    plan_bins,
)


def _scene_with_sphere(radius: float = 60.0, center: np.ndarray | None = None):
    """Bench scene holding one icosphere, optionally displaced."""
    scene = make_bench_scene(materials=["Water"], pixels=(32, 32), detector_size_mm=(300.0, 300.0))
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    node = make_mesh_node(sphere, "ball", 0, priority=10)
    if center is not None:
        node.transform.translation = np.asarray(center, dtype=np.float64)
    scene.add_node(node)
    return scene


class TestConfigValidation:
    """A bad MPI configuration must fail before Pass A, with a message that says why."""

    def test_defaults_are_valid(self) -> None:
        """The documented defaults construct without argument."""
        cfg = MPIConfig()
        assert cfg.n_planes == 32
        assert cfg.bin_anchor == "adaptive"
        assert cfg.carrier_mode == "poly_split"

    @pytest.mark.parametrize("n", [-1, 0, 1])
    def test_fewer_than_two_planes_is_refused(self, n: int) -> None:
        """One plane is the projection itself, not a decomposition."""
        with pytest.raises(ValueError, match="n_planes"):
            MPIConfig(n_planes=n)

    def test_fixed_anchor_without_a_range_is_refused(self) -> None:
        """The error names the parameter to supply, not merely the one that is wrong."""
        with pytest.raises(ValueError, match="bin_range_mm"):
            MPIConfig(bin_anchor="fixed")

    @pytest.mark.parametrize("rng", [(0.0, 100.0), (-50.0, 50.0), (200.0, 100.0), (100.0, 100.0)])
    def test_degenerate_ranges_are_refused(self, rng: tuple[float, float]) -> None:
        """Source distances must be positive and ordered."""
        with pytest.raises(ValueError, match="z_near"):
            MPIConfig(bin_anchor="fixed", bin_range_mm=rng)

    def test_unknown_anchor_is_refused(self) -> None:
        """An unrecognised anchor is a typo, not a request for a default."""
        with pytest.raises(ValueError, match="bin_anchor"):
            MPIConfig(bin_anchor="centred")  # type: ignore[arg-type]

    def test_unknown_carrier_mode_is_refused(self) -> None:
        """Likewise for the carrier mode, which changes what the planes mean."""
        with pytest.raises(ValueError, match="carrier_mode"):
            MPIConfig(carrier_mode="mono")  # type: ignore[arg-type]

    def test_equal_mass_spacing_says_it_is_not_implemented(self) -> None:
        """Not silently falling back to uniform: the user asked for something specific."""
        with pytest.raises(NotImplementedError, match="equal_mass"):
            MPIConfig(bin_spacing="equal_mass")

    def test_non_positive_effective_energy_is_refused(self) -> None:
        """E_eff indexes an attenuation table; zero and negative are not energies."""
        with pytest.raises(ValueError, match="e_eff_kev"):
            MPIConfig(e_eff_kev=0.0)


class TestPlaneGeometry:
    """Edges, centres, offsets and magnifications, against closed-form values."""

    def test_fixed_edges_are_exactly_as_requested(self) -> None:
        """`fixed` means fixed: the span is not nudged to fit the geometry."""
        scene = _scene_with_sphere()
        bins = plan_bins(
            scene, MPIConfig(n_planes=4, bin_anchor="fixed", bin_range_mm=(900.0, 1100.0))
        )
        assert bins.n_planes == 4
        np.testing.assert_allclose(bins.z_edges_mm, [900.0, 950.0, 1000.0, 1050.0, 1100.0])
        np.testing.assert_allclose(bins.z_centers_mm, [925.0, 975.0, 1025.0, 1075.0])
        assert bins.thickness_mm == pytest.approx(200.0)
        assert bins.dz_mm == pytest.approx(50.0)

    def test_magnification_is_sid_over_z(self) -> None:
        """m_k = SID / z_k, the whole reason one plane has one magnification."""
        scene = _scene_with_sphere()
        bins = plan_bins(
            scene, MPIConfig(n_planes=4, bin_anchor="fixed", bin_range_mm=(900.0, 1100.0))
        )
        np.testing.assert_allclose(
            bins.magnification, bins.sid_axial_mm / bins.z_centers_mm, rtol=1e-12
        )
        # Nearer the source is more magnified.
        assert np.all(np.diff(bins.magnification) < 0)

    def test_zeta_is_measured_from_the_isocenter(self) -> None:
        """zeta_k = z_k - SOD, so the sign says which side of isocentre a plane is on."""
        scene = _scene_with_sphere()
        bins = plan_bins(
            scene, MPIConfig(n_planes=4, bin_anchor="fixed", bin_range_mm=(900.0, 1100.0))
        )
        np.testing.assert_allclose(bins.zeta_mm, bins.z_centers_mm - bins.sod_axial_mm)

    def test_axis_points_from_the_source_toward_the_detector(self) -> None:
        """A flipped axis would silently invert every depth in the dataset."""
        scene = _scene_with_sphere()
        bins = plan_bins(scene, MPIConfig())
        det = scene.detector_node
        assert det is not None
        to_detector = np.asarray(det.transform.translation) - bins.source_world
        assert float(bins.axis_world @ to_detector) > 0
        assert float(np.linalg.norm(bins.axis_world)) == pytest.approx(1.0)

    def test_adaptive_span_covers_the_geometry(self) -> None:
        """The guarantee the adaptive anchor exists to provide: nothing falls outside."""
        scene = _scene_with_sphere(radius=60.0)
        bins = plan_bins(scene, MPIConfig(n_planes=8))
        node = scene.renderable_meshes[0]
        lo, hi = node.bounds_world()
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        )
        z = (corners - bins.source_world) @ bins.axis_world
        assert bins.z_edges_mm[0] <= z.min() + 1e-9
        assert bins.z_edges_mm[-1] >= z.max() - 1e-9

    def test_adaptive_span_follows_the_object(self) -> None:
        """Per-patient spans are the point of `adaptive`; a fixed span would not move.

        Displaced along the resolved central axis rather than a world axis, so the test
        states what it means regardless of which view the bench scene was built in.
        """
        scene = _scene_with_sphere(radius=30.0)
        near = plan_bins(scene, MPIConfig(n_planes=8))

        shift_mm = 100.0
        scene.renderable_meshes[0].transform.translation = near.axis_world * shift_mm
        far = plan_bins(scene, MPIConfig(n_planes=8))

        np.testing.assert_allclose(far.z_edges_mm, near.z_edges_mm + shift_mm, atol=1e-6)
        assert near.thickness_mm == pytest.approx(far.thickness_mm, rel=1e-9)

    def test_adaptive_without_geometry_is_refused(self) -> None:
        """There is nothing to span, and guessing a span would be inventing data."""
        scene = make_bench_scene(materials=["Water"], pixels=(16, 16))
        with pytest.raises(ValueError, match="adaptive"):
            plan_bins(scene, MPIConfig())

    def test_a_span_behind_the_detector_is_refused(self) -> None:
        """Every plane would be past the image receptor; m_k would be meaningless."""
        scene = _scene_with_sphere()
        with pytest.raises(ValueError, match=r"behind the detector|detector is at"):
            plan_bins(
                scene,
                MPIConfig(n_planes=4, bin_anchor="fixed", bin_range_mm=(5000.0, 6000.0)),
            )

    def test_sidecar_dict_carries_everything_a_reprojection_needs(self) -> None:
        """Consumers must not have to re-derive plane geometry from the scene."""
        scene = _scene_with_sphere()
        bins = plan_bins(scene, MPIConfig(n_planes=6))
        d = bins.to_dict()
        for key in (
            "edges_mm",
            "z_k_mm",
            "zeta_k_mm",
            "m_k",
            "thickness_mm",
            "sid_axial_mm",
            "sod_axial_mm",
            "axis_world",
            "n_planes",
        ):
            assert key in d, f"sidecar is missing {key!r}"
        assert len(d["edges_mm"]) == 7
        assert len(d["m_k"]) == 6


class TestMaterialCollapse:
    """The linear map that turns (M, K) mass thickness into one plane per depth."""

    def test_collapse_is_linear_so_the_sum_survives(self) -> None:
        """The property everything downstream rests on, checked directly."""
        rng = np.random.default_rng(0)
        lambda_bins = rng.random((5, 7, 3, 9)).astype(np.float32)
        mu = np.array([0.2, 1.5, 0.03])
        planes = collapse_material_planes(lambda_bins, mu)
        assert planes.shape == (9, 5, 7)
        # Both sides summed in float64: this test is about the algebra, not about the
        # float32 storage of the buffer, which validation V15 measures separately.
        direct = np.einsum("hwm,m->hw", lambda_bins.astype(np.float64).sum(axis=3), mu)
        np.testing.assert_allclose(planes.sum(axis=0), direct, rtol=1e-12, atol=1e-12)

    def test_mismatched_material_axis_is_refused(self) -> None:
        """A silent broadcast here would weight the wrong material."""
        lambda_bins = np.zeros((2, 2, 3, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="mu_over_rho"):
            collapse_material_planes(lambda_bins, np.array([1.0, 2.0]))

    def test_wrong_rank_is_refused(self) -> None:
        """(H, W, M, K) is the contract; anything else is a plumbing bug upstream."""
        with pytest.raises(ValueError, match=r"\(H, W, M, K\)"):
            collapse_material_planes(np.zeros((2, 2, 3), dtype=np.float32), np.array([1.0]))

    def test_mu_comes_from_the_table_at_the_requested_energy(self) -> None:
        """INV-07: interpolated from the shipped NIST grid, never a literal."""
        db = MaterialDatabase([get_preset("Water"), get_preset("Cortical Bone")])
        mu = mu_over_rho_at(db, 60.0)
        assert mu.shape == (2,)
        # On-grid energies must reproduce the table entry exactly.
        np.testing.assert_allclose(mu[0], db.mu_over_rho_matrix()[0][59], rtol=1e-12)
        # Bone attenuates more than water at 60 keV.
        assert mu[1] > mu[0]

    def test_mu_interpolates_between_grid_points(self) -> None:
        """E_eff is a spectrum mean and lands off the 1 keV grid far more often than on."""
        db = MaterialDatabase([get_preset("Water")])
        lo = mu_over_rho_at(db, 60.0)[0]
        hi = mu_over_rho_at(db, 61.0)[0]
        mid = mu_over_rho_at(db, 60.5)[0]
        assert min(lo, hi) < mid < max(lo, hi)
