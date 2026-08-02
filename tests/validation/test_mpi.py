"""V15-V18, V22 -- Multi-Plane Image additivity, depth binning and per-plane geometry.

These are the tests that make the MPI trustworthy as a data product. V15 is the one that
matters most: if the planes do not sum to the projection, nothing downstream of them means
anything, and the failure is invisible in any single plane.

On the tolerances
-----------------
The partition is *exact* in exact arithmetic -- the planes are a decomposition of the
integration interval, not samples of it. Every residual measured here is float32 rounding,
and it is dominated by ``Lambda`` itself rather than by the binning: ``Lambda`` accumulates
one float32 addition per march step, while a bin receives only the subset of steps that
fall inside it. That is why the volume tolerance is looser than the mesh one, and the
numbers below are the mechanism, not a fudge factor:

* mesh, one interval per ray, no accumulation           measured 8.0e-8
* volume, ~100 march steps, float32 accumulation        measured 1.2e-6
  bound  sqrt(N) * eps_f32 = sqrt(100) * 1.19e-7        = 1.2e-6

The NumPy reference backend accumulates ``Lambda`` in float64 and returns 9.7e-8 on the
identical volume scene, which is the evidence that the float32 accumulation in ``Lambda``
-- not the depth partition -- is what sets the volume figure.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from tests.conftest import exact_settings, make_bench_scene, make_mesh_node
from xraysim.api.facade import render
from xraysim.core.nodes import VolumeNode
from xraysim.render.mpi import MPIConfig, plan_bins

pytestmark = pytest.mark.validation

EPS_F32 = float(np.finfo(np.float32).eps)

MESH_SUM_TOL = 1e-6
"""Acceptance for analytic mesh geometry: one interval per ray, so no accumulation."""

VOLUME_SUM_TOL = 5e-6
"""Acceptance for a marched volume.

Derived, not chosen: ``Lambda`` accumulates one float32 addition per march step, so its
own noise floor is ``~sqrt(N) * eps_f32``. At the 0.5-voxel step of section 5.3 a 200 mm
object is ~100 steps, giving 1.2e-6, which is what is measured. The factor of four is
headroom for denser volumes along the diagonal of the field, not slack for a bug: a real
binning error is a fixed fraction of the mass, orders of magnitude above this.
"""


def _sphere_scene(radius=60.0, center=None, pixels=(48, 48), material="Water"):
    """Bench scene with a single icosphere, optionally displaced."""
    scene = make_bench_scene(materials=[material], pixels=pixels, detector_size_mm=(300.0, 300.0))
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    node = make_mesh_node(sphere, "ball", 0, priority=10)
    if center is not None:
        node.transform.translation = np.asarray(center, dtype=np.float64)
    scene.add_node(node)
    return scene


def _central_axis(scene) -> np.ndarray:
    """The unit source-to-detector axis, resolved exactly as ``plan_bins`` resolves it.

    Uses a fixed span so it works on a scene that has no geometry yet -- which is the
    point, since the slab below has to be built *along* this axis before it can be added.
    """
    probe = MPIConfig(n_planes=2, bin_anchor="fixed", bin_range_mm=(900.0, 1100.0))
    return plan_bins(scene, probe).axis_world


def _slab_scene(thickness_mm, half_width_mm=40.0, depth_offset_mm=0.0, pixels=(48, 48)):
    """Bench scene with one plate whose *thin* dimension lies along the central axis.

    Getting this backwards produces a plate 2 x half_width thick along the beam, which
    spans many planes and looks like a binning failure rather than a test that asked the
    wrong question.
    """
    scene = make_bench_scene(materials=["Water"], pixels=pixels, detector_size_mm=(300.0, 300.0))
    axis = _central_axis(scene)
    assert np.isclose(np.abs(axis).max(), 1.0, atol=1e-6), (
        "this helper assumes the bench scene's axis is world-axis-aligned"
    )
    extents = np.where(np.abs(axis) > 0.5, thickness_mm, 2.0 * half_width_mm)
    node = make_mesh_node(trimesh.creation.box(extents=extents), "slab", 0, priority=10)
    node.transform.translation = axis * depth_offset_mm
    scene.add_node(node)
    return scene


def _volume_scene(n=24, spacing=4.0, pixels=(32, 32)):
    """Bench scene with a uniform voxel cube, for the marched path."""
    scene = make_bench_scene(materials=["Water"], pixels=pixels, detector_size_mm=(300.0, 300.0))
    half = 0.5 * n * spacing
    scene.add_node(
        VolumeNode(
            name="cube",
            density=np.ones((n, n, n), dtype=np.float32),
            material=np.zeros((n, n, n), dtype=np.uint8),
            spacing_mm=np.array([spacing, spacing, spacing]),
            origin_mm=np.array([-half + 0.5 * spacing] * 3),
            priority=5,
        )
    )
    return scene


def _render_mpi(scene, config=None, **overrides):
    """Render with every stochastic and cosmetic stage off, and an MPI requested."""
    settings = exact_settings(mpi=config or MPIConfig(n_planes=8), **overrides)
    return render(scene, aovs=["intensity", "lambda", "mpi"], settings=settings)


def _sum_error(result) -> float:
    """max |sum_k Lambda_{m,k} - Lambda_m| relative to the peak mass thickness."""
    lam = result.aovs.lambda_
    lam_bins = result.aovs.lambda_bins
    assert lam_bins is not None
    diff = np.abs(lam_bins.sum(axis=3) - lam)
    scale = max(float(np.abs(lam).max()), 1e-30)
    return float(diff.max()) / scale


class TestV15SumConstraint:
    """V15: ``sum_k Lambda_{m,k} == Lambda_m`` and ``sum_k ell_k == X_eff``.

    The headline acceptance criterion. Everything else about an MPI is only meaningful if
    this holds, and it holds by construction -- the depth planes partition the integration
    interval rather than sampling it.
    """

    @pytest.mark.parametrize("n_planes", [2, 8, 32, 64])
    def test_mesh_sum_is_exact_at_every_plane_count(self, n_planes: int) -> None:
        """The residual must not grow with K: more planes is more splits, not more error."""
        result = _render_mpi(_sphere_scene(), MPIConfig(n_planes=n_planes))
        assert _sum_error(result) < MESH_SUM_TOL

    def test_volume_sum_is_exact(self) -> None:
        """The marched path, where a sample segment can straddle a plane boundary."""
        result = _render_mpi(_volume_scene(), MPIConfig(n_planes=8))
        assert _sum_error(result) < VOLUME_SUM_TOL

    def test_mesh_and_volume_composite_sum_is_exact(self) -> None:
        """Both accumulation paths writing the same bins, with priority compositing live."""
        scene = _volume_scene()
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=30.0)
        scene.add_node(make_mesh_node(sphere, "implant", 0, priority=10))
        result = _render_mpi(scene, MPIConfig(n_planes=16))
        assert _sum_error(result) < VOLUME_SUM_TOL

    def test_carrier_reconstructs_the_monochromatic_image(self) -> None:
        """``sum_k ell_k`` against X_eff collapsed from the *unbinned* Lambda."""
        result = _render_mpi(_sphere_scene(), MPIConfig(n_planes=32))
        residual = result.mpi.sum_residual()
        assert residual["max_rel"] < MESH_SUM_TOL

    def test_the_carrier_is_the_plane_sum_exactly(self) -> None:
        """A consumer who sums the planes must get the carrier back with no residual."""
        result = _render_mpi(_sphere_scene(), MPIConfig(n_planes=8))
        np.testing.assert_array_equal(result.planes.sum(axis=0), result.carrier)

    def test_requesting_an_mpi_does_not_change_lambda(self) -> None:
        """INV-18: the binning is additional output, never a perturbation of Pass A.

        This is the guard on the kernel change itself. If adding the depth-bin argument
        altered the ordinary accumulation by so much as an ulp, every golden image and
        every V1-V14 result would be quietly off.
        """
        plain = render(_sphere_scene(), aovs=["lambda"], settings=exact_settings())
        binned = _render_mpi(_sphere_scene(), MPIConfig(n_planes=32))
        np.testing.assert_array_equal(plain.aovs.lambda_, binned.aovs.lambda_)


class TestV16AnalyticSlab:
    """V16: a slab thin enough to sit inside one plane puts its mass in that plane.

    Acceptance: < 0.1% leakage into every other plane.

    The span is fixed rather than adaptive so the plane boundaries are known numbers and
    the slab can be placed deliberately relative to them -- at a plane centre for the
    confinement test, and exactly on a boundary for the splitting test below.
    """

    SPAN = (900.0, 1100.0)
    N_PLANES = 20
    PLANE_MM = 10.0

    def _run(self, thickness_mm: float, depth_offset_mm: float):
        scene = _slab_scene(thickness_mm=thickness_mm, depth_offset_mm=depth_offset_mm)
        config = MPIConfig(n_planes=self.N_PLANES, bin_anchor="fixed", bin_range_mm=self.SPAN)
        result = _render_mpi(scene, config)
        bins = result.mpi.bins
        node = scene.renderable_meshes[0]
        z_center = float((node.center_world - bins.source_world) @ bins.axis_world)
        return result, bins, z_center

    def test_a_thin_slab_lands_in_one_plane(self) -> None:
        """A 4 mm slab centred on a 10 mm plane leaves less than 0.1% of itself outside."""
        # Isocentre is at z = 1000, which is a plane *boundary* for this span. Offsetting
        # by half a plane puts the slab at a plane centre, which is what the test means.
        result, bins, z_center = self._run(thickness_mm=4.0, depth_offset_mm=-0.5 * self.PLANE_MM)
        expected = int(np.searchsorted(bins.z_edges_mm, z_center) - 1)
        assert bins.z_centers_mm[expected] == pytest.approx(z_center), (
            "the slab was meant to sit at a plane centre"
        )

        per_plane = result.planes.sum(axis=(1, 2))
        total = per_plane.sum()
        assert total > 0
        leak = 1.0 - per_plane[expected] / total
        assert leak < 1e-3, (
            f"{leak:.3%} of the slab's mass leaked out of plane {expected}; "
            f"profile = {np.round(per_plane / total, 5)}"
        )

    def test_a_slab_on_a_boundary_splits_evenly_and_is_not_duplicated(self) -> None:
        """A boundary splits mass in proportion; it neither duplicates nor drops it.

        Without this, a kernel that wrote every straddling segment to *both* neighbours
        would still pass the confinement test above -- and would double the dataset's
        total attenuation without changing any single plane's appearance.
        """
        result, bins, z_center = self._run(thickness_mm=4.0, depth_offset_mm=0.0)
        assert z_center in bins.z_edges_mm, "the slab was meant to sit on a boundary"

        per_plane = result.planes.sum(axis=(1, 2))
        total = per_plane.sum()
        occupied = np.nonzero(per_plane > 1e-6 * per_plane.max())[0]
        assert len(occupied) == 2, f"expected two planes, got profile {per_plane}"
        assert occupied[1] == occupied[0] + 1

        share = per_plane[occupied] / total
        np.testing.assert_allclose(share, [0.5, 0.5], atol=2e-3)
        assert result.mpi.sum_residual()["max_rel"] < MESH_SUM_TOL


class TestV17SphereAtDepth:
    """V17: a sphere's mass is confined to the planes it spans, with the right centroid.

    Acceptance: confinement exact to the float32 floor; centroid within 1% of the radius.
    """

    RADIUS = 50.0

    def _profile(self, offset_along_axis_mm: float):
        """Per-plane mass profile for a sphere displaced along the central axis."""
        scene = _sphere_scene(radius=self.RADIUS, pixels=(65, 65))
        axis = _central_axis(scene)
        scene.renderable_meshes[0].transform.translation = axis * offset_along_axis_mm

        config = MPIConfig(n_planes=20, bin_anchor="fixed", bin_range_mm=(880.0, 1120.0))
        result = _render_mpi(scene, config)
        bins = result.mpi.bins
        node = scene.renderable_meshes[0]
        z_center = float((node.center_world - bins.source_world) @ bins.axis_world)
        return result.planes.sum(axis=(1, 2)), bins, z_center, result.planes

    @pytest.mark.parametrize("offset", [-40.0, 0.0, 60.0])
    def test_mass_is_confined_to_the_spanning_planes(self, offset: float) -> None:
        """A sphere occupies z in [z_c - R, z_c + R] for *every* ray, not just the axial one.

        Bins are planes of constant depth, so this is a statement about the geometry and
        holds exactly -- unlike a path-length binning, where a divergent ray's shells
        would smear the sphere across neighbouring bins.
        """
        per_plane, bins, z_center, _ = self._profile(offset)
        total = per_plane.sum()
        assert total > 0
        outside = (bins.z_edges_mm[1:] <= z_center - self.RADIUS) | (
            bins.z_edges_mm[:-1] >= z_center + self.RADIUS
        )
        assert outside.any(), "test is vacuous unless some planes lie outside the sphere"
        leaked = per_plane[outside].sum() / total
        assert leaked < 1e-5, f"{leaked:.2e} of the sphere's mass fell outside its own extent"

    @pytest.mark.parametrize("offset", [-40.0, 0.0, 60.0])
    def test_the_depth_centroid_is_the_sphere_centre(self, offset: float) -> None:
        """The depth-centroid of a ray through the centre locates the sphere, within 1% of R.

        Measured **per ray**, not by summing each plane over the image. A whole-image sum
        is weighted by the projection Jacobian -- a plane at depth ``z`` maps to detector
        area ``m_k^2`` times its own -- so its centroid is legitimately pulled toward the
        source by ``~2 Var(z)/z_c``, about 1 mm here. That is projection geometry, not a
        binning error, and a test that ignored it would be measuring the wrong quantity.
        Along a single ray through the centre the chord distribution is symmetric about
        ``z_c`` and no Jacobian enters.
        """
        _, bins, z_center, planes = self._profile(offset)
        h, w = planes.shape[1:]
        column = planes[:, h // 2, w // 2]
        assert column.sum() > 0, "the central ray must actually cross the sphere"
        centroid = float((column * bins.z_centers_mm).sum() / column.sum())
        assert abs(centroid - z_center) < 0.01 * self.RADIUS, (
            f"depth centroid {centroid:.2f} mm vs true centre {z_center:.2f} mm"
        )


class TestV18PerPlaneMagnification:
    """V18: an object in plane k images at the magnification that plane records.

    Acceptance: < 0.5%.

    Measured from the *centroid* of the object's projection rather than its edges. A
    centroid is a first moment of a smooth mass distribution, so it is accurate well below
    the pixel pitch; an edge measurement would be quantised at the pitch and could not
    resolve 0.5% on any detector this test can afford to render.
    """

    RADIUS = 20.0
    LATERAL_MM = 40.0
    """Kept small enough that the magnified sphere stays clear of the panel edge.

    At 60 mm the near planes (m ~ 2.13) project the disc past the 150 mm half-width, and
    the clipped tail drags the centroid inward by about 2% -- which reads exactly like a
    magnification error while being nothing of the sort. The containment assertion below
    makes that failure mode explicit rather than mysterious.
    """

    @pytest.mark.parametrize("depth_offset", [-80.0, 0.0, 80.0])
    def test_lateral_position_scales_as_sid_over_z(self, depth_offset: float) -> None:
        scene = _sphere_scene(radius=self.RADIUS, pixels=(129, 129))
        axis = _central_axis(scene)

        # An in-plane direction: any unit vector orthogonal to the central axis.
        lateral = np.array([1.0, 0.0, 0.0])
        lateral = lateral - axis * float(lateral @ axis)
        lateral /= np.linalg.norm(lateral)

        scene.renderable_meshes[0].transform.translation = (
            axis * depth_offset + lateral * self.LATERAL_MM
        )
        config = MPIConfig(n_planes=24, bin_anchor="fixed", bin_range_mm=(880.0, 1120.0))
        result = _render_mpi(scene, config)
        bins = result.mpi.bins

        node = scene.renderable_meshes[0]
        z_center = float((node.center_world - bins.source_world) @ bins.axis_world)
        k = int(np.searchsorted(bins.z_edges_mm, z_center) - 1)

        # Mass centroid of that plane, in detector millimetres from the panel centre.
        # The pitch must come from *this* render: reading it from a differently-sized
        # probe scales every position and the failure looks like a magnification bug.
        plane = result.planes[k]
        w = plane.shape[1]
        pitch_u = result.sidecar["geometry"]["pitch_mm"][0]
        u = (np.arange(w) - 0.5 * (w - 1)) * pitch_u
        weights = plane.sum(axis=0)
        assert weights.sum() > 0, f"plane {k} is empty; the sphere is not where it should be"
        assert weights[0] == 0 and weights[-1] == 0, (
            "the projection reaches the panel edge, so the centroid is measured on a "
            "clipped disc; enlarge the detector or reduce LATERAL_MM"
        )
        measured_u = float((weights * u).sum() / weights.sum())

        # V18 as stated: whatever a plane holds images at *that plane's* magnification.
        # Predicting from the sphere's own centre instead would be a different claim, and
        # wrong whenever the object spans more than one plane -- the plane only contains
        # the slice of it between that plane's boundaries.
        expected_u = self.LATERAL_MM * bins.magnification[k]

        # Compared in magnitude: the detector's local u axis need not point along world
        # +x, and its orientation is not what this test is about.
        rel = abs(abs(measured_u) - abs(expected_u)) / abs(expected_u)
        assert rel < 5e-3, (
            f"plane {k}: centroid at |{measured_u:.3f}| mm, m_k = "
            f"{bins.magnification[k]:.4f} predicts |{expected_u:.3f}| mm ({rel:.3%})"
        )


class TestV22CarrierModes:
    """V22: in ``mono_consistent`` the delivered image is exactly the plane sum."""

    def test_mono_consistent_condition_equals_the_plane_sum(self) -> None:
        """Carrier and condition are the same image, so reconstruction is exact."""
        result = _render_mpi(
            _sphere_scene(), MPIConfig(n_planes=16, carrier_mode="mono_consistent")
        )
        np.testing.assert_array_equal(result.mpi.condition, result.planes.sum(axis=0))
        assert result.mpi.sum_residual()["max_rel"] < MESH_SUM_TOL

    def test_poly_split_condition_is_the_polychromatic_render(self) -> None:
        """And is *not* the carrier -- that difference is beam hardening, not a bug."""
        result = _render_mpi(_sphere_scene(), MPIConfig(n_planes=16, carrier_mode="poly_split"))
        np.testing.assert_array_equal(result.mpi.condition, result.intensity)
        assert not np.allclose(result.mpi.condition, result.carrier)

    def test_the_two_modes_share_their_planes(self) -> None:
        """Carrier mode selects the paired image; it must not alter the decomposition."""
        mono = _render_mpi(_sphere_scene(), MPIConfig(n_planes=8, carrier_mode="mono_consistent"))
        poly = _render_mpi(_sphere_scene(), MPIConfig(n_planes=8, carrier_mode="poly_split"))
        np.testing.assert_array_equal(mono.planes, poly.planes)

    def test_an_explicit_effective_energy_is_honoured_and_recorded(self) -> None:
        """E_eff drives the collapse, so a silent default would be unreproducible."""
        result = _render_mpi(_sphere_scene(), MPIConfig(n_planes=8, e_eff_kev=70.0))
        assert result.mpi.e_eff_kev == pytest.approx(70.0)
        assert result.mpi.e_eff_source == "explicit"
        assert result.sidecar["mpi"]["e_eff_kev"] == pytest.approx(70.0)

    def test_the_default_effective_energy_is_the_spectrum_mean(self) -> None:
        """The documented default, checked against the beam-quality figure itself."""
        result = _render_mpi(_sphere_scene(), MPIConfig(n_planes=8))
        assert result.mpi.e_eff_source == "spectrum_mean_energy"
        assert result.mpi.e_eff_kev == pytest.approx(
            result.sidecar["beam_quality"]["mean_energy_kev"]
        )


class TestScatterNeverReachesAPlane:
    """A scattered photon has no depth of origin, so it cannot belong to a plane.

    Stated as a test rather than left to review because it is the property most likely to
    be broken by a well-meaning later change that "adds realism to the planes".
    """

    def test_planes_are_unchanged_by_the_detector_and_scatter_chain(self) -> None:
        from xraysim.detector.scatter import KernelSuperpositionScatter

        clean = _render_mpi(_sphere_scene(), MPIConfig(n_planes=8))
        dirty = _render_mpi(
            _sphere_scene(),
            MPIConfig(n_planes=8),
            apply_noise=True,
            apply_mtf=True,
            apply_postproc=True,
            scatter_model=KernelSuperpositionScatter(),
        )
        np.testing.assert_array_equal(clean.planes, dirty.planes)
        np.testing.assert_array_equal(clean.carrier, dirty.carrier)
        # The condition image, by contrast, must have moved: otherwise the test proves
        # only that the settings did nothing.
        assert not np.allclose(clean.mpi.condition, dirty.mpi.condition)
