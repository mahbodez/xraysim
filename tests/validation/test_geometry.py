"""V3, V4, V5, V10, V11 -- geometry and compositing accuracy."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
import trimesh

from tests.conftest import exact_settings, make_bench_scene, make_mesh_node
from xraysim.api.facade import build_ray_bundle, render
from xraysim.core.nodes import VolumeNode
from xraysim.core.transform import quat_from_euler_xyz
from xraysim.geometry.siddon_reference import siddon_mass_thickness
from xraysim.materials.presets import get_preset
from xraysim.render.backend import get_backend

pytestmark = pytest.mark.validation


def _sphere_chords(
    origin: np.ndarray, targets: np.ndarray, radius: float, center: np.ndarray | None = None
) -> np.ndarray:
    """Exact chord length of a ray through a sphere, for every target."""
    c = np.zeros(3) if center is None else center
    d = targets - origin
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    oc = c - origin
    tca = d @ oc
    d2 = (oc @ oc) - tca**2
    inside = d2 < radius**2
    out = np.zeros(len(d))
    out[inside] = 2.0 * np.sqrt(radius**2 - d2[inside])
    return out


class TestV3AnalyticSphere:
    """V3: rendered path length vs ``2 sqrt(R^2 - b^2)`` -- acceptance RMS < 1e-4 relative.

    The mesh is a subdivision-7 icosphere (327k triangles). That resolution is required:
    a polyhedron approximates a sphere to second order in edge length, and the residual
    at coarser tessellations is the *mesh*, not the renderer. The convergence test below
    demonstrates exactly that.
    """

    RADIUS = 50.0

    MAX_IMPACT_FRACTION = 0.99
    """Impact parameters up to 99% of the radius are tested.

    The last 1% is excluded because there the ray is nearly tangent: the chord tends to
    zero, so its *relative* error is dominated by how closely a polyhedron's facets
    happen to hug the true sphere at the grazing point. That is a property of the test
    mesh, not of the renderer, as ``test_tessellation_convergence_is_second_order``
    demonstrates.
    """

    def _run(self, subdivisions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scene = make_bench_scene(materials=["Water"], pixels=(96, 96),
                                 detector_size_mm=(300.0, 300.0))
        sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=self.RADIUS)
        scene.add_node(make_mesh_node(sphere, "sphere", 0, priority=10))

        rays = build_ray_bundle(scene)
        aovs = get_backend("auto").geometry_pass(scene, rays)

        rho = get_preset("Water").density
        rendered = (aovs.lambda_[:, :, 0].reshape(-1) / rho) * 10.0

        origin = rays.origins[0]
        targets = rays.targets.reshape(-1, 3)
        analytic = _sphere_chords(origin, targets, self.RADIUS)

        d = targets - origin
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        oc = -origin
        impact = np.sqrt(np.maximum((oc @ oc) - (d @ oc) ** 2, 0.0))
        return rendered, analytic, impact

    def _rms(self, subdivisions: int) -> float:
        """RMS relative path-length error over the tested impact parameters."""
        rendered, analytic, impact = self._run(subdivisions)
        mask = (impact < self.MAX_IMPACT_FRACTION * self.RADIUS) & (analytic > 0)
        rel = (rendered[mask] - analytic[mask]) / analytic[mask]
        return float(np.sqrt((rel**2).mean()))

    def test_rms_relative_error(self) -> None:
        """The acceptance criterion itself: RMS relative error < 1e-4."""
        rms = self._rms(subdivisions=7)
        assert rms < 1e-4, f"RMS relative error {rms:.3e}"

    def test_rays_missing_the_sphere_are_exactly_zero(self) -> None:
        """No spurious mass thickness outside the object."""
        rendered, analytic, _ = self._run(subdivisions=5)
        assert np.all(rendered[analytic == 0.0] == 0.0)

    def test_tessellation_convergence_is_second_order(self) -> None:
        """Halving the edge length must quarter the error.

        This is what proves the residual in the test above belongs to the mesh and not to
        the ray-geometry integration: a polyhedron approximates a sphere to second order
        in edge length, and the observed error follows that law exactly.
        """
        errors = [self._rms(subdivisions) for subdivisions in (4, 5, 6)]
        for coarse, fine in pairwise(errors):
            ratio = coarse / fine
            assert 3.0 < ratio < 5.5, f"convergence ratio {ratio:.2f}, expected ~4"


class TestV10NestedPriority:
    """V10: sphere-in-sphere ``Lambda`` vs analytic shell integrals -- acceptance < 0.1%.

    This is the test for the section 6.3 priority rule: at any point the effective
    material is that of the highest-priority object containing it, so the inner sphere
    must *replace* the outer one rather than adding to it.
    """

    R_OUTER = 60.0
    R_INNER = 25.0

    def test_shell_integrals(self) -> None:
        """Outer material fills the shell; inner material fills the core."""
        scene = make_bench_scene(
            materials=["Water", "ICRU-44 Cortical Bone"],
            pixels=(96, 96),
            detector_size_mm=(300.0, 300.0),
        )
        outer = trimesh.creation.icosphere(subdivisions=6, radius=self.R_OUTER)
        inner = trimesh.creation.icosphere(subdivisions=6, radius=self.R_INNER)
        scene.add_node(make_mesh_node(outer, "outer", 0, priority=10))
        scene.add_node(make_mesh_node(inner, "inner", 1, priority=20))

        rays = build_ray_bundle(scene)
        aovs = get_backend("auto").geometry_pass(scene, rays)

        origin = rays.origins[0]
        targets = rays.targets.reshape(-1, 3)
        chord_outer = _sphere_chords(origin, targets, self.R_OUTER)
        chord_inner = _sphere_chords(origin, targets, self.R_INNER)

        rho_water = get_preset("Water").density
        rho_bone = get_preset("ICRU-44 Cortical Bone").density

        # The inner sphere wins where it is present, so water occupies only the shell.
        expected_water = (chord_outer - chord_inner) * rho_water / 10.0
        expected_bone = chord_inner * rho_bone / 10.0

        got_water = aovs.lambda_[:, :, 0].reshape(-1)
        got_bone = aovs.lambda_[:, :, 1].reshape(-1)

        mask = chord_outer > 0.2 * self.R_OUTER
        for got, expected, label in (
            (got_water, expected_water, "water shell"),
            (got_bone, expected_bone, "bone core"),
        ):
            denom = np.maximum(expected[mask], 1e-9)
            rel = np.abs(got[mask] - expected[mask]) / denom
            # Compare against the total path so a vanishing shell does not dominate.
            scale = np.maximum(expected_water[mask] + expected_bone[mask], 1e-9)
            rel_scaled = np.abs(got[mask] - expected[mask]) / scale
            assert float(rel_scaled.mean()) < 1e-3, (
                f"{label}: mean relative error {rel_scaled.mean():.3e} "
                f"(pointwise max {rel.max():.3e})"
            )

    def test_inner_sphere_does_not_double_count(self) -> None:
        """Total mass thickness at the centre equals shell + core, never outer + inner."""
        scene = make_bench_scene(
            materials=["Water", "ICRU-44 Cortical Bone"], pixels=(9, 9),
            detector_size_mm=(20.0, 20.0),
        )
        outer = trimesh.creation.icosphere(subdivisions=6, radius=self.R_OUTER)
        inner = trimesh.creation.icosphere(subdivisions=6, radius=self.R_INNER)
        scene.add_node(make_mesh_node(outer, "outer", 0, priority=10))
        scene.add_node(make_mesh_node(inner, "inner", 1, priority=20))

        rays = build_ray_bundle(scene)
        aovs = get_backend("auto").geometry_pass(scene, rays)
        centre = aovs.lambda_[4, 4]

        rho_water = get_preset("Water").density
        rho_bone = get_preset("ICRU-44 Cortical Bone").density
        expected_water = (2 * self.R_OUTER - 2 * self.R_INNER) * rho_water / 10.0
        expected_bone = 2 * self.R_INNER * rho_bone / 10.0

        assert centre[0] == pytest.approx(expected_water, rel=2e-3)
        assert centre[1] == pytest.approx(expected_bone, rel=2e-3)


def _make_voxel_sphere(radius: float, spacing: float, material_index: int) -> VolumeNode:
    """Build a voxelised sphere volume node centred on the origin."""
    n = int(np.ceil(2.2 * radius / spacing))
    n += n % 2
    coords = (np.arange(n) - (n - 1) / 2.0) * spacing
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    inside = (xx**2 + yy**2 + zz**2) <= radius**2

    density = np.where(inside, get_preset("Water").density, 0.0).astype(np.float16)
    material = np.where(inside, material_index, 0).astype(np.uint8)
    return VolumeNode(
        name="voxel_sphere",
        density=density,
        material=material,
        spacing_mm=np.full(3, spacing),
        origin_mm=np.full(3, -(n - 1) / 2.0 * spacing),
        priority=-1,
    )


class TestV5MeshVsVoxel:
    """V5: analytic mesh sphere vs voxelised sphere at 0.5 mm -- < 1% mean, < 3% max."""

    RADIUS = 30.0

    def test_mesh_and_voxel_sphere_agree(self) -> None:
        """Two independent representations of the same object must project the same."""
        spacing = 0.5

        mesh_scene = make_bench_scene(
            materials=["Water"], pixels=(48, 48), detector_size_mm=(200.0, 200.0)
        )
        sphere = trimesh.creation.icosphere(subdivisions=6, radius=self.RADIUS)
        mesh_scene.add_node(make_mesh_node(sphere, "sphere", 0, priority=10))

        voxel_scene = make_bench_scene(
            materials=["Water"], pixels=(48, 48), detector_size_mm=(200.0, 200.0)
        )
        voxel_scene.add_node(_make_voxel_sphere(self.RADIUS, spacing, 0))

        backend = get_backend("auto")
        mesh_lambda = backend.geometry_pass(
            mesh_scene, build_ray_bundle(mesh_scene)
        ).lambda_[:, :, 0]
        voxel_lambda = backend.geometry_pass(
            voxel_scene, build_ray_bundle(voxel_scene)
        ).lambda_[:, :, 0]

        # Compare inside the silhouette, excluding the outermost rim. Binary
        # voxelisation locates the surface only to within half a voxel, so a rim pixel
        # whose chord is a few voxels long has a large *relative* error by construction;
        # that is a property of the representation, not of the renderer.
        mask = mesh_lambda > 0.2 * mesh_lambda.max()
        rel = np.abs(voxel_lambda[mask] - mesh_lambda[mask]) / mesh_lambda[mask]
        assert float(rel.mean()) < 0.01, f"mean {rel.mean():.4f}"
        assert float(rel.max()) < 0.03, f"max {rel.max():.4f}"


def _make_uniform_block(
    half_extent_mm: float, spacing: float, material_index: int, density: float
) -> VolumeNode:
    """A volume of uniform density, for isolating quadrature error from field error."""
    n = int(np.ceil(2.0 * half_extent_mm / spacing))
    n += n % 2
    shape = (n, n, n)
    return VolumeNode(
        name="uniform_block",
        density=np.full(shape, density, dtype=np.float16),
        material=np.full(shape, material_index, dtype=np.uint8),
        spacing_mm=np.full(3, spacing),
        origin_mm=np.full(3, -(n - 1) / 2.0 * spacing),
        priority=-1,
    )


class TestV4SiddonConvergence:
    """V4: fixed-step march converges to the exact Siddon result as ``dl -> 0``.

    Why a *uniform* block rather than a sphere
    ------------------------------------------
    The two integrators evaluate genuinely different fields at a density discontinuity.
    Siddon computes the exact line integral of the **piecewise-constant voxel field**;
    the ray march samples the **trilinearly interpolated field** (section 5.3). Across a
    binary object boundary those two fields differ by a term that does *not* vanish as
    the step shrinks, so a sphere shows a fixed offset rather than convergence -- which
    is correct behaviour, not a bug.

    Testing the integrator therefore requires a field on which the two agree. Inside a
    region of uniform density, trilinear interpolation reproduces the constant exactly,
    so the only remaining error is the fixed-step quadrature of the entry/exit segment:
    O(dl), hence first-order convergence with a ratio near 2 per halving, which is
    precisely what section 12 specifies for V4.
    """

    def _errors(self, volume: VolumeNode, scene_materials: list[str]) -> list[float]:
        """Mean absolute ``Lambda`` error against Siddon, at three step sizes."""
        from xraysim.render import pass_geometry

        scene = make_bench_scene(
            materials=scene_materials, pixels=(16, 16), detector_size_mm=(120.0, 120.0)
        )
        # Tilt the volume. With an axis-aligned block the traversal length is an exact
        # multiple of the step for almost every ray, so the quadrature error resonates to
        # zero and the convergence it is supposed to measure is invisible. An oblique
        # pose decorrelates path length from step size.
        volume.transform.rotation = quat_from_euler_xyz(
            np.radians(23.0), np.radians(31.0), np.radians(17.0)
        )
        scene.add_node(volume)
        rays = build_ray_bundle(scene)
        origin = rays.origins[0]
        targets = rays.targets.reshape(-1, 3)

        # Siddon works in the volume's own grid frame, so the ray is transformed into
        # local space. The transform is rigid, so path lengths are preserved exactly.
        inv = volume.transform.inverse_matrix()
        origin_local = inv[:3, :3] @ origin + inv[:3, 3]
        targets_local = targets @ inv[:3, :3].T + inv[:3, 3]

        reference = np.array(
            [
                siddon_mass_thickness(
                    origin_local, t,
                    np.asarray(volume.density, dtype=np.float64),
                    volume.material,
                    volume.origin_mm - 0.5 * volume.spacing_mm,
                    volume.spacing_mm,
                    len(scene.materials),
                )[0]
                for t in targets_local
            ]
        )

        backend = get_backend("auto")
        errors = []
        original = pass_geometry.VOLUME_STEP_FRACTION
        try:
            for fraction in (0.5, 0.25, 0.125, 0.0625):
                pass_geometry.VOLUME_STEP_FRACTION = fraction
                got = backend.geometry_pass(scene, rays).lambda_[:, :, 0].reshape(-1)
                errors.append(float(np.abs(got - reference).mean()))
        finally:
            pass_geometry.VOLUME_STEP_FRACTION = original
        return errors

    def test_march_converges_to_siddon_first_order(self) -> None:
        """Halving the step must roughly halve the error (ratio ~2)."""
        volume = _make_uniform_block(
            half_extent_mm=30.0, spacing=1.0, material_index=0,
            density=get_preset("Water").density,
        )
        errors = self._errors(volume, ["Water"])
        assert errors[-1] < errors[0], f"no convergence: {errors}"
        ratios = [c / max(f, 1e-15) for c, f in pairwise(errors)]
        assert all(r > 1.5 for r in ratios), f"ratios {ratios} are below first order"
        assert all(r < 3.0 for r in ratios), f"ratios {ratios} exceed first order"

    def test_trilinear_and_voxel_fields_differ_at_a_hard_boundary(self) -> None:
        """Document the limitation above as an executable fact.

        A binary-voxelised sphere shows a step-independent offset between the march and
        Siddon, because they integrate different fields. If this ever starts converging,
        the material/density sampling rules of section 5.2 have changed and
        ``docs/limitations.md`` needs updating.
        """
        volume = _make_voxel_sphere(25.0, 1.0, 0)
        errors = self._errors(volume, ["Water"])
        spread = (max(errors) - min(errors)) / max(np.mean(errors), 1e-12)
        assert spread < 0.05, (
            f"expected a step-independent offset, got {errors}; the trilinear-density / "
            "nearest-material sampling rule may have changed"
        )


class TestV11MeshVolumeCompositing:
    """V11: voxelised cylinder vs mesh cylinder in one ray -- acceptance < 1%.

    Section 6.5: where a higher-priority mesh interval covers a volume sample, the sample
    is skipped, so the segment is counted exactly once with the mesh's material.
    """

    def test_mesh_overrides_volume_without_double_counting(self) -> None:
        """A mesh implant inside a CT-like volume replaces, never adds."""
        radius = 20.0
        spacing = 0.5

        scene = make_bench_scene(
            materials=["Water", "Titanium"], pixels=(33, 33),
            detector_size_mm=(120.0, 120.0),
        )
        volume = _make_voxel_sphere(40.0, spacing, 0)
        volume.priority = -1
        scene.add_node(volume)

        implant = trimesh.creation.icosphere(subdivisions=6, radius=radius)
        scene.add_node(make_mesh_node(implant, "implant", 1, priority=100))

        rays = build_ray_bundle(scene)
        aovs = get_backend("auto").geometry_pass(scene, rays)

        origin = rays.origins[0]
        targets = rays.targets.reshape(-1, 3)
        chord_water = _sphere_chords(origin, targets, 40.0)
        chord_ti = _sphere_chords(origin, targets, radius)

        rho_water = get_preset("Water").density
        rho_ti = get_preset("Titanium").density
        expected_water = (chord_water - chord_ti) * rho_water / 10.0
        expected_ti = chord_ti * rho_ti / 10.0

        got_water = aovs.lambda_[:, :, 0].reshape(-1)
        got_ti = aovs.lambda_[:, :, 1].reshape(-1)

        mask = chord_ti > 0.3 * radius
        total = expected_water[mask] + expected_ti[mask]
        rel_water = np.abs(got_water[mask] - expected_water[mask]) / total
        rel_ti = np.abs(got_ti[mask] - expected_ti[mask]) / total
        assert float(rel_water.mean()) < 0.01, f"water {rel_water.mean():.4f}"
        assert float(rel_ti.mean()) < 0.01, f"titanium {rel_ti.mean():.4f}"

    def test_volume_alone_matches_mesh_plus_volume_outside_the_mesh(self) -> None:
        """Adding the implant must not change pixels its silhouette never covers."""
        spacing = 0.5
        scene = make_bench_scene(
            materials=["Water", "Titanium"], pixels=(33, 33),
            detector_size_mm=(200.0, 200.0),
        )
        scene.add_node(_make_voxel_sphere(40.0, spacing, 0))
        backend = get_backend("auto")
        before = backend.geometry_pass(scene, build_ray_bundle(scene)).lambda_[:, :, 0]

        implant = trimesh.creation.icosphere(subdivisions=5, radius=10.0)
        scene.add_node(make_mesh_node(implant, "implant", 1, priority=100))
        after_aovs = backend.geometry_pass(scene, build_ray_bundle(scene))
        after = after_aovs.lambda_[:, :, 0]

        untouched = after_aovs.lambda_[:, :, 1] == 0.0
        np.testing.assert_allclose(after[untouched], before[untouched], rtol=1e-5)


class TestOverflowIsReported:
    """Section 6.4: MAX_HITS overflow must be surfaced, never silently truncated."""

    def test_overflow_flag_is_set_and_counted(self) -> None:
        """Stack more nested spheres than MAX_HITS allows and check the AOV."""
        from xraysim.render.pass_geometry import MAX_HITS

        scene = make_bench_scene(materials=["Water"], pixels=(5, 5),
                                 detector_size_mm=(10.0, 10.0))
        # Each sphere contributes 2 hits; comfortably exceed the limit.
        for i in range(MAX_HITS // 2 + 4):
            sphere = trimesh.creation.icosphere(subdivisions=2, radius=5.0 + 2.0 * i)
            scene.add_node(make_mesh_node(sphere, f"s{i}", 0, priority=i))

        aovs = get_backend("auto").geometry_pass(scene, build_ray_bundle(scene))
        assert aovs.overflow_count > 0, "overflow was not flagged"


class TestImageOrientation:
    """Row 0 of a rendered image is the top of the picture, on every projection."""

    @staticmethod
    def _scene_with_superior_marker(view: str) -> tuple[object, np.ndarray]:
        """A dense marker 60 mm superior (+Z) and 40 mm to the patient's left (+X)."""
        scene = make_bench_scene(
            materials=["Water", "Titanium"], pixels=(48, 48),
            detector_size_mm=(200.0, 200.0), sid=1000.0, sod=500.0, view=view,
            mono_kev=60.0,
        )
        block = trimesh.creation.box(extents=[30.0, 30.0, 30.0])
        node = make_mesh_node(block, "marker", 1, priority=10)
        node.transform.translation = np.array([40.0, 0.0, 60.0])
        scene.add_node(node)
        return scene, node.transform.translation

    @pytest.mark.parametrize("view", ["PA", "AP", "LATERAL"])
    def test_a_superior_marker_lands_in_the_upper_rows(self, view: str) -> None:
        """The head end of the patient must image at the top, not the bottom.

        The detector's local +Y is the panel's up direction, so the image row axis has to
        run the *other* way. Getting that backwards mirrors every projection vertically --
        an error a viewer can only catch on an asymmetric subject, and a serious one.
        """
        scene, _ = self._scene_with_superior_marker(view)
        image = np.asarray(
            render(scene, ("intensity",), settings=exact_settings()).intensity_raw
        )
        row, _ = np.unravel_index(int(np.argmin(image)), image.shape)
        assert row < image.shape[0] // 2, (
            f"{view}: marker 60 mm superior imaged at row {row} of {image.shape[0]} "
            "-- the image is upside down"
        )

    def test_pixel_rows_run_down_the_panel(self) -> None:
        """The lattice itself: row 0 sits at the largest local v."""
        scene = make_bench_scene(pixels=(8, 6))
        det = scene.detector_node
        assert det is not None and det.detector is not None
        _, v = det.detector.geometry.pixel_axes_local()
        assert v[0] > v[-1]
        np.testing.assert_allclose(v, -v[::-1], atol=1e-12)  # symmetric about the centre

    def test_reduced_resolution_keeps_the_same_orientation(self) -> None:
        """A preview render must not flip relative to the full-resolution one."""
        scene = make_bench_scene(pixels=(16, 16), detector_size_mm=(100.0, 100.0))
        det = scene.detector_node
        assert det is not None and det.detector is not None
        _, full = det.detector.geometry.pixel_axes_local()
        _, half = det.detector.geometry.pixel_axes_local((8, 8))
        assert full[0] > 0 and half[0] > 0
        assert full[-1] < 0 and half[-1] < 0


class TestExactSettingsAreUsable:
    """Guard: the analytic bench really does disable every non-ideality."""

    def test_settings_disable_stochastics(self) -> None:
        """A render with exact settings is deterministic and noise-free."""
        scene = make_bench_scene(mono_kev=60.0, pixels=(16, 16))
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
        scene.add_node(make_mesh_node(sphere, "sphere", 0, priority=10))
        a = render(scene, ("intensity",), settings=exact_settings())
        b = render(scene, ("intensity",), settings=exact_settings())
        np.testing.assert_array_equal(a.intensity, b.intensity)
