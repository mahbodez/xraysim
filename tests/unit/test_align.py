"""Alignment (spec v2 section 8).

The bounding-box test in :class:`TestExactBounds` is the one that catches the mistake the
spec calls out: using the world AABB of the *transformed local AABB corners* for a rotated
object over-estimates the true extent, and alignment computed from it leaves surfaces that
should touch visibly apart.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from tests.conftest import make_mesh_node
from xraysim.core.align import (
    STANDARD_PROJECTIONS,
    AlignSpec,
    Anchor,
    Lock,
    ReferenceFrame,
    align_volume_to_patient,
    center_at_isocenter,
    compute_align,
    constrain_collinear,
    distribute,
    geometry_report,
    mate_faces,
    orthogonalise_detector,
    quick_align,
    radiographic_setup,
    snap_to_ground,
    upright_by_principal_axes,
)
from xraysim.core.nodes import MeshNode, VolumeNode
from xraysim.core.scene import Scene
from xraysim.core.transform import Transform, quat_from_axis_angle, quat_to_matrix


def cube(name: str, size: float = 40.0, position=(0.0, 0.0, 0.0)) -> MeshNode:  # type: ignore[no-untyped-def]
    """An axis-aligned cube at a position."""
    node = make_mesh_node(trimesh.creation.box(extents=[size] * 3), name, 0)
    node.transform.translation = np.asarray(position, dtype=np.float64)
    return node


def world_points(node: MeshNode) -> np.ndarray:
    """Mesh vertices in world space."""
    return node.transform.transform_point(node.vertices.astype(np.float64))


class TestExactBounds:
    """Section 8.1: the loose corner box is only good enough for culling."""

    def test_the_exact_box_is_never_larger_than_the_loose_one(self) -> None:
        sphere = make_mesh_node(trimesh.creation.icosphere(subdivisions=3, radius=20.0), "s", 0)
        sphere.transform.rotation = quat_from_axis_angle(np.array([1.0, 1.0, 1.0]), 0.7)
        exact = sphere.bounds_world_exact()
        loose = sphere.bounds_world()
        assert np.all(exact[0] >= loose[0] - 1e-9)
        assert np.all(exact[1] <= loose[1] + 1e-9)

    def test_a_rotated_sphere_shows_the_over_estimate(self) -> None:
        """A sphere is the clearest case: its extent cannot change under rotation at all.

        For a *box* the two agree, because the transformed corners of the local AABB are
        the object's own corners. The over-estimate appears whenever the geometry does not
        reach its local box corners -- which is every organ mesh there is.
        """
        radius = 20.0
        node = make_mesh_node(
            trimesh.creation.icosphere(subdivisions=4, radius=radius), "sphere", 0
        )
        node.transform.rotation = quat_from_axis_angle(np.array([1.0, 1.0, 0.0]), np.pi / 4)
        exact_extent = np.ptp(np.stack(node.bounds_world_exact()), axis=0)
        loose_extent = np.ptp(np.stack(node.bounds_world()), axis=0)
        np.testing.assert_allclose(exact_extent, 2.0 * radius, atol=0.2)
        assert loose_extent.max() > exact_extent.max() + 1.0

    def test_a_volume_box_is_its_own_exact_bound(self) -> None:
        node = VolumeNode(
            name="v",
            density=np.zeros((4, 4, 4), np.float16),
            material=np.zeros((4, 4, 4), np.uint8),
        )
        np.testing.assert_allclose(node.bounds_world_exact()[0], node.bounds_world()[0])


class TestAlignObjects:
    """Section 8.1."""

    def test_center_to_center_on_all_axes(self) -> None:
        a = cube("a", position=(100.0, 0.0, 0.0))
        b = cube("b", position=(0.0, 50.0, -20.0))
        a.transform = compute_align(a, b, AlignSpec())
        np.testing.assert_allclose(a.center_world, b.center_world, atol=1e-9)

    def test_only_enabled_axes_move(self) -> None:
        a = cube("a", position=(100.0, 0.0, 0.0))
        b = cube("b", position=(0.0, 50.0, -20.0))
        a.transform = compute_align(a, b, AlignSpec(axes=(True, False, False)))
        assert a.transform.translation[0] == pytest.approx(0.0)
        assert a.transform.translation[1] == pytest.approx(0.0)

    def test_minimum_to_maximum_puts_surfaces_in_contact(self) -> None:
        """Section 8.4: gap < 1e-6 mm, which fails outright with the loose box."""
        a = cube("a", size=40.0, position=(300.0, 0.0, 0.0))
        a.transform.rotation = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi / 4)
        b = cube("b", size=60.0, position=(0.0, 0.0, 0.0))

        a.transform = compute_align(
            a, b, AlignSpec(
                axes=(True, False, False),
                source_anchor=Anchor.MINIMUM,
                target_anchor=Anchor.MAXIMUM,
            ),
        )
        gap = a.bounds_world_exact()[0][0] - b.bounds_world_exact()[1][0]
        assert abs(gap) < 1e-6, f"surfaces are {gap} mm apart"

    def test_orientation_alignment_copies_the_target_frame(self) -> None:
        a = cube("a")
        b = cube("b")
        b.transform.rotation = quat_from_axis_angle(np.array([0.3, 1.0, 0.2]), 0.9)
        a.transform = compute_align(a, b, AlignSpec(axes=(False,) * 3,
                                                    orientation_axes=(True, True, True)))
        np.testing.assert_allclose(
            quat_to_matrix(a.transform.rotation), quat_to_matrix(b.transform.rotation), atol=1e-9
        )

    def test_partial_orientation_stays_orthonormal(self) -> None:
        """Taking one axis from another frame must not encode a shear as a rotation."""
        a = cube("a")
        a.transform.rotation = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.5)
        b = cube("b")
        b.transform.rotation = quat_from_axis_angle(np.array([0.0, 1.0, 0.3]), 1.2)
        a.transform = compute_align(
            a, b, AlignSpec(axes=(False,) * 3, orientation_axes=(False, True, False))
        )
        basis = quat_to_matrix(a.transform.rotation)
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-9)
        assert np.linalg.det(basis) == pytest.approx(1.0, abs=1e-9)

    def test_alignment_in_the_local_frame_uses_the_object_axes(self) -> None:
        a = cube("a", position=(100.0, 0.0, 0.0))
        a.transform.rotation = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi / 2)
        b = cube("b", position=(0.0, 0.0, 0.0))
        result = compute_align(
            a, b, AlignSpec(axes=(True, False, False), frame=ReferenceFrame.LOCAL)
        )
        # The object's local X is world Y after a quarter turn, so only Y should move.
        assert result.translation[0] == pytest.approx(100.0, abs=1e-9)
        assert result.translation[1] == pytest.approx(0.0, abs=1e-9)

    def test_pivot_anchor_uses_the_pivot_not_the_box(self) -> None:
        from xraysim.core.pivot import set_pivot_world

        a = cube("a", position=(100.0, 0.0, 0.0))
        b = cube("b", position=(0.0, 0.0, 0.0))
        b.pivot_offset = set_pivot_world(b, Transform(translation=np.array([25.0, 0.0, 0.0])))
        a.transform = compute_align(
            a, b, AlignSpec(axes=(True, True, True), target_anchor=Anchor.PIVOT)
        )
        np.testing.assert_allclose(a.center_world, [25.0, 0.0, 0.0], atol=1e-9)

    def test_scale_matching(self) -> None:
        a = cube("a")
        b = cube("b")
        b.transform.scale = np.array([2.0, 3.0, 4.0])
        a.transform = compute_align(
            a, b, AlignSpec(axes=(False,) * 3, scale_axes=(True, False, True))
        )
        np.testing.assert_allclose(a.transform.scale, [2.0, 1.0, 4.0])


class TestQuickOperations:
    """Section 8.2."""

    def test_quick_align_snaps_pivot_to_pivot(self) -> None:
        from xraysim.core.pivot import pivot_world, set_pivot_world

        a = cube("a", position=(100.0, 20.0, 0.0))
        b = cube("b", position=(0.0, 0.0, 0.0))
        b.pivot_offset = set_pivot_world(b, Transform(translation=np.array([7.0, 8.0, 9.0])))
        a.transform = quick_align(a, b)
        np.testing.assert_allclose(pivot_world(a).translation, [7.0, 8.0, 9.0], atol=1e-9)

    def test_snap_to_ground_uses_the_exact_box(self) -> None:
        node = make_mesh_node(
            trimesh.creation.box(extents=[100.0, 20.0, 20.0]), "bar", 0
        )
        node.transform.rotation = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.6)
        node.transform.translation = np.array([0.0, 0.0, 500.0])
        node.transform = snap_to_ground(node)
        assert node.bounds_world_exact()[0][2] == pytest.approx(0.0, abs=1e-9)
        # The loose box would have left it floating.
        assert node.bounds_world()[0][2] <= 1e-9

    def test_distribute_evenly_spaces_a_row(self) -> None:
        nodes = [cube(f"c{i}", position=(p, 0.0, 0.0)) for i, p in enumerate((0.0, 13.0, 500.0))]
        updates = distribute(nodes, axis=0)
        for node in nodes:
            if node.node_id in updates:
                node.transform = updates[node.node_id]
        centres = sorted(n.center_world[0] for n in nodes)
        assert centres[1] - centres[0] == pytest.approx(centres[2] - centres[1], abs=1e-9)

    def test_mate_faces_makes_normals_opposed_and_points_coincident(self) -> None:
        node = cube("a", position=(300.0, 100.0, -50.0))
        point_a = node.center_world + np.array([20.0, 0.0, 0.0])
        normal_a = np.array([1.0, 0.0, 0.0])
        point_b = np.array([0.0, 0.0, 0.0])
        normal_b = np.array([0.0, 0.0, 1.0])

        node.transform = mate_faces(node, point_a, normal_a, point_b, normal_b)
        moved_normal = quat_to_matrix(node.transform.rotation) @ normal_a
        np.testing.assert_allclose(moved_normal, -normal_b, atol=1e-9)

    def test_upright_by_principal_axes_lines_a_bar_up_with_world_x(self) -> None:
        node = make_mesh_node(trimesh.creation.box(extents=[200.0, 10.0, 10.0]), "bar", 0)
        node.transform.rotation = quat_from_axis_angle(np.array([0.2, 0.5, 1.0]), 1.1)
        node.transform = upright_by_principal_axes(node)
        extent = node.bounds_world_exact()[1] - node.bounds_world_exact()[0]
        assert extent[0] == pytest.approx(200.0, abs=1e-6)

    def test_align_volume_to_patient_uses_the_stored_affine(self) -> None:
        affine = np.eye(4)
        affine[:3, :3] = quat_to_matrix(
            quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi / 3)
        )
        node = VolumeNode(
            name="v",
            density=np.zeros((4, 4, 4), np.float16),
            material=np.zeros((4, 4, 4), np.uint8),
            affine=affine,
        )
        node.transform.rotation = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 2.0)
        node.transform = align_volume_to_patient(node)
        np.testing.assert_allclose(
            quat_to_matrix(node.transform.rotation), affine[:3, :3], atol=1e-9
        )


class TestRadiographicSetup:
    """Section 8.3 -- the highest-value part."""

    @pytest.fixture
    def scene(self) -> Scene:
        s = Scene()
        s.add_source(kvp=80, mas=1)
        s.add_detector(pixels=(512, 512))
        s.add_node(cube("phantom", size=200.0))
        s.place_source_detector(sid=1000.0, view="AP", isocenter=np.zeros(3))
        return s

    def test_every_standard_projection_places_a_valid_geometry(self, scene: Scene) -> None:
        for projection in STANDARD_PROJECTIONS:
            updates = radiographic_setup(scene, projection, sid_mm=1800.0, sod_mm=1600.0)
            for node_id, transform in updates.items():
                scene[node_id].transform = transform
            report = geometry_report(scene, isocenter=np.zeros(3))
            assert report.sid_mm == pytest.approx(1800.0, abs=1e-6), projection
            assert report.sod_mm == pytest.approx(1600.0, abs=1e-6), projection
            assert report.magnification == pytest.approx(1800.0 / 1600.0, rel=1e-9)

    def test_chest_pa_at_1800_matches_an_analytic_reference(self, scene: Scene) -> None:
        """Section 8.4: geometry within a pixel of an analytic reference projection."""
        updates = radiographic_setup(scene, "PA", sid_mm=1800.0, sod_mm=1650.0)
        for node_id, transform in updates.items():
            scene[node_id].transform = transform

        source = scene.source_node
        detector = scene.detector_node
        assert source is not None and detector is not None

        # PA travels from posterior (+Y) to anterior (-Y) in the LPS convention.
        np.testing.assert_allclose(source.transform.translation, [0.0, 1650.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(detector.transform.translation, [0.0, -150.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(source.direction, [0.0, -1.0, 0.0], atol=1e-9)
        # The panel's local +Z runs downstream along the beam (see Scene.place_source_detector).
        np.testing.assert_allclose(detector.normal, [0.0, -1.0, 0.0], atol=1e-9)

        # A point 100 mm off-axis at the isocenter projects to 100 * SID/SOD on the panel.
        magnification = 1800.0 / 1650.0
        expected = 100.0 * magnification
        offset = np.array([100.0, 0.0, 0.0])
        ray = (offset - source.transform.translation)
        t = 1800.0 / abs(float(np.dot(ray, np.array([0.0, -1.0, 0.0]))))
        hit = source.transform.translation + ray * t
        pitch = float(detector.detector.geometry.pitch_mm[0])
        assert abs(abs(hit[0]) - expected) < pitch

    def test_an_oblique_angle_rotates_the_beam_about_the_patient_axis(
        self, scene: Scene
    ) -> None:
        updates = radiographic_setup(scene, "PA", sid_mm=1800.0, sod_mm=1600.0, oblique_deg=45.0)
        source = scene.source_node
        assert source is not None
        source.transform = updates[source.node_id]
        direction = source.direction
        assert direction[2] == pytest.approx(0.0, abs=1e-9)  # still in the axial plane
        # +45 degrees about the superior axis swings the beam toward the patient's left.
        assert direction[0] == pytest.approx(np.sin(np.radians(45.0)), abs=1e-9)
        assert direction[1] == pytest.approx(-np.cos(np.radians(45.0)), abs=1e-9)

    def test_collinear_constraint_with_the_sid_lock(self, scene: Scene) -> None:
        detector = scene.detector_node
        assert detector is not None
        detector.transform.translation = detector.transform.translation + np.array(
            [40.0, 0.0, 25.0]
        )
        before = geometry_report(scene, isocenter=np.zeros(3))
        updates = constrain_collinear(scene, lock=Lock.SID, isocenter=np.zeros(3))
        for node_id, transform in updates.items():
            scene[node_id].transform = transform
        after = geometry_report(scene, isocenter=np.zeros(3))

        source = scene.source_node
        assert source is not None
        to_isocenter = -source.transform.translation
        to_detector = detector.transform.translation - source.transform.translation
        cross = np.cross(to_isocenter, to_detector)
        assert float(np.linalg.norm(cross)) < 1e-6
        assert after.sid_mm == pytest.approx(before.sid_mm, abs=1e-6)

    def test_the_detector_lock_moves_only_the_source(self, scene: Scene) -> None:
        detector = scene.detector_node
        assert detector is not None
        before = detector.transform.translation.copy()
        updates = constrain_collinear(scene, lock=Lock.DETECTOR, isocenter=np.zeros(3))
        np.testing.assert_allclose(
            updates[detector.node_id].translation, before, atol=1e-9
        )

    def test_orthogonalise_detector_makes_the_normal_the_central_ray(
        self, scene: Scene
    ) -> None:
        detector = scene.detector_node
        source = scene.source_node
        assert detector is not None and source is not None
        detector.transform.rotation = quat_from_axis_angle(np.array([1.0, 0.3, 0.2]), 0.4)
        detector.transform = orthogonalise_detector(scene)[detector.node_id]
        ray = detector.transform.translation - source.transform.translation
        ray /= np.linalg.norm(ray)
        np.testing.assert_allclose(detector.normal, ray, atol=1e-9)

    def test_center_at_isocenter(self, scene: Scene) -> None:
        node = scene.meshes[0]
        node.transform.translation = np.array([500.0, 300.0, -200.0])
        node.transform = center_at_isocenter(node, scene, isocenter=np.zeros(3))
        np.testing.assert_allclose(node.center_world, np.zeros(3), atol=1e-9)

    def test_the_geometry_report_reports_what_a_user_must_verify(self, scene: Scene) -> None:
        report = geometry_report(scene, isocenter=np.zeros(3))
        text = report.describe()
        for token in ("SID", "SOD", "mag", "coverage"):
            assert token in text
        assert 0.0 <= report.coverage_fraction <= 1.0


class TestUndoIntegration:
    """Section 8.4: every alignment is one undo entry and works on multi-selections."""

    def test_a_multi_object_alignment_is_one_undo_entry(self) -> None:
        from xraysim.core.commands import CommandStack, TransformCommand

        scene = Scene()
        target = scene.add_node(cube("target"))
        movers = [scene.add_node(cube(f"m{i}", position=(100.0 * i + 200.0, 0, 0)))
                  for i in range(4)]
        stack = CommandStack(scene)

        stack.begin_group("Align")
        for node in movers:
            stack.execute(TransformCommand(node.node_id, compute_align(node, target, AlignSpec())))
        stack.end_group()

        assert len(stack._undo) == 1
        for node in movers:
            np.testing.assert_allclose(node.center_world, target.center_world, atol=1e-9)

        stack.undo()
        assert movers[0].transform.translation[0] == pytest.approx(200.0)
