r"""Pivot points (spec v2 section 7).

The first class here is the one that matters. Section 7.1 makes the identity

.. math:: M_{pivot}' \cdot P_{offset}' = M_{pivot} \cdot P_{offset}

"the acceptance test for the whole feature", to be asserted over randomised
:math:`\Delta P` *before any UI is written*. Everything else in this file is downstream
of it holding.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from tests.conftest import make_mesh_node
from xraysim.core.commands import CommandStack, ResetTransformCommand, SetPivotCommand
from xraysim.core.nodes import MeshNode, VolumeNode
from xraysim.core.pivot import (
    PivotMode,
    apply_world_delta,
    compose_rigid,
    invert_rigid,
    mesh_volume_centroid,
    move_pivot,
    offset_about_pivot,
    pivot_world,
    principal_axes,
    reset_xform,
    rigid_part,
    scale_about_pivot,
    scale_frame,
    selection_frame,
    set_pivot_world,
    transform_about_pivot,
    world_delta,
)
from xraysim.core.pivot_ops import (
    PIVOT_OPERATIONS,
    apply_operation,
    pivot_to_bbox_center,
    pivot_to_isocenter,
    pivot_to_principal_axes,
    pivot_to_volume_centroid,
    reset_pivot,
)
from xraysim.core.scene import Scene
from xraysim.core.transform import (
    Transform,
    quat_from_axis_angle,
    quat_from_euler_xyz,
    quat_to_matrix,
)


def random_rigid(rng: np.random.Generator, span: float = 200.0) -> Transform:
    """A random rigid transform."""
    axis = rng.normal(size=3)
    return Transform(
        translation=rng.uniform(-span, span, size=3),
        rotation=quat_from_axis_angle(axis, rng.uniform(-np.pi, np.pi)),
    )


def make_node(rng: np.random.Generator | None = None) -> MeshNode:
    """A cube mesh with an arbitrary pose."""
    box = trimesh.creation.box(extents=[40.0, 60.0, 25.0])
    node = make_mesh_node(box, "cube", 0)
    if rng is not None:
        node.transform = random_rigid(rng)
        node.pivot_offset = random_rigid(rng, span=50.0)
    return node


def world_vertices(node: MeshNode) -> np.ndarray:
    """The mesh's vertices in world space."""
    return node.transform.transform_point(node.vertices.astype(np.float64))


class TestTheInvariant:
    """Section 7.6: 1000 random ΔP, geometry unchanged to 1e-9."""

    def test_moving_the_pivot_never_moves_the_geometry(self) -> None:
        rng = np.random.default_rng(20260727)
        node = make_node(rng)
        reference = world_vertices(node)

        for _ in range(1000):
            delta = random_rigid(rng, span=80.0)
            before_pivot = pivot_world(node)
            node.pivot_offset = move_pivot(node, delta)

            # The geometry has not moved...
            np.testing.assert_allclose(world_vertices(node), reference, atol=1e-9)
            # ...and the pivot has moved by exactly ΔP, in the pivot frame.
            expected = compose_rigid(before_pivot, delta)
            np.testing.assert_allclose(
                pivot_world(node).translation, expected.translation, atol=1e-9
            )
            np.testing.assert_allclose(
                quat_to_matrix(pivot_world(node).rotation),
                quat_to_matrix(expected.rotation),
                atol=1e-9,
            )

    def test_the_composition_identity_holds_exactly(self) -> None:
        """``M_pivot . P_offset`` reproduces the rigid part of ``M_geom``."""
        rng = np.random.default_rng(7)
        for _ in range(200):
            node = make_node(rng)
            composed = compose_rigid(pivot_world(node), node.pivot_offset)
            np.testing.assert_allclose(
                composed.translation, node.transform.translation, atol=1e-9
            )
            np.testing.assert_allclose(
                quat_to_matrix(composed.rotation),
                quat_to_matrix(node.transform.rotation),
                atol=1e-9,
            )

    def test_setting_a_world_pivot_leaves_geometry_alone(self) -> None:
        rng = np.random.default_rng(11)
        node = make_node(rng)
        reference = world_vertices(node)
        for _ in range(200):
            target = random_rigid(rng)
            node.pivot_offset = set_pivot_world(node, target)
            np.testing.assert_allclose(world_vertices(node), reference, atol=1e-9)
            np.testing.assert_allclose(
                pivot_world(node).translation, target.translation, atol=1e-9
            )

    def test_rigid_algebra_round_trips(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(500):
            a = random_rigid(rng)
            identity = compose_rigid(a, invert_rigid(a))
            np.testing.assert_allclose(identity.translation, np.zeros(3), atol=1e-9)
            np.testing.assert_allclose(quat_to_matrix(identity.rotation), np.eye(3), atol=1e-9)


class TestNoShear:
    """Section 7.2: the decision, implemented rather than left ambiguous."""

    def test_a_rotated_pivot_with_non_uniform_scale_produces_no_shear(self) -> None:
        """The world matrix stays ``(rotation) x (diagonal scale)`` -- an exact TRS.

        Scale is applied innermost, in the geometry's own frame, so a rotated pivot
        rotates an already-scaled object instead of scaling a rotated one. The second
        would shear; the first cannot.
        """
        node = make_node()
        node.transform.scale = np.array([1.0, 3.0, 0.25])
        node.pivot_offset = Transform(
            translation=np.array([13.0, -4.0, 7.0]),
            rotation=quat_from_euler_xyz(0.3, -0.9, 1.7),
        )
        node.transform = transform_about_pivot(
            node, Transform(rotation=quat_from_euler_xyz(0.7, 0.2, -1.1))
        )

        matrix = node.transform.matrix()[:3, :3]
        # M = R . S, so M.T @ M must be the diagonal S^2 -- no off-diagonal coupling.
        gram = matrix.T @ matrix
        np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-9)
        np.testing.assert_allclose(
            np.sqrt(np.diag(gram)), np.abs(node.transform.scale), atol=1e-9
        )

    def test_pivot_offset_stays_rigid(self) -> None:
        node = make_node()
        node.transform.scale = np.array([2.0, 0.5, 1.0])
        node.pivot_offset = set_pivot_world(
            node, Transform(translation=np.array([5.0, 5.0, 5.0]))
        )
        np.testing.assert_allclose(node.pivot_offset.scale, np.ones(3), atol=1e-12)


class TestTransformAboutPivot:
    """The reason pivots exist at all."""

    def test_rotation_is_about_the_pivot_not_the_origin(self) -> None:
        node = MeshNode(name="n")
        node.vertices = np.array([[10.0, 0.0, 0.0]], dtype=np.float32)
        node.faces = np.zeros((0, 3), dtype=np.int32)
        node.pivot_offset = set_pivot_world(
            node, Transform(translation=np.array([10.0, 0.0, 0.0]))
        )

        turn = Transform(rotation=quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi))
        node.transform = transform_about_pivot(node, turn)

        # The vertex sits on the pivot, so a half turn about it must leave it put.
        np.testing.assert_allclose(
            world_vertices(node)[0], np.array([10.0, 0.0, 0.0]), atol=1e-9
        )

    def test_with_an_identity_pivot_it_matches_a_plain_transform(self) -> None:
        node = make_node(np.random.default_rng(5))
        node.pivot_offset = Transform()
        before = node.transform.copy()
        delta = Transform(
            translation=np.array([3.0, -2.0, 1.0]),
            rotation=quat_from_euler_xyz(0.1, 0.2, 0.3),
        )
        after = transform_about_pivot(node, delta)
        expected = compose_rigid(rigid_part(before), delta)
        np.testing.assert_allclose(after.translation, expected.translation, atol=1e-9)

    def test_affect_object_only_leaves_the_pivot_where_it_was(self) -> None:
        node = make_node(np.random.default_rng(9))
        before = pivot_world(node)
        delta = Transform(translation=np.array([20.0, 0.0, 0.0]))
        node.transform, node.pivot_offset = offset_about_pivot(node, delta)
        after = pivot_world(node)
        np.testing.assert_allclose(after.translation, before.translation, atol=1e-9)
        np.testing.assert_allclose(
            quat_to_matrix(after.rotation), quat_to_matrix(before.rotation), atol=1e-9
        )


class TestGeometryHelpers:
    def test_volume_centroid_of_a_symmetric_box_is_its_centre(self) -> None:
        box = trimesh.creation.box(extents=[10.0, 20.0, 30.0])
        centroid, volume = mesh_volume_centroid(
            np.asarray(box.vertices), np.asarray(box.faces)
        )
        np.testing.assert_allclose(centroid, np.zeros(3), atol=1e-9)
        assert volume == pytest.approx(10.0 * 20.0 * 30.0, rel=1e-9)

    def test_volume_centroid_differs_from_the_bbox_centre_for_an_asymmetric_solid(
        self,
    ) -> None:
        """The case that motivates the operation: a cone's mass is not at its box centre."""
        cone = trimesh.creation.cone(radius=10.0, height=40.0, sections=64)
        vertices = np.asarray(cone.vertices)
        centroid, _volume = mesh_volume_centroid(vertices, np.asarray(cone.faces))
        bbox_centre = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
        assert abs(centroid[2] - bbox_centre[2]) > 3.0
        # A cone's centroid is a quarter of the way up from its base.
        assert centroid[2] == pytest.approx(10.0, abs=0.5)

    def test_principal_axes_find_the_long_direction(self) -> None:
        rng = np.random.default_rng(2)
        points = rng.normal(size=(4000, 3)) * np.array([30.0, 3.0, 1.0])
        centre, basis = principal_axes(points)
        np.testing.assert_allclose(centre, np.zeros(3), atol=1.5)
        assert abs(basis[0, 0]) > 0.99  # first axis is X
        assert np.linalg.det(basis) > 0  # right-handed


class TestQuickOperations:
    """Section 7.4."""

    @pytest.fixture
    def scene(self) -> Scene:
        s = Scene()
        s.add_source(kvp=80, mas=1)
        s.add_detector(pixels=(32, 32))
        node = make_node()
        node.transform.translation = np.array([5.0, 0.0, 0.0])
        s.add_node(node)
        s.place_source_detector(sid=1800.0, view="PA", isocenter=np.zeros(3))
        return s

    def test_every_advertised_operation_runs(self, scene: Scene) -> None:
        """The GUI enumerates PIVOT_OPERATIONS, so all of them must dispatch."""
        node = scene.meshes[0]
        for operation in PIVOT_OPERATIONS:
            result = apply_operation(operation, node, scene, selection=[node])
            assert isinstance(result, Transform)
            assert np.isfinite(result.translation).all()

    def test_center_to_bbox_lands_on_the_box_centre(self, scene: Scene) -> None:
        node = scene.meshes[0]
        target = pivot_to_bbox_center(node)
        lo, hi = node.bounds_world_exact()
        np.testing.assert_allclose(target.translation, 0.5 * (lo + hi), atol=1e-9)

    def test_reset_returns_the_pivot_to_the_object_origin(self, scene: Scene) -> None:
        node = scene.meshes[0]
        node.pivot_offset = set_pivot_world(
            node, Transform(translation=np.array([99.0, 0.0, 0.0]))
        )
        node.pivot_offset = set_pivot_world(node, reset_pivot(node))
        np.testing.assert_allclose(node.pivot_offset.translation, np.zeros(3), atol=1e-9)
        np.testing.assert_allclose(
            quat_to_matrix(node.pivot_offset.rotation), np.eye(3), atol=1e-9
        )

    def test_a_non_watertight_mesh_falls_back_to_the_bbox_centre(
        self, scene: Scene, caplog: pytest.LogCaptureFixture
    ) -> None:
        node = scene.meshes[0]
        node.health = None  # not assessed, so not known watertight
        with caplog.at_level("WARNING"):
            target = pivot_to_volume_centroid(node)
        assert "watertight" in caplog.text
        lo, hi = node.bounds_world_exact()
        np.testing.assert_allclose(target.translation, 0.5 * (lo + hi), atol=1e-9)

    def test_pivot_to_isocenter_lands_on_the_central_ray(self, scene: Scene) -> None:
        node = scene.meshes[0]
        target = pivot_to_isocenter(node, scene)
        source = scene.source_node
        assert source is not None
        to_pivot = target.translation - source.transform.translation
        # The pivot must lie along the source's central axis.
        cross = np.cross(to_pivot, source.direction)
        assert float(np.linalg.norm(cross)) < 1e-6

    def test_principal_axes_pivot_uses_volume_mass_for_a_volume(self) -> None:
        density = np.zeros((16, 16, 48), dtype=np.float16)
        density[6:10, 6:10, 4:44] = 1.0  # a long bar along X
        node = VolumeNode(
            name="bar", density=density, material=np.zeros_like(density, dtype=np.uint8),
            spacing_mm=np.array([1.0, 1.0, 1.0]),
        )
        target = pivot_to_principal_axes(node)
        first_axis = quat_to_matrix(target.rotation)[:, 0]
        assert abs(first_axis[0]) > 0.95


class TestCommandsAndPersistence:
    """Section 7.6: one undo entry each, and a round trip through save/load."""

    def test_a_pivot_move_is_one_undo_entry_and_reverses_exactly(self) -> None:
        scene = Scene()
        node = scene.add_node(make_node(np.random.default_rng(4)))
        stack = CommandStack(scene)
        before = node.pivot_offset.copy()
        reference = world_vertices(node)

        stack.execute(
            SetPivotCommand(node.node_id, Transform(translation=np.array([1.0, 2.0, 3.0])))
        )
        assert len(stack._undo) == 1
        np.testing.assert_allclose(world_vertices(node), reference, atol=1e-9)
        np.testing.assert_allclose(pivot_world(node).translation, [1.0, 2.0, 3.0], atol=1e-9)

        stack.undo()
        np.testing.assert_allclose(node.pivot_offset.translation, before.translation, atol=1e-9)

    def test_a_pivot_move_does_not_dirty_the_geometry_pass(self) -> None:
        """Nothing moved, so nothing may be re-rendered (original spec section 7.3)."""
        from xraysim.render.cache import DirtyLevel, RenderCache

        scene = Scene()
        node = scene.add_node(make_node())
        cache = RenderCache()
        scene.changed.connect(cache.on_scene_changed)
        cache.mark_clean()

        CommandStack(scene).execute(
            SetPivotCommand(node.node_id, Transform(translation=np.array([9.0, 0.0, 0.0])))
        )
        assert cache.dirty is DirtyLevel.CLEAN

    def test_pivots_round_trip_through_a_scene_file(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.serialize import load_scene, save_scene
        from xraysim.geometry.primitives import make_primitive_node

        scene = Scene()
        node = make_primitive_node("box", name="box")
        node.source_path = None
        scene.add_node(node)
        scene.add_source(kvp=80, mas=1)
        scene.add_detector(pixels=(16, 16))
        node.pivot_offset = set_pivot_world(
            node,
            Transform(
                translation=np.array([12.0, -3.0, 4.0]),
                rotation=quat_from_euler_xyz(0.2, 0.4, -0.6),
            ),
        )
        expected = pivot_world(node)

        path = save_scene(scene, tmp_path / "scene.json")
        reloaded = load_scene(path, strict_assets=False)
        restored = reloaded[node.node_id]
        np.testing.assert_allclose(
            pivot_world(restored).translation, expected.translation, atol=1e-6
        )
        np.testing.assert_allclose(
            quat_to_matrix(pivot_world(restored).rotation),
            quat_to_matrix(expected.rotation),
            atol=1e-6,
        )

    def test_an_old_scene_file_loads_with_an_identity_pivot(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Section 7.6: version-1 files render identically."""
        import json

        from xraysim.core.serialize import load_scene

        legacy = {
            "format": "xraysim-scene",
            "version": 1,
            "name": "legacy",
            "materials": {},
            "nodes": [
                {
                    "kind": "source",
                    "name": "source",
                    "node_id": "src",
                    "transform": {"translation_mm": [0.0, -900.0, 0.0]},
                    "visible": True,
                    "renderable": True,
                    "priority": 0,
                    "metadata": {},
                    "source": None,
                }
            ],
        }
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(legacy), encoding="utf-8")
        scene = load_scene(path)
        node = scene["src"]
        np.testing.assert_allclose(node.pivot_offset.translation, np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(
            quat_to_matrix(node.pivot_offset.rotation), np.eye(3), atol=1e-12
        )
        np.testing.assert_allclose(
            pivot_world(node).translation, node.transform.translation, atol=1e-12
        )


class TestPivotModes:
    def test_every_mode_has_a_badge_except_the_ordinary_one(self) -> None:
        """A user stuck in 'Affect Pivot Only' must be told, every frame."""
        assert PivotMode.NORMAL.label == ""
        for mode in (PivotMode.AFFECT_PIVOT, PivotMode.AFFECT_OBJECT,
                     PivotMode.AFFECT_HIERARCHY):
            assert "ONLY" in mode.label


class TestIsocenterRotation:
    """Section 7.6: the projected centroid must stay put through a full turn.

    This is the acceptance test for the domain-specific half of the feature. It measures
    the projection of the *object's* centroid rather than of its silhouette: under
    perspective a rotating box's silhouette centroid genuinely does shift a little, and
    what matters for a controlled-rotation dataset is that the anatomy itself does not
    translate through the beam.
    """

    def test_rotating_about_the_isocenter_keeps_the_projection_centred(self) -> None:
        from xraysim.core.align import center_at_isocenter
        from xraysim.core.pivot import scene_isocenter

        scene = Scene()
        scene.add_source(kvp=80, mas=1)
        scene.add_detector(pixels=(64, 64))
        box = trimesh.creation.box(extents=[80.0, 40.0, 40.0])
        node = make_mesh_node(box, "phantom", 0)
        node.transform.translation = np.array([30.0, 10.0, -5.0])
        scene.add_node(node)
        scene.place_source_detector(sid=1800.0, sod=1200.0, view="PA", isocenter=np.zeros(3))

        # Centre the object at the isocenter, then pivot there -- the two halves of the
        # "controlled rotation" workflow, sections 8.3 and 7.4.
        node.transform = center_at_isocenter(node, scene)
        centre = scene_isocenter(scene)
        node.pivot_offset = set_pivot_world(node, Transform(translation=centre))

        source = scene.source_node
        detector = scene.detector_node
        assert source is not None and detector is not None
        original = node.transform.copy()

        projected = []
        for step in range(36):
            angle = np.radians(10.0 * step)
            turn = Transform(rotation=quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), angle))
            node.transform = transform_about_pivot(node, turn)
            projected.append(
                _project_centroid(node, source.transform.translation, detector)
            )
            node.transform = original.copy()

        spread = np.ptp(np.asarray(projected), axis=0)
        pitch = np.asarray(detector.detector.geometry.pitch_mm)
        assert (spread <= pitch).all(), (
            f"the projected centroid wandered {spread} mm over a full turn"
        )

    def test_rotating_about_the_object_origin_instead_does_move_it(self) -> None:
        """The negative control: without the isocenter pivot, rotation translates too.

        This is the failure the feature exists to prevent, and a dataset generated that
        way confounds rotation with translation.
        """
        scene = Scene()
        scene.add_source(kvp=80, mas=1)
        scene.add_detector(pixels=(64, 64))
        box = trimesh.creation.box(extents=[80.0, 40.0, 40.0])
        node = make_mesh_node(box, "phantom", 0)
        node.transform.translation = np.array([120.0, 0.0, 0.0])
        scene.add_node(node)
        scene.place_source_detector(sid=1800.0, sod=1200.0, view="PA", isocenter=np.zeros(3))

        source = scene.source_node
        detector = scene.detector_node
        assert source is not None and detector is not None
        original = node.transform.copy()

        projected = []
        for step in range(36):
            turn = Transform(
                rotation=quat_from_axis_angle(
                    np.array([0.0, 0.0, 1.0]), np.radians(10.0 * step)
                )
            )
            # Pivot at the world origin, not the isocenter.
            node.pivot_offset = set_pivot_world(node, Transform())
            node.transform = transform_about_pivot(node, turn)
            projected.append(
                _project_centroid(node, source.transform.translation, detector)
            )
            node.transform = original.copy()

        spread = np.ptp(np.asarray(projected), axis=0)
        assert spread[0] > 100.0


def _project_centroid(node, source_position, detector):  # type: ignore[no-untyped-def]
    """Perspective-project the mesh centroid onto the detector plane, in panel mm."""
    vertices = node.transform.transform_point(node.vertices.astype(np.float64))
    centroid = vertices.mean(axis=0)
    normal = detector.normal
    origin = detector.transform.translation
    direction = centroid - source_position
    denominator = float(np.dot(direction, normal))
    if abs(denominator) < 1e-12:
        return np.zeros(2)
    t = float(np.dot(origin - source_position, normal)) / denominator
    hit = source_position + direction * t
    basis = quat_to_matrix(detector.transform.rotation)
    local = basis.T @ (hit - origin)
    return local[:2]


class TestWorldDelta:
    """Section 7.7: one rigid motion of world space drives any number of objects.

    The point of these tests is *equivalence*. The multi-object path must not be a second
    implementation of the transform algebra that happens to agree with the first on the
    cases someone thought to try; it has to reduce to the single-object functions exactly.
    """

    def test_it_reduces_to_transform_about_pivot(self) -> None:
        rng = np.random.default_rng(7)
        for _ in range(200):
            node = make_node(rng)
            node.transform.scale = rng.uniform(0.5, 2.0, size=3)

            start = pivot_world(node)
            delta_in_frame = random_rigid(rng, span=30.0)
            end = compose_rigid(start, delta_in_frame)

            expected = transform_about_pivot(node, delta_in_frame)
            actual, offset = apply_world_delta(node, world_delta(start, end))

            np.testing.assert_allclose(actual.matrix(), expected.matrix(), atol=1e-9)
            np.testing.assert_allclose(
                offset.matrix(), node.pivot_offset.matrix(), atol=1e-12
            )

    def test_it_reduces_to_move_pivot(self) -> None:
        rng = np.random.default_rng(8)
        for _ in range(200):
            node = make_node(rng)

            start = pivot_world(node)
            delta_in_frame = random_rigid(rng, span=30.0)
            end = compose_rigid(start, delta_in_frame)

            expected = move_pivot(node, delta_in_frame)
            transform, offset = apply_world_delta(
                node, world_delta(start, end), PivotMode.AFFECT_PIVOT
            )

            np.testing.assert_allclose(offset.matrix(), expected.matrix(), atol=1e-9)
            # The geometry did not move -- the whole invariant of section 7.1.
            np.testing.assert_allclose(
                transform.matrix(), node.transform.matrix(), atol=1e-12
            )

    def test_affect_object_moves_geometry_and_leaves_the_pivot(self) -> None:
        """The pivot-frame form was ambiguous here; the world form is not.

        An "Affect Object Only" drag is solved in the *geometry* frame, which stops being
        the pivot frame the moment a pivot is rotated. Stating the motion in world space
        removes the question rather than answering it differently in two places.
        """
        rng = np.random.default_rng(9)
        probe = make_node()
        for _ in range(200):
            node = make_node(rng)
            pivot_before = pivot_world(node)

            start = rigid_part(node.transform)
            end = compose_rigid(start, random_rigid(rng, span=30.0))
            transform, offset = apply_world_delta(
                node, world_delta(start, end), PivotMode.AFFECT_OBJECT
            )

            # The geometry frame is exactly where the gizmo left it ...
            np.testing.assert_allclose(
                rigid_part(transform).matrix(), end.matrix(), atol=1e-9
            )
            # ... and the pivot has not budged.
            probe.transform, probe.pivot_offset = transform, offset
            np.testing.assert_allclose(
                pivot_world(probe).matrix(), pivot_before.matrix(), atol=1e-9
            )

    def test_a_shared_delta_preserves_the_arrangement(self) -> None:
        """Two objects moved by one delta keep the distance between them."""
        rng = np.random.default_rng(10)
        a, b = make_node(), make_node()
        a.transform = Transform(translation=np.array([100.0, 0.0, 0.0]))
        b.transform = Transform(translation=np.array([-40.0, 60.0, 20.0]))
        before = float(np.linalg.norm(b.transform.translation - a.transform.translation))

        frame = selection_frame([a, b])
        delta = world_delta(frame, compose_rigid(frame, random_rigid(rng, span=80.0)))
        moved = [apply_world_delta(n, delta)[0] for n in (a, b)]

        after = float(np.linalg.norm(moved[1].translation - moved[0].translation))
        assert after == pytest.approx(before, abs=1e-9)

    def test_the_selection_centre_is_invariant_under_its_own_rotation(self) -> None:
        """Which is why one gizmo can track a whole selection without chasing it."""
        rng = np.random.default_rng(11)
        nodes = [make_node(rng) for _ in range(5)]

        frame = selection_frame(nodes)
        rotation = Transform(
            rotation=quat_from_axis_angle(np.array([0.3, 1.0, -0.2]), 0.7)
        )
        delta = world_delta(frame, compose_rigid(frame, rotation))

        moved = []
        for node in nodes:
            clone = make_node()
            clone.transform, clone.pivot_offset = apply_world_delta(node, delta)
            moved.append(clone)

        np.testing.assert_allclose(
            selection_frame(moved).translation, frame.translation, atol=1e-9
        )

    def test_scale_survives_a_world_delta(self) -> None:
        """A rotated, non-uniformly scaled object must not acquire shear (section 7.2)."""
        rng = np.random.default_rng(12)
        node = make_node(rng)
        node.transform.scale = np.array([1.0, 2.5, 0.4])

        frame = pivot_world(node)
        delta = world_delta(frame, compose_rigid(frame, random_rigid(rng, span=30.0)))
        transform, _offset = apply_world_delta(node, delta)

        np.testing.assert_allclose(transform.scale, node.transform.scale, atol=1e-12)
        linear = transform.matrix()[:3, :3]
        gram = linear.T @ linear
        np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-9)

    def test_the_selection_frame_sits_at_the_mean_of_the_pivots(self) -> None:
        nodes = []
        for x in (0.0, 30.0, 90.0):
            node = make_node()
            node.transform = Transform(translation=np.array([x, 0.0, 0.0]))
            nodes.append(node)
        np.testing.assert_allclose(
            selection_frame(nodes).translation, [40.0, 0.0, 0.0], atol=1e-9
        )

    def test_an_empty_selection_frame_is_the_identity(self) -> None:
        np.testing.assert_allclose(selection_frame([]).matrix(), np.eye(4), atol=1e-12)


class TestScaleAboutPivot:
    """Scaling holds the pivot *point* fixed, in the object's own axes (section 7.2)."""

    def test_the_pivot_point_does_not_move(self) -> None:
        rng = np.random.default_rng(31)
        probe = make_node()
        for _ in range(200):
            node = make_node(rng)
            node.transform.scale = rng.uniform(0.3, 3.0, size=3)
            before = pivot_world(node)

            ratio = rng.uniform(0.25, 4.0, size=3)
            probe.transform, probe.pivot_offset = scale_about_pivot(node, ratio)

            np.testing.assert_allclose(
                pivot_world(probe).matrix(), before.matrix(), atol=1e-9
            )

    def test_the_scale_ratio_is_applied(self) -> None:
        node = make_node(np.random.default_rng(32))
        node.transform.scale = np.array([2.0, 1.0, 0.5])
        transform, _offset = scale_about_pivot(node, np.array([3.0, 3.0, 3.0]))
        np.testing.assert_allclose(transform.scale, [6.0, 3.0, 1.5], atol=1e-12)

    def test_with_the_pivot_at_the_origin_nothing_but_scale_changes(self) -> None:
        """The default case, and every scene written before pivots existed."""
        node = make_node(np.random.default_rng(33))
        node.pivot_offset = Transform()
        transform, offset = scale_about_pivot(node, np.array([2.0, 2.0, 2.0]))
        np.testing.assert_allclose(
            transform.translation, node.transform.translation, atol=1e-12
        )
        np.testing.assert_allclose(offset.matrix(), np.eye(4), atol=1e-9)

    def test_a_vertex_on_the_pivot_stays_put(self) -> None:
        """The observable version of the invariant, in world space."""
        node = MeshNode(name="n")
        node.vertices = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        node.faces = np.zeros((0, 3), dtype=np.int32)
        node.pivot_offset = set_pivot_world(
            node, Transform(translation=np.array([10.0, 0.0, 0.0]))
        )
        node.transform, node.pivot_offset = scale_about_pivot(
            node, np.array([4.0, 4.0, 4.0])
        )
        vertices = world_vertices(node)
        # The vertex sitting on the pivot has not moved ...
        np.testing.assert_allclose(vertices[0], [10.0, 0.0, 0.0], atol=1e-9)
        # ... and the other one is four times as far from it as before.
        np.testing.assert_allclose(vertices[1], [-30.0, 0.0, 0.0], atol=1e-9)

    def test_it_never_produces_shear(self) -> None:
        rng = np.random.default_rng(34)
        for _ in range(200):
            node = make_node(rng)
            node.transform.scale = rng.uniform(0.3, 3.0, size=3)
            transform, _offset = scale_about_pivot(node, rng.uniform(0.25, 4.0, size=3))
            linear = transform.matrix()[:3, :3]
            gram = linear.T @ linear
            np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-9)

    def test_the_scale_gizmo_frame_is_the_pivot_position_in_object_axes(self) -> None:
        node = make_node(np.random.default_rng(35))
        frame = scale_frame(node)
        np.testing.assert_allclose(
            frame.translation, pivot_world(node).translation, atol=1e-12
        )
        np.testing.assert_allclose(frame.rotation, node.transform.rotation, atol=1e-12)


class TestResetXform:
    """Section 7.8: bake rotation and scale, keep the pivot, move nothing."""

    def test_nothing_moves_in_world_space(self) -> None:
        rng = np.random.default_rng(41)
        for _ in range(50):
            node = make_node(rng)
            node.transform.scale = rng.uniform(0.3, 3.0, size=3)
            before = world_vertices(node)

            transform, offset, vertices, faces = reset_xform(node)
            node.transform, node.pivot_offset = transform, offset
            node.vertices, node.faces = vertices, faces

            np.testing.assert_allclose(world_vertices(node), before, atol=1e-3)

    def test_rotation_and_scale_are_gone(self) -> None:
        node = make_node(np.random.default_rng(42))
        node.transform.scale = np.array([2.0, 0.5, 3.0])
        transform, offset, _vertices, _faces = reset_xform(node)
        np.testing.assert_allclose(transform.scale, np.ones(3), atol=1e-12)
        np.testing.assert_allclose(quat_to_matrix(transform.rotation), np.eye(3), atol=1e-12)
        np.testing.assert_allclose(offset.matrix(), np.eye(4), atol=1e-12)

    def test_the_pivot_becomes_the_object_frame_and_stays_where_it_was(self) -> None:
        node = make_node(np.random.default_rng(43))
        pivot_before = pivot_world(node).translation.copy()

        transform, offset, vertices, faces = reset_xform(node)
        node.transform, node.pivot_offset = transform, offset
        node.vertices, node.faces = vertices, faces

        np.testing.assert_allclose(pivot_world(node).translation, pivot_before, atol=1e-9)
        np.testing.assert_allclose(node.transform.translation, pivot_before, atol=1e-9)
        np.testing.assert_allclose(node.pivot_offset.matrix(), np.eye(4), atol=1e-12)

    def test_a_mirrored_scale_has_its_winding_flipped_back(self) -> None:
        """A negative determinant turns the mesh inside out unless the winding follows."""
        node = make_node()
        node.transform.scale = np.array([1.0, 1.0, -1.0])
        faces_before = node.faces.copy()
        _t, _o, _v, faces = reset_xform(node)
        np.testing.assert_array_equal(faces, faces_before[:, ::-1])

    def test_a_positive_scale_leaves_the_winding_alone(self) -> None:
        node = make_node()
        node.transform.scale = np.array([2.0, 3.0, 4.0])
        _t, _o, _v, faces = reset_xform(node)
        np.testing.assert_array_equal(faces, node.faces)

    def test_it_is_idempotent(self) -> None:
        node = make_node(np.random.default_rng(44))
        for _ in range(2):
            transform, offset, vertices, faces = reset_xform(node)
            node.transform, node.pivot_offset = transform, offset
            node.vertices, node.faces = vertices, faces
        second = reset_xform(node)
        np.testing.assert_allclose(second[0].matrix(), node.transform.matrix(), atol=1e-9)

    def test_the_command_round_trips(self) -> None:
        scene = Scene()
        node = scene.add_node(make_node(np.random.default_rng(45)))
        stack = CommandStack(scene)
        before_transform = node.transform.matrix().copy()
        before_vertices = node.vertices.copy()

        transform, offset, vertices, faces = reset_xform(node)
        stack.execute(ResetTransformCommand(node.node_id, transform, offset, vertices, faces))
        assert not np.allclose(node.transform.matrix(), before_transform)

        stack.undo()
        np.testing.assert_allclose(node.transform.matrix(), before_transform, atol=1e-12)
        np.testing.assert_array_equal(node.vertices, before_vertices)
