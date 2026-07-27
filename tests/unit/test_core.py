"""Unit tests for units, transforms, events, commands and serialisation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from xraysim.core.commands import (
    AddNodeCommand,
    CommandStack,
    EditMaterialCommand,
    RemoveNodeCommand,
    SetPriorityCommand,
    SetVisibilityCommand,
    TransformCommand,
)
from xraysim.core.events import ChangeKind, SceneChanged, Signal
from xraysim.core.nodes import MeshNode
from xraysim.core.scene import Scene
from xraysim.core.transform import (
    Transform,
    look_at_rotation,
    quat_from_axis_angle,
    quat_from_euler_xyz,
    quat_multiply,
    quat_to_euler_xyz,
    quat_to_euler_xyz_near,
    quat_to_matrix,
)
from xraysim.core.units import (
    ENERGY_GRID_KEV,
    MM_PER_CM,
    cm_to_mm,
    deg_to_rad,
    energy_index,
    length_from_mass_thickness,
    mass_thickness,
    mm_to_cm,
    rad_to_deg,
)


class TestUnits:
    """Section 0.3. The ``/10`` conversion is the most likely source of a silent bug."""

    def test_mass_thickness_definition(self) -> None:
        """1 g/cm^3 over 10 mm is exactly 1 g/cm^2."""
        assert mass_thickness(1.0, 10.0) == pytest.approx(1.0)
        assert mass_thickness(1.92, 100.0) == pytest.approx(19.2)
        assert mass_thickness(0.0012, 1000.0) == pytest.approx(0.12)

    def test_mass_thickness_is_the_only_factor_of_ten(self) -> None:
        """Explicitly pin the constant so a refactor cannot quietly change it."""
        assert MM_PER_CM == 10.0

    def test_round_trip(self) -> None:
        """Length recovers exactly from mass thickness and density."""
        for rho, length in ((1.0, 37.0), (11.35, 0.5), (0.26, 250.0)):
            lam = mass_thickness(rho, length)
            assert length_from_mass_thickness(lam, rho) == pytest.approx(length)

    def test_vectorised(self) -> None:
        """Works elementwise on arrays."""
        rho = np.array([1.0, 2.0, 4.0])
        length = np.array([10.0, 10.0, 5.0])
        np.testing.assert_allclose(mass_thickness(rho, length), [1.0, 2.0, 2.0])

    def test_length_conversions(self) -> None:
        """mm <-> cm."""
        assert mm_to_cm(25.0) == pytest.approx(2.5)
        assert cm_to_mm(2.5) == pytest.approx(25.0)

    def test_angle_conversions(self) -> None:
        """Degrees are a UI/JSON concern only."""
        assert deg_to_rad(180.0) == pytest.approx(math.pi)
        assert rad_to_deg(math.pi / 2) == pytest.approx(90.0)

    def test_energy_grid(self) -> None:
        """1 keV bins from 1 to 200 keV inclusive."""
        assert ENERGY_GRID_KEV[0] == 1.0
        assert ENERGY_GRID_KEV[-1] == 200.0
        assert ENERGY_GRID_KEV.size == 200
        assert energy_index(60.0) == 59
        assert ENERGY_GRID_KEV[energy_index(60.0)] == 60.0

    def test_energy_index_rejects_out_of_range(self) -> None:
        """Out-of-range energies raise rather than clamp silently."""
        with pytest.raises(ValueError, match="outside tabulated range"):
            energy_index(500.0)


class TestTransform:
    """Rigid transforms, quaternions and the affine inverse."""

    def test_identity(self) -> None:
        """Default transform is the identity."""
        t = Transform()
        np.testing.assert_allclose(t.matrix(), np.eye(4))
        assert t.is_rigid

    def test_inverse_is_exact(self) -> None:
        """The analytic inverse matches the numerical one."""
        t = Transform(
            translation=np.array([10.0, -5.0, 3.0]),
            rotation=quat_from_axis_angle(np.array([1.0, 2.0, 3.0]), 0.7),
            scale=np.array([2.0, 0.5, 1.5]),
        )
        np.testing.assert_allclose(t.inverse_matrix(), np.linalg.inv(t.matrix()), atol=1e-12)

    def test_inverse_round_trip_on_points(self) -> None:
        """World -> local -> world recovers the point."""
        t = Transform(
            translation=np.array([1.0, 2.0, 3.0]),
            rotation=quat_from_euler_xyz(0.3, -0.4, 1.1),
        )
        p = np.array([5.0, -2.0, 7.0])
        world = t.transform_point(p)
        back = t.inverse_matrix()[:3, :3] @ world + t.inverse_matrix()[:3, 3]
        np.testing.assert_allclose(back, p, atol=1e-12)

    def test_quaternion_matrix_round_trip(self) -> None:
        """Quaternion -> matrix -> quaternion is the identity (up to sign)."""
        from xraysim.core.transform import quat_from_matrix

        q = quat_from_euler_xyz(0.2, 1.2, -0.6)
        r = quat_from_matrix(quat_to_matrix(q))
        assert np.allclose(q, r) or np.allclose(q, -r)

    def test_euler_round_trip(self) -> None:
        """Euler angles survive a round trip."""
        angles = (0.3, -0.7, 1.4)
        got = quat_to_euler_xyz(quat_from_euler_xyz(*angles))
        np.testing.assert_allclose(got, angles, atol=1e-9)

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_half_turn_stays_on_the_axis_it_was_made_about(self, axis: int) -> None:
        """A half turn about one axis must not read as half turns about the other two.

        ``(180, 0, 180)`` and ``(0, 180, 0)`` are the same orientation, so a decomposition
        is free to return either; returning the first makes a rotation the user applied to Y
        reappear on X and Z the next time the object is selected.
        """
        angles = [0.0, 0.0, 0.0]
        angles[axis] = math.pi
        got = quat_to_euler_xyz(quat_from_euler_xyz(*angles))
        np.testing.assert_allclose(got, angles, atol=1e-9)

    def test_euler_branch_follows_the_reference(self) -> None:
        """The decomposition closest to the previous angles is the one returned."""
        q = quat_from_euler_xyz(math.pi, 0.0, math.pi)  # == (0, pi, 0)
        near_zero = quat_to_euler_xyz_near(q, (0.0, 0.0, 0.0))
        np.testing.assert_allclose(near_zero, (0.0, math.pi, 0.0), atol=1e-9)
        near_other = quat_to_euler_xyz_near(q, (math.pi, 0.0, math.pi))
        np.testing.assert_allclose(near_other, (math.pi, 0.0, math.pi), atol=1e-9)

    def test_euler_reference_keeps_whole_turns(self) -> None:
        """Angles past a full turn are kept, not wrapped back into (-180, 180]."""
        angles = (0.0, 0.0, math.radians(350.0))
        q = quat_from_euler_xyz(*angles)
        got = quat_to_euler_xyz_near(q, angles)
        np.testing.assert_allclose(got, angles, atol=1e-9)

    @pytest.mark.parametrize(
        "angles",
        [
            (0.0, math.pi / 2, 0.0),  # gimbal lock
            (0.0, -math.pi / 2, 0.0),
            (math.radians(45.0), math.pi / 2, math.radians(20.0)),
            (math.radians(-120.0), math.radians(179.0), math.radians(95.0)),
            (math.radians(30.0), math.radians(60.0), math.radians(90.0)),
        ],
    )
    def test_every_decomposition_reproduces_the_rotation(
        self, angles: tuple[float, float, float]
    ) -> None:
        """Whichever branch is chosen, it must describe the same orientation."""
        q = quat_from_euler_xyz(*angles)
        for reference in ((0.0, 0.0, 0.0), angles, (math.pi, math.pi, math.pi)):
            back = quat_from_euler_xyz(*quat_to_euler_xyz_near(q, reference))
            np.testing.assert_allclose(
                quat_to_matrix(back), quat_to_matrix(q), atol=1e-9
            )

    def test_rotation_is_orthonormal(self) -> None:
        """A rotation matrix stays orthonormal with determinant +1."""
        m = quat_to_matrix(quat_from_euler_xyz(1.0, 2.0, 3.0))
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(m) == pytest.approx(1.0)

    def test_quaternion_composition_matches_matrix_product(self) -> None:
        """Hamilton product corresponds to matrix multiplication."""
        a = quat_from_euler_xyz(0.4, 0.0, 0.0)
        b = quat_from_euler_xyz(0.0, 0.9, 0.0)
        np.testing.assert_allclose(
            quat_to_matrix(quat_multiply(a, b)), quat_to_matrix(a) @ quat_to_matrix(b),
            atol=1e-12,
        )

    def test_look_at_maps_minus_z_to_forward(self) -> None:
        """Camera convention: local -Z looks along ``forward``."""
        forward = np.array([0.0, -1.0, 0.0])
        m = quat_to_matrix(look_at_rotation(forward, np.array([0.0, 0.0, 1.0])))
        np.testing.assert_allclose(-m[:, 2], forward, atol=1e-12)

    def test_serialisation_uses_degrees(self) -> None:
        """Section 0.3: JSON carries degrees, memory carries radians."""
        t = Transform(rotation=quat_from_euler_xyz(0.0, 0.0, math.radians(30.0)))
        d = t.to_dict()
        assert d["rotation_deg"][2] == pytest.approx(30.0)
        back = Transform.from_dict(d)
        np.testing.assert_allclose(back.matrix(), t.matrix(), atol=1e-9)

    def test_from_matrix_decomposition(self) -> None:
        """Decompose reproduces the original matrix."""
        t = Transform(
            translation=np.array([4.0, 5.0, 6.0]),
            rotation=quat_from_euler_xyz(0.1, 0.2, 0.3),
            scale=np.array([1.5, 1.5, 1.5]),
        )
        np.testing.assert_allclose(Transform.from_matrix(t.matrix()).matrix(), t.matrix(),
                                   atol=1e-12)


class TestSignal:
    """The Qt-free change signal."""

    def test_emit_calls_listeners(self) -> None:
        """Listeners receive the event."""
        received = []
        sig = Signal()
        sig.connect(received.append)
        sig.emit(SceneChanged(ChangeKind.SELECTION))
        assert len(received) == 1

    def test_broken_listener_does_not_abort_emission(self) -> None:
        """One failing observer must not prevent the others from running."""
        received = []

        def broken(_event: SceneChanged) -> None:
            raise RuntimeError("boom")

        sig = Signal()
        sig.connect(broken)
        sig.connect(received.append)
        sig.emit(SceneChanged(ChangeKind.SELECTION))
        assert len(received) == 1

    def test_block_suppresses(self) -> None:
        """Blocking is used while loading a scene."""
        received = []
        sig = Signal()
        sig.connect(received.append)
        sig.block(True)
        sig.emit(SceneChanged(ChangeKind.SELECTION))
        assert not received
        sig.block(False)
        sig.emit(SceneChanged(ChangeKind.SELECTION))
        assert len(received) == 1


def _mesh_node(name: str = "box", material_index: int = 0) -> MeshNode:
    """A trivial cube node."""
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32
    )
    faces = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]], dtype=np.int32
    )
    return MeshNode(name=name, vertices=vertices, faces=faces, material_index=material_index)


class TestCommandStack:
    """Section 10.4. Every mutation is reversible and serialisable."""

    def test_add_and_undo(self) -> None:
        """Add then undo leaves the scene empty."""
        scene = Scene()
        stack = CommandStack(scene)
        stack.execute(AddNodeCommand(_mesh_node()))
        assert len(scene) == 1
        assert stack.undo()
        assert len(scene) == 0
        assert stack.redo()
        assert len(scene) == 1

    def test_transform_undo_restores_exactly(self) -> None:
        """Undo restores the previous transform bit for bit."""
        scene = Scene()
        node = _mesh_node()
        scene.add_node(node)
        original = node.transform.matrix().copy()

        stack = CommandStack(scene)
        stack.execute(
            TransformCommand(node.node_id, Transform(translation=np.array([5.0, 0.0, 0.0])))
        )
        assert not np.allclose(scene[node.node_id].transform.matrix(), original)
        stack.undo()
        np.testing.assert_allclose(scene[node.node_id].transform.matrix(), original)

    def test_remove_undo_restores_position_in_list(self) -> None:
        """Undoing a delete must not reshuffle the Scene Explorer."""
        scene = Scene()
        a, b, c = _mesh_node("a"), _mesh_node("b"), _mesh_node("c")
        for n in (a, b, c):
            scene.add_node(n)
        stack = CommandStack(scene)
        stack.execute(RemoveNodeCommand(b.node_id))
        assert [n.name for n in scene] == ["a", "c"]
        stack.undo()
        assert [n.name for n in scene] == ["a", "b", "c"]

    def test_priority_and_visibility_commands(self) -> None:
        """Simple attribute commands round-trip."""
        scene = Scene()
        node = _mesh_node()
        scene.add_node(node)
        stack = CommandStack(scene)

        stack.execute(SetPriorityCommand(node.node_id, 42))
        assert scene[node.node_id].priority == 42
        stack.undo()
        assert scene[node.node_id].priority == 0

        stack.execute(SetVisibilityCommand(node.node_id, False))
        assert scene[node.node_id].visible is False
        stack.undo()
        assert scene[node.node_id].visible is True

    def test_group_coalesces_into_one_undo_step(self) -> None:
        """A drag becomes a single undo entry."""
        scene = Scene()
        node = _mesh_node()
        scene.add_node(node)
        stack = CommandStack(scene)

        stack.begin_group("Move")
        for x in (1.0, 2.0, 3.0):
            stack.execute(
                TransformCommand(node.node_id, Transform(translation=np.array([x, 0.0, 0.0])))
            )
        stack.end_group()

        assert stack.undo_label == "Move"
        stack.undo()
        np.testing.assert_allclose(scene[node.node_id].transform.translation, np.zeros(3))

    def test_history_is_serialisable(self) -> None:
        """Section 10.4: a session is a replayable script."""
        scene = Scene()
        stack = CommandStack(scene)
        node = _mesh_node()
        stack.execute(AddNodeCommand(node))
        stack.execute(SetPriorityCommand(node.node_id, 7))
        payload = json.dumps(stack.history)
        assert "set_priority" in payload
        assert "add_node" in payload

    def test_material_edit_emits_field_granular_events(self) -> None:
        """Section 7.3: composition and density must invalidate different passes."""
        scene = Scene()
        scene.materials.add_preset("Water")
        events: list[SceneChanged] = []
        scene.changed.connect(events.append)

        stack = CommandStack(scene)
        stack.execute(EditMaterialCommand(index=1, density=1.05))
        kinds = {e.kind for e in events}
        assert ChangeKind.MATERIAL_DENSITY in kinds
        assert ChangeKind.MATERIAL_COMPOSITION not in kinds

        events.clear()
        stack.execute(
            EditMaterialCommand(index=1, composition={"H": 0.12, "O": 0.88})
        )
        kinds = {e.kind for e in events}
        assert ChangeKind.MATERIAL_COMPOSITION in kinds
        assert ChangeKind.MATERIAL_DENSITY not in kinds

    def test_undo_depth_is_bounded(self) -> None:
        """The stack does not grow without limit."""
        scene = Scene()
        stack = CommandStack(scene, max_depth=5)
        for i in range(20):
            stack.execute(AddNodeCommand(_mesh_node(f"n{i}")))
        assert len(stack._undo) == 5


class TestCacheInvalidation:
    """Section 7.3: the invalidation graph, especially the density/composition split."""

    def test_density_invalidates_geometry_composition_does_not(self) -> None:
        """The single most important row of the section 7.3 table."""
        from xraysim.render.cache import DirtyLevel, RenderCache

        cache = RenderCache()
        cache.mark_clean()
        cache.on_scene_changed(SceneChanged(ChangeKind.MATERIAL_COMPOSITION))
        assert cache.dirty == DirtyLevel.SPECTRAL

        cache.mark_clean()
        cache.on_scene_changed(SceneChanged(ChangeKind.MATERIAL_DENSITY))
        assert cache.dirty == DirtyLevel.GEOMETRY

    def test_noise_seed_is_post_only(self) -> None:
        """Changing the seed must not re-run either pass."""
        from xraysim.render.cache import DirtyLevel, RenderCache

        cache = RenderCache()
        cache.mark_clean()
        cache.on_scene_changed(SceneChanged(ChangeKind.NOISE_SEED))
        assert cache.dirty == DirtyLevel.POST

    def test_dirty_level_only_rises(self) -> None:
        """A later, cheaper change must not clear an earlier, costlier one."""
        from xraysim.render.cache import DirtyLevel, RenderCache

        cache = RenderCache()
        cache.mark_clean()
        cache.on_scene_changed(SceneChanged(ChangeKind.OBJECT_TRANSFORM))
        cache.on_scene_changed(SceneChanged(ChangeKind.NOISE_SEED))
        assert cache.dirty == DirtyLevel.GEOMETRY


class TestSceneSerialisation:
    """Scene JSON round-trip (section 1: external asset references)."""

    def test_round_trip_preserves_pose_and_materials(self, tmp_path: Path) -> None:
        """Save and load reproduces the scene."""
        import trimesh

        from xraysim.core.serialize import load_scene, save_scene

        mesh_path = tmp_path / "cube.stl"
        trimesh.creation.box(extents=[20.0, 20.0, 20.0]).export(mesh_path)

        scene = Scene()
        scene.name = "round-trip"
        node = scene.add_mesh(mesh_path, material="Titanium", priority=77)
        node.transform.translation = np.array([1.0, 2.0, 3.0])
        scene.add_source(kvp=95.0, mas=3.0)
        scene.add_detector(pixels=(256, 256))
        scene.place_source_detector(sid=1500.0, view="PA", isocenter=np.zeros(3))

        path = save_scene(scene, tmp_path / "scene.json")
        loaded = load_scene(path)

        assert loaded.name == "round-trip"
        assert len(loaded) == len(scene)
        reloaded = loaded.find(node.name)
        assert reloaded is not None
        np.testing.assert_allclose(reloaded.transform.translation, [1.0, 2.0, 3.0], atol=1e-9)
        assert reloaded.priority == 77
        assert loaded.source_node is not None
        assert loaded.source_node.source is not None
        assert loaded.source_node.source.kvp == 95.0
        assert loaded.sid_mm == pytest.approx(1500.0, rel=1e-6)

    def test_missing_asset_is_reported_clearly(self, tmp_path: Path) -> None:
        """A dangling asset reference must not fail deep inside an importer."""
        from xraysim.core.serialize import load_scene

        payload = {
            "format": "xraysim-scene",
            "version": 1,
            "name": "broken",
            "materials": {"materials": []},
            "nodes": [
                {
                    "kind": "mesh",
                    "name": "ghost",
                    "node_id": "n1",
                    "transform": {},
                    "source_path": "does_not_exist.stl",
                    "material_index": 0,
                }
            ],
        }
        path = tmp_path / "broken.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(FileNotFoundError, match="reference assets externally"):
            load_scene(path)

    def test_lenient_mode_creates_empty_nodes(self, tmp_path: Path) -> None:
        """``strict_assets=False`` lets a scene be inspected without its data."""
        from xraysim.core.serialize import load_scene

        payload = {
            "format": "xraysim-scene",
            "version": 1,
            "materials": {"materials": []},
            "nodes": [
                {
                    "kind": "mesh", "name": "ghost", "node_id": "n1",
                    "transform": {}, "source_path": "nope.stl", "material_index": 0,
                }
            ],
        }
        path = tmp_path / "s.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        scene = load_scene(path, strict_assets=False)
        assert len(scene) == 1
        assert scene.find("ghost") is not None
