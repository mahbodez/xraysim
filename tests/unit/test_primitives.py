"""Unit tests for the analytic primitive library (section 11.1).

Every primitive feeds the all-hits priority sweep of section 6.4, which takes its fast
path only for closed, consistently wound surfaces -- so watertightness is not cosmetic
here, it decides whether a shape attenuates correctly.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import trimesh

from xraysim.geometry.primitives import (
    PRIMITIVES,
    build_primitive,
    make_primitive_node,
    primitive_keys,
)

ALL_KEYS = primitive_keys()


def _mesh(key: str, **params: float) -> trimesh.Trimesh:
    vertices, faces = build_primitive(key, **params)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


class TestRegistry:
    """The GUI builds its parameter rollout from this table, so the table must be sane."""

    def test_registry_is_not_empty(self) -> None:
        assert len(ALL_KEYS) >= 10

    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_spec_is_self_consistent(self, key: str) -> None:
        spec = PRIMITIVES[key]
        assert spec.key == key
        assert spec.label
        assert len({p.key for p in spec.parameters}) == len(spec.parameters)
        for p in spec.parameters:
            assert p.minimum <= p.default <= p.maximum, p.key

    def test_unknown_primitive_lists_the_valid_keys(self) -> None:
        with pytest.raises(KeyError, match="box"):
            build_primitive("dodecahedron")


class TestMeshes:
    """Geometry contract: closed, outward-wound, centred, millimetres, float32/int32."""

    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_defaults_are_watertight_and_outward(self, key: str) -> None:
        mesh = _mesh(key)
        assert mesh.is_watertight, key
        assert mesh.is_winding_consistent, key
        assert mesh.volume > 0.0, f"{key} is inside-out"

    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_dtypes_and_indices(self, key: str) -> None:
        vertices, faces = build_primitive(key)
        assert vertices.dtype == np.float32
        assert faces.dtype == np.int32
        assert faces.min() >= 0 and faces.max() < len(vertices)

    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_centred_on_the_origin(self, key: str) -> None:
        """The gizmo pivots on the node origin: off-centre geometry rotates about air."""
        vertices, _ = build_primitive(key)
        centre = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
        extent = float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))
        assert np.allclose(centre, 0.0, atol=1e-4 * extent), (key, centre)

    def test_box_volume_is_exact(self) -> None:
        mesh = _mesh("box", width=40.0, height=20.0, depth=10.0)
        assert mesh.volume == pytest.approx(40.0 * 20.0 * 10.0, rel=1e-6)

    def test_sphere_volume_matches_the_analytic_value(self) -> None:
        mesh = _mesh("sphere", radius=25.0)
        assert mesh.volume == pytest.approx(4.0 / 3.0 * np.pi * 25.0**3, rel=0.01)

    def test_cylinder_volume_matches_the_analytic_value(self) -> None:
        mesh = _mesh("cylinder", radius=10.0, height=50.0, segments=96)
        assert mesh.volume == pytest.approx(np.pi * 100.0 * 50.0, rel=0.01)

    def test_tube_is_hollow(self) -> None:
        """A catheter mock-up must subtract the lumen, not merely draw two walls."""
        mesh = _mesh("tube", outer_radius=10.0, inner_radius=6.0, height=50.0, segments=96)
        expected = np.pi * (10.0**2 - 6.0**2) * 50.0
        assert mesh.volume == pytest.approx(expected, rel=0.02)
        assert mesh.is_watertight

    def test_step_wedge_steps_are_monotone(self) -> None:
        """The beam-hardening phantom must actually get thicker, step by step."""
        vertices, _ = build_primitive("step_wedge", steps=5, step_length=20.0, step_height=3.0)
        xs = np.unique(np.round(vertices[:, 0], 4))
        tops = [
            float(vertices[np.isclose(vertices[:, 0], x, atol=1e-3)][:, 1].max()) for x in xs
        ]
        assert all(b >= a - 1e-4 for a, b in itertools.pairwise(tops)), tops
        assert len(xs) == 6

    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_extreme_parameters_still_build(self, key: str) -> None:
        """Spin boxes reach their limits; a mesh builder must not divide by zero there."""
        spec = PRIMITIVES[key]
        for bound in ("minimum", "maximum"):
            params = {p.key: getattr(p, bound) for p in spec.parameters}
            vertices, faces = build_primitive(key, **params)
            assert len(vertices) >= 4 and len(faces) >= 4, (key, bound)


class TestNodes:
    """``make_primitive_node`` is what the Create tab actually calls."""

    def test_node_carries_health_and_provenance(self) -> None:
        node = make_primitive_node("box", name="phantom", width=30.0)
        assert node.name == "phantom"
        assert node.health is not None
        assert node.health.ok and node.health.watertight
        assert node.metadata["primitive"]["kind"] == "box"
        assert node.metadata["primitive"]["width"] == 30.0

    def test_unknown_parameters_are_ignored(self) -> None:
        """A stale parameter from a previous shape must not crash the builder."""
        node = make_primitive_node("sphere", radius=12.0, step_height=99.0)
        assert node.vertices.size
