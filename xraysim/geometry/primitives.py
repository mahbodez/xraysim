"""Analytic primitive meshes for scene authoring (specification section 11.1).

The Create tab needs more than a box and a sphere. Phantom work in particular wants
shapes that exist because of radiography rather than because of 3-D modelling: a step
wedge for beam-hardening and contrast checks, a tube for vessel and catheter mock-ups,
a slab for scatter and HVL experiments.

Every primitive is described declaratively by a :class:`PrimitiveSpec` so the GUI can
build its parameter rollout from this table instead of hard-coding one form per shape.
Adding a primitive here makes it appear in the Create tab with editable dimensions and
no widget code at all.

Meshes are returned centred on the local origin, in millimetres, wound outward and
(with the exception of an open profile, which none of these are) watertight -- the
all-hits priority sweep of section 6.4 takes its fast path only for closed surfaces.

This module never imports Qt.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.nodes import MeshNode

__all__ = [
    "PRIMITIVES",
    "PrimitiveParameter",
    "PrimitiveSpec",
    "build_primitive",
    "make_primitive_node",
    "primitive_keys",
]


@dataclass(frozen=True)
class PrimitiveParameter:
    """One editable dimension of a primitive.

    Attributes
    ----------
    key
        Keyword argument name passed to the builder.
    label
        Human label for the GUI row.
    default, minimum, maximum
        Range for the spin box, in ``unit``.
    integer
        Segment counts and step counts are integers; dimensions are not.
    """

    key: str
    label: str
    default: float
    minimum: float
    maximum: float
    integer: bool = False
    unit: str = "mm"


@dataclass(frozen=True)
class PrimitiveSpec:
    """A named primitive and the parameters it accepts."""

    key: str
    label: str
    builder: Callable[..., tuple[NDArray[np.float32], NDArray[np.int32]]]
    parameters: tuple[PrimitiveParameter, ...] = ()
    material: str = "Water"
    """Default material assignment -- chosen per shape, not globally."""

    description: str = ""

    def defaults(self) -> dict[str, float]:
        """Default parameter values, keyed by argument name."""
        return {p.key: (int(p.default) if p.integer else float(p.default)) for p in self.parameters}

    def build(self, **params: float) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
        """Build ``(vertices, faces)`` from the given (or default) parameters."""
        merged = self.defaults()
        merged.update({k: v for k, v in params.items() if k in merged})
        return self.builder(**merged)


Mesh = tuple[NDArray[np.float32], NDArray[np.int32]]


# ---------------------------------------------------------------------- helpers
def _centred(vertices: Any, faces: Any) -> Mesh:
    """Return plain arrays with the geometry centred on the local origin.

    Centring matters for usability rather than for physics: the transform gizmo pivots
    on the node origin, so a primitive whose geometry sits off to one side rotates about
    a point outside itself and feels broken.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.size:
        v = v - 0.5 * (v.min(axis=0) + v.max(axis=0))
    return (
        np.ascontiguousarray(v, dtype=np.float32),
        np.ascontiguousarray(np.asarray(faces), dtype=np.int32),
    )


def _from_trimesh(mesh: Any) -> Mesh:
    """Centred arrays from a ``trimesh.Trimesh``."""
    return _centred(mesh.vertices, mesh.faces)


def _signed_area(points: NDArray[np.float64]) -> float:
    """Twice the signed area of a closed 2-D polygon; positive when counter-clockwise."""
    x, y = points[:, 0], points[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _point_in_triangle(
    p: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
) -> bool:
    """True when ``p`` lies inside (or on) the counter-clockwise triangle ``abc``."""
    d1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    d2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
    d3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
    return d1 >= -1e-12 and d2 >= -1e-12 and d3 >= -1e-12


def _triangulate_polygon(points: NDArray[np.float64]) -> list[tuple[int, int, int]]:
    """Ear-clip a simple polygon into triangles, returned counter-clockwise.

    Written out rather than delegated to ``shapely`` because the only polygons here are
    small hand-built profiles, and a hard dependency on a geometry stack for a dozen
    vertices is not worth the install cost.
    """
    n = len(points)
    if n < 3:
        return []
    order = list(range(n))
    if _signed_area(points) < 0.0:
        order.reverse()

    triangles: list[tuple[int, int, int]] = []
    guard = 0
    while len(order) > 3 and guard < 4 * n * n:
        guard += 1
        for k in range(len(order)):
            i0 = order[k - 1]
            i1 = order[k]
            i2 = order[(k + 1) % len(order)]
            a, b, c = points[i0], points[i1], points[i2]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cross <= 1e-12:  # reflex or collinear: not an ear
                continue
            if any(
                _point_in_triangle(points[j], a, b, c)
                for j in order
                if j not in (i0, i1, i2)
            ):
                continue
            triangles.append((i0, i1, i2))
            order.pop(k)
            break
        else:  # no ear found: the profile is degenerate, stop with what we have
            break
    if len(order) == 3:
        triangles.append((order[0], order[1], order[2]))
    return triangles


def _extrude_profile(profile_xz: Sequence[Sequence[float]], depth_mm: float) -> Mesh:
    """Extrude a closed 2-D profile in the XZ plane along Y into a watertight prism.

    Profiles are triangulated properly instead of being assembled from overlapping
    boxes: overlapping solids would double-count mass thickness in the priority sweep,
    and abutting ones leave T-junctions that make the mesh non-watertight.
    """
    profile = np.asarray(profile_xz, dtype=np.float64)
    caps = _triangulate_polygon(profile)
    n = len(profile)
    half = 0.5 * float(depth_mm)

    vertices = np.empty((2 * n, 3), dtype=np.float64)
    vertices[:n, 0] = profile[:, 0]
    vertices[:n, 1] = -half
    vertices[:n, 2] = profile[:, 1]
    vertices[n:, 0] = profile[:, 0]
    vertices[n:, 1] = half
    vertices[n:, 2] = profile[:, 1]

    faces: list[tuple[int, int, int]] = []
    for a, b, c in caps:
        faces.append((a, b, c))              # front cap, outward normal -Y
        faces.append((n + a, n + c, n + b))  # back cap, outward normal +Y
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, n + j, j))
        faces.append((i, n + i, n + j))
    return _centred(vertices, np.asarray(faces, dtype=np.int64))


# ---------------------------------------------------------------------- builders
def _box(width: float, depth: float, height: float) -> Mesh:
    """Rectangular solid, sized along X, Y and Z."""
    import trimesh

    return _from_trimesh(trimesh.creation.box(extents=[width, depth, height]))


def _slab(width: float, depth: float, thickness: float) -> Mesh:
    """A thin plate -- the usual geometry for attenuation and HVL experiments."""
    return _box(width, depth, thickness)


def _sphere(radius: float, subdivisions: float) -> Mesh:
    """Icosphere, uniformly tessellated."""
    import trimesh

    return _from_trimesh(
        trimesh.creation.icosphere(subdivisions=int(subdivisions), radius=radius)
    )


def _ellipsoid(radius_x: float, radius_y: float, radius_z: float, subdivisions: float) -> Mesh:
    """Anisotropically scaled icosphere -- a first-order torso or head phantom."""
    import trimesh

    mesh = trimesh.creation.icosphere(subdivisions=int(subdivisions), radius=1.0)
    scaled = np.asarray(mesh.vertices) * np.array(
        [radius_x, radius_y, radius_z], dtype=np.float64
    )
    return _centred(scaled, mesh.faces)


def _cylinder(radius: float, height: float, sections: float) -> Mesh:
    """Circular cylinder along Z."""
    import trimesh

    return _from_trimesh(
        trimesh.creation.cylinder(radius=radius, height=height, sections=int(sections))
    )


def _tube(outer_radius: float, inner_radius: float, height: float, sections: float) -> Mesh:
    """Hollow cylinder (annulus) along Z: pipes, catheters, vessel phantoms."""
    import trimesh

    inner = max(min(inner_radius, outer_radius - 1e-3), 1e-4)
    return _from_trimesh(
        trimesh.creation.annulus(
            r_min=inner, r_max=outer_radius, height=height, sections=int(sections)
        )
    )


def _cone(radius: float, height: float, sections: float) -> Mesh:
    """Circular cone along Z."""
    import trimesh

    return _from_trimesh(
        trimesh.creation.cone(radius=radius, height=height, sections=int(sections))
    )


def _capsule(radius: float, height: float, sections: float) -> Mesh:
    """Cylinder with hemispherical caps -- a smooth limb or vessel stand-in."""
    import trimesh

    count = (int(sections), int(sections))
    return _from_trimesh(trimesh.creation.capsule(radius=radius, height=height, count=count))


def _torus(
    major_radius: float, minor_radius: float, major_sections: float, minor_sections: float
) -> Mesh:
    """Torus in the XY plane: marker rings and stent-like shapes."""
    import trimesh

    return _from_trimesh(
        trimesh.creation.torus(
            major_radius=major_radius,
            minor_radius=minor_radius,
            major_sections=int(major_sections),
            minor_sections=int(minor_sections),
        )
    )


def _wedge(width: float, depth: float, height: float) -> Mesh:
    """Right triangular prism: a continuously varying thickness in one sweep."""
    w, h = 0.5 * float(width), 0.5 * float(height)
    return _extrude_profile([(-w, -h), (w, -h), (w, h)], depth)


def _pyramid(base: float, height: float) -> Mesh:
    """Square pyramid, apex on +Z."""
    h = 0.5 * float(base)
    vertices = np.array(
        [[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0], [0.0, 0.0, float(height)]],
        dtype=np.float64,
    )
    faces = np.array(
        [[0, 2, 1], [0, 3, 2], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64
    )
    return _centred(vertices, faces)


def _step_wedge(steps: float, step_width: float, step_height: float, depth: float) -> Mesh:
    """A staircase of increasing thickness -- the classic beam-quality phantom.

    Built as one extruded profile so the result is a single watertight solid. Stacked
    boxes would share internal faces and be counted twice by the line integral.
    """
    n = max(int(steps), 1)
    profile: list[tuple[float, float]] = [(0.0, 0.0), (n * float(step_width), 0.0)]
    for i in range(n, 0, -1):
        z = i * float(step_height)
        profile.append((i * float(step_width), z))
        profile.append(((i - 1) * float(step_width), z))
    return _extrude_profile(profile, depth)


# ---------------------------------------------------------------------- table
def _p(
    key: str, label: str, default: float, minimum: float, maximum: float, **kw: Any
) -> PrimitiveParameter:
    """Terser constructor for the table below."""
    return PrimitiveParameter(key=key, label=label, default=default, minimum=minimum,
                              maximum=maximum, **kw)


_SEGMENTS = _p("sections", "Sides", 48, 3, 512, integer=True, unit="")

PRIMITIVES: dict[str, PrimitiveSpec] = {
    spec.key: spec
    for spec in (
        PrimitiveSpec(
            key="box",
            label="Box",
            builder=_box,
            parameters=(
                _p("width", "Width (X)", 100.0, 0.01, 5000.0),
                _p("depth", "Depth (Y)", 100.0, 0.01, 5000.0),
                _p("height", "Height (Z)", 100.0, 0.01, 5000.0),
            ),
        ),
        PrimitiveSpec(
            key="slab",
            label="Slab",
            builder=_slab,
            parameters=(
                _p("width", "Width (X)", 300.0, 0.01, 5000.0),
                _p("depth", "Depth (Y)", 300.0, 0.01, 5000.0),
                _p("thickness", "Thickness (Z)", 10.0, 0.001, 1000.0),
            ),
            material="PMMA",
            description="Thin plate for attenuation, HVL and scatter experiments.",
        ),
        PrimitiveSpec(
            key="sphere",
            label="Sphere",
            builder=_sphere,
            parameters=(
                _p("radius", "Radius", 50.0, 0.01, 2500.0),
                _p("subdivisions", "Subdivisions", 4, 0, 6, integer=True, unit=""),
            ),
        ),
        PrimitiveSpec(
            key="ellipsoid",
            label="Ellipsoid",
            builder=_ellipsoid,
            parameters=(
                _p("radius_x", "Radius X", 150.0, 0.01, 2500.0),
                _p("radius_y", "Radius Y", 100.0, 0.01, 2500.0),
                _p("radius_z", "Radius Z", 200.0, 0.01, 2500.0),
                _p("subdivisions", "Subdivisions", 4, 0, 6, integer=True, unit=""),
            ),
            material="ICRU-44 Soft Tissue",
            description="First-order torso or head phantom.",
        ),
        PrimitiveSpec(
            key="cylinder",
            label="Cylinder",
            builder=_cylinder,
            parameters=(
                _p("radius", "Radius", 40.0, 0.01, 2500.0),
                _p("height", "Height (Z)", 120.0, 0.01, 5000.0),
                _SEGMENTS,
            ),
        ),
        PrimitiveSpec(
            key="tube",
            label="Tube",
            builder=_tube,
            parameters=(
                _p("outer_radius", "Outer radius", 40.0, 0.02, 2500.0),
                _p("inner_radius", "Inner radius", 30.0, 0.01, 2500.0),
                _p("height", "Height (Z)", 120.0, 0.01, 5000.0),
                _SEGMENTS,
            ),
            description="Hollow cylinder: pipes, catheters, vessel phantoms.",
        ),
        PrimitiveSpec(
            key="cone",
            label="Cone",
            builder=_cone,
            parameters=(
                _p("radius", "Base radius", 50.0, 0.01, 2500.0),
                _p("height", "Height (Z)", 120.0, 0.01, 5000.0),
                _SEGMENTS,
            ),
        ),
        PrimitiveSpec(
            key="capsule",
            label="Capsule",
            builder=_capsule,
            parameters=(
                _p("radius", "Radius", 30.0, 0.01, 2500.0),
                _p("height", "Cylinder height", 100.0, 0.01, 5000.0),
                _p("sections", "Sides", 32, 4, 256, integer=True, unit=""),
            ),
        ),
        PrimitiveSpec(
            key="torus",
            label="Torus",
            builder=_torus,
            parameters=(
                _p("major_radius", "Major radius", 60.0, 0.02, 2500.0),
                _p("minor_radius", "Minor radius", 15.0, 0.01, 1000.0),
                _p("major_sections", "Ring sides", 48, 3, 256, integer=True, unit=""),
                _p("minor_sections", "Tube sides", 24, 3, 256, integer=True, unit=""),
            ),
            material="Titanium",
        ),
        PrimitiveSpec(
            key="wedge",
            label="Wedge",
            builder=_wedge,
            parameters=(
                _p("width", "Width (X)", 120.0, 0.01, 5000.0),
                _p("depth", "Depth (Y)", 80.0, 0.01, 5000.0),
                _p("height", "Height (Z)", 60.0, 0.01, 5000.0),
            ),
            material="Aluminium",
            description="Continuously varying thickness in a single object.",
        ),
        PrimitiveSpec(
            key="pyramid",
            label="Pyramid",
            builder=_pyramid,
            parameters=(
                _p("base", "Base", 100.0, 0.01, 5000.0),
                _p("height", "Height (Z)", 100.0, 0.01, 5000.0),
            ),
        ),
        PrimitiveSpec(
            key="step_wedge",
            label="Step Wedge",
            builder=_step_wedge,
            parameters=(
                _p("steps", "Steps", 8, 1, 64, integer=True, unit=""),
                _p("step_width", "Step width (X)", 15.0, 0.01, 500.0),
                _p("step_height", "Step rise (Z)", 3.0, 0.001, 500.0),
                _p("depth", "Depth (Y)", 40.0, 0.01, 1000.0),
            ),
            material="Aluminium",
            description="Beam-hardening and contrast phantom; one watertight solid.",
        ),
    )
}


def primitive_keys() -> list[str]:
    """Primitive keys in the order they should appear in the UI."""
    return list(PRIMITIVES)


def _spec(key: str) -> PrimitiveSpec:
    """Look up a primitive, failing with the list of valid keys rather than a KeyError."""
    if key not in PRIMITIVES:
        raise KeyError(f"unknown primitive {key!r}; available: {', '.join(PRIMITIVES)}")
    return PRIMITIVES[key]


def build_primitive(key: str, **params: float) -> Mesh:
    """Build ``(vertices, faces)`` for a named primitive."""
    return _spec(key).build(**params)


def make_primitive_node(key: str, *, name: str | None = None, **params: float) -> MeshNode:
    """Build a primitive as a ready-to-add :class:`~xraysim.core.nodes.MeshNode`.

    The health report is computed here (without the expensive self-intersection test) so
    the Scene Explorer and Mesh Health dock have something to show immediately.
    """
    from xraysim.core.nodes import MeshNode
    from xraysim.geometry.mesh_health import assess_mesh

    spec = _spec(key)
    vertices, faces = spec.build(**params)
    node = MeshNode(
        name=name or spec.label.lower().replace(" ", "_"), vertices=vertices, faces=faces
    )
    node.health = assess_mesh(vertices, faces, check_self_intersections=False)
    node.metadata["primitive"] = {"kind": key, **spec.defaults(), **params}
    return node
