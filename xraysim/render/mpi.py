"""Multi-Plane Images: depth-ordered planes whose sum reconstructs the projection.

Why the planes cannot live in polychromatic log-intensity space
---------------------------------------------------------------
Pass B computes

.. math::

    X = -\\ln\\!\\left(
        \\frac{\\int S(E)\\,\\exp\\!\\left(-\\sum_m (\\mu/\\rho)_m(E)\\,\\Lambda_m\\right) dE}
             {\\int S(E)\\,dE} \\right)

which is **nonlinear** in :math:`\\Lambda` -- beam hardening *is* that nonlinearity. A
polychromatic radiograph therefore cannot be decomposed into planes that sum to it. No
choice of binning fixes this; it is a property of the exponential inside the integral.

Additivity exists only in :math:`\\Lambda`-space. Splitting the line integral at plane
boundaries is exact, because integration is additive over a partition of the path:

.. math::

    \\Lambda_{m,k}(u,v) = \\int_{\\text{bin }k} \\rho\\,\\chi_m\\,dl
    \\quad\\Rightarrow\\quad \\sum_k \\Lambda_{m,k} = \\Lambda_m \\;\\;\\text{(exact)}

Collapsing the material axis at a single **effective energy** :math:`E_{\\rm eff}` is a
linear map, so it preserves additivity:

.. math::

    \\ell_k = \\sum_m (\\mu/\\rho)_m(E_{\\rm eff})\\,\\Lambda_{m,k}
    \\quad\\Rightarrow\\quad \\sum_k \\ell_k = X_{\\rm eff} \\;\\;\\text{(exact)}

So the planes and their sum -- the **carrier** -- are defined at one monochromatic energy.
Everything else in the design follows from this single fact.

Carrier modes
-------------
``"mono_consistent"``
    The delivered image *is* :math:`X_{\\rm eff}`. Carrier and condition are the same
    array, so :math:`\\sum_k \\ell_k` equals the delivered image to machine precision.
    Physically simpler; no beam hardening.

``"poly_split"``
    Planes and carrier at :math:`E_{\\rm eff}`; the **condition** image is the full
    polychromatic render with the normal Pass B chain. Carrier :math:`\\neq` condition.
    More realistic, at the cost that :math:`\\sum_k \\ell_k` reconstructs the *linearised*
    image rather than the displayed one.

In both modes :attr:`RenderResult.intensity` keeps its usual meaning -- the polychromatic
render. Selecting ``mono_consistent`` does not silently redefine it (``INV-20``); it
selects which array the MPI itself offers as the paired condition image.

What never touches a plane
--------------------------
Scattered photons have no depth of origin. Scatter, detector noise, MTF, grid effects and
cosmetic post-processing therefore apply **only** to the condition image, never to
:math:`\\ell_k` or to the carrier. This is a correctness property, not a preference, and
:func:`build_mpi` has no parameter that could switch it off.

Geometry
--------
Bins are planes **perpendicular to the central axis** at fixed source distances
:math:`z_k` -- not equal path length along the ray, which would give spherical shells,
non-planar bins, and more than one magnification per plane. For a unit ray direction
:math:`d` with axial component :math:`d_z = d \\cdot \\hat n`, the crossings are
closed-form, :math:`t_k = z_k / d_z`, so the kernel integrates within
:math:`[t_k, t_{k+1}]` with no boundary interpolation and no quantisation jitter.
Obliquity is automatic: integrating along :math:`t` already accounts for
:math:`dl = dz / \\cos\\gamma`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene
    from xraysim.materials.database import MaterialDatabase

__all__ = [
    "MPIBins",
    "MPIConfig",
    "MPIResult",
    "build_mpi",
    "collapse_material_planes",
    "mu_over_rho_at",
    "plan_bins",
]

logger = get_logger(__name__)

MIN_PLANES = 2
"""Fewer than two planes is not a decomposition; it is the projection with extra steps."""

AXIAL_EPS_MM = 1.0e-6
"""Below this the source, detector and geometry are coincident and no axis exists."""


@dataclass(frozen=True)
class MPIConfig:
    """Configuration for one MPI render.

    Attributes
    ----------
    n_planes
        Number of depth planes ``K``.
    bin_anchor
        ``"adaptive"`` spans the renderable geometry's extent along the central axis, so
        the span is per-patient and nothing falls outside it. ``"fixed"`` uses a
        user-supplied world-space source-distance range, constant across a dataset.
    bin_range_mm
        ``(z_near, z_far)`` source distances [mm]. Required iff ``bin_anchor="fixed"``.
    bin_spacing
        ``"uniform"`` places edges at equal ``z`` intervals.
    carrier_mode
        See the module docstring.
    e_eff_kev
        Effective monochromatic energy [keV]. ``None`` uses the spectrum's mean energy.
    store_material_planes
        Keep the full ``(M, K, H, W)`` per-material buffer on the result. Off by default:
        at ``K=32`` it is roughly ten times the size of the collapsed planes and buys
        nothing for reconstruction, since Pass B cannot be re-run per plane.
    """

    n_planes: int = 32
    bin_anchor: Literal["adaptive", "fixed"] = "adaptive"
    bin_range_mm: tuple[float, float] | None = None
    bin_spacing: Literal["uniform", "equal_mass"] = "uniform"
    carrier_mode: Literal["mono_consistent", "poly_split"] = "poly_split"
    e_eff_kev: float | None = None
    store_material_planes: bool = False

    def __post_init__(self) -> None:
        """Validate eagerly: a bad MPI config should fail before Pass A, not after it."""
        if int(self.n_planes) < MIN_PLANES:
            raise ValueError(
                f"n_planes={self.n_planes} is below the minimum of {MIN_PLANES}; "
                "a single plane is the projection itself, not a decomposition"
            )
        if self.bin_anchor not in ("adaptive", "fixed"):
            raise ValueError(
                f"unknown bin_anchor {self.bin_anchor!r}; expected 'adaptive' or 'fixed'"
            )
        if self.bin_anchor == "fixed" and self.bin_range_mm is None:
            raise ValueError(
                "bin_anchor='fixed' requires bin_range_mm=(z_near, z_far) in mm of "
                "source distance. Use bin_anchor='adaptive' to span the geometry instead."
            )
        if self.bin_range_mm is not None:
            z_near, z_far = (float(v) for v in self.bin_range_mm)
            if not (0.0 < z_near < z_far):
                raise ValueError(
                    f"bin_range_mm={self.bin_range_mm} must satisfy 0 < z_near < z_far; "
                    "both are source distances along the central axis in mm"
                )
        if self.bin_spacing == "equal_mass":
            raise NotImplementedError(
                "bin_spacing='equal_mass' is not implemented yet; it needs a depth-mass "
                "pre-pass. Use bin_spacing='uniform'."
            )
        if self.bin_spacing != "uniform":
            raise ValueError(
                f"unknown bin_spacing {self.bin_spacing!r}; expected 'uniform' or 'equal_mass'"
            )
        if self.carrier_mode not in ("mono_consistent", "poly_split"):
            raise ValueError(
                f"unknown carrier_mode {self.carrier_mode!r}; "
                "expected 'mono_consistent' or 'poly_split'"
            )
        if self.e_eff_kev is not None and not (self.e_eff_kev > 0.0):
            raise ValueError(f"e_eff_kev={self.e_eff_kev} must be positive [keV]")


@dataclass(frozen=True)
class MPIBins:
    """Resolved plane geometry for one render.

    Downstream reprojection is impossible without these, so they are computed once, stored
    on the result and written to the sidecar rather than being re-derived by consumers.

    Attributes
    ----------
    axis_world
        Unit central axis, pointing from the source toward the detector.
    source_world
        Source position [mm], the origin of the ``z`` coordinate.
    z_edges_mm
        ``(K+1,)`` source distances of the plane boundaries.
    sid_axial_mm
        Source-to-image distance measured **along the axis**. Equals ``scene.sid_mm`` for
        the usual perpendicular geometry and differs for a tilted detector.
    sod_axial_mm
        Source-to-isocenter distance along the axis, the origin of ``zeta``.
    """

    axis_world: NDArray[np.float64]
    source_world: NDArray[np.float64]
    z_edges_mm: NDArray[np.float64]
    sid_axial_mm: float
    sod_axial_mm: float

    @property
    def n_planes(self) -> int:
        """Number of planes ``K``."""
        return int(self.z_edges_mm.size - 1)

    @property
    def z_centers_mm(self) -> NDArray[np.float64]:
        """``(K,)`` source-to-plane distances at the plane centres.

        Geometric midpoints. The brief prefers mass-weighted centres where a depth-mass
        profile exists; with ``bin_spacing="uniform"`` no such pre-pass runs, and the
        binned buffer carries no sub-bin depth information to recover one from, so the
        midpoint is what is actually available. Recorded in the sidecar as such.
        """
        return 0.5 * (self.z_edges_mm[:-1] + self.z_edges_mm[1:])

    @property
    def zeta_mm(self) -> NDArray[np.float64]:
        """``(K,)`` signed plane offsets from the isocenter, ``z_k - SOD``."""
        return self.z_centers_mm - self.sod_axial_mm

    @property
    def magnification(self) -> NDArray[np.float64]:
        """``(K,)`` per-plane magnification ``m_k = SID / z_k``.

        One depth per plane means exactly one magnification per plane -- which is what
        makes the per-plane focal-spot penumbra ``U_k = F (m_k - 1)`` exact rather than
        the depth-collapsed approximation the single-image fast mode has to make.
        """
        return self.sid_axial_mm / np.maximum(self.z_centers_mm, AXIAL_EPS_MM)

    @property
    def thickness_mm(self) -> float:
        """Total axial span ``T`` covered by the planes."""
        return float(self.z_edges_mm[-1] - self.z_edges_mm[0])

    @property
    def dz_mm(self) -> float:
        """Uniform edge spacing [mm]."""
        return self.thickness_mm / self.n_planes

    def to_dict(self) -> dict[str, Any]:
        """Sidecar form. Every quantity a reprojection needs, none of it re-derivable."""
        return {
            "n_planes": self.n_planes,
            "axis_world": [float(v) for v in self.axis_world],
            "source_world_mm": [float(v) for v in self.source_world],
            "edges_mm": [float(v) for v in self.z_edges_mm],
            "z_k_mm": [float(v) for v in self.z_centers_mm],
            "zeta_k_mm": [float(v) for v in self.zeta_mm],
            "m_k": [float(v) for v in self.magnification],
            "thickness_mm": self.thickness_mm,
            "sid_axial_mm": self.sid_axial_mm,
            "sod_axial_mm": self.sod_axial_mm,
            "plane_center_rule": "geometric_midpoint",
        }


def plan_bins(scene: Scene, config: MPIConfig) -> MPIBins:
    """Resolve the plane geometry for ``scene``.

    The central axis is the **detector normal**, oriented away from the source, so the
    planes are fronto-parallel to the detector. That is what gives one magnification per
    plane; using the source-to-detector-centre chord instead would tilt the planes
    whenever the detector is not perpendicular to it.

    ``bin_anchor="adaptive"`` projects the world AABB corners of every renderable mesh and
    volume onto the axis and spans the result. Because the span covers every point of
    every object axially, no mass can fall outside it and
    :math:`\\sum_k \\Lambda_{m,k} = \\Lambda_m` holds by construction. For a rotated mesh
    the AABB is a slight over-estimate of the true extent, which widens the span rather
    than dropping anything -- the safe direction.
    """
    src_node = scene.source_node
    det_node = scene.detector_node
    if src_node is None:
        raise ValueError("MPI needs a source; call scene.add_source(...)")
    if det_node is None or det_node.detector is None:
        raise ValueError("MPI needs a detector; call scene.add_detector(...)")

    source = np.asarray(src_node.transform.translation, dtype=np.float64).reshape(3)
    det_center = np.asarray(det_node.transform.translation, dtype=np.float64).reshape(3)

    matrix = det_node.transform.matrix()
    axis = np.asarray(matrix[:3, 2], dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < AXIAL_EPS_MM:
        raise ValueError("detector transform has a degenerate normal; cannot orient MPI planes")
    axis = axis / norm
    if float(axis @ (det_center - source)) < 0.0:
        axis = -axis

    sid_axial_mm = float(axis @ (det_center - source))
    if sid_axial_mm <= AXIAL_EPS_MM:
        raise ValueError(
            "the detector lies on or behind the source along its own normal "
            f"(axial SID = {sid_axial_mm:.3f} mm); MPI planes are undefined"
        )
    sod_axial_mm = float(axis @ (np.asarray(scene.center(), dtype=np.float64) - source))

    if config.bin_anchor == "fixed":
        assert config.bin_range_mm is not None  # guaranteed by MPIConfig.__post_init__
        z_near, z_far = (float(v) for v in config.bin_range_mm)
    else:
        z_near, z_far = _adaptive_span(scene, source, axis)

    if z_far - z_near <= AXIAL_EPS_MM:
        raise ValueError(
            f"the bin range [{z_near:.3f}, {z_far:.3f}] mm has no axial extent; "
            "the scene has no renderable geometry, or it is a single plane"
        )
    if z_near >= sid_axial_mm:
        raise ValueError(
            f"the bin range starts at {z_near:.1f} mm but the detector is at "
            f"{sid_axial_mm:.1f} mm along the axis; every plane would be behind the detector"
        )

    edges = np.linspace(z_near, z_far, int(config.n_planes) + 1, dtype=np.float64)
    return MPIBins(
        axis_world=axis,
        source_world=source,
        z_edges_mm=edges,
        sid_axial_mm=sid_axial_mm,
        sod_axial_mm=sod_axial_mm,
    )


def _adaptive_span(
    scene: Scene, source: NDArray[np.float64], axis: NDArray[np.float64]
) -> tuple[float, float]:
    """Axial ``(z_near, z_far)`` covering every renderable mesh and volume."""
    nodes = [*scene.renderable_meshes, *scene.renderable_volumes]
    if not nodes:
        raise ValueError(
            "bin_anchor='adaptive' needs renderable geometry to span. Add a mesh or a "
            "volume, or use bin_anchor='fixed' with an explicit bin_range_mm."
        )
    z_min = np.inf
    z_max = -np.inf
    for node in nodes:
        lo, hi = node.bounds_world()
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        z = (corners - source) @ axis
        z_min = min(z_min, float(z.min()))
        z_max = max(z_max, float(z.max()))
    if z_min <= AXIAL_EPS_MM:
        raise ValueError(
            f"renderable geometry reaches {z_min:.3f} mm from the source along the central "
            "axis -- it straddles or lies behind the focal spot, so plane magnification "
            "is undefined. Move the geometry downstream of the source."
        )
    return z_min, z_max


def mu_over_rho_at(materials: MaterialDatabase, e_eff_kev: float) -> NDArray[np.float64]:
    """``(M,)`` mass attenuation coefficients [cm^2/g] at ``e_eff_kev``.

    Interpolated linearly on the shipped NIST-derived 1 keV grid (``INV-07``: the values
    come from the tables, never from a literal). Linear interpolation across an absorption
    edge is wrong in the same way and to the same degree that the 1 keV grid itself is --
    see ``docs/limitations.md`` section 9 -- so an ``E_eff`` chosen within a keV of a K
    edge inherits that error.
    """
    from xraysim.core.units import ENERGY_GRID_KEV

    table = materials.mu_over_rho_matrix()
    if table.size == 0:
        return np.zeros(0, dtype=np.float64)
    grid = np.asarray(ENERGY_GRID_KEV, dtype=np.float64)
    return np.asarray([np.interp(float(e_eff_kev), grid, row) for row in table], dtype=np.float64)


def collapse_material_planes(
    lambda_bins: NDArray[np.float32], mu_over_rho: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Collapse ``(H, W, M, K)`` mass thickness to ``(K, H, W)`` log-attenuation.

    ``ell_k = sum_m (mu/rho)_m(E_eff) * Lambda_{m,k}``. A linear map over the material
    axis, so ``sum_k ell_k`` equals the same map applied to ``sum_k Lambda_{m,k}`` -- the
    sum constraint survives the collapse exactly.
    """
    if lambda_bins.ndim != 4:
        raise ValueError(f"lambda_bins must be (H, W, M, K); got shape {lambda_bins.shape}")
    n_materials = lambda_bins.shape[2]
    if mu_over_rho.shape != (n_materials,):
        raise ValueError(
            f"mu_over_rho has shape {mu_over_rho.shape}, expected ({n_materials},) to match "
            "the material axis of lambda_bins"
        )
    # (H, W, M, K) x (M,) -> (H, W, K) -> (K, H, W)
    ell_hwk = np.einsum("hwmk,m->hwk", lambda_bins.astype(np.float64), mu_over_rho)
    return np.ascontiguousarray(np.transpose(ell_hwk, (2, 0, 1)))


@dataclass
class MPIResult:
    """One rendered Multi-Plane Image.

    Attributes
    ----------
    planes
        ``(K, H, W)`` per-plane log-attenuation at ``E_eff``. Summing over ``K`` gives
        :attr:`carrier` exactly.
    carrier
        ``(H, W)`` monochromatic radiograph ``X_eff``, defined as ``planes.sum(axis=0)``
        so that a consumer's reconstruction is exact by construction.
    carrier_reference
        ``(H, W)`` the same quantity collapsed from the **unbinned** ``Lambda``. Never
        equal to ``carrier`` by construction, which is what makes it a usable check.
    condition
        ``(H, W)`` image the planes are paired with. The full polychromatic render in
        ``poly_split``; the carrier itself in ``mono_consistent``.
    lambda_planes
        ``(M, K, H, W)`` per-material mass thickness, only when
        ``MPIConfig.store_material_planes`` is set.
    """

    planes: NDArray[np.float64]
    carrier: NDArray[np.float64]
    carrier_reference: NDArray[np.float64]
    condition: NDArray[np.float64]
    bins: MPIBins
    e_eff_kev: float
    e_eff_source: str
    carrier_mode: str
    material_names: list[str] = field(default_factory=list)
    lambda_planes: NDArray[np.float32] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def _residual(self) -> dict[str, float]:
        """Binning error against the independently collapsed reference."""
        diff = np.abs(self.planes.sum(axis=0) - self.carrier_reference)
        scale = float(np.abs(self.carrier_reference).max())
        max_abs = float(diff.max()) if diff.size else 0.0
        return {
            "max_abs": max_abs,
            "rms": float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0,
            "max_rel": max_abs / scale if scale > 0.0 else 0.0,
        }

    @property
    def n_planes(self) -> int:
        """Number of planes ``K``."""
        return int(self.planes.shape[0])

    @property
    def shape_hw(self) -> tuple[int, int]:
        """Image shape ``(H, W)``."""
        return (int(self.planes.shape[1]), int(self.planes.shape[2]))

    @property
    def plane_depths_mm(self) -> NDArray[np.float64]:
        """``(K,)`` signed plane offsets from the isocenter."""
        return self.bins.zeta_mm

    @property
    def plane_magnification(self) -> NDArray[np.float64]:
        """``(K,)`` per-plane magnification."""
        return self.bins.magnification

    def sum_residual(self) -> dict[str, float]:
        """How far ``sum_k planes`` is from an independently computed ``X_eff``.

        The one-number correctness check for the whole feature, and the reason it is
        measured against :attr:`carrier_reference` rather than against :attr:`carrier`:
        ``carrier`` *is* ``planes.sum(axis=0)``, so comparing the two would be a tautology
        that passes however wrong the binning is. The reference collapses the **unbinned**
        ``Lambda`` at the same energy, so the residual is exactly the error the depth
        partition introduced -- which is the claim being made.
        """
        return dict(self._residual)

    def to_dict(self) -> dict[str, Any]:
        """Sidecar form: the plane table plus how the energy and the span were chosen."""
        return {
            "carrier_mode": self.carrier_mode,
            "e_eff_kev": self.e_eff_kev,
            "e_eff_source": self.e_eff_source,
            "material_names": list(self.material_names),
            "store_material_planes": self.lambda_planes is not None,
            "sum_constraint_residual": self.sum_residual(),
            "excluded_from_planes": [
                "scatter",
                "quantum_noise",
                "electronic_noise",
                "detector_mtf",
                "anti_scatter_grid",
                "postprocessing",
            ],
            **self.bins.to_dict(),
            **self.metadata,
        }


def build_mpi(
    lambda_bins: NDArray[np.float32],
    lambda_total: NDArray[np.float32],
    bins: MPIBins,
    materials: MaterialDatabase,
    config: MPIConfig,
    *,
    e_eff_kev: float,
    e_eff_source: str,
    condition: NDArray[np.float64] | None = None,
) -> MPIResult:
    """Collapse a binned Pass-A buffer into planes, a carrier and a condition image.

    Parameters
    ----------
    lambda_bins
        ``(H, W, M, K)`` mass thickness per material per plane, straight from Pass A.
    lambda_total
        ``(H, W, M)`` unbinned mass thickness from the same pass, used only to compute an
        independent ``X_eff`` for the sum-constraint check.
    condition
        The polychromatic render, required for ``carrier_mode="poly_split"`` and ignored
        for ``"mono_consistent"``.

    Notes
    -----
    Nothing in this function has access to scatter, noise or the detector chain, which is
    how the guarantee that none of them reach a plane is enforced structurally rather than
    by convention.
    """
    mu = mu_over_rho_at(materials, e_eff_kev)
    planes = collapse_material_planes(lambda_bins, mu)
    # Exact by construction: a consumer who sums the planes gets the carrier back with no
    # residual at all. The honest error measurement is against `reference` below.
    carrier = planes.sum(axis=0)
    reference = np.einsum("hwm,m->hw", np.asarray(lambda_total, dtype=np.float64), mu)

    if config.carrier_mode == "mono_consistent":
        # The delivered image *is* X_eff, so the sum constraint holds against the very
        # array a consumer pairs with the planes -- not merely against an intermediate.
        paired = carrier
    else:
        if condition is None:
            raise ValueError(
                "carrier_mode='poly_split' needs the polychromatic render as `condition`"
            )
        paired = np.asarray(condition, dtype=np.float64)
        if paired.shape != carrier.shape:
            raise ValueError(
                f"condition image has shape {paired.shape} but the carrier is "
                f"{carrier.shape}; they must come from the same render"
            )

    result = MPIResult(
        planes=planes,
        carrier=carrier,
        carrier_reference=reference,
        condition=paired,
        bins=bins,
        e_eff_kev=float(e_eff_kev),
        e_eff_source=e_eff_source,
        carrier_mode=config.carrier_mode,
        material_names=list(materials.names),
        lambda_planes=(
            np.ascontiguousarray(np.transpose(lambda_bins, (2, 3, 0, 1)))
            if config.store_material_planes
            else None
        ),
    )

    residual = result.sum_residual()
    logger.info(
        "MPI: %d planes over %.1f mm (m = %.3f..%.3f) at E_eff = %.2f keV (%s), "
        "sum residual %.3e relative",
        bins.n_planes,
        bins.thickness_mm,
        float(bins.magnification.min()),
        float(bins.magnification.max()),
        e_eff_kev,
        e_eff_source,
        residual["max_rel"],
    )
    return result
