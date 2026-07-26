r"""The heel effect (specification section 2.3).

X-rays are produced at a depth inside the anode and must escape through the anode
material. The escape path length depends on the emission angle, so the beam is attenuated
more toward the anode side of the field. The model is parametric and physically grounded
rather than tabulated:

.. math::
   d(\theta) &= \frac{t_f}{\sin(\alpha - \theta)} \\
   T_{\rm heel}(E, \theta) &= \exp\!\big(-(\mu/\rho)_W(E)\,\rho_W\,[\,d(\theta) - d(0)\,]\big)

where :math:`\alpha` is the anode angle and :math:`t_f` is an effective electron
penetration depth into the target. :math:`\theta` is measured in the anode-cathode plane,
positive toward the anode.

**The heel effect hardens the beam.** :math:`T_{\rm heel}` is energy dependent, so the
anode side of the field is not merely dimmer, it is also more penetrating. A naive
multiplicative intensity ramp misses this entirely. That is why this belongs in Pass B,
evaluated per energy bin, rather than as a post-multiply on the final image.

The user-facing parameter is **"anode-side intensity at field edge (%)"** (default 75%);
:math:`t_f` is solved for numerically at configuration time by :func:`solve_t_f`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.units import ENERGY_GRID_KEV, mass_thickness
from xraysim.materials.material import Material
from xraysim.materials.presets import get_preset

__all__ = ["heel_angles_for_detector", "heel_transmission", "solve_t_f"]

logger = get_logger(__name__)

MIN_ESCAPE_ANGLE_RAD = np.radians(0.25)
"""Below this the escape path diverges; the field is clipped by the anode itself."""


def _escape_depth(
    theta_rad: NDArray[np.float64], alpha_rad: float, t_f_mm: float
) -> NDArray[np.float64]:
    """Path length [mm] through the anode for emission angle ``theta``."""
    denom = np.sin(np.maximum(alpha_rad - theta_rad, MIN_ESCAPE_ANGLE_RAD))
    return t_f_mm / denom


def heel_transmission(
    theta_rad: NDArray[np.float64],
    *,
    anode_angle_rad: float,
    t_f_mm: float,
    energies_kev: NDArray[np.float64] | None = None,
    anode_material: str = "Tungsten",
) -> NDArray[np.float64]:
    r"""Energy- and angle-dependent anode self-attenuation.

    Parameters
    ----------
    theta_rad
        Emission angles in the anode-cathode plane, positive toward the anode.
    anode_angle_rad
        Anode inclination :math:`\alpha`.
    t_f_mm
        Effective electron penetration depth. Use :func:`solve_t_f` to obtain it from the
        user-facing edge-intensity parameter.
    energies_kev
        Defaults to the canonical 1 keV grid.

    Returns
    -------
    ``(n_theta, n_energies)`` transmission, normalised to 1 on the central axis.
    """
    energies = ENERGY_GRID_KEV if energies_kev is None else np.asarray(energies_kev, np.float64)
    theta = np.atleast_1d(np.asarray(theta_rad, dtype=np.float64))

    anode: Material = get_preset(anode_material)
    from xraysim.materials.xcom import mu_over_rho_compound

    mu_rho = mu_over_rho_compound(anode.composition, energies)  # (n_E,)

    d_theta = _escape_depth(theta, anode_angle_rad, t_f_mm)  # (n_theta,)
    d_zero = float(_escape_depth(np.zeros(1), anode_angle_rad, t_f_mm)[0])
    extra_mm = d_theta - d_zero  # relative to the central ray

    # lambda = rho * L / 10, via the one blessed conversion helper.
    lam = mass_thickness(float(anode.density), extra_mm)  # (n_theta,)
    return np.exp(-lam[:, None] * mu_rho[None, :])


def solve_t_f(
    *,
    anode_angle_rad: float,
    edge_angle_rad: float,
    edge_intensity_fraction: float,
    energies_kev: NDArray[np.float64] | None = None,
    weights: NDArray[np.float64] | None = None,
    anode_material: str = "Tungsten",
) -> float:
    r"""Solve for the effective penetration depth :math:`t_f` [mm].

    Finds the :math:`t_f` for which the *spectrum-weighted* transmission at the anode-side
    field edge equals ``edge_intensity_fraction`` (the UI parameter, default 0.75).

    Parameters
    ----------
    edge_angle_rad
        Emission angle of the anode-side field edge, positive toward the anode.
    weights
        Spectral weights used to collapse the energy axis (typically the filtered
        fluence, optionally energy-weighted). Defaults to uniform.

    Notes
    -----
    Monotone in :math:`t_f`, so bisection converges unconditionally. Solved once at
    configuration time, not per frame.
    """
    energies = ENERGY_GRID_KEV if energies_kev is None else np.asarray(energies_kev, np.float64)
    w = np.ones_like(energies) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = w.sum()
    if w_sum <= 0:
        w = np.ones_like(energies)
        w_sum = w.sum()

    if not (0.0 < edge_intensity_fraction < 1.0):
        raise ValueError(
            f"edge_intensity_fraction must be in (0, 1), got {edge_intensity_fraction}"
        )
    if edge_angle_rad <= 0.0:
        raise ValueError("edge_angle_rad must be positive (toward the anode)")

    theta = np.array([edge_angle_rad], dtype=np.float64)

    def transmitted(t_f: float) -> float:
        t = heel_transmission(
            theta,
            anode_angle_rad=anode_angle_rad,
            t_f_mm=t_f,
            energies_kev=energies,
            anode_material=anode_material,
        )[0]
        return float((t * w).sum() / w_sum)

    lo, hi = 0.0, 1e-3
    # Grow the bracket until the edge is dimmer than requested.
    for _ in range(80):
        if transmitted(hi) <= edge_intensity_fraction:
            break
        hi *= 1.6
    else:  # pragma: no cover - defensive
        logger.warning(
            "could not bracket t_f for edge fraction %.3f at anode angle %.1f deg; "
            "heel effect will be weaker than requested",
            edge_intensity_fraction,
            np.degrees(anode_angle_rad),
        )
        return hi

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if transmitted(mid) > edge_intensity_fraction:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    return 0.5 * (lo + hi)


def heel_angles_for_detector(
    pixel_positions_mm: NDArray[np.float64],
    source_position_mm: NDArray[np.float64],
    central_axis: NDArray[np.float64],
    anode_cathode_axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Emission angle of each detector pixel in the anode-cathode plane.

    Parameters
    ----------
    pixel_positions_mm
        ``(..., 3)`` world-space pixel centres.
    source_position_mm
        Focal spot position.
    central_axis
        Unit central-axis direction.
    anode_cathode_axis
        Unit vector in the anode-cathode plane, pointing **toward the anode**.

    Returns
    -------
    Angles [rad], positive toward the anode.
    """
    d = np.asarray(pixel_positions_mm, dtype=np.float64) - np.asarray(
        source_position_mm, dtype=np.float64
    )
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
    axis = np.asarray(central_axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    ac = np.asarray(anode_cathode_axis, dtype=np.float64)
    # Orthogonalise the anode-cathode axis against the central axis.
    ac = ac - np.dot(ac, axis) * axis
    ac = ac / max(float(np.linalg.norm(ac)), 1e-12)
    return np.arctan2(d @ ac, d @ axis)
