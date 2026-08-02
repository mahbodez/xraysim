"""Warp kernels for the geometry pass (specification sections 5.3, 6.4, 6.5).

This module contains the only performance-critical code in the project. Everything here
computes **mass thickness** and nothing else -- no attenuation coefficients, no energies,
no intensities. That separation is the two-pass architecture of section 0.2.

There are two kernels, each with one responsibility (section 17):

:func:`mesh_all_hits_kernel`
    Per ray, collect every intersection with every mesh object, sort them by distance,
    and sweep the resulting intervals resolving overlaps by integer priority. Also writes
    the sorted hit list to scratch memory so the volume kernel can reuse it.

:func:`volume_march_kernel`
    Per ray, fixed-step march through one voxel volume, skipping samples that a
    higher-priority mesh interval already accounted for (section 6.5).

Design notes that are not obvious from the code
-----------------------------------------------
*Rays are transformed into object space, not geometry into world space.* The ray
parameter ``t`` is preserved exactly by an affine map, so as long as the **world**
direction is unit length, every ``t`` in this file is a distance in world millimetres --
even inside a scaled object's local frame. This is what lets mesh hits and volume samples
share one monotone parameterisation, which section 6.5 requires.

*Hit records live in global scratch memory, not in registers.* Warp has no dynamic local
arrays, and a 64-entry per-thread array would destroy occupancy. The renderer therefore
processes rays in chunks so the scratch stays bounded (see ``pass_geometry.py``).

*Entering/exiting is decided from the face normal*, not from Warp's ``query.sign``, whose
value is a winding count rather than a +/-1 orientation flag.
"""

from __future__ import annotations

import warp as wp

__all__ = [
    "EPS_ABS_MM",
    "EPS_REL",
    "MAX_HITS",
    "MAX_OBJECTS",
    "mesh_all_hits_kernel",
    "volume_march_kernel",
]

# ---------------------------------------------------------------------------- constants
MAX_HITS = wp.constant(64)
"""Section 6.4: per-ray hit capacity. Exceeding it sets the overflow AOV; it is never
silently truncated, because a truncated ray produces a physically wrong but entirely
plausible-looking pixel -- the worst failure mode for a research tool."""

MAX_OBJECTS = wp.constant(64)
"""Capacity of the per-ray depth-counter scratch."""

EPS_ABS_MM = wp.constant(1.0e-4)
"""Section 6.4: absolute advance past a hit, in mm."""

EPS_REL = wp.constant(1.0e-6)
"""Section 6.4: relative advance past a hit."""

VACUUM = wp.constant(-1)
"""Sentinel object index meaning "no object contains this point"."""


@wp.func
def _advance_eps(t: float) -> float:
    """Distance to step past a hit before querying again (section 6.4)."""
    return wp.max(EPS_ABS_MM, EPS_REL * wp.abs(t))


@wp.func
def _accumulate_bins(
    lambda_bins: wp.array2d(dtype=wp.float32),
    ray: int,
    mat: int,
    n_bins: int,
    density: float,
    t_a: float,
    t_b: float,
    t_bin0: float,
    dt_bin: float,
):
    """Distribute a uniform-density segment across the MPI depth planes.

    Each piece is accumulated as ``density * sub_segment / 10`` -- the *same* expression,
    in the same order, that the caller uses for the whole segment. Splitting at the
    analytic plane crossings makes ``sum_k Lambda_{m,k} == Lambda_m`` hold because the
    pieces are a partition of the segment, not samples of it. Interior boundaries cancel
    exactly: consecutive plane crossings lie within a factor of two of each other at any
    realistic SID, so Sterbenz's lemma makes each ``e_{k+1} - e_k`` exact even in float32.

    The buffer is float32, like ``lambda_buf``. Accumulating it in float64 was tried and
    changed the measured residual by not one bit, while costing 30% of the pass and double
    the device scratch: the error this feature can incur is set by the boundary expression
    above and by ``Lambda``'s own float32 accumulation, not by the width of this sum.

    ``t_bin0`` and ``dt_bin`` are the first plane boundary and the boundary spacing
    expressed in the ray's own parameter -- ``z_near / d_z`` and ``dz / d_z``. Uniform
    ``z`` spacing stays uniform in ``t`` for a given ray, so the bin index is one division
    rather than a search. Non-uniform spacing (``equal_mass``) would need an edge array
    and a search here instead.

    **The outer two planes are half-spaces, not slabs.** Plane 0 extends to ``-inf`` and
    plane ``K-1`` to ``+inf``, so every unit of mass on the ray lands in exactly one plane
    and ``sum_k Lambda_{m,k} == Lambda_m`` holds unconditionally -- for a fixed span that
    does not cover the object, and for the volume march's last sample, whose segment
    ``[t, t + dt]`` legitimately overhangs the volume's exit. Dropping that mass instead
    would put a silent, configuration-dependent hole in the feature's headline guarantee.
    The cost is that a ``bin_anchor="fixed"`` span narrower than the anatomy piles the
    excess into its end planes; the facade reports end-plane occupancy so that cannot pass
    unnoticed.

    ``n_bins == 0`` disables the whole path, which is how an ordinary render pays nothing
    for this beyond one predictable branch.
    """
    if n_bins > 0 and dt_bin > 0.0 and t_b > t_a:
        k0 = wp.clamp(int(wp.floor((t_a - t_bin0) / dt_bin)), 0, n_bins - 1)
        k1 = wp.clamp(int(wp.floor((t_b - t_bin0) / dt_bin)), 0, n_bins - 1)
        for k in range(k0, k1 + 1):
            # Both boundaries come from the SAME expression form, so the value this
            # iteration uses for e1 is bit-identical to the one the next uses for e0.
            # Writing e1 = e0 + dt_bin instead leaves them a rounding apart, which opens a
            # ~1e-4 mm gap or overlap at every boundary; measured over 8 planes that put
            # the sum constraint at 2.2e-6 relative, twice the tolerance it claims.
            e0 = t_bin0 + dt_bin * float(k)
            e1 = t_bin0 + dt_bin * float(k + 1)
            if k == 0:
                e0 = -1.0e30
            if k == n_bins - 1:
                e1 = 1.0e30
            a = wp.max(t_a, e0)
            b = wp.min(t_b, e1)
            if b > a:
                lambda_bins[ray, mat * n_bins + k] += density * (b - a) / 10.0


@wp.func
def _sample_density_trilinear(
    density: wp.array3d(dtype=wp.float16),
    nz: int,
    ny: int,
    nx: int,
    gx: float,
    gy: float,
    gz: float,
) -> float:
    """Trilinear density sample at continuous voxel coordinates.

    Warp exposes no hardware texture filtering, so this is eight explicit fetches
    (section 13.3 risk 2). Coordinates are voxel-centre based: ``gx = 0`` is the centre of
    voxel 0. Out-of-range coordinates clamp, which makes the volume's exterior equal to
    its boundary value -- callers must therefore restrict the march to the AABB.
    """
    x0 = int(wp.floor(gx))
    y0 = int(wp.floor(gy))
    z0 = int(wp.floor(gz))
    fx = gx - float(x0)
    fy = gy - float(y0)
    fz = gz - float(z0)

    x1 = wp.clamp(x0 + 1, 0, nx - 1)
    y1 = wp.clamp(y0 + 1, 0, ny - 1)
    z1 = wp.clamp(z0 + 1, 0, nz - 1)
    x0 = wp.clamp(x0, 0, nx - 1)
    y0 = wp.clamp(y0, 0, ny - 1)
    z0 = wp.clamp(z0, 0, nz - 1)

    c000 = wp.float32(density[z0, y0, x0])
    c100 = wp.float32(density[z0, y0, x1])
    c010 = wp.float32(density[z0, y1, x0])
    c110 = wp.float32(density[z0, y1, x1])
    c001 = wp.float32(density[z1, y0, x0])
    c101 = wp.float32(density[z1, y0, x1])
    c011 = wp.float32(density[z1, y1, x0])
    c111 = wp.float32(density[z1, y1, x1])

    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fz) + c1 * fz


@wp.func
def _slab_intersect(origin: wp.vec3, direction: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> wp.vec2:
    """Slab-method AABB intersection; returns ``(t_enter, t_exit)``, empty if exit < enter.

    A zero direction component is handled by the infinities that ``1/0`` produces, which
    compare correctly against the slab bounds -- the standard branchless formulation.
    """
    t0 = -1.0e30
    t1 = 1.0e30
    for axis in range(3):
        d = direction[axis]
        o = origin[axis]
        if wp.abs(d) < 1.0e-20:
            if o < lo[axis] or o > hi[axis]:
                return wp.vec2(1.0, -1.0)  # parallel and outside: empty
        else:
            inv = 1.0 / d
            ta = (lo[axis] - o) * inv
            tb = (hi[axis] - o) * inv
            if ta > tb:
                tmp = ta
                ta = tb
                tb = tmp
            t0 = wp.max(t0, ta)
            t1 = wp.min(t1, tb)
    return wp.vec2(t0, t1)


@wp.kernel
def mesh_all_hits_kernel(
    # --- ray definition -------------------------------------------------------
    ray_origins: wp.array(dtype=wp.vec3),
    ray_targets: wp.array(dtype=wp.vec3),
    origin_is_per_ray: int,
    # --- mesh objects ---------------------------------------------------------
    mesh_ids: wp.array(dtype=wp.uint64),
    mesh_inv_xform: wp.array(dtype=wp.mat44),
    mesh_material: wp.array(dtype=wp.int32),
    mesh_priority: wp.array(dtype=wp.int32),
    mesh_density: wp.array(dtype=wp.float32),
    mesh_watertight: wp.array(dtype=wp.int32),
    n_meshes: int,
    # --- scratch (persisted for the volume kernel) ----------------------------
    hits_t: wp.array2d(dtype=wp.float32),
    hits_obj: wp.array2d(dtype=wp.int32),
    hits_sign: wp.array2d(dtype=wp.int32),
    hits_count: wp.array(dtype=wp.int32),
    depth: wp.array2d(dtype=wp.int32),
    # --- outputs --------------------------------------------------------------
    lambda_buf: wp.array2d(dtype=wp.float32),
    depth_first: wp.array(dtype=wp.float32),
    depth_weighted: wp.array(dtype=wp.float32),
    object_id: wp.array(dtype=wp.int32),
    overflow: wp.array(dtype=wp.uint8),
    path_length: wp.array(dtype=wp.float32),
    n_materials: int,
    # --- MPI depth binning (n_bins == 0 disables) ------------------------------
    lambda_bins: wp.array2d(dtype=wp.float32),
    bin_axis: wp.vec3,
    bin_z_near: float,
    bin_dz: float,
    n_bins: int,
):
    """All-hits traversal with a sorted interval sweep (section 6.4).

    Accumulates ``Lambda[material] += rho * segment_length / 10`` for the highest-priority
    object containing each segment, and writes the sorted hit list to scratch.

    When ``n_bins > 0`` the same segment is additionally partitioned across the MPI depth
    planes (:func:`_accumulate_bins`). The partition happens **inside** the priority sweep,
    after the winning object for the interval has been resolved, so mesh/volume priority
    compositing is respected per plane -- an implant lands in the plane it occupies, not in
    whichever plane the volume it displaces would have put it.
    """
    ray = wp.tid()

    origin = ray_origins[0]
    if origin_is_per_ray == 1:
        origin = ray_origins[ray]
    target = ray_targets[ray]

    delta = target - origin
    total_len = wp.length(delta)
    if total_len < 1.0e-9:
        hits_count[ray] = 0
        return
    direction = delta / total_len  # unit in WORLD space: t is a world-mm distance

    t_near = 0.0
    t_far = total_len

    # Analytic plane crossings: the planes are z = z_k from the source along `bin_axis`,
    # so a ray with axial component d_z crosses them at t_k = z_k / d_z. Uniform in z
    # implies uniform in t for this ray, hence one origin and one spacing.
    t_bin0 = float(0.0)
    dt_bin = float(0.0)
    if n_bins > 0:
        d_z = wp.dot(direction, bin_axis)
        if d_z > 1.0e-9:
            t_bin0 = bin_z_near / d_z
            dt_bin = bin_dz / d_z

    # ---------------------------------------------------------------- gather hits
    count = int(0)
    overflowed = int(0)

    for obj in range(n_meshes):
        inv = mesh_inv_xform[obj]
        # Affine map preserves the ray parameter, so t stays in world millimetres even
        # though the local direction is not unit length under a scaled transform.
        o4 = inv * wp.vec4(origin[0], origin[1], origin[2], 1.0)
        d4 = inv * wp.vec4(direction[0], direction[1], direction[2], 0.0)
        o_local = wp.vec3(o4[0], o4[1], o4[2])
        d_local = wp.vec3(d4[0], d4[1], d4[2])

        t = t_near
        for _ in range(MAX_HITS + 1):
            if t >= t_far:
                break
            start = o_local + d_local * t
            query = wp.mesh_query_ray(mesh_ids[obj], start, d_local, t_far - t)
            if not query.result:
                break
            t_hit = t + query.t

            if count >= MAX_HITS:
                overflowed = 1
                break

            # +1 entering, -1 exiting. Derived from the face normal because Warp's
            # query.sign is a winding count, not an orientation flag.
            facing = wp.dot(query.normal, d_local)
            s = int(1)
            if facing > 0.0:
                s = -1

            hits_t[ray, count] = float(t_hit)
            hits_obj[ray, count] = obj
            hits_sign[ray, count] = s
            count += 1

            t = t_hit + _advance_eps(t_hit)

        if overflowed == 1:
            break

    hits_count[ray] = count
    if overflowed == 1:
        overflow[ray] = wp.uint8(1)

    # ---------------------------------------------------------------- sort by t
    # Insertion sort: k <= MAX_HITS and the list is usually nearly sorted already,
    # because hits are generated per object in increasing t.
    for i in range(1, count):
        kt = hits_t[ray, i]
        ko = hits_obj[ray, i]
        ks = hits_sign[ray, i]
        j = i - 1
        while j >= 0 and hits_t[ray, j] > kt:
            hits_t[ray, j + 1] = hits_t[ray, j]
            hits_obj[ray, j + 1] = hits_obj[ray, j]
            hits_sign[ray, j + 1] = hits_sign[ray, j]
            j -= 1
        hits_t[ray, j + 1] = kt
        hits_obj[ray, j + 1] = ko
        hits_sign[ray, j + 1] = ks

    # ---------------------------------------------------------------- sweep
    for obj in range(n_meshes):
        depth[ray, obj] = 0

    first_hit = float(-1.0)
    first_obj = int(-1)
    weighted_sum = float(0.0)
    weight_total = float(0.0)
    geometric_path = float(0.0)

    for i in range(count):
        t_i = hits_t[ray, i]

        # Contribution of the interval [t_{i-1}, t_i] is accounted for before the state
        # changes at t_i, so the winner used is the one that held across the interval.
        if i > 0:
            t_prev = hits_t[ray, i - 1]
            seg = t_i - t_prev
            if seg > 0.0:
                winner = int(VACUUM)
                best_priority = int(-2147483648)
                for obj in range(n_meshes):
                    if depth[ray, obj] > 0 and mesh_priority[obj] > best_priority:
                        best_priority = mesh_priority[obj]
                        winner = obj
                if winner >= 0:
                    mat = mesh_material[winner]
                    if mat >= 0 and mat < n_materials:
                        # lambda = rho [g/cm^3] * L [mm] / 10  (units.mass_thickness)
                        contrib = mesh_density[winner] * seg / 10.0
                        lambda_buf[ray, mat] += contrib
                        _accumulate_bins(
                            lambda_bins,
                            ray,
                            mat,
                            n_bins,
                            mesh_density[winner],
                            t_prev,
                            t_i,
                            t_bin0,
                            dt_bin,
                        )
                        weighted_sum += contrib * (0.5 * (t_prev + t_i))
                        weight_total += contrib
                        geometric_path += seg

        obj_i = hits_obj[ray, i]
        s_i = hits_sign[ray, i]
        if s_i > 0:
            depth[ray, obj_i] += 1
            if first_obj < 0:
                first_obj = obj_i
                first_hit = t_i
        else:
            # Robust fallback (section 6.4): a non-watertight mesh can produce an exit
            # with no matching entry. Clamping at zero ignores it rather than letting the
            # counter go negative and invert the inside test for the rest of the ray.
            if depth[ray, obj_i] > 0:
                depth[ray, obj_i] -= 1
            elif mesh_watertight[obj_i] == 0:
                pass  # unmatched exit on a known-open mesh: expected, already logged

    # Force-close any interval still open at t_far (section 6.4 robust fallback).
    if count > 0:
        winner = int(VACUUM)
        best_priority = int(-2147483648)
        for obj in range(n_meshes):
            if depth[ray, obj] > 0 and mesh_priority[obj] > best_priority:
                best_priority = mesh_priority[obj]
                winner = obj
        if winner >= 0:
            seg = t_far - hits_t[ray, count - 1]
            if seg > 0.0 and mesh_watertight[winner] == 0:
                mat = mesh_material[winner]
                if mat >= 0 and mat < n_materials:
                    contrib = mesh_density[winner] * seg / 10.0
                    lambda_buf[ray, mat] += contrib
                    _accumulate_bins(
                        lambda_bins,
                        ray,
                        mat,
                        n_bins,
                        mesh_density[winner],
                        hits_t[ray, count - 1],
                        t_far,
                        t_bin0,
                        dt_bin,
                    )
                    weight_total += contrib
                    weighted_sum += contrib * (0.5 * (hits_t[ray, count - 1] + t_far))
                    geometric_path += seg

    depth_first[ray] = first_hit
    object_id[ray] = first_obj
    path_length[ray] = geometric_path
    if weight_total > 0.0:
        depth_weighted[ray] = weighted_sum / weight_total


@wp.kernel
def volume_march_kernel(
    # --- ray definition -------------------------------------------------------
    ray_origins: wp.array(dtype=wp.vec3),
    ray_targets: wp.array(dtype=wp.vec3),
    origin_is_per_ray: int,
    # --- volume ---------------------------------------------------------------
    density: wp.array3d(dtype=wp.float16),
    material: wp.array3d(dtype=wp.uint8),
    inv_xform: wp.mat44,
    vol_origin: wp.vec3,
    vol_spacing: wp.vec3,
    vol_priority: int,
    step_mm: float,
    jitter_seed: int,
    # --- mesh scratch from mesh_all_hits_kernel -------------------------------
    hits_t: wp.array2d(dtype=wp.float32),
    hits_obj: wp.array2d(dtype=wp.int32),
    hits_sign: wp.array2d(dtype=wp.int32),
    hits_count: wp.array(dtype=wp.int32),
    depth: wp.array2d(dtype=wp.int32),
    mesh_priority: wp.array(dtype=wp.int32),
    n_meshes: int,
    # --- outputs --------------------------------------------------------------
    lambda_buf: wp.array2d(dtype=wp.float32),
    depth_first: wp.array(dtype=wp.float32),
    depth_weighted: wp.array(dtype=wp.float32),
    object_id: wp.array(dtype=wp.int32),
    path_length: wp.array(dtype=wp.float32),
    volume_object_id: int,
    n_materials: int,
    # --- MPI depth binning (n_bins == 0 disables) ------------------------------
    lambda_bins: wp.array2d(dtype=wp.float32),
    bin_axis: wp.vec3,
    bin_z_near: float,
    bin_dz: float,
    n_bins: int,
):
    """Fixed-step ray march with mesh-volume compositing (sections 5.3 and 6.5).

    The march step is ``0.5 x min(voxel spacing)`` with a per-pixel jittered start offset,
    which converts the regular banding of a fixed-step integrator into high-frequency
    noise that the eye reads as texture rather than as structure.

    Compositing: a moving pointer walks the (already sorted) mesh hit list in lockstep
    with the march, so deciding whether a sample lies inside a higher-priority mesh
    interval is amortised O(1) per sample rather than O(number of hits).

    MPI binning treats each sample as the segment ``[t, t + dt]`` it already integrates
    over -- the same left-rectangle rule, partitioned. A sample straddling a plane
    boundary is split at it rather than being assigned wholesale to the plane its sample
    point happens to land in, which removes a +/- dt/2 quantisation from the plane
    profiles at no cost to additivity.
    """
    ray = wp.tid()

    origin = ray_origins[0]
    if origin_is_per_ray == 1:
        origin = ray_origins[ray]
    target = ray_targets[ray]

    delta = target - origin
    total_len = wp.length(delta)
    if total_len < 1.0e-9:
        return
    direction = delta / total_len

    o4 = inv_xform * wp.vec4(origin[0], origin[1], origin[2], 1.0)
    d4 = inv_xform * wp.vec4(direction[0], direction[1], direction[2], 0.0)
    o_local = wp.vec3(o4[0], o4[1], o4[2])
    d_local = wp.vec3(d4[0], d4[1], d4[2])

    nz = density.shape[0]
    ny = density.shape[1]
    nx = density.shape[2]

    # AABB measured from voxel faces: the origin is the centre of voxel 0.
    lo = wp.vec3(
        vol_origin[0] - 0.5 * vol_spacing[0],
        vol_origin[1] - 0.5 * vol_spacing[1],
        vol_origin[2] - 0.5 * vol_spacing[2],
    )
    hi = wp.vec3(
        lo[0] + float(nx) * vol_spacing[0],
        lo[1] + float(ny) * vol_spacing[1],
        lo[2] + float(nz) * vol_spacing[2],
    )

    t_bin0 = float(0.0)
    dt_bin = float(0.0)
    if n_bins > 0:
        d_z = wp.dot(direction, bin_axis)
        if d_z > 1.0e-9:
            t_bin0 = bin_z_near / d_z
            dt_bin = bin_dz / d_z

    span = _slab_intersect(o_local, d_local, lo, hi)
    t_enter = wp.max(span[0], 0.0)
    t_exit = wp.min(span[1], total_len)
    if t_exit <= t_enter:
        return

    # Local-space step converted to the world-mm ray parameter. For a rigid transform
    # |d_local| == 1 and dt == step_mm exactly.
    d_local_len = wp.length(d_local)
    if d_local_len < 1.0e-12:
        return
    dt = step_mm / d_local_len

    # Per-pixel jittered start (section 5.3). Deterministic in the ray index and seed, so
    # a fixed noise seed reproduces bit-identical output (validation test V12).
    rng = wp.rand_init(jitter_seed, ray)
    t = t_enter + wp.randf(rng) * dt

    # Reset the mesh depth counters; this kernel re-walks the same sorted hit list.
    n_hits = int(0)
    if n_meshes > 0:
        n_hits = hits_count[ray]
        for obj in range(n_meshes):
            depth[ray, obj] = 0

    hit_ptr = int(0)
    accum_first = float(-1.0)
    weighted_sum = float(0.0)
    weight_total = float(0.0)
    marched = float(0.0)

    while t < t_exit:
        # Advance the mesh pointer so `depth` reflects the state at parameter t.
        while hit_ptr < n_hits and hits_t[ray, hit_ptr] <= t:
            obj_h = hits_obj[ray, hit_ptr]
            if hits_sign[ray, hit_ptr] > 0:
                depth[ray, obj_h] += 1
            elif depth[ray, obj_h] > 0:
                depth[ray, obj_h] -= 1
            hit_ptr += 1

        # Highest-priority mesh containing this sample.
        best_priority = int(-2147483648)
        for obj in range(n_meshes):
            if depth[ray, obj] > 0 and mesh_priority[obj] > best_priority:
                best_priority = mesh_priority[obj]

        # Section 6.5: skip samples a higher-priority mesh already accounted for.
        if best_priority <= vol_priority:
            p = o_local + d_local * t
            gx = (p[0] - vol_origin[0]) / vol_spacing[0]
            gy = (p[1] - vol_origin[1]) / vol_spacing[1]
            gz = (p[2] - vol_origin[2]) / vol_spacing[2]

            in_x = gx >= -0.5 and gx <= float(nx) - 0.5
            in_y = gy >= -0.5 and gy <= float(ny) - 0.5
            in_z = gz >= -0.5 and gz <= float(nz) - 0.5
            if in_x and in_y and in_z:
                rho = _sample_density_trilinear(density, nz, ny, nx, gx, gy, gz)
                if rho > 0.0:
                    # Material by NEAREST NEIGHBOUR while density is trilinear
                    # (section 5.2): interpolating a material index is meaningless, and
                    # interpolating HU first invents a soft-tissue shell at every
                    # lung/bone interface.
                    ix = wp.clamp(int(wp.round(gx)), 0, nx - 1)
                    iy = wp.clamp(int(wp.round(gy)), 0, ny - 1)
                    iz = wp.clamp(int(wp.round(gz)), 0, nz - 1)
                    mat = int(material[iz, iy, ix])
                    if mat >= 0 and mat < n_materials:
                        contrib = rho * dt / 10.0
                        lambda_buf[ray, mat] += contrib
                        _accumulate_bins(
                            lambda_bins,
                            ray,
                            mat,
                            n_bins,
                            rho,
                            t,
                            t + dt,
                            t_bin0,
                            dt_bin,
                        )
                        weighted_sum += contrib * t
                        weight_total += contrib
                        if accum_first < 0.0:
                            accum_first = t
                    marched += dt
        t += dt

    path_length[ray] += marched

    if accum_first >= 0.0:
        existing = depth_first[ray]
        if existing < 0.0 or accum_first < existing:
            depth_first[ray] = accum_first
            object_id[ray] = volume_object_id

    if weight_total > 0.0:
        # Merge with any mesh contribution already present, weighting by mass thickness.
        prev = depth_weighted[ray]
        if prev > 0.0:
            depth_weighted[ray] = 0.5 * (prev + weighted_sum / weight_total)
        else:
            depth_weighted[ray] = weighted_sum / weight_total


@wp.kernel
def spectral_pass_kernel(
    lambda_buf: wp.array2d(dtype=wp.float32),
    mu_over_rho: wp.array2d(dtype=wp.float32),
    fluence: wp.array(dtype=wp.float32),
    energies: wp.array(dtype=wp.float32),
    eta_lut: wp.array2d(dtype=wp.float32),
    cos_index: wp.array(dtype=wp.int32),
    heel_lut: wp.array2d(dtype=wp.float32),
    heel_index: wp.array(dtype=wp.int32),
    use_heel: int,
    geom: wp.array(dtype=wp.float32),
    pixel_area_mm2: float,
    energy_integrating: int,
    n_materials: int,
    n_energies: int,
    # --- outputs ---
    out_signal: wp.array(dtype=wp.float32),
    out_quanta: wp.array(dtype=wp.float32),
    out_energy: wp.array(dtype=wp.float32),
    out_energy_sq: wp.array(dtype=wp.float32),
    out_mean_energy: wp.array(dtype=wp.float32),
    out_primary: wp.array(dtype=wp.float32),
):
    """GPU evaluation of the polychromatic sum (section 2.1).

    One thread per pixel, looping over the energy axis. This is the same arithmetic as
    the NumPy reference in ``pass_spectral.spectral_pass`` -- which remains the
    differentiable path of section 7.6 -- but it keeps the ``(pixels x energies)``
    intermediates in registers instead of materialising them in host memory. At 1024^2
    with ~110 active energy bins that is 115 million values per temporary, and simply
    allocating and streaming those dominates the cost on the CPU.
    """
    pixel = wp.tid()

    g = geom[pixel]
    cos_row = cos_index[pixel]
    heel_row = int(0)
    if use_heel == 1:
        heel_row = heel_index[pixel]

    quanta = float(0.0)
    energy_sum = float(0.0)
    energy_sq = float(0.0)
    signal = float(0.0)
    arriving_total = float(0.0)
    arriving_energy = float(0.0)

    for e in range(n_energies):
        # exponent = sum_m (mu/rho)_m(E) * Lambda_m
        exponent = float(0.0)
        for m in range(n_materials):
            exponent += mu_over_rho[m, e] * lambda_buf[pixel, m]

        arriving = wp.exp(-exponent) * fluence[e] * g
        if use_heel == 1:
            arriving *= heel_lut[heel_row, e]

        energy = energies[e]
        arriving_total += arriving
        arriving_energy += arriving * energy

        detected = arriving * eta_lut[cos_row, e]
        quanta += detected
        energy_sum += detected * energy
        energy_sq += detected * energy * energy
        if energy_integrating == 1:
            signal += detected * energy
        else:
            signal += detected

    out_quanta[pixel] = quanta
    out_energy[pixel] = energy_sum
    out_energy_sq[pixel] = energy_sq
    out_signal[pixel] = signal
    out_primary[pixel] = arriving_total / wp.max(pixel_area_mm2, 1.0e-12)
    if arriving_total > 0.0:
        out_mean_energy[pixel] = arriving_energy / arriving_total
