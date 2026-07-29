# render/ — local rules

Inherits everything in the root `CLAUDE.md`. These are additional and specific.

## The architecture you must not break

Two passes, decoupled:

- **Pass A (geometry)** produces the mass-thickness buffer `Λ ∈ ℝ^{H×W×M}` in g·cm⁻². Expensive.
  Cached. Independent of the energy spectrum.
- **Pass B (spectral)** consumes `Λ` and produces intensity. Cheap. Re-runnable.

This is why polychromatic rendering is real-time. If you find yourself adding an energy loop inside
the geometry kernel, or a per-pixel attenuation coefficient, stop — you are undoing the central
design decision.

## Hard local rules

1. **`Λ` is never blurred, filtered, denoised, interpolated or tone-mapped** (`INV-06`). Focal-spot
   blur, off-focus, MTF, grid, noise, saturation and post-processing all act on intensity, after
   Pass B, in the order documented in the detector chain. Do not reorder that chain without an order
   and a physics argument — in particular, MTF is applied *after* Poisson noise so that the noise is
   correlated, which is deliberate and correct.
2. **Never hard-code an attenuation value** (`INV-07`). Tables only.
3. **Cache invalidation is a single mechanism.** Field-granular dirty flags map settings changes to
   Pass A / Pass B / post. Do not add a second invalidation path, a manual `force_redraw`, or a
   timer that re-renders. If a setting does not invalidate correctly, fix the mapping.
4. **Determinism** (`INV-09`): no unseeded RNG, no reliance on kernel launch order for accumulation,
   no non-deterministic reductions in anything that feeds output.
5. **Units at kernel boundaries**: mm in, g·cm⁻² out. The conversion lives in one helper. Do not
   inline `/10` in a kernel.
6. **Overflow and clamping must be surfaced, never swallowed.** `MAX_HITS` overflow, clipped
   intensities, and skipped samples get an AOV or a counter and a warning. Silent truncation produces
   images that are wrong and look right, which is the failure mode this project can least afford.
7. **Fixed-size local arrays** in Warp kernels are compile-time constants, declared in one place, and
   changing one is at least T2 (it changes register pressure and can change results at the margin).

## Before you claim a performance win

Median of ≥5 runs, warm-up excluded, same scene and settings, on the same machine. Report the table
from `docs/agent/verification.md` §7. An improvement you cannot explain mechanistically is usually a
computation that stopped happening.

## Backends

`Backend` is a protocol so that a future CUDA-raw, Metal, or differentiable-torch implementation can
be added. Keep Pass B written against a plain array namespace. Do not add a backend, and do not add
backend-specific branches into shared code, without an order.

## macOS

No CUDA. Warp falls back to CPU and rendering is one to two orders of magnitude slower. This is
expected and documented — do not "fix" it, do not add a fast path that changes results, and do not
silently reduce quality on that platform without saying so (`INV-20`).
