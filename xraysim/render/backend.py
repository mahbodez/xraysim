"""Backend protocol (specification sections 7.1 and 7.6).

The renderer talks to compute through a narrow :class:`Backend` protocol whose only real
method is ``geometry_pass``. Keeping the surface this small is what leaves room for the
escape hatches the specification anticipates without designing them in now:

* a hand-written CUDA/OptiX any-hit module, if the iterate-and-advance all-hits loop turns
  out to dominate (section 6.4, section 13.3 risk 3);
* a CuPy ``RawKernel`` volume backend using hardware texture filtering, if the eight-fetch
  trilinear sample dominates (section 13.3 risk 2);
* a differentiable Pass A, some day (section 7.6). Gradients with respect to spectrum,
  filtration, composition and density already work by swapping the array namespace in
  Pass B; gradients with respect to *pose* would need a differentiable backend here.

A backend is a *compute* strategy. It is not a place to put physics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from xraysim.render.aov import AOVSet

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene
    from xraysim.render.pass_geometry import RayBundle

__all__ = ["Backend", "BackendUnavailable", "available_backends", "get_backend"]


class BackendUnavailable(RuntimeError):
    """Raised when a requested backend cannot be used on this machine."""


@runtime_checkable
class Backend(Protocol):
    """Compute backend for the geometry pass."""

    name: str

    def geometry_pass(self, scene: Scene, rays: RayBundle) -> AOVSet:
        """Compute the mass-thickness buffer and AOVs for a ray bundle."""
        ...

    def is_available(self) -> bool:
        """True when this backend can run on the current machine."""
        ...

    def device_description(self) -> str:
        """Human-readable device name, for the status bar and the sidecar."""
        ...


def available_backends() -> list[str]:
    """Names of backends usable on this machine, best first."""
    from xraysim.render.pass_geometry import WarpBackend

    names: list[str] = []
    warp_gpu = WarpBackend(device="cuda")
    if warp_gpu.is_available():
        names.append("warp-cuda")
    names.append("warp-cpu")
    names.append("numpy")
    return names


def get_backend(name: str = "auto", **kwargs: object) -> Backend:
    """Instantiate a backend by name.

    ``"auto"`` prefers CUDA, then Warp's CPU device, then the pure-NumPy reference. On
    macOS this always resolves to a CPU backend: Warp has no Metal backend, and section
    13.4 requires that this be stated plainly rather than papered over.
    """
    from xraysim.render.kernels_cpu import NumpyBackend
    from xraysim.render.pass_geometry import WarpBackend

    if name == "auto":
        gpu = WarpBackend(device="cuda")
        if gpu.is_available():
            return gpu
        cpu = WarpBackend(device="cpu")
        if cpu.is_available():
            return cpu
        return NumpyBackend()
    if name in ("warp-cuda", "cuda", "gpu"):
        backend = WarpBackend(device="cuda")
        if not backend.is_available():
            raise BackendUnavailable(
                "no CUDA device available to Warp. Use backend='warp-cpu' or 'auto'."
            )
        return backend
    if name in ("warp-cpu", "cpu"):
        return WarpBackend(device="cpu")
    if name == "numpy":
        return NumpyBackend()
    raise ValueError(f"unknown backend {name!r}; available: {', '.join(available_backends())}")
