"""OpenGL and Qt platform setup, applied before the first ``QApplication``.

Why this module exists
----------------------
A blank viewport with a wall of ``libEGL warning`` text is one of the least actionable
failure modes a GUI can have, and it is the default experience on several perfectly
normal Linux setups -- WSLg in particular. The warnings are usually noise; the real cause
is one of three concrete, fixable things:

1. **``libGL.so`` is missing.** ``moderngl`` dlopens the *unversioned* name, which only
   the ``-dev`` package installs. ``libGL.so.1`` is almost always present, so naming it
   explicitly fixes this with no system packages.
2. **Qt is on Wayland while ``moderngl`` detects GLX.** ``moderngl`` finds an existing
   context with ``glXGetCurrentContext``, which returns nothing under a Wayland/EGL
   context. Running Qt on ``xcb`` (XWayland) puts both on the same API.
3. **The Qt ``xcb`` plugin cannot load** because ``libxcb-cursor.so.0`` is missing.
   Pre-loading it with ``RTLD_GLOBAL`` satisfies the plugin's dependency without
   requiring root or ``LD_LIBRARY_PATH`` to have been set before the process started --
   which is the part that cannot be fixed from inside Python once running.

Everything here is best-effort and non-fatal: if a step fails the GUI still starts, and
:func:`describe` reports what happened so the user sees a diagnosis rather than a blank
panel.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from xraysim.core.logging_config import get_logger

__all__ = ["GL_LIBRARY_CANDIDATES", "GLEnvironment", "prepare"]

logger = get_logger(__name__)

GL_LIBRARY_CANDIDATES: tuple[str, ...] = ("libGL.so", "libGL.so.1")
"""Tried in order by the viewport. The unversioned name only exists with ``-dev``
packages installed, so the versioned one is the realistic fallback."""

_XCB_CURSOR_SONAMES = ("libxcb-cursor.so.0", "libxcb-cursor.so")


@dataclass
class GLEnvironment:
    """What :func:`prepare` decided, for logging and the Help > diagnostics dialog."""

    platform: str = ""
    preloaded: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """Human-readable summary."""
        lines = [f"Qt platform plugin: {self.platform or '(Qt default)'}"]
        if self.preloaded:
            lines.append("pre-loaded: " + ", ".join(self.preloaded))
        lines.extend(self.notes)
        return "\n".join(lines)


def _library_search_paths() -> list[Path]:
    """Directories to search for a shared library, environment first."""
    paths: list[Path] = []
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        paths.append(Path(prefix) / "lib")
    # The running interpreter's own prefix covers venvs and non-activated conda envs.
    paths.append(Path(sys.prefix) / "lib")
    paths += [
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib64"),
        Path("/usr/lib"),
    ]
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if entry:
            paths.append(Path(entry))
    return paths


def _preload(sonames: tuple[str, ...]) -> str | None:
    """dlopen the first available soname with ``RTLD_GLOBAL``; return what was loaded.

    Loading it into the global namespace is the point: a Qt plugin loaded later declares
    the same ``DT_NEEDED`` and the dynamic loader reuses this mapping instead of searching
    ``LD_LIBRARY_PATH``, which glibc froze at process start and which therefore cannot be
    influenced from Python.
    """
    for soname in sonames:
        try:
            ctypes.CDLL(soname, mode=ctypes.RTLD_GLOBAL)
            return soname
        except OSError:
            pass
        for directory in _library_search_paths():
            candidate = directory / soname
            if candidate.exists():
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                    return str(candidate)
                except OSError:  # pragma: no cover - defensive
                    continue
    return None


def _xcb_is_usable() -> bool:
    """True when the Qt xcb plugin has a display and its cursor dependency."""
    if not os.environ.get("DISPLAY"):
        return False
    return _preload(_XCB_CURSOR_SONAMES) is not None


def prepare(force_platform: str | None = None) -> GLEnvironment:
    """Configure the process so a GL viewport can actually be created.

    Must be called **before** the first ``QApplication`` is constructed, because Qt reads
    ``QT_QPA_PLATFORM`` once at that point.
    """
    env = GLEnvironment()

    if sys.platform != "linux":
        env.platform = os.environ.get("QT_QPA_PLATFORM", "")
        return env

    cursor = _preload(_XCB_CURSOR_SONAMES)
    if cursor:
        env.preloaded.append(cursor)

    explicit = force_platform or os.environ.get("QT_QPA_PLATFORM")
    if explicit:
        env.platform = explicit
        env.notes.append("platform taken from QT_QPA_PLATFORM; not overridden")
        os.environ["QT_QPA_PLATFORM"] = explicit
        return env

    on_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
    if on_wayland and _xcb_is_usable():
        # Qt would default to the Wayland/EGL backend, but moderngl detects an existing
        # context through glXGetCurrentContext, which sees nothing there. XWayland puts
        # both on GLX.
        os.environ["QT_QPA_PLATFORM"] = "xcb"
        env.platform = "xcb"
        env.notes.append(
            "Wayland session detected; using the xcb (XWayland) plugin so that Qt and "
            "moderngl share the GLX context API"
        )
    else:
        env.platform = "wayland" if on_wayland else "xcb"

    logger.info("GL setup: %s", env.describe().replace("\n", " | "))
    return env
