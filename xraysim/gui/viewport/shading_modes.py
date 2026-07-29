"""The viewport shading modes and the render path each one takes.

Split out of ``gl_viewport.py``; the behaviour is unchanged.
"""

from __future__ import annotations

import enum

__all__ = ["SHADING_MODES", "ShadingMode", "shading_family"]


class ShadingMode(enum.Enum):
    """The viewport shading *families* (section 10.2).

    A coarser grouping than ``viewport.shading.mode``, which names five looks. What
    distinguishes the two families is the render path taken, not the appearance: filled
    triangles or lines. Everything that has to branch on the path branches on this.
    """

    SHADED = "Shaded"
    WIREFRAME = "Wireframe"


SHADING_MODES: tuple[tuple[str, str], ...] = (
    ("shaded", "Shaded"),
    ("flat", "Flat"),
    ("edged_faces", "Edged Faces"),
    ("matcap", "Matcap"),
    ("wireframe", "Wireframe"),
)
"""``viewport.shading.mode`` values and their menu labels, in display order."""

_MODE_FAMILY = {"wireframe": ShadingMode.WIREFRAME}


def shading_family(mode: str) -> ShadingMode:
    """Which render path a ``viewport.shading.mode`` value takes."""
    return _MODE_FAMILY.get(mode, ShadingMode.SHADED)
