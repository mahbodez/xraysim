"""Decisions a drag-and-drop import has to make (spec v2 section 6).

Dropping a file into the viewport is not one action, it is four: work out *what* the file
is, *how big* it is meant to be, *which way up* it was authored, and *where* to put it.
Each has a defensible automatic answer and a way to be wrong, so each is a named function
here rather than a branch inside a Qt event handler -- these are the parts worth testing,
and none of them needs a widget.

Two rules run through all of it, both from section 6.6:

**Nothing is applied silently.** An assumed unit scale, a detected axis convention and an
implausible size are all *reported*. A model that arrives at a thousand times its true
size is obvious; one that arrives at 1.1 times its true size is not, and a silent guess is
how that ships.

**A warning is not a modal dialog.** Import continues; the user is told. Blocking the
event loop on "this looks big" is how a drag of forty files becomes forty clicks.

This module never imports Qt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "AXIS_MATRICES",
    "MESH_SUFFIXES",
    "SCENE_SUFFIXES",
    "VOLUME_SUFFIXES",
    "ScaleVerdict",
    "apply_axis_convention",
    "axis_matrix",
    "classify_path",
    "detect_axis_convention",
    "droppable_paths",
    "judge_scale",
]

MESH_SUFFIXES = (".obj", ".stl", ".ply", ".off")
"""Extensions :func:`xraysim.geometry.mesh_io.load_mesh_file` handles."""

VOLUME_SUFFIXES = (".nii", ".nii.gz", ".dcm")
"""NIfTI and single DICOM files. A DICOM *series* arrives as a directory instead."""

SCENE_SUFFIXES = (".json",)
"""An xraysim scene. Dropped scenes replace rather than import, so they are classified
separately and never mixed into a multi-file import."""


def classify_path(path: str | Path) -> str | None:
    """``"mesh"``, ``"volume"``, ``"scene"`` or ``None`` for a path.

    A directory is only a volume when it looks like a DICOM series -- a folder of loose
    OBJs is not a volume, and treating every dropped directory as one produces a
    SimpleITK error instead of a useful message.
    """
    p = Path(path)
    if p.is_dir():
        return "volume" if _looks_like_dicom_dir(p) else None
    name = p.name.lower()
    if name.endswith(".nii.gz"):
        return "volume"
    suffix = p.suffix.lower()
    if suffix in MESH_SUFFIXES:
        return "mesh"
    if suffix in VOLUME_SUFFIXES:
        return "volume"
    if suffix in SCENE_SUFFIXES:
        return "scene"
    return None


def _looks_like_dicom_dir(directory: Path) -> bool:
    """True when a folder holds something that could be a DICOM series.

    Extension-based, plus the extensionless case: plenty of exported series have files
    named ``IM000001`` with no suffix at all, and refusing those would reject the most
    common shape a DICOM directory actually arrives in.
    """
    try:
        entries = [e for e in directory.iterdir() if e.is_file()]
    except OSError:
        return False
    if not entries:
        return False
    return any(e.suffix.lower() in (".dcm", ".ima", "") for e in entries)


def droppable_paths(paths: Any) -> list[Path]:
    """The subset of a drop this application can open, in the order given."""
    return [Path(p) for p in paths if classify_path(p) is not None]


# --------------------------------------------------------------------------- axes
AXIS_MATRICES: dict[str, NDArray[np.float64]] = {
    "as_authored": np.eye(3),
    # Y-up (the DCC convention: Blender's export default, Maya, most game assets) into
    # this application's Z-up. A rotation, not an axis swap: swapping two axes mirrors
    # the model, which on anatomy means a left femur becomes a right one.
    "y_up_to_z_up": np.array(
        [[1.0, 0.0, 0.0],
         [0.0, 0.0, -1.0],
         [0.0, 1.0, 0.0]]
    ),
    "z_up_to_y_up": np.array(
        [[1.0, 0.0, 0.0],
         [0.0, 0.0, 1.0],
         [0.0, -1.0, 0.0]]
    ),
}
"""Rotation applied to imported vertices per ``import.axis_convention``."""


def axis_matrix(convention: str) -> NDArray[np.float64]:
    """The rotation for a convention name; identity for anything unrecognised."""
    return AXIS_MATRICES.get(str(convention), AXIS_MATRICES["as_authored"])


def apply_axis_convention(
    vertices: NDArray[np.floating], convention: str
) -> NDArray[np.float64]:
    """Rotate imported vertices into this application's frame."""
    return np.asarray(vertices, dtype=np.float64) @ axis_matrix(convention).T


def detect_axis_convention(
    lo: NDArray[np.floating], hi: NDArray[np.floating], dominance: float = 1.5
) -> str | None:
    """Guess whether a mesh was authored Y-up, from its bounding box alone.

    Anatomy and the objects around it are taller than they are deep: a body, a femur, a
    stand, a table. When the *Y* extent dominates by ``dominance`` and Z does not, the
    file was very likely authored Y-up.

    Returns ``None`` when the shape says nothing -- a roughly cubic bounding box, or one
    already tallest in Z. The caller must *offer* the result, never apply it: this reads
    a bounding box, and a supine patient is wider than they are tall in any convention.
    """
    extent = np.abs(np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64))
    if extent.size != 3 or not np.all(np.isfinite(extent)) or extent.max() <= 0:
        return None
    x, y, z = (float(v) for v in extent)
    if y > dominance * max(x, z) and z < y:
        return "y_up_to_z_up"
    return None


# --------------------------------------------------------------------------- scale
@dataclass(frozen=True)
class ScaleVerdict:
    """What the plausibility check of section 6.6 concluded.

    ``suggestion`` is a *further* multiplier on top of the applied scale, offered because
    the three ways a unitless mesh goes wrong -- metres, centimetres, microns -- are all
    powers of ten and all recognisable from one number.
    """

    diagonal_mm: float
    plausible: bool
    message: str = ""
    suggestion: float | None = None

    def __bool__(self) -> bool:
        """Truthy when the size looks reasonable."""
        return self.plausible


def judge_scale(
    diagonal_mm: float, minimum_mm: float, maximum_mm: float
) -> ScaleVerdict:
    """Check an imported bounding-box diagonal against the plausible range.

    Called *after* ``import.default_scale_to_mm`` has been applied, so what it judges is
    the size the object will actually have in the scene.
    """
    diagonal = float(diagonal_mm)
    if not np.isfinite(diagonal) or diagonal <= 0.0:
        return ScaleVerdict(
            diagonal_mm=diagonal,
            plausible=False,
            message="the imported geometry has no measurable size",
        )
    if minimum_mm <= diagonal <= maximum_mm:
        return ScaleVerdict(diagonal_mm=diagonal, plausible=True)

    too_small = diagonal < minimum_mm
    # The *geometric* mean of the plausible range, not the arithmetic one: the range spans
    # two decades and the arithmetic midpoint sits almost at its top, which biases every
    # suggestion one power of ten too far.
    target = float(np.sqrt(max(minimum_mm, 1e-12) * max(maximum_mm, 1e-12)))
    # Snap the suggestion to a power of ten: unitless formats go wrong in unit steps, and
    # offering "x 847.3" invites the user to accept a number nobody chose.
    exponent = round(float(np.log10(target / diagonal)))
    suggestion = float(10.0**exponent) if exponent != 0 else None

    direction = "smaller" if too_small else "larger"
    bound = minimum_mm if too_small else maximum_mm
    message = (
        f"imported size is {diagonal:.4g} mm across, {direction} than the plausible "
        f"bound of {bound:.4g} mm"
    )
    if suggestion is not None:
        message += f" -- {suggestion:g}x would put it in range"
    return ScaleVerdict(
        diagonal_mm=diagonal,
        plausible=False,
        message=message,
        suggestion=suggestion,
    )
