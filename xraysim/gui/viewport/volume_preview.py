"""GL resources for the LUT-coloured voxel preview (spec v2 sections 3.4, 3.7, 3.8).

What this builds, and why it is shaped this way
-----------------------------------------------
A :class:`~xraysim.core.nodes.VolumeNode` stores **density**, not Hounsfield units: the HU
volume is consumed by the HU map at import and discarded, because a second full-size copy
of a chest CT is hundreds of megabytes. The colour table in
:mod:`xraysim.core.volume_lut` is authored in HU, because that is the unit a user thinks
in. The two meet **once**, on the CPU, when the palette texture is built: a few hundred
density values are inverted through the node's HU map, coloured through the LUT, and
uploaded as an ``N x 1`` RGBA strip. The shader then does one texture fetch per fragment.

Inverting the HU curve per *voxel* instead would be a hundred million interpolations per
upload, for a preview that is decorative by construction.

The volume itself goes up as one 3D ``R16F`` texture, downsampled to fit both
``viewport.volume.preview_resolution_budget_mb`` and the driver's
``GL_MAX_3D_TEXTURE_SIZE``. Three textured quads sample it. There is no ray march: see
:class:`~xraysim.core.settings.schema.VolumePreviewSettings` for why.

**Both ends of that path are filtered, and both have to be.** The preview is textured
quads, so essentially all of its visible structure comes from the texture rather than from
geometry -- which means MSAA cannot anti-alias any of it. Raising the sample count from 8x
to off changes about a hundred of the preview's hundred-odd-thousand pixels. Aliasing has
to be dealt with where it is introduced: by box-averaging when the stride is applied
(:func:`_box_average`) and by mipmapped minification when the slice is drawn
(:func:`_filter_pair`).

Nothing here is a render. The corner badge in the viewport says so whenever
``viewport.volume.mode`` is not ``bbox``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import VolumeNode
from xraysim.core.volume_lut import VolumeLUT

__all__ = [
    "LUT_TEXELS",
    "SliceQuad",
    "VolumePreviewCache",
    "VolumeTexture",
    "crop_bounds",
    "hu_map_for",
    "orientation_labels",
    "slice_quads",
]

logger = get_logger(__name__)

LUT_TEXELS = 1024
"""Width of the palette strip.

Over a 0..2 g/cm^3 density span this is ~2 mg/cm^3 per texel, which works out at 2-5 HU
through the steepest and shallowest parts of the Schneider curve -- far finer than any
band boundary a user would author, and cheap enough to rebuild on every LUT edit.
"""

_LINEAR = 0x2601
_NEAREST = 0x2600
_LINEAR_MIPMAP_LINEAR = 0x2703
_NEAREST_MIPMAP_NEAREST = 0x2700


def _filter_pair(interpolation: str) -> tuple[int, int]:
    """``(minification, magnification)`` filters for the volume texture.

    Minification is mipmapped in **both** modes. A slice is almost always minified along
    at least one axis -- a 512-voxel axis drawn across a few hundred pixels, on top of
    whatever stride the budget already applied -- and an unmipmapped minifying fetch
    point-samples one texel out of many, which is the speckle that reads as "the preview
    is aliased". Magnification keeps the mode the user asked for, which is where
    ``nearest`` earns its place: it is chosen to see voxel boundaries, and voxel
    boundaries only exist when magnifying.
    """
    if interpolation == "linear":
        return (_LINEAR_MIPMAP_LINEAR, _LINEAR)
    return (_NEAREST_MIPMAP_NEAREST, _NEAREST)


_AXIS_LETTERS = (("R", "L"), ("A", "P"), ("I", "S"))
"""Negative/positive anatomical letter for each LPS world axis: x=L, y=P, z=S."""


def hu_map_for(node: VolumeNode) -> Any:
    """The HU map a node was imported with, by name.

    Falls back to the Schneider default with a log rather than raising: a scene written by
    a build that shipped a map this one does not have must still open, and a preview drawn
    through the wrong curve is a cosmetic error, not a physical one.
    """
    from xraysim.geometry.hu_map import default_hu_map, hu_maps

    found = hu_maps.get(node.hu_map_name)
    if found is None:
        logger.warning(
            "volume %r was imported with HU map %r, which this build does not ship; "
            "colouring the preview through the default map instead",
            node.name,
            node.hu_map_name,
        )
        return default_hu_map()
    return found


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class SliceQuad:
    """One orthoslice, ready to upload.

    ``world`` is four corners in world space, in triangle-strip order; ``uvw`` is the
    matching normalised volume coordinate of each corner.
    """

    axis: int
    """0 = sagittal (fixed x), 1 = coronal (fixed y), 2 = axial (fixed z)."""

    world: NDArray[np.float32]
    uvw: NDArray[np.float32]

    @property
    def label(self) -> str:
        """Human name, for the slice frame's tooltip and the log."""
        return ("Sagittal", "Coronal", "Axial")[self.axis]


def crop_bounds(crop: Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Normalised crop box as ``(lo, hi)``, ordered and clamped to the unit cube."""
    values = np.asarray(tuple(crop), dtype=np.float64).reshape(2, 3)
    lo = np.clip(np.minimum(values[0], values[1]), 0.0, 1.0)
    hi = np.clip(np.maximum(values[0], values[1]), 0.0, 1.0)
    return lo, hi


def slice_quads(node: VolumeNode, config: Any) -> list[SliceQuad]:
    """The enabled orthoslice quads for one volume, in world space.

    Each quad spans the *crop box* on its two free axes rather than the whole volume, so
    the slice frame outlines exactly what is drawn. A slice whose position falls outside
    the crop box yields no quad at all -- the alternative is a frame around nothing.
    """
    volume = config.volume
    lo_n, hi_n = crop_bounds(volume.crop_box)
    lo_local, hi_local = node.bounds_local()
    span = np.asarray(hi_local, dtype=np.float64) - np.asarray(lo_local, dtype=np.float64)
    model = node.transform.matrix()

    enabled = (volume.slice_x_enabled, volume.slice_y_enabled, volume.slice_z_enabled)
    positions = (
        float(volume.slice_x_position),
        float(volume.slice_y_position),
        float(volume.slice_z_position),
    )

    quads: list[SliceQuad] = []
    for axis in range(3):
        if not enabled[axis]:
            continue
        at = positions[axis]
        if not lo_n[axis] <= at <= hi_n[axis]:
            continue
        # The two axes the quad spans, in a fixed order so the strip is never degenerate.
        u_axis, v_axis = [a for a in range(3) if a != axis]

        corners_uvw = np.empty((4, 3), dtype=np.float64)
        for index, (su, sv) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            corner = np.empty(3, dtype=np.float64)
            corner[axis] = at
            corner[u_axis] = hi_n[u_axis] if su else lo_n[u_axis]
            corner[v_axis] = hi_n[v_axis] if sv else lo_n[v_axis]
            corners_uvw[index] = corner

        local = np.asarray(lo_local, dtype=np.float64) + corners_uvw * span
        world = local @ model[:3, :3].T + model[:3, 3]
        quads.append(
            SliceQuad(
                axis=axis,
                world=world.astype(np.float32),
                uvw=corners_uvw.astype(np.float32),
            )
        )
    return quads


def orientation_labels(node: VolumeNode) -> list[tuple[NDArray[np.float64], str]]:
    """``(world point, letter)`` for the six faces of a volume's bounding box.

    Driven by the stored affine, never by an assumption about axis order. Getting these
    wrong produces silently mirrored anatomy -- the classic medical-imaging bug, and one
    that a plausible-looking image will not reveal. Where a node carries no affine (a
    volume built in code rather than imported) the identity is used and the labels then
    describe the node's own axes, which is the honest reading of "no orientation was
    recorded".
    """
    lo, hi = node.bounds_local()
    center = (np.asarray(lo) + np.asarray(hi)) * 0.5
    model = node.transform.matrix()
    affine = np.eye(3) if node.affine is None else np.asarray(node.affine)[:3, :3]

    out: list[tuple[NDArray[np.float64], str]] = []
    for axis in range(3):
        direction = np.asarray(affine[:, axis], dtype=np.float64)
        if not np.any(np.abs(direction) > 0):
            continue
        # Which anatomical axis this image axis mostly runs along, and which way.
        dominant = int(np.argmax(np.abs(direction)))
        forward = float(direction[dominant]) >= 0.0
        negative, positive = _AXIS_LETTERS[dominant]

        for at_high in (False, True):
            point = center.copy()
            point[axis] = hi[axis] if at_high else lo[axis]
            world = model[:3, :3] @ point + model[:3, 3]
            letter = (
                (positive if forward else negative)
                if at_high
                else (negative if forward else positive)
            )
            out.append((world, letter))
    return out


# --------------------------------------------------------------------------- textures
def _preview_step(
    shape_zyx: tuple[int, int, int],
    budget_mb: int,
    max_3d: int,
    downsample: bool = True,
) -> int:
    """Integer stride that fits the budget and the driver's texture limit.

    The stride is applied by :func:`_box_average`, not by ``[::step]``. It used to be the
    latter, on the reasoning that an average "needs the shape to divide evenly and costs a
    full pass over the array, and the difference is invisible in a preview that is already
    showing one plane out of five hundred". The first objection is handled by padding, the
    second is a fraction of a second next to the import it follows, and the third is
    simply not true: an unfiltered decimation of a CT speckles, and the speckle is what
    gets reported as the preview being aliased.

    With ``downsample`` off (``import.volume_preview_downsample``) the budget is ignored
    and only the driver's hard limit is honoured -- a texture larger than
    ``GL_MAX_3D_TEXTURE_SIZE`` is not a slow upload, it is a failed one.
    """
    nz, ny, nx = shape_zyx
    limit_voxels = (
        max(int(budget_mb) * 1_000_000 // 2, 1) if downsample else 2**62
    )  # R16F is two bytes
    step = 1
    while step < 64:
        sampled = (-(-nx // step), -(-ny // step), -(-nz // step))
        fits_budget = sampled[0] * sampled[1] * sampled[2] <= limit_voxels
        fits_driver = max_3d <= 0 or max(sampled) <= max_3d
        if fits_budget and fits_driver:
            return step
        step += 1
    return step


def _box_average(density: NDArray[Any], step: int) -> NDArray[np.float16]:
    """Average each ``step**3`` block of voxels down to one texel.

    This is the anti-aliasing that ``density[::step, ::step, ::step]`` skips. At the
    stride a chest CT actually gets (2, for the default budget) point subsampling keeps
    one voxel in eight and discards the rest unfiltered, which folds every structure
    finer than two voxels back into the preview as speckle. No filtering later in the
    pipeline can undo that, because by then it is the data.

    The array is edge-padded, never trimmed, so the block count stays
    ``ceil(n / step)`` on each axis -- the count :func:`_preview_step` budgets for, and
    the count the 0..1 texture coordinate assumes. Trimming would shrink the texture
    relative to the node's bounds and slide the anatomy off the box that frames it.

    Accumulation is in float32: ``float16`` has a 10-bit mantissa, and summing eight
    lung-density values in it loses exactly the low end that the LUT's air and lung bands
    are drawn from.
    """
    if step <= 1:
        return np.ascontiguousarray(density.astype(np.float16))
    padding = [(0, -n % step) for n in density.shape]
    padded = (
        np.pad(density, padding, mode="edge")
        if any(after for _before, after in padding)
        else np.ascontiguousarray(density)
    )
    nz, ny, nx = (n // step for n in padded.shape)
    blocks = padded.reshape(nz, step, ny, step, nx, step)
    averaged = blocks.mean(axis=(1, 3, 5), dtype=np.float32)
    return np.ascontiguousarray(averaged.astype(np.float16))


@dataclass
class VolumeTexture:
    """One volume's 3D density texture, plus what the shader needs to index it."""

    texture: Any = None
    shape_zyx: tuple[int, int, int] = (0, 0, 0)
    sampled_zyx: tuple[int, int, int] = (0, 0, 0)
    """Texel counts after the stride -- what the half-texel inset is computed from."""

    step: int = 1
    density_lo: float = 0.0
    density_hi: float = 1.0
    interpolation: str = "linear"
    hu_map_name: str = ""

    @property
    def texel_size(self) -> tuple[float, float, float]:
        """``1 / texel count`` along x, y, z, for the shader's texel-centre inset."""
        nz, ny, nx = self.sampled_zyx
        return (1.0 / max(nx, 1), 1.0 / max(ny, 1), 1.0 / max(nz, 1))

    def release(self) -> None:
        """Free the GL texture. Safe during context teardown."""
        if self.texture is not None:
            with contextlib.suppress(Exception):
                self.texture.release()
        self.texture = None

    def apply_filter(self, interpolation: str) -> None:
        """Switch between nearest and linear without re-uploading."""
        if self.texture is None or interpolation == self.interpolation:
            return
        self.texture.filter = _filter_pair(interpolation)
        self.interpolation = interpolation


def _build_volume_texture(
    ctx: Any,
    node: VolumeNode,
    budget_mb: int,
    max_3d: int,
    interpolation: str,
    downsample: bool = True,
) -> VolumeTexture | None:
    """Upload a node's density as a 3D ``R16F`` texture, downsampled to fit."""
    density = np.asarray(node.density)
    if density.size == 0 or density.ndim != 3:
        return None

    step = _preview_step(node.shape_zyx, budget_mb, max_3d, downsample)
    sampled = _box_average(density, step)
    nz, ny, nx = sampled.shape
    if min(nx, ny, nz) < 1:
        return None

    try:
        texture = ctx.texture3d((nx, ny, nz), 1, sampled.tobytes(), dtype="f2")
    except Exception as exc:
        logger.warning(
            "could not upload volume %r as a %dx%dx%d 3D texture: %s -- "
            "falling back to its bounding box",
            node.name,
            nx,
            ny,
            nz,
            exc,
        )
        return None

    # Mipmaps before the filter: a mipmapped minification filter on a texture with no mip
    # chain is an incomplete texture, and an incomplete texture samples as black.
    try:
        texture.build_mipmaps()
        texture.filter = _filter_pair(interpolation)
    except Exception as exc:  # pragma: no cover - driver dependent
        # Losing mipmaps costs sharpness under minification, not the preview. Falling
        # back to a plain linear filter is strictly better than dropping the volume.
        logger.warning(
            "could not build mipmaps for volume %r: %s -- the preview will alias when minified",
            node.name,
            exc,
        )
        mode = _LINEAR if interpolation == "linear" else _NEAREST
        texture.filter = (mode, mode)
    texture.repeat_x = texture.repeat_y = texture.repeat_z = False

    finite = sampled[np.isfinite(sampled)]
    lo = float(finite.min()) if finite.size else 0.0
    hi = float(finite.max()) if finite.size else 1.0
    if hi <= lo:
        hi = lo + 1e-3
    logger.info(
        "volume preview %r: %dx%dx%d (stride %d of %s, box-averaged), density %.4f..%.4f g/cm^3",
        node.name,
        nx,
        ny,
        nz,
        step,
        node.shape_zyx,
        lo,
        hi,
    )
    return VolumeTexture(
        texture=texture,
        shape_zyx=node.shape_zyx,
        sampled_zyx=(nz, ny, nx),
        step=step,
        density_lo=lo,
        density_hi=hi,
        interpolation=interpolation,
        hu_map_name=node.hu_map_name,
    )


def _build_lut_texture(
    ctx: Any, lut: VolumeLUT, hu_map: Any, density_lo: float, density_hi: float
) -> Any:
    """The ``N x 1`` RGBA palette strip, indexed by normalised density.

    This is the one place the HU-authored table and the density-storing volume meet.
    """
    ramp = np.linspace(density_lo, density_hi, LUT_TEXELS, dtype=np.float64)
    rgba = lut.sample(hu_map.hu_from_density(ramp)).astype(np.float32)
    texture = ctx.texture((LUT_TEXELS, 1), 4, rgba.tobytes(), dtype="f4")
    texture.filter = (_LINEAR, _LINEAR)
    texture.repeat_x = texture.repeat_y = False
    return texture


@dataclass
class VolumePreviewCache:
    """Per-viewport GL resources for the volume preview.

    Keyed so that the expensive upload happens when the *data* changes and the cheap one
    when the *colours* do: editing a band rebuilds a 1024-texel strip, not a 3D texture.
    """

    volumes: dict[str, VolumeTexture] = field(default_factory=dict)
    lut_texture: Any = None
    _lut_key: tuple[Any, ...] | None = None

    def volume_texture(
        self,
        ctx: Any,
        node: VolumeNode,
        budget_mb: int,
        max_3d: int,
        interpolation: str,
        downsample: bool = True,
    ) -> VolumeTexture | None:
        """The node's density texture, uploading or re-uploading it when needed."""
        key = node.node_id
        cached = self.volumes.get(key)
        expected_step = _preview_step(node.shape_zyx, budget_mb, max_3d, downsample)
        if (
            cached is not None
            and cached.shape_zyx == node.shape_zyx
            and cached.step == expected_step
            and cached.hu_map_name == node.hu_map_name
        ):
            cached.apply_filter(interpolation)
            return cached

        if cached is not None:
            cached.release()
            self.volumes.pop(key, None)
        built = _build_volume_texture(ctx, node, budget_mb, max_3d, interpolation, downsample)
        if built is not None:
            self.volumes[key] = built
        return built

    def palette(
        self, ctx: Any, lut: VolumeLUT, hu_map: Any, density_lo: float, density_hi: float
    ) -> Any:
        """The palette strip for a LUT and HU map, rebuilt only when one of them changes."""
        key = (
            lut.name,
            tuple(b.to_record().values() for b in lut.bands),
            getattr(hu_map, "name", ""),
            round(density_lo, 6),
            round(density_hi, 6),
        )
        if self.lut_texture is not None and key == self._lut_key:
            return self.lut_texture
        if self.lut_texture is not None:
            with contextlib.suppress(Exception):
                self.lut_texture.release()
        self.lut_texture = _build_lut_texture(ctx, lut, hu_map, density_lo, density_hi)
        self._lut_key = key
        return self.lut_texture

    def forget(self, node_id: str | None = None) -> None:
        """Drop cached volume textures after a scene change."""
        keys = list(self.volumes) if node_id is None else [node_id]
        for key in keys:
            texture = self.volumes.pop(key, None)
            if texture is not None:
                texture.release()

    def release(self) -> None:
        """Free everything this owns."""
        self.forget()
        if self.lut_texture is not None:
            with contextlib.suppress(Exception):
                self.lut_texture.release()
        self.lut_texture = None
        self._lut_key = None
