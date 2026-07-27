"""Explicit viewport render targets (spec v2 section 1.2).

Rendering goes to framebuffers this module owns, not to the default one:

* a **multisampled** colour + depth framebuffer for rasterized geometry, resolved into a
  plain colour texture;
* a **single-sample integer** ``R32I`` framebuffer for object IDs;
* a depth texture, kept for the volume preview's depth compositing (section 3.4).

Two decisions worth stating.

``QSurfaceFormat.setSamples()`` is *not* used. It has to be set before ``QApplication``
exists, it is not per-widget controllable, and it conflicts silently with
render-to-texture. It remains available only as a last-resort fallback.

**The ID buffer is never multisample-resolved.** Averaging integer IDs produces IDs that
identify nothing, and picking would then select the wrong object along every silhouette.
IDs get their own attachment, rendered once, at one sample per pixel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from xraysim.core.logging_config import get_logger

__all__ = ["GLCapabilities", "ViewportTargets", "probe_capabilities"]

logger = get_logger(__name__)


@dataclass
class GLCapabilities:
    """What the driver actually offers, probed once and logged (spec v2 section 10)."""

    version: str = "?"
    renderer: str = "?"
    vendor: str = "?"
    max_samples: int = 1
    max_3d_texture: int = 0
    max_texture: int = 0
    cuda: bool = False

    def describe(self) -> str:
        """Multi-line summary for Help > Graphics diagnostics."""
        return "\n".join(
            (
                f"  GL version        {self.version}",
                f"  renderer          {self.renderer}",
                f"  vendor            {self.vendor}",
                f"  GL_MAX_SAMPLES    {self.max_samples}",
                f"  max 3D texture    {self.max_3d_texture}",
                f"  max 2D texture    {self.max_texture}",
                f"  CUDA present      {'yes' if self.cuda else 'no'}",
            )
        )

    def clamp_samples(self, requested: int) -> int:
        """Effective sample count, never above what the driver reports.

        Degrading is fine; degrading *silently* is not, so the caller surfaces the
        effective value in Preferences and the diagnostics dialog.
        """
        effective = max(1, min(int(requested), self.max_samples))
        if effective != requested:
            logger.info(
                "MSAA clamped from %dx to %dx (GL_MAX_SAMPLES = %d)",
                requested, effective, self.max_samples,
            )
        return effective


def probe_capabilities(ctx: Any) -> GLCapabilities:
    """Read and log the driver's limits."""
    info = ctx.info
    caps = GLCapabilities(
        version=str(info.get("GL_VERSION", "?")),
        renderer=str(info.get("GL_RENDERER", "?")),
        vendor=str(info.get("GL_VENDOR", "?")),
        max_samples=int(info.get("GL_MAX_SAMPLES", 1) or 1),
        max_3d_texture=int(info.get("GL_MAX_3D_TEXTURE_SIZE", 0) or 0),
        max_texture=int(info.get("GL_MAX_TEXTURE_SIZE", 0) or 0),
    )
    try:
        import warp as wp

        caps.cuda = bool(wp.is_cuda_available())
    except Exception:  # pragma: no cover - warp is optional at import time here
        caps.cuda = False
    logger.info("viewport GL capabilities:\n%s", caps.describe())
    return caps


@dataclass
class ViewportTargets:
    """The framebuffer set for one viewport, rebuilt when the size or samples change."""

    ctx: Any = None
    size: tuple[int, int] = (0, 0)
    samples: int = 0

    ms_fbo: Any = None
    resolved_fbo: Any = None
    resolved_texture: Any = None
    depth_texture: Any = None
    id_fbo: Any = None
    id_texture: Any = None
    _owned: list[Any] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when the targets are built and usable."""
        return self.resolved_fbo is not None

    def ensure(self, ctx: Any, size: tuple[int, int], samples: int) -> bool:
        """(Re)build the targets for a size and sample count. Returns True if rebuilt."""
        width, height = max(int(size[0]), 1), max(int(size[1]), 1)
        if self.valid and self.size == (width, height) and self.samples == samples:
            return False
        self.release()
        self.ctx = ctx
        self.size = (width, height)
        self.samples = samples

        try:
            if samples > 1:
                self.ms_fbo = ctx.framebuffer(
                    color_attachments=[ctx.renderbuffer((width, height), 4, samples=samples)],
                    depth_attachment=ctx.depth_renderbuffer((width, height), samples=samples),
                )
                self._owned += [self.ms_fbo]

            self.resolved_texture = ctx.texture((width, height), 4)
            self.resolved_texture.filter = (0x2601, 0x2601)  # GL_LINEAR
            self.depth_texture = ctx.depth_texture((width, height))
            self.resolved_fbo = ctx.framebuffer(
                color_attachments=[self.resolved_texture],
                depth_attachment=self.depth_texture,
            )
            # Single sample: see the module docstring. Stored as R32F rather than R32I
            # because clearing and reading an integer attachment goes through a different
            # GL entry point that several drivers get wrong, and float32 represents every
            # integer up to 2^24 exactly -- far more objects than any scene has. The
            # property that matters, and is preserved, is that this buffer is never
            # multisample-resolved.
            self.id_texture = ctx.texture((width, height), 1, dtype="f4")
            self.id_texture.filter = (0x2600, 0x2600)  # GL_NEAREST
            self.id_fbo = ctx.framebuffer(
                color_attachments=[self.id_texture],
                depth_attachment=ctx.depth_renderbuffer((width, height)),
            )
            self._owned += [
                self.resolved_texture, self.depth_texture, self.resolved_fbo,
                self.id_texture, self.id_fbo,
            ]
        except Exception as exc:
            logger.error("could not build viewport framebuffers: %s", exc)
            self.release()
            return False
        return True

    def geometry_target(self) -> Any:
        """Where rasterized geometry is drawn: the multisampled FBO when there is one."""
        return self.ms_fbo if self.ms_fbo is not None else self.resolved_fbo

    def resolve(self) -> None:
        """Blit the multisampled colour into the resolved texture (implicit resolve)."""
        if self.ms_fbo is not None and self.ctx is not None:
            self.ctx.copy_framebuffer(self.resolved_fbo, self.ms_fbo)

    def read_id(self, x: int, y: int) -> int:
        """One object ID, in framebuffer pixels with the origin at the bottom left."""
        if self.id_fbo is None:
            return -1
        width, height = self.size
        if not (0 <= x < width and 0 <= y < height):
            return -1
        import numpy as np

        try:
            raw = self.id_fbo.read(viewport=(x, y, 1, 1), components=1, dtype="f4")
        except Exception as exc:  # pragma: no cover - driver dependent
            logger.debug("ID readback failed: %s", exc)
            return -1
        return round(float(np.frombuffer(raw, dtype=np.float32)[0]))

    def release(self) -> None:
        """Free every GL object this owns."""
        import contextlib

        for obj in reversed(self._owned):
            # The context may already be gone during teardown; nothing to salvage.
            with contextlib.suppress(Exception):
                obj.release()
        self._owned.clear()
        self.ms_fbo = None
        self.resolved_fbo = None
        self.resolved_texture = None
        self.depth_texture = None
        self.id_fbo = None
        self.id_texture = None
        self.size = (0, 0)
        self.samples = 0
