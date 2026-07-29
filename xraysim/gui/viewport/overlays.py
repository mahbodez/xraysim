"""The QPainter overlays drawn on top of the GL frame, and the GL state they cost.

Split out of ``gl_viewport.py``; the behaviour is unchanged. The mixin is only
ever mixed into :class:`~xraysim.gui.viewport.gl_viewport.GLViewport` and uses
its attributes (``_ctx``, ``camera``, ``config``, ``scene``, ...).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PySide6 import QtCore, QtGui

from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import MeshNode
from xraysim.gui.viewport.overlay_text import _stats_image, _text_image

logger = get_logger(__name__)

QT_CLOBBERED_GL_FLAGS = (0x809D, 0x0BE2, 0x0B71)
"""``GL_MULTISAMPLE``, ``GL_BLEND``, ``GL_DEPTH_TEST`` -- raw GL enums.

Raw enums rather than the ``moderngl`` constants because these have to be re-enabled
behind moderngl's back: it believes it already enabled them, so ``ctx.enable`` would skip
the call that matters. See :meth:`GLViewport._restore_gl_state`.
"""

GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
"""The straight-alpha blend factors every shader here is written against.

Qt's paint engine swaps the source factor to ``GL_ONE`` because it composites
*premultiplied* alpha, and leaves it that way. See :meth:`GLViewport._restore_gl_state`.
"""

GL_TEXTURE0 = 0x84C0
"""The texture unit Qt's paint engine samples. See :meth:`GLViewport._select_texture_unit_0`."""


class OverlayPainterMixin:
    """Text overlays, the no-GL error panel, and the GL state repair they need."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Run the GL frame, then draw the text overlays on top with QPainter.

        Text is the one thing not worth doing in GL here. A glyph atlas, its cache and its
        DPI handling would be several hundred lines to reproduce something Qt already does
        correctly at every scale factor; and these overlays are diagnostic, not part of the
        rendered image.
        """
        super().paintEvent(event)
        if self._ctx is None:
            return
        try:
            self._paint_text_overlays()
        except Exception as exc:  # pragma: no cover - platform dependent
            logger.debug("text overlay skipped: %s", exc)

    def _paint_text_overlays(self) -> None:
        """Pivot labels, volume orientation letters and the statistics overlay (§1.5, §3.8)."""
        helpers = self.config.helpers
        labels = self._pivot_labels if helpers.pivot_labels else []
        orientation = self._volume_label_points
        stats = self._stats_lines() if helpers.stats_overlay else []
        if not labels and not orientation and not stats:
            return

        ratio = self.devicePixelRatioF()
        font = self.font()
        font.setPointSizeF(max(font.pointSizeF() - 1.0, 7.0))

        self._select_texture_unit_0()
        painter = QtGui.QPainter(self)
        try:
            if labels or orientation:
                aspect = self.width() / max(self.height(), 1)
                vp = self.camera.view_projection(aspect)
                for position, name in labels:
                    point = self._project_to_widget(position, vp)
                    if point is not None:
                        self._blit_text(
                            painter, point + QtCore.QPointF(6.0, -6.0), name, font, "#e8d9a8", ratio
                        )

                # L/R/A/P/S/I, bold and in their own colour: mistaking one of these for a
                # pivot name is how a mirrored volume gets accepted as correct.
                if orientation:
                    bold = QtGui.QFont(font)
                    bold.setBold(True)
                    for position, letter in orientation:
                        point = self._project_to_widget(position, vp)
                        if point is not None:
                            self._blit_text(
                                painter,
                                point + QtCore.QPointF(-4.0, 4.0),
                                letter,
                                bold,
                                "#7fd4ff",
                                ratio,
                            )

            if stats:
                painter.drawImage(QtCore.QPointF(8.0, 34.0), _stats_image(stats, font, ratio))
        finally:
            painter.end()

    @staticmethod
    def _select_texture_unit_0() -> None:
        """Make texture unit 0 current before handing the context to Qt's paint engine.

        Qt binds the texture it is about to draw to whatever unit is *active*, but its
        shader samples unit 0. Those are the same thing only if unit 0 is active, and after
        the outline pass it is not: that pass's last bind is the flag texture on unit 1
        (``_flags_for(...).use(1)``), and moderngl leaves the unit selected. So on any frame
        carrying a hover or a selection, Qt uploaded each overlay to unit 1 and then
        sampled the object-ID texture in its place -- and every text overlay came out as a
        solid black rectangle, panel, glyphs and all.

        It cannot be folded into :meth:`_restore_gl_state`, which runs at the *top* of the
        frame: the outline pass runs after it and clobbers the unit again before the
        painter is constructed. Same family of trap, different point in the frame.
        """
        context = QtGui.QOpenGLContext.currentContext()
        if context is None:  # pragma: no cover - no current context during teardown
            return
        context.functions().glActiveTexture(GL_TEXTURE0)

    @staticmethod
    def _blit_text(
        painter: QtGui.QPainter,
        baseline: QtCore.QPointF,
        text: str,
        font: QtGui.QFont,
        color: str,
        ratio: float,
    ) -> None:
        """Draw one text run at ``baseline``, rasterized off the GL glyph path.

        Positionally equivalent to ``painter.drawText(baseline, text)``; see
        :func:`_text_image` for why it cannot be that call.

        The destination is snapped to a whole device pixel. These labels are anchored to
        *projected* world points, so their coordinates are fractional in general, and
        ``drawImage`` at a fractional offset resamples -- which would soften the very
        glyphs this went to the trouble of rasterizing sharply.
        """
        image, offset = _text_image(text, font, QtGui.QColor(color), ratio)
        top_left = baseline + offset
        painter.drawImage(
            QtCore.QPointF(
                round(top_left.x() * ratio) / ratio, round(top_left.y() * ratio) / ratio
            ),
            image,
        )

    def _project_to_widget(
        self, point: NDArray[np.float64], vp: NDArray[np.float64]
    ) -> QtCore.QPointF | None:
        """World point to widget pixels, or ``None`` when it is behind the camera."""
        clip = np.asarray(vp, dtype=np.float64) @ np.array([*point, 1.0])
        if clip[3] <= 1e-9:
            return None
        ndc = clip[:2] / clip[3]
        return QtCore.QPointF(
            float((ndc[0] + 1.0) * 0.5 * self.width()),
            float((1.0 - ndc[1]) * 0.5 * self.height()),
        )

    def _stats_lines(self) -> list[str]:
        """What the statistics overlay reports.

        CPU wall time per pass, and labelled as such. Reporting these as GPU times would
        need timer queries; quoting the CPU submit time as if it were the GPU cost is the
        kind of number that sends someone optimising the wrong pass for a week.
        """
        triangles = sum(
            int(n.n_triangles) for n in self.scene if isinstance(n, MeshNode) and n.visible
        )
        lines = [
            f"frame        {self._frame_ms:6.2f} ms  (CPU submit)",
            f"raster       {self._pass_ms.get('raster', 0.0):6.2f} ms",
            f"object ids   {self._pass_ms.get('ids', 0.0):6.2f} ms",
            f"resolve      {self._pass_ms.get('resolve', 0.0):6.2f} ms",
            f"outline      {self._pass_ms.get('outline', 0.0):6.2f} ms",
            f"overlays     {self._pass_ms.get('overlay', 0.0):6.2f} ms",
            f"MSAA         {self._effective_samples}x"
            + (f"  (of {self.capabilities.max_samples} max)" if self.capabilities else ""),
            f"render scale {self._last_render_scale:.2f}",
            f"objects      {len(self._id_order)} picked  |  {triangles} triangles",
        ]
        return lines

    def _paint_gl_error(self) -> None:
        """Paint an explanation over the viewport when there is no GL context.

        Uses QPainter, which needs no GL context of its own, so this works precisely in
        the situation where everything else does not.
        """
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#241f1f"))
        painter.setPen(QtGui.QColor("#d95c4a"))
        font = painter.font()
        font.setPointSize(11)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            self.rect().adjusted(24, 24, -24, -24),
            int(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft),
            "3D viewport unavailable: no OpenGL context.",
        )
        font.setBold(False)
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#c8c8c8"))
        detail = (
            f"{self._gl_error or 'unknown error'}\n\n"
            "The X-ray renderer is NOT affected: it runs on CUDA (or the CPU), not on\n"
            "OpenGL. Rendering, the API and batch generation all work normally --\n"
            "use the X-ray Render View dock (F9) instead of the 3D preview.\n\n"
            "Common fixes on Linux / WSL:\n"
            "  - install the Qt xcb dependency:  sudo apt install libxcb-cursor0\n"
            "  - install the GL dev symlink:     sudo apt install libgl-dev\n"
            "  - force software rendering:       LIBGL_ALWAYS_SOFTWARE=1 xraysim-gui\n"
            "  - force the X11 backend:          QT_QPA_PLATFORM=xcb xraysim-gui"
        )
        painter.drawText(
            self.rect().adjusted(24, 56, -24, -24),
            int(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft),
            detail,
        )
        painter.end()

    def _restore_gl_state(self) -> None:
        """Put back the GL state Qt's own paint engine takes away.

        ``QPainter`` on a ``QOpenGLWidget`` -- which is how the pivot labels, the volume
        orientation letters and the statistics overlay are drawn -- runs Qt's OpenGL paint
        engine. It configures the context for 2D work and leaves it that way. Measured
        here, it returns with ``GL_MULTISAMPLE``, ``GL_BLEND`` and ``GL_DEPTH_TEST`` all
        disabled, and the blend source factor switched from ``GL_SRC_ALPHA`` to
        ``GL_ONE`` -- Qt composites premultiplied alpha.

        Two of the three flags repair themselves by accident, because the ID pass toggles
        blending and the background pass toggles depth testing. The other two do not, and
        together they are the whole bug:

        * nothing re-enables multisampling, so every later frame rasterises one sample per
          pixel into a framebuffer that is still multisampled. The resolve averages four
          identical samples, the reported sample count stays at 4x, and the viewport
          silently loses its anti-aliasing;
        * nothing restores the blend factor, so everything drawn with straight alpha --
          the analytic grid, whose lines *are* alpha coverage, and the wire gadgets --
          composites at full intensity instead of being scaled by its alpha. Lines come
          out bright and coarse. Opaque geometry is unaffected, which is why the symptom
          looks like "the grid broke" rather than "blending broke".

        Turning the overlay back off does not undo any of it: the damage is to context
        state, not to anything the overlay owns. Hence re-asserting at the top of every
        frame rather than saving and restoring around the painter.
        """
        context = QtGui.QOpenGLContext.currentContext()
        if context is None:  # pragma: no cover - no current context during teardown
            return
        functions = context.functions()
        for flag in QT_CLOBBERED_GL_FLAGS:
            functions.glEnable(flag)
        functions.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
