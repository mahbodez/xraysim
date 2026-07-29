"""Rasterizing the viewport's text overlays to images, off Qt's GL glyph cache.

Split out of ``gl_viewport.py``; the behaviour is unchanged. See
``docs/viewport.md`` for why these draw onto a ``QImage`` rather than onto the
widget.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui

__all__ = ["TEXT_IMAGE_PAD_PX", "_blank_overlay_image", "_stats_image", "_text_image"]


TEXT_IMAGE_PAD_PX = 1.0
"""Logical-pixel guard band around a rasterized text run.

The image is sized from the advance width and the line height, both of which bound the
*layout* rather than the ink: anti-aliasing spreads coverage about a pixel further, and a
negative left bearing puts part of a glyph left of the baseline origin. One pixel on each
side keeps both inside the image instead of clipped against its edge.
"""


def _blank_overlay_image(width: float, height: float, ratio: float) -> QtGui.QImage:
    """A transparent premultiplied image of ``width`` x ``height`` *logical* pixels.

    Sized in device pixels and tagged with the ratio, so a painter on it takes logical
    coordinates and ``drawImage`` places it at logical size -- the overlay is authored once
    and is correct on a HiDPI display without a second code path.
    """
    image = QtGui.QImage(
        max(int(width * ratio + 0.5), 1),
        max(int(height * ratio + 0.5), 1),
        QtGui.QImage.Format.Format_ARGB32_Premultiplied,
    )
    image.setDevicePixelRatio(ratio)
    image.fill(QtCore.Qt.GlobalColor.transparent)
    return image


def _text_image(
    text: str, font: QtGui.QFont, color: QtGui.QColor, ratio: float
) -> tuple[QtGui.QImage, QtCore.QPointF]:
    """Rasterize one run of text, with the offset from its baseline origin to the image.

    Returns ``(image, offset)`` for ``painter.drawImage(baseline + offset, image)``, so the
    caller keeps passing the same baseline point it passed to ``drawText``.

    Why this exists: ``QPainter.drawText`` **on the viewport** goes through Qt's OpenGL
    glyph cache, and on this context that cache returns eroded glyphs -- strokes broken
    into speckle, unreadable at the sizes these overlays use. Measured against a raster
    rendering of the identical string, font, size and colour, the difference is entirely in
    the glyph path: ``drawImage`` through the *same* GL paint engine is pixel-exact. So the
    text is rasterized here by the raster engine and blitted as an image.

    This is not a text renderer. There is no glyph atlas, no cache and no DPI handling of
    our own -- Qt still shapes, hints and rasterizes every glyph. Only the surface it
    rasterizes onto has changed.
    """
    metrics = QtGui.QFontMetricsF(font)
    # Sized from the advance and the line metrics rather than from ``boundingRect``.
    # ``boundingRect`` is a glyph-outline bound, and when the font engine cannot supply one
    # it does not fail -- it returns ``glyph_metrics_t``'s invalid sentinel, an origin of
    # (100000, 100000). Used as a blit offset that puts the label a hundred thousand pixels
    # off screen, so the text does not look wrong, it silently is not there. The offscreen
    # Qt platform hits exactly that. Advance, ascent and descent are always well defined.
    baseline = QtCore.QPointF(TEXT_IMAGE_PAD_PX, TEXT_IMAGE_PAD_PX + metrics.ascent())
    image = _blank_overlay_image(
        metrics.horizontalAdvance(text) + 2.0 * TEXT_IMAGE_PAD_PX,
        metrics.height() + 2.0 * TEXT_IMAGE_PAD_PX,
        ratio,
    )
    painter = QtGui.QPainter(image)
    try:
        painter.setFont(font)
        painter.setPen(color)
        painter.drawText(baseline, text)
    finally:
        painter.end()
    return image, QtCore.QPointF(-baseline.x(), -baseline.y())


def _stats_image(lines: list[str], font: QtGui.QFont, ratio: float) -> QtGui.QImage:
    """Rasterize the whole statistics box -- backing panel and every line -- as one image.

    One image rather than one per line, because the panel and the text share a single
    ``drawImage``; and rasterized rather than drawn on the viewport for the reason in
    :func:`_text_image`. The geometry is unchanged from when this was a ``fillRect`` plus a
    ``drawText`` per line, so the box looks exactly as it always did.
    """
    metrics = QtGui.QFontMetricsF(font)
    width = max(metrics.horizontalAdvance(line) for line in lines) + 16
    height = metrics.height() * len(lines) + 12
    image = _blank_overlay_image(width, height, ratio)
    painter = QtGui.QPainter(image)
    try:
        painter.fillRect(QtCore.QRectF(0.0, 0.0, width, height), QtGui.QColor(16, 18, 20, 190))
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#c9d3de"))
        for index, line in enumerate(lines):
            painter.drawText(
                QtCore.QPointF(8.0, 8.0 + metrics.ascent() + index * metrics.height()), line
            )
    finally:
        painter.end()
    return image
