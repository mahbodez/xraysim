"""The scrubbable numeric field (spec v2 section 4).

In a DCC, numeric entry is a *primary* interaction: SID, angles, kVp and positions get
adjusted hundreds of times in a session. ``QDoubleSpinBox`` -- a text field and two tiny
arrows -- is the wrong shape for that, and subclassing it is worse: its internal
validator, stepping and focus handling fight every feature below. So this composes a
``QLineEdit`` inside a custom-painted ``QWidget`` and owns the interaction outright.

What the widget does that a spin box does not:

* **Scrub.** Drag horizontally on the body (Blender convention) *or* vertically on the
  arrow column (3ds Max convention). Users of either application find what they expect.
* **Disambiguate drag from click** properly: a press arms a potential drag; 4 px of
  motion commits to scrubbing, while a release inside 4 px and 250 ms opens text entry
  with the content selected. Escape reverts either.
* **Modifier gearing.** Shift is fine (x0.1), Ctrl is coarse (x10), both is finer still
  (x0.01) -- identical in every field in the application.
* **Logarithmic fields.** mAs, opacity and exposure span decades, so their scrub delta
  scales with the magnitude of the value. Whether a field is logarithmic is declared in
  the settings schema, not at each widget instantiation.
* **Expressions and units.** ``1800/2``, ``sqrt(2)*100``, ``x*1.5`` and ``5cm`` all work,
  parsed by the restricted AST walker in :mod:`xraysim.core.expressions`. A bad
  expression shows an inline error state, never a modal dialog.
* **One undo entry per interaction.** ``editingStarted`` / ``editingFinished`` bracket a
  drag or a text edit so the host can wrap it in ``begin_group`` / ``end_group``
  (section 4.4).
"""

from __future__ import annotations

import math
import sys
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.expressions import ExpressionError, evaluate_in_unit

__all__ = ["NumericField"]

DRAG_THRESHOLD_PX = 4
"""Motion beyond this commits to a drag rather than a click (section 4.3)."""

CLICK_MS = 250
"""A release within the threshold *and* this long opens text entry."""

ARROW_WIDTH = 15
"""Width of the stepper column, in device-independent pixels."""

EDGE_MARGIN = 24
"""How close to a screen edge the cursor may get before it is warped back."""

_WARP_SUPPORTED = sys.platform != "darwin"
"""Cursor warping fights the macOS cursor-association delay and produces visible jumps.

There the widget accumulates deltas with a normal, clamped cursor instead: less pleasant
than infinite drag, but shipping a janky warp is worse than not warping.
"""


class NumericField(QtWidgets.QWidget):
    """A scrubbable, expression-aware numeric field.

    The public surface intentionally mirrors the parts of ``QDoubleSpinBox`` that calling
    code actually used (:meth:`value`, :meth:`setValue`, :meth:`setRange`,
    ``valueChanged``), so replacing a spin box is a mechanical edit rather than a
    rewrite of its panel.
    """

    valueChanged = QtCore.Signal(float)
    """Emitted whenever the value changes, including during a scrub."""

    valueCommitted = QtCore.Signal(float)
    """Emitted once when an interaction ends with a changed value."""

    editingStarted = QtCore.Signal()
    """A drag or text edit began -- open an undo group here."""

    editingFinished = QtCore.Signal()
    """That interaction ended -- close the undo group here."""

    def __init__(
        self,
        *,
        value: float = 0.0,
        minimum: float = -1.0e12,
        maximum: float = 1.0e12,
        step: float = 1.0,
        decimals: int = 3,
        unit: str = "",
        logarithmic: bool = False,
        integer: bool = False,
        wrap: bool = False,
        default: float | None = None,
        show_fill: bool = False,
        axis_color: str | None = None,
        settings_path: str | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._minimum = float(minimum)
        self._maximum = float(maximum)
        self._step = float(step)
        self._decimals = 0 if integer else int(decimals)
        self._unit = unit
        self._logarithmic = bool(logarithmic)
        self._integer = bool(integer)
        self._wrap = bool(wrap)
        self._show_fill = bool(show_fill) and math.isfinite(minimum) and math.isfinite(maximum)
        self._axis_color = axis_color
        self.settings_path = settings_path
        self._default = float(default) if default is not None else self._clamp(float(value))
        self._value = self._clamp(float(value))

        # --- interaction state ---
        self._armed = False
        self._dragging = False
        self._vertical = False
        self._press_global = QtCore.QPoint()
        self._press_local = QtCore.QPoint()
        self._last_global = QtCore.QPoint()
        self._press_value = 0.0
        self._accumulated = 0.0
        self._press_time = QtCore.QElapsedTimer()
        self._interaction_start_value = 0.0
        self._error = False
        self._link_group: list[NumericField] = []

        self._edit = QtWidgets.QLineEdit(self)
        self._edit.hide()
        self._edit.setFrame(False)
        self._edit.returnPressed.connect(self._commit_text)
        self._edit.installEventFilter(self)

        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setCursor(QtCore.Qt.CursorShape.SizeHorCursor)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_menu)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover, True)

    # ------------------------------------------------------------------ value API
    def value(self) -> float:
        """The current value."""
        return self._value

    def setValue(self, value: float) -> None:
        """Set the value programmatically (no undo group, no commit signal)."""
        new = self._clamp(float(value))
        if new == self._value:
            return
        self._value = new
        self.update()
        self.valueChanged.emit(new)

    def setRange(self, minimum: float, maximum: float) -> None:
        """Set the bounds, re-clamping the current value."""
        self._minimum, self._maximum = float(minimum), float(maximum)
        self._show_fill = self._show_fill and math.isfinite(minimum) and math.isfinite(maximum)
        self.setValue(self._value)

    def minimum(self) -> float:
        """Lower bound."""
        return self._minimum

    def maximum(self) -> float:
        """Upper bound."""
        return self._maximum

    def setSingleStep(self, step: float) -> None:
        """Set the keyboard/scrub step."""
        self._step = float(step)

    def singleStep(self) -> float:
        """Keyboard/scrub step."""
        return self._step

    def setDecimals(self, decimals: int) -> None:
        """Displayed decimal places."""
        self._decimals = int(decimals)
        self.update()

    def decimals(self) -> int:
        """Displayed decimal places."""
        return self._decimals

    def setSuffix(self, suffix: str) -> None:
        """Set the unit suffix. Accepts the ``" mm"`` form spin boxes used."""
        self._unit = suffix.strip()
        self.update()

    def suffix(self) -> str:
        """The unit suffix."""
        return self._unit

    def setDefaultValue(self, value: float) -> None:
        """The value "Reset to default" restores."""
        self._default = self._clamp(float(value))

    def defaultValue(self) -> float:
        """The value "Reset to default" restores."""
        return self._default

    def setKeyboardTracking(self, _tracking: bool) -> None:
        """Accepted for source compatibility with ``QAbstractSpinBox``; always off.

        This widget only emits on a real edit, so per-keystroke tracking -- the thing the
        spin-box flag turned off -- never happens in the first place.
        """

    def setAccelerated(self, _accelerated: bool) -> None:
        """Accepted for source compatibility with ``QAbstractSpinBox``; scrubbing replaces it."""

    def setLinkGroup(self, fields: list[NumericField]) -> None:
        """Fields that scrub together with this one (the vector link toggle)."""
        self._link_group = [f for f in fields if f is not self]

    # ------------------------------------------------------------------ geometry
    def sizeHint(self) -> QtCore.QSize:
        """Enough for a readable value plus the stepper column."""
        metrics = self.fontMetrics()
        text = self._format(-88888.0) + (f" {self._unit}" if self._unit else "")
        return QtCore.QSize(
            metrics.horizontalAdvance(text) + ARROW_WIDTH + 16,
            max(metrics.height() + 8, 22),
        )

    def minimumSizeHint(self) -> QtCore.QSize:
        """Small enough that three of these fit a narrow dock without clipping.

        The old spin boxes demanded room for their widest possible value and refused to
        shrink, which is how a Z field and its buttons came to be clipped out of the
        command panel entirely.
        """
        metrics = self.fontMetrics()
        return QtCore.QSize(
            metrics.horizontalAdvance("-000.00") + ARROW_WIDTH + 10,
            max(metrics.height() + 8, 22),
        )

    def _arrow_rect(self) -> QtCore.QRect:
        return QtCore.QRect(self.width() - ARROW_WIDTH, 0, ARROW_WIDTH, self.height())

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        """Draw the frame, optional fill bar, value, unit and stepper arrows."""
        from xraysim.gui.theme import current_colors

        colors = current_colors()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(0, 0, -1, -1)

        border = QtGui.QColor(colors["error"] if self._error else colors["border"])
        if self.hasFocus() and not self._error:
            border = QtGui.QColor(colors["accent"])
        painter.setPen(QtGui.QPen(border, 1))
        painter.setBrush(QtGui.QColor(colors["panel_dark"]))
        painter.drawRoundedRect(rect, 2, 2)

        if self._show_fill:
            span = self._maximum - self._minimum
            fraction = 0.0 if span <= 0 else (self._value - self._minimum) / span
            fill = QtCore.QRectF(rect)
            fill.setWidth(max(0.0, min(1.0, fraction)) * (rect.width() - ARROW_WIDTH))
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(colors["accent_dim"]))
            painter.drawRoundedRect(fill.adjusted(1, 1, 0, -1), 2, 2)

        if not self._edit.isVisible():
            text_color = QtGui.QColor(self._axis_color or colors["text"])
            painter.setPen(text_color)
            text_rect = rect.adjusted(6, 0, -ARROW_WIDTH - 4, 0)
            label = self._format(self._value)
            if self._unit:
                label = f"{label} {self._unit}"
            painter.drawText(
                text_rect,
                int(QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignRight),
                label,
            )

        self._paint_arrows(painter, QtGui.QColor(colors["text_dim"]))
        painter.end()

    def _paint_arrows(self, painter: QtGui.QPainter, color: QtGui.QColor) -> None:
        """Two small triangles marking the vertical-scrub column."""
        area = self._arrow_rect()
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(color)
        cx = area.center().x() + 1
        cy = area.center().y()
        size = 3
        painter.drawPolygon(
            QtGui.QPolygon(
                [
                    QtCore.QPoint(cx - size, cy - 2),
                    QtCore.QPoint(cx + size, cy - 2),
                    QtCore.QPoint(cx, cy - 2 - size),
                ]
            )
        )
        painter.drawPolygon(
            QtGui.QPolygon(
                [
                    QtCore.QPoint(cx - size, cy + 2),
                    QtCore.QPoint(cx + size, cy + 2),
                    QtCore.QPoint(cx, cy + 2 + size),
                ]
            )
        )

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Keep the hidden editor aligned with the field body."""
        self._edit.setGeometry(self.rect().adjusted(4, 2, -ARROW_WIDTH - 2, -2))
        super().resizeEvent(event)

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Arm a potential drag; the release decides whether it was a click."""
        if event.button() is not QtCore.Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
        self._armed = True
        self._dragging = False
        self._vertical = self._arrow_rect().contains(event.position().toPoint())
        self._press_global = event.globalPosition().toPoint()
        self._press_local = event.position().toPoint()
        self._last_global = self._press_global
        self._press_value = self._value
        self._accumulated = 0.0
        self._press_time.start()
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Commit to scrubbing once past the threshold, then track the delta."""
        if not self._armed:
            super().mouseMoveEvent(event)
            return
        current = event.globalPosition().toPoint()
        if not self._dragging:
            travel = (current - self._press_global).manhattanLength()
            if travel < DRAG_THRESHOLD_PX:
                event.accept()
                return
            self._begin_drag()

        delta = current - self._last_global
        pixels = float(-delta.y() if self._vertical else delta.x())
        self._accumulated += pixels
        self._last_global = current
        self._apply_scrub(event.modifiers())
        self._maybe_warp(current)
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """End the scrub, or open text entry when the gesture was a click."""
        if event.button() is not QtCore.Qt.MouseButton.LeftButton or not self._armed:
            super().mouseReleaseEvent(event)
            return
        self._armed = False
        if self._dragging:
            self._end_drag()
        elif self._press_time.elapsed() <= CLICK_MS:
            self.begin_text_edit()
        event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        """A double click is unambiguously text entry."""
        self.begin_text_edit()
        event.accept()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Wheel steps the value, with the same modifier gearing as a drag."""
        if not self.hasFocus():
            event.ignore()
            return
        notches = event.angleDelta().y() / 120.0
        self._step_by(notches, event.modifiers())
        event.accept()

    # ------------------------------------------------------------------ scrubbing
    def _begin_drag(self) -> None:
        """Enter scrub mode: hide the cursor and open the undo group."""
        self._dragging = True
        self._interaction_start_value = self._value
        self.editingStarted.emit()
        for field in self._link_group:
            field._interaction_start_value = field._value
        if _WARP_SUPPORTED:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.BlankCursor)

    def _end_drag(self) -> None:
        """Leave scrub mode, restore the cursor, close the undo group."""
        self._dragging = False
        if _WARP_SUPPORTED:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtGui.QCursor.setPos(self._press_global)
        self.editingFinished.emit()
        if self._value != self._interaction_start_value:
            self.valueCommitted.emit(self._value)

    def _apply_scrub(self, modifiers: QtCore.Qt.KeyboardModifier) -> None:
        """``delta = pixels * sensitivity * step * modifier * scale`` (section 4.3)."""
        delta = self._accumulated * _sensitivity() * self._step * _modifier(modifiers)
        delta *= self._scale_factor()
        self._set_from_interaction(self._press_value + delta)
        for field in self._link_group:
            field._set_from_interaction(
                field._interaction_start_value
                + self._accumulated * _sensitivity() * field._step
                * _modifier(modifiers) * field._scale_factor()
            )

    def _scale_factor(self) -> float:
        """1 for a linear field; the value's own magnitude for a logarithmic one.

        Without this, dragging an mAs field from 0.05 to 200 either takes a kilometre of
        mouse travel or makes the low end unusable.
        """
        if not self._logarithmic:
            return 1.0
        anchor = abs(self._press_value if self._dragging else self._value)
        floor = abs(self._step) if self._step else 1e-3
        return max(anchor, floor)

    def _set_from_interaction(self, raw: float) -> None:
        """Apply a scrubbed value, emitting ``valueChanged`` for live feedback."""
        new = self._clamp(raw)
        if new == self._value:
            return
        self._value = new
        self.update()
        self.valueChanged.emit(new)

    def _maybe_warp(self, current: QtCore.QPoint) -> None:
        """Infinite drag: wrap the pointer at the screen edge (section 4.3)."""
        if not _WARP_SUPPORTED or not _infinite_drag_enabled():
            return
        screen = self.screen()
        if screen is None:
            return
        area = screen.geometry()
        if (
            current.x() - area.left() < EDGE_MARGIN
            or area.right() - current.x() < EDGE_MARGIN
            or current.y() - area.top() < EDGE_MARGIN
            or area.bottom() - current.y() < EDGE_MARGIN
        ):
            QtGui.QCursor.setPos(self._press_global)
            self._last_global = self._press_global

    # ------------------------------------------------------------------ keyboard
    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Arrow / page / home / end stepping, and type-to-edit."""
        key = event.key()
        modifiers = event.modifiers()
        if key == QtCore.Qt.Key.Key_Up:
            self._step_by(1.0, modifiers)
        elif key == QtCore.Qt.Key.Key_Down:
            self._step_by(-1.0, modifiers)
        elif key == QtCore.Qt.Key.Key_PageUp:
            self._step_by(10.0, modifiers)
        elif key == QtCore.Qt.Key.Key_PageDown:
            self._step_by(-10.0, modifiers)
        elif key == QtCore.Qt.Key.Key_Home and math.isfinite(self._minimum):
            self._commit_value(self._minimum)
        elif key == QtCore.Qt.Key.Key_End and math.isfinite(self._maximum):
            self._commit_value(self._maximum)
        elif key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter, QtCore.Qt.Key.Key_F2):
            self.begin_text_edit()
        elif event.text() and (event.text()[0].isdigit() or event.text()[0] in "-.+"):
            self.begin_text_edit(event.text())
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def _step_by(self, notches: float, modifiers: QtCore.Qt.KeyboardModifier) -> None:
        """One keyboard/wheel step, geared by the modifiers and the log flag."""
        delta = notches * self._step * _modifier(modifiers) * self._scale_factor()
        self._commit_value(self._value + delta)

    def _commit_value(self, raw: float) -> None:
        """A discrete edit: one undo group, one value change."""
        new = self._clamp(raw)
        if new == self._value:
            return
        self.editingStarted.emit()
        self._value = new
        self.update()
        self.valueChanged.emit(new)
        self.editingFinished.emit()
        self.valueCommitted.emit(new)

    # ------------------------------------------------------------------ text entry
    def begin_text_edit(self, initial: str | None = None) -> None:
        """Open the inline editor with the content selected (or a typed character)."""
        self._interaction_start_value = self._value
        self._set_error(False)
        self._edit.setText(initial if initial is not None else self._format(self._value))
        self._edit.setGeometry(self.rect().adjusted(4, 2, -ARROW_WIDTH - 2, -2))
        self._edit.show()
        self._edit.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        if initial is None:
            self._edit.selectAll()
        else:
            self._edit.setCursorPosition(len(self._edit.text()))
        self.editingStarted.emit()
        self.update()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Escape reverts; focus-out commits."""
        if watched is self._edit:
            if event.type() is QtCore.QEvent.Type.KeyPress:
                assert isinstance(event, QtGui.QKeyEvent)
                if event.key() == QtCore.Qt.Key.Key_Escape:
                    self._cancel_text()
                    return True
            elif event.type() is QtCore.QEvent.Type.FocusOut and self._edit.isVisible():
                self._commit_text()
                return False
        return super().eventFilter(watched, event)

    def _commit_text(self) -> None:
        """Parse the editor contents; keep the editor open on an error."""
        text = self._edit.text().strip()
        if not text:
            self._cancel_text()
            return
        try:
            parsed = self._parse(text)
        except ExpressionError as exc:
            self._set_error(True, str(exc))
            return
        self._set_error(False)
        self._edit.hide()
        new = self._clamp(parsed)
        changed = new != self._value
        self._value = new
        self.update()
        if changed:
            self.valueChanged.emit(new)
        self.editingFinished.emit()
        if new != self._interaction_start_value:
            self.valueCommitted.emit(new)
        self.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    def _cancel_text(self) -> None:
        """Escape: discard the edit and close the undo group without a change."""
        self._set_error(False)
        self._edit.hide()
        self.setValue(self._interaction_start_value)
        self.editingFinished.emit()
        self.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        self.update()

    def _set_error(self, error: bool, message: str = "") -> None:
        """Inline error state: red border plus a tooltip, never a modal dialog."""
        self._error = error
        self._edit.setToolTip(message)
        if error and message:
            QtWidgets.QToolTip.showText(self.mapToGlobal(QtCore.QPoint(0, self.height())), message)
        self.update()

    # ------------------------------------------------------------------ menu
    def _show_menu(self, position: QtCore.QPoint) -> None:
        """Reset / Copy / Paste / Set as default (section 4.3)."""
        menu = QtWidgets.QMenu(self)
        reset = menu.addAction("Reset to default")
        reset.triggered.connect(lambda: self._commit_value(self._default))
        menu.addSeparator()
        copy = menu.addAction("Copy")
        copy.triggered.connect(self.copy_value)
        paste = menu.addAction("Paste")
        paste.triggered.connect(self.paste_value)
        parent = self.parent()
        if hasattr(parent, "copy_all") and hasattr(parent, "paste_all"):
            menu.addSeparator()
            copy_all = menu.addAction("Copy all")
            copy_all.triggered.connect(parent.copy_all)
            paste_all = menu.addAction("Paste all")
            paste_all.triggered.connect(parent.paste_all)
        if self.settings_path:
            menu.addSeparator()
            as_default = menu.addAction("Set as default")
            as_default.setToolTip(f"Write {self.settings_path} to your preferences")
            as_default.triggered.connect(self._set_as_default)
        menu.exec(self.mapToGlobal(position))

    def copy_value(self) -> None:
        """Copy the numeric value (no unit, so it pastes into anything)."""
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._format(self._value))

    def paste_value(self) -> None:
        """Paste, running the clipboard text through the same expression parser."""
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is None:
            return
        try:
            parsed = self._parse(clipboard.text())
        except ExpressionError as exc:
            self._set_error(True, str(exc))
            return
        self._commit_value(parsed)

    def _parse(self, text: str) -> float:
        """Text to a number, honouring ``app.expression_input``.

        With expressions off the field still accepts a unit suffix -- '5cm' is a value,
        not a formula -- but '1800/2' is rejected rather than evaluated. Turning the
        setting off is a request for a plain numeric field, not for a differently
        surprising one.
        """
        from xraysim.core.settings import settings

        if settings().get("app.expression_input"):
            return float(evaluate_in_unit(text, unit=self._unit, x=self._value))
        from xraysim.core.units import convert_unit, split_unit_suffix

        number, suffix = split_unit_suffix(text.strip())
        try:
            value = float(number)
        except ValueError as exc:
            raise ExpressionError(f"not a number: {text!r}") from exc
        return convert_unit(value, suffix, self._unit) if suffix else value

    def _set_as_default(self) -> None:
        """Write the current value into the user's preferences (section 4.3)."""
        from xraysim.core.settings import Layer, save_preferences, settings

        if not self.settings_path:
            return
        store = settings()
        store.set(self.settings_path, self._value, layer=Layer.USER)
        save_preferences(store)

    # ------------------------------------------------------------------ helpers
    def _clamp(self, value: float) -> float:
        """Bound, wrap and round a candidate value."""
        if not math.isfinite(value):
            return self._value
        if self._wrap and math.isfinite(self._minimum) and math.isfinite(self._maximum):
            span = self._maximum - self._minimum
            if span > 0:
                value = self._minimum + math.fmod(value - self._minimum, span)
                if value < self._minimum:
                    value += span
        value = max(self._minimum, min(self._maximum, value))
        if self._integer:
            return float(round(value))
        return round(value, max(self._decimals, 0) + 6)

    def _format(self, value: float) -> str:
        """Display form, without the unit."""
        if self._integer:
            return f"{round(value)}"
        return f"{value:.{self._decimals}f}"

    def text(self) -> str:
        """The displayed text, for tests and for accessibility."""
        return self._format(self._value) + (f" {self._unit}" if self._unit else "")


# --------------------------------------------------------------------------- gearing
def _modifier(modifiers: QtCore.Qt.KeyboardModifier) -> float:
    """Shift fine, Ctrl coarse, both finer still -- identical in every field."""
    from xraysim.core.settings import settings

    store = settings()
    shift = bool(modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier)
    ctrl = bool(modifiers & QtCore.Qt.KeyboardModifier.ControlModifier)
    fine = float(store.get("app.scrub_fine"))
    coarse = float(store.get("app.scrub_coarse"))
    if shift and ctrl:
        return fine * fine
    if shift:
        return fine
    if ctrl:
        return coarse
    return 1.0


def _sensitivity() -> float:
    """Pixels-to-value gain, from the settings schema."""
    from xraysim.core.settings import settings

    return float(settings().get("app.scrub_sensitivity"))


def _infinite_drag_enabled() -> bool:
    """Whether the pointer wraps at the screen edge."""
    from xraysim.core.settings import settings

    return bool(settings().get("app.scrub_infinite"))


def field_from_spec(spec: Any, value: float, **overrides: Any) -> NumericField:
    """Build a field from a :class:`~xraysim.core.settings.spec.FieldSpec`.

    This is what keeps the generated Preferences dialog honest: range, unit, decimals,
    step and the log/linear choice all come from the one declaration, not from the call
    site.
    """
    kwargs: dict[str, Any] = {
        "value": value,
        "minimum": spec.minimum if spec.minimum is not None else -1.0e12,
        "maximum": spec.maximum if spec.maximum is not None else 1.0e12,
        "step": spec.step if spec.step is not None else 1.0,
        "decimals": spec.decimals,
        "unit": spec.unit,
        "logarithmic": spec.logarithmic,
        "default": spec.default,
        "settings_path": spec.path,
    }
    kwargs.update(overrides)
    return NumericField(**kwargs)
