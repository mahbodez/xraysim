"""The numeric widget family (spec v2 section 4.2).

``ScrubSpin`` (unbounded float), ``ScrubSlider`` (bounded, with an in-field fill bar),
``IntSpin``, ``AngleField``, ``UnitField``, ``Vector3Field`` and ``RangeField``.

Every one of them is the same :class:`~.base.NumericField` interaction with different
configuration, which is the point: Shift and Ctrl mean the same thing, expressions parse
the same way, and a drag produces one undo entry, in every numeric field in the
application.
"""

from __future__ import annotations

import math

from PySide6 import QtCore, QtWidgets

from xraysim.gui.widgets.numeric.base import NumericField

__all__ = [
    "AngleField",
    "IntSpin",
    "RangeField",
    "ScrubSlider",
    "ScrubSpin",
    "UnitField",
    "Vector3Field",
]


class ScrubSpin(NumericField):
    """An unbounded float field."""

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("minimum", -1.0e12)
        kwargs.setdefault("maximum", 1.0e12)
        super().__init__(**kwargs)  # type: ignore[arg-type]


class ScrubSlider(NumericField):
    """A bounded field that shows its position as an in-field fill bar."""

    def __init__(self, minimum: float, maximum: float, **kwargs: object) -> None:
        kwargs.setdefault("show_fill", True)
        kwargs.setdefault("step", (maximum - minimum) / 200.0 or 1.0)
        super().__init__(minimum=minimum, maximum=maximum, **kwargs)  # type: ignore[arg-type]


class IntSpin(NumericField):
    """An integer field."""

    def __init__(self, **kwargs: object) -> None:
        kwargs["integer"] = True
        kwargs.setdefault("step", 1.0)
        kwargs.setdefault("decimals", 0)
        super().__init__(**kwargs)  # type: ignore[arg-type]

    def value(self) -> int:  # type: ignore[override]
        """The current value, as an int."""
        return round(super().value())


class AngleField(NumericField):
    """Degrees, optionally wrapping.

    ``normalise`` picks the convention: ``"signed"`` keeps angles in [-180, 180],
    ``"positive"`` in [0, 360), and ``"free"`` lets them accumulate past a full turn --
    which matters when the number is a *rotation applied*, not an orientation.
    """

    def __init__(self, normalise: str = "signed", **kwargs: object) -> None:
        kwargs.setdefault("unit", "deg")
        kwargs.setdefault("step", 1.0)
        kwargs.setdefault("decimals", 2)
        if normalise == "signed":
            kwargs.setdefault("minimum", -180.0)
            kwargs.setdefault("maximum", 180.0)
            kwargs.setdefault("wrap", True)
        elif normalise == "positive":
            kwargs.setdefault("minimum", 0.0)
            kwargs.setdefault("maximum", 360.0)
            kwargs.setdefault("wrap", True)
        else:
            kwargs.setdefault("minimum", -3600.0)
            kwargs.setdefault("maximum", 3600.0)
        super().__init__(**kwargs)  # type: ignore[arg-type]


class UnitField(NumericField):
    """A length field in millimetres that accepts any length unit as input."""

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("unit", "mm")
        kwargs.setdefault("decimals", 2)
        super().__init__(**kwargs)  # type: ignore[arg-type]


class _CompositeField(QtWidgets.QWidget):
    """Shared plumbing for the multi-component fields."""

    valueChanged = QtCore.Signal()
    editingStarted = QtCore.Signal()
    editingFinished = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.fields: list[NumericField] = []
        self._editing = False
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
        )

    def _adopt(self, field: NumericField) -> NumericField:
        """Wire one component's signals into the composite's."""
        field.valueChanged.connect(lambda _v: self.valueChanged.emit())
        field.editingStarted.connect(self._on_child_started)
        field.editingFinished.connect(self._on_child_finished)
        self.fields.append(field)
        return field

    def _on_child_started(self) -> None:
        """One undo group for the whole composite, however many components move."""
        if self._editing:
            return
        self._editing = True
        self.editingStarted.emit()

    def _on_child_finished(self) -> None:
        if not self._editing:
            return
        self._editing = False
        self.editingFinished.emit()

    def values(self) -> list[float]:
        """Component values."""
        return [f.value() for f in self.fields]

    def setValues(self, values: list[float] | tuple[float, ...]) -> None:
        """Set every component without emitting an interaction."""
        for field, value in zip(self.fields, values):
            field.blockSignals(True)
            field.setValue(float(value))
            field.blockSignals(False)
        self.update()

    def copy_all(self) -> None:
        """Copy every component as a comma-separated list."""
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(", ".join(f._format(f.value()) for f in self.fields))

    def paste_all(self) -> None:
        """Paste a comma-separated list across the components."""
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is None:
            return
        from xraysim.core.expressions import ExpressionError, evaluate_in_unit

        parts = [p for p in clipboard.text().replace(",", " ").split() if p]
        if len(parts) != len(self.fields):
            return
        parsed: list[float] = []
        for field, part in zip(self.fields, parts):
            try:
                parsed.append(evaluate_in_unit(part, unit=field.suffix(), x=field.value()))
            except ExpressionError:
                return
        self.editingStarted.emit()
        for field, value in zip(self.fields, parsed):
            field.setValue(value)
        self.editingFinished.emit()


class Vector3Field(_CompositeField):
    """Three fields with axis colours and a uniform-link toggle.

    The X/Y/Z tints are the same red/green/blue as the transform gizmo axes, so the
    field a user is about to edit and the handle they just dragged are recognisably the
    same axis. With the link toggle on, scrubbing any component drives all three.
    """

    def __init__(
        self,
        *,
        unit: str = "mm",
        step: float = 1.0,
        decimals: int = 2,
        minimum: float = -1.0e12,
        maximum: float = 1.0e12,
        linkable: bool = True,
        angle: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        from xraysim.gui.theme import current_colors

        colors = current_colors()
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        for axis in ("x", "y", "z"):
            if angle:
                field = AngleField(
                    normalise="free", axis_color=colors[f"axis_{axis}"], parent=self
                )
            else:
                field = NumericField(
                    minimum=minimum,
                    maximum=maximum,
                    step=step,
                    decimals=decimals,
                    unit=unit,
                    axis_color=colors[f"axis_{axis}"],
                    parent=self,
                )
            field.setToolTip(f"{axis.upper()} axis")
            layout.addWidget(self._adopt(field), 1)

        self.link_button: QtWidgets.QToolButton | None = None
        if linkable:
            self.link_button = QtWidgets.QToolButton(self)
            self.link_button.setText("âš­")
            self.link_button.setCheckable(True)
            self.link_button.setToolTip("Link axes: scrub one, move all three")
            self.link_button.setFixedWidth(20)
            self.link_button.toggled.connect(self._set_linked)
            layout.addWidget(self.link_button, 0)

    def _set_linked(self, linked: bool) -> None:
        """Join or split the scrub link group."""
        for field in self.fields:
            field.setLinkGroup(list(self.fields) if linked else [])

    @property
    def linked(self) -> bool:
        """Whether the axes scrub together."""
        return bool(self.link_button is not None and self.link_button.isChecked())


class RangeField(_CompositeField):
    """A ``(minimum, maximum)`` pair, for window/level and crop boxes.

    The invariant is enforced on commit rather than during the drag: clamping while
    scrubbing makes the field feel stuck, whereas letting the two cross and swapping them
    at the end is what the user meant.
    """

    def __init__(
        self,
        *,
        minimum: float = -1.0e12,
        maximum: float = 1.0e12,
        step: float = 1.0,
        decimals: int = 2,
        unit: str = "",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        for tip in ("Minimum", "Maximum"):
            field = NumericField(
                minimum=minimum, maximum=maximum, step=step,
                decimals=decimals, unit=unit, parent=self,
            )
            field.setToolTip(tip)
            layout.addWidget(self._adopt(field), 1)
        self.editingFinished.connect(self._order)

    def _order(self) -> None:
        """Swap the components if the user dragged one past the other."""
        low, high = self.fields
        if low.value() > high.value():
            a, b = low.value(), high.value()
            low.blockSignals(True)
            high.blockSignals(True)
            low.setValue(b)
            high.setValue(a)
            low.blockSignals(False)
            high.blockSignals(False)
            self.valueChanged.emit()

    def range(self) -> tuple[float, float]:
        """``(minimum, maximum)``."""
        low, high = self.values()
        return (min(low, high), max(low, high))


def clamp_angle(degrees: float, normalise: str = "signed") -> float:
    """Normalise an angle for display."""
    if normalise == "positive":
        return math.fmod(math.fmod(degrees, 360.0) + 360.0, 360.0)
    if normalise == "signed":
        wrapped = math.fmod(math.fmod(degrees, 360.0) + 360.0, 360.0)
        return wrapped - 360.0 if wrapped > 180.0 else wrapped
    return degrees
