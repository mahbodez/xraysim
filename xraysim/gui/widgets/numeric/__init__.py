"""Numeric entry widgets (spec v2 section 4).

The whole application's numeric input goes through these. Nothing under ``gui/`` may
import ``QDoubleSpinBox``, ``QSpinBox`` or ``QSlider`` outside this package -- an
automated test enforces it (section 4.5), because replacing numeric widgets piecemeal
produces an inconsistent UI, which is worse than not doing it at all.

``bind_undo`` is the section 4.4 contract: a continuous interaction, however many
``valueChanged`` signals it emits, collapses into exactly one undo entry.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from xraysim.gui.widgets.numeric.base import NumericField, field_from_spec
from xraysim.gui.widgets.numeric.fields import (
    AngleField,
    IntSpin,
    RangeField,
    ScrubSlider,
    ScrubSpin,
    UnitField,
    Vector3Field,
)

__all__ = [
    "AngleField",
    "IntSpin",
    "NumericField",
    "RangeField",
    "ScrubSlider",
    "ScrubSpin",
    "UnitField",
    "Vector3Field",
    "bind_undo",
    "field_from_spec",
]


def bind_undo(widget: Any, stack_getter: Callable[[], Any], label: str) -> None:
    """Wrap a field's interactions in one command group (section 4.4).

    ``stack_getter`` is a callable rather than the stack itself because the main window
    replaces its :class:`~xraysim.core.commands.CommandStack` whenever a scene is loaded,
    and a widget that captured the old one would silently push edits onto a dead stack.

    The open/close is defensive on purpose: if a gizmo drag already has a group open, the
    field joins it instead of raising, and a widget destroyed mid-drag cannot leave the
    stack permanently in group mode.
    """

    def _start() -> None:
        stack = stack_getter()
        if stack is not None and not stack.group_open:
            stack.begin_group(label)
            widget.setProperty("_xs_group_owner", True)

    def _finish() -> None:
        stack = stack_getter()
        if stack is None:
            return
        if widget.property("_xs_group_owner") and stack.group_open:
            stack.end_group()
        widget.setProperty("_xs_group_owner", False)

    widget.editingStarted.connect(_start)
    widget.editingFinished.connect(_finish)
