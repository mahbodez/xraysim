"""The numeric widget family (spec v2 section 4).

The migration-sweep test (:class:`TestMigrationSweep`) is the important one and does not
need a display: replacing numeric widgets piecemeal produces an inconsistent UI, which is
worse than not doing it, so the rule that no panel may reach for ``QDoubleSpinBox`` again
is enforced rather than documented.

The interaction tests are marked ``gui``; they drive real synthetic mouse events rather
than calling the handlers, because the whole point of section 4.3 is the *gesture*
disambiguation, and calling ``_begin_drag()`` directly would test nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GUI_ROOT = REPO_ROOT / "xraysim" / "gui"
WIDGET_PACKAGE = GUI_ROOT / "widgets" / "numeric"


class TestMigrationSweep:
    """Section 4.5: every numeric widget replaced in one change set, and it stays that way."""

    def test_no_panel_imports_a_qt_spin_box_or_slider(self) -> None:
        """The lint rule the spec asks for.

        ``QAbstractSpinBox`` and friends may still be *named* in prose -- the point is
        that nothing under ``gui/`` outside the widget package instantiates one.
        """
        banned = ("QDoubleSpinBox", "QSpinBox", "QSlider", "QAbstractSpinBox")
        offenders: list[str] = []
        for path in GUI_ROOT.rglob("*.py"):
            if WIDGET_PACKAGE in path.parents:
                continue
            if path.name == "stylesheet.py":
                # The stylesheet names Qt classes as CSS selectors, not as code.
                continue
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                code = line.split("#", 1)[0]
                for name in banned:
                    if f"QtWidgets.{name}" in code or f"import {name}" in code:
                        offenders.append(f"{path.relative_to(REPO_ROOT)}:{number}: {line.strip()}")
        assert not offenders, (
            "gui/ must use xraysim.gui.widgets.numeric, not Qt spin boxes:\n"
            + "\n".join(offenders)
        )

    def test_the_widget_package_exports_the_declared_family(self) -> None:
        """Section 4.2 names the family explicitly; all of it must exist."""
        import xraysim.gui.widgets.numeric as numeric

        for name in (
            "ScrubSpin", "ScrubSlider", "IntSpin", "AngleField",
            "UnitField", "Vector3Field", "RangeField",
        ):
            assert hasattr(numeric, name), name


pytest.importorskip("PySide6")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from xraysim.core.commands import CommandStack  # noqa: E402
from xraysim.core.scene import Scene  # noqa: E402
from xraysim.gui.widgets.numeric import (  # noqa: E402
    AngleField,
    IntSpin,
    NumericField,
    RangeField,
    ScrubSlider,
    Vector3Field,
    bind_undo,
)

pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def qapp():  # type: ignore[no-untyped-def]
    """One ``QApplication`` for the module."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture
def field(qapp):  # type: ignore[no-untyped-def]
    """A plain millimetre field."""
    widget = NumericField(value=100.0, minimum=-1000.0, maximum=1000.0, step=1.0,
                          decimals=2, unit="mm", default=100.0)
    widget.resize(120, 22)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.deleteLater()


def _press(widget, x: int, y: int = 10, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):  # type: ignore[no-untyped-def]
    point = QtCore.QPointF(x, y)
    QtWidgets.QApplication.sendEvent(
        widget,
        QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress, point, widget.mapToGlobal(point),
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton, modifiers,
        ),
    )


def _move(widget, x: int, y: int = 10, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):  # type: ignore[no-untyped-def]
    point = QtCore.QPointF(x, y)
    QtWidgets.QApplication.sendEvent(
        widget,
        QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseMove, point, widget.mapToGlobal(point),
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton, modifiers,
        ),
    )


def _release(widget, x: int, y: int = 10):  # type: ignore[no-untyped-def]
    point = QtCore.QPointF(x, y)
    QtWidgets.QApplication.sendEvent(
        widget,
        QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonRelease, point, widget.mapToGlobal(point),
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        ),
    )


class TestDragVersusClick:
    """Section 4.3: the crux of the whole widget."""

    def test_motion_past_the_threshold_scrubs(self, field) -> None:  # type: ignore[no-untyped-def]
        _press(field, 40)
        _move(field, 60)
        assert field.value() == pytest.approx(120.0)
        _release(field, 60)

    def test_motion_inside_the_threshold_does_not_scrub(self, field) -> None:  # type: ignore[no-untyped-def]
        _press(field, 40)
        _move(field, 42)
        assert field.value() == 100.0
        _release(field, 42)

    def test_a_short_click_opens_text_entry_with_the_content_selected(self, field) -> None:  # type: ignore[no-untyped-def]
        _press(field, 40)
        _release(field, 41)
        assert field._edit.isVisible()
        assert field._edit.selectedText() == "100.00"

    def test_a_drag_does_not_open_text_entry(self, field) -> None:  # type: ignore[no-untyped-def]
        _press(field, 40)
        _move(field, 80)
        _release(field, 80)
        assert not field._edit.isVisible()

    def test_escape_during_text_entry_reverts(self, field) -> None:  # type: ignore[no-untyped-def]
        _press(field, 40)
        _release(field, 41)
        field._edit.setText("777")
        QtWidgets.QApplication.sendEvent(
            field._edit,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        assert field.value() == 100.0
        assert not field._edit.isVisible()

    def test_the_arrow_column_scrubs_vertically(self, field) -> None:  # type: ignore[no-untyped-def]
        x = field.width() - 5
        _press(field, x)
        _move(field, x, -10)  # upward
        assert field.value() > 100.0
        _release(field, x, -10)


class TestModifiers:
    """Shift/Ctrl must behave identically in every field (section 4.6)."""

    def test_shift_is_fine_and_ctrl_is_coarse(self, field) -> None:  # type: ignore[no-untyped-def]
        for modifier, expected in (
            (QtCore.Qt.KeyboardModifier.NoModifier, 120.0),
            (QtCore.Qt.KeyboardModifier.ShiftModifier, 102.0),
            (QtCore.Qt.KeyboardModifier.ControlModifier, 300.0),
        ):
            field.setValue(100.0)
            _press(field, 40)
            _move(field, 60, modifiers=modifier)
            assert field.value() == pytest.approx(expected), modifier
            _release(field, 60)

    def test_shift_and_ctrl_together_are_finer_still(self, field) -> None:  # type: ignore[no-untyped-def]
        field.setValue(100.0)
        _press(field, 40)
        _move(
            field, 60,
            modifiers=QtCore.Qt.KeyboardModifier.ShiftModifier
            | QtCore.Qt.KeyboardModifier.ControlModifier,
        )
        assert field.value() == pytest.approx(100.2)
        _release(field, 60)


class TestLogarithmic:
    """Declared per field in the schema, not per widget instantiation (section 4.3)."""

    def test_the_delta_scales_with_the_value(self, qapp) -> None:  # type: ignore[no-untyped-def]
        small = NumericField(value=0.1, minimum=0.001, maximum=1000.0, step=0.01,
                             logarithmic=True)
        large = NumericField(value=100.0, minimum=0.001, maximum=1000.0, step=0.01,
                             logarithmic=True)
        for widget in (small, large):
            widget.resize(120, 22)
            widget.show()
        qapp.processEvents()

        for widget in (small, large):
            _press(widget, 40)
            _move(widget, 60)
            _release(widget, 60)
        # Same gesture, same step: the large field moved far more in absolute terms.
        assert (large.value() - 100.0) > 100.0 * (small.value() - 0.1)


class TestTextEntry:
    """Section 4.6, verbatim."""

    def test_an_expression_evaluates(self, field) -> None:  # type: ignore[no-untyped-def]
        field.begin_text_edit()
        field._edit.setText("sqrt(2)*100")
        field._commit_text()
        assert round(field.value(), 2) == 141.42

    def test_a_unit_suffix_converts(self, field) -> None:  # type: ignore[no-untyped-def]
        field.begin_text_edit()
        field._edit.setText("5cm")
        field._commit_text()
        assert field.value() == 50.0

    def test_x_refers_to_the_current_value(self, field) -> None:  # type: ignore[no-untyped-def]
        field.begin_text_edit()
        field._edit.setText("x*1.5")
        field._commit_text()
        assert field.value() == 150.0

    def test_a_dangerous_expression_shows_an_inline_error_and_changes_nothing(
        self, field
    ) -> None:  # type: ignore[no-untyped-def]
        field.begin_text_edit()
        field._edit.setText('__import__("os")')
        field._commit_text()
        assert field.value() == 100.0
        assert field._error
        assert field._edit.isVisible(), "the editor must stay open so the text can be fixed"


class TestKeyboard:
    """Section 4.3's keyboard contract."""

    def test_arrows_step_and_page_keys_step_coarsely(self, field) -> None:  # type: ignore[no-untyped-def]
        _key(field, QtCore.Qt.Key.Key_Up)
        assert field.value() == 101.0
        _key(field, QtCore.Qt.Key.Key_Down)
        assert field.value() == 100.0
        _key(field, QtCore.Qt.Key.Key_PageUp)
        assert field.value() == 110.0

    def test_home_and_end_go_to_the_bounds(self, field) -> None:  # type: ignore[no-untyped-def]
        _key(field, QtCore.Qt.Key.Key_Home)
        assert field.value() == -1000.0
        _key(field, QtCore.Qt.Key.Key_End)
        assert field.value() == 1000.0

    def test_typing_a_digit_opens_the_editor_with_it(self, field) -> None:  # type: ignore[no-untyped-def]
        _key(field, QtCore.Qt.Key.Key_7, text="7")
        assert field._edit.isVisible()
        assert field._edit.text() == "7"


def _key(widget, key, text: str = "", modifiers=QtCore.Qt.KeyboardModifier.NoModifier):  # type: ignore[no-untyped-def]
    QtWidgets.QApplication.sendEvent(
        widget,
        QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifiers, text),
    )


class TestUndoIntegration:
    """Section 4.4/4.6: one interaction, exactly one undo entry."""

    def test_a_two_hundred_event_scrub_is_one_undo_entry(self, qapp) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.commands import SetPriorityCommand
        from xraysim.core.nodes import MeshNode

        scene = Scene()
        node = scene.add_node(MeshNode(name="target"))
        stack = CommandStack(scene)

        widget = NumericField(value=0.0, minimum=-1000.0, maximum=1000.0, step=1.0)
        widget.resize(120, 22)
        widget.show()
        qapp.processEvents()
        bind_undo(widget, lambda: stack, "Set Priority")
        widget.valueChanged.connect(
            lambda v: stack.execute(SetPriorityCommand(node.node_id, int(v)))
        )

        before = len(stack._undo)
        _press(widget, 10)
        for x in range(11, 211):
            _move(widget, x)
        _release(widget, 210)

        assert len(stack._undo) == before + 1, "a scrub must collapse into one undo entry"
        assert stack.can_undo
        stack.undo()
        assert node.priority == 0

    def test_a_keyboard_edit_is_one_undo_entry(self, qapp) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.commands import SetPriorityCommand
        from xraysim.core.nodes import MeshNode

        scene = Scene()
        node = scene.add_node(MeshNode(name="target"))
        stack = CommandStack(scene)
        widget = NumericField(value=0.0, minimum=-100.0, maximum=100.0, step=1.0)
        widget.show()
        qapp.processEvents()
        bind_undo(widget, lambda: stack, "Set Priority")
        widget.valueChanged.connect(
            lambda v: stack.execute(SetPriorityCommand(node.node_id, int(v)))
        )
        _key(widget, QtCore.Qt.Key.Key_Up)
        assert len(stack._undo) == 1

    def test_a_cancelled_text_edit_leaves_no_entry(self, qapp) -> None:  # type: ignore[no-untyped-def]
        scene = Scene()
        stack = CommandStack(scene)
        widget = NumericField(value=5.0)
        widget.show()
        qapp.processEvents()
        bind_undo(widget, lambda: stack, "Edit")
        widget.begin_text_edit()
        widget._cancel_text()
        assert not stack.can_undo


class TestFamily:
    """The rest of the section 4.2 family."""

    def test_int_spin_returns_ints(self, qapp) -> None:  # type: ignore[no-untyped-def]
        widget = IntSpin(minimum=0, maximum=10, value=3)
        widget.setValue(4.7)
        assert widget.value() == 5
        assert isinstance(widget.value(), int)

    def test_angle_field_wraps(self, qapp) -> None:  # type: ignore[no-untyped-def]
        widget = AngleField(normalise="signed", value=170.0)
        widget.setValue(200.0)
        assert widget.value() == pytest.approx(-160.0)

    def test_angle_field_can_accumulate(self, qapp) -> None:  # type: ignore[no-untyped-def]
        widget = AngleField(normalise="free", minimum=-360.0, maximum=360.0, value=170.0)
        widget.setValue(200.0)
        assert widget.value() == pytest.approx(200.0)

    def test_scrub_slider_is_bounded_and_filled(self, qapp) -> None:  # type: ignore[no-untyped-def]
        widget = ScrubSlider(0.0, 10.0, value=5.0)
        widget.setValue(99.0)
        assert widget.value() == 10.0
        assert widget._show_fill

    def test_vector3_has_axis_colours_and_a_link_toggle(self, qapp) -> None:  # type: ignore[no-untyped-def]
        from xraysim.gui.theme import current_colors

        widget = Vector3Field()
        assert len(widget.fields) == 3
        assert widget.fields[0]._axis_color == current_colors()["axis_x"]
        assert widget.link_button is not None
        widget.link_button.setChecked(True)
        assert widget.linked
        assert widget.fields[1] in widget.fields[0]._link_group

    def test_linked_axes_scrub_together(self, qapp) -> None:  # type: ignore[no-untyped-def]
        widget = Vector3Field(step=1.0)
        widget.resize(300, 22)
        widget.show()
        qapp.processEvents()
        assert widget.link_button is not None
        widget.link_button.setChecked(True)
        first = widget.fields[0]
        _press(first, 10)
        _move(first, 30)
        _release(first, 30)
        assert widget.values() == pytest.approx([20.0, 20.0, 20.0])

    def test_range_field_orders_its_pair_on_commit(self, qapp) -> None:  # type: ignore[no-untyped-def]
        widget = RangeField(minimum=-100.0, maximum=100.0)
        widget.setValues([40.0, 10.0])
        widget.editingFinished.emit()
        assert widget.range() == (10.0, 40.0)

    def test_a_composite_emits_one_interaction_for_the_whole_gesture(self, qapp) -> None:  # type: ignore[no-untyped-def]
        widget = Vector3Field()
        widget.resize(300, 22)
        widget.show()
        qapp.processEvents()
        starts: list[int] = []
        widget.editingStarted.connect(lambda: starts.append(1))
        assert widget.link_button is not None
        widget.link_button.setChecked(True)
        first = widget.fields[0]
        _press(first, 10)
        _move(first, 40)
        _release(first, 40)
        assert len(starts) == 1


class TestRoundTrip:
    """Section 4.5: every replaced field must still round-trip through the scene."""

    def test_transform_fields_round_trip_through_save_and_reload(
        self, qapp, tmp_path: Path
    ) -> None:  # type: ignore[no-untyped-def]
        import numpy as np

        from xraysim.core.serialize import load_scene, save_scene
        from xraysim.gui.panels.command_panel import CommandPanel

        scene = Scene()
        scene.add_source(kvp=80, mas=1)
        scene.add_detector(pixels=(16, 16))
        scene.place_source_detector(sid=1000, view="AP", isocenter=np.zeros(3))
        stack = CommandStack(scene)
        panel = CommandPanel(scene, stack)
        source = scene.source_node
        assert source is not None

        panel.set_node(source.node_id)
        panel.pos_spins[0].setValue(123.25)
        panel.rot_spins[2].setValue(30.0)
        qapp.processEvents()
        assert scene[source.node_id].transform.translation[0] == pytest.approx(123.25)

        path = save_scene(scene, tmp_path / "scene.json")
        reloaded = load_scene(path)
        node = reloaded.source_node
        assert node is not None
        assert node.transform.translation[0] == pytest.approx(123.25)
        panel.deleteLater()
