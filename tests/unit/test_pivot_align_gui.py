"""Pivot modes and alignment in the GUI (spec v2 sections 7.3, 8.1, 8.4).

The Cancel test is the important one: section 8.4 requires that dismissing the Align
dialog leave the command stack and the scene byte-identical to before it opened. A
live-preview dialog that applies commands as you tweak it is exactly the kind that
usually fails that.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6 import QtWidgets

from xraysim.core.align import AlignSpec, Anchor
from xraysim.core.pivot import PivotMode, pivot_world, set_pivot_world
from xraysim.core.transform import Transform, quat_from_euler_xyz
from xraysim.gui.dialogs.align import AlignDialog
from xraysim.gui.main_window import MainWindow

pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def qapp():  # type: ignore[no-untyped-def]
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("XRAYSIM_CONFIG_DIR", str(tmp_path))
    w = MainWindow()
    w.resize(1200, 800)
    yield w
    w.close()
    w.deleteLater()


class TestPivotModes:
    """Section 7.3."""

    def test_entering_a_mode_shows_the_badge(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        window.toggle_pivot_mode(PivotMode.AFFECT_PIVOT)
        qapp.processEvents()
        assert window.viewport.pivot_mode is PivotMode.AFFECT_PIVOT
        assert not window.viewport._badge.isHidden()
        assert "AFFECT PIVOT ONLY" in window.viewport._badge.text()

    def test_toggling_the_same_mode_leaves_it(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        window.toggle_pivot_mode(PivotMode.AFFECT_OBJECT)
        window.toggle_pivot_mode(PivotMode.AFFECT_OBJECT)
        qapp.processEvents()
        assert window.viewport.pivot_mode is PivotMode.NORMAL
        assert window.viewport._badge.isHidden()

    def test_the_hierarchy_panel_and_viewport_stay_in_step(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        panel = window.hierarchy_panel
        panel.mode_buttons[PivotMode.AFFECT_PIVOT].setChecked(True)
        panel._toggle_mode(PivotMode.AFFECT_PIVOT)
        qapp.processEvents()
        assert window.viewport.pivot_mode is PivotMode.AFFECT_PIVOT

    def test_the_gizmo_frame_follows_the_pivot(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        window.create_primitive("box")
        qapp.processEvents()
        node = window.selected_node()
        assert node is not None
        node.pivot_offset = set_pivot_world(
            node, Transform(translation=np.array([80.0, 0.0, 0.0]))
        )
        window.viewport.gizmo_mode = "move"
        frame = window.viewport.gizmo_frame(node)
        np.testing.assert_allclose(frame.translation, [80.0, 0.0, 0.0], atol=1e-9)

    def test_scale_uses_the_pivot_position_and_the_object_axes(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        """Section 7.2, both halves.

        The scale gizmo sits on the pivot, because that is the point the scaling holds
        fixed. Its axes stay the object's, because scaling along a rotated pivot's axes is
        the ``S . R`` ordering that produces shear.
        """
        window.create_primitive("box")
        qapp.processEvents()
        node = window.selected_node()
        assert node is not None
        node.transform.rotation = quat_from_euler_xyz(0.4, -0.9, 1.2)
        node.pivot_offset = set_pivot_world(
            node,
            Transform(
                translation=np.array([80.0, 0.0, 0.0]),
                rotation=quat_from_euler_xyz(1.1, 0.2, -0.6),
            ),
        )
        window.viewport.gizmo_mode = "scale"
        frame = window.viewport.gizmo_frame(node)

        np.testing.assert_allclose(frame.translation, [80.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(frame.rotation, node.transform.rotation, atol=1e-12)


class TestPivotOperations:
    """Section 7.4/7.6: one undo entry each, geometry unmoved."""

    def test_a_quick_operation_is_one_undo_entry_and_moves_nothing(
        self, window, qapp
    ) -> None:  # type: ignore[no-untyped-def]
        window.create_primitive("box")
        qapp.processEvents()
        node = window.selected_node()
        assert node is not None
        node.transform.translation = np.array([50.0, 20.0, -10.0])
        before_vertices = node.transform.transform_point(node.vertices.astype(np.float64))
        depth = len(window.stack._undo)

        window.hierarchy_panel.run_operation("world_origin")
        qapp.processEvents()

        assert len(window.stack._undo) == depth + 1
        np.testing.assert_allclose(pivot_world(node).translation, np.zeros(3), atol=1e-9)
        np.testing.assert_allclose(
            node.transform.transform_point(node.vertices.astype(np.float64)),
            before_vertices,
            atol=1e-9,
        )

    def test_undo_restores_the_pivot(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        window.create_primitive("box")
        qapp.processEvents()
        node = window.selected_node()
        assert node is not None
        before = pivot_world(node).translation.copy()
        window.hierarchy_panel.run_operation("world_origin")
        window.undo()
        qapp.processEvents()
        np.testing.assert_allclose(pivot_world(node).translation, before, atol=1e-9)

    def test_the_isocenter_operation_is_reachable_from_the_menu(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        window.create_primitive("box")
        qapp.processEvents()
        window.hierarchy_panel.run_operation("isocenter")
        qapp.processEvents()
        node = window.selected_node()
        source = window.scene.source_node
        assert node is not None and source is not None
        to_pivot = pivot_world(node).translation - source.transform.translation
        assert float(np.linalg.norm(np.cross(to_pivot, source.direction))) < 1e-6


class TestAlignDialog:
    """Section 8.1/8.4."""

    def test_cancel_leaves_the_stack_and_scene_untouched(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        window.create_primitive("box")
        qapp.processEvents()
        mover = window.selected_node()
        assert mover is not None
        mover.transform.translation = np.array([400.0, 0.0, 0.0])
        before_stack = len(window.stack._undo)
        before_position = mover.transform.translation.copy()

        dialog = AlignDialog(window.scene, window.stack, [mover.node_id], window)
        qapp.processEvents()
        # Live preview must actually have moved it, or the test proves nothing.
        assert not np.allclose(mover.transform.translation, before_position)

        dialog.reject()
        qapp.processEvents()
        assert len(window.stack._undo) == before_stack
        np.testing.assert_allclose(mover.transform.translation, before_position, atol=1e-9)
        dialog.deleteLater()

    def test_ok_keeps_exactly_one_undo_entry(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        window.create_primitive("box")
        qapp.processEvents()
        mover = window.selected_node()
        assert mover is not None
        mover.transform.translation = np.array([400.0, 0.0, 0.0])
        before = len(window.stack._undo)

        dialog = AlignDialog(window.scene, window.stack, [mover.node_id], window)
        qapp.processEvents()
        dialog._accept()
        qapp.processEvents()
        assert len(window.stack._undo) == before + 1
        dialog.deleteLater()

    def test_changing_a_parameter_replaces_the_preview_rather_than_stacking(
        self, window, qapp
    ) -> None:  # type: ignore[no-untyped-def]
        window.create_primitive("box")
        qapp.processEvents()
        mover = window.selected_node()
        assert mover is not None
        before = len(window.stack._undo)

        dialog = AlignDialog(window.scene, window.stack, [mover.node_id], window)
        for anchor in (Anchor.MINIMUM, Anchor.MAXIMUM, Anchor.CENTER):
            dialog.source_combo.setCurrentIndex(dialog.source_combo.findData(anchor))
            qapp.processEvents()
        # Six parameter changes later there is still exactly one preview on the stack.
        assert len(window.stack._undo) == before + 1
        dialog.reject()
        assert len(window.stack._undo) == before
        dialog.deleteLater()

    def test_the_dialog_reports_the_residual_gap(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        window.create_primitive("box")
        qapp.processEvents()
        mover = window.selected_node()
        assert mover is not None
        dialog = AlignDialog(window.scene, window.stack, [mover.node_id], window)
        qapp.processEvents()
        assert "residual gap" in dialog.summary.text()
        dialog.reject()
        dialog.deleteLater()

    def test_the_spec_reflects_the_widgets(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        window.create_primitive("box")
        qapp.processEvents()
        mover = window.selected_node()
        assert mover is not None
        dialog = AlignDialog(window.scene, window.stack, [mover.node_id], window)
        dialog.axis_checks[1].setChecked(False)
        dialog.orientation_checks[2].setChecked(True)
        spec = dialog.spec()
        assert isinstance(spec, AlignSpec)
        assert spec.axes == (True, False, True)
        assert spec.orientation_axes == (False, False, True)
        dialog.reject()
        dialog.deleteLater()


class TestRadiographicPanel:
    """Section 8.3: the numbers must be shown, not trusted."""

    def test_a_projection_preset_is_one_undo_entry(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        panel = window.radiographic_panel
        before = len(window.stack._undo)
        panel.projection_combo.setCurrentText("PA")
        panel.sid_field.setValue(1800.0)
        panel.sod_field.setValue(1650.0)
        panel.apply_projection()
        qapp.processEvents()
        assert len(window.stack._undo) == before + 1

    def test_the_panel_reports_before_and_after(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        panel = window.radiographic_panel
        panel.apply_projection()
        qapp.processEvents()
        text = panel.report_label.text()
        assert "before" in text and "after" in text
        assert "SID" in text and "mag" in text

    def test_chest_pa_places_a_correct_geometry(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        panel = window.radiographic_panel
        panel.projection_combo.setCurrentText("PA")
        panel.sid_field.setValue(1800.0)
        panel.sod_field.setValue(1650.0)
        panel.apply_projection()
        qapp.processEvents()
        assert window.scene.sid_mm == pytest.approx(1800.0, abs=1e-6)

    def test_undo_reverses_the_whole_placement(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        source = window.scene.source_node
        assert source is not None
        before = source.transform.translation.copy()
        window.radiographic_panel.sid_field.setValue(2500.0)
        window.radiographic_panel.apply_projection()
        qapp.processEvents()
        window.undo()
        qapp.processEvents()
        np.testing.assert_allclose(source.transform.translation, before, atol=1e-9)


class TestKeymapCoverage:
    """Section 5.7: the new commands are bound, and bound from the keymap."""

    def test_pivot_and_align_actions_are_registered(self, window) -> None:  # type: ignore[no-untyped-def]
        for action_id in (
            "pivot.affect_pivot", "pivot.affect_object", "pivot.to_isocenter",
            "align.dialog", "align.quick", "align.radiographic_setup",
        ):
            assert action_id in window.keymap_actions, action_id
            assert not window.keymap_actions[action_id].shortcut().isEmpty(), action_id
