"""GUI interaction tests: creation, drag-and-drop, hotkeys and ActiveShade framing.

Marked ``gui`` because they need PySide6 and a display; run with ``-m gui``. They drive
the real widgets rather than mocks, since the bugs these guard against (a hotkey wired to
the wrong scope, a stretched ActiveShade blit) only exist in the wiring.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("moderngl")

from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.nodes import MeshNode, VolumeNode
from xraysim.gui import MATERIAL_MIME_TYPE
from xraysim.gui.main_window import MainWindow, _default_scene
from xraysim.gui.panels.material_editor import material_mime_data
from xraysim.gui.viewport.gl_viewport import GLViewport

pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert isinstance(app, QtWidgets.QApplication)
    return app


@pytest.fixture
def window(qapp: QtWidgets.QApplication) -> Iterator[MainWindow]:
    win = MainWindow()
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    qapp.processEvents()


def send_key(
    widget: QtWidgets.QWidget,
    key: QtCore.Qt.Key,
    modifiers: QtCore.Qt.KeyboardModifier = QtCore.Qt.KeyboardModifier.NoModifier,
) -> None:
    QtWidgets.QApplication.sendEvent(
        widget, QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifiers)
    )
    QtWidgets.QApplication.processEvents()


class TestCreateTab:
    def test_primitive_is_added_and_selected(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        before = len(window.scene.nodes)
        window.create_primitive("step_wedge")
        qapp.processEvents()
        assert len(window.scene.nodes) == before + 1
        node = window.scene[window.viewport.selected_id]
        assert isinstance(node, MeshNode) and node.vertices.size


class TestViewportProjection:
    """Perspective / orthographic control on the viewport."""

    def test_combo_switches_projection(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        viewport = window.viewport
        assert viewport.camera.orthographic is False
        viewport._projection_combo.setCurrentIndex(1)
        qapp.processEvents()
        assert viewport.camera.orthographic is True
        assert viewport._projection_combo.currentText() == "Orthographic"
        viewport._projection_combo.setCurrentIndex(0)
        qapp.processEvents()
        assert viewport.camera.orthographic is False

    def test_u_activates_orthographic(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        viewport = window.viewport
        viewport.set_projection(False)
        qapp.processEvents()
        viewport.setFocus()
        send_key(viewport, QtCore.Qt.Key.Key_U)
        assert viewport.camera.orthographic is True
        assert viewport._projection_combo.currentText() == "Orthographic"

    def test_standard_views_sync_the_combo(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        viewport = window.viewport
        window.set_view("top")
        qapp.processEvents()
        assert viewport.camera.orthographic is True
        assert viewport._projection_combo.currentText() == "Orthographic"
        window.set_view("perspective")
        qapp.processEvents()
        assert viewport.camera.orthographic is False
        assert viewport._projection_combo.currentText() == "Perspective"


class TestVolumeImport:
    """The Import Volume action, which had no coverage when it was silently broken."""

    def test_import_adds_a_volume_node(
        self,
        window: MainWindow,
        qapp: QtWidgets.QApplication,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sitk = pytest.importorskip("SimpleITK")
        image = sitk.GetImageFromArray(np.full((4, 8, 8), 40, dtype=np.int16))
        image.SetSpacing((1.0, 1.0, 2.0))
        path = tmp_path / "ct.nii.gz"
        sitk.WriteImage(image, str(path))

        monkeypatch.setattr(MainWindow, "_ask_volume_path", lambda self: str(path))
        failures: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "critical", lambda *a, **k: failures.append(str(a[2]))
        )

        window.import_volume()
        qapp.processEvents()

        assert not failures, failures[0]
        volumes = [n for n in window.scene.nodes if isinstance(n, VolumeNode)]
        assert len(volumes) == 1
        assert volumes[0].name == "ct"
        assert volumes[0].shape_zyx == (4, 8, 8)

    def test_cancelling_the_chooser_imports_nothing(
        self, window: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No button clicked means no file dialog and no import."""
        monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: 0)
        opened: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            lambda *a, **k: (opened.append("open"), ("", ""))[1],
        )
        assert window._ask_volume_path() == ""
        assert not opened


class TestMaterialDragAndDrop:
    def test_mime_payload_round_trips(self) -> None:
        mime = material_mime_data("Aluminium")
        assert mime.hasFormat(MATERIAL_MIME_TYPE)
        payload = bytes(mime.data(MATERIAL_MIME_TYPE).data()).decode("utf-8")
        assert payload == "Aluminium"

    def test_drop_assigns_the_material(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        window.create_primitive("box")
        qapp.processEvents()
        node_id = window.viewport.selected_id
        target = next(n for n in window.scene.materials.names if n != "Water")

        window.viewport.materialDropped.emit(node_id, target)
        qapp.processEvents()
        node = window.scene[node_id]
        assert isinstance(node, MeshNode)
        assert window.scene.materials[node.material_index].name == target

    def test_drop_is_undoable(self, window: MainWindow, qapp: QtWidgets.QApplication) -> None:
        window.create_primitive("box")
        qapp.processEvents()
        node_id = window.viewport.selected_id
        node = window.scene[node_id]
        assert isinstance(node, MeshNode)
        original = node.material_index
        target = next(n for n in window.scene.materials.names if n != "Water")

        window.scene_explorer.materialDropped.emit(node_id, target)
        qapp.processEvents()
        window.undo()
        qapp.processEvents()
        assert window.scene[node_id].material_index == original


class TestHotkeys:
    def test_mode_keys(self, window: MainWindow) -> None:
        for key, mode in (
            (QtCore.Qt.Key.Key_W, "move"),
            (QtCore.Qt.Key.Key_E, "rotate"),
            (QtCore.Qt.Key.Key_R, "scale"),
            (QtCore.Qt.Key.Key_Q, "select"),
        ):
            send_key(window.viewport, key)
            assert window.viewport.gizmo_mode == mode

    def test_delete_removes_the_selection(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        window.create_primitive("sphere")
        qapp.processEvents()
        count = len(window.scene.nodes)
        send_key(window.viewport, QtCore.Qt.Key.Key_Delete)
        assert len(window.scene.nodes) == count - 1

    def test_clone_duplicates_with_a_unique_name(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        window.create_primitive("cylinder")
        qapp.processEvents()
        original = window.scene[window.viewport.selected_id]
        count = len(window.scene.nodes)

        send_key(
            window.viewport, QtCore.Qt.Key.Key_D, QtCore.Qt.KeyboardModifier.ControlModifier
        )
        assert len(window.scene.nodes) == count + 1
        clone = window.scene[window.viewport.selected_id]
        assert clone.node_id != original.node_id
        assert clone.name != original.name

    def test_delete_is_undoable(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        window.create_primitive("torus")
        qapp.processEvents()
        count = len(window.scene.nodes)
        send_key(window.viewport, QtCore.Qt.Key.Key_Delete)
        window.undo()
        qapp.processEvents()
        assert len(window.scene.nodes) == count

    def test_source_and_detector_survive_delete(
        self,
        window: MainWindow,
        qapp: QtWidgets.QApplication,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Deleting the projection geometry would leave an unrenderable scene."""
        warned: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "information",
            lambda *args, **kwargs: warned.append(str(args[2])),
        )
        for node in (window.scene.source_node, window.scene.detector_node):
            window.on_selection(node.node_id)
            qapp.processEvents()
            send_key(window.viewport, QtCore.Qt.Key.Key_Delete)
            assert window.scene.get(node.node_id) is not None
        assert len(warned) == 2


class TestTransformRollout:
    """The Modify tab's X/Y/Z rows: stable angles, and fields you can actually reach."""

    @staticmethod
    def _spin_values(spins: list[Any]) -> tuple[float, ...]:
        return tuple(round(s.value(), 6) for s in spins)

    @staticmethod
    def _step(field: Any, key: QtCore.Qt.Key) -> None:
        """One keyboard step -- the scrub field's replacement for a stepper button."""
        QtWidgets.QApplication.sendEvent(
            field,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress, key, QtCore.Qt.KeyboardModifier.NoModifier
            ),
        )

    def test_typed_rotation_survives_a_reselect(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """A half turn typed into Y comes back as a half turn about Y, not about X and Z."""
        window.create_primitive("box")
        qapp.processEvents()
        node_id = window.viewport.selected_id
        panel = window.command_panel

        panel.rot_spins[1].setValue(180.0)
        qapp.processEvents()

        panel.set_node(None)
        panel.set_node(node_id)
        qapp.processEvents()
        assert self._spin_values(panel.rot_spins) == (0.0, 180.0, 0.0)

    def test_shown_angles_always_describe_the_stored_rotation(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """The panel may choose any decomposition, but never a different orientation."""
        from xraysim.core.transform import (
            quat_from_axis_angle,
            quat_from_euler_xyz,
            quat_to_matrix,
        )

        window.create_primitive("box")
        qapp.processEvents()
        node_id = window.viewport.selected_id
        panel = window.command_panel

        # A rotation applied from outside the panel, as a gizmo drag would.
        node = window.scene[node_id]
        node.transform.rotation = quat_from_axis_angle(np.array([1.0, 1.0, 0.3]), 2.4)
        panel.set_node(node_id)
        qapp.processEvents()

        shown = quat_from_euler_xyz(*(np.radians(s.value()) for s in panel.rot_spins))
        # The fields show hundredths of a degree, which bounds the agreement.
        np.testing.assert_allclose(
            quat_to_matrix(shown), quat_to_matrix(node.transform.rotation), atol=1e-3
        )

    def test_dragging_past_a_half_turn_stays_on_one_axis(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """Rotating on through 180 degrees keeps reading as Y, not as X and Z."""
        from xraysim.core.transform import quat_from_axis_angle, quat_multiply

        window.create_primitive("box")
        qapp.processEvents()
        node_id = window.viewport.selected_id
        node = window.scene[node_id]
        panel = window.command_panel

        shown = []
        for _ in range(12):  # 12 x 20 degrees = 240 degrees about world Y
            node.transform.rotation = quat_multiply(
                quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), np.radians(20.0)),
                node.transform.rotation,
            )
            panel.set_node(node_id)
            qapp.processEvents()
            shown.append(tuple(round(s.value(), 3) for s in panel.rot_spins))

        assert shown[-1][1] == pytest.approx(240.0, abs=0.02), shown
        assert all(abs(x) < 0.02 and abs(z) < 0.02 for x, _, z in shown), shown
        assert all(b[1] > a[1] for a, b in itertools.pairwise(shown)), shown

    def test_repeated_edits_do_not_drift(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """Stepping an angle up and back down returns to where it started."""
        window.create_primitive("box")
        qapp.processEvents()
        panel = window.command_panel
        panel.rot_spins[1].setValue(90.0)
        qapp.processEvents()
        for _ in range(4):
            self._step(panel.rot_spins[1], QtCore.Qt.Key.Key_Up)
            qapp.processEvents()
        for _ in range(4):
            self._step(panel.rot_spins[1], QtCore.Qt.Key.Key_Down)
            qapp.processEvents()
        assert self._spin_values(panel.rot_spins) == (0.0, 90.0, 0.0)

    def test_every_axis_field_fits_inside_the_panel(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """All nine fields must be fully on screen, not clipped at the panel edge.

        The row used to demand more width than the panel had and was clipped rather than
        scrolled, so the Z field and its buttons were simply not on screen. The scrub
        field has no stepper buttons to reserve space for, but it still has to fit.
        """
        panel = window.command_panel
        window.create_primitive("box")
        qapp.processEvents()
        modify = panel.widget(1)
        assert isinstance(modify, QtWidgets.QWidget)
        assert not isinstance(modify, QtWidgets.QScrollArea)

        for spins in (panel.pos_spins, panel.rot_spins, panel.scale_spins):
            for axis, box in zip("XYZ", spins):
                assert box.minimumSizeHint().width() > 0
                assert box.width() >= box.minimumSizeHint().width(), f"{axis} field clipped"
                # Every field's right edge must lie inside the panel it sits in.
                right = box.mapTo(panel, QtCore.QPoint(box.width(), 0)).x()
                assert right <= panel.width(), f"{axis} field runs past the panel edge"

    def test_a_drag_on_the_arrow_column_steps_the_value(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """The stepper affordance: a vertical drag in the arrow column scrubs (section 4.3)."""
        window.create_primitive("box")
        qapp.processEvents()
        panel = window.command_panel

        for spins in (panel.pos_spins, panel.rot_spins, panel.scale_spins):
            for axis, box in zip("XYZ", spins):
                x = box.width() - 5
                before = box.value()
                for kind, y, buttons in (
                    (QtCore.QEvent.Type.MouseButtonPress, 10,
                     QtCore.Qt.MouseButton.LeftButton),
                    (QtCore.QEvent.Type.MouseMove, -40, QtCore.Qt.MouseButton.LeftButton),
                    (QtCore.QEvent.Type.MouseButtonRelease, -40,
                     QtCore.Qt.MouseButton.NoButton),
                ):
                    point = QtCore.QPointF(x, y)
                    QtWidgets.QApplication.sendEvent(
                        box,
                        QtGui.QMouseEvent(
                            kind, point, box.mapToGlobal(point),
                            QtCore.Qt.MouseButton.LeftButton
                            if kind is not QtCore.QEvent.Type.MouseMove
                            else QtCore.Qt.MouseButton.NoButton,
                            buttons,
                            QtCore.Qt.KeyboardModifier.NoModifier,
                        ),
                    )
                qapp.processEvents()
                assert box.value() > before, f"{axis} arrow column did nothing"
                box.setValue(before)
                qapp.processEvents()

    def test_transform_fields_grow_with_a_wider_dock(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """Numeric fields should keep filling the command panel as the dock is widened."""
        window.create_primitive("box")
        qapp.processEvents()
        panel = window.command_panel
        # Creating a primitive leaves the Create tab in front; a hidden stacked page keeps
        # its stale geometry, so the Modify tab has to be on screen to be measured at all.
        panel.setCurrentIndex(1)
        qapp.processEvents()
        window.resizeDocks(
            [window.dock_command], [400], QtCore.Qt.Orientation.Horizontal
        )
        for _ in range(6):
            qapp.processEvents()
        narrow = panel.pos_spins[0].width()
        window.resizeDocks(
            [window.dock_command], [760], QtCore.Qt.Orientation.Horizontal
        )
        for _ in range(6):
            qapp.processEvents()
        wide = panel.pos_spins[0].width()
        assert wide > narrow + 40

    def test_a_scrub_in_the_transform_row_is_one_undo_entry(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """Section 4.4: dragging a position field must not fill the undo stack."""
        window.create_primitive("box")
        qapp.processEvents()
        panel = window.command_panel
        field = panel.pos_spins[0]
        before = len(window.stack._undo)

        for kind, x, buttons in (
            (QtCore.QEvent.Type.MouseButtonPress, 10, QtCore.Qt.MouseButton.LeftButton),
            *[
                (QtCore.QEvent.Type.MouseMove, x, QtCore.Qt.MouseButton.LeftButton)
                for x in range(11, 60)
            ],
            (QtCore.QEvent.Type.MouseButtonRelease, 60, QtCore.Qt.MouseButton.NoButton),
        ):
            point = QtCore.QPointF(x, 10)
            QtWidgets.QApplication.sendEvent(
                field,
                QtGui.QMouseEvent(
                    kind, point, field.mapToGlobal(point),
                    QtCore.Qt.MouseButton.LeftButton
                    if kind is not QtCore.QEvent.Type.MouseMove
                    else QtCore.Qt.MouseButton.NoButton,
                    buttons, QtCore.Qt.KeyboardModifier.NoModifier,
                ),
            )
        qapp.processEvents()
        assert len(window.stack._undo) == before + 1


class TestSelectionCycling:
    def test_repeated_clicks_cycle_farther_hits(
        self, window: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        viewport = window.viewport
        pos = QtCore.QPointF(120.0, 120.0)
        monkeypatch.setattr(viewport, "_pick_ids", lambda _pos: ["near", "mid", "far"])
        assert viewport._pick_next_id(pos) == "near"
        assert viewport._pick_next_id(pos) == "mid"
        assert viewport._pick_next_id(pos) == "far"
        assert viewport._pick_next_id(pos) == "near"

    def test_cycle_resets_when_mouse_moves(
        self, window: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        viewport = window.viewport
        monkeypatch.setattr(
            viewport, "_pick_ids", lambda pos: ["a", "b"] if pos.x() < 130.0 else ["x", "y"]
        )
        assert viewport._pick_next_id(QtCore.QPointF(120.0, 120.0)) == "a"
        assert viewport._pick_next_id(QtCore.QPointF(120.0, 120.0)) == "b"
        assert viewport._pick_next_id(QtCore.QPointF(170.0, 120.0)) == "x"


class TestActiveShadeFraming:
    """The blit must letterbox, never stretch (the detector is rarely square)."""

    @pytest.fixture
    def viewport(self, qapp: QtWidgets.QApplication) -> Iterator[GLViewport]:
        view = GLViewport(_default_scene())
        view.resize(1600, 800)
        view.show()
        qapp.processEvents()
        yield view
        view.close()

    @pytest.mark.parametrize("size_mm", [(430.0, 350.0), (350.0, 430.0), (430.0, 430.0)])
    def test_displayed_aspect_matches_the_detector(
        self, viewport: GLViewport, size_mm: tuple[float, float]
    ) -> None:
        viewport.scene.detector_node.detector.geometry.size_mm = size_mm
        scale_x, scale_y = viewport._xray_fit((512, 512))
        widget_aspect = viewport.width() / viewport.height()
        displayed = (scale_x / scale_y) * widget_aspect
        assert displayed == pytest.approx(size_mm[0] / size_mm[1], rel=1e-9)
        assert scale_x <= 1.0 and scale_y <= 1.0, "the image must fit inside the widget"

    def test_picking_maps_the_widget_centre_to_the_image_centre(
        self, viewport: GLViewport
    ) -> None:
        viewport.scene.detector_node.detector.geometry.size_mm = (430.0, 350.0)
        viewport._xray_object_id = np.zeros((350, 430), dtype=np.int32)
        centre = viewport._xray_pixel(
            QtCore.QPointF(viewport.width() / 2, viewport.height() / 2)
        )
        assert centre == (175, 215)

    def test_picking_outside_the_letterbox_returns_nothing(
        self, viewport: GLViewport
    ) -> None:
        viewport.scene.detector_node.detector.geometry.size_mm = (430.0, 350.0)
        viewport._xray_object_id = np.zeros((350, 430), dtype=np.int32)
        assert viewport._xray_pixel(QtCore.QPointF(2.0, viewport.height() / 2)) is None


class TestRenderTabPresets:
    """Named technique presets fill the knobs; edits fall back to Custom."""

    def test_named_preset_fills_technique_widgets(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        from xraysim.api.presets import TECHNIQUES

        panel = window.command_panel
        panel.preset_combo.setCurrentText("ABDOMEN_AP")
        qapp.processEvents()
        preset = TECHNIQUES["ABDOMEN_AP"]
        assert panel.preset_combo.currentText() == "ABDOMEN_AP"
        assert panel.kvp_spin.value() == pytest.approx(preset.kvp)
        assert panel.mas_spin.value() == pytest.approx(preset.mas)
        assert panel.grid_combo.currentText() == preset.grid
        assert panel.focal_combo.currentText() == preset.focal_spot
        assert panel.field_w_spin.value() == pytest.approx(preset.field_mm[0])
        assert panel.field_h_spin.value() == pytest.approx(preset.field_mm[1])
        assert panel.aec_spin.value() == pytest.approx(preset.target_detector_kerma_ugy)
        assert window.scene.source_node.source.kvp == pytest.approx(preset.kvp)

    def test_editing_a_technique_field_switches_to_custom(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        panel = window.command_panel
        panel.preset_combo.setCurrentText("CHEST_PA")
        qapp.processEvents()
        assert panel.preset_combo.currentText() == "CHEST_PA"
        panel.kvp_spin.setValue(90.0)
        qapp.processEvents()
        assert panel.preset_combo.currentText() == "Custom"
        assert window.scene.source_node.source.kvp == pytest.approx(90.0)

    def test_grid_edit_switches_to_custom(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        panel = window.command_panel
        panel.preset_combo.setCurrentText("CHEST_PA")
        qapp.processEvents()
        panel.grid_combo.setCurrentText("none")
        qapp.processEvents()
        assert panel.preset_combo.currentText() == "Custom"
        assert window.scene.detector_node.detector.grid is None

    def test_render_settings_reflect_pipeline_widgets(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        from xraysim.detector.scatter import KernelSuperpositionScatter, NoScatter

        panel = window.command_panel
        panel.noise_check.setChecked(False)
        panel.mtf_check.setChecked(False)
        panel.postproc_check.setChecked(True)
        panel.scatter_check.setChecked(True)
        panel.subsamples_spin.setValue(2)
        panel.seed_spin.setValue(42)
        panel.focal_mode_combo.setCurrentText("accurate")
        qapp.processEvents()
        settings = panel.render_settings()
        assert settings.apply_noise is False
        assert settings.apply_mtf is False
        assert settings.apply_postproc is True
        assert isinstance(settings.scatter_model, KernelSuperpositionScatter)
        assert settings.subsamples == 2
        assert settings.seed == 42
        assert settings.focal_spot_mode == "accurate"
        panel.scatter_check.setChecked(False)
        assert isinstance(panel.render_settings().scatter_model, NoScatter)

    def test_pipeline_edits_do_not_clear_named_preset(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        panel = window.command_panel
        panel.preset_combo.setCurrentText("EXTREMITY")
        qapp.processEvents()
        panel.noise_check.setChecked(False)
        panel.subsamples_spin.setValue(3)
        qapp.processEvents()
        assert panel.preset_combo.currentText() == "EXTREMITY"


class TestThemeSwitching:
    """Themes apply instantly through the application stylesheet."""

    @pytest.fixture(autouse=True)
    def _restore_default_theme(self, qapp: QtWidgets.QApplication) -> Iterator[None]:
        from xraysim.gui.theme import DEFAULT_THEME, apply_theme

        yield
        apply_theme(DEFAULT_THEME, persist=True)
        qapp.processEvents()

    def test_menu_lists_every_catalogued_theme(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        from xraysim.gui.theme import theme_ids

        assert set(window.theme_actions) == set(theme_ids())

    def test_set_theme_updates_stylesheet_immediately(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        from xraysim.gui.theme import THEMES, current_theme_id

        window.set_theme("paper")
        qapp.processEvents()
        assert current_theme_id() == "paper"
        assert window.theme_actions["paper"].isChecked()
        sheet = qapp.styleSheet()
        assert THEMES["paper"].colors["accent"] in sheet
        assert THEMES["paper"].colors["bg"] in sheet

        window.set_theme("midnight")
        qapp.processEvents()
        assert current_theme_id() == "midnight"
        sheet = qapp.styleSheet()
        assert THEMES["midnight"].colors["accent"] in sheet
        assert THEMES["paper"].colors["bg"] not in sheet

    def test_theme_choice_is_persisted(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        from xraysim.gui.theme import apply_theme, load_saved_theme

        window.set_theme("carbon")
        qapp.processEvents()
        assert load_saved_theme() == "carbon"
        apply_theme("slate", persist=True)
        assert load_saved_theme() == "slate"
