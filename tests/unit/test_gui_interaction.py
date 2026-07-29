"""GUI interaction tests: creation, drag-and-drop, hotkeys and panel wiring.

Marked ``gui`` because they need PySide6 and a display; run with ``-m gui``. They drive
the real widgets rather than mocks, since the bugs these guard against (a hotkey wired to
the wrong scope, a panel that stops following the selection) only exist in the wiring.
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
from xraysim.gui.main_window import MainWindow
from xraysim.gui.panels.material_editor import material_mime_data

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


class TestVolumePreviewBadge:
    """Section 3.7: nobody may mistake the coloured preview for a radiograph."""

    @staticmethod
    def _with_volume(window: MainWindow) -> VolumeNode:
        node = VolumeNode(
            name="phantom",
            density=np.full((4, 4, 4), 1.0, np.float16),
            material=np.zeros((4, 4, 4), np.uint8),
        )
        window.scene.add_node(node)
        return node

    def test_no_badge_in_bounding_box_mode(self, window: MainWindow) -> None:
        from xraysim.core.settings import settings

        self._with_volume(window)
        settings().set("viewport.volume.mode", "bbox")
        assert window.viewport._preview_badge_text() == ""

    def test_the_badge_names_the_mode_and_the_preset(self, window: MainWindow) -> None:
        from xraysim.core.settings import settings

        self._with_volume(window)
        settings().set("viewport.volume.mode", "slices")
        settings().set("viewport.volume.lut_preset", "CT-Bone")
        text = window.viewport._preview_badge_text()
        assert "slices" in text
        assert "CT-Bone" in text
        assert "not a render" in text

    def test_a_scene_with_no_volume_shows_no_badge(self, window: MainWindow) -> None:
        """The default scene has a water phantom mesh, not a voxel volume."""
        from xraysim.core.settings import settings

        settings().set("viewport.volume.mode", "slices")
        assert not any(isinstance(n, VolumeNode) for n in window.scene)
        assert window.viewport._preview_badge_text() == ""

    def test_a_hidden_volume_shows_no_badge(self, window: MainWindow) -> None:
        from xraysim.core.settings import settings

        node = self._with_volume(window)
        node.visible = False
        settings().set("viewport.volume.mode", "slices")
        assert window.viewport._preview_badge_text() == ""

    def test_the_lut_follows_the_preset_setting(self, window: MainWindow) -> None:
        from xraysim.core.settings import settings
        from xraysim.core.volume_lut import LUT_PRESETS

        settings().set("viewport.volume.lut_preset", "CT-Soft-Tissue")
        assert window.viewport._volume_lut() is LUT_PRESETS["CT-Soft-Tissue"]

    def test_custom_bands_reach_the_viewport_without_a_reload(self, window: MainWindow) -> None:
        """Switching the mapping must recolour, not re-import."""
        from xraysim.core.settings import Layer, settings
        from xraysim.core.volume_lut import CUSTOM_LUT_NAME

        settings().set("viewport.volume.lut_preset", CUSTOM_LUT_NAME)
        settings().set(
            "viewport.volume.lut_bands",
            [
                {
                    "name": "Air",
                    "hu_min": -1024.0,
                    "hu_max": -900.0,
                    "color": "#000000",
                    "opacity": 0.0,
                },
                {
                    "name": "Everything",
                    "hu_min": -900.0,
                    "hu_max": 3000.0,
                    "color": "#00ff88",
                    "opacity": 0.5,
                },
            ],
            layer=Layer.SCENE,
        )
        lut = window.viewport._volume_lut()
        assert lut.name == CUSTOM_LUT_NAME
        assert [b.name for b in lut.bands] == ["Air", "Everything"]


class TestVolumePreviewRendering:
    """The GL path, on whatever driver the test machine has.

    Skipped rather than failed where there is no context: a headless CI box has nothing
    to say about whether a 3D texture uploads, and pretending otherwise would make the
    suite red for a reason unrelated to the change under test.
    """

    @pytest.fixture
    def volume_window(self, window: MainWindow, qapp: QtWidgets.QApplication) -> MainWindow:
        from xraysim.core.settings import settings

        if window.viewport._ctx is None:
            pytest.skip("no OpenGL context on this machine")
        # A ramp, so the LUT has something to distinguish rather than one flat colour.
        density = np.linspace(0.0, 2.0, 16 * 16 * 16, dtype=np.float32)
        window.scene.add_node(
            VolumeNode(
                name="ramp",
                density=density.reshape(16, 16, 16).astype(np.float16),
                material=np.zeros((16, 16, 16), np.uint8),
                spacing_mm=np.array([2.0, 2.0, 2.0]),
            )
        )
        settings().set("viewport.volume.mode", "slices")
        window.viewport.update()
        window.viewport.repaint()
        qapp.processEvents()
        return window

    def test_the_slice_shader_compiles(self, volume_window: MainWindow) -> None:
        assert volume_window.viewport._slice_prog is not None

    def test_the_volume_is_uploaded_as_a_3d_texture(self, volume_window: MainWindow) -> None:
        cache = volume_window.viewport._volumes
        assert cache.volumes, "no volume texture was built"
        texture = next(iter(cache.volumes.values()))
        assert texture.shape_zyx == (16, 16, 16)
        assert texture.density_hi > texture.density_lo

    def test_a_palette_is_built_for_the_active_lut(self, volume_window: MainWindow) -> None:
        from xraysim.gui.viewport.volume_preview import LUT_TEXELS

        palette = volume_window.viewport._volumes.lut_texture
        assert palette is not None
        assert palette.size == (LUT_TEXELS, 1)

    def test_the_offscreen_path_survived_the_volume_pass(self, volume_window: MainWindow) -> None:
        """``paintGL`` catches everything and degrades; that must not have happened."""
        assert not volume_window.viewport._offscreen_disabled

    def test_switching_the_preset_does_not_re_upload_the_volume(
        self, volume_window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """Recolouring rebuilds a 1024-texel strip, not a 3D texture."""
        from xraysim.core.settings import settings

        viewport = volume_window.viewport
        before = next(iter(viewport._volumes.volumes.values())).texture

        settings().set("viewport.volume.lut_preset", "CT-Bone")
        viewport.repaint()
        qapp.processEvents()

        assert next(iter(viewport._volumes.volumes.values())).texture is before

    def test_bounding_box_mode_builds_no_textures(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        from xraysim.core.settings import settings

        if window.viewport._ctx is None:
            pytest.skip("no OpenGL context on this machine")
        window.scene.add_node(
            VolumeNode(
                name="ramp",
                density=np.full((8, 8, 8), 1.0, np.float16),
                material=np.zeros((8, 8, 8), np.uint8),
            )
        )
        settings().set("viewport.volume.mode", "bbox")
        window.viewport.repaint()
        qapp.processEvents()
        assert not window.viewport._volumes.volumes

    def test_orientation_labels_are_collected_for_the_overlay(
        self, volume_window: MainWindow
    ) -> None:
        assert len(volume_window.viewport._volume_label_points) == 6

    def test_the_direct_fallback_path_also_draws_volumes(
        self, volume_window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        """The fallback has only ever been exercised deliberately, never by a driver.

        It matters here because the slice pass turns depth writes off, and moderngl puts
        ``depth_mask`` on the framebuffer -- which is a different object in this path.
        """
        viewport = volume_window.viewport
        viewport._volumes.forget()
        viewport.targets.release()
        viewport._offscreen_disabled = True
        try:
            viewport.repaint()
            qapp.processEvents()
            assert viewport._volumes.volumes, "the fallback drew no volume"
        finally:
            viewport._offscreen_disabled = False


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

        send_key(window.viewport, QtCore.Qt.Key.Key_D, QtCore.Qt.KeyboardModifier.ControlModifier)
        assert len(window.scene.nodes) == count + 1
        clone = window.scene[window.viewport.selected_id]
        assert clone.node_id != original.node_id
        assert clone.name != original.name

    def test_delete_is_undoable(self, window: MainWindow, qapp: QtWidgets.QApplication) -> None:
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
                    (QtCore.QEvent.Type.MouseButtonPress, 10, QtCore.Qt.MouseButton.LeftButton),
                    (QtCore.QEvent.Type.MouseMove, -40, QtCore.Qt.MouseButton.LeftButton),
                    (QtCore.QEvent.Type.MouseButtonRelease, -40, QtCore.Qt.MouseButton.NoButton),
                ):
                    point = QtCore.QPointF(x, y)
                    QtWidgets.QApplication.sendEvent(
                        box,
                        QtGui.QMouseEvent(
                            kind,
                            point,
                            box.mapToGlobal(point),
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
        window.resizeDocks([window.dock_command], [400], QtCore.Qt.Orientation.Horizontal)
        for _ in range(6):
            qapp.processEvents()
        narrow = panel.pos_spins[0].width()
        window.resizeDocks([window.dock_command], [760], QtCore.Qt.Orientation.Horizontal)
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
                    kind,
                    point,
                    field.mapToGlobal(point),
                    QtCore.Qt.MouseButton.LeftButton
                    if kind is not QtCore.QEvent.Type.MouseMove
                    else QtCore.Qt.MouseButton.NoButton,
                    buttons,
                    QtCore.Qt.KeyboardModifier.NoModifier,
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


class TestOverlayDoesNotDisturbGLState:
    """Regression: the QPainter overlays used to silently disable viewport MSAA.

    ``QPainter`` on a ``QOpenGLWidget`` runs Qt's own OpenGL paint engine, which leaves
    ``GL_MULTISAMPLE``, ``GL_BLEND`` and ``GL_DEPTH_TEST`` disabled and the blend source
    factor switched to ``GL_ONE``. Nothing put multisampling or the blend factor back, so
    from the *next* frame on the whole viewport rendered without anti-aliasing and drew
    every alpha-blended line at full intensity -- and switching the overlay back off did
    not undo it, because the damage was to context state rather than to the overlay.

    The assertion is on rendered pixels rather than on GL enum state: it is what the user
    sees, and it needs no platform-specific ``glIsEnabled`` binding to check.
    """

    @staticmethod
    def _framebuffer(viewport: Any, qapp: QtWidgets.QApplication) -> Any:
        viewport.update()
        qapp.processEvents()
        image = viewport.grabFramebuffer().convertToFormat(QtGui.QImage.Format.Format_RGB32)
        width, height = image.width(), image.height()
        raw = np.frombuffer(image.constBits(), np.uint8)
        return raw.reshape(height, image.bytesPerLine() // 4, 4)[:, :width, :3].astype(np.int16)

    def test_statistics_overlay_leaves_the_render_untouched(
        self, window: MainWindow, qapp: QtWidgets.QApplication
    ) -> None:
        from xraysim.core.settings import settings

        viewport = window.viewport
        if not viewport.gl_available:
            pytest.skip("no GL context")

        settings().set("viewport.helpers.stats_overlay", False)
        qapp.processEvents()
        before = self._framebuffer(viewport, qapp)

        settings().set("viewport.helpers.stats_overlay", True)
        qapp.processEvents()
        # Two frames: the state damage only ever showed up on the frame *after* the one
        # that painted the overlay, so a single frame would have passed even when broken.
        self._framebuffer(viewport, qapp)
        during = self._framebuffer(viewport, qapp)

        settings().set("viewport.helpers.stats_overlay", False)
        qapp.processEvents()
        after = self._framebuffer(viewport, qapp)

        # The overlay box sits at the top left; compare the region it never draws into.
        region = (slice(before.shape[0] // 2, None), slice(before.shape[1] // 2, None))
        assert np.array_equal(during[region], before[region]), (
            "enabling the statistics overlay changed the rendered image"
        )
        assert np.array_equal(after[region], before[region]), (
            "disabling the statistics overlay did not restore the rendered image"
        )


class TestOverlayTextIsLegible:
    """Regression: the viewport's text overlays came out as unreadable speckle.

    ``QPainter.drawText`` on the viewport goes through Qt's OpenGL glyph cache, and on at
    least one driver that cache returns eroded glyphs -- strokes broken up into scattered
    pixels, which at the 8 pt these overlays use is illegible. It is specifically the glyph
    path: ``drawImage`` through the *same* GL paint engine is pixel-exact, and none of the
    GL state the viewport owns (blend factors, multisampling, unpack alignment) changes the
    outcome. So the text is rasterized by the raster paint engine and blitted.

    These assertions are on the rasterized images rather than on the widget, so they need
    no GL context and run anywhere -- which is the point, since the GL-dependent overlay
    test above cannot run offscreen at all.
    """

    @staticmethod
    def _coverage(image: QtGui.QImage, color: QtGui.QColor) -> int:
        """How many pixels carry the ink colour, at any anti-aliased strength."""
        rgb = image.convertToFormat(QtGui.QImage.Format.Format_ARGB32)
        raw = np.frombuffer(rgb.constBits(), np.uint8)
        pixels = raw.reshape(rgb.height(), rgb.bytesPerLine() // 4, 4)[:, : rgb.width()]
        # BGRA in memory; a pixel counts when it has moved at least a third of the way
        # from the background towards the ink colour in the ink's strongest channel.
        channel = int(np.argmax([color.blue(), color.green(), color.red()]))
        return int(
            (pixels[..., channel] > max(color.blue(), color.green(), color.red()) // 3).sum()
        )

    def test_a_text_run_rasterizes_to_readable_ink(self, qapp: QtWidgets.QApplication) -> None:
        from xraysim.gui.viewport.gl_viewport import TEXT_IMAGE_PAD_PX, _text_image

        font = QtGui.QFont()
        font.setPointSizeF(8.0)
        color = QtGui.QColor("#7fd4ff")
        image, offset = _text_image("R", font, color, 1.0)

        metrics = QtGui.QFontMetricsF(font)
        # Sized to the run's layout, not to a glyph-outline bound: an outline bound is
        # allowed to be the invalid sentinel (origin 100000, 100000), and using it as a
        # blit offset put the label a hundred thousand pixels off screen with no error.
        assert image.width() >= metrics.horizontalAdvance("R")
        assert image.height() >= metrics.height()

        # The offset is from the *baseline* to the image's top-left, so blitting at
        # ``baseline + offset`` puts the run exactly where a ``drawText`` at ``baseline``
        # would have: up by the ascent, and left by the guard band.
        assert offset.x() == pytest.approx(-TEXT_IMAGE_PAD_PX)
        assert offset.y() == pytest.approx(-(TEXT_IMAGE_PAD_PX + metrics.ascent()))

        # The regression itself: strokes reduced to scattered pixels. Rather than pick a
        # coverage fraction out of the air, compare against the same glyph drawn by the
        # raster engine into a deliberately oversized image -- room enough that nothing can
        # be clipped. ``_text_image`` is that same raster render, so it must not lose a
        # pixel of ink to its own sizing, padding or premultiplied format. An undersized
        # image or a wrong offset shows up here as missing ink, which is exactly how the
        # invalid-sentinel bug above presented.
        roomy = QtGui.QImage(
            image.width() * 4, image.height() * 4, QtGui.QImage.Format.Format_ARGB32_Premultiplied
        )
        roomy.fill(QtCore.Qt.GlobalColor.transparent)
        reference = QtGui.QPainter(roomy)
        reference.setFont(font)
        reference.setPen(color)
        # An integer baseline in both, so the two rasterizations are directly comparable
        # rather than differing by a sub-pixel positioning of the glyph.
        reference.drawText(QtCore.QPointF(image.width(), image.height()), "R")
        reference.end()

        assert self._coverage(image, color) == self._coverage(roomy, color), (
            "the rasterized run does not carry the same ink as a plain raster drawText; "
            "the glyph is being clipped or eroded"
        )

    def test_the_statistics_box_is_sized_to_its_lines_and_holds_text(
        self, qapp: QtWidgets.QApplication
    ) -> None:
        from xraysim.gui.viewport.gl_viewport import _stats_image

        font = QtGui.QFont()
        font.setPointSizeF(8.0)
        lines = ["frame        1.44 ms  (CPU submit)", "raster       1.00 ms", "MSAA         4x"]
        image = _stats_image(lines, font, 1.0)

        metrics = QtGui.QFontMetricsF(font)
        assert image.width() >= metrics.horizontalAdvance(lines[0])
        assert image.height() >= metrics.height() * len(lines)

        # Every line must have put ink on the panel, not just the first.
        rgb = image.convertToFormat(QtGui.QImage.Format.Format_ARGB32)
        raw = np.frombuffer(rgb.constBits(), np.uint8)
        pixels = raw.reshape(rgb.height(), rgb.bytesPerLine() // 4, 4)[:, : rgb.width()]
        # Text is #c9d3de on a (16, 18, 20) panel, so bright pixels are text.
        bright = pixels[..., 2] > 100
        rows = np.flatnonzero(bright.any(axis=1))
        assert bright.sum() > 100, "the statistics box came out with almost no text in it"
        assert rows.max() - rows.min() > metrics.height() * (len(lines) - 1) * 0.5, (
            "text is confined to one band; later lines were not drawn"
        )

    def test_a_hidpi_overlay_is_rasterized_at_device_resolution(
        self, qapp: QtWidgets.QApplication
    ) -> None:
        from xraysim.gui.viewport.gl_viewport import _stats_image

        font = QtGui.QFont()
        font.setPointSizeF(8.0)
        lines = ["frame        1.44 ms"]
        one_x = _stats_image(lines, font, 1.0)
        two_x = _stats_image(lines, font, 2.0)

        # Twice the device pixels for the same logical size: the glyphs are rasterized at
        # the display's real resolution rather than blown up from a 1x bitmap.
        assert two_x.width() >= one_x.width() * 2 - 2
        assert two_x.height() >= one_x.height() * 2 - 2
        assert two_x.devicePixelRatio() == 2.0
        assert abs(two_x.width() / two_x.devicePixelRatio() - one_x.width()) <= 2
