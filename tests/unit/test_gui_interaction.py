"""GUI interaction tests: creation, drag-and-drop, hotkeys and ActiveShade framing.

Marked ``gui`` because they need PySide6 and a display; run with ``-m gui``. They drive
the real widgets rather than mocks, since the bugs these guard against (a hotkey wired to
the wrong scope, a stretched ActiveShade blit) only exist in the wiring.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("moderngl")

from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.nodes import MeshNode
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
