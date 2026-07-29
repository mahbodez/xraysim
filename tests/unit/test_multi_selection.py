"""Multi-object selection (spec v2 section 2.5).

Two things are being asserted here, and only the second is about selection.

The first is the 3ds Max binding set: a plain click replaces, Ctrl toggles, Alt removes,
and Alt + LMB still orbits when it is *dragged* rather than clicked. That last one is the
awkward case -- the binding is deliberately overloaded -- so the click/drag threshold gets
its own tests in both directions.

The second, and the one that would actually cost a user their work, is that every tool
which acts on "the selection" acts on all of it and produces exactly **one** undo entry.
A Delete that removes four objects in four undo steps is not an implementation detail; it
is a user pressing Ctrl+Z once, seeing three objects still missing, and losing trust in
the undo stack.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.nodes import MeshNode
from xraysim.core.pivot import PivotMode, pivot_world, set_pivot_world
from xraysim.core.transform import Transform, quat_from_euler_xyz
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


def make_boxes(window, qapp, count: int = 3) -> list[str]:  # type: ignore[no-untyped-def]
    """Create ``count`` boxes, spread apart, and return their ids."""
    ids: list[str] = []
    for i in range(count):
        window.create_primitive("box")
        qapp.processEvents()
        node = window.selected_node()
        assert node is not None
        node.transform.translation = np.array([120.0 * i, 0.0, 0.0])
        ids.append(node.node_id)
    return ids


def click(viewport, node_id: str, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):  # type: ignore[no-untyped-def]
    """Simulate a viewport click that picks ``node_id``, whatever the camera is doing.

    The pick itself is exercised elsewhere; what is under test here is what the *modifier*
    does with the result, so the ray cast is stubbed rather than aimed.
    """
    viewport._pick_ids = lambda _pos, _id=node_id: [_id]  # type: ignore[method-assign]
    event = QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonPress,
        QtCore.QPointF(400.0, 300.0),
        QtCore.QPointF(400.0, 300.0),
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.LeftButton,
        modifiers,
    )
    viewport.mousePressEvent(event)
    if modifiers & QtCore.Qt.KeyboardModifier.AltModifier:
        # Alt + LMB opens as a navigation gesture; the click intent resolves on release.
        release = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.QPointF(400.0, 300.0),
            QtCore.QPointF(400.0, 300.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
            modifiers,
        )
        viewport.mouseReleaseEvent(release)


class TestBindings:
    """Section 2.5: click replaces, Ctrl toggles, Alt removes."""

    def test_a_plain_click_replaces_the_selection(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, _c = make_boxes(window, qapp)
        click(window.viewport, a)
        click(window.viewport, b)
        assert window.viewport.selected_ids == (b,)

    def test_ctrl_click_adds(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        click(window.viewport, a)
        click(window.viewport, b, QtCore.Qt.KeyboardModifier.ControlModifier)
        click(window.viewport, c, QtCore.Qt.KeyboardModifier.ControlModifier)
        assert set(window.viewport.selected_ids) == {a, b, c}
        # The last one clicked is the active node the single-object panels follow.
        assert window.viewport.selected_id == c

    def test_ctrl_click_on_a_selected_object_removes_it(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        """Toggle, not add: it is the only way to undo a mis-click without starting over."""
        a, b, _c = make_boxes(window, qapp)
        click(window.viewport, a)
        click(window.viewport, b, QtCore.Qt.KeyboardModifier.ControlModifier)
        click(window.viewport, b, QtCore.Qt.KeyboardModifier.ControlModifier)
        assert window.viewport.selected_ids == (a,)

    def test_alt_click_removes(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, b, c])
        click(window.viewport, b, QtCore.Qt.KeyboardModifier.AltModifier)
        assert set(window.viewport.selected_ids) == {a, c}

    def test_alt_click_on_an_unselected_object_changes_nothing(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, _c = make_boxes(window, qapp)
        window.on_selection_set([a])
        click(window.viewport, b, QtCore.Qt.KeyboardModifier.AltModifier)
        assert window.viewport.selected_ids == (a,)

    def test_alt_drag_still_orbits(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        """The overloaded binding: held and moved it is navigation, not a deselect."""
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        viewport = window.viewport
        viewport._pick_ids = lambda _pos: [b]  # type: ignore[method-assign]
        before = np.array(viewport.camera.eye, dtype=float)

        alt = QtCore.Qt.KeyboardModifier.AltModifier
        viewport.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QPointF(400.0, 300.0), QtCore.QPointF(400.0, 300.0),
                QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton, alt,
            )
        )
        viewport.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(460.0, 330.0), QtCore.QPointF(460.0, 330.0),
                QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton, alt,
            )
        )
        viewport.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                QtCore.QPointF(460.0, 330.0), QtCore.QPointF(460.0, 330.0),
                QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton, alt,
            )
        )
        assert set(window.viewport.selected_ids) == {a, b}
        assert not np.allclose(np.array(viewport.camera.eye, dtype=float), before)

    def test_clicking_empty_space_with_a_modifier_keeps_the_selection(
        self, window, qapp
    ) -> None:  # type: ignore[no-untyped-def]
        """A miss with Ctrl held is a miss, not "deselect everything"."""
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        window.viewport._pick_ids = lambda _pos: []  # type: ignore[method-assign]
        click(window.viewport, "", QtCore.Qt.KeyboardModifier.ControlModifier)
        assert set(window.viewport.selected_ids) == {a, b}

    def test_clicking_empty_space_clears(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        window.viewport._pick_ids = lambda _pos: []  # type: ignore[method-assign]
        click(window.viewport, "")
        assert window.viewport.selected_ids == ()

    def test_select_all_and_invert_are_complements(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        make_boxes(window, qapp)
        window.select_all()
        everything = set(window.viewport.selected_ids)
        assert len(everything) == len([n for n in window.scene if n.visible])
        window.invert_selection()
        assert window.viewport.selected_ids == ()

    def test_a_locked_selection_ignores_clicks(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a])
        window.viewport.lock_selection = True
        click(window.viewport, b, QtCore.Qt.KeyboardModifier.ControlModifier)
        assert window.viewport.selected_ids == (a,)


class TestSelectionState:
    """The single-selection API stays exactly what it was."""

    def test_selected_id_is_the_active_member(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        assert window.viewport.selected_id == b
        assert window.selected_node() is window.scene[b]

    def test_assigning_selected_id_replaces_the_whole_selection(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, b])
        window.viewport.selected_id = c
        assert window.viewport.selected_ids == (c,)
        window.viewport.selected_id = None
        assert window.viewport.selected_ids == ()

    def test_a_deleted_node_drops_out_of_the_selection(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b, "does-not-exist"])
        assert set(window.viewport.selected_ids) == {a, b}

    def test_the_explorer_mirrors_the_viewport(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        qapp.processEvents()
        assert set(window.scene_explorer.selected_node_ids()) == {a, b}

    def test_the_viewport_mirrors_the_explorer(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, _c = make_boxes(window, qapp)
        window.scene_explorer.refresh()
        for i in range(window.scene_explorer.tree.topLevelItemCount()):
            item = window.scene_explorer.tree.topLevelItem(i)
            item.setSelected(
                item.data(0, QtCore.Qt.ItemDataRole.UserRole) in (a, b)
            )
        window.scene_explorer._on_selection()
        qapp.processEvents()
        assert set(window.viewport.selected_ids) == {a, b}


class TestHoverOutlineOutlivesTheNodeItPointsAt:
    """``hovered_id`` may name a node the ID pass no longer draws.

    ``_sample_hover`` only refreshes on a mouse *move*, so deleting the object under the
    cursor -- with Del, from the Scene Explorer, from the context menu -- leaves the id
    behind. It used to reach ``_id_order.index`` and raise ``ValueError``; ``paintGL``
    answers an exception by disabling the offscreen path permanently, so the whole
    viewport lost MSAA, its gradient background and its resolve pass until the
    application was restarted. That is why these assert on the pass *list*: the outline
    is the trivial half of the damage.
    """

    def test_a_hovered_node_that_left_the_id_buffer_is_not_outlined(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        viewport = window.viewport
        viewport.set_hovered(a)
        window.on_selection_set([a])
        window.delete_selected()
        qapp.processEvents()
        # What the next frame's ID pass would rebuild, now that `a` is gone. Staged by
        # hand because an offscreen test has no framebuffer to run the pass into.
        viewport._id_order = [b]

        passes = viewport._outline_passes(viewport.config)

        assert viewport.hovered_id == a, "the cursor did not move, so the id is still stale"
        assert all(i in viewport._id_order for ids, _colour, _sil in passes for i in ids)

    def test_a_live_hover_is_still_outlined(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        viewport = window.viewport
        window.on_selection_set([])  # creating a box selects it; the hover pass is what is under test
        viewport._id_order = [a, b]
        viewport.set_hovered(a)

        passes = viewport._outline_passes(viewport.config)

        assert [ids for ids, _colour, sil in passes if not sil] == [[a]]

    def test_deleting_the_hovered_node_keeps_the_offscreen_path(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        """The end-to-end statement of the bug. Needs a real GL context; see TODO.md."""
        window.show()  # Qt only calls initializeGL once the widget is shown
        qapp.processEvents()
        if window.viewport._ctx is None:
            pytest.skip("no OpenGL context on this machine")
        (a,) = make_boxes(window, qapp, 1)
        window.on_selection_set([a])
        window.viewport.set_hovered(a)
        window.viewport.repaint()
        qapp.processEvents()

        window.delete_selected()
        qapp.processEvents()
        window.viewport.repaint()
        qapp.processEvents()

        assert not window.viewport._offscreen_disabled
        assert window.viewport.targets.valid

    def test_the_fallback_is_reported_loudly_and_once(self, window, qapp, caplog) -> None:  # type: ignore[no-untyped-def]
        """A silent degradation is how this went unnoticed; see ``_report_fallback``."""
        import logging

        (a,) = make_boxes(window, qapp, 1)
        viewport = window.viewport
        viewport.set_hovered(a)
        viewport._id_order = []

        with caplog.at_level(logging.ERROR, logger="xraysim.gui.viewport.gl_viewport"):
            viewport._report_fallback("a test said so")
            viewport._report_fallback("and again")

        records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(records) == 1, "paintGL runs at frame rate; report once, not per frame"
        message = records[0].getMessage()
        assert "a test said so" in message
        assert "STALE" in message and a in message


class TestGizmoOverManyObjects:
    """Section 7.7: one gizmo, one rigid motion, one undo entry."""

    def test_the_gizmo_sits_at_the_selection_centre(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, b, c])
        window.viewport.gizmo_mode = "move"
        frame = window.viewport.selection_gizmo_frame()
        np.testing.assert_allclose(frame.translation, [120.0, 0.0, 0.0], atol=1e-9)

    def test_with_one_object_it_is_the_single_object_frame(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        (a,) = make_boxes(window, qapp, 1)
        window.on_selection_set([a])
        window.viewport.gizmo_mode = "move"
        node = window.scene[a]
        np.testing.assert_allclose(
            window.viewport.selection_gizmo_frame().matrix(),
            window.viewport.gizmo_frame(node).matrix(),
            atol=1e-12,
        )

    def test_a_drag_moves_every_member_and_keeps_the_arrangement(
        self, window, qapp
    ) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        viewport = window.viewport
        before = [window.scene[i].transform.translation.copy() for i in (a, b)]
        gap = before[1] - before[0]

        self._drag(viewport, np.array([40.0, -15.0, 5.0]))
        qapp.processEvents()

        after = [window.scene[i].transform.translation.copy() for i in (a, b)]
        np.testing.assert_allclose(after[1] - after[0], gap, atol=1e-9)
        for start, end in zip(before, after, strict=True):
            np.testing.assert_allclose(end - start, [40.0, -15.0, 5.0], atol=1e-9)

    def test_a_multi_object_drag_is_one_undo_entry(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, b, c])
        depth = len(window.stack._undo)
        self._drag(window.viewport, np.array([25.0, 0.0, 0.0]))
        qapp.processEvents()
        assert len(window.stack._undo) == depth + 1

    def test_undo_restores_every_member(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, b, c])
        before = [window.scene[i].transform.translation.copy() for i in (a, b, c)]
        self._drag(window.viewport, np.array([25.0, 60.0, -10.0]))
        qapp.processEvents()
        window.undo()
        qapp.processEvents()
        for node_id, position in zip((a, b, c), before, strict=True):
            np.testing.assert_allclose(
                window.scene[node_id].transform.translation, position, atol=1e-9
            )

    def test_a_pivot_mode_drag_moves_every_pivot_and_no_geometry(
        self, window, qapp
    ) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        window.viewport.set_pivot_mode(PivotMode.AFFECT_PIVOT)
        geometry = [window.scene[i].transform.matrix().copy() for i in (a, b)]
        pivots = [pivot_world(window.scene[i]).translation.copy() for i in (a, b)]

        self._drag(window.viewport, np.array([30.0, 0.0, 0.0]))
        qapp.processEvents()

        for node_id, matrix, pivot in zip((a, b), geometry, pivots, strict=True):
            node = window.scene[node_id]
            np.testing.assert_allclose(node.transform.matrix(), matrix, atol=1e-9)
            np.testing.assert_allclose(
                pivot_world(node).translation,
                pivot + np.array([30.0, 0.0, 0.0]),
                atol=1e-9,
            )

    def test_cancelling_restores_every_member(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        viewport = window.viewport
        before = [window.scene[i].transform.translation.copy() for i in (a, b)]
        depth = len(window.stack._undo)

        self._begin_drag(viewport)
        viewport._apply_gizmo_drag(QtCore.QPointF(500.0, 300.0))
        viewport._cancel_gizmo_drag()
        qapp.processEvents()

        assert len(window.stack._undo) == depth
        for node_id, position in zip((a, b), before, strict=True):
            np.testing.assert_allclose(
                window.scene[node_id].transform.translation, position, atol=1e-9
            )

    @staticmethod
    def _begin_drag(viewport) -> None:  # type: ignore[no-untyped-def]
        """Grab the gizmo's screen-space handle at the selection centre."""
        from xraysim.gui.viewport.gl_viewport import _NodeState

        viewport.gizmo_mode = "move"
        frame = viewport.selection_gizmo_frame()
        viewport.gizmo.configure(frame, viewport.camera, viewport.width(), viewport.height())
        handle = next(h for h in viewport.gizmo.handles() if h.kind.name == "SCREEN")
        assert viewport.gizmo.begin_drag(handle, (400.0, 300.0), frame)
        viewport._drag_start_frame = frame.copy()
        viewport._drag_start_states = {
            node.node_id: _NodeState(node.transform.copy(), node.pivot_offset.copy())
            for node in viewport.selected_nodes()
        }

    def _drag(self, viewport, offset: np.ndarray) -> None:  # type: ignore[no-untyped-def]
        """Apply an exact world-space translation through the drag machinery.

        Driving the solver with a synthetic end frame rather than with pixel coordinates
        keeps the assertion about *what a drag does to a selection* rather than about how
        far 60 pixels happens to be at the current camera distance.
        """
        self._begin_drag(viewport)
        frame = viewport._drag_start_frame.copy()
        frame.translation = frame.translation + offset
        for node_id, (transform, pivot_offset) in viewport._solve_drag(frame).items():
            node = viewport.scene.get(node_id)
            node.transform, node.pivot_offset = transform, pivot_offset
        viewport._finish_gizmo_drag()


class TestScalingASelection:
    """The bug this class exists for: the active object jumped to the selection centre.

    A multi-object gizmo starts from a *synthetic* frame at the mean of the pivots with
    unit scale. Reading the drag ratio against a node's own scale, and then writing that
    synthetic frame back onto the active node, both mis-scaled it and teleported it.
    """

    def test_scaling_moves_no_object(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, b, c])
        before = [window.scene[i].transform.translation.copy() for i in (a, b, c)]

        self._scale(window.viewport, 2.0)
        qapp.processEvents()

        for node_id, position in zip((a, b, c), before, strict=True):
            np.testing.assert_allclose(
                window.scene[node_id].transform.translation, position, atol=1e-9
            )

    def test_every_object_gets_the_same_ratio(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.scene[a].transform.scale = np.array([1.0, 1.0, 1.0])
        window.scene[b].transform.scale = np.array([3.0, 3.0, 3.0])
        window.on_selection_set([a, b])

        self._scale(window.viewport, 2.0)
        qapp.processEvents()

        np.testing.assert_allclose(window.scene[a].transform.scale, 2.0, atol=1e-9)
        np.testing.assert_allclose(window.scene[b].transform.scale, 6.0, atol=1e-9)

    def test_scaling_holds_the_pivot_and_not_the_object_origin(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        (a,) = make_boxes(window, qapp, 1)
        node = window.scene[a]
        node.pivot_offset = set_pivot_world(
            node,
            Transform(
                translation=node.transform.translation + np.array([50.0, 0.0, 0.0])
            ),
        )
        window.on_selection_set([a])
        pivot_before = pivot_world(node).translation.copy()

        self._scale(window.viewport, 3.0)
        qapp.processEvents()

        np.testing.assert_allclose(pivot_world(node).translation, pivot_before, atol=1e-9)
        # ... and the object origin had to move for that to be true.
        assert not np.allclose(node.transform.translation, pivot_before)

    def test_a_multi_object_scale_is_one_undo_entry(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, b, c])
        depth = len(window.stack._undo)
        self._scale(window.viewport, 1.5)
        qapp.processEvents()
        assert len(window.stack._undo) == depth + 1

    def test_undo_restores_scale_and_pivot_together(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        """A pivot-anchored scale rewrites the offset, so undo has to restore both."""
        (a,) = make_boxes(window, qapp, 1)
        node = window.scene[a]
        node.pivot_offset = set_pivot_world(
            node,
            Transform(
                translation=node.transform.translation + np.array([50.0, 0.0, 0.0])
            ),
        )
        window.on_selection_set([a])
        transform_before = node.transform.matrix().copy()
        offset_before = node.pivot_offset.matrix().copy()

        self._scale(window.viewport, 4.0)
        qapp.processEvents()
        window.undo()
        qapp.processEvents()

        np.testing.assert_allclose(node.transform.matrix(), transform_before, atol=1e-9)
        np.testing.assert_allclose(node.pivot_offset.matrix(), offset_before, atol=1e-9)

    @staticmethod
    def _scale(viewport, factor: float) -> None:  # type: ignore[no-untyped-def]
        """Drive a scale drag by the ratio the gizmo would have reported."""
        from xraysim.gui.viewport.gl_viewport import _NodeState

        viewport.gizmo_mode = "scale"
        frame = viewport.selection_gizmo_frame()
        viewport.gizmo.configure(frame, viewport.camera, viewport.width(), viewport.height())
        handle = next(h for h in viewport.gizmo.handles() if h.kind.name == "UNIFORM")
        assert viewport.gizmo.begin_drag(handle, (400.0, 300.0), frame)
        viewport._drag_start_frame = frame.copy()
        viewport._drag_start_states = {
            node.node_id: _NodeState(node.transform.copy(), node.pivot_offset.copy())
            for node in viewport.selected_nodes()
        }

        moved = frame.copy()
        moved.scale = np.asarray(frame.scale, dtype=float) * factor
        for node_id, (transform, offset) in viewport._solve_drag(moved).items():
            node = viewport.scene.get(node_id)
            node.transform, node.pivot_offset = transform, offset
        viewport._finish_gizmo_drag()


class TestResetXform:
    """Section 7.8, through the Hierarchy panel."""

    def test_it_bakes_rotation_and_scale_without_moving_anything(
        self, window, qapp
    ) -> None:  # type: ignore[no-untyped-def]
        (a,) = make_boxes(window, qapp, 1)
        node = window.scene[a]
        node.transform.rotation = quat_from_euler_xyz(0.5, -0.3, 1.1)
        node.transform.scale = np.array([2.0, 0.5, 1.5])
        before = node.transform.transform_point(node.vertices.astype(np.float64))
        window.on_selection_set([a])

        window.hierarchy_panel.reset_xform()
        qapp.processEvents()

        np.testing.assert_allclose(node.transform.scale, np.ones(3), atol=1e-9)
        np.testing.assert_allclose(node.pivot_offset.matrix(), np.eye(4), atol=1e-9)
        np.testing.assert_allclose(
            node.transform.transform_point(node.vertices.astype(np.float64)),
            before,
            atol=1e-3,
        )

    def test_the_pivot_becomes_the_object_frame(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        (a,) = make_boxes(window, qapp, 1)
        node = window.scene[a]
        node.pivot_offset = set_pivot_world(
            node, Transform(translation=np.array([70.0, 20.0, -5.0]))
        )
        window.on_selection_set([a])

        window.hierarchy_panel.reset_xform()
        qapp.processEvents()

        np.testing.assert_allclose(
            node.transform.translation, [70.0, 20.0, -5.0], atol=1e-9
        )
        np.testing.assert_allclose(
            pivot_world(node).translation, [70.0, 20.0, -5.0], atol=1e-9
        )

    def test_it_covers_the_whole_selection_in_one_undo_entry(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        for node_id in (a, b, c):
            window.scene[node_id].transform.scale = np.array([2.0, 2.0, 2.0])
        window.on_selection_set([a, b, c])
        depth = len(window.stack._undo)

        window.hierarchy_panel.reset_xform()
        qapp.processEvents()

        assert len(window.stack._undo) == depth + 1
        for node_id in (a, b, c):
            np.testing.assert_allclose(
                window.scene[node_id].transform.scale, np.ones(3), atol=1e-9
            )

    def test_undo_restores_the_geometry(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        (a,) = make_boxes(window, qapp, 1)
        node = window.scene[a]
        node.transform.scale = np.array([3.0, 3.0, 3.0])
        vertices_before = node.vertices.copy()
        transform_before = node.transform.matrix().copy()
        window.on_selection_set([a])

        window.hierarchy_panel.reset_xform()
        qapp.processEvents()
        window.undo()
        qapp.processEvents()

        np.testing.assert_array_equal(window.scene[a].vertices, vertices_before)
        np.testing.assert_allclose(
            window.scene[a].transform.matrix(), transform_before, atol=1e-12
        )

    def test_it_declines_on_a_non_mesh_selection(self, window, qapp, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        """A voxel grid cannot have a rotation baked in without resampling the data."""
        shown: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "information",
            lambda *args, **kwargs: shown.append(args[2]),
        )
        source = window.scene.source_node
        window.on_selection_set([source.node_id])
        depth = len(window.stack._undo)

        window.hierarchy_panel.reset_xform()
        qapp.processEvents()

        assert len(window.stack._undo) == depth
        assert shown and "mesh objects" in shown[0]


class TestMarqueeSelection:
    """Drag a rectangle, select what it touches."""

    def test_a_region_selects_everything_it_touches(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        ids = make_boxes(window, qapp)
        window.viewport.zoom_extents(all_objects=True)
        qapp.processEvents()
        everything = window.viewport.rect()
        found = window.viewport.nodes_in_rect(everything)
        for node_id in ids:
            assert node_id in found

    def test_an_empty_region_finds_nothing(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        make_boxes(window, qapp)
        window.viewport.zoom_extents(all_objects=True)
        qapp.processEvents()
        assert window.viewport.nodes_in_rect(QtCore.QRect(0, 0, 1, 1)) == []

    def test_a_hidden_object_is_not_caught(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, _c = make_boxes(window, qapp)
        window.scene[a].visible = False
        window.viewport.zoom_extents(all_objects=True)
        qapp.processEvents()
        found = window.viewport.nodes_in_rect(window.viewport.rect())
        assert a not in found and b in found

    def test_dragging_a_region_replaces_the_selection(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        ids = make_boxes(window, qapp)
        window.viewport.zoom_extents(all_objects=True)
        window.on_selection_set([])
        qapp.processEvents()

        self._drag_region(window.viewport)
        qapp.processEvents()

        for node_id in ids:
            assert node_id in window.viewport.selected_ids

    def test_ctrl_drag_adds_to_the_selection_without_double_toggling(
        self, window, qapp
    ) -> None:  # type: ignore[no-untyped-def]
        """The press-click under the cursor must not be counted, then un-counted."""
        a, b, _c = make_boxes(window, qapp)
        window.viewport.zoom_extents(all_objects=True)
        window.on_selection_set([a])
        qapp.processEvents()

        self._drag_region(window.viewport, QtCore.Qt.KeyboardModifier.ControlModifier, a)
        qapp.processEvents()

        assert a in window.viewport.selected_ids
        assert b in window.viewport.selected_ids

    def test_ctrl_alt_drag_removes_a_region(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        """Not Alt alone: that is orbit, and a drag cannot be both."""
        ids = make_boxes(window, qapp)
        window.viewport.zoom_extents(all_objects=True)
        window.select_all()
        qapp.processEvents()

        self._drag_region(
            window.viewport,
            QtCore.Qt.KeyboardModifier.ControlModifier
            | QtCore.Qt.KeyboardModifier.AltModifier,
        )
        qapp.processEvents()

        for node_id in ids:
            assert node_id not in window.viewport.selected_ids

    def test_alt_drag_orbits_rather_than_deselecting(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        before = np.array(window.viewport.camera.eye, dtype=float)

        self._drag_region(window.viewport, QtCore.Qt.KeyboardModifier.AltModifier)
        qapp.processEvents()

        assert set(window.viewport.selected_ids) == {a, b}
        assert not np.allclose(np.array(window.viewport.camera.eye, dtype=float), before)

    def test_a_click_without_movement_is_not_a_region_select(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, _c = make_boxes(window, qapp)
        window.viewport.zoom_extents(all_objects=True)
        qapp.processEvents()
        click(window.viewport, a)
        assert window.viewport.selected_ids == (a,)
        assert b not in window.viewport.selected_ids

    def test_escape_cancels_an_in_progress_region(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, _b, _c = make_boxes(window, qapp)
        window.on_selection_set([a])
        viewport = window.viewport
        viewport._pick_ids = lambda _pos: []  # type: ignore[method-assign]
        self._press(viewport, QtCore.QPointF(10.0, 10.0))
        self._move(viewport, QtCore.QPointF(600.0, 500.0))
        assert viewport._marquee_active

        viewport.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert not viewport._marquee_active
        assert viewport._marquee_origin is None
        # The selection the press cleared is not restored -- Escape abandons the region,
        # it does not rewind the click that started it.
        assert viewport.selected_ids == ()

    @staticmethod
    def _press(viewport, pos, modifiers=QtCore.Qt.KeyboardModifier.NoModifier) -> None:  # type: ignore[no-untyped-def]
        viewport.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress, pos, pos,
                QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton,
                modifiers,
            )
        )

    @staticmethod
    def _move(viewport, pos, modifiers=QtCore.Qt.KeyboardModifier.NoModifier) -> None:  # type: ignore[no-untyped-def]
        viewport.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove, pos, pos,
                QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton,
                modifiers,
            )
        )

    def _drag_region(
        self,
        viewport,
        modifiers=QtCore.Qt.KeyboardModifier.NoModifier,
        under_cursor: str = "",
    ) -> None:  # type: ignore[no-untyped-def]
        """Sweep a rectangle over the whole widget."""
        viewport._pick_ids = lambda _pos, _id=under_cursor: [_id] if _id else []  # type: ignore[method-assign]
        start = QtCore.QPointF(1.0, 1.0)
        end = QtCore.QPointF(float(viewport.width() - 1), float(viewport.height() - 1))
        self._press(viewport, start, modifiers)
        self._move(viewport, end, modifiers)
        viewport.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease, end, end,
                QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
                modifiers,
            )
        )


class TestToolsFollowTheSelection:
    """Every operation that says "selection" means all of it, in one undo entry."""

    def test_delete_removes_all_of_them_at_once(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, b, c])
        depth = len(window.stack._undo)

        window.delete_selected()
        qapp.processEvents()

        assert all(window.scene.get(i) is None for i in (a, b, c))
        assert len(window.stack._undo) == depth + 1
        window.undo()
        assert all(window.scene.get(i) is not None for i in (a, b, c))

    def test_delete_keeps_the_source_and_detector(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        """A mixed selection deletes what it can and says what it kept."""
        (a,) = make_boxes(window, qapp, 1)
        source = window.scene.source_node
        window.on_selection_set([a, source.node_id])
        window.delete_selected()
        qapp.processEvents()
        assert window.scene.get(a) is None
        assert window.scene.get(source.node_id) is not None
        assert "source/detector kept" in window.status_message.text()

    def test_clone_duplicates_all_of_them_at_once(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        depth = len(window.stack._undo)
        count = len(list(window.scene))

        window.clone_selected()
        qapp.processEvents()

        assert len(list(window.scene)) == count + 2
        assert len(window.stack._undo) == depth + 1
        # The clones are what is now selected, ready to be moved off the originals.
        assert len(window.viewport.selected_ids) == 2
        assert set(window.viewport.selected_ids).isdisjoint({a, b})

    def test_hide_hides_all_of_them_at_once(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        depth = len(window.stack._undo)
        window.set_selection_hidden(True)
        qapp.processEvents()
        assert not window.scene[a].visible and not window.scene[b].visible
        assert len(window.stack._undo) == depth + 1

    def test_a_material_drop_on_the_selection_assigns_to_all_of_it(
        self, window, qapp
    ) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        name = window.scene.materials.names[-1]
        depth = len(window.stack._undo)

        window.assign_material(a, name)
        qapp.processEvents()

        for node_id in (a, b):
            node = window.scene[node_id]
            assert isinstance(node, MeshNode)
            assert window.scene.materials[node.material_index].name == name
        assert len(window.stack._undo) == depth + 1

    def test_a_material_drop_outside_the_selection_hits_only_that_object(
        self, window, qapp
    ) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a])
        name = window.scene.materials.names[-1]
        before = window.scene[a].material_index

        window.assign_material(b, name)
        qapp.processEvents()

        assert window.scene[a].material_index == before
        assert window.scene.materials[window.scene[b].material_index].name == name

    def test_a_pivot_operation_applies_to_the_whole_selection(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, b, c])
        depth = len(window.stack._undo)

        window.hierarchy_panel.run_operation("world_origin")
        qapp.processEvents()

        assert len(window.stack._undo) == depth + 1
        for node_id in (a, b, c):
            np.testing.assert_allclose(
                pivot_world(window.scene[node_id]).translation, np.zeros(3), atol=1e-9
            )

    def test_the_align_dialog_receives_the_whole_selection(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b = make_boxes(window, qapp, 2)
        window.on_selection_set([a, b])
        window.show_align_dialog()
        qapp.processEvents()
        assert window.align_dialog is not None
        assert set(window.align_dialog.node_ids) == {a, b}
        window.align_dialog.reject()
        window.align_dialog.deleteLater()

    def test_zoom_extents_frames_all_of_them(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        a, b, c = make_boxes(window, qapp)
        window.on_selection_set([a, c])
        window.viewport.zoom_extents(all_objects=False)
        qapp.processEvents()
        centre = 0.5 * (
            window.scene[a].transform.translation + window.scene[c].transform.translation
        )
        np.testing.assert_allclose(
            np.asarray(window.viewport.camera.target, dtype=float), centre, atol=1.0
        )
        assert b  # the middle box is not selected and must not drag the frame off centre


class TestOrbitFocalPoint:
    """``viewport.camera.focal_point``: change what the camera orbits, not where it is.

    The camera derives its eye from ``target`` plus spherical coordinates, so assigning
    ``target`` alone keeps the old distance and angles and swings the eye somewhere else
    entirely. That is what made this setting look broken -- choosing a focal point threw
    the view away instead of re-pivoting it.
    """

    def test_retargeting_does_not_move_the_eye(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        camera = window.viewport.camera
        eye_before = np.array(camera.eye, dtype=float)
        camera.retarget(np.array([137.0, -42.0, 61.0]))
        np.testing.assert_allclose(np.array(camera.eye, dtype=float), eye_before, atol=1e-6)
        np.testing.assert_allclose(camera.target, [137.0, -42.0, 61.0], atol=1e-9)

    def test_the_selection_becomes_the_orbit_centre(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings

        a, b, _c = make_boxes(window, qapp)
        settings().set("viewport.camera.focal_point", "selection")
        window.on_selection_set([b])
        eye_before = np.array(window.viewport.camera.eye, dtype=float)

        window.viewport._orbit_focus(QtCore.QPointF(400.0, 300.0))

        centre = 0.5 * (
            np.asarray(window.scene[b].bounds_world()[0])
            + np.asarray(window.scene[b].bounds_world()[1])
        )
        np.testing.assert_allclose(window.viewport.camera.target, centre, atol=1e-6)
        np.testing.assert_allclose(
            np.array(window.viewport.camera.eye, dtype=float), eye_before, atol=1e-6
        )
        assert a  # the unselected box must not influence the centre

    def test_scene_center_policy_uses_the_whole_scene(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings

        make_boxes(window, qapp)
        settings().set("viewport.camera.focal_point", "scene_center")
        window.viewport._orbit_focus(QtCore.QPointF(400.0, 300.0))
        np.testing.assert_allclose(
            window.viewport.camera.target, window.scene.center(), atol=1e-6
        )

    def test_fixed_policy_leaves_the_target_alone(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings

        a, _b, _c = make_boxes(window, qapp)
        settings().set("viewport.camera.focal_point", "fixed")
        window.on_selection_set([a])
        before = np.array(window.viewport.camera.target, dtype=float)
        window.viewport._orbit_focus(QtCore.QPointF(400.0, 300.0))
        np.testing.assert_allclose(window.viewport.camera.target, before, atol=1e-12)

    def test_an_empty_selection_does_not_snap_to_the_origin(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings

        make_boxes(window, qapp)
        settings().set("viewport.camera.focal_point", "selection")
        window.on_selection_set([])
        before = np.array(window.viewport.camera.target, dtype=float)
        window.viewport._orbit_focus(QtCore.QPointF(400.0, 300.0))
        np.testing.assert_allclose(window.viewport.camera.target, before, atol=1e-12)

    def test_orbiting_after_a_retarget_keeps_the_new_centre(self, window, qapp) -> None:  # type: ignore[no-untyped-def]
        """The point of the setting: the view swings around the chosen point."""
        camera = window.viewport.camera
        centre = np.array([200.0, 0.0, 0.0])
        camera.retarget(centre)
        radius = float(np.linalg.norm(np.array(camera.eye, dtype=float) - centre))
        camera.orbit(120.0, 40.0)
        after = float(np.linalg.norm(np.array(camera.eye, dtype=float) - centre))
        assert after == pytest.approx(radius, rel=1e-9)
