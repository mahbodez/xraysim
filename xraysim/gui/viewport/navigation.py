"""Mouse, wheel and keyboard input: navigation, marquee and the shortcut table.

Split out of ``gl_viewport.py``; the behaviour is unchanged. The mixin is only
ever mixed into :class:`~xraysim.gui.viewport.gl_viewport.GLViewport` and uses
its attributes (``camera``, ``gizmo``, ``scene``, ...).
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui

from xraysim.core.pivot import PivotMode
from xraysim.gui.viewport.gizmo_drag import _NodeState

__all__ = ["CLICK_SLOP_PX", "NavigationMixin"]


CLICK_SLOP_PX = 4.0
"""How far the cursor may travel and still count as a click rather than a drag.

Alt + LMB is both "orbit" (the alias for Alt + MMB, kept because plenty of laptops and
pens have no usable middle button) and "remove from selection" (the 3ds Max binding). The
two coexist because a *click* and a *drag* are different gestures: below this threshold
the press was a click and the few pixels of orbit it caused are imperceptible.
"""


class NavigationMixin:
    """Navigation, selection gestures and the section 10.3 shortcut table."""

    def _ndc(self, pos: QtCore.QPointF) -> tuple[float, float]:
        """Convert widget coordinates to normalised device coordinates."""
        return (
            2.0 * pos.x() / max(self.width(), 1) - 1.0,
            1.0 - 2.0 * pos.y() / max(self.height(), 1),
        )

    def _pixel(self, pos: QtCore.QPointF) -> tuple[float, float]:
        """Widget coordinates as a plain pixel pair, for the gizmo."""
        return (pos.x(), pos.y())

    @staticmethod
    def _navigation_action(button: QtCore.Qt.MouseButton, alt: bool, ctrl: bool) -> str | None:
        """Map a press to a navigation action, or ``None`` for a scene interaction.

        Resolved once on press and remembered for the whole drag: deriving it afresh on
        every move event means letting go of Alt halfway through an orbit silently turns
        it into a pan.

        Ctrl + Alt + LMB is *not* a navigation gesture. It used to be a second binding for
        zoom, which the wheel and Ctrl + Alt + MMB both already cover; it is now the
        region-deselect drag. Alt + LMB stays orbit because that alias exists for hardware
        with no usable middle button, so a region deselect could not have it.
        """
        if button is QtCore.Qt.MouseButton.MiddleButton:
            if alt and ctrl:
                return "zoom"
            return "orbit" if alt else "pan"
        if button is QtCore.Qt.MouseButton.LeftButton and alt and not ctrl:
            return "orbit"
        return None

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Begin navigation, selection or a gizmo drag."""
        self._last_pos = event.position()
        mods = event.modifiers()
        alt = bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)
        ctrl = bool(mods & QtCore.Qt.KeyboardModifier.ControlModifier)

        if event.button() == QtCore.Qt.MouseButton.RightButton and self.gizmo.dragging:
            self._cancel_gizmo_drag()
            return

        navigation = self._navigation_action(event.button(), alt, ctrl)
        if navigation is not None:
            if navigation == "orbit":
                self._orbit_focus(event.position())
            self._navigation = navigation
            self._navigation_origin = QtCore.QPointF(event.position())
            # Alt + LMB is orbit *and* "remove from selection". Which one it was is not
            # known until the button comes back up, so the click intent is remembered and
            # resolved on release against CLICK_SLOP_PX.
            self._navigation_click = (
                self._selection_mode(alt, ctrl)
                if event.button() is QtCore.Qt.MouseButton.LeftButton and alt and not ctrl
                else None
            )
            return

        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            node = self.scene.get(self.selected_id or "")
            frame = self.selection_gizmo_frame()
            if node is not None and frame is not None and self.gizmo.visible:
                handle = self.gizmo.pick(self._pixel(event.position()))
                if handle is not None and self.gizmo.begin_drag(
                    handle, self._pixel(event.position()), frame
                ):
                    # Both halves of every selected node's state are remembered: a
                    # pivot-mode drag rewrites the offset rather than the transform, and
                    # cancelling has to restore whichever one moved.
                    self._drag_start_frame = frame.copy()
                    self._drag_start_states = {
                        n.node_id: _NodeState(n.transform.copy(), n.pivot_offset.copy())
                        for n in self.selected_nodes()
                    }
                    count = len(self._drag_start_states)
                    self.statusMessage.emit(
                        f"{self.gizmo_mode.capitalize()} {handle.label}"
                        + (f" [{count} objects]" if count > 1 else "")
                        + (
                            f" [{self.pivot_mode.label}]"
                            if self.pivot_mode is not PivotMode.NORMAL
                            else ""
                        )
                    )
                    self.update()
                    return
            if not self.lock_selection:
                mode = self._selection_mode(alt, ctrl)
                self._marquee_origin = QtCore.QPointF(event.position())
                self._marquee_mode = mode
                self._marquee_before = list(self._selection)
                # Cycling through overlapping hits is a repeated-click gesture and would
                # fight with "add the next object I click"; only a plain click cycles.
                picked = (
                    self._pick_next_id(event.position())
                    if mode == "replace"
                    else self._pick_id(event.position())
                )
                self._select(picked, mode)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Navigation, gizmo dragging and hover feedback (section 10.3)."""
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos

        if self._navigation is not None:
            camera = self.config.camera
            if self._navigation == "zoom":
                self.camera.dolly(dy * 4.0 * float(camera.zoom_sensitivity))
            elif self._navigation == "orbit":
                self.camera.orbit(
                    -dx if camera.invert_orbit_x else dx,
                    -dy if camera.invert_orbit_y else dy,
                    speed=0.006 * float(camera.orbit_sensitivity),
                )
            else:
                pan = float(camera.pan_sensitivity)
                self.camera.pan(dx * pan, dy * pan, self.height())
            self.cameraChanged.emit()
            self.update()
            return

        if self.gizmo.dragging:
            self._apply_gizmo_drag(pos)
            return

        if self._marquee_origin is not None and (
            event.buttons() & QtCore.Qt.MouseButton.LeftButton
        ):
            self._update_marquee(pos)
            return

        idle = event.buttons() == QtCore.Qt.MouseButton.NoButton
        hoverable = idle and self.gizmo.visible and bool(self.selected_id)
        if hoverable and self.gizmo.update_hover(self._pixel(pos)):
            self.setCursor(
                QtGui.QCursor(
                    QtCore.Qt.CursorShape.OpenHandCursor
                    if self.gizmo.hover is not None
                    else QtCore.Qt.CursorShape.ArrowCursor
                )
            )
            self.update()

        # Re-pick only when the cursor has actually moved, and at most once per frame:
        # paintGL consumes the request (section 2.2).
        if idle and abs(dx) + abs(dy) >= 2.0:
            self._hover_request = QtCore.QPointF(pos)
            self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Finish navigation, or commit a gizmo drag as one command (section 10.4)."""
        if self._navigation is not None:
            pending = self._navigation_click
            origin = self._navigation_origin
            self._navigation = None
            self._navigation_click = None
            self._navigation_origin = None
            travelled = (event.position() - origin).manhattanLength() if origin is not None else 0.0
            if pending is not None and travelled <= CLICK_SLOP_PX and not self.lock_selection:
                self._select(self._pick_id(event.position()), pending)
            return
        if self.gizmo.dragging:
            self._finish_gizmo_drag()
            return
        if self._marquee_origin is not None:
            self._finish_marquee()
            return
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------ marquee
    def _update_marquee(self, pos: QtCore.QPointF) -> None:
        """Show or resize the rubber band once the drag passes the click threshold."""
        origin = self._marquee_origin
        if origin is None:
            return
        if not self._marquee_active and (pos - origin).manhattanLength() <= CLICK_SLOP_PX:
            return
        self._marquee_active = True
        self._rubber_band.setGeometry(QtCore.QRectF(origin, pos).normalized().toRect())
        self._rubber_band.show()

    def _finish_marquee(self) -> None:
        """Apply the region selection, or fall through if it was only a click."""
        was_active = self._marquee_active
        rect = self._rubber_band.geometry()
        self._rubber_band.hide()
        self._marquee_origin = None
        self._marquee_active = False
        if not was_active or self.lock_selection:
            return

        hits = self.nodes_in_rect(rect)
        selection = list(self._marquee_before)
        if self._marquee_mode == "replace":
            selection = hits
        elif self._marquee_mode == "remove":
            selection = [i for i in selection if i not in set(hits)]
        else:  # toggle: a region add, since toggling a whole region is unpredictable
            selection = selection + [i for i in hits if i not in set(selection)]
        self.set_selection(selection)
        self.statusMessage.emit(
            f"Region select: {len(hits)} object(s)"
            if hits
            else "Region select: nothing in the region"
        )

    def cancel_marquee(self) -> None:
        """Abandon an in-progress region select (Escape)."""
        self._rubber_band.hide()
        self._marquee_origin = None
        self._marquee_active = False

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Cursor-centred zoom."""
        steps = (event.angleDelta().y() / 120.0) * float(self.config.camera.zoom_sensitivity)
        aspect = self.width() / max(self.height(), 1)
        self.camera.zoom_at_cursor(steps, self._ndc(event.position()), aspect)
        self.cameraChanged.emit()
        self.update()

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:
        """Right-click in the viewport: select what is under the cursor, then ask.

        The menu itself is built by the main window, which owns the command stack and
        the material table; the viewport only reports where and on what.
        """
        if self._navigation is not None or self.gizmo.dragging:
            event.ignore()
            return
        node_id = self._pick_id(QtCore.QPointF(event.pos()))
        # Right-clicking inside an existing multi-selection keeps it: the menu is about to
        # offer operations on "the selection", and silently shrinking it to one object
        # first is how a user ends up deleting only a third of what they meant to.
        if node_id and not self.is_selected(node_id) and not self.lock_selection:
            self._select(node_id)
        self.contextMenuRequested.emit(event.globalPos())
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """The section 10.3 shortcut table."""
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & QtCore.Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
        alt = bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)

        modes = {
            int(QtCore.Qt.Key.Key_Q): "select",
            int(QtCore.Qt.Key.Key_W): "move",
            int(QtCore.Qt.Key.Key_E): "rotate",
            int(QtCore.Qt.Key.Key_R): "scale",
        }
        if key in modes:
            self.gizmo.set_mode(modes[key])
            self.statusMessage.emit(f"Mode: {self.gizmo_mode}")
        elif key in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
            self.deleteRequested.emit()
            return
        elif key == QtCore.Qt.Key.Key_D and ctrl:
            self.cloneRequested.emit()
            return
        elif key == QtCore.Qt.Key.Key_F2:
            self.renameRequested.emit()
            return
        elif key == QtCore.Qt.Key.Key_H and alt:
            self.visibilityRequested.emit(False)
            return
        elif key == QtCore.Qt.Key.Key_H:
            self.visibilityRequested.emit(True)
            return
        elif key == QtCore.Qt.Key.Key_Escape:
            if self.gizmo.dragging:
                self._cancel_gizmo_drag()
            elif self._marquee_active:
                self.cancel_marquee()
            elif self.selected_id:
                self._select(None)
            return
        elif key == QtCore.Qt.Key.Key_X:
            self.gizmo.space = "local" if self.gizmo.space == "world" else "world"
            self.statusMessage.emit(f"Gizmo space: {self.gizmo.space}")
        elif key == QtCore.Qt.Key.Key_Z and ctrl and shift:
            self.zoom_extents(all_objects=True)
        elif key == QtCore.Qt.Key.Key_Z and not ctrl:
            self.zoom_extents(all_objects=self.selected_id is None)
        elif key == QtCore.Qt.Key.Key_Home:
            self.zoom_extents(all_objects=True)
        elif key == QtCore.Qt.Key.Key_G:
            self.show_grid = not self.show_grid
        elif key == QtCore.Qt.Key.Key_S:
            self.snap_enabled = not self.snap_enabled
            self.statusMessage.emit(f"Snap {'on' if self.snap_enabled else 'off'}")
        elif key == QtCore.Qt.Key.Key_A and ctrl:
            self.invert_selection() if shift else self.select_all()
            return
        elif key == QtCore.Qt.Key.Key_A:
            self.angle_snap_enabled = not self.angle_snap_enabled
            self.statusMessage.emit(f"Angle snap {'on' if self.angle_snap_enabled else 'off'}")
        elif key == QtCore.Qt.Key.Key_Space:
            self.lock_selection = not self.lock_selection
            self.statusMessage.emit(f"Selection {'locked' if self.lock_selection else 'unlocked'}")
        elif key == QtCore.Qt.Key.Key_F3:
            self.shading_mode = "shaded" if self.shading_mode == "wireframe" else "wireframe"
        elif key == QtCore.Qt.Key.Key_F4:
            self.edged_faces = not self.edged_faces
        elif key == QtCore.Qt.Key.Key_T:
            self.apply_standard_view("top")
            return
        elif key == QtCore.Qt.Key.Key_L:
            self.apply_standard_view("left")
            return
        elif key == QtCore.Qt.Key.Key_F:
            self.apply_standard_view("front")
            return
        elif key == QtCore.Qt.Key.Key_P:
            self.apply_standard_view("perspective")
            return
        elif key == QtCore.Qt.Key.Key_U:
            self.set_projection(True)
            return
        else:
            super().keyPressEvent(event)
            return
        self.cameraChanged.emit()
        self.update()
