"""Gizmo frames and the transform drag they drive.

Split out of ``gl_viewport.py``; the behaviour is unchanged. The mixin is only
ever mixed into :class:`~xraysim.gui.viewport.gl_viewport.GLViewport` and uses
its attributes (``scene``, ``gizmo``, ``pivot_mode``, ...).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui

from xraysim.core.nodes import Node
from xraysim.core.pivot import (
    PivotMode,
    apply_world_delta,
    pivot_world,
    rigid_part,
    scale_about_pivot,
    scale_frame,
    selection_frame,
    world_delta,
)

__all__ = ["GizmoDragMixin", "_NodeState"]


class _NodeState:
    """The two transforms the pivot algebra needs, without a live node.

    A drag is solved against the state at *press* time, not against whatever the previous
    move event happened to leave behind; accumulating deltas frame by frame drifts, and
    the drift shows up as an object that does not come back when the drag is cancelled.
    """

    __slots__ = ("pivot_offset", "transform")

    def __init__(self, transform: Any, pivot_offset: Any) -> None:
        self.transform = transform
        self.pivot_offset = pivot_offset


class GizmoDragMixin:
    """The gizmo's frame, and solving a drag against the state captured at press."""

    def gizmo_frame(self, node: Node) -> Any:
        """The frame the gizmo manipulates, given the current pivot mode.

        Move and rotate act on the **pivot frame**, which is the whole point of pivots:
        rotating about a pivot placed on the beam isocenter spins anatomy in place instead
        of sweeping it across the detector.

        Scale is a half-exception: it holds the pivot's *position* fixed but scales along
        the object's own axes. Scaling along a rotated pivot's axes is precisely the
        ``S . R`` ordering that produces shear, which no TRS decomposition can hold;
        section 7.2 requires that be decided rather than left ambiguous, and this is the
        decision. See :func:`~xraysim.core.pivot.scale_frame`.
        """
        if self.gizmo.mode.value == "scale":
            return scale_frame(node)
        if self.pivot_mode is PivotMode.AFFECT_OBJECT:
            return rigid_part(node.transform)
        return pivot_world(node)

    def selection_gizmo_frame(self) -> Any:
        """The frame the gizmo actually sits in, for one node or many.

        A multi-object selection gets one gizmo at the mean of the selected pivots,
        oriented by the active node. Moving or rotating it applies a single rigid motion
        of world space to every member, so the selection keeps its internal arrangement
        -- which is the behaviour that makes it useful for posing a rig of source,
        phantom and detector together.

        With one node this returns exactly what :meth:`gizmo_frame` returns, so the
        single-selection path is unchanged rather than merely equivalent.
        """
        nodes = self.selected_nodes()
        if not nodes:
            return None
        if len(nodes) == 1:
            return self.gizmo_frame(nodes[0])
        return selection_frame(nodes, self.gizmo_frame(nodes[-1]))

    def _apply_gizmo_drag(self, pos: QtCore.QPointF) -> None:
        """Solve and apply the in-progress drag, previewing it in the scene."""
        active = self.scene.get(self.selected_id or "")
        if active is None:
            return
        frame = self.gizmo.drag(
            self._pixel(pos),
            snap_mm=self.snap_step_mm if self.snap_enabled else None,
            snap_deg=self.angle_snap_deg if self.angle_snap_enabled else None,
        )
        if frame is None:
            return
        for node_id, (transform, offset) in self._solve_drag(frame).items():
            node = self.scene.get(node_id)
            if node is None:
                continue
            node.transform = transform
            node.pivot_offset = offset
        self.transformChanging.emit(active.node_id)
        self.update()

    def _solve_drag(self, frame: Any) -> dict[str, tuple[Any, Any]]:
        """The new ``(transform, pivot_offset)`` for every node the drag moves.

        The gizmo is handed whichever frame :meth:`selection_gizmo_frame` chose and hands
        back that frame moved; the difference is one rigid motion of world space, applied
        to each member. Solving against the state captured at *press* time rather than
        accumulating frame-to-frame deltas is what keeps a long drag from drifting.
        """
        states = self._drag_start_states
        if not states:
            return {}

        if self.gizmo.mode.value == "scale":
            return self._solve_scale_drag(frame)

        start = self._drag_start_frame
        if start is None:
            return {}
        delta = world_delta(start, frame)
        return {
            node_id: apply_world_delta(state, delta, self.pivot_mode)
            for node_id, state in states.items()
        }

    def _solve_scale_drag(self, frame: Any) -> dict[str, tuple[Any, Any]]:
        """Scale each selected object about its own pivot, by the ratio the gizmo reports.

        The ratio is read against the frame the gizmo *started* from, not against any
        node's own scale. Those are the same thing for a single selection and are not for
        a multi-object one, whose gizmo starts from a synthetic frame at the selection
        centre with unit scale -- taking the ratio from a node there would both mis-scale
        it and teleport it to the centre.

        Section 7.2 already forbids scaling along a rotated pivot's axes: that ordering
        produces unrepresentable shear. The same reasoning rules out scaling a selection
        about one common centre, which would shear any member rotated relative to the
        others. Each member scales about its own pivot instead, so the arrangement is
        preserved rather than silently distorted.
        """
        start = self._drag_start_frame
        if start is None:
            return {}
        base = np.asarray(start.scale, dtype=np.float64)
        ratio = np.asarray(frame.scale, dtype=np.float64) / np.where(
            np.abs(base) < 1e-12, 1.0, base
        )
        return {
            node_id: scale_about_pivot(state, ratio)
            for node_id, state in self._drag_start_states.items()
        }

    def _finish_gizmo_drag(self) -> None:
        """Hand the result to the command stack and restore the pre-drag state."""
        node = self.scene.get(self.selected_id or "")
        start = self.gizmo.cancel_drag()
        self.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
        if node is None or start is None:
            self._restore_drag_start()
            self._clear_drag_state()
            self.update()
            return

        # The widget never mutates the scene permanently: it captures the result, restores
        # the original state and hands the new one to the command stack.
        final: list[tuple[str, Any, Any]] = []
        for node_id in self._drag_start_states:
            moved = self.scene.get(node_id)
            if moved is not None:
                final.append((node_id, moved.transform.copy(), moved.pivot_offset.copy()))
        self._restore_drag_start()

        pivot_drag = self.gizmo.mode.value != "scale" and self.pivot_mode in (
            PivotMode.AFFECT_PIVOT,
            PivotMode.AFFECT_OBJECT,
        )
        if len(final) > 1:
            # One signal, one command group, one undo entry (section 0, rule 3).
            self.selectionDragFinished.emit(final)
        elif final:
            node_id, transform, offset = final[0]
            start = self._drag_start_states.get(node_id)
            # A scale about an off-origin pivot rewrites the offset too, so a plain
            # TransformCommand would drop half the result on undo.
            offset_changed = start is not None and not np.allclose(
                offset.matrix(), start.pivot_offset.matrix(), atol=1e-12
            )
            if self.pivot_mode is PivotMode.AFFECT_PIVOT and self.gizmo.mode.value != "scale":
                self.pivotDragFinished.emit(node_id, self._pivot_from(node_id, transform, offset))
            elif pivot_drag or offset_changed:
                self.objectDragFinished.emit(node_id, transform, offset)
            else:
                self.transformDragFinished.emit(node_id, transform)
        self._clear_drag_state()
        self.update()

    def _pivot_from(self, node_id: str, transform: Any, offset: Any) -> Any:
        """The world pivot frame implied by a ``(transform, offset)`` pair."""
        return pivot_world(_NodeState(transform, offset))

    def _restore_drag_start(self) -> None:
        """Put every node the drag touched back where it was before it started."""
        for node_id, state in self._drag_start_states.items():
            node = self.scene.get(node_id)
            if node is not None:
                node.transform = state.transform.copy()
                node.pivot_offset = state.pivot_offset.copy()

    def _cancel_gizmo_drag(self) -> None:
        """Right-click during a drag: put the objects back where they started."""
        node = self.scene.get(self.selected_id or "")
        start = self.gizmo.cancel_drag()
        if start is not None:
            self._restore_drag_start()
            if node is not None:
                self.transformChanging.emit(node.node_id)
        self._clear_drag_state()
        self.statusMessage.emit("Transform cancelled")
        self.update()

    def _clear_drag_state(self) -> None:
        """Forget the pre-drag snapshot."""
        self._drag_start_frame = None
        self._drag_start_states = {}
