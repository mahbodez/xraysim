"""Selection state, region hit-testing and CPU picking.

Split out of ``gl_viewport.py``; the behaviour is unchanged. The mixin is only
ever mixed into :class:`~xraysim.gui.viewport.gl_viewport.GLViewport` and uses
its attributes (``scene``, ``camera``, ``_selection``, ...).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PySide6 import QtCore

from xraysim.core.nodes import Node

__all__ = ["SelectionMixin"]


class SelectionMixin:
    """Everything that answers "what is selected" and "what is under the cursor"."""

    def zoom_extents(self, all_objects: bool = False) -> None:
        """Z / Ctrl+Shift+Z -- frames the whole selection, however many objects it holds."""
        nodes = [] if all_objects else self.selected_nodes()
        if nodes:
            bounds = [n.bounds_world() for n in nodes]
            self.camera.zoom_extents(
                (
                    np.min([b[0] for b in bounds], axis=0),
                    np.max([b[1] for b in bounds], axis=0),
                )
            )
            self.update()
            return
        self.camera.zoom_extents(self.scene.bounds(renderable_only=False))
        self.update()

    def select_all(self) -> None:
        """Ctrl+A."""
        if self.lock_selection:
            return
        self.set_selection([n.node_id for n in self.scene if n.visible])
        self.statusMessage.emit(f"Selected {len(self._selection)} objects")

    def invert_selection(self) -> None:
        """Ctrl+I."""
        if self.lock_selection:
            return
        self.set_selection(
            [n.node_id for n in self.scene if n.visible and not self.is_selected(n.node_id)]
        )

    def nodes_in_rect(self, rect: QtCore.QRect) -> list[str]:
        """Every visible node whose projected bounds touch ``rect``, in widget pixels.

        Crossing semantics -- touching counts -- rather than full containment: the objects
        a radiographic scene most often needs selected together are a source and detector
        that stick out well past any comfortable drag, and a window-mode marquee would
        refuse all of them.

        The test is against the projected world AABB, so it is conservative: a diagonal
        thin object can be caught by a rectangle its geometry misses. That is the right
        error to make for a selection tool, and the exact per-pixel answer is already
        available through clicking, which reads the object-ID buffer.
        """
        aspect = self.width() / max(self.height(), 1)
        vp = self.camera.view_projection(aspect)
        found: list[str] = []
        for node in self.scene:
            if not node.visible:
                continue
            box = self._project_bounds(node, vp)
            if box is not None and rect.intersects(box):
                found.append(node.node_id)
        return found

    def _project_bounds(self, node: Node, vp: NDArray[np.float64]) -> QtCore.QRect | None:
        """The node's world AABB projected to a widget-pixel rectangle, or ``None``."""
        lo, hi = node.bounds_world()
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        clip = np.hstack([corners, np.ones((8, 1))]) @ np.asarray(vp, dtype=np.float64).T
        w = clip[:, 3]
        # Corners behind the eye project to nonsense. Dropping them is approximate for an
        # object straddling the near plane, which is a case a drag-select cannot be
        # precise about anyway.
        visible = w > 1e-9
        if not visible.any():
            return None
        ndc = clip[visible, :2] / w[visible, None]
        px = (ndc[:, 0] + 1.0) * 0.5 * self.width()
        py = (1.0 - ndc[:, 1]) * 0.5 * self.height()
        return QtCore.QRect(
            QtCore.QPoint(int(np.floor(px.min())), int(np.floor(py.min()))),
            QtCore.QPoint(int(np.ceil(px.max())), int(np.ceil(py.max()))),
        )

    @property
    def selected_id(self) -> str | None:
        """The active node -- the last one added to the selection, or ``None``.

        Kept as the primary accessor because almost everything that acts on "the
        selection" acts on one object: the Modify panel, the rename box, the material
        swatch. Assigning to it replaces the whole selection, which is what a caller
        writing ``viewport.selected_id = x`` means.
        """
        return self._selection[-1] if self._selection else None

    @selected_id.setter
    def selected_id(self, node_id: str | None) -> None:
        self._selection = [node_id] if node_id else []

    @property
    def selected_ids(self) -> tuple[str, ...]:
        """The whole selection, in the order it was built, active member last."""
        return tuple(self._selection)

    def selected_nodes(self) -> list[Node]:
        """The selected nodes that still exist, in selection order."""
        return [n for n in (self.scene.get(i) for i in self._selection) if n is not None]

    def is_selected(self, node_id: str) -> bool:
        """True when ``node_id`` is part of the current selection."""
        return node_id in self._selection

    def set_selection(self, node_ids: list[str] | tuple[str, ...]) -> None:
        """Replace the selection wholesale, from the Scene Explorer or a script."""
        wanted = [i for i in dict.fromkeys(node_ids) if self.scene.get(i) is not None]
        if wanted == self._selection:
            return
        self._selection = wanted
        self._emit_selection()

    def _select(self, node_id: str | None, mode: str = "replace") -> None:
        """Apply a pick to the selection.

        ``mode`` follows the 3ds Max bindings of section 2.5: plain click replaces,
        Ctrl toggles, Alt removes. Toggling rather than merely adding on Ctrl matters --
        it is the only way to correct a mis-click without starting the selection again.
        """
        before = list(self._selection)
        if node_id is None:
            # Clicking empty space with a modifier held is a miss, not "deselect all":
            # the user was reaching for an object and the ray went past it.
            if mode == "replace":
                self._selection = []
        elif mode == "add":
            self._selection = [i for i in self._selection if i != node_id] + [node_id]
        elif mode == "remove":
            self._selection = [i for i in self._selection if i != node_id]
        elif mode == "toggle":
            if node_id in self._selection:
                self._selection = [i for i in self._selection if i != node_id]
            else:
                self._selection = [*self._selection, node_id]
        else:
            self._selection = [node_id]

        self.gizmo.hover = None
        if self._selection == before:
            self.update()
            return
        self._emit_selection()

    def _emit_selection(self) -> None:
        """Announce a selection change once, to both audiences."""
        self.selectionSetChanged.emit(list(self._selection))
        self.selectionChanged.emit(self.selected_id or "")
        self.update()

    @staticmethod
    def _selection_mode(alt: bool, ctrl: bool) -> str:
        """Modifier state to a selection mode (section 2.5)."""
        if alt:
            return "remove"
        if ctrl:
            return "toggle"
        return "replace"

    def _pick_hits(self, pos: QtCore.QPointF) -> list[tuple[float, str]]:
        """``(ray distance, node id)`` for every node under the cursor, nearest first.

        A CPU ray-AABB test against world bounds: fast, dependency-free and precise
        enough for selection in a preview. The exact per-pixel answer is available from
        the object-ID buffer, which is what hover highlighting reads.

        The distance is kept, not just the id, because drop placement needs a *point* on
        the thing under the cursor (section 6.6) and that has to be the same query --
        picking one object and seating the drop on another is the kind of disagreement
        two independent ray casts produce.
        """
        aspect = self.width() / max(self.height(), 1)
        origin, direction = self.camera.ray_through_ndc(self._ndc(pos), aspect)

        hits: list[tuple[float, str]] = []
        for node in self.scene:
            if not node.visible:
                continue
            lo, hi = node.bounds_world()
            with np.errstate(divide="ignore", invalid="ignore"):
                t0 = (lo - origin) / direction
                t1 = (hi - origin) / direction
            t_lo = np.nanmax(np.minimum(t0, t1))
            t_hi = np.nanmin(np.maximum(t0, t1))
            if t_hi >= max(t_lo, 0.0):
                hits.append((float(max(t_lo, 0.0)), node.node_id))
        hits.sort(key=lambda item: item[0])
        return hits

    def _pick_ids(self, pos: QtCore.QPointF) -> list[str]:
        """All nodes under the cursor, ordered nearest -> farthest."""
        return [node_id for _, node_id in self._pick_hits(pos)]

    def _pick_next_id(self, pos: QtCore.QPointF) -> str | None:
        """Cycle selection through all ray hits on repeated clicks.

        A single click picks the nearest hit. Repeated clicks at (roughly) the same pixel
        walk farther along that same mouse ray, wrapping back to the nearest hit.
        """
        hits = tuple(self._pick_ids(pos))
        if not hits:
            self._pick_cycle_ids = ()
            self._pick_cycle_index = -1
            self._pick_cycle_pos = None
            return None
        same_pos = (
            self._pick_cycle_pos is not None
            and (pos - self._pick_cycle_pos).manhattanLength() <= 3.0
        )
        if same_pos and hits == self._pick_cycle_ids and self.shading is self._pick_cycle_shading:
            self._pick_cycle_index = (self._pick_cycle_index + 1) % len(hits)
        else:
            self._pick_cycle_ids = hits
            self._pick_cycle_index = 0
            self._pick_cycle_pos = QtCore.QPointF(pos)
            self._pick_cycle_shading = self.shading
        return hits[self._pick_cycle_index]

    def _pick_id(self, pos: QtCore.QPointF) -> str | None:
        """The nearest node under the cursor, or ``None``."""
        hits = self._pick_ids(pos)
        return hits[0] if hits else None
