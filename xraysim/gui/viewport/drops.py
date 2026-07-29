"""Material and file drops onto the viewport.

Split out of ``gl_viewport.py``; the behaviour is unchanged. The mixin is only
ever mixed into :class:`~xraysim.gui.viewport.gl_viewport.GLViewport` and uses
its attributes (``scene``, ``camera``, ``config``, ...).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PySide6 import QtCore, QtGui

from xraysim.core.nodes import MeshNode, VolumeNode
from xraysim.gui import MATERIAL_MIME_TYPE

__all__ = ["DropsMixin"]


class DropsMixin:
    """Accepting a drag, deciding where it lands, and reporting it as a signal."""

    @staticmethod
    def _dropped_files(mime: QtCore.QMimeData) -> list[str]:
        """Local file paths this application can open, from a drag's URL list."""
        from xraysim.core.import_policy import droppable_paths

        if not mime.hasUrls():
            return []
        local = [url.toLocalFile() for url in mime.urls() if url.isLocalFile()]
        return [str(p) for p in droppable_paths([p for p in local if p])]

    def drop_point(self, pos: QtCore.QPointF) -> NDArray[np.float64]:
        """Where an object dropped at ``pos`` should land (spec v2 section 6.6).

        ``cursor_on_surface`` uses :meth:`_pick_hits` -- the same ray query that decides
        what the cursor is hovering -- so the object seats on whatever is highlighted
        rather than on whatever a second, subtly different ray cast happened to find.
        """
        from xraysim.core.settings import settings

        # ``import.*`` is not part of the cached viewport snapshot, which covers
        # ``viewport.*`` only. A drop happens once, so a store lookup costs nothing here.
        policy = str(settings().get("import.drop_placement"))
        if policy == "world_origin":
            return np.zeros(3)
        if policy == "scene_center":
            return np.asarray(self.scene.center(), dtype=np.float64)
        if policy == "volume_origin":
            for node in self.scene:
                if isinstance(node, VolumeNode) and node.density.size:
                    lo, _hi = node.bounds_world()
                    return np.asarray(lo, dtype=np.float64)
            return np.zeros(3)

        aspect = self.width() / max(self.height(), 1)
        origin, direction = self.camera.ray_through_ndc(self._ndc(pos), aspect)
        if policy == "cursor_on_surface":
            hits = self._pick_hits(pos)
            if hits:
                return origin + direction * hits[0][0]
            # Nothing under the cursor: fall through to the grid rather than dropping the
            # object at the camera, which is what a zero distance would do.
        return self._grid_point(origin, direction)

    def _grid_point(
        self, origin: NDArray[np.float64], direction: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Where a ray crosses the active grid plane, or the orbit target if it never does."""
        axis = {"xy": 2, "xz": 1, "yz": 0}.get(str(self.config.grid.plane), 2)
        if abs(float(direction[axis])) < 1e-9:
            return np.asarray(self.camera.target, dtype=np.float64)
        distance = -float(origin[axis]) / float(direction[axis])
        if distance <= 0.0:
            # The plane is behind the camera; a negative distance would place the object
            # behind the viewer, which reads as "the drop did nothing".
            return np.asarray(self.camera.target, dtype=np.float64)
        return origin + direction * distance

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        """Accept material drags from the Material Editor, and file drops (section 6)."""
        if event.mimeData().hasFormat(MATERIAL_MIME_TYPE) or self._dropped_files(event.mimeData()):
            event.setDropAction(QtCore.Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        """Highlight the mesh the material would land on."""
        if not event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
            # A file drop lands wherever the placement policy says, so there is no target
            # to highlight; it is accepted anywhere inside the viewport.
            if self._dropped_files(event.mimeData()):
                event.setDropAction(QtCore.Qt.DropAction.CopyAction)
                event.accept()
            else:
                event.ignore()
            return
        node_id = self._pick_id(event.position())
        node = self.scene.get(node_id or "")
        # Volumes take their materials from an HU map, not from an assignment, so they
        # are not drop targets: silently reassigning one would be a lie.
        target = node_id if isinstance(node, MeshNode) else None
        if target != self._drop_target_id:
            self._drop_target_id = target
            self.update()
        if target is None:
            event.ignore()
        else:
            event.setDropAction(QtCore.Qt.DropAction.CopyAction)
            event.accept()

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:
        """Clear the drop highlight."""
        if self._drop_target_id is not None:
            self._drop_target_id = None
            self.update()
        event.accept()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        """Assign a dropped material, or import dropped files (sections 6, 10.4)."""
        target = self._drop_target_id
        self._drop_target_id = None
        self.update()

        files = self._dropped_files(event.mimeData())
        if files:
            # The widget owns no scene state: the main window turns this into commands,
            # in one undo group, exactly as it does for the Import Mesh action.
            self.filesDropped.emit(files, self.drop_point(event.position()))
            event.acceptProposedAction()
            return

        if target is None or not event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
            event.ignore()
            return
        name = bytes(event.mimeData().data(MATERIAL_MIME_TYPE).data()).decode("utf-8")
        self.materialDropped.emit(target, name)
        event.acceptProposedAction()
