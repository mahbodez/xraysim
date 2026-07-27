"""Scene Explorer dock (specification section 10.2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.commands import RemoveNodeCommand, SetMaterialCommand, SetVisibilityCommand
from xraysim.core.nodes import DetectorNode, MeshNode, SourceNode, VolumeNode
from xraysim.gui import MATERIAL_MIME_TYPE

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.commands import CommandStack
    from xraysim.core.scene import Scene

KIND_ICONS = {"mesh": "M", "volume": "V", "source": "S", "detector": "D"}


class _ObjectTree(QtWidgets.QTreeWidget):
    """Tree that accepts material drops and handles the object hotkeys."""

    materialDropped = QtCore.Signal(str, str)
    deleteRequested = QtCore.Signal()
    renameRequested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.DropOnly)
        self._drop_row: QtWidgets.QTreeWidgetItem | None = None

    def _target(self, pos: QtCore.QPoint) -> str | None:
        """Node id of the mesh row under ``pos``, if it can take a material."""
        item = self.itemAt(pos)
        if item is None:
            return None
        node_id = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        kind = item.data(1, QtCore.Qt.ItemDataRole.UserRole)
        return str(node_id) if kind == "mesh" else None

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        """Accept only the Material Editor's payload."""
        if event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        """Highlight the row the material would be assigned to."""
        if not event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
            event.ignore()
            return
        position = event.position().toPoint()
        target = self._target(position)
        self._highlight(self.itemAt(position) if target else None)
        if target is None:
            event.ignore()
        else:
            event.acceptProposedAction()

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:
        """Clear the drop highlight."""
        self._highlight(None)
        event.accept()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        """Assign the dropped material."""
        self._highlight(None)
        target = self._target(event.position().toPoint())
        if target is None or not event.mimeData().hasFormat(MATERIAL_MIME_TYPE):
            event.ignore()
            return
        name = bytes(event.mimeData().data(MATERIAL_MIME_TYPE).data()).decode("utf-8")
        self.materialDropped.emit(target, name)
        event.acceptProposedAction()

    def _highlight(self, item: QtWidgets.QTreeWidgetItem | None) -> None:
        """Show which row is under the drag."""
        if item is self._drop_row:
            return
        if self._drop_row is not None:
            self._drop_row.setBackground(0, QtGui.QBrush())
        if item is not None:
            item.setBackground(0, QtGui.QBrush(QtGui.QColor("#2f5d3a")))
        self._drop_row = item

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Delete and rename, so the tree behaves like the viewport."""
        if event.key() in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
            self.deleteRequested.emit()
            return
        if event.key() == QtCore.Qt.Key.Key_F2:
            self.renameRequested.emit()
            return
        super().keyPressEvent(event)


class SceneExplorer(QtWidgets.QWidget):
    """Tree of scene objects with visibility toggles and selection."""

    selectionChanged = QtCore.Signal(str)
    selectionSetChanged = QtCore.Signal(object)
    """The whole selection as a ``list[str]``, mirroring the viewport (section 2.5)."""

    sceneEdited = QtCore.Signal()
    materialDropped = QtCore.Signal(str, str)
    deleteRequested = QtCore.Signal()
    renameRequested = QtCore.Signal()

    def __init__(
        self, scene: Scene, stack: CommandStack, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.scene = scene
        self.stack = stack
        self._updating = False
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("Filter objects...")
        self.filter.textChanged.connect(self.refresh)
        layout.addWidget(self.filter)

        self.tree = _ObjectTree()
        self.tree.setHeaderLabels(["Object", "Type", "Priority", "Material"])
        self.tree.setColumnWidth(0, 170)
        self.tree.setColumnWidth(1, 60)
        self.tree.setColumnWidth(2, 55)
        self.tree.setAlternatingRowColors(True)
        self.tree.setRootIsDecorated(False)
        # Ctrl-click and Shift-click here mean what they mean in every other tree, and
        # what Ctrl-click means in the viewport (section 2.5).
        self.tree.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.tree.itemSelectionChanged.connect(self._on_selection)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        self.tree.materialDropped.connect(self.materialDropped)
        self.tree.deleteRequested.connect(self.deleteRequested)
        self.tree.renameRequested.connect(self.renameRequested)
        layout.addWidget(self.tree, 1)
        self.tree.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )
        self.tree.header().setStretchLastSection(True)

        self.summary = QtWidgets.QLabel()
        from xraysim.gui.theme import set_label_role

        set_label_role(self.summary, "muted")
        layout.addWidget(self.summary)

        self.refresh()

    def refresh(self) -> None:
        """Rebuild the tree from the scene."""
        self._updating = True
        try:
            needle = self.filter.text().strip().lower()
            selected = set(self.selected_node_ids())
            self.tree.clear()
            counts = {"mesh": 0, "volume": 0, "source": 0, "detector": 0}
            for node in self.scene:
                kind = node.kind.value
                counts[kind] = counts.get(kind, 0) + 1
                if needle and needle not in node.name.lower():
                    continue

                material = ""
                if isinstance(node, MeshNode):
                    material = self.scene.materials[node.material_index].name
                elif isinstance(node, VolumeNode):
                    material = f"HU map: {node.hu_map_name}"

                item = QtWidgets.QTreeWidgetItem(
                    [node.name, KIND_ICONS.get(kind, "?"), str(node.priority), material]
                )
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, node.node_id)
                item.setData(1, QtCore.Qt.ItemDataRole.UserRole, kind)
                item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    0,
                    QtCore.Qt.CheckState.Checked
                    if node.visible
                    else QtCore.Qt.CheckState.Unchecked,
                )
                if isinstance(node, MeshNode) and node.health is not None:
                    severity = getattr(node.health, "severity", "ok")
                    if severity in ("error", "warning"):
                        from xraysim.gui.theme import current_colors

                        colors = current_colors()
                        item.setForeground(
                            0, QtGui.QBrush(QtGui.QColor(colors[severity]))
                        )
                        item.setToolTip(0, node.health.summary())
                item.setSelected(node.node_id in selected)
                self.tree.addTopLevelItem(item)

            self.summary.setText(
                f"{counts['mesh']} mesh, {counts['volume']} volume, "
                f"{counts['source']} source, {counts['detector']} detector"
            )
        finally:
            self._updating = False

    def select(self, node_id: str) -> None:
        """Programmatically select a single node (from a viewport pick)."""
        self.select_many([node_id] if node_id else [])

    def select_many(self, node_ids: list[str] | tuple[str, ...]) -> None:
        """Mirror a selection set from the viewport, without echoing it back."""
        wanted = set(node_ids)
        last = node_ids[-1] if node_ids else None
        self._updating = True
        try:
            for i in range(self.tree.topLevelItemCount()):
                item = self.tree.topLevelItem(i)
                if item is None:
                    continue
                node_id = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
                item.setSelected(node_id in wanted)
                if node_id == last:
                    self.tree.scrollToItem(item)
        finally:
            self._updating = False

    def selected_node_id(self) -> str | None:
        """The active selected node id, if any -- the row the keyboard focus is on."""
        ids = self.selected_node_ids()
        if not ids:
            return None
        current = self.tree.currentItem()
        if current is not None and current.isSelected():
            return str(current.data(0, QtCore.Qt.ItemDataRole.UserRole))
        return ids[-1]

    def selected_node_ids(self) -> list[str]:
        """Every selected node id, in tree order."""
        return [
            str(item.data(0, QtCore.Qt.ItemDataRole.UserRole))
            for item in self.tree.selectedItems()
        ]

    def _on_selection(self) -> None:
        """Forward tree selection to the rest of the UI."""
        if self._updating:
            return
        node_ids = self.selected_node_ids()
        active = self.selected_node_id()
        # The rest of the UI takes the active node from the end of the list, so the row
        # the user actually landed on has to be there rather than wherever Qt put it.
        if active is not None:
            node_ids = [i for i in node_ids if i != active] + [active]
        self.selectionSetChanged.emit(node_ids)
        if active:
            self.selectionChanged.emit(active)

    def _on_item_changed(self, item: QtWidgets.QTreeWidgetItem, column: int) -> None:
        """Visibility checkbox -- routed through the command stack (section 10.4)."""
        if self._updating or column != 0:
            return
        node_id = str(item.data(0, QtCore.Qt.ItemDataRole.UserRole))
        visible = item.checkState(0) == QtCore.Qt.CheckState.Checked
        node = self.scene.get(node_id)
        if node is not None and node.visible != visible:
            self.stack.execute(SetVisibilityCommand(node_id, visible))
            self.sceneEdited.emit()

    def isolate(self, node_id: str) -> None:
        """Hide everything except one object, the source and the detector."""
        self.stack.begin_group("Isolate")
        for other in self.scene:
            want = other.node_id == node_id or isinstance(other, (SourceNode, DetectorNode))
            if other.visible != want:
                self.stack.execute(SetVisibilityCommand(other.node_id, want))
        self.stack.end_group()
        self.sceneEdited.emit()

    def show_all(self) -> None:
        """Unhide every object."""
        self.stack.begin_group("Show All")
        for other in self.scene:
            if not other.visible:
                self.stack.execute(SetVisibilityCommand(other.node_id, True))
        self.stack.end_group()
        self.sceneEdited.emit()

    def assign_material(self, node_id: str, name: str) -> None:
        """Assign a material by name -- the drop handler for both drag targets."""
        node = self.scene.get(node_id)
        if not isinstance(node, MeshNode):
            return
        self.stack.execute(SetMaterialCommand(node_id, name))
        self.sceneEdited.emit()

    def _context_menu(self, pos: QtCore.QPoint) -> None:
        """Right-click actions."""
        item = self.tree.itemAt(pos)
        if item is None:
            return
        node_id = str(item.data(0, QtCore.Qt.ItemDataRole.UserRole))
        node = self.scene.get(node_id)
        if node is None:
            return

        menu = QtWidgets.QMenu(self)
        rename = menu.addAction("Rename\tF2")
        delete = menu.addAction("Delete\tDel")
        menu.addSeparator()
        isolate = menu.addAction("Isolate")
        show_all = menu.addAction("Show All")
        health = node.health if isinstance(node, MeshNode) else None
        health_action = None
        if health is not None:
            menu.addSeparator()
            health_action = menu.addAction("Mesh health details...")

        chosen = menu.exec(self.tree.mapToGlobal(pos))
        if chosen is None:
            return
        if chosen == rename:
            self.renameRequested.emit()
            return
        if chosen == delete:
            if isinstance(node, (SourceNode, DetectorNode)):
                QtWidgets.QMessageBox.information(
                    self, "Cannot delete",
                    "The source and detector define the projection geometry and cannot "
                    "be deleted. Edit them in the Modify panel instead.",
                )
                return
            self.stack.execute(RemoveNodeCommand(node_id))
            self.sceneEdited.emit()
        elif chosen == isolate:
            self.isolate(node_id)
        elif chosen == show_all:
            self.show_all()
        elif health is not None and chosen == health_action:
            QtWidgets.QMessageBox.information(
                self, f"Mesh health: {node.name}",
                health.summary() + "\n\n" + "\n".join(health.notes or ["no issues reported"]),
            )
        self.refresh()
