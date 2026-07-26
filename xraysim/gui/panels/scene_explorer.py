"""Scene Explorer dock (specification section 10.2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.commands import RemoveNodeCommand, SetVisibilityCommand
from xraysim.core.nodes import DetectorNode, MeshNode, SourceNode, VolumeNode

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.commands import CommandStack
    from xraysim.core.scene import Scene

KIND_ICONS = {"mesh": "M", "volume": "V", "source": "S", "detector": "D"}


class SceneExplorer(QtWidgets.QWidget):
    """Tree of scene objects with visibility toggles and selection."""

    selectionChanged = QtCore.Signal(str)

    def __init__(
        self, scene: Scene, stack: CommandStack, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.scene = scene
        self.stack = stack
        self._updating = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("Filter objects...")
        self.filter.textChanged.connect(self.refresh)
        layout.addWidget(self.filter)

        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Object", "Type", "Priority", "Material"])
        self.tree.setColumnWidth(0, 170)
        self.tree.setColumnWidth(1, 60)
        self.tree.setColumnWidth(2, 55)
        self.tree.setAlternatingRowColors(True)
        self.tree.setRootIsDecorated(False)
        self.tree.itemSelectionChanged.connect(self._on_selection)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        layout.addWidget(self.tree)

        self.summary = QtWidgets.QLabel()
        self.summary.setStyleSheet("color: #9a9a9a;")
        layout.addWidget(self.summary)

        self.refresh()

    def refresh(self) -> None:
        """Rebuild the tree from the scene."""
        self._updating = True
        try:
            needle = self.filter.text().strip().lower()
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
                item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    0,
                    QtCore.Qt.CheckState.Checked
                    if node.visible
                    else QtCore.Qt.CheckState.Unchecked,
                )
                if isinstance(node, MeshNode) and node.health is not None:
                    severity = getattr(node.health, "severity", "ok")
                    if severity == "error":
                        item.setForeground(0, QtGui.QBrush(QtGui.QColor("#d95c4a")))
                        item.setToolTip(0, node.health.summary())
                    elif severity == "warning":
                        item.setForeground(0, QtGui.QBrush(QtGui.QColor("#d9a441")))
                        item.setToolTip(0, node.health.summary())
                self.tree.addTopLevelItem(item)

            self.summary.setText(
                f"{counts['mesh']} mesh, {counts['volume']} volume, "
                f"{counts['source']} source, {counts['detector']} detector"
            )
        finally:
            self._updating = False

    def select(self, node_id: str) -> None:
        """Programmatically select a node (from a viewport pick)."""
        self._updating = True
        try:
            for i in range(self.tree.topLevelItemCount()):
                item = self.tree.topLevelItem(i)
                match = item.data(0, QtCore.Qt.ItemDataRole.UserRole) == node_id
                item.setSelected(match)
                if match:
                    self.tree.scrollToItem(item)
        finally:
            self._updating = False

    def selected_node_id(self) -> str | None:
        """Currently selected node id, if any."""
        items = self.tree.selectedItems()
        if not items:
            return None
        return str(items[0].data(0, QtCore.Qt.ItemDataRole.UserRole))

    def _on_selection(self) -> None:
        """Forward tree selection to the rest of the UI."""
        if self._updating:
            return
        node_id = self.selected_node_id()
        if node_id:
            self.selectionChanged.emit(node_id)

    def _on_item_changed(self, item: QtWidgets.QTreeWidgetItem, column: int) -> None:
        """Visibility checkbox -- routed through the command stack (section 10.4)."""
        if self._updating or column != 0:
            return
        node_id = str(item.data(0, QtCore.Qt.ItemDataRole.UserRole))
        visible = item.checkState(0) == QtCore.Qt.CheckState.Checked
        node = self.scene.get(node_id)
        if node is not None and node.visible != visible:
            self.stack.execute(SetVisibilityCommand(node_id, visible))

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
        delete = menu.addAction("Delete")
        isolate = menu.addAction("Isolate")
        show_all = menu.addAction("Show All")
        health_action = None
        if isinstance(node, MeshNode) and node.health is not None:
            menu.addSeparator()
            health_action = menu.addAction("Mesh health details...")

        chosen = menu.exec(self.tree.mapToGlobal(pos))
        if chosen == delete:
            if isinstance(node, (SourceNode, DetectorNode)):
                QtWidgets.QMessageBox.information(
                    self, "Cannot delete",
                    "The source and detector define the projection geometry and cannot "
                    "be deleted. Edit them in the Modify panel instead.",
                )
                return
            self.stack.execute(RemoveNodeCommand(node_id))
        elif chosen == isolate:
            self.stack.begin_group("Isolate")
            for other in self.scene:
                want = other.node_id == node_id or isinstance(
                    other, (SourceNode, DetectorNode)
                )
                if other.visible != want:
                    self.stack.execute(SetVisibilityCommand(other.node_id, want))
            self.stack.end_group()
        elif chosen == show_all:
            self.stack.begin_group("Show All")
            for other in self.scene:
                if not other.visible:
                    self.stack.execute(SetVisibilityCommand(other.node_id, True))
            self.stack.end_group()
        elif health_action is not None and chosen == health_action:
            QtWidgets.QMessageBox.information(
                self, f"Mesh health: {node.name}",
                node.health.summary()
                + "\n\n"
                + "\n".join(node.health.notes or ["no issues reported"]),
            )
        self.refresh()
