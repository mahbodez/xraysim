"""The Hierarchy tab: pivot modes, quick operations and numeric pivot entry.

Spec v2 section 7.3's Max equivalent. The mode buttons are the dangerous part of the
feature and are treated as such: selecting one puts a persistent badge in the viewport and
changes the pivot tripod's drawing style, because a user stuck in "Affect Pivot Only" who
thinks they are moving objects is a guaranteed bug report.

Every button here produces exactly one undoable command; the operations themselves are
pure functions in :mod:`xraysim.core.pivot_ops`, which is why this file contains no
geometry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from xraysim.core.commands import SetPivotCommand
from xraysim.core.pivot import PivotMode, pivot_world
from xraysim.core.pivot_ops import PIVOT_OPERATIONS, apply_operation
from xraysim.core.transform import (
    Transform,
    quat_from_euler_xyz,
    quat_to_euler_xyz_near,
)
from xraysim.gui.widgets.numeric import Vector3Field, bind_undo

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.commands import CommandStack
    from xraysim.core.scene import Scene

__all__ = ["HierarchyPanel"]

DOMAIN_OPERATIONS = (
    "isocenter", "detector_normal", "volume_center", "volume_origin", "principal_axes",
)
"""The operations that are the point of the feature for this application (section 7.4)."""


class HierarchyPanel(QtWidgets.QWidget):
    """Pivot editing for the selected node."""

    pivotModeChanged = QtCore.Signal(object)
    sceneEdited = QtCore.Signal()

    def __init__(
        self, scene: Scene, stack: CommandStack, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.scene = scene
        self.stack = stack
        self.node_id: str | None = None
        self._updating = False

        from xraysim.gui.panels.command_panel import Rollout, _scroll_page

        inner = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)

        self.name_label = QtWidgets.QLabel("(no selection)")
        self.name_label.setStyleSheet("font-weight: bold; padding: 4px;")
        layout.addWidget(self.name_label)

        # --- modes ---
        modes = Rollout("Adjust Pivot")
        self.mode_buttons: dict[PivotMode, QtWidgets.QPushButton] = {}
        for mode, label, tip in (
            (PivotMode.AFFECT_PIVOT, "Affect Pivot Only",
             "The gizmo moves the pivot; the geometry stays exactly where it is."),
            (PivotMode.AFFECT_OBJECT, "Affect Object Only",
             "The gizmo moves the geometry; the pivot stays exactly where it is."),
            (PivotMode.AFFECT_HIERARCHY, "Affect Hierarchy Only",
             "Edits propagate to children's frames without moving their geometry."),
        ):
            button = QtWidgets.QPushButton(label)
            button.setCheckable(True)
            button.setToolTip(tip)
            button.clicked.connect(lambda _=False, m=mode: self._toggle_mode(m))
            modes.body.addRow(button)
            self.mode_buttons[mode] = button

        warning = QtWidgets.QLabel(
            "While a mode is active the viewport shows a badge and draws the pivot "
            "tripod in a distinct style. Click the button again to leave."
        )
        from xraysim.gui.theme import set_label_role

        set_label_role(warning, "muted")
        warning.setWordWrap(True)
        modes.body.addRow(warning)
        layout.addWidget(modes)

        # --- numeric entry ---
        numeric = Rollout("Pivot Transform")
        self.position = Vector3Field(unit="mm", step=1.0, decimals=2)
        self.rotation = Vector3Field(angle=True, linkable=False)
        numeric.body.addRow("Position", self.position)
        numeric.body.addRow("Rotation", self.rotation)
        for field in (self.position, self.rotation):
            field.valueChanged.connect(self._apply_numeric)
            bind_undo(field, lambda: self.stack, "Set Pivot")
        layout.addWidget(numeric)

        # --- quick operations ---
        generic = Rollout("Pivot Operations")
        for key, label in PIVOT_OPERATIONS.items():
            if key in DOMAIN_OPERATIONS:
                continue
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda _=False, k=key: self.run_operation(k))
            generic.body.addRow(button)
        layout.addWidget(generic)

        radiographic = Rollout("Radiographic Pivots")
        note = QtWidgets.QLabel(
            "Rotating a patient about the beam isocenter is what produces a "
            "controlled-rotation dataset: rotate about anything else and every rotation "
            "also translates the anatomy through the beam."
        )
        set_label_role(note, "muted")
        note.setWordWrap(True)
        radiographic.body.addRow(note)
        for key in DOMAIN_OPERATIONS:
            button = QtWidgets.QPushButton(PIVOT_OPERATIONS[key])
            button.clicked.connect(lambda _=False, k=key: self.run_operation(k))
            radiographic.body.addRow(button)
        layout.addWidget(radiographic)

        layout.addStretch(1)
        page = _scroll_page(inner)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)
        self.set_node(None)

    # ------------------------------------------------------------------ binding
    def set_node(self, node_id: str | None) -> None:
        """Bind to a node."""
        self.node_id = node_id
        node = self.scene.get(node_id) if node_id else None
        self._updating = True
        try:
            if node is None:
                self.name_label.setText("(no selection)")
                self.position.setEnabled(False)
                self.rotation.setEnabled(False)
                return
            self.position.setEnabled(True)
            self.rotation.setEnabled(True)
            self.name_label.setText(f"{node.name}  [{node.kind.value}]")
            frame = pivot_world(node)
            self.position.setValues([float(v) for v in frame.translation])
            current = tuple(np.radians(v) for v in self.rotation.values())
            angles = quat_to_euler_xyz_near(frame.rotation, current)
            self.rotation.setValues([float(np.degrees(a)) for a in angles])
        finally:
            self._updating = False

    def refresh(self) -> None:
        """Re-read the bound node."""
        self.set_node(self.node_id)

    # ------------------------------------------------------------------ actions
    def _toggle_mode(self, mode: PivotMode) -> None:
        """Enter a pivot mode, or leave it if it was already active."""
        active = self.mode_buttons[mode].isChecked()
        for other, button in self.mode_buttons.items():
            button.setChecked(other is mode and active)
        self.pivotModeChanged.emit(mode if active else PivotMode.NORMAL)

    def set_mode(self, mode: PivotMode) -> None:
        """Reflect a mode change made elsewhere (a shortcut, say)."""
        for other, button in self.mode_buttons.items():
            button.setChecked(other is mode)

    def run_operation(self, key: str) -> None:
        """Apply a named quick operation as one undoable command."""
        if not self.node_id:
            return
        node = self.scene.get(self.node_id)
        if node is None:
            return
        try:
            target = apply_operation(key, node, self.scene, selection=[node])
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Pivot operation failed", str(exc))
            return
        self.stack.execute(
            SetPivotCommand(self.node_id, target, label_text=PIVOT_OPERATIONS[key])
        )
        self.refresh()
        self.sceneEdited.emit()

    def _apply_numeric(self) -> None:
        """Numeric pivot entry."""
        if self._updating or not self.node_id:
            return
        node = self.scene.get(self.node_id)
        if node is None:
            return
        rx, ry, rz = (np.radians(v) for v in self.rotation.values())
        target = Transform(
            translation=np.asarray(self.position.values(), dtype=np.float64),
            rotation=quat_from_euler_xyz(rx, ry, rz),
        )
        self.stack.execute(SetPivotCommand(self.node_id, target))
        self.sceneEdited.emit()

    def bind(self, scene: Scene, stack: Any) -> None:
        """Re-point at a freshly loaded scene."""
        self.scene = scene
        self.stack = stack
        self.set_node(None)
