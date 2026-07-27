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

from xraysim.core.commands import ResetTransformCommand, SetPivotCommand
from xraysim.core.nodes import MeshNode
from xraysim.core.pivot import PivotMode, pivot_world, reset_xform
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
        self.node_ids: list[str] = []
        """The whole selection. Numeric entry edits the active node; the quick operations
        apply to every member, which is what makes "put all six pivots on the isocenter"
        a single click rather than six."""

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

        # --- reset xform ---
        reset = Rollout("Reset XForm")
        reset_note = QtWidgets.QLabel(
            "Bakes rotation and scale into the mesh and makes the pivot the object's "
            "frame. Nothing moves. Use it after importing a phantom at an arbitrary "
            "patient orientation, or one rescaled from inches: until it is baked, that "
            "rotation and scale ride along through every later operation, loosening "
            "bounding boxes and making \"10 mm along X\" mean different things for "
            "different objects."
        )
        set_label_role(reset_note, "muted")
        reset_note.setWordWrap(True)
        reset.body.addRow(reset_note)
        self.reset_button = QtWidgets.QPushButton("Reset XForm")
        self.reset_button.setToolTip(
            "Mesh objects only: a voxel grid cannot have a rotation baked into it."
        )
        self.reset_button.clicked.connect(self.reset_xform)
        reset.body.addRow(self.reset_button)
        layout.addWidget(reset)

        layout.addStretch(1)
        page = _scroll_page(inner)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)
        self.set_node(None)

    # ------------------------------------------------------------------ binding
    def set_node(self, node_id: str | None) -> None:
        """Bind to a single node."""
        self.set_selection([node_id] if node_id else [])

    def set_selection(self, node_ids: list[str] | tuple[str, ...]) -> None:
        """Bind to a whole selection; the numeric fields follow the active node."""
        self.node_ids = [i for i in node_ids if self.scene.get(i) is not None]
        node_id = self.node_ids[-1] if self.node_ids else None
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
            extra = (
                f"   +{len(self.node_ids) - 1} more" if len(self.node_ids) > 1 else ""
            )
            self.name_label.setText(f"{node.name}  [{node.kind.value}]{extra}")
            frame = pivot_world(node)
            self.position.setValues([float(v) for v in frame.translation])
            current = tuple(np.radians(v) for v in self.rotation.values())
            angles = quat_to_euler_xyz_near(frame.rotation, current)
            self.rotation.setValues([float(np.degrees(a)) for a in angles])
        finally:
            self._updating = False

    def refresh(self) -> None:
        """Re-read the bound nodes."""
        self.set_selection(self.node_ids)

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
        """Apply a named quick operation to the selection, as one undoable command.

        The whole selection is passed to every call, not just the node being solved for:
        "pivot to selection centre" is meaningless otherwise, and the domain operations
        read the scene rather than the node anyway.
        """
        nodes = [n for n in (self.scene.get(i) for i in self.node_ids) if n is not None]
        if not nodes:
            return
        try:
            targets = [
                (n.node_id, apply_operation(key, n, self.scene, selection=nodes))
                for n in nodes
            ]
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Pivot operation failed", str(exc))
            return
        label = PIVOT_OPERATIONS[key]
        with self.stack.group(label):
            for node_id, target in targets:
                self.stack.execute(SetPivotCommand(node_id, target, label_text=label))
        self.refresh()
        self.sceneEdited.emit()

    def reset_xform(self) -> None:
        """Reset XForm over the selection, as one undoable command (section 7.8).

        Mesh nodes only. A volume's rotation cannot be baked into a voxel grid without
        resampling it, which would change the data the physics reads -- so the operation
        declines rather than doing something that looks similar and is not.
        """
        nodes = [n for n in (self.scene.get(i) for i in self.node_ids) if n is not None]
        meshes = [n for n in nodes if isinstance(n, MeshNode)]
        if not meshes:
            QtWidgets.QMessageBox.information(
                self, "Reset XForm",
                "Reset XForm applies to mesh objects. A volume's rotation cannot be "
                "baked into its voxel grid without resampling the data.",
            )
            return

        with self.stack.group("Reset XForm"):
            for node in meshes:
                transform, offset, vertices, faces = reset_xform(node)
                self.stack.execute(
                    ResetTransformCommand(node.node_id, transform, offset, vertices, faces)
                )
        skipped = len(nodes) - len(meshes)
        self.refresh()
        self.sceneEdited.emit()
        if skipped:
            QtWidgets.QMessageBox.information(
                self, "Reset XForm",
                f"Reset {len(meshes)} mesh object(s). {skipped} non-mesh object(s) were "
                "left alone.",
            )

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
