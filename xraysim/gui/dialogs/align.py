"""The Align Objects dialog and the Radiographic Setup panel (spec v2 section 8).

**Live preview** is the interaction that makes alignment usable: every parameter change
applies the command and undoes the previous one, so the viewport shows the result
continuously and Cancel leaves the command stack byte-identical to before the dialog
opened. Anything less turns alignment into guess-apply-undo-guess.

The radiographic operations get a **dedicated panel** rather than a corner of a generic
Align dialog, because they are the reason this feature exists here: one click from
"imported CT" to "geometrically correct chest PA" is the difference between a usable tool
and a fiddly one. Every one of them reports SID, SOD, magnification and field coverage
before and after, so the geometry can be verified rather than trusted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from xraysim.core.align import (
    STANDARD_PROJECTIONS,
    AlignSpec,
    Anchor,
    Lock,
    ReferenceFrame,
    align_volume_to_patient,
    center_at_isocenter,
    compute_align,
    constrain_collinear,
    distribute,
    geometry_report,
    orthogonalise_detector,
    quick_align,
    radiographic_setup,
    snap_to_ground,
    upright_by_principal_axes,
)
from xraysim.core.commands import TransformCommand
from xraysim.core.logging_config import get_logger
from xraysim.gui.widgets.numeric import NumericField

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.commands import CommandStack
    from xraysim.core.nodes import Node
    from xraysim.core.scene import Scene

__all__ = ["AlignDialog", "RadiographicSetupPanel"]

logger = get_logger(__name__)


class AlignDialog(QtWidgets.QDialog):
    """Align the selection to a picked target (the Max ``Alt+A`` equivalent)."""

    applied = QtCore.Signal()

    def __init__(
        self,
        scene: Scene,
        stack: CommandStack,
        node_ids: list[str],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.scene = scene
        self.stack = stack
        self.node_ids = list(node_ids)
        self._preview_depth = 0
        """How many preview commands are currently on the stack (0 or 1)."""

        self.setWindowTitle("Align Objects")
        self.setModal(False)
        layout = QtWidgets.QVBoxLayout(self)

        self.target_combo = QtWidgets.QComboBox()
        for node in scene:
            if node.node_id not in self.node_ids:
                self.target_combo.addItem(f"{node.name}  [{node.kind.value}]", node.node_id)
        form = QtWidgets.QFormLayout()
        form.addRow("Target", self.target_combo)

        self.frame_combo = QtWidgets.QComboBox()
        for frame in ReferenceFrame:
            self.frame_combo.addItem(frame.value.capitalize(), frame)
        form.addRow("Reference frame", self.frame_combo)
        layout.addLayout(form)

        position = QtWidgets.QGroupBox("Align position")
        grid = QtWidgets.QGridLayout(position)
        self.axis_checks: list[QtWidgets.QCheckBox] = []
        for column, axis in enumerate("XYZ"):
            check = QtWidgets.QCheckBox(axis)
            check.setChecked(True)
            grid.addWidget(check, 0, column)
            self.axis_checks.append(check)

        self.source_combo = QtWidgets.QComboBox()
        self.target_anchor_combo = QtWidgets.QComboBox()
        for combo in (self.source_combo, self.target_anchor_combo):
            for anchor in Anchor:
                combo.addItem(anchor.value.capitalize(), anchor)
            combo.setCurrentIndex(1)  # Center
        grid.addWidget(QtWidgets.QLabel("Current object"), 1, 0)
        grid.addWidget(self.source_combo, 1, 1, 1, 2)
        grid.addWidget(QtWidgets.QLabel("Target object"), 2, 0)
        grid.addWidget(self.target_anchor_combo, 2, 1, 1, 2)
        layout.addWidget(position)

        orientation = QtWidgets.QGroupBox("Align orientation (local)")
        orientation_row = QtWidgets.QHBoxLayout(orientation)
        self.orientation_checks: list[QtWidgets.QCheckBox] = []
        for axis in "XYZ":
            check = QtWidgets.QCheckBox(axis)
            orientation_row.addWidget(check)
            self.orientation_checks.append(check)
        layout.addWidget(orientation)

        scale = QtWidgets.QGroupBox("Match scale")
        scale_row = QtWidgets.QHBoxLayout(scale)
        self.scale_checks: list[QtWidgets.QCheckBox] = []
        for axis in "XYZ":
            check = QtWidgets.QCheckBox(axis)
            scale_row.addWidget(check)
            self.scale_checks.append(check)
        layout.addWidget(scale)

        self.summary = QtWidgets.QLabel("")
        from xraysim.gui.theme import set_label_role

        set_label_role(self.summary, "muted", mono=True)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        buttons = QtWidgets.QDialogButtonBox()
        self.apply_button = buttons.addButton(
            "Apply", QtWidgets.QDialogButtonBox.ButtonRole.ApplyRole
        )
        ok = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        cancel = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.apply_button.clicked.connect(self._commit)
        ok.clicked.connect(self._accept)
        cancel.clicked.connect(self.reject)
        layout.addWidget(buttons)

        for widget in (
            self.target_combo, self.frame_combo, self.source_combo, self.target_anchor_combo
        ):
            widget.currentIndexChanged.connect(self._refresh_preview)
        for check in self.axis_checks + self.orientation_checks + self.scale_checks:
            check.toggled.connect(self._refresh_preview)

        self._refresh_preview()

    # ------------------------------------------------------------------ preview
    def spec(self) -> AlignSpec:
        """The alignment described by the current widget state."""
        return AlignSpec(
            axes=tuple(c.isChecked() for c in self.axis_checks),  # type: ignore[arg-type]
            frame=self.frame_combo.currentData(),
            source_anchor=self.source_combo.currentData(),
            target_anchor=self.target_anchor_combo.currentData(),
            orientation_axes=tuple(  # type: ignore[arg-type]
                c.isChecked() for c in self.orientation_checks
            ),
            scale_axes=tuple(c.isChecked() for c in self.scale_checks),  # type: ignore[arg-type]
        )

    def _target(self) -> Node | None:
        return self.scene.get(str(self.target_combo.currentData() or ""))

    def _undo_preview(self) -> None:
        """Roll back the previewed alignment, if one is on the stack."""
        while self._preview_depth > 0:
            self.stack.undo()
            self._preview_depth -= 1

    def _refresh_preview(self) -> None:
        """Undo the last preview and apply the current one, so the viewport is live."""
        self._undo_preview()
        target = self._target()
        if target is None:
            self.summary.setText("No target object in this scene.")
            return

        spec = self.spec()
        self.stack.begin_group("Align")
        moved = 0
        for node_id in self.node_ids:
            node = self.scene.get(node_id)
            if node is None or node is target:
                continue
            self.stack.execute(TransformCommand(node_id, compute_align(node, target, spec)))
            moved += 1
        self.stack.end_group()
        if moved:
            self._preview_depth = 1
        self._describe(target, moved)
        self.applied.emit()

    def _describe(self, target: Node, moved: int) -> None:
        """Report what happened, including the residual gap for a contact alignment."""
        lines = [f"{moved} object(s) aligned to {target.name}."]
        if moved == 1:
            node = self.scene.get(self.node_ids[0])
            if node is not None:
                lo, hi = node.bounds_world_exact()
                t_lo, t_hi = target.bounds_world_exact()
                gaps = np.maximum(lo - t_hi, t_lo - hi)
                lines.append(
                    "residual gap per axis: "
                    + ", ".join(f"{g:+.4f}" for g in gaps)
                    + " mm (exact bounds)"
                )
        self.summary.setText("\n".join(lines))

    # ------------------------------------------------------------------ result
    def _commit(self) -> None:
        """Apply: keep the previewed command and start a fresh preview."""
        self._preview_depth = 0
        self._refresh_preview()

    def _accept(self) -> None:
        """OK: keep the preview on the stack as the final result."""
        self._preview_depth = 0
        self.accept()

    def reject(self) -> None:
        """Cancel: leave the stack and the scene exactly as they were."""
        self._undo_preview()
        self.applied.emit()
        super().reject()


class RadiographicSetupPanel(QtWidgets.QWidget):
    """Standard projections and beam-geometry constraints (section 8.3)."""

    sceneEdited = QtCore.Signal()

    def __init__(
        self, scene: Scene, stack: CommandStack, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.scene = scene
        self.stack = stack
        self.node_id: str | None = None
        self._last_operation: tuple[str, Any, Any] | None = None

        from xraysim.gui.panels.command_panel import Rollout, _scroll_page

        inner = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)

        projection = Rollout("Standard Projection")
        self.projection_combo = QtWidgets.QComboBox()
        self.projection_combo.addItems(list(STANDARD_PROJECTIONS))
        self.sid_field = NumericField(
            value=1800.0, minimum=100.0, maximum=5000.0, step=10.0, decimals=1, unit="mm"
        )
        self.sod_field = NumericField(
            value=1650.0, minimum=10.0, maximum=5000.0, step=10.0, decimals=1, unit="mm"
        )
        self.oblique_field = NumericField(
            value=0.0, minimum=-180.0, maximum=180.0, step=1.0, decimals=1, unit="deg"
        )
        self.oblique_field.setToolTip(
            "Rotation of the beam about the patient's superior-inferior axis (RAO/LAO)."
        )
        projection.body.addRow("Projection", self.projection_combo)
        projection.body.addRow("SID", self.sid_field)
        projection.body.addRow("SOD", self.sod_field)
        projection.body.addRow("Oblique angle", self.oblique_field)
        place = QtWidgets.QPushButton("Place source and detector")
        place.setStyleSheet("font-weight: bold; padding: 5px;")
        place.clicked.connect(self.apply_projection)
        projection.body.addRow(place)
        layout.addWidget(projection)

        constraints = Rollout("Beam Geometry")
        self.lock_combo = QtWidgets.QComboBox()
        for lock, label in (
            (Lock.SID, "Fix SID (move both)"),
            (Lock.SOD, "Fix SOD (move the detector)"),
            (Lock.DETECTOR, "Fix the detector (move the source)"),
        ):
            self.lock_combo.addItem(label, lock)
        constraints.body.addRow("Lock", self.lock_combo)
        for label, slot, tip in (
            ("Align source - isocenter - detector", self.apply_collinear,
             "Re-solve the three so they are collinear, honouring the chosen lock."),
            ("Detector perpendicular to central ray", self.apply_orthogonalise,
             "One-click re-orthogonalisation after manual nudging."),
            ("Centre object at isocenter", self.apply_center_at_isocenter, ""),
            ("Align volume to patient coordinates", self.apply_patient_alignment,
             "Reset the volume's orientation to the one implied by its DICOM/NIfTI affine."),
            ("Align principal axes to world (PCA)", self.apply_pca_upright,
             "Auto-upright an arbitrarily oriented segmentation."),
            ("Snap object to ground", self.apply_snap_to_ground, ""),
        ):
            button = QtWidgets.QPushButton(label)
            if tip:
                button.setToolTip(tip)
            button.clicked.connect(slot)
            constraints.body.addRow(button)
        layout.addWidget(constraints)

        report = Rollout("Geometry")
        self.report_label = QtWidgets.QLabel("-")
        from xraysim.gui.theme import set_label_role

        set_label_role(self.report_label, "muted", mono=True)
        self.report_label.setWordWrap(True)
        report.body.addRow(self.report_label)
        layout.addWidget(report)

        layout.addStretch(1)
        page = _scroll_page(inner)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)
        self.refresh()

    # ------------------------------------------------------------------ helpers
    def set_node(self, node_id: str | None) -> None:
        """Bind the object-scoped operations to a node."""
        self.node_id = node_id

    def refresh(self) -> None:
        """Re-measure and display the projection geometry.

        The last operation's before/after pair is kept alongside the live numbers rather
        than replaced by them: a scene edit anywhere in the application refreshes this
        panel, and without this the before/after that section 8.3 requires would be wiped
        the instant it was produced.
        """
        lines = [f"current  {geometry_report(self.scene).describe()}"]
        if self._last_operation is not None:
            label, before, after = self._last_operation
            lines.append(f"\n{label}")
            lines.append(f"before   {before.describe()}")
            lines.append(f"after    {after.describe()}")
        self.report_label.setText("\n".join(lines))

    def bind(self, scene: Scene, stack: Any) -> None:
        """Re-point at a freshly loaded scene."""
        self.scene = scene
        self.stack = stack
        self.refresh()

    def _apply(self, label: str, updates: dict[str, Any]) -> None:
        """Apply a ``{node_id: transform}`` result as one undo entry, reporting before/after."""
        if not updates:
            return
        before = geometry_report(self.scene)
        self.stack.begin_group(label)
        for node_id, transform in updates.items():
            self.stack.execute(TransformCommand(node_id, transform))
        self.stack.end_group()
        self._last_operation = (label, before, geometry_report(self.scene))
        self.refresh()
        self.sceneEdited.emit()

    def _selected(self) -> Node | None:
        return self.scene.get(self.node_id or "")

    # ------------------------------------------------------------------ actions
    def apply_projection(self) -> None:
        """Place source and detector for the chosen standard projection."""
        try:
            updates = radiographic_setup(
                self.scene,
                self.projection_combo.currentText(),
                sid_mm=self.sid_field.value(),
                sod_mm=self.sod_field.value(),
                oblique_deg=self.oblique_field.value(),
            )
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot place geometry", str(exc))
            return
        self._apply(f"{self.projection_combo.currentText()} projection", updates)

    def apply_collinear(self) -> None:
        """Constrain source, isocenter and detector to a line."""
        try:
            updates = constrain_collinear(self.scene, lock=self.lock_combo.currentData())
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot constrain geometry", str(exc))
            return
        self._apply("Align beam axis", updates)

    def apply_orthogonalise(self) -> None:
        """Re-orthogonalise the detector to the central ray."""
        try:
            updates = orthogonalise_detector(self.scene)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot orient the detector", str(exc))
            return
        self._apply("Orthogonalise detector", updates)

    def apply_center_at_isocenter(self) -> None:
        """Move the selected object onto the isocenter."""
        node = self._selected()
        if node is None:
            self._warn_no_selection()
            return
        self._apply(
            "Centre at isocenter", {node.node_id: center_at_isocenter(node, self.scene)}
        )

    def apply_patient_alignment(self) -> None:
        """Reset a volume to its stored patient orientation."""
        node = self._selected()
        if node is None:
            self._warn_no_selection()
            return
        convention = getattr(node, "orientation_convention", None)
        if convention is None:
            QtWidgets.QMessageBox.information(
                self, "Not a volume",
                "Patient coordinates come from a volume's stored affine; select a volume.",
            )
            return
        self._apply("Align to patient coordinates", {node.node_id: align_volume_to_patient(node)})
        QtWidgets.QMessageBox.information(
            self, "Patient coordinates",
            f"Aligned to the volume's stored affine, {convention} convention.\n"
            "The convention is shown rather than assumed: reading it the other way round "
            "produces silently mirrored anatomy.",
        )

    def apply_pca_upright(self) -> None:
        """Auto-upright the selected object by its principal axes."""
        node = self._selected()
        if node is None:
            self._warn_no_selection()
            return
        self._apply("Align principal axes", {node.node_id: upright_by_principal_axes(node)})

    def apply_snap_to_ground(self) -> None:
        """Seat the selected object on the grid plane."""
        node = self._selected()
        if node is None:
            self._warn_no_selection()
            return
        self._apply("Snap to ground", {node.node_id: snap_to_ground(node)})

    def apply_quick_align(self, target: Node) -> None:
        """``Shift+A``: snap the selection's pivot onto a target's pivot."""
        node = self._selected()
        if node is None:
            self._warn_no_selection()
            return
        self._apply("Quick align", {node.node_id: quick_align(node, target)})

    def apply_distribute(self, nodes: list[Node], axis: int = 0) -> None:
        """Evenly space a selection along an axis."""
        self._apply("Distribute", distribute(nodes, axis=axis))

    def _warn_no_selection(self) -> None:
        QtWidgets.QMessageBox.information(
            self, "No selection", "Select an object first."
        )
