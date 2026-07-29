"""The drop-import options dialog (spec v2 section 6.6).

Shown once per drop when ``import.ask_every_time`` is set, pre-filled from the
``import.*`` settings and from what the files themselves suggest. Everything it offers is
already a setting; the dialog exists so that the *one* import in front of the user can
differ from the default without a trip to Preferences, and so that a heuristic -- the
axis convention especially -- is offered rather than applied.

Choices made here apply to this drop only. Writing them back to the store would turn
"just this once, this model is in metres" into a permanent default, which is exactly the
kind of quiet state change that makes the next import wrong for no visible reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from xraysim.core.logging_config import get_logger
from xraysim.gui.widgets.numeric import IntSpin, NumericField

__all__ = ["DropImportOptions", "ImportOptionsDialog", "warn_non_modally"]

logger = get_logger(__name__)


@dataclass
class DropImportOptions:
    """What one drop should do. Defaults come from the ``import.*`` settings."""

    scale_to_mm: float = 1.0
    axis_convention: str = "as_authored"
    material_strategy: str = "by_group_name"
    default_material: str = "ICRU-44 Soft Tissue"
    run_mesh_repair: bool = True
    default_priority: int = 0
    hu_map: str = "schneider_default"
    placement: str = "cursor_on_grid"

    @classmethod
    def from_settings(cls) -> DropImportOptions:
        """Read every default out of the store, so nothing is hard-coded here."""
        from xraysim.core.settings import settings

        store = settings()
        return cls(
            scale_to_mm=float(store.get("import.default_scale_to_mm")),
            axis_convention=str(store.get("import.axis_convention")),
            material_strategy=str(store.get("import.material_strategy")),
            default_material=str(store.get("import.default_material")),
            run_mesh_repair=bool(store.get("import.run_mesh_repair")),
            default_priority=int(store.get("import.default_priority")),
            hu_map=str(store.get("import.hu_map")),
            placement=str(store.get("import.drop_placement")),
        )


_AXIS_LABELS = (
    ("as_authored", "As authored"),
    ("y_up_to_z_up", "Y-up to Z-up (rotate)"),
    ("z_up_to_y_up", "Z-up to Y-up (rotate)"),
)

_PLACEMENT_LABELS = (
    ("world_origin", "World origin"),
    ("cursor_on_grid", "Cursor, on the grid plane"),
    ("cursor_on_surface", "Cursor, on the surface under it"),
    ("scene_center", "Scene centre"),
    ("volume_origin", "Volume origin"),
)

_STRATEGY_LABELS = (
    ("by_group_name", "Infer from the object name"),
    ("single", "One material for everything"),
    ("prompt", "Infer, and flag what was guessed"),
)


class ImportOptionsDialog(QtWidgets.QDialog):
    """Confirm what a drop will do before it does it."""

    def __init__(
        self,
        paths: list[Path],
        options: DropImportOptions,
        suggested_axis: str | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import")
        self.setModal(True)
        self._paths = list(paths)

        layout = QtWidgets.QVBoxLayout(self)

        summary = QtWidgets.QLabel(self._summary())
        summary.setWordWrap(True)
        layout.addWidget(summary)

        form = QtWidgets.QFormLayout()
        layout.addLayout(form)

        self.placement = self._combo(_PLACEMENT_LABELS, options.placement)
        form.addRow("Place at", self.placement)

        self.scale = NumericField(
            value=float(options.scale_to_mm),
            minimum=1e-6,
            maximum=1e6,
            step=0.1,
            decimals=6,
            logarithmic=True,
            unit="x",
        )
        self.scale.setToolTip(
            "OBJ, STL and PLY carry no units. This multiplier is applied before the "
            "plausibility check."
        )
        form.addRow("Unit scale", self.scale)

        self.axis = self._combo(_AXIS_LABELS, suggested_axis or options.axis_convention)
        form.addRow("Axis convention", self.axis)

        # The heuristic is *offered*, never applied silently: a bounding box cannot tell
        # a Y-up model from a supine patient, and getting this wrong mirrors anatomy.
        if suggested_axis is not None and suggested_axis != options.axis_convention:
            hint = QtWidgets.QLabel(
                "The bounding box looks Y-up. Preselected, but check it: this is a guess "
                "from proportions alone."
            )
            hint.setWordWrap(True)
            from xraysim.gui.theme import set_label_role

            set_label_role(hint, "warning")
            form.addRow("", hint)

        self.strategy = self._combo(_STRATEGY_LABELS, options.material_strategy)
        form.addRow("Materials", self.strategy)

        self.material = QtWidgets.QLineEdit(options.default_material)
        self.material.setToolTip("Used where no naming rule matches, and for 'single'.")
        form.addRow("Default material", self.material)

        self.priority = IntSpin(
            value=int(options.default_priority), minimum=-1000, maximum=1000, step=1
        )
        form.addRow("Overlap priority", self.priority)

        self.repair = QtWidgets.QCheckBox("Repair meshes on import")
        self.repair.setChecked(bool(options.run_mesh_repair))
        form.addRow("", self.repair)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _summary(self) -> str:
        names = [p.name for p in self._paths]
        if len(names) == 1:
            return f"Importing <b>{names[0]}</b>."
        shown = ", ".join(names[:4])
        more = "" if len(names) <= 4 else f" and {len(names) - 4} more"
        return f"Importing {len(names)} files: {shown}{more}."

    @staticmethod
    def _combo(
        entries: tuple[tuple[str, str], ...], current: str
    ) -> QtWidgets.QComboBox:
        combo = QtWidgets.QComboBox()
        for value, label in entries:
            combo.addItem(label, value)
        combo.setCurrentIndex(max(combo.findData(current), 0))
        return combo

    def options(self) -> DropImportOptions:
        """The chosen settings, for this drop only."""
        return DropImportOptions(
            scale_to_mm=float(self.scale.value()),
            axis_convention=str(self.axis.currentData()),
            material_strategy=str(self.strategy.currentData()),
            default_material=self.material.text().strip() or "ICRU-44 Soft Tissue",
            run_mesh_repair=self.repair.isChecked(),
            default_priority=int(self.priority.value()),
            placement=str(self.placement.currentData()),
        )


def warn_non_modally(
    parent: QtWidgets.QWidget, title: str, text: str
) -> QtWidgets.QMessageBox:
    """Say something went oddly without stopping the import (section 6.6).

    Non-modal is specified, and the reason is a drag of forty files: a modal warning per
    implausible one turns a single gesture into forty clicks, and the fortieth gets
    dismissed unread. Returned so a caller can keep it alive and a test can read it.
    """
    box = QtWidgets.QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
    box.setText(text)
    box.setWindowModality(QtCore.Qt.WindowModality.NonModal)
    box.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
    box.show()
    logger.warning("%s: %s", title, text)
    return box
