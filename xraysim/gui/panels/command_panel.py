"""The Max-style Command Panel (specification sections 10.2 and 1.1).

Tabs: **Create | Modify | Display | Render**.

Section 1.1 resolves the "modifier stack versus rigid geometry" conflict: a modifier
stack is meaningless when nothing is deformed, so the Modify tab hosts a **property
stack** -- Transform, Material Assignment, Priority, Render Flags, Display Overrides --
presented in the same vertical-rollout idiom as Max's stack. It is *not* a geometry
evaluation graph, and no general modifier system exists behind it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from PySide6 import QtCore, QtWidgets

from xraysim.core.commands import (
    SetAttributeCommand,
    SetMaterialCommand,
    SetPriorityCommand,
    TransformCommand,
)
from xraysim.core.events import ChangeKind
from xraysim.core.nodes import MeshNode
from xraysim.core.transform import quat_from_euler_xyz, quat_to_euler_xyz_near
from xraysim.geometry.primitives import PRIMITIVES
from xraysim.materials.presets import preset_names

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.api.facade import RenderSettings
    from xraysim.core.commands import CommandStack
    from xraysim.core.scene import Scene


class Rollout(QtWidgets.QWidget):
    """A collapsible titled section, in the Max rollout idiom."""

    toggled = QtCore.Signal(bool)

    def __init__(self, title: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred
        )
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._toggle = QtWidgets.QCheckBox(title)
        self._toggle.setChecked(True)
        title_font = self._toggle.font()
        title_font.setBold(True)
        self._toggle.setFont(title_font)
        root.addWidget(self._toggle)

        self._content = QtWidgets.QWidget()
        self._content.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred
        )
        content_layout = QtWidgets.QVBoxLayout(self._content)
        content_layout.setContentsMargins(8, 4, 8, 8)
        content_layout.setSpacing(4)
        self.body = QtWidgets.QFormLayout()
        self.body.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        content_layout.addLayout(self.body)
        self._sections: list[QtWidgets.QWidget] = []
        root.addWidget(self._content)

        self._toggle.toggled.connect(self._on_toggle)
        self._toggle.toggled.connect(self.toggled.emit)

    def setCheckable(self, checkable: bool) -> None:
        """Match :class:`QGroupBox` so existing rollout code keeps working."""
        self._toggle.setVisible(checkable)

    def setChecked(self, checked: bool) -> None:
        self._toggle.setChecked(checked)

    def isChecked(self) -> bool:
        return self._toggle.isChecked()

    def add_section(self, widget: QtWidgets.QWidget) -> None:
        """Add a widget that should span the full rollout width."""
        widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred
        )
        layout = self._content.layout()
        assert isinstance(layout, QtWidgets.QVBoxLayout)
        layout.addWidget(widget)
        self._sections.append(widget)

    def _on_toggle(self, on: bool) -> None:
        """Collapse or expand the rollout body."""
        self._content.setVisible(on)


def _stepper_width(box: QtWidgets.QAbstractSpinBox) -> int:
    """Pixels the platform style spends on a spin box's frame and stepper buttons.

    Worth measuring rather than assuming: the Windows 11 style puts the two buttons side by
    side and takes about 50 px, twice what a stacked pair costs, and it all scales with the
    display's DPI.
    """
    probe = QtWidgets.QStyleOptionSpinBox()
    probe.initFrom(box)
    probe.subControls = (
        QtWidgets.QStyle.SubControl.SC_SpinBoxUp
        | QtWidgets.QStyle.SubControl.SC_SpinBoxDown
        | QtWidgets.QStyle.SubControl.SC_SpinBoxEditField
    )
    probe.rect = QtCore.QRect(0, 0, 400, box.sizeHint().height())
    # Measured from the buttons, not from SC_SpinBoxEditField: under a stylesheet Qt reports
    # an edit field that spans the whole widget and then draws the buttons on top of it.
    buttons = box.style().subControlRect(
        QtWidgets.QStyle.ComplexControl.CC_SpinBox,
        probe,
        QtWidgets.QStyle.SubControl.SC_SpinBoxUp,
        box,
    )
    return 400 - min(buttons.x(), 400)


def _spin(
    minimum: float, maximum: float, step: float = 1.0, decimals: int = 3
) -> QtWidgets.QDoubleSpinBox:
    """A configured double spin box that shrinks with its panel.

    Left alone, a spin box demands room for its widest possible value -- twelve characters
    for a millimetre position -- and refuses to shrink. Three of those in an X/Y/Z row
    overflow the command panel, and the overflow is *clipped*, not scrolled, which is how
    the Z field and its stepper buttons come to be missing entirely. Here the box may
    shrink to a readable value plus its buttons, and shares the leftover space evenly.
    """
    box = QtWidgets.QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setSingleStep(step)
    box.setDecimals(decimals)
    box.setKeyboardTracking(False)
    box.setAccelerated(True)
    # Keep enough editable width so the value never sits under the buttons.
    box.setMinimumWidth(
        _stepper_width(box) + box.fontMetrics().horizontalAdvance("-100000.00")
    )
    box.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
    )
    return box


def _scroll_page(inner: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    """A tab page that grows with its dock and scrolls vertically when needed."""
    page = QtWidgets.QScrollArea()
    page.setWidgetResizable(True)
    page.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    page.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    page.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
    )
    inner.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred
    )
    page.setWidget(inner)
    return page


class CommandPanel(QtWidgets.QTabWidget):
    """The right-hand command panel."""

    renderRequested = QtCore.Signal()
    sceneEdited = QtCore.Signal()
    objectCreated = QtCore.Signal(str)

    def __init__(
        self, scene: Scene, stack: CommandStack, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.scene = scene
        self.stack = stack
        self.node_id: str | None = None
        self._primitive_key = "box"
        self._updating = False
        self._euler_deg: dict[str, tuple[float, float, float]] = {}
        """Last angles shown per node, so the spin boxes keep the user's own numbers.

        A quaternion has no memory of which Euler triple produced it, and every rotation
        has two equally valid XYZ decompositions. Without a per-node record, typing 180
        into Y and coming back to the object shows 180 in X and Z instead -- the same
        orientation, spread across the axes the user did not touch.
        """

        self.setTabPosition(QtWidgets.QTabWidget.TabPosition.North)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )
        self.addTab(self._build_create(), "Create")
        self.addTab(self._build_modify(), "Modify")
        self.addTab(self._build_display(), "Display")
        self.addTab(self._build_render(), "Render")
        self.setCurrentIndex(1)

    # ------------------------------------------------------------------ Create
    def _build_create(self) -> QtWidgets.QWidget:
        """Primitive and asset creation.

        The object-type grid and the parameter rollout are both generated from
        :data:`~xraysim.geometry.primitives.PRIMITIVES`, so a new primitive appears here
        complete with its own dimensions without any widget code.
        """
        inner = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)

        types = Rollout("Object Type")
        grid_host = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(3)
        self._type_buttons: dict[str, QtWidgets.QPushButton] = {}
        for i, (key, spec) in enumerate(PRIMITIVES.items()):
            button = QtWidgets.QPushButton(spec.label)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setToolTip(spec.description or f"Create a {spec.label.lower()}")
            button.clicked.connect(lambda _=False, k=key: self._select_primitive(k))
            grid.addWidget(button, i // 2, i % 2)
            self._type_buttons[key] = button
        types.add_section(grid_host)
        layout.addWidget(types)

        self.create_rollout = Rollout("Parameters")
        self._param_host = QtWidgets.QWidget()
        self._param_form = QtWidgets.QFormLayout(self._param_host)
        self._param_form.setContentsMargins(0, 0, 0, 0)
        self._param_form.setSpacing(4)
        self._param_form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self._param_widgets: dict[str, QtWidgets.QAbstractSpinBox] = {}
        self.create_rollout.add_section(self._param_host)

        self.create_name = QtWidgets.QLineEdit()
        self.create_name.setPlaceholderText("(automatic)")
        self.create_rollout.body.addRow("Name", self.create_name)

        self.create_material = QtWidgets.QComboBox()
        self.create_material.addItems(preset_names())
        self.create_rollout.body.addRow("Material", self.create_material)

        create_button = QtWidgets.QPushButton("Add to Scene")
        create_button.setStyleSheet("font-weight: bold; padding: 5px;")
        create_button.clicked.connect(self._create_primitive)
        self.create_rollout.body.addRow(create_button)
        layout.addWidget(self.create_rollout)

        assets = Rollout("Import")
        mesh_button = QtWidgets.QPushButton("Import Mesh (OBJ/STL/PLY)...")
        mesh_button.clicked.connect(lambda: self.window().import_mesh())  # type: ignore[attr-defined]
        volume_button = QtWidgets.QPushButton("Import Volume (DICOM/NIfTI)...")
        volume_button.clicked.connect(lambda: self.window().import_volume())  # type: ignore[attr-defined]
        assets.body.addRow(mesh_button)
        assets.body.addRow(volume_button)
        layout.addWidget(assets)

        layout.addStretch(1)
        page = _scroll_page(inner)
        self._select_primitive("box")
        return page

    def _select_primitive(self, key: str) -> None:
        """Show the parameter form for one primitive."""
        spec = PRIMITIVES[key]
        self._primitive_key = key
        self._type_buttons[key].setChecked(True)

        while self._param_form.count():
            item = self._param_form.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        self._param_widgets.clear()

        for parameter in spec.parameters:
            box: QtWidgets.QAbstractSpinBox
            if parameter.integer:
                box = QtWidgets.QSpinBox()
                box.setRange(int(parameter.minimum), int(parameter.maximum))
                box.setValue(int(parameter.default))
            else:
                box = _spin(parameter.minimum, parameter.maximum, 1.0, 3)
                box.setValue(float(parameter.default))
            box.setKeyboardTracking(False)
            if parameter.unit:
                box.setSuffix(f" {parameter.unit}")
            self._param_form.addRow(parameter.label, box)
            self._param_widgets[parameter.key] = box

        index = self.create_material.findText(spec.material)
        if index >= 0:
            self.create_material.setCurrentIndex(index)
        self.create_name.setPlaceholderText(f"(automatic: {spec.label.lower()})")

    def create_primitive_by_key(self, key: str) -> None:
        """Create a primitive with its default dimensions, from a menu."""
        self._select_primitive(key)
        self.create_name.clear()
        self._create_primitive()

    def _unique_name(self, base: str) -> str:
        """A scene-unique display name derived from ``base``."""
        existing = {node.name for node in self.scene}
        if base not in existing:
            return base
        for i in range(2, 1000):
            candidate = f"{base}{i:02d}"
            if candidate not in existing:
                return candidate
        return f"{base}_{len(self.scene)}"

    def _create_primitive(self) -> None:
        """Add the configured primitive, useful for phantoms and quick tests."""
        from xraysim.core.commands import AddNodeCommand
        from xraysim.geometry.primitives import make_primitive_node

        spec = PRIMITIVES[self._primitive_key]
        params: dict[str, float] = {}
        for key, widget in self._param_widgets.items():
            params[key] = float(widget.value())  # type: ignore[attr-defined]

        name = self.create_name.text().strip() or spec.label.lower().replace(" ", "_")
        try:
            node = make_primitive_node(
                self._primitive_key, name=self._unique_name(name), **params
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Could not create object", str(exc))
            return

        index = self.scene.materials.ensure(self.create_material.currentText())
        node.material_index = index
        node.priority = self.scene.materials[index].priority
        self.stack.execute(AddNodeCommand(node))
        self.sceneEdited.emit()
        self.objectCreated.emit(node.node_id)

    # ------------------------------------------------------------------ Modify
    def _build_modify(self) -> QtWidgets.QWidget:
        """The property stack (section 1.1)."""
        inner = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)

        self.name_label = QtWidgets.QLabel("(no selection)")
        self.name_label.setStyleSheet("font-weight: bold; padding: 4px;")
        layout.addWidget(self.name_label)

        note = QtWidgets.QLabel(
            "Property stack — not a geometry modifier stack.\n"
            "Geometry is rigid (specification section 1.1)."
        )
        from xraysim.gui.theme import set_label_role

        set_label_role(note, "muted")
        note.setProperty("pad", "hint")
        note.setWordWrap(True)
        layout.addWidget(note)

        # --- Transform ---
        self.transform_rollout = Rollout("Transform")
        self.pos_spins = [_spin(-1e5, 1e5, 1.0, 2) for _ in range(3)]
        self.rot_spins = [_spin(-360.0, 360.0, 1.0, 2) for _ in range(3)]
        self.scale_spins = [_spin(0.001, 1000.0, 0.01, 3) for _ in range(3)]

        # A grid rather than three independent rows: X, Y and Z line up in columns of
        # equal width, and the whole block scales with the panel instead of overflowing it.
        grid_host = QtWidgets.QWidget()
        grid_host.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred
        )
        grid = QtWidgets.QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(3)
        grid.setColumnStretch(0, 0)
        for column, axis in enumerate("XYZ"):
            heading = QtWidgets.QLabel(axis)
            heading.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            from xraysim.gui.theme import set_label_role

            set_label_role(heading, "muted")
            grid.addWidget(heading, 0, column + 1)
            grid.setColumnStretch(column + 1, 1)
        for row, (label, spins) in enumerate(
            (
                ("Position (mm)", self.pos_spins),
                ("Rotation (deg)", self.rot_spins),
                ("Scale", self.scale_spins),
            ),
            start=1,
        ):
            caption = QtWidgets.QLabel(label)
            caption.setWordWrap(True)  # so the label, not the fields, gives up space first
            grid.addWidget(caption, row, 0)
            for column, spin in enumerate(spins):
                grid.addWidget(spin, row, column + 1)
                spin.valueChanged.connect(self._apply_transform)
        self.transform_rollout.add_section(grid_host)
        layout.addWidget(self.transform_rollout)

        # --- Material assignment ---
        self.material_rollout = Rollout("Material Assignment")
        self.material_combo = QtWidgets.QComboBox()
        self.material_combo.addItems(preset_names())
        self.material_combo.currentTextChanged.connect(self._apply_material)
        self.material_rollout.body.addRow("Material", self.material_combo)
        self.density_label = QtWidgets.QLabel("-")
        self.material_rollout.body.addRow("Density", self.density_label)
        layout.addWidget(self.material_rollout)

        # --- Priority ---
        self.priority_rollout = Rollout("Priority")
        self.priority_spin = QtWidgets.QSpinBox()
        self.priority_spin.setRange(-1000, 1000)
        self.priority_spin.setKeyboardTracking(False)
        self.priority_spin.valueChanged.connect(self._apply_priority)
        self.priority_rollout.body.addRow("Overlap priority", self.priority_spin)
        hint = QtWidgets.QLabel(
            "Higher wins where objects overlap.\nNested anatomy needs no booleans."
        )
        from xraysim.gui.theme import set_label_role

        set_label_role(hint, "muted")
        hint.setWordWrap(True)
        self.priority_rollout.body.addRow(hint)
        layout.addWidget(self.priority_rollout)

        # --- Render flags ---
        self.flags_rollout = Rollout("Render Flags")
        self.visible_check = QtWidgets.QCheckBox("Visible")
        self.renderable_check = QtWidgets.QCheckBox("Renderable (X-ray)")
        self.visible_check.toggled.connect(self._apply_flags)
        self.renderable_check.toggled.connect(self._apply_flags)
        self.flags_rollout.body.addRow(self.visible_check)
        self.flags_rollout.body.addRow(self.renderable_check)
        layout.addWidget(self.flags_rollout)

        # --- Mesh health ---
        self.health_rollout = Rollout("Mesh Health")
        self.health_label = QtWidgets.QLabel("-")
        self.health_label.setWordWrap(True)
        self.health_rollout.body.addRow(self.health_label)
        layout.addWidget(self.health_rollout)

        layout.addStretch(1)
        inner.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )
        return inner

    # ------------------------------------------------------------------ Display
    def _build_display(self) -> QtWidgets.QWidget:
        """Viewport display overrides."""
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)

        rollout = Rollout("Viewport")
        self.grid_check = QtWidgets.QCheckBox("Show grid (G)")
        self.grid_check.setChecked(True)
        self.edged_check = QtWidgets.QCheckBox("Edged faces (F4)")
        self.shading_combo = QtWidgets.QComboBox()
        self.shading_combo.addItems(["Shaded", "Wireframe", "X-ray (ActiveShade)"])
        rollout.body.addRow("Shading", self.shading_combo)
        rollout.body.addRow(self.grid_check)
        rollout.body.addRow(self.edged_check)
        layout.addWidget(rollout)

        snap = Rollout("Snapping")
        self.snap_check = QtWidgets.QCheckBox("Grid snap (S)")
        self.angle_snap_check = QtWidgets.QCheckBox("Angle snap (A)")
        self.snap_step = _spin(0.01, 1000.0, 1.0, 2)
        self.snap_step.setValue(10.0)
        self.angle_step = _spin(0.1, 90.0, 1.0, 1)
        self.angle_step.setValue(5.0)
        snap.body.addRow(self.snap_check)
        snap.body.addRow("Grid step (mm)", self.snap_step)
        snap.body.addRow(self.angle_snap_check)
        snap.body.addRow("Angle step (deg)", self.angle_step)
        layout.addWidget(snap)

        layout.addStretch(1)
        page.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )
        return page

    # ------------------------------------------------------------------ Render
    def _build_render(self) -> QtWidgets.QWidget:
        """Technique factors and render controls."""
        from xraysim.api.presets import DETECTORS, TECHNIQUES
        from xraysim.detector.grid import GRID_PRESETS
        from xraysim.source.focal_spot import FOCAL_SPOT_PRESETS

        inner = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)

        preset_rollout = Rollout("Technique Preset")
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.addItem("Custom")
        self.preset_combo.addItems(list(TECHNIQUES))
        self.preset_notes = QtWidgets.QLabel("")
        self.preset_notes.setWordWrap(True)
        from xraysim.gui.theme import set_label_role

        set_label_role(self.preset_notes, "muted")
        preset_rollout.body.addRow(self.preset_combo)
        preset_rollout.body.addRow(self.preset_notes)
        self.preset_combo.currentTextChanged.connect(self._on_technique_selected)
        layout.addWidget(preset_rollout)

        source_rollout = Rollout("Source")
        self.kvp_spin = _spin(40.0, 150.0, 1.0, 1)
        self.mas_spin = _spin(0.01, 1000.0, 0.5, 2)
        self.al_spin = _spin(0.0, 20.0, 0.1, 2)
        self.cu_spin = _spin(0.0, 5.0, 0.05, 3)
        self.heel_check = QtWidgets.QCheckBox("Heel effect")
        self.heel_check.setChecked(True)
        self.focal_combo = QtWidgets.QComboBox()
        self.focal_combo.addItems(list(FOCAL_SPOT_PRESETS))
        for label, widget in (
            ("kVp", self.kvp_spin),
            ("mAs", self.mas_spin),
            ("Inherent Al (mm)", self.al_spin),
            ("Added Cu (mm)", self.cu_spin),
            ("Focal spot", self.focal_combo),
        ):
            source_rollout.body.addRow(label, widget)
        source_rollout.body.addRow(self.heel_check)
        for spin in (self.kvp_spin, self.mas_spin, self.al_spin, self.cu_spin):
            spin.valueChanged.connect(self._on_technique_source_changed)
        self.heel_check.toggled.connect(self._on_technique_source_changed)
        self.focal_combo.currentTextChanged.connect(self._on_focal_changed)
        layout.addWidget(source_rollout)

        quality_rollout = Rollout("Beam Quality")
        self.quality_label = QtWidgets.QLabel("-")
        self.quality_label.setWordWrap(True)
        from xraysim.gui.theme import set_label_role

        set_label_role(self.quality_label, "muted", mono=True)
        quality_rollout.body.addRow(self.quality_label)
        layout.addWidget(quality_rollout)

        geometry_rollout = Rollout("Collimation / Geometry")
        self.sid_spin = _spin(100.0, 5000.0, 10.0, 1)
        self.sid_spin.setValue(1800.0)
        self.view_combo = QtWidgets.QComboBox()
        self.view_combo.addItems(["PA", "AP", "LATERAL", "RLAT", "AXIAL"])
        self.field_w_spin = _spin(10.0, 1000.0, 10.0, 1)
        self.field_h_spin = _spin(10.0, 1000.0, 10.0, 1)
        self.field_w_spin.setValue(350.0)
        self.field_h_spin.setValue(430.0)
        self.grid_combo = QtWidgets.QComboBox()
        self.grid_combo.addItems(list(GRID_PRESETS))
        place_button = QtWidgets.QPushButton("Place source and detector")
        place_button.clicked.connect(self._place_geometry)
        geometry_rollout.body.addRow("SID (mm)", self.sid_spin)
        geometry_rollout.body.addRow("View", self.view_combo)
        geometry_rollout.body.addRow("Field width (mm)", self.field_w_spin)
        geometry_rollout.body.addRow("Field height (mm)", self.field_h_spin)
        geometry_rollout.body.addRow("Anti-scatter grid", self.grid_combo)
        geometry_rollout.body.addRow(place_button)
        self.sid_spin.valueChanged.connect(self._on_sid_changed)
        self.view_combo.currentTextChanged.connect(self._mark_technique_custom)
        self.field_w_spin.valueChanged.connect(self._on_field_changed)
        self.field_h_spin.valueChanged.connect(self._on_field_changed)
        self.grid_combo.currentTextChanged.connect(self._on_grid_changed)
        layout.addWidget(geometry_rollout)

        detector_rollout = Rollout("Detector")
        self.detector_combo = QtWidgets.QComboBox()
        self.detector_combo.addItems(list(DETECTORS))
        detector_rollout.body.addRow("Preset", self.detector_combo)
        self.detector_combo.currentTextChanged.connect(self._on_detector_changed)
        layout.addWidget(detector_rollout)

        exposure_rollout = Rollout("Exposure")
        self.aec_spin = _spin(0.1, 50.0, 0.5, 2)
        self.aec_spin.setValue(2.5)
        self.aec_spin.setToolTip("Target detector air kerma for Auto Exposure (AEC)")
        exposure_rollout.body.addRow("AEC target (µGy)", self.aec_spin)
        self.aec_spin.valueChanged.connect(self._mark_technique_custom)
        layout.addWidget(exposure_rollout)

        render_rollout = Rollout("Render pipeline")
        self.noise_check = QtWidgets.QCheckBox("Quantum + electronic noise")
        self.noise_check.setChecked(True)
        self.mtf_check = QtWidgets.QCheckBox("Detector MTF blur")
        self.mtf_check.setChecked(True)
        self.postproc_check = QtWidgets.QCheckBox("Cosmetic post-processing")
        self.postproc_check.setChecked(True)
        warn = QtWidgets.QLabel("post-processing is non-physical / appearance only")
        from xraysim.gui.theme import set_label_role

        set_label_role(warn, "warning")
        self.scatter_check = QtWidgets.QCheckBox("Approximate scatter (kernel)")
        self.scatter_check.setChecked(False)
        self.scatter_check.setToolTip(
            "Optional kernel-superposition scatter; approximate, not transport."
        )
        self.subsamples_spin = QtWidgets.QSpinBox()
        self.subsamples_spin.setRange(1, 4)
        self.subsamples_spin.setValue(1)
        self.subsamples_spin.setToolTip("NxN stratified pixel supersampling")
        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.setValue(0)
        self.focal_mode_combo = QtWidgets.QComboBox()
        self.focal_mode_combo.addItems(["fast", "accurate"])
        render_button = QtWidgets.QPushButton("Render (full quality)")
        render_button.clicked.connect(self.renderRequested.emit)
        render_rollout.body.addRow(self.noise_check)
        render_rollout.body.addRow(self.mtf_check)
        render_rollout.body.addRow(self.postproc_check)
        render_rollout.body.addRow(warn)
        render_rollout.body.addRow(self.scatter_check)
        render_rollout.body.addRow("Subsamples", self.subsamples_spin)
        render_rollout.body.addRow("Noise seed", self.seed_spin)
        render_rollout.body.addRow("Focal spot mode", self.focal_mode_combo)
        render_rollout.body.addRow(render_button)
        layout.addWidget(render_rollout)

        layout.addStretch(1)

        # Default scene is CHEST_PA; mirror that into the widgets without rewriting the scene.
        self._updating = True
        try:
            self.preset_combo.setCurrentText("CHEST_PA")
            self._fill_technique_widgets(TECHNIQUES["CHEST_PA"])
        finally:
            self._updating = False
        return _scroll_page(inner)

    # ------------------------------------------------------------------ binding
    def _euler_for(self, node_id: str, rotation: np.ndarray) -> tuple[float, float, float]:
        """Rotation as XYZ Euler *degrees*, continuous with what was last shown.

        The stored angles are only a display hint: the node's quaternion stays the single
        source of truth, and a rotation applied elsewhere (a gizmo drag, an undo) is picked
        up because the branch is re-solved against the hint rather than trusted blindly.
        """
        hint = self._euler_deg.get(node_id, (0.0, 0.0, 0.0))
        reference = (math.radians(hint[0]), math.radians(hint[1]), math.radians(hint[2]))
        rx, ry, rz = quat_to_euler_xyz_near(rotation, reference)
        degrees = (math.degrees(rx), math.degrees(ry), math.degrees(rz))
        self._euler_deg[node_id] = degrees
        return degrees

    def set_node(self, node_id: str | None) -> None:
        """Bind the Modify tab to a node."""
        self.node_id = node_id
        node = self.scene.get(node_id) if node_id else None
        self._updating = True
        try:
            property_rollouts = (
                self.transform_rollout,
                self.material_rollout,
                self.priority_rollout,
                self.flags_rollout,
                self.health_rollout,
            )
            if node is None:
                # Hide the whole stack rather than leaving the last selection's values
                # on screen, which reads as "these apply to nothing in particular".
                self.name_label.setText("(no selection)")
                for rollout in property_rollouts:
                    rollout.setVisible(False)
                return
            for rollout in property_rollouts:
                rollout.setVisible(True)
            self.name_label.setText(f"{node.name}  [{node.kind.value}]")

            t = node.transform
            for spin, value in zip(self.pos_spins, t.translation):
                spin.setValue(float(value))
            for spin, value in zip(
                self.rot_spins, self._euler_for(node.node_id, t.rotation)
            ):
                spin.setValue(float(value))
            for spin, value in zip(self.scale_spins, t.scale):
                spin.setValue(float(value))

            self.material_rollout.setVisible(isinstance(node, MeshNode))
            if isinstance(node, MeshNode):
                material = self.scene.materials[node.material_index]
                index = self.material_combo.findText(material.name)
                if index >= 0:
                    self.material_combo.setCurrentIndex(index)
                self.density_label.setText(f"{material.density:.4f} g/cm3")

            self.priority_spin.setValue(node.priority)
            self.visible_check.setChecked(node.visible)
            self.renderable_check.setChecked(node.renderable)

            health = getattr(node, "health", None)
            self.health_rollout.setVisible(health is not None)
            if health is not None:
                from xraysim.gui.theme import set_label_role

                self.health_label.setText(health.summary())
                set_label_role(self.health_label, health.severity)

        finally:
            self._updating = False

    def refresh_beam_quality(self) -> None:
        """Recompute and display HVL and related numbers (section 4.2)."""
        node = self.scene.source_node
        if node is None or node.source is None:
            return
        from xraysim.spectra.hvl import beam_quality

        q = beam_quality(node.source.spectrum())
        self.quality_label.setText(
            f"HVL1  {q.hvl1_mm_al:7.3f} mm Al\n"
            f"HVL2  {q.hvl2_mm_al:7.3f} mm Al\n"
            f"HC    {q.homogeneity_coefficient:7.3f}\n"
            f"<E>   {q.mean_energy_kev:7.2f} keV\n"
            f"Kair  {q.air_kerma_ugy:7.2f} uGy @1 m"
        )

    # ------------------------------------------------------------------ actions
    def _apply_transform(self) -> None:
        """Numeric transform entry (section 10.3)."""
        if self._updating or not self.node_id:
            return
        from xraysim.core.transform import Transform

        node = self.scene.get(self.node_id)
        if node is None:
            return
        rx, ry, rz = (s.value() for s in self.rot_spins)
        transform = Transform(
            translation=np.array([s.value() for s in self.pos_spins]),
            rotation=quat_from_euler_xyz(
                math.radians(rx), math.radians(ry), math.radians(rz)
            ),
            scale=np.array([s.value() for s in self.scale_spins]),
        )
        # Typed angles win over any decomposition of the quaternion they produced.
        self._euler_deg[self.node_id] = (rx, ry, rz)
        self.stack.execute(TransformCommand(self.node_id, transform))
        self.sceneEdited.emit()

    def _apply_material(self, name: str) -> None:
        """Material assignment."""
        if self._updating or not self.node_id or not name:
            return
        node = self.scene.get(self.node_id)
        if not isinstance(node, MeshNode):
            return
        self.stack.execute(SetMaterialCommand(self.node_id, name))
        self.density_label.setText(
            f"{self.scene.materials[node.material_index].density:.4f} g/cm3"
        )
        self.sceneEdited.emit()

    def _apply_priority(self, value: int) -> None:
        """Overlap priority."""
        if self._updating or not self.node_id:
            return
        self.stack.execute(SetPriorityCommand(self.node_id, value))
        self.sceneEdited.emit()

    def _apply_flags(self) -> None:
        """Visibility and renderability."""
        if self._updating or not self.node_id:
            return
        from xraysim.core.commands import SetVisibilityCommand

        node = self.scene.get(self.node_id)
        if node is None:
            return
        if node.visible != self.visible_check.isChecked():
            self.stack.execute(
                SetVisibilityCommand(self.node_id, self.visible_check.isChecked())
            )
        if node.renderable != self.renderable_check.isChecked():
            self.stack.execute(
                SetAttributeCommand(
                    self.node_id, "renderable", self.renderable_check.isChecked(),
                    ChangeKind.OBJECT_VISIBILITY,
                )
            )
        self.sceneEdited.emit()

    def _apply_source(self) -> None:
        """Technique factors -- these invalidate only the spectral pass (section 7.3)."""
        if self._updating:
            return
        node = self.scene.source_node
        if node is None or node.source is None:
            return
        from xraysim.spectra.filtration import Filter

        source = node.source
        source.kvp = self.kvp_spin.value()
        source.mas = self.mas_spin.value()
        source.inherent_filtration_mm_al = self.al_spin.value()
        source.added_filters = (
            [Filter("Copper", self.cu_spin.value())] if self.cu_spin.value() > 0 else []
        )
        source.heel_enabled = self.heel_check.isChecked()
        source.invalidate()

        from xraysim.core.events import SceneChanged

        self.scene.changed.emit(SceneChanged(ChangeKind.SOURCE_SPECTRUM))
        self.refresh_beam_quality()
        self.sceneEdited.emit()

    def render_settings(self) -> RenderSettings:
        """Build :class:`~xraysim.api.facade.RenderSettings` from the pipeline widgets."""
        from xraysim.api.facade import RenderSettings
        from xraysim.detector.scatter import KernelSuperpositionScatter, NoScatter

        return RenderSettings(
            aovs=("intensity", "lambda", "object_id"),
            subsamples=int(self.subsamples_spin.value()),
            resolution_scale=1.0,
            focal_spot_mode=self.focal_mode_combo.currentText(),
            seed=int(self.seed_spin.value()),
            apply_noise=self.noise_check.isChecked(),
            apply_mtf=self.mtf_check.isChecked(),
            apply_postproc=self.postproc_check.isChecked(),
            scatter_model=(
                KernelSuperpositionScatter()
                if self.scatter_check.isChecked()
                else NoScatter()
            ),
        )

    def aec_target_ugy(self) -> float:
        """Detector air-kerma target used by Auto Exposure."""
        return float(self.aec_spin.value())

    def _mark_technique_custom(self, *_args: object) -> None:
        """Named presets no longer match once the user edits a technique-linked field."""
        if self._updating:
            return
        if self.preset_combo.currentText() != "Custom":
            self._updating = True
            try:
                self.preset_combo.setCurrentText("Custom")
                self.preset_notes.setText("")
            finally:
                self._updating = False

    def _on_technique_source_changed(self, *_args: object) -> None:
        """Source spin/check edits: write the scene and leave the named preset."""
        if self._updating:
            return
        self._mark_technique_custom()
        self._apply_source()

    def _on_focal_changed(self, *_args: object) -> None:
        """Replace the source focal spot from the combo."""
        if self._updating:
            return
        self._mark_technique_custom()
        node = self.scene.source_node
        if node is None or node.source is None:
            return
        from xraysim.core.events import SceneChanged
        from xraysim.source.focal_spot import focal_spot_preset

        node.source.focal_spot = focal_spot_preset(self.focal_combo.currentText())
        node.source.invalidate()
        self.scene.changed.emit(SceneChanged(ChangeKind.SOURCE_SPECTRUM))
        self.sceneEdited.emit()

    def _on_sid_changed(self, *_args: object) -> None:
        """SID edits update collimation reference distance; placement is still explicit."""
        if self._updating:
            return
        self._mark_technique_custom()
        node = self.scene.source_node
        if node is None or node.source is None:
            return
        from dataclasses import replace

        from xraysim.core.events import SceneChanged

        node.source.collimation = replace(
            node.source.collimation,
            reference_distance_mm=self.sid_spin.value(),
        )
        self.scene.changed.emit(SceneChanged(ChangeKind.SOURCE_POSITION))
        self.sceneEdited.emit()

    def _on_field_changed(self, *_args: object) -> None:
        """Collimated field size at the SID reference plane."""
        if self._updating:
            return
        self._mark_technique_custom()
        node = self.scene.source_node
        if node is None or node.source is None:
            return
        from dataclasses import replace

        from xraysim.core.events import SceneChanged

        node.source.collimation = replace(
            node.source.collimation,
            width_mm=self.field_w_spin.value(),
            height_mm=self.field_h_spin.value(),
            reference_distance_mm=self.sid_spin.value(),
        )
        self.scene.changed.emit(SceneChanged(ChangeKind.SOURCE_SPECTRUM))
        self.sceneEdited.emit()

    def _on_grid_changed(self, *_args: object) -> None:
        """Anti-scatter grid on the active detector."""
        if self._updating:
            return
        self._mark_technique_custom()
        detector_node = self.scene.detector_node
        if detector_node is None or detector_node.detector is None:
            return
        from xraysim.core.events import SceneChanged
        from xraysim.detector.grid import grid_preset

        detector_node.detector.grid = grid_preset(self.grid_combo.currentText())
        self.scene.changed.emit(SceneChanged(ChangeKind.DETECTOR_RESPONSE))
        self.sceneEdited.emit()

    def _on_detector_changed(self, *_args: object) -> None:
        """Swap the flat-panel configuration; preserve pixel count and current grid."""
        if self._updating:
            return
        detector_node = self.scene.detector_node
        if detector_node is None or detector_node.detector is None:
            return
        from xraysim.api.presets import DETECTORS
        from xraysim.core.events import SceneChanged
        from xraysim.detector.grid import grid_preset

        old = detector_node.detector
        pixels = old.geometry.pixels
        grid_name = self.grid_combo.currentText()
        new_detector = DETECTORS[self.detector_combo.currentText()].make()
        new_detector.geometry.pixels = pixels
        new_detector.grid = grid_preset(grid_name)
        detector_node.detector = new_detector
        self.scene.changed.emit(SceneChanged(ChangeKind.DETECTOR_GEOMETRY))
        self.sceneEdited.emit()

    def _fill_technique_widgets(self, preset: object) -> None:
        """Push a :class:`~xraysim.api.presets.TechniquePreset` into the technique widgets."""
        from xraysim.api.presets import TechniquePreset

        assert isinstance(preset, TechniquePreset)
        self.kvp_spin.setValue(preset.kvp)
        self.mas_spin.setValue(preset.mas)
        self.al_spin.setValue(preset.inherent_filtration_mm_al)
        self.cu_spin.setValue(
            next((t for m, t in preset.added_filters if m == "Copper"), 0.0)
        )
        index = self.focal_combo.findText(preset.focal_spot)
        if index >= 0:
            self.focal_combo.setCurrentIndex(index)
        self.sid_spin.setValue(preset.sid_mm)
        view_index = self.view_combo.findText(preset.view)
        if view_index >= 0:
            self.view_combo.setCurrentIndex(view_index)
        self.field_w_spin.setValue(preset.field_mm[0])
        self.field_h_spin.setValue(preset.field_mm[1])
        grid_index = self.grid_combo.findText(preset.grid)
        if grid_index >= 0:
            self.grid_combo.setCurrentIndex(grid_index)
        self.aec_spin.setValue(preset.target_detector_kerma_ugy)
        self.heel_check.setChecked(True)
        self.preset_notes.setText(preset.notes or preset.name)

    def _on_technique_selected(self, name: str) -> None:
        """Selecting a named technique applies it; Custom leaves widgets alone."""
        if self._updating or not name or name == "Custom":
            return
        self._apply_technique(name)

    def _apply_technique(self, name: str | None = None) -> None:
        """Apply a named clinical preset (section 4.3)."""
        from xraysim.api.presets import TECHNIQUES
        from xraysim.detector.grid import grid_preset

        key = name or self.preset_combo.currentText()
        if key == "Custom" or key not in TECHNIQUES:
            return
        preset = TECHNIQUES[key]
        source_node = self.scene.source_node
        detector_node = self.scene.detector_node
        if source_node is None or detector_node is None:
            return
        source_node.source = preset.make_source()
        if detector_node.detector is not None:
            detector_node.detector.grid = grid_preset(preset.grid)

        self._updating = True
        try:
            if self.preset_combo.currentText() != key:
                self.preset_combo.setCurrentText(key)
            self._fill_technique_widgets(preset)
        finally:
            self._updating = False

        self._place_geometry()
        self.refresh_beam_quality()

    def _place_geometry(self) -> None:
        """Position the source and detector for the chosen view."""
        try:
            self.scene.place_source_detector(
                sid=self.sid_spin.value(), view=self.view_combo.currentText()
            )
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot place geometry", str(exc))
            return
        node = self.scene.source_node
        if node is not None and node.source is not None:
            from dataclasses import replace

            node.source.collimation = replace(
                node.source.collimation,
                width_mm=self.field_w_spin.value(),
                height_mm=self.field_h_spin.value(),
                reference_distance_mm=self.sid_spin.value(),
            )
        self.sceneEdited.emit()
