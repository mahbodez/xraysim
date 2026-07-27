"""Material Editor dock (specification section 3.4).

Requirements from section 3.4, all mandatory because this is a research tool and the
physics must be inspectable:

* plot ``(mu/rho)(E)`` and ``mu(E)`` on log axes
* overlay the current source spectrum
* display HVL in Al, effective Z, electron density, and attenuation at the spectrum's
  mean energy

Composition is user-editable, and editing it invalidates only the spectral pass while
editing density invalidates the geometry pass (section 7.3) -- the two go through
separate commands so that distinction survives into the render cache.

The material list is a drag source: a material can be dropped straight onto an object
in the viewport or on a row in the Scene Explorer, which is far quicker than selecting
the object and hunting for the combo box in the Modify panel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.units import ENERGY_GRID_KEV
from xraysim.gui import MATERIAL_MIME_TYPE
from xraysim.materials.material import CompositionError, Material
from xraysim.materials.presets import preset_names

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.commands import CommandStack
    from xraysim.core.scene import Scene

SWATCH_PX = 14


def material_mime_data(name: str) -> QtCore.QMimeData:
    """Drag payload carrying a material name."""
    mime = QtCore.QMimeData()
    mime.setData(MATERIAL_MIME_TYPE, name.encode("utf-8"))
    mime.setText(name)
    return mime


class MaterialList(QtWidgets.QListWidget):
    """The scene's material table, draggable onto objects."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.DragOnly)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setIconSize(QtCore.QSize(SWATCH_PX, SWATCH_PX))
        self.setToolTip("Drag a material onto an object in the viewport or Scene Explorer")

    def startDrag(self, supported: QtCore.Qt.DropAction) -> None:
        """Start a drag carrying the selected material's name."""
        item = self.currentItem()
        if item is None:
            return
        drag = QtGui.QDrag(self)
        drag.setMimeData(material_mime_data(item.text()))
        icon = item.icon()
        if not icon.isNull():
            drag.setPixmap(icon.pixmap(SWATCH_PX * 2, SWATCH_PX * 2))
        drag.exec(QtCore.Qt.DropAction.CopyAction)


def _swatch(color: tuple[float, float, float]) -> QtGui.QIcon:
    """A solid colour chip matching the object's viewport colour."""
    pixmap = QtGui.QPixmap(SWATCH_PX, SWATCH_PX)
    pixmap.fill(
        QtGui.QColor.fromRgbF(
            float(np.clip(color[0], 0.0, 1.0)),
            float(np.clip(color[1], 0.0, 1.0)),
            float(np.clip(color[2], 0.0, 1.0)),
        )
    )
    return QtGui.QIcon(pixmap)


class MaterialEditor(QtWidgets.QWidget):
    """Inspect and edit materials, with attenuation plots."""

    materialChanged = QtCore.Signal()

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

        top = QtWidgets.QHBoxLayout()
        self.combo = QtWidgets.QComboBox()
        self.combo.currentIndexChanged.connect(self._on_select)
        top.addWidget(QtWidgets.QLabel("Material"))
        top.addWidget(self.combo, 1)
        add_button = QtWidgets.QPushButton("Add preset...")
        add_button.clicked.connect(self._add_preset)
        top.addWidget(add_button)
        layout.addLayout(top)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        splitter.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )

        self.list = MaterialList()
        self.list.setMaximumHeight(160)
        self.list.currentRowChanged.connect(self._on_list_row)
        splitter.addWidget(self.list)

        self.plot = self._build_plot()
        splitter.addWidget(self.plot)

        lower = QtWidgets.QWidget()
        lower_layout = QtWidgets.QHBoxLayout(lower)
        lower_layout.setContentsMargins(0, 0, 0, 0)

        comp_box = QtWidgets.QGroupBox("Composition (mass fractions)")
        comp_layout = QtWidgets.QVBoxLayout(comp_box)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Element", "Mass fraction"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.setMinimumHeight(150)
        comp_layout.addWidget(self.table)

        density_row = QtWidgets.QHBoxLayout()
        density_row.addWidget(QtWidgets.QLabel("Density (g/cm3)"))
        self.density_spin = QtWidgets.QDoubleSpinBox()
        self.density_spin.setRange(0.0, 25.0)
        self.density_spin.setDecimals(5)
        self.density_spin.setSingleStep(0.01)
        self.density_spin.setKeyboardTracking(False)
        density_row.addWidget(self.density_spin)
        comp_layout.addLayout(density_row)

        buttons = QtWidgets.QHBoxLayout()
        apply_comp = QtWidgets.QPushButton("Apply composition")
        apply_comp.setToolTip("Invalidates the spectral pass only (section 7.3)")
        apply_comp.clicked.connect(self._apply_composition)
        apply_density = QtWidgets.QPushButton("Apply density")
        apply_density.setToolTip("Invalidates the geometry pass (section 7.3)")
        apply_density.clicked.connect(self._apply_density)
        buttons.addWidget(apply_comp)
        buttons.addWidget(apply_density)
        comp_layout.addLayout(buttons)
        lower_layout.addWidget(comp_box, 1)

        derived_box = QtWidgets.QGroupBox("Derived quantities")
        derived_layout = QtWidgets.QVBoxLayout(derived_box)
        self.derived = QtWidgets.QPlainTextEdit()
        self.derived.setReadOnly(True)
        self.derived.setStyleSheet("font-family: monospace; font-size: 11px;")
        derived_layout.addWidget(self.derived)
        lower_layout.addWidget(derived_box, 1)

        splitter.addWidget(lower)
        splitter.setSizes([110, 300, 240])
        layout.addWidget(splitter, 1)

        self.refresh()

    def _build_plot(self) -> QtWidgets.QWidget:
        """Log-log attenuation plot with the spectrum overlaid."""
        import pyqtgraph as pg

        pg.setConfigOptions(antialias=True, background="#2a2a2a", foreground="#c8c8c8")
        widget = pg.PlotWidget()
        widget.setLogMode(x=True, y=True)
        widget.setLabel("bottom", "Energy", units="keV")
        widget.setLabel("left", "Attenuation")
        widget.addLegend()
        widget.showGrid(x=True, y=True, alpha=0.3)

        self._curve_mu_rho = widget.plot(pen=pg.mkPen("#4a90d9", width=2), name="mu/rho [cm2/g]")
        self._curve_mu = widget.plot(
            pen=pg.mkPen("#d9a441", width=2, style=QtCore.Qt.PenStyle.DashLine),
            name="mu [1/cm]",
        )
        self._curve_spectrum = widget.plot(
            pen=pg.mkPen("#63b56a", width=1), name="spectrum (scaled)"
        )
        return widget

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        """Rebuild the material list, preserving the current selection."""
        self._updating = True
        try:
            current = self.combo.currentText()
            self.combo.clear()
            self.combo.addItems(self.scene.materials.names)
            index = self.combo.findText(current)
            self.combo.setCurrentIndex(max(index, 0))

            self.list.clear()
            for material in self.scene.materials:
                item = QtWidgets.QListWidgetItem(_swatch(material.color), material.name)
                item.setToolTip(f"{material.name}  --  {material.density:.4f} g/cm3")
                self.list.addItem(item)
            self.list.setCurrentRow(self.combo.currentIndex())
        finally:
            self._updating = False
        self._on_select()

    def _current_index(self) -> int:
        """Index of the selected material in the scene table."""
        return max(self.combo.currentIndex(), 0)

    def select_material(self, name: str) -> None:
        """Show a material by name, if the scene has it."""
        index = self.combo.findText(name)
        if index >= 0:
            self.combo.setCurrentIndex(index)

    def _on_list_row(self, row: int) -> None:
        """Keep the list and the combo box showing the same material."""
        if self._updating or row < 0:
            return
        self.combo.setCurrentIndex(row)

    def _on_select(self) -> None:
        """Populate the editors and plots for the selected material."""
        if not len(self.scene.materials):
            return
        material = self.scene.materials[self._current_index()]
        if not self._updating and self.list.currentRow() != self._current_index():
            self.list.setCurrentRow(self._current_index())

        self._updating = True
        try:
            self.table.setRowCount(len(material.composition))
            for row, (symbol, fraction) in enumerate(
                sorted(material.composition.items(), key=lambda kv: -kv[1])
            ):
                self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(symbol))
                self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(f"{fraction:.6f}"))
            self.density_spin.setValue(material.density)
        finally:
            self._updating = False

        self._update_plot(material)
        self._update_derived(material)

    def _update_plot(self, material: Material) -> None:
        """Draw mu/rho, mu and the source spectrum."""
        energies = ENERGY_GRID_KEV
        self._curve_mu_rho.setData(energies, np.maximum(material.mu_over_rho, 1e-6))
        self._curve_mu.setData(energies, np.maximum(material.mu, 1e-6))

        node = self.scene.source_node
        if node is not None and node.source is not None:
            spectrum = node.source.spectrum()
            fluence = spectrum.fluence
            peak = float(fluence.max())
            if peak > 0:
                # Scale the spectrum into the plotted decade range so its shape and the
                # position of the K edges can be compared by eye.
                scaled = fluence / peak * float(np.max(material.mu_over_rho)) * 0.5
                self._curve_spectrum.setData(
                    spectrum.energies_kev, np.maximum(scaled, 1e-6)
                )

    def _update_derived(self, material: Material) -> None:
        """The section 3.4 derived-quantity readout."""
        from xraysim.spectra.hvl import half_value_layer

        lines = [
            f"name            {material.name}",
            f"density         {material.density:.5f} g/cm3",
            f"effective Z     {material.effective_z:.3f}",
            f"electrons/g     {material.electron_density_per_g:.4e}",
            f"electrons/cm3   {material.electron_density_per_cm3:.4e}",
        ]

        node = self.scene.source_node
        if node is not None and node.source is not None:
            spectrum = node.source.spectrum()
            mean_e = spectrum.mean_energy_kev
            mu_at_mean = material.mu_at(mean_e)
            lines += [
                "",
                f"spectrum <E>    {mean_e:.2f} keV",
                f"mu at <E>       {mu_at_mean:.5f} 1/cm",
                f"mu/rho at <E>   {mu_at_mean / max(material.density, 1e-9):.5f} cm2/g",
            ]
            try:
                hvl = half_value_layer(spectrum, "Aluminium", order=1)
                lines.append(f"beam HVL1       {hvl:.4f} mm Al")
                if material.density > 0:
                    own_hvl = half_value_layer(spectrum, material, order=1)
                    lines.append(f"HVL in material {own_hvl:.4f} mm")
            except (ValueError, ZeroDivisionError):
                lines.append("beam HVL1       n/a")

        if material.source:
            lines += ["", "provenance:", *_wrap(material.source, 34)]
        self.derived.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------ editing
    def _read_composition(self) -> dict[str, float]:
        """Parse the composition table."""
        composition: dict[str, float] = {}
        for row in range(self.table.rowCount()):
            symbol_item = self.table.item(row, 0)
            fraction_item = self.table.item(row, 1)
            if symbol_item is None or fraction_item is None:
                continue
            symbol = symbol_item.text().strip()
            if not symbol:
                continue
            try:
                composition[symbol] = float(fraction_item.text())
            except ValueError as exc:
                raise CompositionError(
                    f"row {row + 1}: {fraction_item.text()!r} is not a number"
                ) from exc
        return composition

    def _apply_composition(self) -> None:
        """Apply a composition edit -- spectral pass only (section 7.3)."""
        from xraysim.core.commands import EditMaterialCommand

        try:
            composition = self._read_composition()
            total = sum(composition.values())
            if abs(total - 1.0) > 1e-6:
                answer = QtWidgets.QMessageBox.question(
                    self, "Normalise composition?",
                    f"Mass fractions sum to {total:.6f}, not 1.\n\nNormalise them?",
                )
                if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                    return
                composition = {k: v / total for k, v in composition.items()}
            self.stack.execute(
                EditMaterialCommand(index=self._current_index(), composition=composition)
            )
        except (CompositionError, KeyError) as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid composition", str(exc))
            return
        self._on_select()
        self.materialChanged.emit()

    def _apply_density(self) -> None:
        """Apply a density edit -- geometry pass (section 7.3)."""
        from xraysim.core.commands import EditMaterialCommand

        self.stack.execute(
            EditMaterialCommand(index=self._current_index(), density=self.density_spin.value())
        )
        self._on_select()
        self.materialChanged.emit()

    def _add_preset(self) -> None:
        """Add a shipped preset to the scene material table."""
        name, ok = QtWidgets.QInputDialog.getItem(
            self, "Add material", "Preset:", preset_names(), 0, False
        )
        if not ok or not name:
            return
        self.scene.materials.add_preset(name)
        self.refresh()
        self.materialChanged.emit()


def _wrap(text: str, width: int) -> list[str]:
    """Naive word wrap for the provenance block."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append("  " + current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append("  " + current)
    return lines
