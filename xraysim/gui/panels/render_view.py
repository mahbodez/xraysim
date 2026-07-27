"""X-ray Render View dock and Mesh Health / Log panels (specification section 10.2)."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.nodes import MeshNode
from xraysim.gui.widgets.numeric import ScrubSlider

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.core.scene import Scene


class RenderView(QtWidgets.QWidget):
    """Displays the rendered radiograph with window/level and AOV selection."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._result: Any = None
        self._data: np.ndarray | None = None
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        controls = QtWidgets.QHBoxLayout()
        self.aov_combo = QtWidgets.QComboBox()
        self.aov_combo.addItems(
            ["intensity", "intensity_raw", "lambda", "depth_first", "object_id",
             "mean_energy", "overflow", "path_length"]
        )
        self.aov_combo.currentTextChanged.connect(self._redraw)
        controls.addWidget(QtWidgets.QLabel("AOV"))
        controls.addWidget(self.aov_combo)

        # Scrub sliders rather than QSlider handles: the same drag/type/expression
        # interaction as every other numeric field, and a radiologist can type an exact
        # window instead of hunting for it with a 100-step handle.
        self.window_slider = ScrubSlider(
            1.0, 100.0, value=100.0, decimals=0, unit="%", default=100.0
        )
        self.window_slider.setToolTip("Window width, as a percentage of the displayed range")
        self.window_slider.valueChanged.connect(self._redraw)
        self.level_slider = ScrubSlider(
            0.0, 100.0, value=50.0, decimals=0, unit="%", default=50.0
        )
        self.level_slider.setToolTip("Window level, as a percentage of the displayed range")
        self.level_slider.valueChanged.connect(self._redraw)
        controls.addWidget(QtWidgets.QLabel("W"))
        controls.addWidget(self.window_slider, 1)
        controls.addWidget(QtWidgets.QLabel("L"))
        controls.addWidget(self.level_slider, 1)

        self.invert_check = QtWidgets.QCheckBox("Invert")
        self.invert_check.toggled.connect(self._redraw)
        controls.addWidget(self.invert_check)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.label = QtWidgets.QLabel("No render yet.")
        self.label.setObjectName("xrayImage")
        self.label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.label.setMinimumSize(256, 256)
        self.label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored
        )
        layout.addWidget(self.label, 1)

        self.status = QtWidgets.QLabel("")
        from xraysim.gui.theme import set_label_role

        set_label_role(self.status, "muted", mono=True)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def set_result(self, result: Any) -> None:
        """Display a new render result."""
        self._result = result
        timing = result.sidecar.get("timing_seconds", {})
        overflow = result.aovs.overflow_count
        parts = [
            f"{result.shape[1]}x{result.shape[0]}",
            f"geom {timing.get('geometry_pass', 0) * 1e3:.0f} ms",
            f"spec {timing.get('spectral_pass', 0) * 1e3:.0f} ms",
            f"det+post {timing.get('detector_and_post', 0) * 1e3:.0f} ms",
        ]
        if overflow:
            parts.append(f"WARNING: {overflow} overflow px")
        self.status.setText("  |  ".join(parts))
        from xraysim.gui.theme import set_label_role

        set_label_role(self.status, "error" if overflow else "muted", mono=True)
        self._redraw()

    def _redraw(self) -> None:
        """Re-apply window/level and repaint."""
        if self._result is None:
            return
        name = self.aov_combo.currentText()
        try:
            data = np.asarray(self._result[name], dtype=np.float64)
        except KeyError:
            self.label.setText(f"AOV {name!r} not available for this render")
            return
        if data.ndim == 3:
            data = data.sum(axis=2)
        self._data = data

        lo, hi = np.percentile(data, [0.5, 99.5])
        if hi - lo < 1e-12:
            hi = lo + 1.0
        span = (hi - lo) * self.window_slider.value() / 100.0
        centre = lo + (hi - lo) * self.level_slider.value() / 100.0
        low = centre - span / 2
        normalised = np.clip((data - low) / max(span, 1e-12), 0.0, 1.0)
        if self.invert_check.isChecked():
            normalised = 1.0 - normalised

        image8 = (normalised * 255).astype(np.uint8)
        h, w = image8.shape
        qimage = QtGui.QImage(image8.tobytes(), w, h, w, QtGui.QImage.Format.Format_Grayscale8)
        pixmap = QtGui.QPixmap.fromImage(qimage).scaled(
            self.label.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        self.label.setPixmap(pixmap)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Rescale the displayed image on resize."""
        super().resizeEvent(event)
        self._redraw()


class MeshHealthPanel(QtWidgets.QWidget):
    """Per-object mesh health report (specification section 6.2)."""

    def __init__(self, scene: Scene, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.scene = scene
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Object", "Watertight", "Components", "Boundary", "Self-int", "Volume mm3", "Tris"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAlternatingRowColors(True)
        self.table.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self.table, 1)

        self.notes = QtWidgets.QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setMaximumHeight(110)
        font = self.notes.font()
        font.setFamily("Consolas")
        font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        font.setPointSize(10)
        self.notes.setFont(font)
        layout.addWidget(self.notes)

        self.table.itemSelectionChanged.connect(self._show_notes)
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the table from the scene."""
        meshes = [n for n in self.scene if isinstance(n, MeshNode)]
        self.table.setRowCount(len(meshes))
        for row, node in enumerate(meshes):
            health = node.health
            values = (
                node.name,
                "yes" if getattr(health, "watertight", False) else "NO",
                str(getattr(health, "n_components", "-")),
                str(getattr(health, "n_boundary_edges", "-")),
                "?" if getattr(health, "n_self_intersections", -1) < 0
                else str(health.n_self_intersections),
                f"{getattr(health, 'volume_mm3', 0.0):.1f}",
                str(node.n_triangles),
            )
            for col, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                if col == 1 and value == "NO":
                    from xraysim.gui.theme import current_colors

                    item.setForeground(
                        QtGui.QBrush(QtGui.QColor(current_colors()["error"]))
                    )
                self.table.setItem(row, col, item)
            self.table.item(row, 0).setData(QtCore.Qt.ItemDataRole.UserRole, node.node_id)

    def _show_notes(self) -> None:
        """Show the repair log and notes for the selected mesh."""
        items = self.table.selectedItems()
        if not items:
            return
        node_id = self.table.item(items[0].row(), 0).data(QtCore.Qt.ItemDataRole.UserRole)
        node = self.scene.get(str(node_id))
        health = getattr(node, "health", None)
        if health is None:
            self.notes.setPlainText("no health report")
            return
        lines = [health.summary(), ""]
        if health.repairs_applied:
            lines += ["repairs applied:", *(f"  - {r}" for r in health.repairs_applied)]
        if health.notes:
            lines += ["notes:", *(f"  - {n}" for n in health.notes)]
        self.notes.setPlainText("\n".join(lines))


class LogPanel(QtWidgets.QPlainTextEdit):
    """Dockable log view fed by the ``xraysim`` logger."""

    appendLine = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(2000)
        font = self.font()
        font.setFamily("Consolas")
        font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        font.setPointSize(10)
        self.setFont(font)
        self.appendLine.connect(self.appendPlainText)
        self._install_handler()

    def _install_handler(self) -> None:
        """Route the xraysim logger into this widget.

        Uses a queued signal so log records emitted on the render worker thread reach the
        widget on the UI thread -- section 7.4 forbids blocking the Qt event loop, and
        touching a widget from a worker is the other half of that rule.
        """
        import logging

        panel = self

        class Handler(logging.Handler):
            """Forwards records to the panel via a queued signal."""

            def emit(self, record: logging.LogRecord) -> None:
                # The widget may already be destroyed during shutdown.
                with contextlib.suppress(RuntimeError):
                    panel.appendLine.emit(self.format(record))

        handler = Handler()
        handler.setFormatter(logging.Formatter("%(levelname)-7s %(name)-26s %(message)s"))
        logging.getLogger("xraysim").addHandler(handler)
