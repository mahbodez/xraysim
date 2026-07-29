"""The Preferences dialog -- generated from the schema (spec v2 sections 5.2 and 5.6).

There is no hand-written row in this file. Every editor is built from a
:class:`~xraysim.core.settings.spec.FieldSpec`: its type decides the widget, its range and
unit configure it, its tooltip is its tooltip, and its category places it in the tree. A
setting added to ``core/settings/schema.py`` appears here with no change at all.

That is the whole point. A hand-written settings dialog drifts out of sync with the
config it edits -- a renamed key keeps a row that writes nowhere, a new option ships with
no way to reach it -- and the drift is invisible until someone complains. A generated one
cannot drift.

The few settings that genuinely need a custom editor (transfer function, keymap, colour)
declare ``widget=`` in the schema and are routed to a registered factory here.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.core.logging_config import get_logger
from xraysim.core.settings import (
    FieldSpec,
    Keymap,
    KeymapConflictError,
    Kind,
    Layer,
    SettingsStore,
    config_dir,
    keymap,
    preferences_path,
    save_preferences,
    settings,
)
from xraysim.core.volume_lut import TissueBand
from xraysim.gui.widgets.numeric import IntSpin, NumericField, ScrubSlider

__all__ = [
    "MODIFIED_MARKER",
    "LUTBandEditor",
    "PreferencesDialog",
    "open_preferences",
]

logger = get_logger(__name__)

MODIFIED_MARKER = "●"
"""Dot shown beside a setting the user has changed from its default (section 5.6)."""

RESET_GLYPH = "↺"
"""Per-field "reset to default" button."""

EditorFactory = Callable[[FieldSpec, Any], QtWidgets.QWidget]


class PreferencesDialog(QtWidgets.QDialog):
    """Category tree, generated field pages, search, and a keymap editor."""

    def __init__(
        self,
        store: SettingsStore | None = None,
        key_map: Keymap | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.store = store if store is not None else settings()
        self.keymap = key_map if key_map is not None else keymap()
        self.setWindowTitle("Preferences")
        self.resize(920, 640)

        self._editors: dict[str, QtWidgets.QWidget] = {}
        self._rows: dict[str, QtWidgets.QWidget] = {}
        self._labels: dict[str, QtWidgets.QLabel] = {}
        self._pages: dict[str, QtWidgets.QWidget] = {}
        self._applying = False
        self._restart_needed: set[str] = set()

        self._build()
        self._populate()
        self._select_first_category()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        """Dialog chrome: search, tree, page stack, footer."""
        root = QtWidgets.QVBoxLayout(self)

        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText(
            "Search settings — matches labels, tooltips and dotted paths"
        )
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply_filter)
        root.addWidget(self.search)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumWidth(210)
        self.tree.currentItemChanged.connect(self._on_category_selected)
        splitter.addWidget(self.tree)

        self.stack = QtWidgets.QStackedWidget()
        splitter.addWidget(self.stack)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        self.restart_notice = QtWidgets.QLabel("")
        from xraysim.gui.theme import set_label_role

        set_label_role(self.restart_notice, "warning")
        self.restart_notice.setWordWrap(True)
        self.restart_notice.setVisible(False)
        root.addWidget(self.restart_notice)

        footer = QtWidgets.QHBoxLayout()
        reveal = QtWidgets.QPushButton("Reveal config file")
        reveal.setToolTip(str(preferences_path()))
        reveal.clicked.connect(self._reveal_config)
        export = QtWidgets.QPushButton("Export...")
        export.clicked.connect(self._export)
        import_button = QtWidgets.QPushButton("Import...")
        import_button.clicked.connect(self._import)
        footer.addWidget(reveal)
        footer.addWidget(export)
        footer.addWidget(import_button)
        footer.addStretch(1)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.accept)
        buttons.accepted.connect(self.accept)
        footer.addWidget(buttons)
        root.addLayout(footer)

    def _populate(self) -> None:
        """Build one page per category, in declaration order."""
        for category in self.store.categories():
            page = self._build_page(category)
            self._pages[category] = page
            self.stack.addWidget(page)
            self._add_category_item(category)

        keymap_page = KeymapEditor(self.keymap, self)
        self._pages["Keymap"] = keymap_page
        self.stack.addWidget(keymap_page)
        self._add_category_item("Keymap")
        self.tree.expandAll()

    def _add_category_item(self, category: str) -> None:
        """Insert ``A/B/C`` into the tree, creating intermediate nodes."""
        parts = category.split("/")
        parent: QtWidgets.QTreeWidgetItem | None = None
        for depth, part in enumerate(parts):
            path = "/".join(parts[: depth + 1])
            existing = self._find_item(parent, part)
            if existing is None:
                existing = QtWidgets.QTreeWidgetItem([part])
                existing.setData(0, QtCore.Qt.ItemDataRole.UserRole, path)
                if parent is None:
                    self.tree.addTopLevelItem(existing)
                else:
                    parent.addChild(existing)
            parent = existing

    def _find_item(
        self, parent: QtWidgets.QTreeWidgetItem | None, text: str
    ) -> QtWidgets.QTreeWidgetItem | None:
        """Existing child (or top-level item) with this label."""
        count = parent.childCount() if parent else self.tree.topLevelItemCount()
        for i in range(count):
            item = parent.child(i) if parent else self.tree.topLevelItem(i)
            if item is not None and item.text(0) == text:
                return item
        return None

    def _build_page(self, category: str) -> QtWidgets.QWidget:
        """One scrollable form of generated editors."""
        inner = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(10, 10, 10, 10)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel(f"<b>{category}</b>")
        header.addWidget(title)
        header.addStretch(1)
        reset_all = QtWidgets.QPushButton("Reset category")
        reset_all.setToolTip("Restore every setting on this page to its default")
        reset_all.clicked.connect(lambda _=False, c=category: self._reset_category(c))
        header.addWidget(reset_all)
        layout.addLayout(header)

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        layout.addLayout(form)

        for spec in self.store.specs.values():
            if spec.category != category:
                continue
            row = self._build_row(spec)
            label = QtWidgets.QLabel(spec.label)
            label.setToolTip(f"{spec.tooltip}\n\n{spec.path}".strip())
            label.setWordWrap(True)
            self._labels[spec.path] = label
            form.addRow(label, row)
            self._rows[spec.path] = row

        layout.addStretch(1)
        page = QtWidgets.QScrollArea()
        page.setWidgetResizable(True)
        page.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        page.setWidget(inner)
        return page

    def _build_row(self, spec: FieldSpec) -> QtWidgets.QWidget:
        """Editor plus the modified marker and the per-field reset."""
        container = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)

        editor = _make_editor(spec, self.store.get(spec.path))
        editor.setToolTip(spec.tooltip or spec.path)
        _connect_editor(editor, spec, self._on_editor_changed)
        self._editors[spec.path] = editor
        row.addWidget(editor, 1)

        marker = QtWidgets.QLabel("")
        marker.setObjectName(f"modified::{spec.path}")
        marker.setFixedWidth(10)
        marker.setToolTip("Changed from the default")
        row.addWidget(marker)

        reset = QtWidgets.QToolButton()
        reset.setText(RESET_GLYPH)
        reset.setToolTip("Reset this setting to its default")
        reset.clicked.connect(lambda _=False, p=spec.path: self._reset_field(p))
        row.addWidget(reset)

        if spec.requires_restart:
            note = QtWidgets.QLabel("restart")
            from xraysim.gui.theme import set_label_role

            set_label_role(note, "muted")
            note.setToolTip("Takes effect the next time xraysim starts")
            row.addWidget(note)

        self._update_marker(spec.path, marker)
        return container

    def _select_first_category(self) -> None:
        """Open on the first page so the dialog is never blank."""
        if self.tree.topLevelItemCount():
            self.tree.setCurrentItem(self.tree.topLevelItem(0))

    # ------------------------------------------------------------------ behaviour
    def _on_category_selected(
        self, item: QtWidgets.QTreeWidgetItem | None, _previous: object
    ) -> None:
        """Show the page for the selected leaf, if it has one."""
        if item is None:
            return
        path = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        page = self._pages.get(str(path))
        if page is not None:
            self.stack.setCurrentWidget(page)

    def _on_editor_changed(self, spec: FieldSpec, value: Any) -> None:
        """Write to the user layer and persist. Changes apply live (section 5.6)."""
        if self._applying:
            return
        try:
            self.store.set(spec.path, value, layer=Layer.USER)
        except Exception as exc:  # pragma: no cover - coercion already validated
            logger.warning("could not apply %s: %s", spec.path, exc)
            return
        save_preferences(self.store)
        self._refresh_markers()
        if spec.requires_restart:
            self._restart_needed.add(spec.label)
            self.restart_notice.setText(
                "Takes effect after a restart: " + ", ".join(sorted(self._restart_needed))
            )
            self.restart_notice.setVisible(True)

    def _reset_field(self, path: str) -> None:
        """Per-field reset (section 5.6)."""
        self.store.unset(path, Layer.USER)
        save_preferences(self.store)
        self._reload_editor(path)
        self._refresh_markers()

    def _reset_category(self, category: str) -> None:
        """Per-category reset, as one batch so subscribers see one burst."""
        paths = [p for p, s in self.store.specs.items() if s.category == category]
        with self.store.batch():
            for path in paths:
                self.store.unset(path, Layer.USER)
        save_preferences(self.store)
        for path in paths:
            self._reload_editor(path)
        self._refresh_markers()

    def _reload_editor(self, path: str) -> None:
        """Push the resolved value back into an editor without re-triggering a write."""
        editor = self._editors.get(path)
        if editor is None:
            return
        self._applying = True
        try:
            _set_editor_value(editor, self.store.spec(path), self.store.get(path))
        finally:
            self._applying = False

    def _refresh_markers(self) -> None:
        """Update the "modified" dots."""
        for path in self._editors:
            row = self._rows.get(path)
            if row is None:
                continue
            marker = row.findChild(QtWidgets.QLabel, f"modified::{path}")
            if marker is not None:
                self._update_marker(path, marker)

    def _update_marker(self, path: str, marker: QtWidgets.QLabel) -> None:
        """A dot when the user layer supplies this value."""
        modified = self.store.is_modified(path, Layer.USER)
        marker.setText(MODIFIED_MARKER if modified else "")
        from xraysim.gui.theme import set_label_role

        set_label_role(marker, "warning" if modified else "muted")

    def _apply_filter(self, query: str) -> None:
        """Search across labels, tooltips and dotted paths (section 5.6).

        Matching settings are shown on their own pages; categories with no match are
        hidden from the tree, so a search narrows the whole dialog rather than just
        highlighting rows on the page you happen to be on.
        """
        matches = {spec.path for spec in self.store.search(query)}
        categories_with_matches: set[str] = set()
        for path, row in self._rows.items():
            visible = path in matches
            row.setVisible(visible)
            label = self._labels.get(path)
            if label is not None:
                label.setVisible(visible)
            if visible:
                categories_with_matches.add(self.store.spec(path).category)

        def prune(item: QtWidgets.QTreeWidgetItem) -> bool:
            """Hide subtrees with nothing to show; returns True when kept."""
            path = str(item.data(0, QtCore.Qt.ItemDataRole.UserRole))
            keep = path == "Keymap" or any(
                c == path or c.startswith(f"{path}/") for c in categories_with_matches
            )
            for i in range(item.childCount()):
                child = item.child(i)
                if child is not None:
                    keep = prune(child) or keep
            item.setHidden(not keep)
            return keep

        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top is not None:
                prune(top)

    # ------------------------------------------------------------------ files
    def _reveal_config(self) -> None:
        """Open the config directory in the platform file manager."""
        directory = config_dir()
        directory.mkdir(parents=True, exist_ok=True)
        if not preferences_path().exists():
            save_preferences(self.store)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(directory)))
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            # Headless: openUrl silently does nothing, so say where the file is instead.
            QtWidgets.QMessageBox.information(
                self, "Configuration", f"Settings live in:\n{directory}"
            )

    def _export(self) -> None:
        """Write the current preference set to a file the user can share."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export preferences", "xraysim-preferences.json", "JSON (*.json)"
        )
        if path:
            save_preferences(self.store, Path(path))
            QtWidgets.QMessageBox.information(self, "Exported", f"Wrote {Path(path).name}")

    def _import(self) -> None:
        """Load a preference set, replacing the user layer."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import preferences", "", "JSON (*.json)"
        )
        if not path:
            return
        from xraysim.core.settings.storage import load_document

        document = load_document(Path(path), self.store.specs)
        with self.store.batch():
            self.store.clear_layer(Layer.USER)
            self.store.update(document.values, layer=Layer.USER)
        save_preferences(self.store)
        for setting_path in self._editors:
            self._reload_editor(setting_path)
        self._refresh_markers()


# --------------------------------------------------------------------------- editors
def _make_editor(spec: FieldSpec, value: Any) -> QtWidgets.QWidget:
    """Build the editor a declaration asks for."""
    custom = CUSTOM_EDITORS.get(spec.widget or "")
    if custom is not None:
        return custom(spec, value)

    if spec.kind is Kind.BOOL:
        box = QtWidgets.QCheckBox()
        box.setChecked(bool(value))
        return box

    if spec.kind is Kind.ENUM:
        combo = QtWidgets.QComboBox()
        labels = spec.choice_labels or spec.choices or ()
        for choice, label in zip(spec.choices or (), labels):
            combo.addItem(label, choice)
        index = combo.findData(value)
        combo.setCurrentIndex(max(index, 0))
        return combo

    if spec.kind is Kind.INT:
        return IntSpin(
            value=int(value),
            minimum=spec.minimum if spec.minimum is not None else -2**31,
            maximum=spec.maximum if spec.maximum is not None else 2**31 - 1,
            step=spec.step or 1.0,
            unit=spec.unit,
            logarithmic=spec.logarithmic,
            default=float(spec.default),
            settings_path=spec.path,
        )

    if spec.kind is Kind.FLOAT:
        bounded = spec.minimum is not None and spec.maximum is not None
        common: dict[str, Any] = {
            "value": float(value),
            "step": spec.step or 1.0,
            "decimals": spec.decimals,
            "unit": spec.unit,
            "logarithmic": spec.logarithmic,
            "default": float(spec.default),
            "settings_path": spec.path,
        }
        if bounded and not spec.logarithmic:
            return ScrubSlider(float(spec.minimum), float(spec.maximum), **common)
        return NumericField(
            minimum=spec.minimum if spec.minimum is not None else -1.0e12,
            maximum=spec.maximum if spec.maximum is not None else 1.0e12,
            **common,
        )

    if spec.kind is Kind.COLOR:
        return ColorButton(str(value))

    if spec.kind is Kind.VEC:
        return VectorEditor(spec, tuple(value))

    if spec.kind is Kind.PATH:
        return PathEditor(str(value))

    if spec.kind in (Kind.LIST, Kind.MAPPING):
        # No generic editor makes sense; these declare widget= or are shown read-only.
        note = QtWidgets.QLabel(f"{len(value)} entr{'y' if len(value) == 1 else 'ies'}")
        from xraysim.gui.theme import set_label_role

        set_label_role(note, "muted")
        note.setToolTip("Edited from its own panel, not from Preferences")
        return note

    line = QtWidgets.QLineEdit(str(value))
    return line


def _connect_editor(
    editor: QtWidgets.QWidget, spec: FieldSpec, on_change: Callable[[FieldSpec, Any], None]
) -> None:
    """Wire an editor's change signal to the store write."""
    if isinstance(editor, QtWidgets.QCheckBox):
        editor.toggled.connect(lambda v: on_change(spec, v))
    elif isinstance(editor, QtWidgets.QComboBox):
        editor.currentIndexChanged.connect(
            lambda _i: on_change(spec, editor.currentData())
        )
    elif isinstance(editor, NumericField):
        editor.valueChanged.connect(lambda v: on_change(spec, v))
    elif isinstance(editor, ColorButton):
        editor.colorChanged.connect(lambda v: on_change(spec, v))
    elif isinstance(editor, VectorEditor):
        editor.vectorChanged.connect(lambda v: on_change(spec, v))
    elif isinstance(editor, PathEditor):
        editor.pathChanged.connect(lambda v: on_change(spec, v))
    elif isinstance(editor, LUTBandEditor):
        editor.bandsChanged.connect(lambda v: on_change(spec, v))
    elif isinstance(editor, QtWidgets.QLineEdit):
        editor.editingFinished.connect(lambda: on_change(spec, editor.text()))


def _set_editor_value(editor: QtWidgets.QWidget, spec: FieldSpec, value: Any) -> None:
    """Push a value into an editor (used by reset and import)."""
    if isinstance(editor, QtWidgets.QCheckBox):
        editor.setChecked(bool(value))
    elif isinstance(editor, QtWidgets.QComboBox):
        editor.setCurrentIndex(max(editor.findData(value), 0))
    elif isinstance(editor, NumericField):
        editor.setValue(float(value))
    elif isinstance(editor, ColorButton):
        editor.set_color(str(value))
    elif isinstance(editor, VectorEditor):
        editor.set_vector(tuple(value))
    elif isinstance(editor, PathEditor):
        editor.set_path(str(value))
    elif isinstance(editor, LUTBandEditor):
        editor.set_bands(value)
    elif isinstance(editor, QtWidgets.QLineEdit):
        editor.setText(str(value))
    _ = spec


class ColorButton(QtWidgets.QPushButton):
    """A swatch that opens the platform colour picker."""

    colorChanged = QtCore.Signal(str)

    def __init__(self, color: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = color
        self.setFixedHeight(22)
        self.clicked.connect(self._pick)
        self.set_color(color)

    def set_color(self, color: str) -> None:
        """Set the swatch without emitting."""
        self._color = color
        self.setText(color)
        self.setStyleSheet(
            f"background-color: {color};"
            f"color: {'#000' if _is_light(color) else '#fff'};"
            "border: 1px solid #00000055; padding: 2px;"
        )

    def color(self) -> str:
        """Current ``#rrggbb``."""
        return self._color

    def _pick(self) -> None:
        chosen = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(self._color), self, "Choose colour"
        )
        if chosen.isValid():
            self.set_color(chosen.name())
            self.colorChanged.emit(chosen.name())


def _is_light(color: str) -> bool:
    """Rough perceptual test, so the swatch's own label stays readable."""
    qcolor = QtGui.QColor(color)
    return (
        0.299 * qcolor.red() + 0.587 * qcolor.green() + 0.114 * qcolor.blue()
    ) > 140.0


class VectorEditor(QtWidgets.QWidget):
    """A row of numeric fields for a fixed-length vector setting."""

    vectorChanged = QtCore.Signal(tuple)

    def __init__(
        self, spec: FieldSpec, value: tuple[float, ...],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.fields: list[NumericField] = []
        for component in value:
            field = NumericField(
                value=float(component),
                minimum=spec.minimum if spec.minimum is not None else -1.0e12,
                maximum=spec.maximum if spec.maximum is not None else 1.0e12,
                step=spec.step or 0.01,
                decimals=spec.decimals,
                unit=spec.unit,
            )
            field.valueChanged.connect(lambda _v: self.vectorChanged.emit(self.vector()))
            self.fields.append(field)
            layout.addWidget(field, 1)

    def vector(self) -> tuple[float, ...]:
        """Current components."""
        return tuple(f.value() for f in self.fields)

    def set_vector(self, value: tuple[float, ...]) -> None:
        """Set components without emitting."""
        for field, component in zip(self.fields, value):
            field.blockSignals(True)
            field.setValue(float(component))
            field.blockSignals(False)


class PathEditor(QtWidgets.QWidget):
    """A line edit with a directory browser."""

    pathChanged = QtCore.Signal(str)

    def __init__(self, value: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.edit = QtWidgets.QLineEdit(value)
        self.edit.editingFinished.connect(lambda: self.pathChanged.emit(self.edit.text()))
        layout.addWidget(self.edit, 1)
        browse = QtWidgets.QToolButton()
        browse.setText("...")
        browse.clicked.connect(self._browse)
        layout.addWidget(browse)

    def set_path(self, value: str) -> None:
        """Set without emitting."""
        self.edit.blockSignals(True)
        self.edit.setText(value)
        self.edit.blockSignals(False)

    def _browse(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose folder", self.edit.text())
        if chosen:
            self.edit.setText(chosen)
            self.pathChanged.emit(chosen)


# --------------------------------------------------------------------------- volume LUT
class LUTBandEditor(QtWidgets.QWidget):
    """The band table for ``viewport.volume.lut_bands`` (spec v2 section 3.8).

    Every edit emits a *new* list of records rather than mutating the stored one in place.
    The list lives in the settings store, the store is what the scene file is written
    from, and a widget that edited it directly would produce a scene whose colours depend
    on whether the Preferences dialog happened to be open.

    Invalid input is refused per cell and the previous value restored, rather than
    accepted and rejected later at load time -- a band with ``hu_min`` above ``hu_max``
    has no sensible interpretation and there is no reason to let it be typed.
    """

    bandsChanged = QtCore.Signal(list)

    COLUMNS = ("Tissue", "HU min", "HU max", "Colour", "Opacity")

    def __init__(
        self, bands: Any = (), parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        from xraysim.core.volume_lut import bands_from_records

        self._bands: list[TissueBand] = list(bands_from_records(bands))
        self._loading = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.preview = QtWidgets.QLabel()
        self.preview.setFixedHeight(18)
        self.preview.setToolTip("The mapping as it will be sampled, low HU on the left")
        layout.addWidget(self.preview)

        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(150)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.table, 1)

        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(4)
        for text, slot, tip in (
            ("Add", self._add_band, "Append a band above the current top HU"),
            ("Remove", self._remove_band, "Delete the selected band"),
            ("Load preset...", self._load_preset, "Start from a shipped mapping"),
        ):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(slot)
            button.setToolTip(tip)
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self._reload()

    # ------------------------------------------------------------------ value
    def bands(self) -> list[dict[str, Any]]:
        """The current bands as JSON records."""
        from xraysim.core.volume_lut import bands_to_records

        return bands_to_records(self._bands)

    def set_bands(self, records: Any) -> None:
        """Replace the table without emitting (used by reset and preferences import)."""
        from xraysim.core.volume_lut import bands_from_records

        self._bands = list(bands_from_records(records))
        self._reload()

    def _emit(self) -> None:
        self._reload()
        self.bandsChanged.emit(self.bands())

    # ------------------------------------------------------------------ display
    def _reload(self) -> None:
        """Rebuild the table and the preview strip from :attr:`_bands`."""
        self._loading = True
        try:
            self.table.setRowCount(len(self._bands))
            for row, band in enumerate(self._bands):
                for column, text in enumerate(
                    (band.name, f"{band.hu_min:g}", f"{band.hu_max:g}")
                ):
                    self.table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
                swatch = ColorButton(band.color)
                swatch.colorChanged.connect(
                    lambda value, at=row: self._set_color(at, value)
                )
                self.table.setCellWidget(row, 3, swatch)
                self.table.setItem(
                    row, 4, QtWidgets.QTableWidgetItem(f"{band.opacity:.2f}")
                )
        finally:
            self._loading = False
        self._draw_preview()

    def _draw_preview(self) -> None:
        """A gradient strip of the mapping, so the numbers have a picture beside them."""
        from xraysim.core.volume_lut import VolumeLUT

        width = max(self.preview.width(), 240)
        image = QtGui.QImage(width, 1, QtGui.QImage.Format.Format_RGB32)
        if not self._bands:
            image.fill(QtGui.QColor("#202020"))
        else:
            rgba = VolumeLUT(name="preview", bands=tuple(self._bands)).to_texture(
                size=width
            )
            for x in range(width):
                r, g, b, a = (float(v) for v in rgba[x])
                # Composited over a dark background, so a low-opacity band reads as faint
                # rather than as its full colour -- which is what it will look like.
                colour = QtGui.QColor(
                    round(255 * (r * a + 0.08 * (1 - a))),
                    round(255 * (g * a + 0.08 * (1 - a))),
                    round(255 * (b * a + 0.09 * (1 - a))),
                )
                image.setPixelColor(x, 0, colour)
        self.preview.setPixmap(
            QtGui.QPixmap.fromImage(image).scaled(
                width, 18, QtCore.Qt.AspectRatioMode.IgnoreAspectRatio
            )
        )

    # ------------------------------------------------------------------ editing
    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        """Validate one cell, keep it or put the old value back."""
        if self._loading:
            return
        row, column = item.row(), item.column()
        if not 0 <= row < len(self._bands):
            return
        band = self._bands[row]
        text = item.text().strip()
        try:
            if column == 0:
                replacement = dataclasses.replace(band, name=text or "Band")
            elif column == 1:
                replacement = dataclasses.replace(band, hu_min=float(text))
            elif column == 2:
                replacement = dataclasses.replace(band, hu_max=float(text))
            elif column == 4:
                replacement = dataclasses.replace(band, opacity=float(text))
            else:
                return
        except (ValueError, TypeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid band", str(exc))
            self._reload()
            return
        self._bands[row] = replacement
        self._bands.sort(key=lambda b: b.hu_min)
        self._emit()

    def _set_color(self, row: int, value: str) -> None:
        if not 0 <= row < len(self._bands):
            return
        self._bands[row] = dataclasses.replace(self._bands[row], color=value)
        self._emit()

    def _add_band(self) -> None:
        """Append a band starting where the table currently ends."""
        start = self._bands[-1].hu_max if self._bands else -1024.0
        self._bands.append(
            TissueBand(
                name="New band",
                hu_min=float(start),
                hu_max=float(start) + 100.0,
                color="#c0c0c0",
                opacity=0.5,
            )
        )
        self._emit()

    def _remove_band(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._bands):
            del self._bands[row]
            self._emit()

    def _load_preset(self) -> None:
        """Copy a shipped preset's bands in as a starting point."""
        from xraysim.core.volume_lut import LUT_PRESETS

        name, accepted = QtWidgets.QInputDialog.getItem(
            self, "Load preset", "Copy the bands of:", list(LUT_PRESETS), 0, False
        )
        if not accepted or name not in LUT_PRESETS:
            return
        self._bands = list(LUT_PRESETS[name].bands)
        self._emit()


# --------------------------------------------------------------------------- keymap
class KeymapEditor(QtWidgets.QWidget):
    """Rebind shortcuts; conflicts are refused with the owning action named (section 5.7)."""

    def __init__(self, key_map: Keymap, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.keymap = key_map
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        header = QtWidgets.QHBoxLayout()
        header.addWidget(QtWidgets.QLabel("<b>Keymap</b>"))
        header.addStretch(1)
        reset = QtWidgets.QPushButton("Reset all")
        reset.clicked.connect(self._reset_all)
        header.addWidget(reset)
        layout.addLayout(header)

        hint = QtWidgets.QLabel(
            "Double-click a shortcut to edit it. A sequence already bound elsewhere is "
            "refused, and the message names the action that owns it."
        )
        from xraysim.gui.theme import set_label_role

        set_label_role(hint, "muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Action", "Category", "Shortcut"])
        header_view = self.table.horizontalHeader()
        if header_view is not None:
            header_view.setStretchLastSection(True)
            header_view.setSectionResizeMode(
                0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
            )
        self.table.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.table, 1)
        self._reload()

    def _reload(self) -> None:
        """Rebuild the table from the keymap."""
        self.table.blockSignals(True)
        try:
            actions = sorted(self.keymap, key=lambda a: (a.category, a.label))
            self.table.setRowCount(len(actions))
            for row, action in enumerate(actions):
                name = QtWidgets.QTableWidgetItem(action.label)
                name.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                name.setData(QtCore.Qt.ItemDataRole.UserRole, action.id)
                category = QtWidgets.QTableWidgetItem(action.category)
                category.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                shortcut = QtWidgets.QTableWidgetItem(
                    ", ".join(self.keymap.bindings(action.id))
                )
                if self.keymap.is_modified(action.id):
                    font = shortcut.font()
                    font.setBold(True)
                    shortcut.setFont(font)
                self.table.setItem(row, 0, name)
                self.table.setItem(row, 1, category)
                self.table.setItem(row, 2, shortcut)
        finally:
            self.table.blockSignals(False)

    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        """Apply an edited shortcut, refusing conflicts."""
        if item.column() != 2:
            return
        name_item = self.table.item(item.row(), 0)
        if name_item is None:
            return
        action_id = str(name_item.data(QtCore.Qt.ItemDataRole.UserRole))
        sequences = [s.strip() for s in item.text().split(",") if s.strip()]
        try:
            self.keymap.rebind(action_id, sequences)
        except KeymapConflictError as exc:
            QtWidgets.QMessageBox.warning(self, "Shortcut already in use", str(exc))
        self.keymap.save()
        self._reload()

    def _reset_all(self) -> None:
        """Restore the shipped map."""
        self.keymap.reset()
        self.keymap.save()
        self._reload()


CUSTOM_EDITORS: dict[str, EditorFactory] = {
    "volume_lut": lambda _spec, value: LUTBandEditor(value),
}
"""Per-field editor overrides, keyed by the schema's ``widget=`` name.

A ``Kind.LIST`` setting has no generic editor -- the fallback is a read-only "N entries"
label -- so anything list-shaped that a user is meant to edit registers here.
"""


def open_preferences(parent: QtWidgets.QWidget | None = None) -> PreferencesDialog:
    """Show the Preferences dialog (modeless, so the viewport stays usable)."""
    dialog = PreferencesDialog(parent=parent)
    dialog.show()
    return dialog


def _reveal_in_file_manager(path: Path) -> None:  # pragma: no cover - platform glue
    """Best-effort "show in folder" for platforms where openUrl is not enough."""
    if sys.platform == "win32":
        subprocess.run(["explorer", "/select,", str(path)], check=False)
    elif sys.platform == "darwin":
        subprocess.run(["open", "-R", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path.parent)], check=False)
