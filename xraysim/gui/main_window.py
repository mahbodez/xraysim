"""Main window (specification section 10.2).

Layout::

    +-----------------------------------------------+--------------+
    |  Menu bar / main toolbar                      |              |
    +-----------------------------------------------+  Command     |
    |                                               |  Panel       |
    |         3D Viewport                           |  +--------+  |
    |         (Shaded / Flat / Edged / Matcap /     |  |Create  |  |
    |          Wireframe)                           |  |Modify  |  |
    |                         +--------+            |  |Display |  |
    |                         |ViewCube|            |  |Render  |  |
    |                         +--------+            |  +--------+  |
    |                                               |              |
    +-----------------------------------------------+              |
    |  Status bar: coords, SID/SOD/mag, fps, mode   |              |
    +-----------------------------------------------+--------------+
    Dockable: Scene Explorer | Material Editor | X-ray Render View | Mesh Health | Log

Every scene mutation goes through the :class:`~xraysim.core.commands.CommandStack`
(section 10.4). No widget in this package mutates a scene directly.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.api.facade import RenderSettings
from xraysim.core.commands import (
    AddNodeCommand,
    CommandStack,
    RemoveNodeCommand,
    SetAttributeCommand,
    SetMaterialCommand,
    TransformCommand,
)
from xraysim.core.events import ChangeKind
from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import DetectorNode, MeshNode, Node, SourceNode, new_node_id
from xraysim.core.pivot import PivotMode
from xraysim.core.scene import Scene
from xraysim.core.serialize import load_scene, save_scene
from xraysim.geometry.primitives import PRIMITIVES
from xraysim.gui.dialogs.align import AlignDialog, RadiographicSetupPanel
from xraysim.gui.panels.command_panel import CommandPanel
from xraysim.gui.panels.hierarchy import HierarchyPanel
from xraysim.gui.panels.material_editor import MaterialEditor
from xraysim.gui.panels.render_view import LogPanel, MeshHealthPanel, RenderView
from xraysim.gui.panels.scene_explorer import SceneExplorer
from xraysim.gui.viewport.gl_viewport import SHADING_MODES, GLViewport
from xraysim.render.progressive import ProgressiveRenderer, RenderQuality

logger = get_logger(__name__)

PREVIEW_THROTTLE_MS = 40
"""Coalescing window for live preview requests while a gizmo is being dragged."""

MOUSE_BINDINGS = """\
  LMB click          Select (repeat clicks cycle through objects behind)
  LMB drag           Region select
  Ctrl + LMB         Click: add / remove one    Drag: add a region
  Alt + LMB click    Remove from the selection
  Ctrl + Alt + LMB   Remove a region
  MMB drag           Pan
  Alt + MMB / LMB    Orbit
  Ctrl + Alt + MMB   Zoom
  Wheel              Zoom (cursor-centred)
  RMB during a drag  Cancel the transform"""
"""Mouse gestures are not in the keymap: they are not key sequences and are not remappable.

Alt + LMB appears twice on purpose. Held and dragged it orbits (the alias for Alt + MMB,
kept for hardware with no usable middle button); clicked without moving it removes an
object from the selection, which is what it does in 3ds Max. A click and a drag are
different gestures, so both bindings can be honoured.

Region *deselect* therefore cannot have Alt + LMB drag, and takes Ctrl + Alt + LMB, which
used to be a second binding for zoom that the wheel and Ctrl + Alt + MMB already covered.
"""


class MainWindow(QtWidgets.QMainWindow):
    """The application shell."""

    renderReady = QtCore.Signal(object, object)

    def __init__(self, scene: Scene | None = None) -> None:
        super().__init__()
        self.scene = scene if scene is not None else _default_scene()
        self.stack = CommandStack(self.scene)
        self.gl_environment: Any = None
        self.keymap_actions: dict[str, QtGui.QAction] = {}
        """Menu actions by keymap action id, so a rebind can be applied without a restart."""

        self.preferences_dialog: Any = None
        self._import_warning: Any = None
        """The last non-modal import warning, kept so it outlives the drop that raised it."""
        self._sync_scene_settings(self.scene)

        self.setWindowTitle("xraysim")
        self.resize(1600, 950)

        self.viewport = GLViewport(self.scene)
        self.setCentralWidget(self.viewport)

        self.command_panel = CommandPanel(self.scene, self.stack)
        self.hierarchy_panel = HierarchyPanel(self.scene, self.stack)
        self.radiographic_panel = RadiographicSetupPanel(self.scene, self.stack)
        self.align_dialog: AlignDialog | None = None
        self._syncing_selection = False
        self.scene_explorer = SceneExplorer(self.scene, self.stack)
        self.material_editor = MaterialEditor(self.scene, self.stack)
        self.render_view = RenderView()
        self.mesh_health = MeshHealthPanel(self.scene)
        self.log_panel = LogPanel()

        # Created before _connect(), which applies app.* and may start it.
        self._autosave_timer = QtCore.QTimer(self)
        self._autosave_timer.timeout.connect(self._autosave)

        self._build_docks()
        self._build_menus()
        self._build_toolbar()
        self._build_statusbar()
        self._connect()

        # Coalesces the burst of live-preview requests a gizmo drag produces into at
        # most one render request per frame.
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_THROTTLE_MS)
        self._preview_timer.timeout.connect(self._request_preview)

        self.renderer = self._make_renderer(self.scene)
        self.renderer.start()
        self.renderReady.connect(self._on_render_result)

        self.command_panel.refresh_beam_quality()
        self.viewport.zoom_extents(all_objects=True)
        self._update_status()

    # ------------------------------------------------------------------ layout
    def _build_docks(self) -> None:
        """Create the dockable panels."""
        expanding = QtWidgets.QSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )

        right = QtWidgets.QDockWidget("Command Panel", self)
        self.command_panel.setSizePolicy(expanding)
        right.setWidget(self.command_panel)
        right.setMinimumWidth(330)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, right)
        self.dock_command = right

        hierarchy = QtWidgets.QDockWidget("Hierarchy (Pivot)", self)
        self.hierarchy_panel.setSizePolicy(expanding)
        hierarchy.setWidget(self.hierarchy_panel)
        hierarchy.setMinimumWidth(300)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, hierarchy)
        self.dock_hierarchy = hierarchy

        radiographic = QtWidgets.QDockWidget("Radiographic Setup", self)
        self.radiographic_panel.setSizePolicy(expanding)
        radiographic.setWidget(self.radiographic_panel)
        radiographic.setMinimumWidth(300)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, radiographic)
        self.dock_radiographic = radiographic

        explorer = QtWidgets.QDockWidget("Scene Explorer", self)
        self.scene_explorer.setSizePolicy(expanding)
        explorer.setWidget(self.scene_explorer)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, explorer)
        self.dock_explorer = explorer

        materials = QtWidgets.QDockWidget("Material Editor", self)
        self.material_editor.setSizePolicy(expanding)
        materials.setWidget(self.material_editor)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, materials)
        self.dock_materials = materials

        render = QtWidgets.QDockWidget("X-ray Render View", self)
        self.render_view.setSizePolicy(expanding)
        render.setWidget(self.render_view)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, render)
        self.dock_render = render

        health = QtWidgets.QDockWidget("Mesh Health", self)
        self.mesh_health.setSizePolicy(expanding)
        health.setWidget(self.mesh_health)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, health)
        self.dock_health = health

        log = QtWidgets.QDockWidget("Log", self)
        self.log_panel.setSizePolicy(expanding)
        log.setWidget(self.log_panel)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, log)
        self.dock_log = log

        for dock in (
            right, hierarchy, radiographic, explorer, materials, render, health, log,
        ):
            dock.setSizePolicy(expanding)

        self.tabifyDockWidget(health, log)
        self.tabifyDockWidget(render, health)
        render.raise_()
        # The pivot and radiographic panels share the command panel's column: they are
        # used in the same breath as the Modify tab, not alongside it.
        self.tabifyDockWidget(right, hierarchy)
        self.tabifyDockWidget(hierarchy, radiographic)
        right.raise_()
        self.splitDockWidget(explorer, materials, QtCore.Qt.Orientation.Vertical)

    def _build_menus(self) -> None:
        """Menu bar. Every shortcut comes from the keymap, never from a literal here."""
        file_menu = self.menuBar().addMenu("&File")
        self._action(file_menu, "&New Scene", "file.new", self.new_scene)
        self._action(file_menu, "&Open Scene...", "file.open", self.open_scene)
        self._action(file_menu, "&Save Scene As...", "file.save_as", self.save_scene_as)
        file_menu.addSeparator()
        self._action(file_menu, "Import &Mesh...", "file.import_mesh", self.import_mesh)
        self._action(file_menu, "Import &Volume...", "file.import_volume", self.import_volume)
        file_menu.addSeparator()
        self._action(file_menu, "&Export Image...", "file.export_image", self.export_image)
        file_menu.addSeparator()
        self._action(file_menu, "&Preferences...", "file.preferences", self.show_preferences)
        file_menu.addSeparator()
        self._action(file_menu, "E&xit", "file.quit", self.close)

        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = self._action(edit_menu, "&Undo", "edit.undo", self.undo)
        self.redo_action = self._action(edit_menu, "&Redo", "edit.redo", self.redo)
        edit_menu.addSeparator()
        # These carry their key in the label rather than as a QAction shortcut: a
        # window-wide Del would swallow the key from the Scene Explorer's filter box.
        self._action(edit_menu, "&Clone Selected\tCtrl+D", None, self.clone_selected)
        self._action(edit_menu, "&Rename Selected\tF2", None, self.rename_selected)
        self._action(edit_menu, "&Delete Selected\tDel", None, self.delete_selected)
        edit_menu.addSeparator()
        self._action(edit_menu, "Select &All", "edit.select_all", self.select_all)
        self._action(
            edit_menu, "&Invert Selection", "edit.invert_selection", self.invert_selection
        )
        self._action(edit_menu, "Select &None\tEsc", None, lambda: self.on_selection(""))

        create_menu = self.menuBar().addMenu("&Create")
        for key, spec in PRIMITIVES.items():
            self._action(
                create_menu, spec.label, None,
                lambda _=False, k=key: self.create_primitive(k),
            )

        view_menu = self.menuBar().addMenu("&View")
        for label, action_id, name in (
            ("&Top", "view.top", "top"), ("&Left", "view.left", "left"),
            ("&Front", "view.front", "front"),
            ("&Perspective", "view.perspective", "perspective"),
        ):
            view_menu.addAction(
                self._action(
                    view_menu, label, action_id, lambda _=False, n=name: self.set_view(n)
                )
            )
        self._action(
            view_menu, "&Orthographic", "view.orthographic",
            lambda: self.viewport.set_projection(True),
        )
        view_menu.addSeparator()
        self._action(
            view_menu, "Zoom &Extents", "view.zoom_extents",
            lambda: self.viewport.zoom_extents(True),
        )
        view_menu.addSeparator()
        theme_menu = view_menu.addMenu("&Theme")
        self.theme_group = QtGui.QActionGroup(self)
        self.theme_group.setExclusive(True)
        self.theme_actions: dict[str, QtGui.QAction] = {}
        from xraysim.gui.theme import current_theme_id, theme_labels

        active = current_theme_id()
        for theme_id, label in theme_labels():
            action = QtGui.QAction(label, self)
            action.setCheckable(True)
            action.setChecked(theme_id == active)
            action.triggered.connect(
                lambda _=False, tid=theme_id: self.set_theme(tid)
            )
            self.theme_group.addAction(action)
            theme_menu.addAction(action)
            self.theme_actions[theme_id] = action
        view_menu.addSeparator()
        for dock in (
            self.dock_explorer, self.dock_materials, self.dock_render,
            self.dock_health, self.dock_log, self.dock_command,
            self.dock_hierarchy, self.dock_radiographic,
        ):
            view_menu.addAction(dock.toggleViewAction())

        align_menu = self.menuBar().addMenu("&Align")
        self._action(align_menu, "&Align Objects...", "align.dialog", self.show_align_dialog)
        self._action(align_menu, "&Quick Align", "align.quick", self.quick_align)
        self._action(align_menu, "Align to &View", "align.to_view", self.align_to_view)
        self._action(
            align_menu, "&Snap to Ground", "align.snap_to_ground",
            self.radiographic_panel.apply_snap_to_ground,
        )
        align_menu.addSeparator()
        self._action(
            align_menu, "&Radiographic Setup", "align.radiographic_setup",
            lambda: (self.dock_radiographic.show(), self.dock_radiographic.raise_()),
        )
        align_menu.addSeparator()
        pivot_menu = align_menu.addMenu("&Pivot")
        for mode, action_id in (
            (PivotMode.AFFECT_PIVOT, "pivot.affect_pivot"),
            (PivotMode.AFFECT_OBJECT, "pivot.affect_object"),
            (PivotMode.AFFECT_HIERARCHY, "pivot.affect_hierarchy"),
        ):
            self._action(
                pivot_menu, mode.label.title(), action_id,
                lambda _=False, m=mode: self.toggle_pivot_mode(m),
            )
        pivot_menu.addSeparator()
        self._action(
            pivot_menu, "Centre Pivot to Object", "pivot.center_to_object",
            lambda: self.hierarchy_panel.run_operation("center_bbox"),
        )
        self._action(
            pivot_menu, "Pivot to Beam Isocenter", "pivot.to_isocenter",
            lambda: self.hierarchy_panel.run_operation("isocenter"),
        )

        render_menu = self.menuBar().addMenu("&Render")
        self._action(render_menu, "&Render Now", "render.now", self.render_now)
        self.autoshade_action = self._action(
            render_menu, "&Auto-update preview", None, self._request_preview,
            checkable=True, checked=True,
        )
        self.autoshade_action.setToolTip(
            "Re-render the Render View continuously while the scene is edited or dragged"
        )
        render_menu.addSeparator()
        self._action(render_menu, "Auto &Exposure (AEC)", None, self.auto_exposure)

        help_menu = self.menuBar().addMenu("&Help")
        self._action(help_menu, "&Shortcuts", None, self.show_shortcuts)
        self._action(help_menu, "&Limitations", None, self.show_limitations)
        self._action(help_menu, "&Graphics diagnostics", None, self.show_gl_diagnostics)

    def _action(
        self,
        menu: QtWidgets.QMenu,
        text: str,
        action_id: str | None,
        slot: Any,
        *,
        checkable: bool = False,
        checked: bool = False,
    ) -> QtGui.QAction:
        """Create and register a menu action, taking its shortcut from the keymap.

        ``action_id`` names an entry in :data:`xraysim.core.settings.keymap.ACTIONS`, not a
        key sequence: spec v2 section 5.7 requires that no shortcut be hard-coded in a
        widget, so that rebinding one is a data change rather than a code change.
        """
        from xraysim.core.settings import keymap

        action = QtGui.QAction(text, self)
        if action_id:
            sequence = keymap().primary(action_id)
            if sequence:
                action.setShortcut(QtGui.QKeySequence(sequence))
            self.keymap_actions[action_id] = action
        if checkable:
            action.setCheckable(True)
            action.setChecked(checked)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    def refresh_shortcuts(self) -> None:
        """Re-read the keymap after it has been edited, with no restart."""
        from xraysim.core.settings import keymap

        current = keymap()
        for action_id, action in self.keymap_actions.items():
            action.setShortcut(QtGui.QKeySequence(current.primary(action_id)))

    def _build_toolbar(self) -> None:
        """Main toolbar with the transform-mode buttons."""
        bar = self.addToolBar("Main")
        bar.setMovable(False)

        self.mode_group = QtGui.QActionGroup(self)
        self.mode_actions: dict[str, QtGui.QAction] = {}
        for label, mode, key in (
            ("Select", "select", "Q"), ("Move", "move", "W"),
            ("Rotate", "rotate", "E"), ("Scale", "scale", "R"),
        ):
            action = QtGui.QAction(f"{label} ({key})", self)
            action.setCheckable(True)
            action.setChecked(mode == "select")
            action.triggered.connect(lambda _=False, m=mode: self.set_gizmo_mode(m))
            self.mode_group.addAction(action)
            bar.addAction(action)
            self.mode_actions[mode] = action

        bar.addSeparator()
        self.space_combo = QtWidgets.QComboBox()
        self.space_combo.addItems(["World", "Local"])
        self.space_combo.setToolTip("Gizmo reference coordinate system (X)")
        self.space_combo.currentTextChanged.connect(
            lambda name: self.set_gizmo_space(name.lower())
        )
        bar.addWidget(QtWidgets.QLabel(" Reference "))
        bar.addWidget(self.space_combo)

        bar.addSeparator()
        self.shading_combo = QtWidgets.QComboBox()
        for key, label in SHADING_MODES:
            self.shading_combo.addItem(label, key)
        self.shading_combo.currentIndexChanged.connect(
            lambda i: self.set_shading(str(self.shading_combo.itemData(i)))
        )
        bar.addWidget(QtWidgets.QLabel(" Shading "))
        bar.addWidget(self.shading_combo)

        bar.addSeparator()
        render_action = QtGui.QAction("Render (F9)", self)
        render_action.triggered.connect(self.render_now)
        bar.addAction(render_action)

    def _build_statusbar(self) -> None:
        """Status bar: coords, SID/SOD/mag, fps, mode (section 10.2)."""
        self.status_geometry = QtWidgets.QLabel()
        self.status_mode = QtWidgets.QLabel()
        self.status_fps = QtWidgets.QLabel()
        self.status_message = QtWidgets.QLabel()
        for widget in (
            self.status_message,
            self.status_geometry,
            self.status_mode,
            self.status_fps,
        ):
            self.statusBar().addPermanentWidget(widget)

    def _connect(self) -> None:
        """Wire signals between panels."""
        self.viewport.selectionSetChanged.connect(self.on_selection_set)
        self.viewport.transformDragFinished.connect(self.on_transform_drag)
        self.viewport.pivotDragFinished.connect(self.on_pivot_drag)
        self.viewport.objectDragFinished.connect(self.on_object_only_drag)
        self.viewport.selectionDragFinished.connect(self.on_selection_drag)
        self.viewport.transformChanging.connect(self.on_transform_changing)
        self.viewport.statusMessage.connect(self.status_message.setText)
        self.viewport.cameraChanged.connect(self._update_status)
        self.viewport.contextMenuRequested.connect(self.show_viewport_menu)
        self.viewport.materialDropped.connect(self.assign_material)
        self.viewport.filesDropped.connect(self.import_dropped_files)
        self.viewport.deleteRequested.connect(self.delete_selected)
        self.viewport.cloneRequested.connect(self.clone_selected)
        self.viewport.renameRequested.connect(self.rename_selected)
        self.viewport.visibilityRequested.connect(self.set_selection_hidden)

        self.scene_explorer.selectionSetChanged.connect(self.on_selection_set)
        self.scene_explorer.sceneEdited.connect(self.on_scene_edited)
        self.scene_explorer.materialDropped.connect(self.assign_material)
        self.scene_explorer.deleteRequested.connect(self.delete_selected)
        self.scene_explorer.renameRequested.connect(self.rename_selected)

        self.hierarchy_panel.pivotModeChanged.connect(self._on_pivot_mode_changed)
        self.hierarchy_panel.sceneEdited.connect(self.on_scene_edited)
        self.radiographic_panel.sceneEdited.connect(self.on_scene_edited)

        self.command_panel.renderRequested.connect(self.render_now)
        self.command_panel.sceneEdited.connect(self.on_scene_edited)
        self.command_panel.objectCreated.connect(self.on_object_created)
        self.material_editor.materialChanged.connect(self.on_scene_edited)

        self.command_panel.grid_check.toggled.connect(self._set_show_grid)
        self.command_panel.edged_check.toggled.connect(self._set_edged_faces)
        self.command_panel.shading_combo.currentIndexChanged.connect(
            lambda i: self.set_shading(str(self.command_panel.shading_combo.itemData(i)))
        )
        # The display widgets are views onto the settings store, so they refresh from it
        # rather than from whoever last poked them (section 5.5).
        from xraysim.core.settings import settings

        self._unsubscribe_display = settings().subscribe(
            "viewport.*", lambda _e: self._sync_display_controls()
        )
        self._unsubscribe_app = settings().subscribe(
            "app.*", lambda _e: self._apply_app_settings()
        )
        self._sync_display_controls()
        self._apply_app_settings()
        self.command_panel.snap_check.toggled.connect(
            lambda on: setattr(self.viewport, "snap_enabled", on)
        )
        self.command_panel.angle_snap_check.toggled.connect(
            lambda on: setattr(self.viewport, "angle_snap_enabled", on)
        )
        self.command_panel.snap_step.valueChanged.connect(
            lambda v: setattr(self.viewport, "snap_step_mm", v)
        )
        self.command_panel.angle_step.valueChanged.connect(
            lambda v: setattr(self.viewport, "angle_snap_deg", v)
        )

    # ------------------------------------------------------------------ selection
    def on_selection(self, node_id: str) -> None:
        """Select exactly one node (or none), from anywhere in the UI."""
        self.on_selection_set([node_id] if node_id else [])

    def on_selection_set(self, node_ids: list[str]) -> None:
        """Synchronise a whole selection across viewport, explorer and Modify panel.

        The panels that edit *one* object -- Modify, Hierarchy, Radiographic Setup -- follow
        the active node, which is the last one selected. Everything that can sensibly act
        on many (transform, align, material, delete, hide) reads
        :meth:`selected_nodes` instead.
        """
        if self._syncing_selection:
            # The viewport re-announces what it was just told; without this the round
            # trip runs the whole panel refresh twice for every click.
            return
        node_ids = [i for i in (node_ids or []) if self.scene.get(i) is not None]
        self._syncing_selection = True
        try:
            self.viewport.set_selection(node_ids)
            self.scene_explorer.select_many(node_ids)
        finally:
            self._syncing_selection = False
        node_id = node_ids[-1] if node_ids else ""
        self.command_panel.set_node(node_id or None)
        self.hierarchy_panel.set_selection(node_ids)
        self.radiographic_panel.set_node(node_id or None)
        node = self.scene.get(node_id) if node_id else None
        if isinstance(node, MeshNode):
            self.material_editor.select_material(
                self.scene.materials[node.material_index].name
            )
        self.viewport.update()
        self._update_status()

    def on_object_created(self, node_id: str) -> None:
        """Select a freshly created object so it can be moved straight away."""
        self.on_selection(node_id)
        self.status_message.setText(f"Created {self.scene[node_id].name}")

    def selected_node(self) -> Node | None:
        """The active node -- the one the single-object panels are showing."""
        return self.scene.get(self.viewport.selected_id or "")

    def selected_nodes(self) -> list[Node]:
        """Every selected node, in selection order with the active one last."""
        return self.viewport.selected_nodes()

    def select_all(self) -> None:
        """Ctrl+A: select every visible object."""
        self.on_selection_set([n.node_id for n in self.scene if n.visible])

    def invert_selection(self) -> None:
        """Ctrl+Shift+A."""
        self.on_selection_set(
            [
                n.node_id
                for n in self.scene
                if n.visible and not self.viewport.is_selected(n.node_id)
            ]
        )

    # ------------------------------------------------------------------ editing
    def on_transform_drag(self, node_id: str, transform: Any) -> None:
        """Commit a viewport gizmo drag as one undoable command (section 10.4)."""
        self.stack.execute(TransformCommand(node_id, transform))
        self.command_panel.set_node(node_id)
        self.on_scene_edited()

    def on_selection_drag(self, moved: list[tuple[str, Any, Any]]) -> None:
        """Commit a gizmo drag that moved several nodes as *one* undo entry (rule 3).

        Each node needs both halves of its state written -- a pivot-mode drag rewrites the
        offset and leaves the transform alone -- so the group holds a
        ``SetPivotOffsetCommand`` per node rather than a plain transform.
        """
        from xraysim.core.commands import SetPivotOffsetCommand

        with self.stack.group(f"Transform {len(moved)} objects"):
            for node_id, transform, offset in moved:
                self.stack.execute(SetPivotOffsetCommand(node_id, transform, offset))
        self.command_panel.set_node(self.viewport.selected_id)
        self.on_scene_edited()

    def _on_pivot_mode_changed(self, mode: PivotMode) -> None:
        """The Hierarchy panel changed mode; tell the viewport."""
        self.viewport.set_pivot_mode(mode)

    def toggle_pivot_mode(self, mode: PivotMode) -> None:
        """Enter a pivot mode, or leave it if it is already active."""
        target = PivotMode.NORMAL if self.viewport.pivot_mode is mode else mode
        self.viewport.set_pivot_mode(target)
        self.hierarchy_panel.set_mode(target)
        if target is not PivotMode.NORMAL:
            self.dock_hierarchy.show()
            self.dock_hierarchy.raise_()

    def show_align_dialog(self) -> None:
        """Alt+A: the Align Objects dialog, with live preview (spec v2 section 8.1)."""
        nodes = self.selected_nodes()
        if not nodes:
            QtWidgets.QMessageBox.information(
                self, "Nothing to align", "Select the object to move first."
            )
            return
        if self.align_dialog is not None:
            self.align_dialog.close()
        self.align_dialog = AlignDialog(
            self.scene, self.stack, [n.node_id for n in nodes], self
        )
        self.align_dialog.applied.connect(self.on_scene_edited)
        self.align_dialog.finished.connect(lambda _r: self.on_scene_edited())
        self.align_dialog.show()

    def quick_align(self) -> None:
        """Shift+A: snap the selection's pivot onto another object's pivot."""
        node = self.selected_node()
        if node is None:
            return
        others = [n for n in self.scene if n.node_id != node.node_id]
        if not others:
            return
        name, ok = QtWidgets.QInputDialog.getItem(
            self, "Quick align", "Align to:", [n.name for n in others], 0, False
        )
        if not ok:
            return
        target = next((n for n in others if n.name == name), None)
        if target is not None:
            self.radiographic_panel.set_node(node.node_id)
            self.radiographic_panel.apply_quick_align(target)

    def align_to_view(self) -> None:
        """Point the selected object's local +Z along the current view direction."""
        from xraysim.core.align import align_to_view

        node = self.selected_node()
        if node is None:
            return
        transform = align_to_view(node, self.viewport.camera.forward, self.viewport.camera.up)
        self.stack.execute(TransformCommand(node.node_id, transform))
        self.on_scene_edited()

    def on_pivot_drag(self, node_id: str, pivot: Any) -> None:
        """Commit an "Affect Pivot Only" drag (spec v2 section 7.3)."""
        from xraysim.core.commands import SetPivotCommand

        self.stack.execute(SetPivotCommand(node_id, pivot))
        self.command_panel.set_node(node_id)
        self.on_scene_edited()

    def on_object_only_drag(self, node_id: str, transform: Any, offset: Any) -> None:
        """Commit an "Affect Object Only" drag: geometry moves, pivot stays."""
        from xraysim.core.commands import SetPivotOffsetCommand

        self.stack.execute(SetPivotOffsetCommand(node_id, transform, offset))
        self.command_panel.set_node(node_id)
        self.on_scene_edited()

    def on_transform_changing(self, node_id: str) -> None:
        """Live feedback during a drag: numeric readout and preview render."""
        self.command_panel.set_node(node_id)
        self._update_status()
        self.schedule_preview()

    def on_scene_edited(self) -> None:
        """Refresh dependent panels and re-render the preview."""
        self.scene_explorer.refresh()
        self.mesh_health.refresh()
        self.material_editor.refresh()
        self.hierarchy_panel.refresh()
        self.radiographic_panel.refresh()
        self.viewport.invalidate_mesh_cache()
        self.viewport.update()
        self._update_status()
        self._update_undo_actions()
        self.schedule_preview()

    def assign_material(self, node_id: str, name: str) -> None:
        """Assign a material to a mesh -- the target of both drag-and-drop paths.

        Dropping onto a mesh that is part of the current selection assigns to the whole
        selection; dropping onto one outside it assigns to just that mesh. That is the
        rule everywhere else in the application, and it is the one that makes "select the
        six ribs, drag bone onto any of them" work.
        """
        node = self.scene.get(node_id)
        if not isinstance(node, MeshNode):
            return
        targets = [node]
        if self.viewport.is_selected(node_id):
            targets = [n for n in self.selected_nodes() if isinstance(n, MeshNode)] or targets
        with self.stack.group(f"Assign {name}"):
            for target in targets:
                self.stack.execute(SetMaterialCommand(target.node_id, name))
        self.status_message.setText(
            f"{node.name}: material {name}"
            if len(targets) == 1
            else f"{len(targets)} objects: material {name}"
        )
        self.on_scene_edited()

    def delete_selected(self) -> None:
        """Del: remove every selected object, as one undo entry."""
        nodes = self.selected_nodes()
        if not nodes:
            return
        removable = [n for n in nodes if not isinstance(n, (SourceNode, DetectorNode))]
        if not removable:
            QtWidgets.QMessageBox.information(
                self, "Cannot delete",
                "The source and detector define the projection geometry and cannot be "
                "deleted. Edit them in the Modify panel instead.",
            )
            return
        from xraysim.core.settings import settings

        if settings().get("app.confirm_delete"):
            what = (
                removable[0].name if len(removable) == 1
                else f"{len(removable)} objects"
            )
            if QtWidgets.QMessageBox.question(
                self, "Delete", f"Delete {what}?",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
            ) is not QtWidgets.QMessageBox.StandardButton.Yes:
                return
        # A mixed selection deletes what it can rather than refusing outright, but says
        # what it skipped -- silently dropping part of a Delete is worse than either.
        skipped = len(nodes) - len(removable)
        with self.stack.group(f"Delete {len(removable)} objects"):
            for node in removable:
                self.stack.execute(RemoveNodeCommand(node.node_id))
        self.on_selection("")
        self.on_scene_edited()
        message = (
            f"Deleted {removable[0].name}"
            if len(removable) == 1
            else f"Deleted {len(removable)} objects"
        )
        if skipped:
            message += "  (source/detector kept)"
        self.status_message.setText(message)

    def clone_selected(self) -> None:
        """Ctrl+D: duplicate every selected object in place.

        The copy is shallow on purpose: vertex and face arrays are never mutated, so
        cloning a 60k-triangle mesh shares its geometry instead of duplicating it.
        """
        originals = [
            n for n in self.selected_nodes()
            if not isinstance(n, (SourceNode, DetectorNode))
        ]
        if not originals:
            return
        clones: list[str] = []
        with self.stack.group(f"Clone {len(originals)} objects"):
            for node in originals:
                clone = copy.copy(node)
                clone.node_id = new_node_id("node")
                clone.transform = node.transform.copy()
                clone.pivot_offset = node.pivot_offset.copy()
                clone.metadata = dict(node.metadata)
                clone.name = _unique_name(self.scene, node.name)
                self.stack.execute(AddNodeCommand(clone))
                clones.append(clone.node_id)
        self.on_scene_edited()
        self.on_selection_set(clones)
        self.status_message.setText(
            f"Cloned {originals[0].name} -> {self.scene[clones[0]].name}"
            if len(clones) == 1
            else f"Cloned {len(clones)} objects"
        )

    def rename_selected(self) -> None:
        """F2: rename the selected object."""
        node = self.selected_node()
        if node is None:
            return
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Rename object", "Name:", QtWidgets.QLineEdit.EchoMode.Normal, node.name
        )
        if not ok or not name.strip() or name == node.name:
            return
        self.stack.execute(
            SetAttributeCommand(node.node_id, "name", name.strip(), ChangeKind.NAME)
        )
        self.on_scene_edited()

    def set_selection_hidden(self, hidden: bool) -> None:
        """H / Alt+H: hide the selection, or unhide everything."""
        if not hidden:
            self.scene_explorer.show_all()
            self.status_message.setText("All objects shown")
            return
        nodes = self.selected_nodes()
        if not nodes:
            return
        from xraysim.core.commands import SetVisibilityCommand

        with self.stack.group(f"Hide {len(nodes)} objects"):
            for node in nodes:
                if node.visible:
                    self.stack.execute(SetVisibilityCommand(node.node_id, False))
        self.on_scene_edited()
        self.status_message.setText(
            f"Hid {nodes[0].name}" if len(nodes) == 1 else f"Hid {len(nodes)} objects"
        )

    def create_primitive(self, key: str) -> None:
        """Add a primitive with its default dimensions, from a menu."""
        self.command_panel.setCurrentIndex(0)
        self.command_panel.create_primitive_by_key(key)

    # ------------------------------------------------------------------ context menu
    def show_viewport_menu(self, global_pos: QtCore.QPoint) -> None:
        """The viewport right-click menu -- this application's answer to the quad menu."""
        menu = QtWidgets.QMenu(self)
        node = self.selected_node()
        count = len(self.viewport.selected_ids)

        if node is not None:
            header = menu.addAction(
                f"{node.name}   [{node.kind.value}]"
                if count == 1
                else f"{count} objects selected   (active: {node.name})"
            )
            header.setEnabled(False)
            menu.addSeparator()

        for label, mode, key in (
            ("Select", "select", "Q"), ("Move", "move", "W"),
            ("Rotate", "rotate", "E"), ("Scale", "scale", "R"),
        ):
            action = menu.addAction(f"{label}\t{key}")
            action.setCheckable(True)
            action.setChecked(self.viewport.gizmo_mode == mode)
            action.triggered.connect(lambda _=False, m=mode: self.set_gizmo_mode(m))
        menu.addSeparator()

        if node is not None:
            if isinstance(node, MeshNode):
                materials = menu.addMenu("Assign Material")
                for name in self.scene.materials.names:
                    entry = materials.addAction(name)
                    entry.triggered.connect(
                        lambda _=False, n=name, i=node.node_id: self.assign_material(i, n)
                    )
                materials.addSeparator()
                more = materials.addAction("Other preset...")
                more.triggered.connect(lambda _=False, i=node.node_id: self._assign_preset(i))

            zoom = menu.addAction("Zoom to Selection\tZ")
            zoom.triggered.connect(lambda: self.viewport.zoom_extents(all_objects=False))
            isolate = menu.addAction("Isolate")
            isolate.triggered.connect(
                lambda _=False, i=node.node_id: self.scene_explorer.isolate(i)
            )
            hide = menu.addAction("Hide\tH")
            hide.triggered.connect(lambda: self.set_selection_hidden(True))
            menu.addSeparator()
            clone = menu.addAction("Clone\tCtrl+D")
            clone.triggered.connect(self.clone_selected)
            rename = menu.addAction("Rename\tF2")
            rename.triggered.connect(self.rename_selected)
            delete = menu.addAction("Delete\tDel")
            delete.triggered.connect(self.delete_selected)
            menu.addSeparator()

        create = menu.addMenu("Create")
        for key, spec in PRIMITIVES.items():
            entry = create.addAction(spec.label)
            entry.triggered.connect(lambda _=False, k=key: self.create_primitive(k))

        views = menu.addMenu("View")
        for label, name in (
            ("Top\tT", "top"), ("Left\tL", "left"),
            ("Front\tF", "front"), ("Perspective\tP", "perspective"),
        ):
            entry = views.addAction(label)
            entry.triggered.connect(lambda _=False, n=name: self.set_view(n))
        ortho = views.addAction("Orthographic\tU")
        ortho.triggered.connect(lambda: self.viewport.set_projection(True))
        views.addSeparator()
        extents = views.addAction("Zoom Extents All\tCtrl+Shift+Z")
        extents.triggered.connect(lambda: self.viewport.zoom_extents(all_objects=True))

        shading = menu.addMenu("Shading")
        for key, label in SHADING_MODES:
            shade_action = shading.addAction(label)
            shade_action.setCheckable(True)
            shade_action.setChecked(self.viewport.shading_mode == key)
            shade_action.triggered.connect(lambda _=False, v=key: self.set_shading(v))

        menu.addSeparator()
        show_all = menu.addAction("Show All")
        show_all.triggered.connect(self.scene_explorer.show_all)
        undo = menu.addAction(f"Undo {self.stack.undo_label}".strip() + "\tCtrl+Z")
        undo.setEnabled(self.stack.can_undo)
        undo.triggered.connect(self.undo)

        menu.exec(global_pos)

    def _assign_preset(self, node_id: str) -> None:
        """Pick a shipped preset not yet in the scene and assign it."""
        from xraysim.materials.presets import preset_names

        name, ok = QtWidgets.QInputDialog.getItem(
            self, "Assign material", "Preset:", preset_names(), 0, False
        )
        if ok and name:
            self.assign_material(node_id, name)

    # ------------------------------------------------------------------ viewport modes
    def set_gizmo_mode(self, mode: str) -> None:
        """Q / W / E / R."""
        self.viewport.gizmo_mode = mode
        action = self.mode_actions.get(mode)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        self.viewport.update()
        self._update_status()

    def set_gizmo_space(self, space: str) -> None:
        """World or local reference frame for the gizmo."""
        self.viewport.gizmo_space = space
        target = space.capitalize()
        if self.space_combo.currentText() != target:
            self.space_combo.setCurrentText(target)
        self.viewport.update()

    def set_shading(self, name: str) -> None:
        """Switch viewport shading.

        Accepts either a ``viewport.shading.mode`` key or one of the display labels, so a
        combo box, a menu action and a script can all call it. The setting is the only
        state written; the combos are refreshed from it by :meth:`_sync_display_controls`,
        which the settings subscription drives.
        """
        mode = next(
            (key for key, label in SHADING_MODES if name in (key, label)), None
        )
        if mode is None:
            return
        self.viewport.shading_mode = mode
        self.viewport.update()

    def _apply_app_settings(self) -> None:
        """Push ``app.*`` onto the objects that own the behaviour it describes."""
        import logging

        from xraysim.core.settings import settings

        store = settings()
        self.stack.max_depth = int(store.get("app.undo_depth"))
        logging.getLogger("xraysim").setLevel(str(store.get("app.log_level")))

        minutes = int(store.get("app.autosave_minutes"))
        if minutes > 0:
            self._autosave_timer.start(minutes * 60_000)
        else:
            self._autosave_timer.stop()

    def _autosave(self) -> None:
        """Write a recovery copy beside the config, never over the user's own file.

        Overwriting the scene the user opened would turn an interval they set for safety
        into the thing that loses their work.
        """
        from xraysim.core.settings.storage import config_dir

        try:
            self._capture_scene_settings()
            target = config_dir() / "autosave.json"
            save_scene(self.scene, str(target))
            self.status_message.setText(f"Autosaved to {target}")
        except Exception as exc:  # pragma: no cover - disk dependent
            logger.warning("autosave failed: %s", exc)

    def _sync_display_controls(self) -> None:
        """Refresh the display widgets from the settings store.

        One direction only: widgets write settings, settings drive widgets. Any other
        arrangement means a value changed in Preferences and a value changed on the
        toolbar can disagree, which is precisely the bug this replaced.
        """
        mode = self.viewport.shading_mode
        for combo in (self.shading_combo, self.command_panel.shading_combo):
            index = combo.findData(mode)
            if index >= 0 and combo.currentIndex() != index:
                combo.blockSignals(True)
                combo.setCurrentIndex(index)
                combo.blockSignals(False)
        for check, value in (
            (self.command_panel.grid_check, self.viewport.show_grid),
            (self.command_panel.edged_check, self.viewport.edged_faces),
        ):
            if check.isChecked() != value:
                check.blockSignals(True)
                check.setChecked(value)
                check.blockSignals(False)

    def _set_show_grid(self, on: bool) -> None:
        self.viewport.show_grid = on
        self.viewport.update()

    def _set_edged_faces(self, on: bool) -> None:
        self.viewport.edged_faces = on
        self.viewport.update()

    def set_view(self, name: str) -> None:
        """Standard camera views."""
        self.viewport.apply_standard_view(name)

    def set_theme(self, theme_id: str) -> None:
        """Apply a UI theme immediately and remember it for the next launch."""
        from xraysim.gui.theme import apply_theme

        applied = apply_theme(theme_id, persist=True)
        action = self.theme_actions.get(applied)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        theme_label = action.text() if action is not None else applied
        self.status_message.setText(f"Theme: {theme_label}")

    # ------------------------------------------------------------------ undo
    def undo(self) -> None:
        """Ctrl+Z."""
        if self.stack.undo():
            self.on_scene_edited()
            self.status_message.setText("Undo")

    def redo(self) -> None:
        """Ctrl+Y."""
        if self.stack.redo():
            self.on_scene_edited()
            self.status_message.setText("Redo")

    def _update_undo_actions(self) -> None:
        """Keep the Edit menu labels in step with the stack."""
        self.undo_action.setEnabled(self.stack.can_undo)
        self.redo_action.setEnabled(self.stack.can_redo)
        self.undo_action.setText(
            f"&Undo {self.stack.undo_label}" if self.stack.can_undo else "&Undo"
        )
        self.redo_action.setText(
            f"&Redo {self.stack.redo_label}" if self.stack.can_redo else "&Redo"
        )

    # ------------------------------------------------------------------ files
    # ------------------------------------------------------------------ session paths
    def _remembered_dir(self, key: str) -> str:
        """The directory a file dialog of this kind should open in (section 5.1).

        Session state, not a preference: it is machine-specific, it changes constantly,
        and it must never travel in a scene file or a shared config.
        """
        from xraysim.core.settings import settings

        return str(settings().get(f"session.{key}") or "")

    def _remember_dir(self, key: str, path: str) -> None:
        """Record the directory a file was chosen from, and add it to the recent list."""
        from xraysim.core.settings import settings

        if not path:
            return
        store = settings()
        store.set(f"session.{key}", str(Path(path).parent))
        if key == "last_scene_dir":
            limit = int(store.get("app.recent_files"))
            recent = [p for p in list(store.get("session.recent") or []) if p != path]
            store.set("session.recent", ([path, *recent])[: max(limit, 0)])

    def new_scene(self) -> None:
        """Reset to a default scene."""
        self._swap_scene(_default_scene())

    def open_scene(self) -> None:
        """Load a scene from JSON."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open scene", self._remembered_dir("last_scene_dir"),
            "xraysim scene (*.json)",
        )
        if not path:
            return
        self._remember_dir("last_scene_dir", path)
        try:
            self._swap_scene(load_scene(path))
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not open scene", str(exc))

    def save_scene_as(self) -> None:
        """Save the scene to JSON."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save scene",
            str(Path(self._remembered_dir("last_scene_dir")) / "scene.json"),
            "xraysim scene (*.json)",
        )
        if not path:
            return
        self._remember_dir("last_scene_dir", path)
        self._capture_scene_settings()
        save_scene(self.scene, path)
        self.status_message.setText(f"Saved {Path(path).name}")

    def _swap_scene(self, scene: Scene) -> None:
        """Replace the current scene, rebuilding everything that references it."""
        self.renderer.stop()
        self.scene = scene
        self._sync_scene_settings(scene)
        self.stack = CommandStack(scene)
        self.viewport.scene = scene
        self.viewport.invalidate_mesh_cache()
        self.viewport.selected_id = None
        self.scene_explorer.scene = scene
        self.scene_explorer.stack = self.stack
        self.material_editor.scene = scene
        self.material_editor.stack = self.stack
        self.mesh_health.scene = scene
        self.command_panel.scene = scene
        self.command_panel.stack = self.stack
        self.hierarchy_panel.bind(scene, self.stack)
        self.radiographic_panel.bind(scene, self.stack)
        if self.align_dialog is not None:
            self.align_dialog.close()
            self.align_dialog = None

        self.renderer = self._make_renderer(scene)
        self.renderer.start()
        self.on_scene_edited()
        self.viewport.zoom_extents(all_objects=True)

    def import_mesh(self) -> None:
        """Import one or more meshes."""
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Import mesh", self._remembered_dir("last_mesh_dir"),
            "Meshes (*.obj *.stl *.ply *.off)",
        )
        if paths:
            self._remember_dir("last_mesh_dir", paths[0])
        for path in paths:
            try:
                from xraysim.geometry.mesh_io import MeshImportOptions, load_mesh_file

                nodes = load_mesh_file(path, MeshImportOptions())
                self.stack.begin_group(f"Import {Path(path).name}")
                for node in nodes:
                    name = node.metadata.get("material_name", "ICRU-44 Soft Tissue")
                    node.material_index = self.scene.materials.ensure(name)
                    node.priority = self.scene.materials[node.material_index].priority
                    self.stack.execute(AddNodeCommand(node))
                self.stack.end_group()
            except Exception as exc:
                QtWidgets.QMessageBox.critical(self, "Import failed", f"{path}:\n{exc}")
        self.on_scene_edited()
        self.viewport.zoom_extents(all_objects=True)

    # ------------------------------------------------------------------ drag and drop
    def import_dropped_files(self, paths: Any, point: Any = None) -> None:
        """Import files dragged into the viewport (spec v2 section 6).

        One drop is **one undo entry**, however many files and however many objects each
        of them turns into: the gesture the user made was "put these in the scene", and
        that is the thing they will want to take back.

        A dropped scene file is not an import at all -- it replaces everything -- so it
        is handled separately and never mixed into a multi-file drop.
        """
        from xraysim.core.import_policy import classify_path
        from xraysim.gui.dialogs.import_options import (
            DropImportOptions,
            ImportOptionsDialog,
        )

        chosen = [Path(p) for p in (paths or [])]
        if not chosen:
            return

        scenes = [p for p in chosen if classify_path(p) == "scene"]
        if scenes:
            if len(chosen) > 1:
                QtWidgets.QMessageBox.information(
                    self, "Import",
                    "A scene file replaces the whole scene, so it cannot be dropped "
                    "together with objects to import. Drop it on its own.",
                )
                return
            self._open_dropped_scene(scenes[0])
            return

        options = DropImportOptions.from_settings()
        suggested = self._suggest_axis_convention(chosen, options)
        from xraysim.core.settings import settings

        if bool(settings().get("import.ask_every_time")):
            dialog = ImportOptionsDialog(chosen, options, suggested, parent=self)
            if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                return
            options = dialog.options()
        elif suggested is not None:
            # Never applied silently, even with prompting off: the heuristic reads a
            # bounding box, and a wrong answer mirrors anatomy.
            logger.info(
                "the dropped geometry looks Y-up; import.axis_convention is %r and was "
                "left alone. Set it explicitly if the model arrives lying down.",
                options.axis_convention,
            )

        placed = 0
        with self.stack.group(f"Import {len(chosen)} file(s)"):
            for path in chosen:
                try:
                    placed += self._import_one_dropped(path, options, point)
                except Exception as exc:
                    logger.exception("drop import failed: %s", path)
                    QtWidgets.QMessageBox.critical(
                        self, "Import failed", f"{path.name}:\n{exc}"
                    )
        if not placed:
            return

        self._remember_dir("last_mesh_dir", str(chosen[0]))
        self.on_scene_edited()
        self.status_message.setText(
            f"Imported {placed} object(s) from {len(chosen)} file(s)"
        )

    def _open_dropped_scene(self, path: Path) -> None:
        """A dropped ``.json`` replaces the scene, with a confirmation first."""
        answer = QtWidgets.QMessageBox.question(
            self, "Open scene",
            f"Replace the current scene with {path.name}?",
            QtWidgets.QMessageBox.StandardButton.Open
            | QtWidgets.QMessageBox.StandardButton.Cancel,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Open:
            return
        try:
            self._swap_scene(load_scene(path))
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not open scene", str(exc))
            return
        self._remember_dir("last_scene_dir", str(path))

    def _suggest_axis_convention(self, paths: list[Path], options: Any) -> str | None:
        """Peek at the first mesh's proportions to pre-select an axis convention.

        Reads one file's bounding box, not all of them: this is a hint for a dialog, and
        parsing a folder of meshes twice to fill in a combo box is not worth the wait.
        """
        from xraysim.core.import_policy import classify_path, detect_axis_convention

        if options.axis_convention != "as_authored":
            return None
        first = next((p for p in paths if classify_path(p) == "mesh"), None)
        if first is None:
            return None
        try:
            import trimesh

            loaded = trimesh.load(str(first), process=False, force="mesh")
            bounds = np.asarray(loaded.bounds, dtype=np.float64)
            if bounds.shape != (2, 3):
                # An unreadable file loads to something with no bounds at all. This is a
                # hint for a combo box; the real error belongs to the import itself.
                return None
            return detect_axis_convention(bounds[0], bounds[1])
        except Exception as exc:
            logger.debug("could not pre-read %s for an axis hint: %s", first.name, exc)
            return None

    def _import_one_dropped(self, path: Path, options: Any, point: Any) -> int:
        """Import one dropped file inside the caller's undo group. Returns node count."""
        from xraysim.core.import_policy import classify_path

        kind = classify_path(path)
        if kind == "volume":
            return self._import_dropped_volume(path, options, point)
        if kind == "mesh":
            return self._import_dropped_mesh(path, options, point)
        return 0

    def _import_dropped_mesh(self, path: Path, options: Any, point: Any) -> int:
        """Load, rotate, place, check the size, and add -- as commands."""
        from xraysim.core.import_policy import apply_axis_convention, judge_scale
        from xraysim.core.settings import settings
        from xraysim.geometry.mesh_io import MeshImportOptions, load_mesh_file

        nodes = load_mesh_file(
            path,
            MeshImportOptions(
                scale_to_mm=float(options.scale_to_mm),
                default_material=options.default_material,
                repair=bool(options.run_mesh_repair),
            ),
        )
        if not nodes:
            return 0

        for node in nodes:
            if options.axis_convention != "as_authored":
                node.vertices = apply_axis_convention(
                    node.vertices, options.axis_convention
                ).astype(node.vertices.dtype)
                node.metadata["axis_convention"] = options.axis_convention

        # One diagonal for the whole file: the user dropped a model, not a set of
        # unrelated parts, and warning once per group of an OBJ would be forty warnings.
        lo = np.min([np.asarray(n.vertices).min(axis=0) for n in nodes], axis=0)
        hi = np.max([np.asarray(n.vertices).max(axis=0) for n in nodes], axis=0)
        verdict = judge_scale(
            float(np.linalg.norm(hi - lo)),
            float(settings().get("import.plausible_min_mm")),
            float(settings().get("import.plausible_max_mm")),
        )
        if not verdict:
            from xraysim.gui.dialogs.import_options import warn_non_modally

            self._import_warning = warn_non_modally(
                self, f"Check the scale of {path.name}", verdict.message
            )

        offset = self._drop_offset(point, lo, hi)
        for node in nodes:
            name = (
                options.default_material
                if options.material_strategy == "single"
                else node.metadata.get("material_name", options.default_material)
            )
            node.material_index = self.scene.materials.ensure(name)
            node.priority = int(options.default_priority)
            node.transform.translation = node.transform.translation + offset
            self.stack.execute(AddNodeCommand(node))

        if options.material_strategy == "prompt":
            self._flag_guessed_materials(path, nodes)
        return len(nodes)

    def _flag_guessed_materials(self, path: Path, nodes: list[Any]) -> None:
        """Name the objects whose material was a fallback, not an inference.

        The 'prompt' strategy's whole value: a wrong *inferred* material is visible in the
        name, a wrong *default* one is not -- it silently makes bone out of soft tissue at
        the attenuation stage, where nothing in the viewport shows it.
        """
        from xraysim.gui.dialogs.import_options import warn_non_modally

        guessed = [n.name for n in nodes if not n.metadata.get("material_inferred")]
        if not guessed:
            return
        shown = ", ".join(guessed[:8])
        more = "" if len(guessed) <= 8 else f", and {len(guessed) - 8} more"
        self._import_warning = warn_non_modally(
            self,
            f"Check the materials in {path.name}",
            f"No naming rule matched {len(guessed)} object(s), so each took the default "
            f"material: {shown}{more}.",
        )

    def _import_dropped_volume(self, path: Path, options: Any, point: Any) -> int:
        """Volumes carry their own units and orientation, so only placement applies."""
        from xraysim.geometry.hu_map import hu_maps
        from xraysim.geometry.volume_io import VolumeImportOptions, load_volume

        chosen_map = hu_maps.get(options.hu_map) or hu_maps["schneider_default"]
        indices = {
            n: self.scene.materials.ensure(n) for n in chosen_map.material_names
        }
        node, _raw = load_volume(
            path, VolumeImportOptions(hu_map=chosen_map), material_indices=indices
        )
        # Below meshes by default, so an implant mesh overrides CT voxels (section 6.3).
        node.priority = -1
        lo, hi = node.bounds_local()
        node.transform.translation = node.transform.translation + self._drop_offset(
            point, lo, hi
        )
        self.stack.execute(AddNodeCommand(node))
        return 1

    @staticmethod
    def _drop_offset(point: Any, lo: Any, hi: Any) -> np.ndarray:
        """Translation that seats an object's base at the drop point.

        The *base*, not the centre: everything dropped onto the grid or onto a surface is
        being stood on it, and centring would bury half of it.
        """
        if point is None:
            return np.zeros(3)
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        base = np.array([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2]])
        return np.asarray(point, dtype=np.float64) - base

    def _ask_volume_path(self) -> str:
        """Ask for a NIfTI file or a DICOM directory, whichever the user has.

        The two live behind one action because they produce the same node; asking which
        kind first is what keeps a NIfTI import from starting with a folder picker the user
        has to dismiss.
        """
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Import volume")
        box.setText("What are you importing?")
        nifti = box.addButton("NIfTI file...", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        dicom = box.addButton(
            "DICOM series folder...", QtWidgets.QMessageBox.ButtonRole.AcceptRole
        )
        box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        box.exec()

        if box.clickedButton() is nifti:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Import NIfTI", self._remembered_dir("last_volume_dir"),
                "NIfTI (*.nii *.nii.gz);;All files (*)",
            )
            self._remember_dir("last_volume_dir", path)
            return path
        if box.clickedButton() is dicom:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Import DICOM series", self._remembered_dir("last_volume_dir")
            )
            self._remember_dir("last_volume_dir", chosen)
            return chosen
        return ""

    def import_volume(self) -> None:
        """Import a CT volume (DICOM directory or NIfTI file)."""
        path = self._ask_volume_path()
        if not path:
            return
        progress = QtWidgets.QProgressDialog("Importing volume...", "", 0, 0, self)
        progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        progress.show()
        QtWidgets.QApplication.processEvents()
        try:
            node = self.scene.add_volume(path)
            self.status_message.setText(
                f"Imported {node.name} {node.shape_zyx}, "
                f"{node.orientation_convention} orientation (see Log)"
            )
        except Exception as exc:
            logger.exception("volume import failed: %s", path)
            QtWidgets.QMessageBox.critical(
                self, "Import failed", f"{path}:\n{exc}\n\nSee the Log dock for the traceback."
            )
        finally:
            progress.close()
        self.on_scene_edited()
        self.viewport.zoom_extents(all_objects=True)

    def export_image(self) -> None:
        """Write the current render to disk with its sidecar."""
        if self.render_view._result is None:
            QtWidgets.QMessageBox.information(self, "Nothing to export", "Render first (F9).")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export image",
            str(Path(self._remembered_dir("last_export_dir")) / "render.tiff"),
            "TIFF (*.tiff);;PNG (*.png);;NumPy (*.npy)",
        )
        if not path:
            return
        self._remember_dir("last_export_dir", path)
        out = self.render_view._result.save(path, sidecar=True)
        self.status_message.setText(f"Wrote {out.name} + sidecar JSON")

    # ------------------------------------------------------------------ rendering
    def _make_renderer(self, scene: Scene) -> ProgressiveRenderer:
        """Build the progressive renderer with the interactive rung pinned.

        Pinning the preview settings keeps the interactive rung responsive: F9 raises the
        full render to the detector's native resolution without dragging the preview up
        with it (section 7.4).
        """
        return ProgressiveRenderer(
            scene,
            base_settings=RenderSettings(
                aovs=("intensity", "lambda", "object_id"),
                subsamples=1,
                resolution_scale=1.0,
            ),
            on_result=self._on_render_result_threadsafe,
            on_error=lambda exc: logger.error("render failed: %s", exc),
        )

    def _preview_settings(self) -> RenderSettings:
        """Settings for the interactive preview rung."""
        from xraysim.core.settings import settings

        return RenderSettings(
            aovs=("intensity", "object_id"),
            subsamples=1,
            resolution_scale=float(
                settings().get("viewport.performance.xray_preview_scale")
            ),
            apply_noise=False,
            apply_postproc=False,
            apply_mtf=False,
        )

    def schedule_preview(self) -> None:
        """Ask for a preview render soon, coalescing bursts of edits."""
        if not self.autoshade_action.isChecked():
            return
        if not self.dock_render.isVisible():
            return
        if not self._preview_timer.isActive():
            self._preview_timer.start()

    def _request_preview(self) -> None:
        """Queue one interactive render, cancelling any full render in flight."""
        self.renderer.interactive_settings = self._preview_settings()
        self.renderer.notify_interaction()

    def render_now(self) -> None:
        """F9: full-quality render into the Render View."""
        self.renderer.base_settings = self.command_panel.render_settings()
        self.status_message.setText("Rendering...")
        self.renderer.request_full()

    def auto_exposure(self) -> None:
        """AEC-like mAs solve (section 4.3)."""
        from xraysim.api.facade import auto_exposure

        target = self.command_panel.aec_target_ugy()
        try:
            mas = auto_exposure(self.scene, target_kerma_ugy=target)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Auto exposure failed", str(exc))
            return
        self.command_panel.mas_spin.setValue(mas)
        self.status_message.setText(f"AEC: {mas:.3f} mAs for {target:.2f} uGy")

    def _on_render_result_threadsafe(
        self, result: Any, quality: RenderQuality, generation: int
    ) -> None:
        """Called on the worker thread; hand off to the UI thread via a queued signal."""
        self.renderReady.emit(result, quality)

    def _on_render_result(self, result: Any, quality: RenderQuality) -> None:
        """UI-thread render result handler."""
        self.render_view.set_result(result)
        stats = self.renderer.stats
        self.status_fps.setText(
            f"{quality.value}: {stats.get('last_seconds', 0) * 1e3:.0f} ms "
            f"({stats.get('last_fps', 0):.1f} fps)"
        )
        if result.aovs.overflow_count:
            self.status_message.setText(
                f"WARNING: {result.aovs.overflow_count} pixels exceeded MAX_HITS "
                "-- those pixels are physically wrong (see the overflow AOV)"
            )

    # ------------------------------------------------------------------ status
    def _update_status(self) -> None:
        """Refresh the status bar readouts."""
        sid = self.scene.sid_mm
        sod = self.scene.sod_mm
        mag = self.scene.magnification
        if np.isfinite(sid) and np.isfinite(sod):
            self.status_geometry.setText(
                f"SID {sid:.0f} mm | SOD {sod:.0f} mm | mag {mag:.3f}"
            )
        node = self.selected_node()
        count = len(self.viewport.selected_ids)
        if node is not None:
            position = node.transform.translation
            extra = f" +{count - 1}" if count > 1 else ""
            self.status_mode.setText(
                f"{self.viewport.gizmo_mode} [{self.viewport.gizmo_space}] | "
                f"{node.name}{extra} "
                f"({position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f}) mm"
            )
        else:
            target = self.viewport.camera.target
            self.status_mode.setText(
                f"{self.viewport.gizmo_mode} [{self.viewport.gizmo_space}] | "
                f"pivot ({target[0]:.0f}, {target[1]:.0f}, {target[2]:.0f}) mm"
            )

    def show_preferences(self) -> None:
        """Open the schema-generated Preferences dialog (spec v2 section 5.6).

        Modeless, because most of what it changes is viewport appearance and the point is
        to see the effect while adjusting it.
        """
        from xraysim.gui.dialogs.preferences import PreferencesDialog

        if self.preferences_dialog is None:
            self.preferences_dialog = PreferencesDialog(parent=self)
            self.preferences_dialog.finished.connect(self._on_preferences_closed)
        self.preferences_dialog.show()
        self.preferences_dialog.raise_()
        self.preferences_dialog.activateWindow()

    def _on_preferences_closed(self, _result: int) -> None:
        """Pick up any rebound shortcuts as soon as the dialog is dismissed."""
        self.refresh_shortcuts()

    def _sync_scene_settings(self, scene: Scene) -> None:
        """Push a scene's stored settings into the SCENE layer of the store.

        The previous scene's overrides are dropped first; leaking a crop box or a window
        width from one patient's scene into the next is exactly the kind of quiet error
        the tier separation exists to prevent.
        """
        from xraysim.core.settings import Layer, settings

        store = settings()
        with store.batch():
            store.clear_layer(Layer.SCENE)
            if scene.settings:
                store.update(scene.settings, layer=Layer.SCENE)

    def _capture_scene_settings(self) -> None:
        """Copy the SCENE layer back onto the scene, ready to be saved."""
        from xraysim.core.settings import Layer, settings

        self.scene.settings = settings().layer_values(Layer.SCENE)

    def show_shortcuts(self) -> None:
        """The current keymap, read from the settings layer rather than a literal table."""
        from xraysim.core.settings import keymap

        current = keymap()
        lines: list[str] = []
        for category in current.categories():
            lines.append(f"\n{category}")
            for action in current:
                if action.category != category:
                    continue
                keys = ", ".join(current.bindings(action.id)) or "-"
                lines.append(f"  {keys:<18s} {action.label}")
        lines.append("\nMouse")
        lines.append(MOUSE_BINDINGS)
        lines.append("\nEdit shortcuts in File > Preferences > Keymap.")
        QtWidgets.QMessageBox.information(self, "Shortcuts", "\n".join(lines))

    def show_limitations(self) -> None:
        """Surface the honest caveats in the UI, not only in the docs."""
        QtWidgets.QMessageBox.information(
            self, "Known limitations",
            "* Scatter is OFF by default. Without it, chest radiographs have\n"
            "  unrealistically high contrast (clinical SPR without a grid is 2-5).\n"
            "* No Rayleigh scattering, no phase contrast, no motion blur.\n"
            "* Geometry is rigid: no deformation, no breathing motion.\n"
            "* Volume sampling interpolates density trilinearly but takes material by\n"
            "  nearest neighbour, which is a deliberate, documented approximation.\n"
            "* The fast focal-spot blur uses a single effective object plane.\n"
            "* Cosmetic post-processing is non-physical and appearance-only.\n\n"
            "See docs/limitations.md for the full list.",
        )

    def show_gl_diagnostics(self) -> None:
        """Report what the viewport and the X-ray renderer are actually running on.

        The two are independent, and saying so plainly is the point: a broken 3D preview
        does not mean a broken renderer.
        """
        from xraysim.render.backend import available_backends, get_backend

        lines = []
        if self.gl_environment is not None:
            lines.append(self.gl_environment.describe())
        if self.viewport.gl_available:
            lines.append(f"3D viewport OpenGL: {self.viewport.renderer_name}")
        else:
            lines.append("3D viewport OpenGL: UNAVAILABLE")
            lines.append(f"  {self.viewport._gl_error}")

        backend = get_backend("auto")
        lines += [
            "",
            "X-ray renderer (independent of OpenGL):",
            f"  backend: {backend.name}",
            f"  device:  {backend.device_description()}",
            f"  available: {', '.join(available_backends())}",
        ]
        QtWidgets.QMessageBox.information(self, "Graphics diagnostics", "\n".join(lines))

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Shut the render thread down cleanly."""
        self._preview_timer.stop()
        self.renderer.stop()
        super().closeEvent(event)


def _unique_name(scene: Scene, base: str) -> str:
    """A scene-unique display name derived from ``base``."""
    existing = {node.name for node in scene}
    stem = base.rstrip("0123456789") or base
    for i in range(2, 1000):
        candidate = f"{stem}{i:02d}"
        if candidate not in existing:
            return candidate
    return f"{base}_copy"


def _default_scene() -> Scene:
    """A ready-to-use starting scene: chest PA technique, water phantom."""
    from xraysim.api.presets import CHEST_PA, DR_CSI_43x43

    scene = Scene()
    scene.name = "untitled"
    scene.add_source(CHEST_PA.make_source())
    scene.add_detector(DR_CSI_43x43.make(), pixels=(1024, 1024))
    scene.place_source_detector(sid=CHEST_PA.sid_mm, view="PA", isocenter=np.zeros(3))
    return scene
