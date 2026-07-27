"""Main window (specification section 10.2).

Layout::

    +-----------------------------------------------+--------------+
    |  Menu bar / main toolbar                      |              |
    +-----------------------------------------------+  Command     |
    |                                               |  Panel       |
    |         3D Viewport                           |  +--------+  |
    |         (Shaded / Wireframe / X-ray)          |  |Create  |  |
    |                         +--------+            |  |Modify  |  |
    |                         |ViewCube|            |  |Display |  |
    |                         +--------+            |  |Render  |  |
    |                                               |  +--------+  |
    +-----------------------------------------------+              |
    |  Status bar: coords, SID/SOD/mag, fps, mode   |              |
    +-----------------------------------------------+--------------+
    Dockable: Scene Explorer | Material Editor | X-ray Render View | Mesh Health | Log

Every scene mutation goes through the :class:`~xraysim.core.commands.CommandStack`
(section 10.4). No widget in this package mutates a scene directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from xraysim.api.facade import RenderSettings
from xraysim.core.commands import AddNodeCommand, CommandStack, TransformCommand
from xraysim.core.logging_config import get_logger
from xraysim.core.scene import Scene
from xraysim.core.serialize import load_scene, save_scene
from xraysim.gui.panels.command_panel import CommandPanel
from xraysim.gui.panels.material_editor import MaterialEditor
from xraysim.gui.panels.render_view import LogPanel, MeshHealthPanel, RenderView
from xraysim.gui.panels.scene_explorer import SceneExplorer
from xraysim.gui.viewport.gl_viewport import GLViewport, ShadingMode
from xraysim.render.progressive import ProgressiveRenderer, RenderQuality

logger = get_logger(__name__)


class MainWindow(QtWidgets.QMainWindow):
    """The application shell."""

    renderReady = QtCore.Signal(object, object)

    def __init__(self, scene: Scene | None = None) -> None:
        super().__init__()
        self.scene = scene if scene is not None else _default_scene()
        self.stack = CommandStack(self.scene)
        self.gl_environment: Any = None

        self.setWindowTitle("xraysim")
        self.resize(1600, 950)

        self.viewport = GLViewport(self.scene)
        self.setCentralWidget(self.viewport)

        self.command_panel = CommandPanel(self.scene, self.stack)
        self.scene_explorer = SceneExplorer(self.scene, self.stack)
        self.material_editor = MaterialEditor(self.scene, self.stack)
        self.render_view = RenderView()
        self.mesh_health = MeshHealthPanel(self.scene)
        self.log_panel = LogPanel()

        self._build_docks()
        self._build_menus()
        self._build_toolbar()
        self._build_statusbar()
        self._connect()

        self.renderer = ProgressiveRenderer(
            self.scene,
            base_settings=RenderSettings(
                aovs=("intensity", "object_id"), subsamples=1, resolution_scale=0.5
            ),
            on_result=self._on_render_result_threadsafe,
            on_error=lambda exc: logger.error("render failed: %s", exc),
        )
        self.renderer.start()
        self.renderReady.connect(self._on_render_result)

        self.command_panel.refresh_beam_quality()
        self.viewport.zoom_extents(all_objects=True)
        self._update_status()

    # ------------------------------------------------------------------ layout
    def _build_docks(self) -> None:
        """Create the dockable panels."""
        right = QtWidgets.QDockWidget("Command Panel", self)
        right.setWidget(self.command_panel)
        right.setMinimumWidth(330)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, right)
        self.dock_command = right

        explorer = QtWidgets.QDockWidget("Scene Explorer", self)
        explorer.setWidget(self.scene_explorer)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, explorer)
        self.dock_explorer = explorer

        materials = QtWidgets.QDockWidget("Material Editor", self)
        materials.setWidget(self.material_editor)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, materials)
        self.dock_materials = materials

        render = QtWidgets.QDockWidget("X-ray Render View", self)
        render.setWidget(self.render_view)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, render)
        self.dock_render = render

        health = QtWidgets.QDockWidget("Mesh Health", self)
        health.setWidget(self.mesh_health)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, health)
        self.dock_health = health

        log = QtWidgets.QDockWidget("Log", self)
        log.setWidget(self.log_panel)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, log)
        self.dock_log = log

        self.tabifyDockWidget(health, log)
        self.tabifyDockWidget(render, health)
        render.raise_()
        self.splitDockWidget(explorer, materials, QtCore.Qt.Orientation.Vertical)

    def _build_menus(self) -> None:
        """Menu bar."""
        file_menu = self.menuBar().addMenu("&File")
        self._action(file_menu, "&New Scene", "Ctrl+N", self.new_scene)
        self._action(file_menu, "&Open Scene...", "Ctrl+O", self.open_scene)
        self._action(file_menu, "&Save Scene As...", "Ctrl+S", self.save_scene_as)
        file_menu.addSeparator()
        self._action(file_menu, "Import &Mesh...", "Ctrl+I", self.import_mesh)
        self._action(file_menu, "Import &Volume...", "Ctrl+Shift+I", self.import_volume)
        file_menu.addSeparator()
        self._action(file_menu, "&Export Image...", "Ctrl+E", self.export_image)
        file_menu.addSeparator()
        self._action(file_menu, "E&xit", "Ctrl+Q", self.close)

        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = self._action(edit_menu, "&Undo", "Ctrl+Z", self.undo)
        self.redo_action = self._action(edit_menu, "&Redo", "Ctrl+Y", self.redo)

        view_menu = self.menuBar().addMenu("&View")
        for label, key, name in (
            ("&Top", "T", "top"), ("&Left", "L", "left"),
            ("&Front", "F", "front"), ("&Perspective", "P", "perspective"),
        ):
            view_menu.addAction(
                self._action(view_menu, label, key, lambda _=False, n=name: self.set_view(n))
            )
        view_menu.addSeparator()
        self._action(view_menu, "Zoom &Extents", "Z", lambda: self.viewport.zoom_extents(True))
        view_menu.addSeparator()
        for dock in (
            self.dock_explorer, self.dock_materials, self.dock_render,
            self.dock_health, self.dock_log, self.dock_command,
        ):
            view_menu.addAction(dock.toggleViewAction())

        render_menu = self.menuBar().addMenu("&Render")
        self._action(render_menu, "&Render Now", "F9", self.render_now)
        self._action(
            render_menu, "&ActiveShade (X-ray viewport)", "F10", self.toggle_activeshade
        )
        render_menu.addSeparator()
        self._action(render_menu, "Auto &Exposure (AEC)", None, self.auto_exposure)

        help_menu = self.menuBar().addMenu("&Help")
        self._action(help_menu, "&Shortcuts", None, self.show_shortcuts)
        self._action(help_menu, "&Limitations", None, self.show_limitations)
        self._action(help_menu, "&Graphics diagnostics", None, self.show_gl_diagnostics)

    def _action(
        self, menu: QtWidgets.QMenu, text: str, shortcut: str | None, slot: Any
    ) -> QtGui.QAction:
        """Create and register a menu action."""
        action = QtGui.QAction(text, self)
        if shortcut:
            action.setShortcut(QtGui.QKeySequence(shortcut))
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    def _build_toolbar(self) -> None:
        """Main toolbar with the transform-mode buttons."""
        bar = self.addToolBar("Main")
        bar.setMovable(False)

        self.mode_group = QtGui.QActionGroup(self)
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

        bar.addSeparator()
        self.shading_combo = QtWidgets.QComboBox()
        self.shading_combo.addItems([m.value for m in ShadingMode])
        self.shading_combo.currentTextChanged.connect(self.set_shading)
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
        self.viewport.selectionChanged.connect(self.on_selection)
        self.viewport.transformDragFinished.connect(self.on_transform_drag)
        self.viewport.statusMessage.connect(self.status_message.setText)
        self.viewport.cameraChanged.connect(self._update_status)

        self.scene_explorer.selectionChanged.connect(self.on_selection)
        self.command_panel.renderRequested.connect(self.render_now)
        self.command_panel.sceneEdited.connect(self.on_scene_edited)
        self.material_editor.materialChanged.connect(self.on_scene_edited)

        self.command_panel.grid_check.toggled.connect(
            lambda on: (setattr(self.viewport, "show_grid", on), self.viewport.update())
        )
        self.command_panel.edged_check.toggled.connect(
            lambda on: (setattr(self.viewport, "edged_faces", on), self.viewport.update())
        )
        self.command_panel.shading_combo.currentTextChanged.connect(self.set_shading)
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

    # ------------------------------------------------------------------ actions
    def on_selection(self, node_id: str) -> None:
        """Synchronise selection across viewport, explorer and Modify panel."""
        self.viewport.selected_id = node_id or None
        self.scene_explorer.select(node_id)
        self.command_panel.set_node(node_id or None)
        self.viewport.update()
        self._update_status()

    def on_transform_drag(self, node_id: str, transform: Any) -> None:
        """Commit a viewport gizmo drag as one undoable command (section 10.4)."""
        self.stack.execute(TransformCommand(node_id, transform))
        self.command_panel.set_node(node_id)
        self.on_scene_edited()

    def on_scene_edited(self) -> None:
        """Refresh dependent panels and re-render the preview."""
        self.scene_explorer.refresh()
        self.mesh_health.refresh()
        self.material_editor.refresh()
        self.viewport.invalidate_mesh_cache()
        self.viewport.update()
        self._update_status()
        self._update_undo_actions()
        if self.viewport.shading is ShadingMode.XRAY:
            self.renderer.notify_interaction()

    def set_gizmo_mode(self, mode: str) -> None:
        """Q / W / E / R."""
        self.viewport.gizmo_mode = mode
        self.status_mode.setText(f"Mode: {mode}")
        self.viewport.update()

    def set_shading(self, name: str) -> None:
        """Switch viewport shading, including ActiveShade."""
        for mode in ShadingMode:
            if mode.value == name:
                self.viewport.shading = mode
                break
        if self.shading_combo.currentText() != name:
            self.shading_combo.setCurrentText(name)
        if self.command_panel.shading_combo.currentText() != name:
            self.command_panel.shading_combo.setCurrentText(name)
        if self.viewport.shading is ShadingMode.XRAY:
            self.renderer.request_interactive()
        self.viewport.update()

    def toggle_activeshade(self) -> None:
        """F10."""
        target = (
            ShadingMode.SHADED.value
            if self.viewport.shading is ShadingMode.XRAY
            else ShadingMode.XRAY.value
        )
        self.set_shading(target)

    def set_view(self, name: str) -> None:
        """Standard camera views."""
        self.viewport.camera.set_standard_view(name)
        self.viewport.update()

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
    def new_scene(self) -> None:
        """Reset to a default scene."""
        self._swap_scene(_default_scene())

    def open_scene(self) -> None:
        """Load a scene from JSON."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open scene", "", "xraysim scene (*.json)"
        )
        if not path:
            return
        try:
            self._swap_scene(load_scene(path))
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not open scene", str(exc))

    def save_scene_as(self) -> None:
        """Save the scene to JSON."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save scene", "scene.json", "xraysim scene (*.json)"
        )
        if not path:
            return
        save_scene(self.scene, path)
        self.status_message.setText(f"Saved {Path(path).name}")

    def _swap_scene(self, scene: Scene) -> None:
        """Replace the current scene, rebuilding everything that references it."""
        self.renderer.stop()
        self.scene = scene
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

        self.renderer = ProgressiveRenderer(
            scene,
            base_settings=RenderSettings(
                aovs=("intensity", "object_id"), resolution_scale=0.5
            ),
            on_result=self._on_render_result_threadsafe,
        )
        self.renderer.start()
        self.on_scene_edited()
        self.viewport.zoom_extents(all_objects=True)

    def import_mesh(self) -> None:
        """Import one or more meshes."""
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Import mesh", "", "Meshes (*.obj *.stl *.ply *.off)"
        )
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

    def import_volume(self) -> None:
        """Import a CT volume (DICOM directory or NIfTI file)."""
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Import DICOM series")
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Import NIfTI", "", "NIfTI (*.nii *.nii.gz)"
            )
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
            QtWidgets.QMessageBox.critical(self, "Import failed", str(exc))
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
            self, "Export image", "render.tiff", "TIFF (*.tiff);;PNG (*.png);;NumPy (*.npy)"
        )
        if not path:
            return
        out = self.render_view._result.save(path, sidecar=True)
        self.status_message.setText(f"Wrote {out.name} + sidecar JSON")

    # ------------------------------------------------------------------ rendering
    def render_now(self) -> None:
        """F9: full-quality render into the Render View."""
        self.renderer.base_settings = RenderSettings(
            aovs=("intensity", "lambda", "object_id"),
            subsamples=1,
            resolution_scale=1.0,
            apply_noise=self.command_panel.noise_check.isChecked(),
            apply_postproc=self.command_panel.postproc_check.isChecked(),
        )
        self.status_message.setText("Rendering...")
        self.renderer.request_full()

    def auto_exposure(self) -> None:
        """AEC-like mAs solve (section 4.3)."""
        from xraysim.api.facade import auto_exposure

        try:
            mas = auto_exposure(self.scene, target_kerma_ugy=2.5)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Auto exposure failed", str(exc))
            return
        self.command_panel.mas_spin.setValue(mas)
        self.status_message.setText(f"AEC: {mas:.3f} mAs for 2.5 uGy")

    def _on_render_result_threadsafe(
        self, result: Any, quality: RenderQuality, generation: int
    ) -> None:
        """Called on the worker thread; hand off to the UI thread via a queued signal."""
        self.renderReady.emit(result, quality)

    def _on_render_result(self, result: Any, quality: RenderQuality) -> None:
        """UI-thread render result handler."""
        self.render_view.set_result(result)
        if self.viewport.shading is ShadingMode.XRAY:
            self.viewport.set_xray_image(np.asarray(result.intensity))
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
        target = self.viewport.camera.target
        self.status_mode.setText(
            f"Mode: {self.viewport.gizmo_mode} | pivot ({target[0]:.0f}, "
            f"{target[1]:.0f}, {target[2]:.0f}) mm"
        )

    def show_shortcuts(self) -> None:
        """The section 10.3 shortcut table."""
        QtWidgets.QMessageBox.information(
            self, "Shortcuts",
            "MMB drag           Pan\n"
            "Alt + MMB          Orbit\n"
            "Ctrl + Alt + MMB   Zoom\n"
            "Wheel              Zoom (cursor-centred)\n"
            "Z                  Zoom extents (selection)\n"
            "Ctrl+Shift+Z       Zoom extents all\n"
            "Q / W / E / R      Select / Move / Rotate / Scale\n"
            "S / A              Toggle snap / angle snap\n"
            "G                  Toggle grid\n"
            "F3 / F4            Wireframe / edged faces\n"
            "T / L / F / P      Top / Left / Front / Perspective\n"
            "Ctrl+Z / Ctrl+Y    Undo / Redo\n"
            "Space              Lock selection\n"
            "F9 / F10           Render / ActiveShade",
        )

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
        self.renderer.stop()
        super().closeEvent(event)


def _default_scene() -> Scene:
    """A ready-to-use starting scene: chest PA technique, water phantom."""
    from xraysim.api.presets import CHEST_PA, DR_CSI_43x43

    scene = Scene()
    scene.name = "untitled"
    scene.add_source(CHEST_PA.make_source())
    scene.add_detector(DR_CSI_43x43.make(), pixels=(1024, 1024))
    scene.place_source_detector(sid=CHEST_PA.sid_mm, view="PA", isocenter=np.zeros(3))
    return scene
