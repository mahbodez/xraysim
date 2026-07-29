"""Drag-and-drop import (spec v2 section 6, phase P7).

The policy half needs no widget and is tested without one -- classification, the axis
heuristic and the plausibility check are the parts with judgement in them. The Qt half
drives real drop events against the real viewport, because the bugs drag-and-drop
actually has (a mime type that is never accepted, a drop that lands behind the camera,
an import that costs four undo entries) live entirely in the wiring.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from xraysim.core.import_policy import (
    apply_axis_convention,
    axis_matrix,
    classify_path,
    detect_axis_convention,
    droppable_paths,
    judge_scale,
)


# --------------------------------------------------------------------------- policy
class TestClassification:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("femur.obj", "mesh"),
            ("FEMUR.STL", "mesh"),
            ("body.ply", "mesh"),
            ("thing.off", "mesh"),
            ("chest.nii", "volume"),
            ("chest.nii.gz", "volume"),
            ("slice.dcm", "volume"),
            ("study.json", "scene"),
            ("notes.txt", None),
            ("render.tiff", None),
        ],
    )
    def test_extensions(self, name: str, expected: str | None) -> None:
        assert classify_path(name) == expected

    def test_a_dicom_directory_is_a_volume(self, tmp_path: Path) -> None:
        (tmp_path / "IM0001.dcm").write_bytes(b"")
        assert classify_path(tmp_path) == "volume"

    def test_an_extensionless_series_is_still_a_volume(self, tmp_path: Path) -> None:
        """Plenty of exported series are named IM000001 with no suffix at all."""
        (tmp_path / "IM000001").write_bytes(b"")
        assert classify_path(tmp_path) == "volume"

    def test_a_folder_of_meshes_is_not_a_volume(self, tmp_path: Path) -> None:
        (tmp_path / "a.obj").write_bytes(b"")
        assert classify_path(tmp_path) is None

    def test_an_empty_folder_is_not_a_volume(self, tmp_path: Path) -> None:
        assert classify_path(tmp_path) is None

    def test_droppable_filters_and_preserves_order(self) -> None:
        given = ["notes.txt", "b.stl", "a.obj", "render.png"]
        assert [p.name for p in droppable_paths(given)] == ["b.stl", "a.obj"]


class TestAxisConvention:
    def test_the_matrices_are_rotations_not_mirrors(self) -> None:
        """A mirror turns a left femur into a right one, which nothing would flag."""
        for name, matrix in (
            ("y_up_to_z_up", axis_matrix("y_up_to_z_up")),
            ("z_up_to_y_up", axis_matrix("z_up_to_y_up")),
        ):
            assert np.linalg.det(matrix) == pytest.approx(1.0), name
            assert matrix @ matrix.T == pytest.approx(np.eye(3)), name

    def test_the_two_conversions_are_inverses(self) -> None:
        points = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
        there = apply_axis_convention(points, "y_up_to_z_up")
        back = apply_axis_convention(there, "z_up_to_y_up")
        assert back == pytest.approx(points)

    def test_y_up_becomes_z_up(self) -> None:
        """A model standing along +Y ends up standing along +Z."""
        up = apply_axis_convention(np.array([[0.0, 1.0, 0.0]]), "y_up_to_z_up")[0]
        assert up == pytest.approx([0.0, 0.0, 1.0])

    def test_as_authored_changes_nothing(self) -> None:
        points = np.array([[1.0, 2.0, 3.0]])
        assert apply_axis_convention(points, "as_authored") == pytest.approx(points)

    def test_an_unknown_name_is_the_identity(self) -> None:
        assert axis_matrix("something_else") == pytest.approx(np.eye(3))

    def test_a_tall_y_bounding_box_is_detected(self) -> None:
        assert (
            detect_axis_convention(np.zeros(3), np.array([300.0, 1700.0, 200.0]))
            == "y_up_to_z_up"
        )

    def test_a_tall_z_bounding_box_says_nothing(self) -> None:
        assert detect_axis_convention(np.zeros(3), np.array([300.0, 200.0, 1700.0])) is None

    def test_a_cube_says_nothing(self) -> None:
        """No opinion is a valid answer; a guess from a cube is not."""
        assert detect_axis_convention(np.zeros(3), np.ones(3) * 100.0) is None

    def test_a_degenerate_box_says_nothing(self) -> None:
        assert detect_axis_convention(np.zeros(3), np.zeros(3)) is None


class TestScalePlausibility:
    def test_a_reasonable_size_passes(self) -> None:
        verdict = judge_scale(450.0, 30.0, 3000.0)
        assert verdict
        assert verdict.message == ""
        assert verdict.suggestion is None

    def test_a_model_authored_in_metres_is_caught_and_a_factor_offered(self) -> None:
        verdict = judge_scale(0.45, 30.0, 3000.0)
        assert not verdict
        assert verdict.suggestion == pytest.approx(1000.0)
        assert "1000x" in verdict.message

    def test_a_model_authored_in_microns_is_caught(self) -> None:
        verdict = judge_scale(450_000.0, 30.0, 3000.0)
        assert not verdict
        assert verdict.suggestion == pytest.approx(0.001)

    def test_the_suggestion_is_a_power_of_ten(self) -> None:
        """Unitless formats go wrong in unit steps; '847.3x' is a number nobody chose."""
        for diagonal in (0.37, 4.1, 91_234.0, 2.2e6):
            verdict = judge_scale(diagonal, 30.0, 3000.0)
            assert verdict.suggestion is not None
            assert np.log10(verdict.suggestion) == pytest.approx(
                round(np.log10(verdict.suggestion))
            )

    def test_the_boundaries_are_inclusive(self) -> None:
        assert judge_scale(30.0, 30.0, 3000.0)
        assert judge_scale(3000.0, 30.0, 3000.0)

    def test_a_zero_sized_import_is_reported_rather_than_divided_by(self) -> None:
        verdict = judge_scale(0.0, 30.0, 3000.0)
        assert not verdict
        assert "no measurable size" in verdict.message
        assert verdict.suggestion is None

    def test_the_message_names_the_bound_it_missed(self) -> None:
        assert "3000" in judge_scale(9e5, 30.0, 3000.0).message
        assert "30" in judge_scale(0.5, 30.0, 3000.0).message


# --------------------------------------------------------------------------- Qt half
pytest.importorskip("PySide6")
pytest.importorskip("trimesh")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from xraysim.core.nodes import MeshNode  # noqa: E402
from xraysim.gui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():  # type: ignore[no-untyped-def]
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(qapp):  # type: ignore[no-untyped-def]
    win = MainWindow()
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    qapp.processEvents()


@pytest.fixture
def cube(tmp_path: Path) -> Path:
    """A 100 mm cube named so no material rule matches it."""
    import trimesh

    path = tmp_path / "widget.stl"
    trimesh.creation.box(extents=[100.0, 100.0, 100.0]).export(str(path))
    return path


def url_mime(*paths: Path) -> QtCore.QMimeData:
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(p)) for p in paths])
    return mime


def drag_enter(widget, mime) -> QtGui.QDragEnterEvent:  # type: ignore[no-untyped-def]
    event = QtGui.QDragEnterEvent(
        QtCore.QPoint(widget.width() // 2, widget.height() // 2),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    widget.dragEnterEvent(event)
    return event


def drop(widget, mime) -> QtGui.QDropEvent:  # type: ignore[no-untyped-def]
    event = QtGui.QDropEvent(
        QtCore.QPointF(widget.width() / 2, widget.height() / 2),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    widget.dropEvent(event)
    return event


@pytest.fixture
def silent_import(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """Import without the options dialog, and capture any non-modal warning."""
    from xraysim.core.settings import settings
    from xraysim.gui.dialogs import import_options

    settings().set("import.ask_every_time", False)
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        import_options,
        "warn_non_modally",
        lambda _parent, title, text: warnings.append((title, text)),
    )
    return warnings


pytestmark_gui = pytest.mark.gui


@pytest.mark.gui
class TestDropAcceptance:
    def test_a_supported_file_is_accepted(self, window, cube) -> None:  # type: ignore[no-untyped-def]
        assert drag_enter(window.viewport, url_mime(cube)).isAccepted()

    def test_an_unsupported_file_is_refused(self, window, tmp_path) -> None:  # type: ignore[no-untyped-def]
        other = tmp_path / "notes.txt"
        other.write_text("hello", encoding="utf-8")
        assert not drag_enter(window.viewport, url_mime(other)).isAccepted()

    def test_a_mixed_drag_is_accepted_for_the_part_it_understands(
        self, window, cube, tmp_path
    ) -> None:  # type: ignore[no-untyped-def]
        other = tmp_path / "notes.txt"
        other.write_text("hello", encoding="utf-8")
        assert drag_enter(window.viewport, url_mime(cube, other)).isAccepted()

    def test_plain_text_is_still_refused(self, window) -> None:  # type: ignore[no-untyped-def]
        mime = QtCore.QMimeData()
        mime.setText("some text")
        assert not drag_enter(window.viewport, mime).isAccepted()


@pytest.mark.gui
class TestDropImport:
    def test_a_dropped_mesh_becomes_a_node(self, window, cube, silent_import) -> None:  # type: ignore[no-untyped-def]
        before = len(list(window.scene))
        drop(window.viewport, url_mime(cube))
        assert len(list(window.scene)) == before + 1
        assert any(n.name == "widget" for n in window.scene)

    def test_one_drop_is_one_undo_entry(self, window, cube, silent_import) -> None:  # type: ignore[no-untyped-def]
        """However many files, and however many objects each turns into."""
        before = len(list(window.scene))
        drop(window.viewport, url_mime(cube, cube))
        assert len(list(window.scene)) == before + 2

        window.stack.undo()
        assert len(list(window.scene)) == before

    def test_the_drop_is_redoable(self, window, cube, silent_import) -> None:  # type: ignore[no-untyped-def]
        before = len(list(window.scene))
        drop(window.viewport, url_mime(cube))
        window.stack.undo()
        window.stack.redo()
        assert len(list(window.scene)) == before + 1

    def test_an_unreadable_file_does_not_abort_the_rest_of_the_drop(
        self, window, cube, tmp_path, silent_import, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        broken = tmp_path / "broken.stl"
        broken.write_text("this is not an STL", encoding="utf-8")
        monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *a, **k: None)

        before = len(list(window.scene))
        drop(window.viewport, url_mime(broken, cube))
        assert len(list(window.scene)) == before + 1

    def test_an_implausible_size_warns_without_blocking(
        self, window, tmp_path, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        """Non-modal is specified: forty implausible files must not be forty clicks."""
        import trimesh

        tiny = tmp_path / "tiny.stl"
        trimesh.creation.box(extents=[0.001, 0.001, 0.001]).export(str(tiny))

        drop(window.viewport, url_mime(tiny))
        assert any("scale" in title.lower() for title, _text in silent_import)
        # Warned, and still imported.
        assert any(n.name == "tiny" for n in window.scene)

    def test_a_plausible_size_warns_about_nothing(
        self, window, cube, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        drop(window.viewport, url_mime(cube))
        assert not silent_import

    def test_the_unit_scale_setting_is_applied(
        self, window, tmp_path, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        import trimesh

        from xraysim.core.settings import settings

        metres = tmp_path / "metres.stl"
        trimesh.creation.box(extents=[0.5, 0.5, 0.5]).export(str(metres))
        settings().set("import.default_scale_to_mm", 1000.0)

        drop(window.viewport, url_mime(metres))
        node = next(n for n in window.scene if n.name == "metres")
        lo, hi = node.bounds_local()
        assert float(np.max(hi - lo)) == pytest.approx(500.0, rel=1e-3)

    def test_the_default_priority_setting_reaches_the_node(
        self, window, cube, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings

        settings().set("import.default_priority", 7)
        drop(window.viewport, url_mime(cube))
        assert next(n for n in window.scene if n.name == "widget").priority == 7

    def test_the_single_material_strategy_overrides_inference(
        self, window, cube, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings

        settings().set("import.material_strategy", "single")
        settings().set("import.default_material", "Titanium")
        drop(window.viewport, url_mime(cube))
        node = next(n for n in window.scene if n.name == "widget")
        assert window.scene.materials[node.material_index].name == "Titanium"

    def test_the_prompt_strategy_names_what_it_guessed(
        self, window, cube, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings

        settings().set("import.material_strategy", "prompt")
        drop(window.viewport, url_mime(cube))
        assert any("material" in title.lower() for title, _text in silent_import)

    def test_dropping_nothing_useful_does_nothing(
        self, window, tmp_path, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        other = tmp_path / "notes.txt"
        other.write_text("hello", encoding="utf-8")
        before = len(list(window.scene))
        event = drop(window.viewport, url_mime(other))
        assert len(list(window.scene)) == before
        assert not event.isAccepted()


@pytest.mark.gui
class TestDropPlacement:
    """Section 6.6: where a dropped object lands."""

    @staticmethod
    def _point(window, policy: str):  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings

        settings().set("import.drop_placement", policy)
        viewport = window.viewport
        return viewport.drop_point(
            QtCore.QPointF(viewport.width() / 2, viewport.height() / 2)
        )

    def test_world_origin(self, window) -> None:  # type: ignore[no-untyped-def]
        assert self._point(window, "world_origin") == pytest.approx(np.zeros(3))

    def test_scene_center(self, window) -> None:  # type: ignore[no-untyped-def]
        assert self._point(window, "scene_center") == pytest.approx(
            np.asarray(window.scene.center())
        )

    def test_cursor_on_grid_lands_on_the_grid_plane(self, window) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings

        settings().set("viewport.grid.plane", "xy")
        assert self._point(window, "cursor_on_grid")[2] == pytest.approx(0.0, abs=1e-6)

    def test_cursor_on_surface_uses_the_hover_ray(self, window) -> None:  # type: ignore[no-untyped-def]
        """The same query that decides the highlight, not a second one that disagrees."""
        viewport = window.viewport
        centre = QtCore.QPointF(viewport.width() / 2, viewport.height() / 2)
        hits = viewport._pick_hits(centre)
        if not hits:
            pytest.skip("nothing under the viewport centre in the default scene")

        aspect = viewport.width() / max(viewport.height(), 1)
        origin, direction = viewport.camera.ray_through_ndc(
            viewport._ndc(centre), aspect
        )
        expected = origin + direction * hits[0][0]
        assert self._point(window, "cursor_on_surface") == pytest.approx(expected)

    def test_cursor_on_surface_falls_back_to_the_grid_over_empty_space(
        self, window, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        """A zero distance would drop the object inside the camera."""
        from xraysim.gui.viewport.gl_viewport import GLViewport

        monkeypatch.setattr(GLViewport, "_pick_hits", lambda self, pos: [])
        point = self._point(window, "cursor_on_surface")
        assert np.all(np.isfinite(point))

    def test_volume_origin_without_a_volume_is_the_world_origin(self, window) -> None:  # type: ignore[no-untyped-def]
        assert self._point(window, "volume_origin") == pytest.approx(np.zeros(3))

    def test_a_dropped_mesh_is_seated_at_the_drop_point(
        self, window, cube, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        """Its base, not its centre: a dropped object is being stood on something."""
        from xraysim.core.settings import settings

        settings().set("import.drop_placement", "world_origin")
        drop(window.viewport, url_mime(cube))
        node = next(n for n in window.scene if n.name == "widget")
        lo, hi = node.bounds_world()
        assert float(lo[2]) == pytest.approx(0.0, abs=1e-6)
        assert (lo[0] + hi[0]) / 2 == pytest.approx(0.0, abs=1e-6)


@pytest.mark.gui
class TestDropAxisConvention:
    def test_the_convention_setting_rotates_the_geometry(
        self, window, tmp_path, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        import trimesh

        from xraysim.core.settings import settings

        # Tall along Y, as a Y-up authoring tool would export it.
        path = tmp_path / "standing.stl"
        trimesh.creation.box(extents=[100.0, 800.0, 100.0]).export(str(path))
        settings().set("import.axis_convention", "y_up_to_z_up")

        drop(window.viewport, url_mime(path))
        node = next(n for n in window.scene if n.name == "standing")
        lo, hi = node.bounds_local()
        extent = np.asarray(hi) - np.asarray(lo)
        assert int(np.argmax(extent)) == 2, "the model should now stand along Z"
        assert node.metadata["axis_convention"] == "y_up_to_z_up"

    def test_the_heuristic_is_never_applied_on_its_own(
        self, window, tmp_path, silent_import, caplog
    ) -> None:  # type: ignore[no-untyped-def]
        """With prompting off, a detected convention is logged and *not* used."""
        import trimesh

        path = tmp_path / "standing.stl"
        trimesh.creation.box(extents=[100.0, 800.0, 100.0]).export(str(path))

        with caplog.at_level("INFO"):
            drop(window.viewport, url_mime(path))
        node = next(n for n in window.scene if n.name == "standing")
        lo, hi = node.bounds_local()
        assert int(np.argmax(np.asarray(hi) - np.asarray(lo))) == 1, "geometry was rotated"
        assert "looks Y-up" in caplog.text


@pytest.mark.gui
class TestDropOptionsDialog:
    def test_the_dialog_is_shown_when_asked_for(
        self, window, cube, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings
        from xraysim.gui.dialogs.import_options import ImportOptionsDialog

        settings().set("import.ask_every_time", True)
        shown: list[ImportOptionsDialog] = []
        monkeypatch.setattr(
            ImportOptionsDialog,
            "exec",
            lambda self: (shown.append(self), QtWidgets.QDialog.DialogCode.Rejected)[1],
        )
        before = len(list(window.scene))
        drop(window.viewport, url_mime(cube))

        assert shown, "no options dialog appeared"
        assert len(list(window.scene)) == before, "cancelling still imported"

    def test_the_dialog_defaults_come_from_the_settings(self, qapp) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.settings import settings
        from xraysim.gui.dialogs.import_options import (
            DropImportOptions,
            ImportOptionsDialog,
        )

        settings().set("import.default_scale_to_mm", 25.4)
        settings().set("import.default_priority", 5)
        dialog = ImportOptionsDialog([Path("a.obj")], DropImportOptions.from_settings())
        assert dialog.options().scale_to_mm == pytest.approx(25.4)
        assert dialog.options().default_priority == 5

    def test_a_detected_convention_is_preselected_not_applied(self, qapp) -> None:  # type: ignore[no-untyped-def]
        from xraysim.gui.dialogs.import_options import (
            DropImportOptions,
            ImportOptionsDialog,
        )

        dialog = ImportOptionsDialog(
            [Path("a.obj")], DropImportOptions(), suggested_axis="y_up_to_z_up"
        )
        assert dialog.options().axis_convention == "y_up_to_z_up"

    def test_choices_do_not_leak_back_into_the_store(
        self, window, cube, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        """"Just this once, in metres" must not become the permanent default."""
        from xraysim.core.settings import settings
        from xraysim.gui.dialogs.import_options import ImportOptionsDialog

        settings().set("import.ask_every_time", True)
        settings().set("import.default_scale_to_mm", 1.0)

        def accept(self):  # type: ignore[no-untyped-def]
            self.scale.setValue(1000.0)
            return QtWidgets.QDialog.DialogCode.Accepted

        monkeypatch.setattr(ImportOptionsDialog, "exec", accept)
        monkeypatch.setattr(
            "xraysim.gui.dialogs.import_options.warn_non_modally",
            lambda *a, **k: None,
        )
        drop(window.viewport, url_mime(cube))
        assert settings().get("import.default_scale_to_mm") == pytest.approx(1.0)


@pytest.mark.gui
class TestDroppedScene:
    def test_a_scene_file_asks_before_replacing_everything(
        self, window, tmp_path, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.serialize import save_scene

        path = save_scene(window.scene, tmp_path / "other.json")
        asked: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "question",
            lambda *a, **k: (
                asked.append("asked"),
                QtWidgets.QMessageBox.StandardButton.Cancel,
            )[1],
        )
        drop(window.viewport, url_mime(Path(path)))
        assert asked

    def test_a_scene_cannot_be_dropped_alongside_objects(
        self, window, cube, tmp_path, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        from xraysim.core.serialize import save_scene

        path = save_scene(window.scene, tmp_path / "other.json")
        told: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "information", lambda *a, **k: told.append(str(a[2]))
        )
        before = len(list(window.scene))
        drop(window.viewport, url_mime(Path(path), cube))
        assert told
        assert len(list(window.scene)) == before


@pytest.mark.gui
class TestDroppedVolume:
    def test_a_dropped_nifti_is_imported_and_undoable(
        self, window, tmp_path, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        sitk = pytest.importorskip("SimpleITK")
        from xraysim.core.nodes import VolumeNode

        image = sitk.GetImageFromArray(np.full((4, 8, 8), 40, dtype=np.int16))
        image.SetSpacing((1.0, 1.0, 2.0))
        path = tmp_path / "ct.nii.gz"
        sitk.WriteImage(image, str(path))

        drop(window.viewport, url_mime(path))
        volumes = [n for n in window.scene if isinstance(n, VolumeNode)]
        assert len(volumes) == 1

        # Volume import used to bypass the command stack entirely, so this is the point.
        window.stack.undo()
        assert not [n for n in window.scene if isinstance(n, VolumeNode)]

    def test_a_dropped_volume_sits_below_meshes(
        self, window, tmp_path, silent_import
    ) -> None:  # type: ignore[no-untyped-def]
        """So an implant mesh overrides CT voxels (section 6.3)."""
        sitk = pytest.importorskip("SimpleITK")
        from xraysim.core.nodes import VolumeNode

        image = sitk.GetImageFromArray(np.full((4, 8, 8), 40, dtype=np.int16))
        path = tmp_path / "ct.nii.gz"
        sitk.WriteImage(image, str(path))

        drop(window.viewport, url_mime(path))
        volume = next(n for n in window.scene if isinstance(n, VolumeNode))
        assert volume.priority == -1
        assert all(
            volume.priority <= n.priority for n in window.scene if isinstance(n, MeshNode)
        )
