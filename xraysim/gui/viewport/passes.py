"""The GL render passes: geometry, IDs, resolve, outlines and the wire helpers.

Split out of ``gl_viewport.py``; the behaviour is unchanged. The mixin is only
ever mixed into :class:`~xraysim.gui.viewport.gl_viewport.GLViewport` and uses
its attributes (``_ctx``, ``targets``, ``camera``, ``scene``, ...). See
``docs/viewport.md`` for the pass order and for why the fallback is loud.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from xraysim.core.logging_config import get_logger
from xraysim.core.nodes import DetectorNode, MeshNode, SourceNode, VolumeNode
from xraysim.core.pivot import PivotMode, pivot_world
from xraysim.gui.viewport.uniforms import _rgb, _set, _write
from xraysim.gui.viewport.volume_preview import (
    crop_bounds,
    hu_map_for,
    orientation_labels,
    slice_quads,
)

__all__ = ["GIZMO_OVERLAY_ALPHA", "RenderPassesMixin"]

logger = get_logger(__name__)

GIZMO_OVERLAY_ALPHA = 0.30


class RenderPassesMixin:
    """Everything that submits GL work for a frame."""

    def _build_grid(self) -> None:
        """One quad; the grid itself is analytic in the fragment shader (section 1.3)."""
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        vbo = self._ctx.buffer(quad.tobytes())
        self._grid_vao = self._ctx.vertex_array(self._grid_prog, [(vbo, "2f", "in_position")])

    def _mesh_buffers(self, node: MeshNode) -> tuple[Any, Any]:
        """Upload (and cache) a mesh's position/normal/barycentric buffers.

        The barycentric attribute is what makes "edged faces" a shading option rather than
        a second draw call: the fragment shader knows its distance to the nearest edge, so
        there is no wireframe pass, no polygon offset and no z-fighting.
        """
        key = f"{node.node_id}:{node.faces.shape[0]}"
        cached = self._mesh_cache.get(key)
        if cached is not None:
            return cached, self._id_cache[key]

        v = np.asarray(node.vertices, dtype=np.float32)
        f = np.asarray(node.faces, dtype=np.int32)
        tri = v[f]
        face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])

        # Smooth, area-weighted vertex normals. Uploading *face* normals here instead --
        # which is what this did -- bakes faceting into the buffer, and then the "flat"
        # shading mode has nothing left to flatten: every mode renders identically and the
        # setting looks broken. The cross product is already area-weighted (its length is
        # twice the triangle area), so accumulating it unnormalised is the weighting.
        vertex_normals = np.zeros_like(v, dtype=np.float64)
        for corner in range(3):
            np.add.at(vertex_normals, f[:, corner], face_normals)
        lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
        # A vertex whose faces cancel out -- a degenerate or non-manifold seam -- has no
        # meaningful smooth normal, so it falls back to the face normal of one of them.
        degenerate = (lengths < 1e-12).ravel()
        vertex_normals = vertex_normals / np.maximum(lengths, 1e-12)
        normals = vertex_normals[f].reshape(-1, 3)
        if degenerate.any():
            face_unit = face_normals / np.maximum(
                np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-12
            )
            fallback = np.repeat(face_unit, 3, axis=0)
            normals = np.where(degenerate[f].reshape(-1, 1), fallback, normals)
        normals = normals.astype(np.float32)
        positions = tri.reshape(-1, 3).astype(np.float32)
        bary = np.tile(np.eye(3, dtype=np.float32), (tri.shape[0], 1))
        data = np.hstack([positions, normals, bary]).ravel()

        vbo = self._ctx.buffer(data.tobytes())
        vao = self._ctx.vertex_array(
            self._prog, [(vbo, "3f 3f 3f", "in_position", "in_normal", "in_bary")]
        )
        id_vao = self._ctx.vertex_array(self._id_prog, [(vbo, "3f 3x4 3x4", "in_position")])
        self._mesh_cache[key] = vao
        self._id_cache[key] = id_vao
        return vao, id_vao

    def invalidate_mesh_cache(self, node_id: str | None = None) -> None:
        """Drop cached GL buffers after a geometry change.

        Volume textures go with them. They are keyed by node id, so a scene reload that
        reuses an id -- opening a second scene written by the same session -- would
        otherwise show the previous patient's voxels inside the new bounding box.
        """
        if node_id is None:
            self._mesh_cache.clear()
            self._id_cache.clear()
        else:
            for cache in (self._mesh_cache, self._id_cache):
                for key in [k for k in cache if k.startswith(f"{node_id}:")]:
                    del cache[key]
        self._volumes.forget(node_id)

    def _report_fallback(self, reason: str, *, exc_info: bool = False) -> None:
        """Say -- once, at ERROR, with a traceback -- that the direct path has taken over.

        The fallback is deliberately invisible to the user: a driver quirk must degrade
        the preview, not blank the widget. That is exactly why it has to be loud here,
        because what it silently costs is not subtle -- MSAA, the gradient background, the
        resolve pass and every selection outline, for the rest of the session -- and it
        has been mistaken for a shading, anti-aliasing or clipping bug more than once.

        Reported once per session because ``paintGL`` runs at frame rate. The state dumped
        with it is what separates a real driver limit from a bug in one of the passes: a
        stale hovered id, an id buffer that does not contain what something is asking to
        outline, or an empty scene are all things the pass itself got wrong.
        """
        if self._fallback_reported:
            return
        self._fallback_reported = True
        meshes = sum(1 for n in self.scene if isinstance(n, MeshNode) and n.visible)
        volumes = sum(1 for n in self.scene if isinstance(n, VolumeNode) and n.visible)
        stale = self.hovered_id is not None and self.hovered_id not in self._id_order
        logger.error(
            "viewport fell back to the direct path: %s.\n"
            "  This is permanent for the session; it costs MSAA, the gradient background, "
            "the resolve pass and every selection outline.\n"
            "  renderer      %s (%s)\n"
            "  targets       %d x %d, %d sample(s) of %d requested, valid=%s\n"
            "  render scale  %.3g%s\n"
            "  scene         %d visible mesh(es), %d visible volume(s), %d id(s) in the "
            "ID buffer\n"
            "  hovered       %r%s\n"
            "  selection     %r",
            reason,
            getattr(self.capabilities, "renderer", "?"),
            getattr(self.capabilities, "version", "?"),
            self.targets.size[0],
            self.targets.size[1],
            self.targets.samples,
            self._requested_samples(self.config, self._is_interactive()),
            self.targets.valid,
            self._last_render_scale,
            " (interactive)" if self._is_interactive() else "",
            meshes,
            volumes,
            len(self._id_order),
            self.hovered_id,
            " -- STALE, not in the ID buffer" if stale else "",
            self._selection,
            exc_info=exc_info,
        )

    def _paint_offscreen(self) -> None:
        """The multi-pass path: geometry, IDs, resolve, outlines (section 1.2)."""
        import time

        started = time.perf_counter()
        marks: list[tuple[str, float]] = []

        def mark(name: str) -> None:
            marks.append((name, time.perf_counter()))

        config = self.config
        interactive = self._is_interactive()
        scale = self._render_scale(config, interactive)
        self._last_render_scale = scale
        ratio = self.devicePixelRatioF()
        size = (
            max(int(self.width() * ratio * scale), 1),
            max(int(self.height() * ratio * scale), 1),
        )
        self._update_auto_clip()
        samples = self._requested_samples(config, interactive)
        if not self._offscreen_disabled:
            self.targets.ensure(self._ctx, size, samples)
        if not self.targets.valid:
            # No offscreen targets on this driver: fall back to drawing straight into
            # Qt's framebuffer. Worse-looking, never broken. `ViewportTargets.ensure` has
            # already logged why the build failed; this says what the failure costs.
            self._report_fallback(f"no offscreen targets for {size[0]}x{size[1]} at {samples}x")
            self._paint_direct()
            return
        self._effective_samples = self.targets.samples

        aspect = size[0] / max(size[1], 1)
        vp = self.camera.view_projection(aspect).astype(np.float32)

        target = self.targets.geometry_target()
        target.use()
        self._active_fbo = target
        self._ctx.viewport = (0, 0, *size)
        self._ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self._draw_background(config)
        self._draw_scene(config, vp, size)
        self.targets.resolve()
        mark("raster")

        self._draw_id_pass(vp, size)
        self._sample_hover(size, ratio, scale)
        mark("ids")

        # Present: resolved colour, optional FXAA, then the screen-space outline and the
        # overlays that must not be anti-aliased into the ID buffer.
        self._qt_fbo.use()
        self._ctx.viewport = (
            0,
            0,
            max(int(self.width() * ratio), 1),
            max(int(self.height() * ratio), 1),
        )
        self._ctx.clear(0.0, 0.0, 0.0, 1.0)
        self._present(config, size)
        mark("resolve")
        self._draw_outlines(config, size)
        mark("outline")
        self._draw_overlays(self.width() / max(self.height(), 1), vp)
        mark("overlay")

        previous = started
        for name, at in marks:
            self._pass_ms[name] = (at - previous) * 1000.0
            previous = at
        self._frame_ms = (previous - started) * 1000.0

    def _draw_scene(self, config: Any, vp: NDArray[np.float32], size: tuple[int, int]) -> None:
        """Grid and geometry into the (possibly multisampled) geometry target."""
        import moderngl

        if config.grid.visible:
            self._draw_grid(config, vp, size)

        wireframe = config.shading.mode == "wireframe"
        self._ctx.wireframe = wireframe
        if config.shading.backface_culling and not wireframe:
            self._ctx.enable(moderngl.CULL_FACE)

        volumes: list[VolumeNode] = []
        for node in self.scene:
            if not node.visible:
                continue
            if isinstance(node, MeshNode) and node.n_triangles:
                self._draw_mesh(node, vp)
            elif isinstance(node, VolumeNode) and node.density.size:
                if config.volume.show_bbox or config.helpers.show_volume_bounds:
                    self._draw_volume_box(node, vp)
                volumes.append(node)
            elif (isinstance(node, SourceNode) and config.helpers.show_source) or (
                isinstance(node, DetectorNode) and config.helpers.show_detector
            ):
                self._draw_gadget(node, vp)

        self._ctx.disable(moderngl.CULL_FACE)
        self._ctx.wireframe = False
        # Slices are semi-transparent, so they go after every opaque draw. Depth *testing*
        # stays on -- a mesh in front of the volume must still occlude it -- while depth
        # *writing* is off, so two slices of the same volume blend instead of one of them
        # winning the whole crossing line.
        self._draw_volume_slices(config, volumes, vp)
        self._draw_beam_helpers(config, vp)

    def _paint_direct(self) -> None:
        """Fallback path when offscreen targets could not be created."""
        self._update_auto_clip()
        aspect = self.width() / max(self.height(), 1)
        vp = self.camera.view_projection(aspect).astype(np.float32)
        self._qt_fbo.use()
        self._active_fbo = self._qt_fbo
        self._ctx.clear(0.16, 0.16, 0.17, 1.0)
        self._draw_scene(self.config, vp, (self.width(), self.height()))
        self._draw_overlays(aspect, vp)

    def _draw_overlays(self, aspect: float, vp: NDArray[np.float32] | None = None) -> None:
        """Gizmo, pivots and the ViewCube, drawn last and never into the ID buffer."""
        helpers = self.config.helpers
        if vp is not None:
            self._draw_gizmo(vp)
            if helpers.world_axes:
                self._draw_world_axes(vp)
            if helpers.safe_frame:
                self._draw_safe_frame(aspect)
        if helpers.view_cube:
            self._draw_view_cube(aspect)

    # ------------------------------------------------------------------ quality
    def _is_interactive(self) -> bool:
        """True while the camera or a gizmo is being driven."""
        return self._navigation is not None or self.gizmo.dragging

    def _render_scale(self, config: Any, interactive: bool) -> float:
        """Render resolution factor, downgraded while navigating if configured.

        Only ever <= 1. Supersampling above 1 was offered as an "SSAA" mode and is gone:
        it duplicated this same mechanism in the opposite direction, for a framebuffer
        several times the size, while MSAA already resolves the geometry edges it was
        being asked to fix.
        """
        if interactive and config.aa.interactive_downgrade:
            return float(config.performance.interactive_render_scale)
        return 1.0

    def _requested_samples(self, config: Any, interactive: bool) -> int:
        """MSAA sample count, clamped to what the driver reports (section 1.2)."""
        if interactive and config.aa.interactive_downgrade:
            return 1
        if config.aa.mode != "msaa":
            return 1
        requested = int(config.aa.msaa_samples)
        if self.capabilities is None:
            return max(1, requested)
        return self.capabilities.clamp_samples(requested)

    @property
    def effective_samples(self) -> int:
        """The sample count actually in use, for Preferences and diagnostics."""
        return self._effective_samples

    # ------------------------------------------------------------------ passes
    def _screen_quad(self, program: Any) -> Any:
        """A cached full-screen triangle strip for one program."""
        key = id(program)
        vao = self._screen_vao.get(key)
        if vao is None:
            quad = np.array([-1, -1, 0, 0, 1, -1, 1, 0, -1, 1, 0, 1, 1, 1, 1, 1], dtype=np.float32)
            vbo = self._ctx.buffer(quad.tobytes())
            vao = self._ctx.vertex_array(program, [(vbo, "2f 2f", "in_position", "in_uv")])
            self._screen_vao[key] = vao
        return vao

    def _draw_background(self, config: Any) -> None:
        """Solid or gradient background, drawn with the depth test off."""
        import moderngl

        style = {"solid": 0, "gradient_vertical": 1, "gradient_horizontal": 2}
        self._ctx.disable(moderngl.DEPTH_TEST)
        _set(
            self._background_prog,
            top=_rgb(config.background.color_top),
            bottom=_rgb(config.background.color_bottom),
            style=style.get(config.background.style, 1),
            # The ground plane darkens the lower half of the *background*, below the
            # horizon of the grid plane, so a scene with nothing in it still reads as
            # having an up direction.
            ground=1 if config.background.ground_plane else 0,
            horizon=float(self._horizon_ndc()),
        )
        self._screen_quad(self._background_prog).render(mode=5)
        self._ctx.enable(moderngl.DEPTH_TEST)

    def _horizon_ndc(self) -> float:
        """Where the grid plane crosses the screen, in 0..1 from the bottom edge."""
        aspect = self.width() / max(self.height(), 1)
        vp = self.camera.view_projection(aspect)
        # A point far along the camera's forward direction, projected onto the grid plane.
        far = np.asarray(self.camera.target, dtype=np.float64).copy()
        plane = str(self.config.grid.plane)
        axis = {"XY": 2, "XZ": 1, "YZ": 0}.get(plane, 2)
        far[axis] = 0.0
        clip = vp @ np.array([*far, 1.0])
        if clip[3] <= 1e-9:
            return 0.5
        return float(np.clip((clip[1] / clip[3] + 1.0) * 0.5, 0.0, 1.0))

    def _draw_grid(self, config: Any, vp: NDArray[np.float32], size: tuple[int, int]) -> None:
        """The analytic grid (section 1.3)."""
        import moderngl

        grid = config.grid
        planes = {"XY": 0, "XZ": 1, "YZ": 2}
        far = max(float(self.camera.distance) * 12.0, 1000.0)
        centre = np.asarray(self.camera.target, dtype=np.float64)

        _write(self._grid_prog, "mvp", vp.T.astype(np.float32).tobytes())
        _set(self._grid_prog, center=tuple(float(v) for v in centre))
        _set(self._grid_prog, extent=far)
        _set(self._grid_prog, plane=planes.get(grid.plane, 0))
        _set(self._grid_prog, spacing=float(grid.spacing_mm))
        _set(self._grid_prog, subdivisions=int(grid.subdivisions))
        _set(self._grid_prog, adaptive=1 if grid.adaptive else 0)
        _set(self._grid_prog, major=_rgb(grid.major_color))
        _set(self._grid_prog, minor=_rgb(grid.minor_color))
        _set(self._grid_prog, axis_highlight=1 if grid.axis_highlight else 0)
        _set(self._grid_prog, axis_a=(0.80, 0.28, 0.28))
        _set(self._grid_prog, axis_b=(0.30, 0.75, 0.32))
        _set(self._grid_prog, fade_start=float(grid.fade_start))
        _set(self._grid_prog, fade_end=float(grid.fade_end))
        _set(self._grid_prog, far=far)
        _set(self._grid_prog, eye=tuple(float(v) for v in self.camera.eye))
        if not grid.draw_behind:
            self._ctx.disable(moderngl.DEPTH_TEST)
        self._grid_vao.render(mode=5)
        self._ctx.enable(moderngl.DEPTH_TEST)
        _ = size

    def _draw_id_pass(self, vp: NDArray[np.float32], size: tuple[int, int]) -> None:
        """Render object IDs at one sample per pixel (section 1.2, 2.1)."""
        import moderngl

        if self.targets.id_fbo is None:
            return
        self.targets.id_fbo.use()
        self._ctx.viewport = (0, 0, *size)
        # -1 means "no object". The attachment is R32F rather than R32I precisely so this
        # is an ordinary float clear: the integer clear path is one several drivers get
        # wrong, and float32 is exact for every ID a scene will ever hold.
        self.targets.id_fbo.clear(-1.0, -1.0, -1.0, -1.0, depth=1.0)
        self._ctx.disable(moderngl.BLEND)

        self._id_order = []
        for node in self.scene:
            if not node.visible:
                continue
            if isinstance(node, MeshNode) and node.n_triangles:
                _shaded, id_vao = self._mesh_buffers(node)
                model = node.transform.matrix().astype(np.float32)
                _write(self._id_prog, "mvp", (vp @ model).T.astype(np.float32).tobytes())
                _set(self._id_prog, id=float(len(self._id_order)))
                id_vao.render(moderngl.TRIANGLES)
                self._id_order.append(node.node_id)
        self._ctx.enable(moderngl.BLEND)

    def _present(self, config: Any, size: tuple[int, int]) -> None:
        """Blit the resolved colour to the widget, with optional FXAA and downsampling."""
        import moderngl

        if self.targets.resolved_texture is None:
            return
        self._ctx.disable(moderngl.DEPTH_TEST)
        self.targets.resolved_texture.use(0)
        _set(self._resolve_prog, color=0)
        self._screen_quad(self._resolve_prog).render(mode=5)
        _ = config, size
        self._ctx.enable(moderngl.DEPTH_TEST)

    def _flags_for(self, node_ids: list[str]) -> Any:
        """A 1-pixel-per-ID lookup texture marking membership of a set.

        Uploading a flag row is what lets an arbitrary multi-object selection be outlined
        in a single full-screen pass instead of one pass per object, which matters because
        each pass costs ``(2r+1)^2`` texture fetches per pixel (section 2.2).
        """
        count = max(len(self._id_order), 1)
        if self._flag_texture is None or self._flag_texture.width != count:
            if self._flag_texture is not None:
                self._flag_texture.release()
            self._flag_texture = self._ctx.texture((count, 1), 1, dtype="f4")
            self._flag_texture.filter = (0x2600, 0x2600)  # GL_NEAREST
        flags = np.zeros(count, dtype=np.float32)
        for node_id in node_ids:
            if node_id in self._id_order:
                flags[self._id_order.index(node_id)] = 1.0
        self._flag_texture.write(flags.tobytes())
        return self._flag_texture

    def _outline_passes(self, config: Any) -> list[tuple[list[str], str, bool]]:
        """The outline passes to draw, each ``(node ids, colour, silhouette)``.

        Contour lines go first because they surround everything, so selection and hover
        draw over them.

        **Both id sets are filtered against ``_id_order``**, which the ID pass rebuilds
        every frame from what it actually drew. An id held elsewhere can therefore be
        absent from it: deleting the node under the cursor is the ordinary way to produce
        that -- the cursor has not moved, and :meth:`_sample_hover` only refreshes on a
        mouse move -- and a volume, which never enters the ID buffer at all, can be
        hovered from the Scene Explorer.

        An unfiltered id reaches ``_id_order.index`` in :meth:`_draw_outlines` and raises
        ``ValueError``. ``paintGL`` answers an exception by disabling the offscreen path
        for the rest of the session, so the symptom is not a missing outline: it is a
        viewport that permanently loses MSAA, its gradient background and its resolve
        pass, from one Delete until the application is restarted.
        """
        styled = config.selection.outline_style in ("outline", "outline+rim")
        selected = [i for i in self._selection if i in self._id_order]
        hovered = self.hovered_id if self.hovered_id in self._id_order else None

        passes: list[tuple[list[str], str, bool]] = []
        if config.shading.silhouette:
            passes.append(([], "#101214", True))
        if styled and hovered and not self.is_selected(hovered):
            passes.append(([hovered], config.selection.hover_color, False))
        if styled and selected:
            colour = (
                config.selection.selected_hovered_color
                if hovered in selected
                else config.selection.selection_color
            )
            passes.append((selected, colour, False))
        return passes

    def _draw_outlines(self, config: Any, size: tuple[int, int]) -> None:
        """Screen-space contour, selection and hover outlines from the IDs (section 2.1)."""
        import moderngl

        if self.targets.id_texture is None:
            return
        passes = self._outline_passes(config)
        if not passes:
            return

        self._ctx.disable(moderngl.DEPTH_TEST)
        self.targets.id_texture.use(0)
        _set(
            self._outline_prog,
            ids=0,
            flags=1,
            radius=max(1, int(config.selection.outline_width)),
            show_occluded=0 if config.selection.show_occluded_outline == "off" else 1,
            occluded_opacity=float(config.selection.occluded_opacity),
        )
        for node_ids, colour, silhouette in passes:
            _set(self._outline_prog, silhouette=1 if silhouette else 0, color=_rgb(colour))
            if silhouette:
                # Every object is "in the set", so the boundary found is the union
                # silhouette; the target and flag texture are unused but must still be
                # bound to something valid.
                self._flags_for([]).use(1)
                _set(self._outline_prog, flag_count=0, target=-1.0)
            elif len(node_ids) == 1:
                self._flags_for([]).use(1)
                _set(
                    self._outline_prog,
                    flag_count=0,
                    target=float(self._id_order.index(node_ids[0])),
                )
            else:
                self._flags_for(node_ids).use(1)
                _set(self._outline_prog, flag_count=len(self._id_order), target=-1.0)
            self._screen_quad(self._outline_prog).render(mode=5)
        self._ctx.enable(moderngl.DEPTH_TEST)
        _ = size

    def _draw_beam_helpers(self, config: Any, vp: NDArray[np.float32]) -> None:
        """Central ray and collimated field outline (section 1.5)."""
        import moderngl

        source = self.scene.source_node
        detector = self.scene.detector_node
        if source is None or detector is None:
            return
        data: list[float] = []
        origin = source.transform.translation
        if config.helpers.show_central_ray:
            data += [*origin, 0.95, 0.80, 0.30, *detector.transform.translation, 0.95, 0.80, 0.30]
        cone = config.helpers.show_beam_cone or config.helpers.show_detector_frustum
        if cone or config.helpers.show_field_outline:
            lo, hi = detector.bounds_local()
            basis = detector.transform.matrix()[:3, :3]
            centre = detector.transform.translation
            corners = [
                centre + basis @ np.array([x, y, 0.0])
                for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))
            ]
            for index, corner in enumerate(corners):
                # The cone is the four rays from the focal spot; the field outline is the
                # rectangle they land on. They are separate toggles because the outline is
                # the one you want while framing and the cone is the one that clutters.
                if cone:
                    data += [*origin, 0.45, 0.70, 0.80, *corner, 0.45, 0.70, 0.80]
                if config.helpers.show_field_outline:
                    nxt = corners[(index + 1) % 4]
                    data += [*corner, 0.45, 0.70, 0.80, *nxt, 0.45, 0.70, 0.80]
        if not data:
            return
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=0.75)
        vao.render(moderngl.LINES)
        vbo.release()

    def _draw_mesh(self, node: MeshNode, vp: NDArray[np.float32], edge_pass: bool = False) -> None:
        """Draw one mesh with the preview shader."""
        import moderngl

        config = self.config
        vao, _id_vao = self._mesh_buffers(node)
        model = node.transform.matrix().astype(np.float32)
        mvp = (vp @ model).astype(np.float32)

        material = self.scene.materials[node.material_index]
        colour = np.array(material.color, dtype=np.float32)

        highlight = 0
        if node.node_id == self._drop_target_id:
            highlight = 2
        elif self.is_selected(node.node_id):
            highlight = 1

        rigs = {"headlight": 0, "three_point": 1, "studio": 2}
        mode = config.shading.mode
        _write(self._prog, "mvp", mvp.T.tobytes())
        _write(self._prog, "model", model.T.tobytes())
        _set(
            self._prog,
            color=tuple(float(c) for c in colour),
            eye=tuple(float(c) for c in self.camera.eye),
            alpha=1.0,
            selected=highlight,
            edged=1 if mode == "edged_faces" else 0,
            flat=1 if mode == "flat" else 0,
            matcap=1 if mode == "matcap" else 0,
            ambient=float(config.shading.ambient),
            two_sided=1 if config.shading.two_sided else 0,
            light_rig=rigs.get(config.shading.light_rig, 0),
            srgb=1 if config.color.srgb_output else 0,
            selection_color=_rgb(config.selection.selection_color),
        )
        vao.render(moderngl.TRIANGLES)
        _ = edge_pass

    def _draw_volume_box(self, node: VolumeNode, vp: NDArray[np.float32]) -> None:
        """Volumes are shown as a wireframe bounding box in the preview."""
        lo, hi = node.bounds_local()
        self._draw_box(
            lo,
            hi,
            node.transform.matrix(),
            vp,
            (0.35, 0.6, 0.85),
            selected=self.is_selected(node.node_id),
        )

    # ------------------------------------------------------------------ volume preview
    def _draw_volume_slices(
        self, config: Any, volumes: list[VolumeNode], vp: NDArray[np.float32]
    ) -> None:
        """Three LUT-coloured orthoslices per volume (section 3.8).

        A failure anywhere in here -- a driver that will not take a 3D texture, a volume
        larger than ``GL_MAX_3D_TEXTURE_SIZE`` even downsampled -- leaves the bounding box
        and nothing else. The preview is decorative; losing it must never cost the frame.
        """
        self._volume_label_points = []
        if str(config.volume.mode) != "slices" or not volumes or self._slice_prog is None:
            return
        fbo = self._active_fbo

        from xraysim.core.settings import settings

        lut = self._volume_lut()
        max_3d = self.capabilities.max_3d_texture if self.capabilities else 0
        budget = int(config.volume.preview_resolution_budget_mb)
        interpolation = str(config.volume.interpolation)
        downsample = bool(settings().get("import.volume_preview_downsample"))
        crop_lo, crop_hi = crop_bounds(config.volume.crop_box)

        if fbo is not None:
            fbo.depth_mask = False
        try:
            for node in volumes:
                try:
                    texture = self._volumes.volume_texture(
                        self._ctx, node, budget, max_3d, interpolation, downsample
                    )
                except Exception as exc:  # pragma: no cover - driver dependent
                    logger.warning("volume preview unavailable for %r: %s", node.name, exc)
                    continue
                if texture is None:
                    continue

                quads = slice_quads(node, config)
                if not quads:
                    continue

                palette = self._volumes.palette(
                    self._ctx,
                    lut,
                    hu_map_for(node),
                    texture.density_lo,
                    texture.density_hi,
                )
                texture.texture.use(location=0)
                palette.use(location=1)
                _write(self._slice_prog, "mvp", vp.T.tobytes())
                _set(
                    self._slice_prog,
                    volume=0,
                    lut=1,
                    density_lo=texture.density_lo,
                    density_hi=texture.density_hi,
                    opacity=float(config.volume.opacity_scale),
                    crop_lo=tuple(float(v) for v in crop_lo),
                    crop_hi=tuple(float(v) for v in crop_hi),
                    texel=texture.texel_size,
                    srgb=1 if config.color.srgb_output else 0,
                )
                for quad in quads:
                    self._draw_slice_quad(quad)
                if config.volume.show_slice_frames:
                    self._draw_slice_frames(quads, vp)
                if config.volume.show_orientation_labels:
                    self._volume_label_points += orientation_labels(node)
        finally:
            if fbo is not None:
                fbo.depth_mask = True

    def _draw_slice_quad(self, quad: Any) -> None:
        """One textured quad. The VBO is per-frame: three of them, at 96 bytes each."""
        import moderngl

        data = np.hstack([quad.world, quad.uvw]).astype(np.float32).ravel()
        vbo = self._ctx.buffer(data.tobytes())
        vao = self._ctx.vertex_array(self._slice_prog, [(vbo, "3f 3f", "in_position", "in_uvw")])
        vao.render(moderngl.TRIANGLE_STRIP)
        vbo.release()

    def _draw_slice_frames(self, quads: list[Any], vp: NDArray[np.float32]) -> None:
        """Outline each slice, so an all-air plane is still locatable."""
        import moderngl

        colours = ((0.90, 0.35, 0.35), (0.35, 0.85, 0.45), (0.40, 0.60, 0.95))
        data: list[float] = []
        for quad in quads:
            rgb = colours[quad.axis]
            # Strip order is (0,1,3,2) around the rectangle, not (0,1,2,3).
            ring = [quad.world[i] for i in (0, 1, 3, 2)]
            for index in range(4):
                data += [*ring[index], *rgb, *ring[(index + 1) % 4], *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=0.85)
        vao.render(moderngl.LINES)
        vbo.release()

    def _volume_lut(self) -> Any:
        """The active colour table, from the preset name and the custom band list."""
        from xraysim.core.volume_lut import resolve_lut

        volume = self.config.volume
        return resolve_lut(str(volume.lut_preset), volume.lut_bands)

    def _draw_gadget(self, node: Any, vp: NDArray[np.float32]) -> None:
        """Source and detector are drawn as simple wire gadgets."""
        lo, hi = node.bounds_local()
        colour = (0.95, 0.8, 0.3) if isinstance(node, SourceNode) else (0.5, 0.85, 0.9)
        self._draw_box(
            lo, hi, node.transform.matrix(), vp, colour, selected=self.is_selected(node.node_id)
        )

    def _draw_box(
        self,
        lo: NDArray[np.float64],
        hi: NDArray[np.float64],
        model: NDArray[np.float64],
        vp: NDArray[np.float32],
        colour: tuple[float, float, float],
        selected: bool = False,
    ) -> None:
        """Draw a wireframe box in world space."""
        import moderngl

        c = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        world = c @ model[:3, :3].T + model[:3, 3]
        edges = [
            (0, 1),
            (0, 2),
            (0, 4),
            (1, 3),
            (1, 5),
            (2, 3),
            (2, 6),
            (3, 7),
            (4, 5),
            (4, 6),
            (5, 7),
            (6, 7),
        ]
        rgb = (1.0, 0.62, 0.15) if selected else colour
        data = []
        for a, b in edges:
            data += [*world[a], *rgb, *world[b], *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=1.0)
        vao.render(moderngl.LINES)
        vbo.release()

    def _draw_gizmo(self, vp: NDArray[np.float32]) -> None:
        """Draw the transform gizmo on top of the scene (section 10.3)."""
        import moderngl

        frame = self.selection_gizmo_frame()
        if frame is None or not self.gizmo.visible:
            return
        self._draw_pivots(vp)
        selection = self.config.selection
        self.gizmo.axis_length_px = float(selection.gizmo_size_px)
        # Recomputed every frame, including mid-drag, so the gizmo tracks what it is
        # moving. The selection centre is invariant under rotation about itself and moves
        # with a translation, so a multi-object gizmo tracks its selection the same way a
        # single-object one tracks its node.
        self.gizmo.configure(frame, self.camera, self.width(), self.height())
        geometry = self.gizmo.geometry()

        opacity = float(selection.gizmo_opacity)
        self._ctx.disable(moderngl.DEPTH_TEST)
        _write(self._flat, "mvp", vp.T.tobytes())
        for data, mode, alpha in (
            (geometry.overlay, moderngl.TRIANGLES, GIZMO_OVERLAY_ALPHA * opacity),
            (geometry.triangles, moderngl.TRIANGLES, opacity),
            (geometry.lines, moderngl.LINES, opacity),
        ):
            if data.size == 0:
                continue
            vbo = self._ctx.buffer(np.ascontiguousarray(data).tobytes())
            vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
            _set(self._flat, alpha=alpha)
            vao.render(mode)
            vbo.release()
        self._ctx.enable(moderngl.DEPTH_TEST)

    def _draw_pivots(self, vp: NDArray[np.float32]) -> None:
        """Bracketed tripods at the pivot frames (section 7.5).

        Drawn in a distinct style from the transform gizmo -- bracketed rather than
        arrowed -- so the two are never confused for one another while a pivot mode is
        active.
        """
        import moderngl

        helpers = self.config.helpers
        policy = str(helpers.show_pivots)
        if policy == "never" and self.pivot_mode is PivotMode.NORMAL:
            return
        size_px = float(helpers.pivot_size_px)

        nodes = (
            list(self.scene)
            if policy == "always"
            else [n for n in self.scene if self.is_selected(n.node_id)]
        )
        labels: list[tuple[NDArray[np.float64], str]] = []
        data: list[float] = []
        for node in nodes:
            if not node.visible:
                continue
            frame = pivot_world(node)
            scale = self.camera.world_per_pixel(frame.translation, self.height()) * size_px
            basis = frame.matrix()[:3, :3]
            origin = frame.translation
            active = self.pivot_mode is not PivotMode.NORMAL
            if helpers.pivot_labels:
                labels.append((origin, node.name))
            for axis in range(3):
                rgb = [0.35, 0.35, 0.35]
                rgb[axis] = 1.0 if active else 0.8
                tip = origin + basis[:, axis] * scale
                data += [*origin, *rgb, *tip, *rgb]
                # The bracket: two short ticks at the tip, perpendicular to the axis.
                for other in range(3):
                    if other == axis:
                        continue
                    tick = basis[:, other] * scale * 0.18
                    data += [*(tip - tick), *rgb, *(tip + tick), *rgb]
        self._pivot_labels = labels
        if not data:
            return
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        self._ctx.disable(moderngl.DEPTH_TEST)
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=1.0)
        vao.render(moderngl.LINES)
        self._ctx.enable(moderngl.DEPTH_TEST)
        vbo.release()

    def _draw_world_axes(self, vp: NDArray[np.float32]) -> None:
        """A tripod at the world origin, sized in world mm rather than pixels.

        Distinct from the ViewCube, which shows *orientation* in a fixed corner. This one
        shows *where the origin is*, which is the thing that matters when a phantom has
        been imported at an offset and nothing is where it should be.
        """
        import moderngl

        extent = max(float(self.camera.distance) * 0.15, 1.0)
        data: list[float] = []
        for axis, rgb in enumerate(((0.85, 0.3, 0.3), (0.3, 0.8, 0.3), (0.35, 0.55, 0.95))):
            tip = [0.0, 0.0, 0.0]
            tip[axis] = extent
            data += [0.0, 0.0, 0.0, *rgb, *tip, *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        _write(self._flat, "mvp", vp.T.tobytes())
        _set(self._flat, alpha=0.9)
        vao.render(moderngl.LINES)
        vbo.release()

    def _draw_safe_frame(self, aspect: float) -> None:
        """Outline the region the detector actually covers (section 1.5).

        Framing a projection in the 3D viewport and then finding that a third of the
        anatomy fell outside the panel is a slow way to discover the detector's aspect
        ratio. The frame shows it directly.
        """
        import moderngl

        detector = self.scene.detector_node
        if detector is None or detector.detector is None:
            return
        size = detector.detector.size_mm
        if size[1] <= 0:
            return
        panel_aspect = float(size[0]) / float(size[1])
        if panel_aspect >= aspect:
            half_x, half_y = 0.94, 0.94 * aspect / panel_aspect
        else:
            half_x, half_y = 0.94 * panel_aspect / aspect, 0.94
        corners = [(-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y)]
        rgb = (0.85, 0.75, 0.35)
        data: list[float] = []
        for index, (x, y) in enumerate(corners):
            nx, ny = corners[(index + 1) % 4]
            data += [x, y, 0.0, *rgb, nx, ny, 0.0, *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        self._ctx.disable(moderngl.DEPTH_TEST)
        _write(self._flat, "mvp", np.eye(4, dtype=np.float32).tobytes())
        _set(self._flat, alpha=0.8)
        vao.render(moderngl.LINES)
        self._ctx.enable(moderngl.DEPTH_TEST)
        vbo.release()

    def _draw_view_cube(self, aspect: float) -> None:
        """Small orientation cube in the top-right corner (section 10.3)."""
        import moderngl

        size = 0.13
        cx, cy = 1.0 - size * 1.35 / aspect, 1.0 - size * 1.35
        axes = {
            "X": (np.array([1.0, 0, 0]), (0.85, 0.3, 0.3)),
            "Y": (np.array([0, 1.0, 0]), (0.3, 0.8, 0.3)),
            "Z": (np.array([0, 0, 1.0]), (0.35, 0.55, 0.95)),
        }
        view = self.camera.view_matrix()[:3, :3]
        data = []
        for vec, rgb in axes.values():
            projected = view @ vec
            end_x = cx + projected[0] * size / aspect
            end_y = cy + projected[1] * size
            data += [cx, cy, 0.0, *rgb, end_x, end_y, 0.0, *rgb]
        arr = np.asarray(data, dtype=np.float32).ravel()
        vbo = self._ctx.buffer(arr.tobytes())
        vao = self._ctx.vertex_array(self._flat, [(vbo, "3f 3f", "in_position", "in_color")])
        self._ctx.disable(moderngl.DEPTH_TEST)
        _write(self._flat, "mvp", np.eye(4, dtype=np.float32).tobytes())
        _set(self._flat, alpha=1.0)
        vao.render(moderngl.LINES)
        self._ctx.enable(moderngl.DEPTH_TEST)
        vbo.release()
