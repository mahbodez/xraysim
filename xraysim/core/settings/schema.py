"""The declared settings tree (spec v2 sections 1.5, 3.8, 5, 6.6, 7.5).

Everything the application can be configured with is declared here once. Nothing else
in the codebase may hard-code a default, a range or a label for a user-facing option:
the Preferences dialog, the JSON files, the environment/CLI override surface and the
search index are all generated from these declarations.

Adding a setting is a one-line change here plus a consumer that reads it. Adding a
*dialog row* for it is not a change at all.

This module never imports Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

from xraysim.core.settings.spec import Kind, Tier, group, setting

__all__ = [
    "AASettings",
    "AppSettings",
    "BackgroundSettings",
    "CameraSettings",
    "ColorSettings",
    "GridSettings",
    "HelpersSettings",
    "ImportSettings",
    "PerformanceSettings",
    "Preferences",
    "SelectionSettings",
    "ShadingSettings",
    "ViewportSettings",
    "VolumePreviewSettings",
]

# --------------------------------------------------------------------------- viewport / AA


@dataclass
class AASettings:
    """Anti-aliasing (section 1.2, 1.4).

    Rasterized geometry and the ray-cast modes need *different* solutions: MSAA does
    nothing for ActiveShade or the volume march, which is why ``max_accum_samples``
    exists alongside ``msaa_samples`` rather than instead of it.
    """

    mode: str = setting(
        "msaa",
        choices=("off", "msaa", "fxaa", "msaa+fxaa", "ssaa"),
        label="Anti-aliasing",
        category="Viewport/Quality",
        tooltip=(
            "Edge anti-aliasing for rasterized geometry (meshes, grid, gizmos). "
            "MSAA is resolved on an explicit framebuffer; the object-ID buffer is never "
            "multisampled, so picking stays exact on silhouettes."
        ),
        invalidates="viewport",
        scene_overridable=True,
    )
    msaa_samples: int = setting(
        4,
        choices=None,
        minimum=1,
        maximum=16,
        step=1,
        label="MSAA samples",
        category="Viewport/Quality",
        tooltip=(
            "Requested multisample count. Clamped to the driver's GL_MAX_SAMPLES; the "
            "value actually in use is reported in Help > Graphics diagnostics."
        ),
        invalidates="viewport",
    )
    render_scale: float = setting(
        1.0,
        minimum=0.5,
        maximum=2.0,
        step=0.05,
        decimals=2,
        label="Render scale (SSAA)",
        category="Viewport/Quality",
        tooltip=(
            "Supersampling factor. Above 1.0 the viewport renders larger and is "
            "downsampled with a Mitchell kernel, not bilinear."
        ),
        invalidates="viewport",
    )
    interactive_downgrade: bool = setting(
        True,
        label="Downgrade while navigating",
        category="Viewport/Quality",
        tooltip="Drop anti-aliasing and render scale during orbit/pan/zoom, restore on idle.",
        invalidates="viewport",
    )
    max_accum_samples: int = setting(
        64,
        minimum=1,
        maximum=1024,
        step=1,
        label="Max accumulated samples",
        category="Viewport/Quality",
        tooltip=(
            "Idle-time temporal accumulation cap for the ray-cast modes (X-ray "
            "ActiveShade and the volume preview). Jittered per-pixel and per-focal-spot, "
            "so the interactive preview converges toward the physically correct blur."
        ),
        invalidates="viewport",
    )


@dataclass
class ShadingSettings:
    """Viewport shading (section 1.5)."""

    mode: str = setting(
        "shaded",
        choices=("shaded", "flat", "wireframe", "edged_faces", "matcap", "xray_activeshade"),
        label="Shading mode",
        category="Viewport/Shading",
        tooltip="How rasterized geometry is drawn. 'xray_activeshade' shows the renderer output.",
        invalidates="viewport",
        scene_overridable=True,
    )
    backface_culling: bool = setting(
        False,
        label="Backface culling",
        category="Viewport/Shading",
        tooltip="Skip triangles facing away from the camera. Off by default: segmentation "
        "meshes often have inconsistent winding.",
        invalidates="viewport",
    )
    two_sided: bool = setting(
        True,
        label="Two-sided lighting",
        category="Viewport/Shading",
        tooltip="Light back faces as if their normals were flipped.",
        invalidates="viewport",
    )
    light_rig: str = setting(
        "headlight",
        choices=("headlight", "three_point", "studio"),
        label="Light rig",
        category="Viewport/Shading",
        tooltip="Viewport lighting preset. Decorative only -- no effect on the X-ray render.",
        invalidates="viewport",
    )
    ambient: float = setting(
        0.25,
        minimum=0.0,
        maximum=1.0,
        step=0.01,
        decimals=2,
        label="Ambient intensity",
        category="Viewport/Shading",
        invalidates="viewport",
    )
    ssao_enabled: bool = setting(
        False,
        label="Ambient occlusion",
        category="Viewport/Shading",
        tooltip="Screen-space ambient occlusion. Off by default; costs a full-screen pass.",
        invalidates="viewport",
    )
    ssao_radius: float = setting(
        12.0,
        minimum=0.1,
        maximum=200.0,
        step=0.5,
        decimals=1,
        unit="mm",
        label="AO radius",
        category="Viewport/Shading",
        invalidates="viewport",
    )
    ssao_intensity: float = setting(
        0.6,
        minimum=0.0,
        maximum=2.0,
        step=0.05,
        decimals=2,
        label="AO intensity",
        category="Viewport/Shading",
        invalidates="viewport",
    )
    silhouette: bool = setting(
        False,
        label="Contour lines",
        category="Viewport/Shading",
        tooltip="Draw a dark silhouette/contour around geometry.",
        invalidates="viewport",
    )


@dataclass
class ColorSettings:
    """Colour management (section 1.5).

    The two tone paths are deliberately separate and labelled as such: viewport shading
    is rendered linear and output through sRGB, while the X-ray ActiveShade image gets
    its own log / window-level mapping. Applying the sRGB path to a radiograph would
    silently change its greyscale rendition.
    """

    srgb_output: bool = setting(
        True,
        label="sRGB output (shaded modes)",
        category="Viewport/Colour",
        tooltip="Render shading in linear space and convert to sRGB on output. "
        "Never applied to the X-ray ActiveShade image.",
        invalidates="viewport",
    )
    xray_tone: str = setting(
        "window_level",
        choices=("linear", "log", "window_level"),
        label="X-ray tone mapping",
        category="Viewport/Colour",
        tooltip="Greyscale mapping for the ActiveShade radiograph. Independent of the sRGB path.",
        invalidates="viewport",
        scene_overridable=True,
    )
    xray_invert: bool = setting(
        True,
        label="Invert X-ray (radiographic polarity)",
        category="Viewport/Colour",
        invalidates="viewport",
        scene_overridable=True,
    )


@dataclass
class BackgroundSettings:
    """Viewport background (section 1.5)."""

    style: str = setting(
        "gradient_vertical",
        choices=("solid", "gradient_vertical", "gradient_horizontal"),
        label="Background",
        category="Viewport/Background",
        invalidates="viewport",
        scene_overridable=True,
    )
    color_top: str = setting(
        "#3a4048",
        kind=Kind.COLOR,
        label="Top colour",
        category="Viewport/Background",
        invalidates="viewport",
        scene_overridable=True,
    )
    color_bottom: str = setting(
        "#1a1d21",
        kind=Kind.COLOR,
        label="Bottom colour",
        category="Viewport/Background",
        invalidates="viewport",
        scene_overridable=True,
    )
    ground_plane: bool = setting(
        False,
        label="Environment ground plane",
        category="Viewport/Background",
        invalidates="viewport",
    )


@dataclass
class GridSettings:
    """The analytic grid (section 1.3, 1.5).

    The grid is a shader, not line geometry: resolution-independent, correctly
    anti-aliased at any zoom and free of moire, which drawn lines cannot be.
    """

    visible: bool = setting(
        True,
        label="Show grid",
        category="Viewport/Grid",
        invalidates="viewport",
        scene_overridable=True,
    )
    spacing_mm: float = setting(
        100.0,
        minimum=0.01,
        maximum=10000.0,
        step=1.0,
        decimals=2,
        unit="mm",
        logarithmic=True,
        label="Spacing",
        category="Viewport/Grid",
        invalidates="viewport",
        scene_overridable=True,
    )
    subdivisions: int = setting(
        10,
        minimum=1,
        maximum=100,
        step=1,
        label="Subdivisions",
        category="Viewport/Grid",
        invalidates="viewport",
    )
    adaptive: bool = setting(
        True,
        label="Adaptive spacing",
        category="Viewport/Grid",
        tooltip="Subdivide and coarsen by powers of ten as you zoom, cross-fading between levels.",
        invalidates="viewport",
    )
    major_color: str = setting(
        "#6a7280",
        kind=Kind.COLOR,
        label="Major line colour",
        category="Viewport/Grid",
        invalidates="viewport",
    )
    minor_color: str = setting(
        "#464c55",
        kind=Kind.COLOR,
        label="Minor line colour",
        category="Viewport/Grid",
        invalidates="viewport",
    )
    axis_highlight: bool = setting(
        True,
        label="Highlight axis lines",
        category="Viewport/Grid",
        tooltip="Colour the X and Y world axes red and green.",
        invalidates="viewport",
    )
    fade_start: float = setting(
        0.35,
        minimum=0.0,
        maximum=1.0,
        step=0.01,
        decimals=2,
        label="Fade start",
        category="Viewport/Grid",
        tooltip="Fraction of the far clip distance at which the grid begins to fade out.",
        invalidates="viewport",
    )
    fade_end: float = setting(
        0.95,
        minimum=0.0,
        maximum=1.0,
        step=0.01,
        decimals=2,
        label="Fade end",
        category="Viewport/Grid",
        invalidates="viewport",
    )
    plane: str = setting(
        "XY",
        choices=("XY", "XZ", "YZ"),
        label="Grid plane",
        category="Viewport/Grid",
        invalidates="viewport",
        scene_overridable=True,
    )
    draw_behind: bool = setting(
        True,
        label="Draw behind geometry",
        category="Viewport/Grid",
        tooltip="Depth-test the grid against the scene instead of drawing it on top.",
        invalidates="viewport",
    )


@dataclass
class HelpersSettings:
    """Helper and overlay visibility (section 1.5, 7.5)."""

    show_source: bool = setting(
        True, label="Source gizmo", category="Viewport/Helpers",
        invalidates="viewport", scene_overridable=True,
    )
    show_detector: bool = setting(
        True, label="Detector panel", category="Viewport/Helpers",
        invalidates="viewport", scene_overridable=True,
    )
    show_beam_cone: bool = setting(
        True, label="Beam cone", category="Viewport/Helpers",
        invalidates="viewport", scene_overridable=True,
    )
    show_field_outline: bool = setting(
        True, label="Collimated field outline", category="Viewport/Helpers",
        invalidates="viewport", scene_overridable=True,
    )
    show_central_ray: bool = setting(
        True, label="Central ray", category="Viewport/Helpers", invalidates="viewport",
    )
    show_detector_frustum: bool = setting(
        False,
        label="Detector-to-source frustum",
        category="Viewport/Helpers",
        tooltip="Draw the pyramid from the source through the detector corners.",
        invalidates="viewport",
    )
    show_volume_bounds: bool = setting(
        True, label="Volume bounding boxes", category="Viewport/Helpers",
        invalidates="viewport",
    )
    show_pivots: str = setting(
        "selected",
        choices=("never", "selected", "always"),
        label="Show pivots",
        category="Viewport/Helpers",
        tooltip="Pivot tripods, including those of the source and detector (section 7.5).",
        invalidates="viewport",
    )
    pivot_size_px: float = setting(
        48.0,
        minimum=8.0,
        maximum=300.0,
        step=1.0,
        decimals=0,
        unit="px",
        label="Pivot tripod size",
        category="Viewport/Helpers",
        invalidates="viewport",
    )
    pivot_labels: bool = setting(
        False, label="Label pivots", category="Viewport/Helpers", invalidates="viewport",
    )
    world_axes: bool = setting(
        True, label="World axes tripod", category="Viewport/Helpers", invalidates="viewport",
    )
    view_cube: bool = setting(
        True, label="ViewCube", category="Viewport/Helpers", invalidates="viewport",
    )
    safe_frame: bool = setting(
        False,
        label="Safe frame",
        category="Viewport/Helpers",
        tooltip="Outline the region that the detector actually covers.",
        invalidates="viewport",
    )
    stats_overlay: bool = setting(
        False,
        label="Frame statistics overlay",
        category="Viewport/Helpers",
        tooltip="Per-pass frame times: raster, volume march, outline, resolve, UI.",
        invalidates="viewport",
    )
    mode_badge: bool = setting(
        True,
        label="Mode badge",
        category="Viewport/Helpers",
        tooltip="Persistent corner badge naming the active mode -- including "
        "'Affect Pivot Only' and any non-bbox volume preview mode.",
        invalidates="viewport",
    )


@dataclass
class CameraSettings:
    """Camera and navigation (section 1.5)."""

    fov_deg: float = setting(
        45.0,
        minimum=1.0,
        maximum=170.0,
        step=1.0,
        decimals=1,
        unit="deg",
        label="Field of view",
        category="Viewport/Camera",
        invalidates="viewport",
        scene_overridable=True,
    )
    orthographic: bool = setting(
        False, label="Orthographic", category="Viewport/Camera",
        invalidates="viewport", scene_overridable=True,
    )
    auto_clip: bool = setting(
        True,
        label="Automatic clip planes",
        category="Viewport/Camera",
        tooltip="Derive near/far from the scene bounds each frame.",
        invalidates="viewport",
    )
    near_clip: float = setting(
        1.0,
        minimum=1e-4,
        maximum=1e5,
        step=0.1,
        decimals=4,
        unit="mm",
        logarithmic=True,
        label="Near clip",
        category="Viewport/Camera",
        tooltip="Manual override. A far/near ratio above ~1e4 collapses depth precision; "
        "the viewport warns when you cross it.",
        invalidates="viewport",
    )
    far_clip: float = setting(
        100000.0,
        minimum=1.0,
        maximum=1e9,
        step=100.0,
        decimals=1,
        unit="mm",
        logarithmic=True,
        label="Far clip",
        category="Viewport/Camera",
        invalidates="viewport",
    )
    orbit_sensitivity: float = setting(
        1.0, minimum=0.05, maximum=10.0, step=0.05, decimals=2,
        label="Orbit sensitivity", category="Viewport/Camera",
    )
    zoom_sensitivity: float = setting(
        1.0, minimum=0.05, maximum=10.0, step=0.05, decimals=2,
        label="Zoom sensitivity", category="Viewport/Camera",
    )
    pan_sensitivity: float = setting(
        1.0, minimum=0.05, maximum=10.0, step=0.05, decimals=2,
        label="Pan sensitivity", category="Viewport/Camera",
    )
    invert_orbit_x: bool = setting(
        False, label="Invert orbit X", category="Viewport/Camera",
    )
    invert_orbit_y: bool = setting(
        False, label="Invert orbit Y", category="Viewport/Camera",
    )
    focal_point: str = setting(
        "selection",
        choices=("selection", "cursor", "scene_center", "fixed"),
        label="Orbit focal point",
        category="Viewport/Camera",
        tooltip="What the camera orbits around when nothing forces a target.",
    )


@dataclass
class SelectionSettings:
    """Selection and hover feedback (section 1.5, 2.3)."""

    selection_color: str = setting(
        "#ffffff", kind=Kind.COLOR, label="Selection colour",
        category="Viewport/Selection", invalidates="viewport",
    )
    hover_color: str = setting(
        "#9fd0ff", kind=Kind.COLOR, label="Hover colour",
        category="Viewport/Selection", invalidates="viewport",
    )
    selected_hovered_color: str = setting(
        "#ffe9a8", kind=Kind.COLOR, label="Selected + hovered colour",
        category="Viewport/Selection", invalidates="viewport",
    )
    frozen_color: str = setting(
        "#7a8290", kind=Kind.COLOR, label="Frozen / reference colour",
        category="Viewport/Selection", invalidates="viewport",
    )
    outline_width: float = setting(
        2.0, minimum=1.0, maximum=12.0, step=1.0, decimals=0, unit="px",
        label="Outline width", category="Viewport/Selection", invalidates="viewport",
    )
    outline_style: str = setting(
        "outline",
        choices=("outline", "rim", "outline+rim", "tint"),
        label="Highlight style",
        category="Viewport/Selection",
        tooltip=(
            "'outline' is an exact screen-space edge from the object-ID buffer -- correct "
            "for holes, shells and non-convex anatomy. 'rim' is Fresnel shading, a "
            "different look rather than a silhouette."
        ),
        invalidates="viewport",
    )
    show_occluded_outline: str = setting(
        "dimmed",
        choices=("off", "dimmed"),
        label="Occluded outlines",
        category="Viewport/Selection",
        tooltip=(
            "Default 'dimmed' for this application: with nested anatomy -- a nodule inside "
            "a lung inside a body mesh -- an outline that only appears where nothing "
            "occludes it is invisible exactly when you most need it."
        ),
        invalidates="viewport",
    )
    occluded_opacity: float = setting(
        0.3, minimum=0.0, maximum=1.0, step=0.05, decimals=2,
        label="Occluded opacity", category="Viewport/Selection", invalidates="viewport",
    )
    hover_enabled: bool = setting(
        True, label="Hover highlighting", category="Viewport/Selection", invalidates="viewport",
    )
    hover_debounce_ms: int = setting(
        60, minimum=0, maximum=1000, step=10, unit="ms",
        label="Hover debounce",
        category="Viewport/Selection",
        tooltip="Delay before a hover highlight appears, so sweeping across a crowded "
        "scene does not strobe.",
    )
    gizmo_size_px: float = setting(
        90.0, minimum=20.0, maximum=400.0, step=1.0, decimals=0, unit="px",
        label="Gizmo size", category="Viewport/Selection", invalidates="viewport",
    )
    gizmo_opacity: float = setting(
        1.0, minimum=0.1, maximum=1.0, step=0.05, decimals=2,
        label="Gizmo opacity", category="Viewport/Selection", invalidates="viewport",
    )


@dataclass
class PerformanceSettings:
    """Frame-rate management (section 1.5)."""

    interactive_render_scale: float = setting(
        0.6, minimum=0.1, maximum=1.0, step=0.05, decimals=2,
        label="Interactive render scale",
        category="Viewport/Performance",
        tooltip="Resolution factor while navigating, when interactive downgrade is on.",
        invalidates="viewport",
    )
    target_fps: int = setting(
        60, minimum=10, maximum=240, step=5, unit="fps",
        label="Target frame rate", category="Viewport/Performance",
    )
    volume_lod: bool = setting(
        True,
        label="Volume level of detail",
        category="Viewport/Performance",
        tooltip="Step the volume preview coarsely while navigating and refine on idle.",
        invalidates="viewport",
    )
    vsync: bool = setting(
        True, label="VSync", category="Viewport/Performance", requires_restart=True,
    )
    xray_preview_scale: float = setting(
        0.25, minimum=0.05, maximum=1.0, step=0.05, decimals=2,
        label="ActiveShade preview scale",
        category="Viewport/Performance",
        tooltip="Interactive X-ray resolution as a fraction of the detector's pixel count.",
    )


@dataclass
class VolumePreviewSettings:
    """Real-time voxel preview (section 3.8).

    ``slices`` is the default deliberately: for placing anatomy relative to a source and
    a detector, three orthoslices with a clinical window are more informative and far
    cheaper than a DVR, and they read instantly.
    """

    mode: str = setting(
        "slices",
        choices=("bbox", "slices", "mip", "minip", "average", "dvr", "iso"),
        label="Preview mode",
        category="Viewport/Volume",
        tooltip="How voxel volumes are drawn in the 3D viewport. Never a radiograph -- "
        "a corner badge says so whenever this is not 'bbox'.",
        invalidates="viewport",
        scene_overridable=True,
    )
    quality_interactive: float = setting(
        0.5, minimum=0.25, maximum=2.0, step=0.05, decimals=2,
        label="Step quality (interactive)",
        category="Viewport/Volume",
        tooltip="Ray-march step as a fraction of the smallest voxel dimension while navigating.",
        invalidates="viewport",
    )
    quality_idle: float = setting(
        0.25, minimum=0.1, maximum=2.0, step=0.05, decimals=2,
        label="Step quality (idle)", category="Viewport/Volume", invalidates="viewport",
    )
    preview_resolution_budget_mb: int = setting(
        64, minimum=4, maximum=2048, step=8, unit="MB",
        label="Preview texture budget",
        category="Viewport/Volume",
        tooltip="Downsampled preview textures are built to fit this budget. "
        "512^3 x R16F is 268 MB, which is why the preview is downsampled.",
        logarithmic=True,
    )
    full_res_on_idle: bool = setting(
        False,
        label="Full resolution on idle",
        category="Viewport/Volume",
        tooltip="Upgrade to the full-resolution texture when idle, if VRAM allows.",
        invalidates="viewport",
    )
    interpolation: str = setting(
        "linear", choices=("nearest", "linear"),
        label="Interpolation", category="Viewport/Volume", invalidates="viewport",
    )
    window: float = setting(
        1500.0, minimum=1.0, maximum=4000.0, step=10.0, decimals=0, unit="HU",
        label="Window width", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    level: float = setting(
        -600.0, minimum=-1024.0, maximum=3000.0, step=10.0, decimals=0, unit="HU",
        label="Window level", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    wl_preset: str = setting(
        "Lung",
        choices=("Custom", "Lung", "Mediastinum", "Bone", "Abdomen", "Brain", "Angio"),
        label="Window preset", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    tf_preset: str = setting(
        "CT-Lung",
        choices=("CT-Bone", "CT-Lung", "CT-Soft", "CT-Angio", "CT-Skin", "Custom"),
        label="Transfer function preset", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    transfer_function: list = setting(
        [],
        kind=Kind.LIST,
        label="Transfer function",
        category="Viewport/Volume",
        tooltip="Piecewise-linear HU -> RGBA control points. Empty means use the preset.",
        tier=Tier.SCENE,
        widget="transfer_function",
        invalidates="viewport",
    )
    opacity_scale: float = setting(
        1.0, minimum=0.01, maximum=20.0, step=0.05, decimals=2, logarithmic=True,
        label="Opacity scale", category="Viewport/Volume", invalidates="viewport",
    )
    gradient_shading: bool = setting(
        True,
        label="Gradient shading",
        category="Viewport/Volume",
        tooltip="Central-difference normals computed on the fly; no precomputed gradient texture.",
        invalidates="viewport",
    )
    light_direction: tuple = setting(
        (0.3, -0.5, 0.8),
        kind=Kind.VEC,
        minimum=-1.0,
        maximum=1.0,
        label="Light direction",
        category="Viewport/Volume",
        invalidates="viewport",
    )
    empty_space_skipping: bool = setting(
        True,
        label="Empty-space skipping",
        category="Viewport/Volume",
        tooltip="Skip 16^3 blocks that are wholly transparent under the current transfer "
        "function. Chest CT is mostly air, so this typically halves the marching cost.",
        invalidates="viewport",
    )
    crop_box: tuple = setting(
        (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        kind=Kind.VEC,
        minimum=0.0,
        maximum=1.0,
        label="Crop box",
        category="Viewport/Volume",
        tooltip="Normalised per-axis (min x, y, z, max x, y, z). Clips every preview mode.",
        tier=Tier.SCENE,
        invalidates="viewport",
    )
    slice_x_enabled: bool = setting(
        True, label="Sagittal slice", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    slice_y_enabled: bool = setting(
        True, label="Coronal slice", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    slice_z_enabled: bool = setting(
        True, label="Axial slice", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    slice_x_position: float = setting(
        0.5, minimum=0.0, maximum=1.0, step=0.005, decimals=4,
        label="Sagittal position", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    slice_y_position: float = setting(
        0.5, minimum=0.0, maximum=1.0, step=0.005, decimals=4,
        label="Coronal position", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    slice_z_position: float = setting(
        0.5, minimum=0.0, maximum=1.0, step=0.005, decimals=4,
        label="Axial position", category="Viewport/Volume",
        tier=Tier.SCENE, invalidates="viewport",
    )
    show_slice_frames: bool = setting(
        True, label="Slice frames", category="Viewport/Volume", invalidates="viewport",
    )
    show_bbox: bool = setting(
        True, label="Bounding box", category="Viewport/Volume", invalidates="viewport",
    )
    show_orientation_labels: bool = setting(
        True,
        label="Orientation labels (L/R/A/P/S/I)",
        category="Viewport/Volume",
        tooltip="Driven by the stored affine, never by an assumption. Getting these wrong "
        "produces silently mirrored anatomy.",
        invalidates="viewport",
    )


@dataclass
class ViewportSettings:
    """Everything about one viewport (section 1.6).

    Held per-viewport and initialised from the global defaults, so multi-viewport later
    is a layout problem rather than a refactor.
    """

    aa: AASettings = group(AASettings, label="Quality")
    shading: ShadingSettings = group(ShadingSettings, label="Shading")
    color: ColorSettings = group(ColorSettings, label="Colour")
    background: BackgroundSettings = group(BackgroundSettings, label="Background")
    grid: GridSettings = group(GridSettings, label="Grid")
    helpers: HelpersSettings = group(HelpersSettings, label="Helpers")
    camera: CameraSettings = group(CameraSettings, label="Camera")
    selection: SelectionSettings = group(SelectionSettings, label="Selection")
    performance: PerformanceSettings = group(PerformanceSettings, label="Performance")
    volume: VolumePreviewSettings = group(VolumePreviewSettings, label="Volume")


# --------------------------------------------------------------------------- import


@dataclass
class ImportSettings:
    """Mesh, volume and drag-and-drop import defaults (section 6.6)."""

    drop_placement: str = setting(
        "cursor_on_grid",
        choices=(
            "world_origin", "cursor_on_grid", "cursor_on_surface",
            "scene_center", "volume_origin",
        ),
        label="Drop placement",
        category="Import",
        tooltip="Where a dragged-in object lands. 'cursor_on_surface' seats it on whatever "
        "is under the cursor, using the same ray query as hover picking.",
    )
    ask_every_time: bool = setting(
        True,
        label="Show import options",
        category="Import",
        tooltip="Uncheck to import with these defaults without prompting.",
    )
    default_scale_to_mm: float = setting(
        1.0,
        minimum=1e-6,
        maximum=1e6,
        step=0.1,
        decimals=6,
        logarithmic=True,
        label="Assumed unit scale",
        category="Import",
        tooltip="OBJ, STL and PLY carry no units. This is the assumed source-unit to "
        "millimetre factor before the plausibility check runs.",
    )
    plausible_min_mm: float = setting(
        30.0, minimum=0.001, maximum=1e5, step=1.0, decimals=2, unit="mm",
        logarithmic=True,
        label="Plausible size, minimum",
        category="Import",
        tooltip="Bounding-box diagonal below this triggers the non-modal scale warning.",
    )
    plausible_max_mm: float = setting(
        3000.0, minimum=1.0, maximum=1e7, step=10.0, decimals=2, unit="mm",
        logarithmic=True,
        label="Plausible size, maximum",
        category="Import",
    )
    axis_convention: str = setting(
        "as_authored",
        choices=("as_authored", "y_up_to_z_up", "z_up_to_y_up"),
        label="Axis convention",
        category="Import",
        tooltip="Detected heuristically and offered, never applied silently.",
    )
    material_strategy: str = setting(
        "by_group_name",
        choices=("by_group_name", "single", "prompt"),
        label="Material assignment",
        category="Import",
    )
    default_material: str = setting(
        "ICRU-44 Soft Tissue", label="Default material", category="Import",
    )
    run_mesh_repair: bool = setting(
        True,
        label="Repair meshes on import",
        category="Import",
        tooltip="Weld, orient and close meshes so the all-hits sweep stays on the fast path.",
    )
    hu_map: str = setting(
        "schneider_default", label="HU -> material map", category="Import",
    )
    volume_preview_downsample: bool = setting(
        True,
        label="Build volume preview texture",
        category="Import",
        tooltip="Build the downsampled OpenGL preview texture during import.",
    )
    default_priority: int = setting(
        0, minimum=-1000, maximum=1000, step=1,
        label="Default overlap priority", category="Import",
    )


# --------------------------------------------------------------------------- application


@dataclass
class AppSettings:
    """Application-wide preferences."""

    theme: str = setting(
        "graphite",
        choices=(
            "graphite", "midnight", "slate", "carbon", "high_contrast", "paper", "nordic",
        ),
        label="Theme",
        category="Application",
    )
    keymap: str = setting(
        "max",
        choices=("max",),
        label="Keymap preset",
        category="Application/Keymap",
        tooltip="Shipped default is the 3ds Max-style map. Additional preset maps ship as "
        "keymap files; no shortcut is hard-coded in a widget.",
        widget="keymap",
    )
    autosave_minutes: int = setting(
        0, minimum=0, maximum=120, step=1, unit="min",
        label="Autosave interval",
        category="Application",
        tooltip="0 disables autosave.",
    )
    recent_files: int = setting(
        12, minimum=0, maximum=50, step=1, label="Recent file entries", category="Application",
    )
    confirm_delete: bool = setting(
        False, label="Confirm before deleting objects", category="Application",
    )
    log_level: str = setting(
        "INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        label="Log level",
        category="Application",
    )
    undo_depth: int = setting(
        200, minimum=10, maximum=10000, step=10, label="Undo depth", category="Application",
    )
    scrub_sensitivity: float = setting(
        1.0,
        minimum=0.05,
        maximum=10.0,
        step=0.05,
        decimals=2,
        label="Spinner scrub sensitivity",
        category="Application/Numeric fields",
        tooltip="Pixels-to-value gain when dragging a numeric field (section 4.3).",
    )
    scrub_fine: float = setting(
        0.1, minimum=0.001, maximum=1.0, step=0.01, decimals=3,
        label="Fine modifier (Shift)", category="Application/Numeric fields",
    )
    scrub_coarse: float = setting(
        10.0, minimum=1.0, maximum=1000.0, step=1.0, decimals=2,
        label="Coarse modifier (Ctrl)", category="Application/Numeric fields",
    )
    scrub_infinite: bool = setting(
        True,
        label="Infinite drag",
        category="Application/Numeric fields",
        tooltip="Hide the cursor and wrap it at the screen edge while scrubbing. "
        "Automatically disabled on macOS, where cursor warping fights the OS.",
    )
    expression_input: bool = setting(
        True,
        label="Expression input",
        category="Application/Numeric fields",
        tooltip="Accept '1800/2', 'sqrt(2)*100', 'x*1.5' and unit suffixes like '5cm' in "
        "numeric fields. Parsed with a restricted AST walker; eval() is never called.",
    )


# --------------------------------------------------------------------------- session


@dataclass
class SessionSettings:
    """Local, machine-specific state (section 5.1). Never shared, never in a scene file."""

    last_scene_dir: str = setting(
        "", kind=Kind.PATH, label="Last scene directory",
        category="Session", tier=Tier.SESSION,
    )
    last_mesh_dir: str = setting(
        "", kind=Kind.PATH, label="Last mesh directory",
        category="Session", tier=Tier.SESSION,
    )
    last_volume_dir: str = setting(
        "", kind=Kind.PATH, label="Last volume directory",
        category="Session", tier=Tier.SESSION,
    )
    last_export_dir: str = setting(
        "", kind=Kind.PATH, label="Last export directory",
        category="Session", tier=Tier.SESSION,
    )
    recent: list = setting(
        [], kind=Kind.LIST, label="Recent files", category="Session", tier=Tier.SESSION,
    )


# --------------------------------------------------------------------------- root


@dataclass
class Preferences:
    """Root of the settings tree."""

    viewport: ViewportSettings = group(ViewportSettings, label="Viewport")
    # ``import`` is a Python keyword, so the attribute differs from the documented
    # dotted path; ``path=`` keeps ``import.drop_placement`` exactly as specified.
    imports: ImportSettings = group(ImportSettings, label="Import", path="import")
    app: AppSettings = group(AppSettings, label="Application")
    session: SessionSettings = group(SessionSettings, label="Session")
