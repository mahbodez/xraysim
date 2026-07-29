"""Viewport GLSL (spec v2 sections 1.2, 1.3, 2.1).

Three things here are worth reading before changing:

**The grid is a shader, not geometry.** Drawn grid lines moire, alias and have to pick a
line width they cannot honour in a core profile. The analytic version derives coverage
from the screen-space derivative of the grid coordinate, so it is correctly anti-aliased
at any zoom, from a 1 mm cell to a 10 m one, with logarithmic level cross-fading.

**Wireframes are barycentric.** "Edged faces" needs no second draw call, no polygon
offset guesswork and no z-fighting: the fragment knows its distance to the nearest
triangle edge, and ``fwidth`` anti-aliases it for free.

**The object-ID buffer is never multisampled.** Averaging IDs produces IDs that identify
nothing, and picking would select the wrong object along every silhouette. The IDs go to
their own single-sample attachment, and the outline pass reads them with ``texelFetch``.
The attachment is ``R32F`` rather than ``R32I``: float32 is exact for every integer up to
2^24, and the integer clear/read path is one that several drivers get wrong.

Everything here targets OpenGL 3.3 core and uses no compute shaders, so it runs on the
macOS 4.1 ceiling unchanged.
"""

from __future__ import annotations

__all__ = [
    "FLAT_FRAGMENT",
    "FLAT_VERTEX",
    "GRID_FRAGMENT",
    "GRID_VERTEX",
    "ID_FRAGMENT",
    "ID_VERTEX",
    "MESH_FRAGMENT",
    "MESH_VERTEX",
    "OUTLINE_FRAGMENT",
    "RESOLVE_FRAGMENT",
    "SCREEN_VERTEX",
    "SLICE_FRAGMENT",
    "SLICE_VERTEX",
]

SCREEN_VERTEX = """
#version 330
in vec2 in_position;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_position, 0.0, 1.0);
}
"""

# --------------------------------------------------------------------------- grid
GRID_VERTEX = """
#version 330
uniform mat4 u_mvp;
uniform vec3 u_center;
uniform float u_extent;
uniform int u_plane;          // 0 = XY, 1 = XZ, 2 = YZ
in vec2 in_position;
out vec3 v_world;
void main() {
    vec2 p = in_position * u_extent;
    vec3 world;
    if (u_plane == 1)      world = vec3(p.x, 0.0, p.y) + vec3(u_center.x, 0.0, u_center.z);
    else if (u_plane == 2) world = vec3(0.0, p.x, p.y) + vec3(0.0, u_center.y, u_center.z);
    else                   world = vec3(p, 0.0) + vec3(u_center.xy, 0.0);
    v_world = world;
    gl_Position = u_mvp * vec4(world, 1.0);
}
"""

GRID_FRAGMENT = """
#version 330
uniform float u_spacing;
uniform int u_subdivisions;
uniform int u_adaptive;
uniform vec3 u_major;
uniform vec3 u_minor;
uniform int u_axis_highlight;
uniform vec3 u_axis_a;
uniform vec3 u_axis_b;
uniform float u_fade_start;
uniform float u_fade_end;
uniform float u_far;
uniform vec3 u_eye;
uniform int u_plane;
in vec3 v_world;
out vec4 f_color;

// Coverage of one grid family at a given spacing, anti-aliased from the screen-space
// derivative of the grid coordinate. Resolution-independent and moire-free by
// construction -- there is no line geometry to sample.
float grid_coverage(vec2 c, float spacing) {
    vec2 g = c / spacing;
    vec2 d = fwidth(g);
    vec2 a = abs(fract(g - 0.5) - 0.5) / max(d, vec2(1e-8));
    return 1.0 - min(min(a.x, a.y), 1.0);
}

void main() {
    vec2 c = (u_plane == 1) ? v_world.xz : (u_plane == 2) ? v_world.yz : v_world.xy;

    // Logarithmic level selection: pick the decade whose cells are a sensible size on
    // screen and cross-fade to the next, so zooming never pops.
    float spacing = u_spacing;
    float blend = 0.0;
    if (u_adaptive == 1) {
        vec2 c_derivative = fwidth(c);
        float pixel = max(max(c_derivative.x, c_derivative.y), 1e-8);
        float level = max(0.0, log(pixel * 12.0 / u_spacing) / log(10.0));
        float base = floor(level);
        blend = level - base;
        spacing = u_spacing * pow(10.0, base);
    }

    float fine = grid_coverage(c, spacing);
    float coarse = grid_coverage(c, spacing * 10.0);
    float minor = mix(fine, 0.0, blend);
    float major = grid_coverage(c, spacing * float(u_subdivisions));

    vec3 colour = mix(u_minor, u_major, clamp(major + coarse, 0.0, 1.0));
    float alpha = max(max(minor, major), coarse * (1.0 - blend * 0.5));

    if (u_axis_highlight == 1) {
        vec2 d = fwidth(c);
        float ax = 1.0 - min(abs(c.x) / max(d.x, 1e-8), 1.0);
        float ay = 1.0 - min(abs(c.y) / max(d.y, 1e-8), 1.0);
        if (ax > 0.0) { colour = mix(colour, u_axis_b, ax); alpha = max(alpha, ax); }
        if (ay > 0.0) { colour = mix(colour, u_axis_a, ay); alpha = max(alpha, ay); }
    }

    // Distance fade, plus a fade with the view angle: a nearly edge-on grid otherwise
    // integrates into a solid sheet, which is worse than no grid at all.
    float dist = length(v_world - u_eye) / max(u_far, 1e-3);
    alpha *= 1.0 - smoothstep(u_fade_start, u_fade_end, dist);
    vec3 normal = (u_plane == 1) ? vec3(0, 1, 0) : (u_plane == 2) ? vec3(1, 0, 0) : vec3(0, 0, 1);
    float grazing = abs(dot(normalize(u_eye - v_world), normal));
    alpha *= smoothstep(0.0, 0.14, grazing);

    if (alpha < 0.002) discard;
    f_color = vec4(colour, alpha);
}
"""

# --------------------------------------------------------------------------- meshes
MESH_VERTEX = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_model;
in vec3 in_position;
in vec3 in_normal;
in vec3 in_bary;
out vec3 v_normal;
out vec3 v_world;
out vec3 v_bary;
void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world = world.xyz;
    v_normal = mat3(u_model) * in_normal;
    v_bary = in_bary;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

MESH_FRAGMENT = """
#version 330
uniform vec3 u_color;
uniform vec3 u_eye;
uniform float u_alpha;
uniform int u_selected;
uniform int u_edged;
uniform int u_flat;
uniform int u_matcap;
uniform float u_ambient;
uniform int u_two_sided;
uniform int u_light_rig;
uniform int u_srgb;
uniform vec3 u_selection_color;
in vec3 v_normal;
in vec3 v_world;
in vec3 v_bary;
out vec4 f_color;

float edge_factor() {
    // Barycentric wireframe: no second draw call, no polygon offset, no z-fighting.
    vec3 d = fwidth(v_bary);
    vec3 a = smoothstep(vec3(0.0), d * 1.35, v_bary);
    return min(min(a.x, a.y), a.z);
}

vec3 shade(vec3 n, vec3 view) {
    float ndl = u_two_sided == 1 ? abs(dot(n, view)) : max(dot(n, view), 0.0);
    if (u_light_rig == 0) {  // headlight
        return u_color * (u_ambient + (1.0 - u_ambient) * ndl);
    }
    // Three-point / studio: a key, a fill and a rim, all camera-relative so the rig
    // follows the view instead of being lost behind the object.
    vec3 key = normalize(view + vec3(0.45, 0.35, 0.0));
    vec3 fill = normalize(view - vec3(0.55, 0.20, 0.0));
    float k = u_two_sided == 1 ? abs(dot(n, key)) : max(dot(n, key), 0.0);
    float f = u_two_sided == 1 ? abs(dot(n, fill)) : max(dot(n, fill), 0.0);
    float rim = pow(1.0 - abs(dot(n, view)), 3.0) * (u_light_rig == 2 ? 0.5 : 0.3);
    return u_color * (u_ambient + 0.75 * k + 0.30 * f) + rim;
}

void main() {
    vec3 n = normalize(v_normal);
    if (u_flat == 1) {
        n = normalize(cross(dFdx(v_world), dFdy(v_world)));
    }
    vec3 view = normalize(u_eye - v_world);
    vec3 base;
    if (u_matcap == 1) {
        // A cheap studio matcap: shading purely from the view-space normal, which reads
        // form well on segmentation meshes with noisy normals.
        vec3 vn = normalize(vec3(dot(n, normalize(cross(vec3(0,0,1), view))),
                                 dot(n, normalize(cross(view, cross(vec3(0,0,1), view)))),
                                 dot(n, view)));
        float t = clamp(vn.y * 0.5 + 0.5, 0.0, 1.0);
        base = mix(u_color * 0.25, u_color * 1.25, t) + pow(max(vn.z, 0.0), 8.0) * 0.25;
    } else {
        base = shade(n, view);
    }

    if (u_selected == 1) {
        base = mix(base, u_selection_color, 0.35);
    } else if (u_selected == 2) {
        base = mix(base, vec3(0.30, 0.85, 0.45), 0.55);
    }
    if (u_edged == 1) {
        base = mix(vec3(0.05), base, edge_factor());
    }
    // Viewport shading only. The X-ray image has its own log/window-level path in the
    // Render View and must never come through here (section 1.5).
    if (u_srgb == 1) {
        base = pow(max(base, vec3(0.0)), vec3(1.0 / 2.2));
    }
    f_color = vec4(base, u_alpha);
}
"""

# --------------------------------------------------------------------------- volume slices
SLICE_VERTEX = """
#version 330
uniform mat4 u_mvp;
in vec3 in_position;   // already in world space
in vec3 in_uvw;        // normalised volume coordinate, 0..1 on each axis
out vec3 v_uvw;
void main() {
    v_uvw = in_uvw;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

SLICE_FRAGMENT = """
#version 330
uniform sampler3D u_volume;
uniform sampler2D u_lut;      // N x 1 RGBA, indexed by normalised density
uniform float u_density_lo;
uniform float u_density_hi;
uniform float u_opacity;
uniform vec3 u_crop_lo;
uniform vec3 u_crop_hi;
uniform vec3 u_texel;         // 1 / texel count per axis
uniform int u_srgb;
in vec3 v_uvw;
out vec4 f_color;

// The 3D texture holds *density*, which is what a VolumeNode stores; the colour table is
// authored in HU and was converted to a density ramp on the CPU, once, when it was built.
// Doing it the other way round -- inverting the HU curve per voxel -- would be a hundred
// million interpolations per upload for a preview nobody measures anything from.
void main() {
    // The crop test stays in bounds space: the crop box is authored as a fraction of the
    // volume's extent, not of its texel grid.
    if (any(lessThan(v_uvw, u_crop_lo)) || any(greaterThan(v_uvw, u_crop_hi))) discard;

    // v_uvw is 0..1 across the volume *bounds*, which VolumeNode measures from voxel
    // faces; texture() maps 0..1 to the texture's outer edges, so its texel centres sit
    // half a texel in from each end. Sampling the bounds coordinate directly therefore
    // stretches the preview by half a voxel per axis and puts the anatomy slightly off
    // the bounding box that frames it -- a silent geometric error in a medical preview.
    vec3 uvw = mix(0.5 * u_texel, 1.0 - 0.5 * u_texel, v_uvw);
    float density = texture(u_volume, uvw).r;
    float t = clamp(
        (density - u_density_lo) / max(u_density_hi - u_density_lo, 1e-6), 0.0, 1.0
    );
    vec4 rgba = texture(u_lut, vec2(t, 0.5));

    float alpha = clamp(rgba.a * u_opacity, 0.0, 1.0);
    // Below this the fragment contributes less than one 8-bit level; discarding keeps the
    // air around the patient from writing a uniform grey wash over the grid behind it.
    if (alpha < 0.004) discard;

    vec3 colour = rgba.rgb;
    if (u_srgb == 1) {
        colour = pow(max(colour, vec3(0.0)), vec3(1.0 / 2.2));
    }
    f_color = vec4(colour, alpha);
}
"""

# --------------------------------------------------------------------------- ID buffer
ID_VERTEX = """
#version 330
uniform mat4 u_mvp;
in vec3 in_position;
void main() { gl_Position = u_mvp * vec4(in_position, 1.0); }
"""

ID_FRAGMENT = """
#version 330
uniform float u_id;
out float f_id;
void main() { f_id = u_id; }
"""

# --------------------------------------------------------------------------- outline
OUTLINE_FRAGMENT = """
#version 330
uniform sampler2D u_ids;
uniform sampler2D u_flags;
uniform int u_flag_count;
uniform float u_target;
uniform int u_radius;
uniform vec3 u_color;
uniform float u_occluded_opacity;
uniform int u_show_occluded;
uniform int u_silhouette;
in vec2 v_uv;
out vec4 f_color;

// Membership of the highlighted set. With one object -- a hover -- u_target names it
// directly. With a multi-object selection the set is a flag texture indexed by ID, so
// outlining fifty objects still costs one pass rather than fifty (section 2.2).
bool in_set(float id) {
    if (id < -0.5) return false;
    // u_silhouette outlines *every* object rather than a chosen set, which is what turns
    // this same pass into the "contour lines" shading option (section 1.5).
    if (u_silhouette == 1) return true;
    if (u_flag_count <= 0) return abs(id - u_target) < 0.5;
    int i = int(id + 0.5);
    if (i < 0 || i >= u_flag_count) return false;
    return texelFetch(u_flags, ivec2(i, 0), 0).r > 0.5;
}

void main() {
    // Indexed through v_uv rather than gl_FragCoord: this pass runs at the widget's
    // resolution while the ID buffer is at render scale x device pixel ratio, and on any
    // HiDPI display or with SSAA enabled the two are simply different rasters. Reading
    // gl_FragCoord here samples the wrong pixels, or none at all.
    ivec2 bounds = textureSize(u_ids, 0);
    ivec2 texel = ivec2(v_uv * vec2(bounds));
    bool inside = in_set(texelFetch(u_ids, clamp(texel, ivec2(0), bounds - 1), 0).r);

    // A pixel is an outline pixel when its membership differs from that of a neighbour
    // within the radius. Exact for arbitrary topology -- holes, multiple shells, genus-1
    // organs -- which is exactly what a scaled-shell outline cannot do.
    bool boundary = false;
    for (int dy = -u_radius; dy <= u_radius && !boundary; ++dy) {
        for (int dx = -u_radius; dx <= u_radius; ++dx) {
            if (dx * dx + dy * dy > u_radius * u_radius) continue;
            ivec2 at = clamp(texel + ivec2(dx, dy), ivec2(0), bounds - 1);
            if (in_set(texelFetch(u_ids, at, 0).r) != inside) {
                boundary = true;
                break;
            }
        }
    }
    if (!boundary) discard;

    // Occlusion: the outline is drawn where the object is visible at full strength, and
    // where it is hidden at reduced opacity. With nested anatomy -- a nodule inside a
    // lung inside a body mesh -- an outline that only appears where nothing occludes it
    // is invisible exactly when it is most needed (section 2.3).
    float alpha = 1.0;
    if (!inside) {
        if (u_show_occluded == 0) discard;
        alpha = u_occluded_opacity;
    }
    f_color = vec4(u_color, alpha);
}
"""

# --------------------------------------------------------------------------- resolve
RESOLVE_FRAGMENT = """
#version 330
uniform sampler2D u_color;
in vec2 v_uv;
out vec4 f_color;

// A plain blit of the resolved colour to the widget. There used to be an FXAA branch
// here; it is gone. FXAA works on luminance edges in the final image, and this viewport
// is largely made of thin high-contrast lines -- the analytic grid, wireframes, gizmo
// axes, beam helpers, selection outlines -- which is exactly what it blurs. MSAA resolves
// the geometry edges it is meant to, and the lines stay sharp.
void main() { f_color = vec4(texture(u_color, v_uv).rgb, 1.0); }
"""

BACKGROUND_FRAGMENT = """
#version 330
uniform vec3 u_top;
uniform vec3 u_bottom;
uniform int u_style;      // 0 = solid, 1 = vertical, 2 = horizontal
uniform int u_ground;
uniform float u_horizon;  // grid-plane crossing, 0 = bottom edge, 1 = top
in vec2 v_uv;
out vec4 f_color;
void main() {
    float t = u_style == 2 ? v_uv.x : v_uv.y;
    vec3 c = u_style == 0 ? u_top : mix(u_bottom, u_top, t);
    if (u_ground == 1) {
        // Darken below the horizon, with a soft edge so a grazing camera does not get a
        // hard line across the middle of the viewport.
        float below = 1.0 - smoothstep(u_horizon - 0.02, u_horizon + 0.02, v_uv.y);
        c = mix(c, c * 0.55, below);
    }
    f_color = vec4(c, 1.0);
}
"""

# --------------------------------------------------------------- flat colour
# Vertex colours, no lighting: the wire gadgets, the gizmo, the pivots, the beam
# helpers, the safe frame and the ViewCube all draw through this one program.
FLAT_VERTEX = """
#version 330
uniform mat4 u_mvp;
in vec3 in_position;
in vec3 in_color;
out vec3 v_color;
void main() {
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

FLAT_FRAGMENT = """
#version 330
uniform float u_alpha;
in vec3 v_color;
out vec4 f_color;
void main() { f_color = vec4(v_color, u_alpha); }
"""
