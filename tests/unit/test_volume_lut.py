"""The volume preview's colour lookup table (spec v2 section 3, phase P6).

Split in two on purpose. The first half needs nothing but numpy -- the table, the
sampler, the presets and the density inversion all live outside ``gui/`` because they
have to (V14), and testing them without Qt is what proves it. The second half is marked
``gui`` and covers the geometry and settings wiring that only exists in the widget.

Nothing here draws. Whether a fragment shader produces the right pixel is not something a
unit test can answer honestly, so what is pinned instead is everything feeding it: the
quads' corners, the palette the shader indexes, and the badge that says this is not a
render.
"""

from __future__ import annotations

import numpy as np
import pytest

from xraysim.core.nodes import VolumeNode
from xraysim.core.volume_lut import (
    CUSTOM_LUT_NAME,
    LUT_PRESETS,
    TissueBand,
    VolumeLUT,
    bands_from_records,
    bands_to_records,
    preset_names,
    resolve_lut,
)
from xraysim.geometry.hu_map import SCHNEIDER_DEFAULT, WATER_ONLY


def band(name: str, lo: float, hi: float, color: str, opacity: float) -> TissueBand:
    return TissueBand(name=name, hu_min=lo, hu_max=hi, color=color, opacity=opacity)


# --------------------------------------------------------------------------- declaration
class TestTissueBand:
    def test_an_inverted_interval_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must be below"):
            band("Backwards", 100.0, -100.0, "#ffffff", 1.0)

    def test_a_bad_colour_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a #rrggbb"):
            band("Wrong", 0.0, 1.0, "not-a-colour", 1.0)

    def test_opacity_outside_the_unit_interval_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"outside 0\.\.1"):
            band("Loud", 0.0, 1.0, "#ffffff", 1.5)

    def test_a_record_round_trips(self) -> None:
        original = band("Bone", 300.0, 2000.0, "#FFFAF0", 0.9)
        restored = TissueBand.from_record(original.to_record())
        assert restored.name == "Bone"
        assert restored.hu_min == 300.0
        assert restored.color == "#fffaf0"
        assert restored.opacity == pytest.approx(0.9)


class TestVolumeLUT:
    def test_overlapping_bands_are_refused(self) -> None:
        """An overlap has no defined answer, so it is a declaration error, not a warning."""
        with pytest.raises(ValueError, match="ordered and non-overlapping"):
            VolumeLUT(
                name="broken",
                bands=(
                    band("A", -100.0, 100.0, "#ff0000", 1.0),
                    band("B", 50.0, 300.0, "#00ff00", 1.0),
                ),
            )

    def test_an_empty_lut_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no bands"):
            VolumeLUT(name="empty", bands=())

    def test_a_band_centre_samples_its_own_colour_exactly(self) -> None:
        lut = VolumeLUT(
            name="two",
            bands=(
                band("Red", -100.0, 100.0, "#ff0000", 0.25),
                band("Blue", 100.0, 300.0, "#0000ff", 0.75),
            ),
        )
        red = lut.sample(np.array([0.0]))[0]
        blue = lut.sample(np.array([200.0]))[0]
        assert red == pytest.approx([1.0, 0.0, 0.0, 0.25])
        assert blue == pytest.approx([0.0, 0.0, 1.0, 0.75])

    def test_between_centres_the_colour_is_blended(self) -> None:
        """The chosen behaviour: adjacent bands ramp into each other, they do not step."""
        lut = VolumeLUT(
            name="two",
            bands=(
                band("Black", -100.0, 100.0, "#000000", 0.0),
                band("White", 100.0, 300.0, "#ffffff", 1.0),
            ),
        )
        middle = lut.sample(np.array([100.0]))[0]  # halfway between centres 0 and 200
        assert middle == pytest.approx([0.5, 0.5, 0.5, 0.5], abs=1e-6)

    def test_outside_the_table_the_end_band_is_held(self) -> None:
        """Clamped, not faded: a volume denser than the table must not go invisible."""
        lut = LUT_PRESETS["CT-Bone"]
        far_above = lut.sample(np.array([50_000.0]))[0]
        top = lut.sample(np.array([lut.bands[-1].hu_center]))[0]
        assert far_above == pytest.approx(top)

    def test_sample_preserves_the_input_shape(self) -> None:
        lut = LUT_PRESETS["CT-All"]
        out = lut.sample(np.zeros((4, 5)))
        assert out.shape == (4, 5, 4)
        assert out.dtype == np.float32

    def test_to_texture_spans_the_requested_range(self) -> None:
        strip = LUT_PRESETS["CT-All"].to_texture(-1024.0, 3000.0, size=64)
        assert strip.shape == (64, 4)
        assert np.all(np.isfinite(strip))


class TestPresets:
    def test_every_preset_is_well_formed(self) -> None:
        """Construction validates, so simply building them all is the test."""
        for name, lut in LUT_PRESETS.items():
            assert lut.name == name
            assert lut.bands
            for a, b in zip(lut.bands, lut.bands[1:]):
                assert b.hu_min >= a.hu_max, f"{name}: {b.name} overlaps {a.name}"

    def test_air_is_transparent_in_every_preset(self) -> None:
        """Otherwise the air around the patient fogs the whole viewport."""
        for name, lut in LUT_PRESETS.items():
            assert lut.bands[0].opacity == 0.0, name

    def test_custom_is_offered_and_is_not_a_shipped_table(self) -> None:
        assert CUSTOM_LUT_NAME in preset_names()
        assert CUSTOM_LUT_NAME not in LUT_PRESETS
        assert preset_names()[-1] == CUSTOM_LUT_NAME

    def test_records_round_trip_through_json_shapes(self) -> None:
        original = LUT_PRESETS["CT-Soft-Tissue"].bands
        assert bands_from_records(bands_to_records(original)) == original

    def test_out_of_order_records_are_sorted_rather_than_refused(self) -> None:
        """A hand-edited scene file should open, not raise."""
        records = list(reversed(bands_to_records(LUT_PRESETS["CT-Bone"].bands)))
        assert bands_from_records(records) == LUT_PRESETS["CT-Bone"].bands


class TestResolveLUT:
    def test_a_preset_name_resolves_to_the_shipped_table(self) -> None:
        assert resolve_lut("CT-Bone") is LUT_PRESETS["CT-Bone"]

    def test_custom_builds_from_the_band_records(self) -> None:
        records = bands_to_records(LUT_PRESETS["CT-All"].bands)
        resolved = resolve_lut(CUSTOM_LUT_NAME, records)
        assert resolved.name == CUSTOM_LUT_NAME
        assert resolved.bands == LUT_PRESETS["CT-All"].bands

    def test_custom_with_no_bands_falls_back_rather_than_raising(self) -> None:
        """A LUT with no bands cannot be drawn; a scene containing one must still open."""
        assert resolve_lut(CUSTOM_LUT_NAME, []) is LUT_PRESETS["CT-All"]

    def test_an_unknown_preset_falls_back(self) -> None:
        assert resolve_lut("CT-Written-By-A-Newer-Build") is LUT_PRESETS["CT-All"]


# --------------------------------------------------------------------------- inversion
class TestHUFromDensity:
    """The bridge between an HU-authored table and a density-storing scene."""

    def test_the_curve_inverts_itself(self) -> None:
        hu = np.array([-500.0, -60.0, 0.0, 200.0, 800.0, 1900.0])
        indices = {s.material: i for i, s in enumerate(SCHNEIDER_DEFAULT.segments)}
        density, _ = SCHNEIDER_DEFAULT.apply(hu, indices)
        recovered = SCHNEIDER_DEFAULT.hu_from_density(
            np.asarray(density, dtype=np.float64)
        )
        # float16 storage is what limits this, not the inversion: one float16 step near
        # 1 g/cm^3 is ~1e-3, which is a few HU through the steepest segment.
        assert recovered == pytest.approx(hu, abs=6.0)

    def test_below_air_the_inverse_is_degenerate_and_says_so(self) -> None:
        """Everything under -950 HU is one density in the scene, so it is one colour.

        This is a property of what a VolumeNode stores, not of the LUT, and it is the
        reason a preset cannot separate air from very low-density lung. Pinned here so
        the limitation is a decision on record rather than a surprise.
        """
        indices = {s.material: i for i, s in enumerate(SCHNEIDER_DEFAULT.segments)}
        density, _ = SCHNEIDER_DEFAULT.apply(
            np.array([-3000.0, -1024.0, -1000.0, -951.0]), indices
        )
        recovered = SCHNEIDER_DEFAULT.hu_from_density(
            np.asarray(density, dtype=np.float64)
        )
        assert len(set(np.round(recovered, 3))) == 1

    def test_it_is_monotone(self) -> None:
        ramp = np.linspace(0.0, 5.0, 512)
        hu = SCHNEIDER_DEFAULT.hu_from_density(ramp)
        assert np.all(np.diff(hu) >= -1e-9)

    def test_open_ended_segments_get_finite_bounds(self) -> None:
        hu = SCHNEIDER_DEFAULT.hu_from_density(np.array([0.0, 1e6]))
        assert hu[0] == pytest.approx(-1024.0)
        assert hu[1] == pytest.approx(3000.0)

    def test_a_flat_segment_resolves_to_the_top_of_its_run(self) -> None:
        """Air is constant-density, so its inverse is a choice; it is a documented one."""
        assert SCHNEIDER_DEFAULT.hu_from_density(np.array([0.0012]))[0] == pytest.approx(
            -950.0
        )

    def test_a_single_material_map_also_inverts(self) -> None:
        hu = WATER_ONLY.hu_from_density(np.array([0.0, 1.0, 2.0]))
        assert np.all(np.diff(hu) > 0)


# --------------------------------------------------------------------------- geometry
def a_volume(shape: tuple[int, int, int] = (8, 8, 8)) -> VolumeNode:
    """A tiny volume with a density ramp along z."""
    nz, ny, nx = shape
    density = np.linspace(0.0, 2.0, nz * ny * nx, dtype=np.float32).reshape(shape)
    return VolumeNode(
        name="phantom",
        density=density.astype(np.float16),
        material=np.zeros(shape, np.uint8),
        spacing_mm=np.array([1.0, 2.0, 4.0]),
    )


class _VolumeConfig:
    """The ``config.volume`` attributes the geometry helpers read."""

    def __init__(self, **overrides: object) -> None:
        self.crop_box = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        self.slice_x_enabled = True
        self.slice_y_enabled = True
        self.slice_z_enabled = True
        self.slice_x_position = 0.5
        self.slice_y_position = 0.5
        self.slice_z_position = 0.5
        for key, value in overrides.items():
            setattr(self, key, value)


class _Config:
    def __init__(self, **overrides: object) -> None:
        self.volume = _VolumeConfig(**overrides)


class TestSliceGeometry:
    def test_three_enabled_slices_give_three_quads(self) -> None:
        from xraysim.gui.viewport.volume_preview import slice_quads

        quads = slice_quads(a_volume(), _Config())
        assert [q.axis for q in quads] == [0, 1, 2]
        for quad in quads:
            assert quad.world.shape == (4, 3)
            assert quad.uvw.shape == (4, 3)

    def test_a_disabled_slice_is_not_built(self) -> None:
        from xraysim.gui.viewport.volume_preview import slice_quads

        quads = slice_quads(a_volume(), _Config(slice_y_enabled=False))
        assert [q.axis for q in quads] == [0, 2]

    def test_the_fixed_axis_is_constant_across_the_quad(self) -> None:
        from xraysim.gui.viewport.volume_preview import slice_quads

        quads = slice_quads(a_volume(), _Config(slice_z_position=0.25))
        axial = next(q for q in quads if q.axis == 2)
        assert axial.uvw[:, 2] == pytest.approx(0.25)

    def test_the_quad_spans_the_crop_box_not_the_whole_volume(self) -> None:
        from xraysim.gui.viewport.volume_preview import slice_quads

        crop = (0.2, 0.2, 0.0, 0.8, 0.6, 1.0)
        axial = next(
            q for q in slice_quads(a_volume(), _Config(crop_box=crop)) if q.axis == 2
        )
        assert axial.uvw[:, 0].min() == pytest.approx(0.2)
        assert axial.uvw[:, 0].max() == pytest.approx(0.8)
        assert axial.uvw[:, 1].max() == pytest.approx(0.6)

    def test_a_slice_outside_the_crop_box_yields_nothing(self) -> None:
        """A frame around nothing is worse than no frame."""
        from xraysim.gui.viewport.volume_preview import slice_quads

        quads = slice_quads(
            a_volume(),
            _Config(crop_box=(0.0, 0.0, 0.0, 1.0, 1.0, 0.4), slice_z_position=0.9),
        )
        assert [q.axis for q in quads] == [0, 1]

    def test_an_inverted_crop_box_is_ordered_rather_than_refused(self) -> None:
        from xraysim.gui.viewport.volume_preview import crop_bounds

        lo, hi = crop_bounds((0.9, 0.0, 0.0, 0.1, 1.0, 1.0))
        assert lo[0] == pytest.approx(0.1)
        assert hi[0] == pytest.approx(0.9)

    def test_corners_land_on_the_volume_bounds_in_world_space(self) -> None:
        from xraysim.gui.viewport.volume_preview import slice_quads

        node = a_volume()
        lo, hi = node.bounds_local()
        axial = next(q for q in slice_quads(node, _Config()) if q.axis == 2)
        assert axial.world[:, 0].min() == pytest.approx(lo[0])
        assert axial.world[:, 0].max() == pytest.approx(hi[0])


class TestOrientationLabels:
    """Getting these wrong produces silently mirrored anatomy (section 5.1)."""

    def test_an_identity_affine_gives_lps_letters(self) -> None:
        from xraysim.gui.viewport.volume_preview import orientation_labels

        node = a_volume()
        node.affine = np.eye(4)
        letters = {letter for _point, letter in orientation_labels(node)}
        assert letters == {"L", "R", "A", "P", "S", "I"}

    def test_a_flipped_affine_flips_the_letters(self) -> None:
        from xraysim.gui.viewport.volume_preview import orientation_labels

        node = a_volume()
        node.affine = np.diag([1.0, 1.0, 1.0, 1.0])
        upright = {
            tuple(np.round(p, 6)): letter for p, letter in orientation_labels(node)
        }

        node.affine = np.diag([-1.0, 1.0, 1.0, 1.0])
        mirrored = {
            tuple(np.round(p, 6)): letter for p, letter in orientation_labels(node)
        }
        # Same six anchor points, and the pair on the flipped axis has swapped.
        assert set(upright) == set(mirrored)
        swapped = [k for k in upright if upright[k] != mirrored[k]]
        assert sorted(upright[k] for k in swapped) == ["L", "R"]

    def test_a_volume_with_no_affine_still_labels_its_own_axes(self) -> None:
        from xraysim.gui.viewport.volume_preview import orientation_labels

        node = a_volume()
        node.affine = None
        assert len(orientation_labels(node)) == 6


class TestPreviewBudget:
    def test_a_volume_within_budget_is_uploaded_at_full_resolution(self) -> None:
        from xraysim.gui.viewport.volume_preview import _preview_step

        assert _preview_step((64, 64, 64), budget_mb=64, max_3d=2048) == 1

    def test_a_volume_over_budget_is_strided_down(self) -> None:
        from xraysim.gui.viewport.volume_preview import _preview_step

        # 512^3 at two bytes a voxel is 268 MB; a 64 MB budget cannot hold it.
        step = _preview_step((512, 512, 512), budget_mb=64, max_3d=2048)
        assert step > 1
        sampled = -(-512 // step)
        assert sampled**3 * 2 <= 64_000_000

    def test_the_driver_texture_limit_is_respected_even_within_budget(self) -> None:
        from xraysim.gui.viewport.volume_preview import _preview_step

        step = _preview_step((256, 256, 256), budget_mb=2048, max_3d=128)
        assert -(-256 // step) <= 128


class TestHUMapLookup:
    def test_a_map_this_build_does_not_ship_falls_back_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from xraysim.gui.viewport.volume_preview import hu_map_for

        node = a_volume()
        node.hu_map_name = "invented_by_a_newer_build"
        with caplog.at_level("WARNING"):
            found = hu_map_for(node)
        assert found.name == "schneider_default"
        assert "does not ship" in caplog.text

    def test_the_named_map_is_used_when_it_exists(self) -> None:
        from xraysim.gui.viewport.volume_preview import hu_map_for

        node = a_volume()
        node.hu_map_name = "water_only"
        assert hu_map_for(node).name == "water_only"
