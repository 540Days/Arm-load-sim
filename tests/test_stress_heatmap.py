"""Whole-arm stress heatmap: structural correctness against the engine and hand sums."""

from collections.abc import Callable

import numpy as np
import pytest

from simulation.engine import Inputs, analyse_pose, solve_beam
from simulation.geometry import load_arm
from visualisation.stress_heatmap import HeatmapMode, StressHeatmap

from conftest import box, channel  # noqa: F401

G = 9.81


def test_heatmap_max_matches_engine_for_solid_box(save_stl: Callable) -> None:
    """On a solid box the vertices include the outer corners, so the maxima agree."""
    bar = load_arm(save_stl(box(0.020, 0.010, 0.4)), units="m")
    inputs = Inputs(load_mass=2.0, material="Mild Steel")
    beam = solve_beam(bar, inputs)
    pose = analyse_pose(bar, inputs, 0)

    hm = StressHeatmap(bar)
    values = hm.scalar_values(inputs, beam, 0, HeatmapMode.NORMAL_STRESS)
    assert np.max(np.abs(values)) == pytest.approx(pose["max_stress"], rel=1e-4)

    sf = hm.scalar_values(inputs, beam, 0, HeatmapMode.SAFETY_FACTOR)
    assert np.min(sf[np.isfinite(sf)]) == pytest.approx(pose["safety_factor"], rel=1e-4)


def test_max_stress_scales_with_applied_load(save_stl: Callable) -> None:
    """Doubling the payload nearly doubles the peak stress when the payload dominates."""
    bar = load_arm(save_stl(box(0.020, 0.010, 0.1)), units="m")
    inputs1 = Inputs(load_mass=10.0, material="ABS Plastic")
    inputs2 = Inputs(load_mass=20.0, material="ABS Plastic")
    beam1 = solve_beam(bar, inputs1)
    beam2 = solve_beam(bar, inputs2)

    hm = StressHeatmap(bar)
    v1 = np.max(np.abs(hm.scalar_values(inputs1, beam1, 0, HeatmapMode.NORMAL_STRESS)))
    v2 = np.max(np.abs(hm.scalar_values(inputs2, beam2, 0, HeatmapMode.NORMAL_STRESS)))
    # Self-weight is small here, so the ratio is close to 2.
    assert 1.90 < v2 / v1 < 2.10


def test_stress_distribution_is_linear_across_box_height(save_stl: Callable) -> None:
    """Bending stress changes sign across the neutral axis and is equal at the edges."""
    bar = load_arm(save_stl(box(0.020, 0.010, 0.4)), units="m")
    inputs = Inputs(load_mass=2.0, material="Mild Steel")
    beam = solve_beam(bar, inputs)
    hm = StressHeatmap(bar)
    values = hm.scalar_values(inputs, beam, 0, HeatmapMode.NORMAL_STRESS)

    verts = bar["vertices"]
    near_root = verts[:, 1] < 0.02
    top = np.where(near_root & (verts[:, 0] > 0.009) & (verts[:, 0] < 0.011))[0]
    bottom = np.where(near_root & (verts[:, 0] > -0.011) & (verts[:, 0] < -0.009))[0]

    assert len(top) > 0 and len(bottom) > 0
    assert np.mean(values[top]) == pytest.approx(-np.mean(values[bottom]), rel=0.05)


def test_channel_centroid_is_shifted_toward_the_web(save_stl: Callable) -> None:
    """A C-channel's structural centroid in the flange direction is not the geometric centre."""
    web, flange, t, length = 0.0254, 0.01397, 0.00157, 0.4
    bar = load_arm(save_stl(channel(web, flange, t, length)), units="m")
    section = bar["section"]

    # After load_arm centres the model, the web midpoint is at X = 0.
    assert np.abs(section.centroids[:, 0]).max() < 1e-8
    # load_arm centres Z on the geometric mid-depth.  The structural centroid is
    # shifted toward the web, so it sits between the geometric centre (0) and the
    # web edge (-flange / 2).
    centroid_z = float(section.centroids[:, 1].mean())
    assert -flange / 2 < centroid_z < 0


def test_stress_is_highest_at_channel_outer_fibres(save_stl: Callable) -> None:
    """Under bending about X the largest magnitudes occur at Z = 0 and Z = flange."""
    web, flange, t, length = 0.0254, 0.01397, 0.00157, 0.4
    bar = load_arm(save_stl(channel(web, flange, t, length)), units="m")
    inputs = Inputs(load_mass=0.5, swing_plane="Y-Z", material="Mild Steel")
    beam = solve_beam(bar, inputs)
    hm = StressHeatmap(bar)
    values = hm.scalar_values(inputs, beam, 0, HeatmapMode.NORMAL_STRESS)

    verts = bar["vertices"]
    near_root = verts[:, 1] < 0.02
    # load_arm centres Z, so the original web (Z = 0) moves to -flange / 2 and the
    # original flange tip (Z = flange) moves to +flange / 2.
    web_edge = np.where(near_root & (verts[:, 2] < -flange / 2 + 0.0005) & (verts[:, 2] > -flange / 2 - 0.0005))[0]
    flange_tip = np.where(near_root & (verts[:, 2] > flange / 2 - 0.0005))[0]
    assert len(web_edge) > 0 and len(flange_tip) > 0
    # The flange tip is farther from the shifted neutral axis, so it dominates.
    assert np.max(np.abs(values[flange_tip])) > 0.9 * np.max(np.abs(values))
    # The web edge is still a highly stressed outer fibre.
    assert np.max(np.abs(values[web_edge])) > 0.3 * np.max(np.abs(values))


def test_peak_identifies_the_vertex_with_largest_stress(save_stl: Callable) -> None:
    bar = load_arm(save_stl(box(0.020, 0.010, 0.4)), units="m")
    inputs = Inputs(load_mass=2.0, material="Mild Steel")
    beam = solve_beam(bar, inputs)
    hm = StressHeatmap(bar)
    values = hm.scalar_values(inputs, beam, 0, HeatmapMode.NORMAL_STRESS)
    peak = hm.peak()

    assert abs(peak.value) == pytest.approx(np.max(np.abs(values)))
    assert peak.safety_factor == pytest.approx(inputs.material["yield"] / abs(peak.value))
    assert np.allclose(peak.location, bar["vertices"][peak.vertex_index])


def test_zero_load_stress_is_finite_and_matches_engine(save_stl: Callable) -> None:
    bar = load_arm(save_stl(box(0.020, 0.010, 0.4)), units="m")
    inputs = Inputs(load_mass=0.0, material="Mild Steel")
    beam = solve_beam(bar, inputs)
    hm = StressHeatmap(bar)
    values = hm.scalar_values(inputs, beam, 0, HeatmapMode.NORMAL_STRESS)

    assert np.all(np.isfinite(values))
    assert np.max(np.abs(values)) < 5e6
    assert np.max(np.abs(values)) == pytest.approx(analyse_pose(bar, inputs, 0)["max_stress"], rel=1e-4)


def test_safety_factor_mode_is_positive_and_inverse_of_stress(save_stl: Callable) -> None:
    bar = load_arm(save_stl(box(0.020, 0.010, 0.4)), units="m")
    inputs = Inputs(load_mass=2.0, material="Mild Steel")
    beam = solve_beam(bar, inputs)
    hm = StressHeatmap(bar)
    stress = hm.scalar_values(inputs, beam, 0, HeatmapMode.NORMAL_STRESS)
    sf = hm.scalar_values(inputs, beam, 0, HeatmapMode.SAFETY_FACTOR)

    expected = inputs.material["yield"] / np.abs(stress)
    assert np.all(sf > 0)
    assert np.allclose(sf, expected)


def test_stress_falls_from_horizontal_to_upright(save_stl: Callable) -> None:
    """At 0° the arm bends; at 90° it is only compressed, so stress drops."""
    bar = load_arm(save_stl(box(0.020, 0.010, 0.4)), units="m")
    inputs = Inputs(load_mass=2.0, material="Mild Steel")
    beam = solve_beam(bar, inputs)
    hm = StressHeatmap(bar)
    v0 = np.max(np.abs(hm.scalar_values(inputs, beam, 0, HeatmapMode.NORMAL_STRESS)))
    v90 = np.max(np.abs(hm.scalar_values(inputs, beam, 90, HeatmapMode.NORMAL_STRESS)))
    assert v0 > 5 * v90


def test_real_arm_heatmap_is_close_to_engine_max(arm) -> None:
    """The original holed STL has no vertex exactly at every outer corner, but stays close."""
    inputs = Inputs(load_mass=1.0)
    beam = solve_beam(arm, inputs)
    pose = analyse_pose(arm, inputs, 0)
    hm = StressHeatmap(arm)
    values = hm.scalar_values(inputs, beam, 0, HeatmapMode.NORMAL_STRESS)
    assert np.max(np.abs(values)) == pytest.approx(pose["max_stress"], rel=0.10)


# -------------------- What the colours show --------------------

from visualisation.stress_heatmap import (  # noqa: E402
    SAFETY_CMAP, STRESS_CMAP, display_values, safety_display_range,
)


def test_the_colour_scale_runs_blue_to_red_with_no_white() -> None:
    colours = STRESS_CMAP(np.linspace(0, 1, 256))[:, :3]
    low, high = colours[0], colours[-1]
    assert low[2] > low[0] and high[0] > high[2], "low stress is blue, high stress is red"
    assert np.linalg.norm(colours - 1, axis=1).min() > 0.5, "no white anywhere on the scale"
    steps = np.linalg.norm(np.diff(colours, axis=0), axis=1)
    assert steps.max() < 0.05, "continuous, not bands"
    assert np.allclose(SAFETY_CMAP(0.0), STRESS_CMAP(1.0)), "a low safety factor is red"
    bad = np.array(STRESS_CMAP.get_bad()[:3])
    assert np.abs(colours - bad).max(axis=1).min() > 0.1, "missing data has its own colour, off the scale"


def test_stress_shows_as_its_size_in_mpa_and_missing_stays_missing() -> None:
    signed = np.array([-3e6, 0.0, 1.5e6, np.nan])
    shown, (low, high), capped = display_values(signed, HeatmapMode.NORMAL_STRESS)
    assert shown[:3] == pytest.approx([3.0, 0.0, 1.5]) and np.isnan(shown[3])
    assert (low, high) == (0.0, 3.0) and not capped
    assert signed[0] == -3e6, "the values worked out are left alone"

    factors = np.array([2.0, 300.0, np.inf, np.nan])
    shown, scale, capped = display_values(factors, HeatmapMode.SAFETY_FACTOR)
    assert scale == safety_display_range(factors) and capped
    assert shown[:3] == pytest.approx([2.0, scale[1], scale[1]]) and np.isnan(shown[3])


def test_zero_stress_still_has_a_scale() -> None:
    shown, (low, high), _ = display_values(np.zeros(4), HeatmapMode.NORMAL_STRESS)
    assert low < high and (shown == 0).all()


# -------------------- Assemblies: one heatmap per member, one scale --------------------

from simulation.assembly import FIXED, single_member  # noqa: E402
from simulation.assembly_solver import solve_assembly  # noqa: E402
from simulation.materials import MATERIALS  # noqa: E402
from visualisation.stress_heatmap import display_values, shared_scale  # noqa: E402


def two_bar_result(save_stl: Callable, mass: float = 1.0):
    bar = load_arm(save_stl(box(0.020, 0.010, 0.2)), units="m")
    assembly = single_member(bar, "bar", (0, 0, 0), (0, 0.2, 0), mass)
    assembly.loads[0] = assembly.update(assembly.loads[0], member="M2")
    assembly.add_member("bar", position=(0, 0.2, 0), rotation=(0, 0, 0))
    assembly.add_joint(FIXED, "M1", "M2", (0, 0.2, 0))
    return bar, solve_assembly(assembly)


def test_one_member_assembly_heatmap_matches_the_single_member_one(save_stl: Callable) -> None:
    bar = load_arm(save_stl(box(0.020, 0.010, 0.4)), units="m")
    inputs = Inputs(load_mass=2.0, pivot_position=(0, 0, 0), payload_position=(0, 0.4, 0))
    single = StressHeatmap(bar).scalar_values(inputs, solve_beam(bar, inputs), 30, HeatmapMode.NORMAL_STRESS)
    result = solve_assembly(single_member(bar, "bar", (0, 0, 0), (0, 0.4, 0), 2.0))
    member = StressHeatmap(bar).member_values(result.members["M1"].bending, 1.0, 30, HeatmapMode.NORMAL_STRESS)
    assert np.abs(member).max() == pytest.approx(np.abs(single).max(), rel=0.01)


def test_each_member_gets_its_own_stress(save_stl: Callable) -> None:
    bar, result = two_bar_result(save_stl)
    heatmap = StressHeatmap(bar)
    strength = MATERIALS[result.assembly.member("M1").material]["yield"]
    values = {m: heatmap.member_values(result.members[m].bending, strength, 0, HeatmapMode.NORMAL_STRESS)
              for m in ("M1", "M2")}
    for member_id, stress in values.items():
        # The box's corners are vertices, so the heatmap's peak is the member's own peak from the solver.
        assert np.abs(stress).max() == pytest.approx(result.member_stress(member_id, 0), rel=1e-3), member_id
    assert np.abs(values["M1"]).max() > 1.5 * np.abs(values["M2"]).max(), "the inner bar carries more"
    assert not np.allclose(values["M1"], values["M2"]), "never the first member's values for every member"


def test_members_share_one_colour_scale(save_stl: Callable) -> None:
    low, high = np.full(4, 20e6), np.full(4, 100e6)
    shown, scalar_range, _ = shared_scale({"M1": low, "M2": high}, HeatmapMode.NORMAL_STRESS)
    assert scalar_range == (0.0, pytest.approx(100.0)), "the legend runs to the highest member's stress"
    assert shown["M1"] == pytest.approx(20.0) and shown["M2"] == pytest.approx(100.0), "in MPa, the same on both"
    # Safety factors: one range for both, from the weakest member up.
    shown, (lowest, top), _ = shared_scale({"M1": np.full(4, 2.0), "M2": np.full(4, 40.0)}, HeatmapMode.SAFETY_FACTOR)
    assert lowest == pytest.approx(2.0) and shown["M2"] == pytest.approx(min(40.0, top))


def test_missing_or_broken_member_results_show_as_missing_without_crashing(save_stl: Callable) -> None:
    bar, result = two_bar_result(save_stl)
    heatmap = StressHeatmap(bar)
    broken = result.members["M1"].bending.copy()
    broken[0, 3, 1] = np.nan
    for bending in (None, broken, np.zeros((2, 3, 3))):
        values = heatmap.member_values(bending, 1.0, 0, HeatmapMode.NORMAL_STRESS)
        assert np.isnan(values).all()
    shown, scalar_range, _ = shared_scale({"M1": np.full(4, np.nan), "M2": np.full(4, np.nan)}, HeatmapMode.NORMAL_STRESS)
    assert np.isnan(shown["M1"]).all() and scalar_range[1] > 0
    shown, _, _ = shared_scale({"M1": np.zeros(4)}, HeatmapMode.NORMAL_STRESS)
    assert shown["M1"] == pytest.approx(0.0), "zero stress is the bottom of the scale, not missing"
    no_stress = heatmap.member_values(np.zeros_like(result.members["M1"].bending), 1.0, 0, HeatmapMode.SAFETY_FACTOR)
    assert np.isinf(no_stress).all() and display_values(no_stress, HeatmapMode.SAFETY_FACTOR)[1][0] > 0


def test_signed_normal_stress_is_symmetric_and_separates_tension_and_compression() -> None:
    from visualisation.stress_heatmap import SIGNED_CMAP

    signed = np.array([-40e6, 0.0, 25e6, np.nan])
    shown, (low, high), capped = display_values(signed, HeatmapMode.SIGNED_STRESS)
    assert shown[:3] == pytest.approx([-40.0, 0.0, 25.0]) and np.isnan(shown[3])
    assert (low, high) == pytest.approx((-40.0, 40.0)) and not capped

    neg_col, zero_col, pos_col = (np.array(SIGNED_CMAP(x)[:3]) for x in (0.0, 0.5, 1.0))
    assert neg_col[2] > 0.7 and neg_col[0] < 0.3, "compression (-) is blue"
    assert pos_col[0] > 0.7 and pos_col[2] < 0.3, "tension (+) is red"
    assert np.std(zero_col) < 0.1, "0 MPa is neutral"

    parts, scale, _ = shared_scale(
        {"M1": np.array([-40e6, 30e6]), "M2": np.array([-100e6, 80e6])},
        HeatmapMode.SIGNED_STRESS,
    )
    assert scale == pytest.approx((-100.0, 100.0))
    assert parts["M1"] == pytest.approx([-40.0, 30.0])
    assert parts["M2"] == pytest.approx([-100.0, 80.0])


def test_constant_safety_factor_never_collapses_colour_scale() -> None:
    for value in (1.0, 20.0, 100.0, 250.0):
        low, high = safety_display_range(np.full(8, value))
        assert np.isfinite(low) and np.isfinite(high) and low < high


def test_multi_geometry_assembly_members_get_independent_stress_on_one_scale(save_stl: Callable) -> None:
    bar_a = load_arm(save_stl(box(0.024, 0.012, 0.3), "bar_a.stl"), units="m")
    bar_b = load_arm(save_stl(box(0.016, 0.010, 0.15), "bar_b.stl"), units="m")
    assembly = single_member(bar_a, "bar_a", (0, 0, 0), (0, 0.15, 0), 1.5)
    assembly.geometries["bar_b"] = bar_b
    assembly.add_member("bar_b", position=(0, 0.3, 0))
    assembly.add_joint(FIXED, "M1", "M2", (0, 0.3, 0))
    assembly.update(assembly.load("L1"), member="M2", position=(0, 0.15, 0))
    result = solve_assembly(assembly)

    raw = {
        m.id: StressHeatmap(assembly.geometry_of(m)).member_values(
            result.members[m.id].bending,
            MATERIALS[m.material]["yield"],
            0.0,
            HeatmapMode.SIGNED_STRESS,
        )
        for m in assembly.members
    }
    for member_id, values in raw.items():
        assert np.isfinite(values).all()
        assert np.max(np.abs(values)) == pytest.approx(result.member_stress(member_id, 0.0), rel=1e-3)
        assert values.min() < 0 < values.max(), "both tension and compression present"
    shown, (lo, hi), _ = shared_scale(raw, HeatmapMode.SIGNED_STRESS)
    assert lo == pytest.approx(-hi) and hi == pytest.approx(max(np.abs(v).max() for v in raw.values()) / 1e6)
    assert np.max(np.abs(shown["M1"])) != pytest.approx(np.max(np.abs(shown["M2"])))
