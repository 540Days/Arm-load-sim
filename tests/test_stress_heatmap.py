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
