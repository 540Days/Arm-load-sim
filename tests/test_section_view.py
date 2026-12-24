"""Cross-section stress inspection: the 2-D view must agree with the beam model."""

from collections.abc import Callable

import numpy as np
import pytest

from simulation.engine import Inputs, analyse_pose, solve_beam
from simulation.geometry import load_arm
from visualisation.section_view import SectionInspector
from visualisation.stress_heatmap import HeatmapMode

from conftest import channel  # noqa: F401

G = 9.81


def _corner_stresses(heatmap, inputs, beam, angle_deg, y, outline):
    """Stress at the polygon corners using the same engine formula."""
    return heatmap.section_stress(inputs, beam, angle_deg, y, outline[:-1])


def test_section_max_min_matches_corners(save_stl: Callable) -> None:
    """The finest grid should hit stresses close to the section corners."""
    web, flange, t, length = 0.0254, 0.01397, 0.00157, 0.4
    bar = load_arm(save_stl(channel(web, flange, t, length)), units="m")
    inputs = Inputs(load_mass=0.5, swing_plane="X-Y", material="Mild Steel")
    beam = solve_beam(bar, inputs)

    inspector = SectionInspector(bar, grid_spacing=0.0001)
    snap = inspector.snapshot(inputs, beam, 0, length / 2)
    corners = _corner_stresses(inspector.heatmap, inputs, beam, 0, length / 2, inspector._outline)

    assert snap.max_stress == pytest.approx(float(np.max(corners)), rel=0.02)
    assert snap.min_stress == pytest.approx(float(np.min(corners)), rel=0.02)


def test_section_max_matches_engine_global_max(save_stl: Callable) -> None:
    """At the worst slice the section view maximum equals the engine's arm maximum."""
    web, flange, t, length = 0.0254, 0.01397, 0.00157, 0.4
    bar = load_arm(save_stl(channel(web, flange, t, length)), units="m")
    inputs = Inputs(load_mass=0.5, swing_plane="X-Y", material="Mild Steel")
    beam = solve_beam(bar, inputs)

    inspector = SectionInspector(bar, grid_spacing=0.0003)
    # Sweep slices and find the largest section-view maximum.
    best = 0.0
    for y in np.linspace(0, length, 21):
        snap = inspector.snapshot(inputs, beam, 0, y)
        best = max(best, abs(snap.max_stress), abs(snap.min_stress))

    engine_max = analyse_pose(bar, inputs, 0)["max_stress"]
    assert best == pytest.approx(engine_max, rel=0.02)


def test_centroid_matches_section_property(save_stl: Callable) -> None:
    web, flange, t, length = 0.0254, 0.01397, 0.00157, 0.4
    bar = load_arm(save_stl(channel(web, flange, t, length)), units="m")
    inputs = Inputs(load_mass=0.5, material="Mild Steel")
    beam = solve_beam(bar, inputs)

    inspector = SectionInspector(bar)
    y = length / 3
    snap = inspector.snapshot(inputs, beam, 0, y)

    # Find the slice closest to y.
    section = bar["section"]
    nearest = int(np.abs(section.places - y).argmin())
    assert snap.centroid == pytest.approx(section.centroids[nearest], abs=1e-6)


def test_neutral_axis_has_near_zero_stress(save_stl: Callable) -> None:
    """Points on the plotted neutral axis line should have ~0 stress."""
    web, flange, t, length = 0.0254, 0.01397, 0.00157, 0.4
    bar = load_arm(save_stl(channel(web, flange, t, length)), units="m")
    inputs = Inputs(load_mass=0.5, swing_plane="Y-Z", material="Mild Steel")
    beam = solve_beam(bar, inputs)

    inspector = SectionInspector(bar, grid_spacing=0.0003)
    snap = inspector.snapshot(inputs, beam, 0, length * 0.75)
    assert snap.neutral_axis is not None

    stress_on_axis = inspector.heatmap.section_stress(
        inputs, beam, 0, snap.y, snap.neutral_axis)
    assert np.max(np.abs(stress_on_axis)) < 1e3


def test_stress_changes_with_arm_angle(save_stl: Callable) -> None:
    web, flange, t, length = 0.0254, 0.01397, 0.00157, 0.4
    bar = load_arm(save_stl(channel(web, flange, t, length)), units="m")
    inputs = Inputs(load_mass=0.5, swing_plane="X-Y", material="Mild Steel")
    beam = solve_beam(bar, inputs)

    inspector = SectionInspector(bar, grid_spacing=0.0005)
    y = length / 2
    snap0 = inspector.snapshot(inputs, beam, 0, y)
    snap90 = inspector.snapshot(inputs, beam, 90, y)
    # Horizontal arm bends, upright arm is mainly compressed.
    assert max(abs(snap0.max_stress), abs(snap0.min_stress)) > 3 * max(
        abs(snap90.max_stress), abs(snap90.min_stress))


def test_section_safety_factor_is_yield_over_stress(save_stl: Callable) -> None:
    web, flange, t, length = 0.0254, 0.01397, 0.00157, 0.4
    bar = load_arm(save_stl(channel(web, flange, t, length)), units="m")
    inputs = Inputs(load_mass=0.5, swing_plane="X-Y", material="Mild Steel")
    beam = solve_beam(bar, inputs)

    inspector = SectionInspector(bar, grid_spacing=0.0005)
    snap = inspector.snapshot(inputs, beam, 0, length / 2)
    sf_values = inputs.material["yield"] / np.abs(snap.stress)
    expected_min_sf = float(np.min(sf_values[np.isfinite(sf_values)]))
    assert expected_min_sf == pytest.approx(
        inputs.material["yield"] / max(abs(snap.max_stress), abs(snap.min_stress)), rel=1e-4)
