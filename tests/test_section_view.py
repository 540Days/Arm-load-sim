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


# -------------------- Drawing --------------------

from matplotlib.path import Path as MplPath  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from visualisation.section_view import SectionView  # noqa: E402
from visualisation.stress_heatmap import (  # noqa: E402
    SAFE_ENOUGH, SAFETY_DISPLAY_CAP, StressHeatmap, safety_display_range,
)


@pytest.fixture(scope="module")
def solved_channel(tmp_path_factory: pytest.TempPathFactory):
    path = tmp_path_factory.mktemp("section") / "arm.stl"
    channel(0.0254, 0.01397, 0.00157, 0.4).export(path)
    bar = load_arm(path, units="m")
    inputs = Inputs(load_mass=0.5, swing_plane="X-Y", material="Mild Steel")
    return bar, inputs, solve_beam(bar, inputs)


@pytest.fixture
def view() -> SectionView:
    QApplication.instance() or QApplication([])
    return SectionView()


def drawn(view: SectionView) -> tuple[np.ndarray, tuple[float, float]]:
    """The colours' values and colour range of the plot on screen."""
    shading = view.figure.axes[0].collections[0]
    return np.asarray(shading.get_array()), shading.get_clim()


@pytest.mark.parametrize("scale", [0.0, 1e-12])
def test_zero_and_near_zero_stress_plot_as_safe(solved_channel, view: SectionView, scale: float) -> None:
    bar, inputs, beam = solved_channel
    quiet = beam._replace(bending=beam.bending * scale)
    view.set_arm(bar)
    view.update_state(inputs, quiet, 0, mode=HeatmapMode.SAFETY_FACTOR)
    values, (low, high) = drawn(view)
    assert np.isfinite(values).all() and np.isfinite([low, high]).all() and low < high
    assert values == pytest.approx(high), "no stress shows at the safe end of the scale, not at 1"
    # The factors worked out are left as they are.
    stress = view._last_snapshot.stress
    assert np.all(np.abs(stress) < 1e-3)


def test_section_and_3d_safety_scales_agree(solved_channel, view: SectionView) -> None:
    bar, inputs, beam = solved_channel
    view.set_arm(bar)
    view.update_state(inputs, beam, 0, mode=HeatmapMode.SAFETY_FACTOR, y_fraction=0.5)
    values, clim = drawn(view)
    factors = inputs.material["yield"] / np.abs(view._last_snapshot.stress)
    assert clim == pytest.approx(safety_display_range(factors))
    assert values.max() <= clim[1] and factors.max() > clim[1], "only the drawing is capped"
    assert view.figure.axes[-1].get_label() == "<colorbar>"

    heatmap = StressHeatmap(bar)
    whole = heatmap.scalar_values(inputs, beam, 0, HeatmapMode.SAFETY_FACTOR)
    assert np.isinf(safety_display_range(whole)).sum() == 0
    assert safety_display_range(np.array([np.inf, np.inf])) == (SAFE_ENOUGH, 10 * SAFE_ENOUGH)
    assert safety_display_range(np.array([2.0, 30.0, np.inf])) == (2.0, 30.0)
    assert safety_display_range(np.array([2.0, 300.0, np.inf])) == (2.0, SAFETY_DISPLAY_CAP)
    assert safety_display_range(np.array([65.0, 4000.0])) == (65.0, 650.0)
    assert safety_display_range(np.array([1e14, 1e15])) == (SAFE_ENOUGH, 10 * SAFE_ENOUGH)


@pytest.mark.parametrize("spacing", [0.0005, 0.0003, 0.0001])
def test_the_open_side_of_the_channel_stays_empty(solved_channel, spacing: float) -> None:
    """No drawn triangle may reach outside the outline, even across an inside corner."""
    bar, inputs, beam = solved_channel
    snap = SectionInspector(bar, grid_spacing=spacing).snapshot(inputs, beam, 0, 0.2)
    corners = snap.points[snap.triangulation.triangles[~snap.triangulation.mask]]
    share = np.array([(a, b, 1 - a - b) for a in np.linspace(0, 1, 11) for b in np.linspace(0, 1, 11) if a + b <= 1])
    samples = np.einsum("sk,nkd->nsd", share, corners).reshape(-1, 2)
    assert MplPath(snap.outline).contains_points(samples, radius=-1e-9).all()

    # The metal is still filled: the drawn area is close to the outline's.
    (ax, az), (bx, bz) = (corners[:, 1] - corners[:, 0]).T, (corners[:, 2] - corners[:, 0]).T
    drawn_area = np.abs(ax * bz - az * bx).sum() / 2
    x, z = snap.outline[:-1].T
    outline_area = abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))) / 2
    assert 0.5 * outline_area < drawn_area <= outline_area


def test_a_new_arm_clears_the_old_results(solved_channel, view: SectionView, save_stl: Callable) -> None:
    bar, inputs, beam = solved_channel
    view.set_arm(bar)
    view.update_state(inputs, beam, 0)
    assert view._last_snapshot is not None and view.figure.axes[0].collections

    other = load_arm(save_stl(channel(0.03, 0.015, 0.002, 0.3)), units="m")
    view.set_arm(other)
    assert view.arm is other
    assert (view._inputs, view._beam, view._last_snapshot) == (None, None, None)
    assert not view.figure.axes[0].collections, "nothing from the old arm is drawn"
    assert view.info_label.text() == ""

    view.slider.setValue(300)   # moving the slider doesn't bring the old results back
    assert view._last_snapshot is None

    new_beam = solve_beam(other, inputs)
    view.update_state(inputs, new_beam, 0)
    assert view._last_snapshot is not None and view.figure.axes[0].collections
