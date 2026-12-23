"""Loads, beam model and results, checked against hand sums and textbook formulas."""

from collections.abc import Callable

import numpy as np
import pytest

from conftest import angle_bar, angle_bar_I, box, flat_bar
from simulation import engine
from simulation.engine import Inputs, Pose, analyse_pose, angles_needing, motor_torque, run_simulation, where
from simulation.geometry import COORDINATE_TRANSFORM, SWING_PLANES, Arm, arm_to_room, gravity_in_arm, load_arm

G = 9.81


def worst(poses: list[Pose]) -> tuple[float, float, float]:
    return (max(p["motor_torque"] for p in poses), min(p["safety_factor"] for p in poses),
            max(p["tip_deflection"] for p in poses) * 1000)


@pytest.mark.parametrize("grams, plane, torque, safety, sag", [
    (250, "X-Y", 1.254, 57.3, 0.190), (1000, "X-Y", 4.524, 15.86, 0.702),
    (250, "Y-Z", 1.254, 16.92, 0.937), (1000, "Y-Z", 4.524, 4.69, 3.464),
    (250, "X-Z", 0.002, 16.55, 0.937), (1000, "X-Z", 0.002, 4.59, 3.464),
])
def test_real_arm_matches_a_separate_calculation(
    arm: Arm, grams: int, plane: str, torque: float, safety: float, sag: float,
) -> None:
    """The expected numbers come from another program: scan lines across the STL, then plain statics."""
    got = worst(run_simulation(arm, Inputs(load_mass=grams / 1000, swing_plane=plane)))
    assert got[0] == pytest.approx(torque, rel=0.01, abs=0.001)
    assert got[1] == pytest.approx(safety, rel=0.01)
    assert got[2] == pytest.approx(sag, rel=0.01)


def test_angles_are_true_two_degree_steps_up_to_90(arm: Arm) -> None:
    angles = [p["angle_deg"] for p in run_simulation(arm, Inputs())]
    assert angles == pytest.approx(list(range(0, 91, 2)))


def test_whole_arm_counts_as_weight(arm: Arm) -> None:
    held_in_the_middle = Inputs(load_mass=0, pivot_position=arm["centre"])
    assert motor_torque(arm, held_in_the_middle, 0) == pytest.approx(0, abs=1e-9)
    held_at_the_end = Inputs(load_mass=0)
    grams = arm["volume"] * held_at_the_end.material["density"] * 1000
    assert grams == pytest.approx(75.2, abs=0.1)
    assert abs(motor_torque(arm, held_at_the_end, 0)) == pytest.approx(grams / 1000 * G * 0.22225, rel=1e-3)


@pytest.mark.parametrize("plane", SWING_PLANES)
@pytest.mark.parametrize("shape", ["real arm", "uneven bar"])
def test_motor_torque_agrees_two_separate_ways(arm: Arm, save_stl: Callable, shape: str, plane: str) -> None:
    """Weight times distance, against the reaction PyNite finds at the pivot."""
    if shape == "uneven bar":
        arm = load_arm(save_stl(flat_bar([(0, 0.05), (0.1, 0.04), (0.45, 0.012)], 0.006)), units="m")
    rng = np.random.default_rng(7)
    for _ in range(6):
        inputs = Inputs(load_mass=rng.uniform(0, 2), swing_plane=plane,
                        pivot_position=rng.uniform([-.01, 0, -.006], [.01, .3, .006]),
                        payload_position=rng.uniform([-.03, 0, -.03], [.03, .5, .03]))
        angle = rng.uniform(0, 90)
        beam = engine.solve_beam(arm, inputs)
        node = beam.model.nodes[beam.pivot_node]
        level, upright = (
            np.array([getattr(node, f"Rxn{part}")[case] for part in ("FX", "FY", "FZ", "MX", "MY", "MZ")], dtype=float)
            for case in ("level", "upright")
        )
        force, moment = np.split(np.cos(np.radians(angle)) * level + np.sin(np.radians(angle)) * upright, 2)
        arm_axes = COORDINATE_TRANSFORM.T
        force, moment = arm_axes @ force, arm_axes @ moment
        about_pivot = moment + np.cross(beam.pivot_place - inputs.pivot_position, force)
        in_room = arm_to_room(plane, angle) @ about_pivot
        assert in_room[2] == pytest.approx(motor_torque(arm, inputs, angle), rel=1e-4, abs=1e-6)
        total = (inputs.load_mass + arm["volume"] * inputs.material["density"]) * G
        # The pivot pushes straight up.
        assert arm_to_room(plane, angle) @ force == pytest.approx([0, total, 0], abs=1e-6 * max(total, 1))


def test_beam_model_matches_the_textbook(save_stl: Callable) -> None:
    length, b, h = 0.4, 0.010, 0.030
    bar = load_arm(save_stl(box(h, b, length)), units="m")
    inputs = Inputs(load_mass=2.0, material="Mild Steel")
    pose = analyse_pose(bar, inputs, 0)
    force, weight = 2.0 * G, inputs.material["density"] * b * h * G
    second = b * h**3 / 12
    sag = force * length**3 / (3 * 200e9 * second) + weight * length**4 / (8 * 200e9 * second)
    stress = (force * length + weight * length**2 / 2) * (h / 2) / second
    assert pose["tip_deflection"] == pytest.approx(sag, rel=1e-3)
    assert pose["max_stress"] == pytest.approx(stress, rel=1e-3)
    assert pose["safety_factor"] == pytest.approx(250e6 / stress, rel=1e-3)
    upright = analyse_pose(bar, inputs, 90)
    # An upright arm is only squashed.
    assert upright["max_stress"] == pytest.approx((force + weight * length) / (b * h), rel=1e-3)


@pytest.mark.parametrize("plane", SWING_PLANES)
def test_stress_in_a_lopsided_bar_matches_hand_sums(save_stl: Callable, plane: str) -> None:
    length = 0.4
    bar = load_arm(save_stl(angle_bar(0.0254, 0.0016, length)), units="m")
    inputs = Inputs(load_mass=0.5, swing_plane=plane, material="Mild Steel", payload_position=(0.004, length, -0.003))
    outline = bar["section"]
    for angle in (0, 35, 80):
        down = gravity_in_arm(plane, angle)
        own = bar["volume"] * inputs.material["density"]
        turning = (np.cross(inputs.payload_position - [bar["centre"][0], 0, bar["centre"][2]], 0.5 * G * down)
                   + np.cross([0, bar["centre"][1], 0], own * G * down))
        pull = abs((0.5 + own) * G * down[1])
        bent = np.abs(outline.stress_points[:, :2] @ [turning[2], -turning[0]])
        by_hand = (bent + pull * outline.stress_points[:, 2]).max()
        assert analyse_pose(bar, inputs, angle)["max_stress"] == pytest.approx(by_hand, rel=1e-3)


@pytest.mark.parametrize("angle, more", [(0, 1.0), (45, 1.6), (90, 1.0)])
def test_a_lopsided_bar_also_bends_sideways(save_stl: Callable, angle: float, more: float) -> None:
    """Rolled halfway, an L-shaped bar is loaded along its softest line and sags 1.6 times as much."""
    leg, t, length = 0.0254, 0.0016, 0.4
    bar = load_arm(save_stl(angle_bar(leg, t, length)), units="m")
    own = bar["volume"] * 7850 * G
    ixx, ixz = angle_bar_I(leg, t)
    soft = np.linalg.inv([[ixx, ixz], [ixz, ixx]])
    down = gravity_in_arm("X-Z", angle)[::2]
    sag = (0.5 * G / 3 + own / 8) * length**3 / 200e9 * (down @ soft @ down)
    assert down @ soft @ down == pytest.approx(more * soft[0, 0], rel=0.02)
    middle = (bar["centre"][0], length, bar["centre"][2])
    inputs = Inputs(load_mass=0.5, swing_plane="X-Z", material="Mild Steel", payload_position=middle)
    assert analyse_pose(bar, inputs, angle)["tip_deflection"] == pytest.approx(sag, rel=0.005)


def test_a_tapered_bar_matches_hand_sums(save_stl: Callable) -> None:
    """Each slice carries its own bending, so the thin tip doesn't count against the thick end."""
    length, wide, narrow, thick = 0.4, 0.040, 0.012, 0.006
    bar = load_arm(save_stl(flat_bar([(0, wide), (length, narrow)], thick)), units="m")
    y = np.linspace(0, length, 2001)
    width = wide + (narrow - wide) * y / length
    own = 1040 * G * thick * width
    bending = 0.5 * G * (length - y) + [np.trapezoid(own[i:] * (y[i:] - y[i]), y[i:]) for i in range(len(y))]
    stress = (bending * 6 / (thick * width**2)).max()
    sag = np.trapezoid(bending * (length - y) * 12 / (2e9 * thick * width**3), y)
    pose = analyse_pose(bar, Inputs(load_mass=0.5, material="ABS Plastic"), 0)
    assert pose["max_stress"] == pytest.approx(stress, rel=0.005)
    assert pose["tip_deflection"] == pytest.approx(sag, rel=0.01)


def test_rounded_ends_do_not_make_an_arm_look_weak(save_stl: Callable) -> None:
    length, wide, thick = 0.4, 0.0254, 0.0063
    round_end = [(wide / 2 * (1 - np.cos(a)), wide * np.sin(a)) for a in np.linspace(0.05, np.pi / 2, 12)]
    rounded = flat_bar([*round_end, *((length - y, w) for y, w in reversed(round_end))], thick)
    inputs = Inputs(load_mass=0.5, material="ABS Plastic", pivot_position=(0, wide / 2, 0),
                    payload_position=(0, length - wide / 2, 0))
    square, rounded = (
        analyse_pose(load_arm(save_stl(bar), units="m"), inputs, 0)
        for bar in (flat_bar([(0, wide), (length, wide)], thick), rounded)
    )
    assert rounded["max_stress"] == pytest.approx(square["max_stress"], rel=0.01)
    assert rounded["tip_deflection"] == pytest.approx(square["tip_deflection"], rel=0.02)


@pytest.mark.parametrize("length", [0.05, 0.4445, 2.0])
def test_a_payload_a_hair_from_an_end_or_the_pivot_still_runs(save_stl: Callable, length: float) -> None:
    """PyNite used to stop with "singular matrix", because it can't solve a very short piece of beam."""
    bar = load_arm(save_stl(box(0.02, 0.01, length)), units="m")
    own, strength, middle = bar["volume"] * 2680 * G, 0.01 * 0.02**2 / 6, length / 2
    for off in (-0.0006, -0.0005, -0.0001, -0.00005, -0.00001, 0, 0.00001, 0.00005, 0.0001, 0.0005, 0.0006):
        for pivot, payload, bending in (
            (0, length + off, G * (length + off) + own * length / 2),
            (middle, off, G * (middle - off) + own * length / 8),
            (middle, middle + off, G * abs(off) + own * length / 8),
        ):
            inputs = Inputs(payload_position=(0, payload, 0), pivot_position=(0, pivot, 0))
            stress = analyse_pose(bar, inputs, 0)["max_stress"]
            assert stress == pytest.approx(bending / strength, rel=0.003, abs=G * length / 1000 / strength), payload


def test_sag_counts_the_tilt_of_a_payload_away_from_the_metal(save_stl: Callable) -> None:
    """Textbook cantilever: past the tip the payload rides on the tip's tilt, and so it does beside the arm."""
    length, past, side = 0.4, 0.06, 0.05
    bar = load_arm(save_stl(box(0.02, 0.01, length)), units="m")
    EI, own = 70e9 * 0.01 * 0.02**3 / 12, bar["volume"] * 2680 * G
    beyond = analyse_pose(bar, Inputs(payload_position=(0, length + past, 0)), 0)["tip_deflection"]
    by_payload = G * ((length + past)**3 - past**3) / (3 * EI)
    by_own_weight = own * length**2 / EI * (length / 8 + past / 6)
    assert beyond == pytest.approx(by_payload + by_own_weight, rel=0.005)
    beside = analyse_pose(bar, Inputs(payload_position=(side, length, 0)), 90)["tip_deflection"]
    assert beside == pytest.approx(G * side**2 * length / EI, rel=0.05), "upright, only the side reach bends it"


def test_a_payload_far_past_the_tip_still_runs(arm: Arm) -> None:
    pose = analyse_pose(arm, Inputs(payload_position=(0, 100, 0)), 0)
    assert pose["motor_torque"] == pytest.approx(100 * G, rel=0.001)
    assert pose["max_stress"] > 100 * analyse_pose(arm, Inputs(), 0)["max_stress"]


def test_limit_angles_match_a_fine_search(arm: Arm) -> None:
    """The payload and the pivot can be anywhere, so weights also pull from behind the pivot."""
    rng, steps = np.random.default_rng(3), np.linspace(0, 90, 901)
    for plane in SWING_PLANES:
        for _ in range(12):
            inputs = Inputs(load_mass=rng.uniform(0, 2), swing_plane=plane,
                            pivot_position=rng.uniform([-.2, 0, -.2], [.2, .4, .2]),
                            payload_position=rng.uniform([-.2, -.1, -.2], [.2, .5, .2]))
            torque = rng.uniform(0.1, 3)
            over = np.array([abs(motor_torque(arm, inputs, a)) > torque for a in steps])
            found = steps[1:][over[1:] != over[:-1]]
            assert angles_needing(arm, inputs, torque) == pytest.approx(found, abs=0.11)


@pytest.mark.parametrize("ranges, words", [
    ([(0, 90)], "at every angle"), ([(0, 33.2)], "below 33°"), ([(71.6, 90)], "above 72°"),
    ([(12, 48)], "from 12° to 48°"), ([(0, 8), (81, 90)], "below 8° and above 81°"),
])
def test_angles_in_words(ranges: list[engine.Range], words: str) -> None:
    assert where(ranges, Inputs()) == words


def test_payload_sitting_on_the_pivot_is_allowed(arm: Arm) -> None:
    pose = analyse_pose(arm, Inputs(load_mass=5, payload_position=(0, 0, 0)), 0)
    assert pose["motor_torque"] == pytest.approx(0.0752 * G * 0.22225, rel=0.01)


@pytest.mark.parametrize("mass", [0, 1e-6, 500])
def test_extreme_loads_do_not_break_it(arm: Arm, mass: float) -> None:
    pose = analyse_pose(arm, Inputs(load_mass=mass), 0)
    assert np.isfinite(pose["motor_torque"]) and pose["safety_factor"] > 0


def test_unknown_choices_are_refused() -> None:
    with pytest.raises(ValueError):
        Inputs(material="Cheese")
    with pytest.raises(ValueError):
        Inputs(swing_plane="Q-Q")
