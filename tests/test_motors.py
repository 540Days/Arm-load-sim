"""VEX motor figures, and what Pass, Warning, Stall and Fail mean."""

import math
import re
from functools import lru_cache
from typing import Any

import pytest

from conftest import ARM_STL
from simulation.engine import COLUMNS, Assessment, Inputs, Pose, Row, assess, run_simulation, safety_text
from simulation.geometry import Arm, load_arm
from simulation.motor_specs import DEFAULT_MOTOR, MOTORS, Motor

ALL = [m for group in MOTORS.values() for m in group]
BY_NAME = {f"{m.name} {m.top_speed:.0f}": m for m in ALL}


@lru_cache
def solved(**choices: Any) -> list[Pose]:
    """The motor doesn't change the beam sums, so each load is solved once."""
    return run_simulation(load_arm(ARM_STL), Inputs(**choices))


def judged(arm: Arm, motor: Motor = DEFAULT_MOTOR, gear_ratio: float = 1.0, **choices: Any) -> Assessment:
    return assess(arm, Inputs(motor=motor, gear_ratio=gear_ratio, **choices), solved(**choices))


def test_figures_are_vex_figures() -> None:
    figures = {
        "11 W 100": (2.1, "36:1"), "11 W 200": (1.05, "18:1"), "11 W 600": (0.35, "6:1"), "5.5 W 200": (0.5, None),
    }
    assert {k: (BY_NAME[k].stall_torque, BY_NAME[k].ratio) for k in figures} == figures
    assert DEFAULT_MOTOR is BY_NAME["11 W 200"]


def test_each_cartridge_trades_torque_for_speed_once() -> None:
    """Torque times speed is the same for all three: the ratio is already inside VEX's torque."""
    assert {round(m.stall_torque * m.top_speed) for m in MOTORS["11 W"]} == {210}


@pytest.mark.parametrize("motor", ALL, ids=list(BY_NAME))
def test_speed_curve(motor: Motor) -> None:
    assert motor.speed(0) == motor.speed(motor.full_speed_load * motor.stall_torque) == motor.top_speed
    assert motor.speed(0.999999 * motor.stall_torque) == pytest.approx(motor.stall_speed * motor.top_speed, rel=1e-4)
    assert motor.speed(motor.stall_torque) == 0


@pytest.mark.parametrize("grams, name, angle", [
    (250, "11 W 200", 33), (250, "11 W 600", 74), (250, "5.5 W 200", 67),
    (1000, "11 W 100", 62), (1000, "11 W 200", 77), (1000, "11 W 600", 86), (1000, "5.5 W 200", 84),
])
def test_stall_angle(arm: Arm, grams: int, name: str, angle: int) -> None:
    result = judged(arm, load_mass=grams / 1000, motor=BY_NAME[name])
    assert result.motor.headline == f"Stalls below {angle}°"
    limit = [r for r in result.rows if r.is_limit]
    assert len(limit) == 1 and limit[0].angle == pytest.approx(angle, abs=0.6)
    assert limit[0].torque == pytest.approx(result.motor_limit, rel=1e-6)


def test_strongest_cartridge_never_stalls_at_250_g(arm: Arm) -> None:
    result = judged(arm, load_mass=0.25, motor=BY_NAME["11 W 100"])
    assert not any(r.is_limit for r in result.rows)
    assert result.motor.status == "Warning" and "slows below" in result.motor.headline


def test_changing_cartridge_changes_torque_and_speed(arm: Arm) -> None:
    slow, fast = (judged(arm, load_mass=0.04, motor=BY_NAME[n]).rows[0] for n in ("11 W 100", "11 W 600"))
    assert slow.torque == fast.torque
    assert fast.load == pytest.approx(slow.load * 6)
    assert slow.speed == 100 and 0 < fast.speed < 600


def test_extra_gearing_counts_exactly_once(arm: Arm) -> None:
    plain, geared = (judged(arm, load_mass=0.25, gear_ratio=r) for r in (1.0, 3.0))
    assert geared.motor_limit == pytest.approx(3 * plain.motor_limit)
    assert geared.rows[-1].speed == pytest.approx(plain.rows[-1].speed / 3)
    assert geared.rows[0].torque == plain.rows[0].torque


def test_pass_warning_stall_boundaries(arm: Arm) -> None:
    level = judged(arm, load_mass=0.25).rows[0].torque

    def status(share: float) -> str:
        motor = Motor("test", None, 200, level / share, 0.35, 0.58, "")
        return judged(arm, load_mass=0.25, motor=motor).rows[0].result

    assert [status(s) for s in (0.34999, 0.35001, 0.99999, 1.00001)] == ["Pass", "Warning", "Warning", "Stall"]


def test_metal_failure_does_not_hide_a_stall(arm: Arm) -> None:
    result = judged(arm, load_mass=30, material="ABS Plastic")
    assert result.rows[0].result == "Stall + Fail"
    assert result.motor.status == "Stall" and result.metal.status == "Fail"
    assert result.metal.headline.startswith("Fails below")


def test_table_rows_are_every_ten_degrees_plus_the_limit(arm: Arm) -> None:
    result = judged(arm, load_mass=0.25)
    assert [round(r.angle) for r in result.rows] == [0, 10, 20, 30, 33, 40, 50, 60, 70, 80, 90]
    assert [r.result for r in result.rows] == ["Stall"] * 4 + ["Limit"] + ["Warning"] * 4 + ["Pass"] * 2


def test_the_limiting_part_is_named(arm: Arm) -> None:
    assert judged(arm, load_mass=0.25).motor.limiting
    flat = judged(arm, load_mass=1.0, swing_plane="X-Z")
    assert flat.metal.limiting and not flat.motor.limiting


def test_text_for_the_table_and_report(arm: Arm) -> None:
    rows = {round(r.angle): r.text() for r in judged(arm, load_mass=0.25).rows}
    assert rows[0] == ("0°", "1.25", "119%", "stopped", "3.4", "57", "STALL")
    assert rows[33] == ("33°", "1.05", "100%", "", "2.9", "67", "LIMIT")
    assert rows[40] == ("40°", "0.96", "91%", "125", "2.7", "73", "SLOW")
    assert rows[90] == ("90°", "0.00", "0%", "200", "0.1", "≥100", "OK")


def test_rounding_never_hides_which_side_of_a_limit_a_number_is_on(arm: Arm) -> None:
    level = judged(arm, load_mass=0.25).rows[0].torque
    for share, load in ((0.9, "90%"), (0.998, "99.8%"), (0.9996, "99.96%"), (1.0004, "100.04%"), (1.1, "110%")):
        result = judged(arm, load_mass=0.25, motor=Motor("test", None, 200, level / share, 0.35, 0.58, ""))
        assert result.rows[0].text()[2] == load
        needs, gives = (float(number) for number in re.findall(r"[\d.]+\d", result.motor.detail))
        assert (needs > gives) == (share > 1) and needs != gives
    factors = {0.9: "0.9", 0.96: "0.96", 0.996: "0.996", 1.0: "1.0", 1.004: "1.004", 1.04: "1.04", 1.1: "1.1"}
    assert {factor: safety_text(factor) for factor in factors} == factors


def test_rows_never_look_the_same_and_a_warning_never_shows_full_speed(arm: Arm) -> None:
    for motor in ALL:
        for load in (0.05, 0.25, 1.0, 30.0):
            result = judged(arm, motor, load_mass=load)
            angles = [row.text()[0] for row in result.rows]
            assert len(set(angles)) == len(angles), (motor.label, load)
            for row in result.rows:
                assert row.motor != "Warning" or float(row.text()[3]) < motor.top_speed
    assert judged(arm, load_mass=30.0).motor.headline == "Stalls below 89.5°"


def test_large_safety_factors_show_as_at_least_100() -> None:
    assert [safety_text(f) for f in (99.4, 100, 100.0001, 5000, math.inf)] == ["99", "≥100", "≥100", "≥100", "≥100"]


def test_table_numbers_are_the_same_sums_as_before(arm: Arm) -> None:
    """Stall torque used is torque over stall torque; the yield safety factor is yield over peak stress."""
    inputs = Inputs(load_mass=0.25)
    result = judged(arm, load_mass=0.25)
    for row in result.steps:
        assert row.load == pytest.approx(row.torque / (DEFAULT_MOTOR.stall_torque * inputs.gear_ratio))
        assert row.safety_factor == pytest.approx(inputs.material["yield"] / row.stress)
        assert row.text()[4] == f"{row.stress / 1e6:.1f}"


def test_peak_stress_is_shown_in_mpa() -> None:
    row = Row(10, 0.5, 0.4, 200, 12_345_678, 15.6, 0.001, "Pass", "Pass")
    assert row.text()[4] == "12.3"
    assert dict(zip(COLUMNS, row.text()))["Maximum stress (MPa)"] == "12.3"


# -------------------- How results are named and summed up --------------------

from gui.results_table import summary_text  # noqa: E402
from simulation.engine import ASSESSMENT, STATUS_RULES, Verdict  # noqa: E402


def test_each_result_has_one_name_and_both_problems_show() -> None:
    names = {"Pass": "OK", "Warning": "SLOW", "Stall": "STALL", "Limit": "LIMIT", "Fail": "FAIL"}
    assert ASSESSMENT == names and [name for name, _ in STATUS_RULES] == list(names.values())
    for motor, metal, shown in (
        ("Pass", "Pass", "OK"), ("Warning", "Pass", "SLOW"), ("Stall", "Fail", "STALL + FAIL"),
        ("Pass", "Fail", "FAIL"), ("Limit", "Fail", "LIMIT + FAIL"),
    ):
        row = Row(0, 1, 0.5, 100, 1e6, 2, 0, motor, metal)
        assert row.text()[-1] == row.assessment == shown


@pytest.mark.parametrize("load, says", [
    (0.05, ("remains structurally within", ", but the motor slows down below 16°, though it still holds the arm")),
    (0.25, ("remains structurally within", ", but the motor exceeds its torque capacity below 33°")),
])
def test_the_summary_comes_from_the_results(arm: Arm, load: float, says: tuple[str, ...]) -> None:
    text = summary_text(judged(arm, load_mass=load))
    assert all(part in text for part in says), text


def test_the_summary_names_a_metal_failure() -> None:
    def summary(motor: Verdict, metal: Verdict) -> str:
        return summary_text(type("A", (), {"motor": motor, "metal": metal})())

    fails = Verdict("Fail", "Fails below 20°", "Lowest safety factor 0.6")
    holds = Verdict("Pass", "Holds at every angle", "Needs 0.1, gives 1.05 N·m")
    stalls = Verdict("Stall", "Stalls at every angle", "Needs 3, gives 1.05 N·m")
    assert summary(holds, fails) == ("The calculated stress exceeds the material's yield strength below 20° "
                                     "(lowest safety factor 0.6), but the motor holds it at every position at full speed.")
    assert summary(stalls, fails).endswith(", and the motor exceeds its torque capacity at every angle.")
