"""The saved report says the same as the window."""

from pathlib import Path
from typing import Any

import trimesh

from conftest import ARM_STL, channel
from reports.report_generator import write_report
from simulation.engine import (
    COLUMNS,
    LIMITATIONS,
    STATUS_RULES,
    Assessment,
    Inputs,
    assess,
    run_simulation,
)
from simulation.geometry import Arm, load_arm
from simulation.motor_specs import MOTORS


def report_for(arm: Arm, folder: Path, **choices: Any) -> tuple[Assessment, str]:
    inputs = Inputs(**choices)
    result = assess(arm, inputs, run_simulation(arm, inputs))
    write_report(folder / "report.md", arm, inputs, result)
    return result, (folder / "report.md").read_text(encoding="utf-8")


def table_in(text: str) -> list[list[str]]:
    lines = [line for line in text.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]


def test_every_row_equals_the_tables_own_text(arm: Arm, tmp_path: Path) -> None:
    """tests/test_gui.py compares the same rows with the table on screen."""
    for motor in (m for group in MOTORS.values() for m in group):
        result, text = report_for(arm, tmp_path, load_mass=0.25, motor=motor)
        headings, _, *rows = table_in(text)
        assert tuple(headings[:7]) == COLUMNS
        assert [tuple(row[:7]) for row in rows] == [row.text() for row in result.rows]
        assert result.motor.headline in text and result.motor.detail in text
        assert result.metal.headline in text and result.metal.detail in text
        assert motor.label in text and motor.source in text


def test_stress_and_sag_are_kept_for_every_angle(arm: Arm, tmp_path: Path) -> None:
    result, text = report_for(arm, tmp_path, load_mass=1.0)
    headings, _, *rows = table_in(text)
    assert headings[4] == "Maximum stress (MPa)" and headings[7:] == ["Sag at payload, mm"]
    assert [row[4] for row in rows] == [f"{r.stress / 1e6:.1f}" for r in result.rows]
    assert [row[7:] for row in rows] == [[f"{r.sag * 1000:.2f}"] for r in result.rows]


def test_inputs_and_rules_are_printed(arm: Arm, tmp_path: Path) -> None:
    _, text = report_for(arm, tmp_path, load_mass=0.25, swing_plane="Y-Z", pivot_position=(0.001, 0.02, 0),
                         payload_position=(0, 0.4, 0.003))
    for line in ("250 g", "2.45 N", "Y-Z plane (turns on X)", "1.00 / 20.00 / 0.00 mm", "0.00 / 400.00 / 3.00 mm",
                 "Aluminium 5052-H32 (VEX)", "444.5 × 25.4 × 14.0 mm", "Metal 1.57 mm thick", "Arm weight: 75 g",
                 "Slows above: 0.37 N·m", "0° is level and 90° is upright"):
        assert line in text, line
    for rule in (*(rule for _, rule in STATUS_RULES), *LIMITATIONS):
        assert rule in text
    for section in ("## 1. Input Information", "## 2. Simulation Results", "## 3. Motor Assessment",
                    "## 4. Results by Arm Angle", "## 5. Model Limitations"):
        assert section in text


def test_figures_say_where_they_come_from(arm: Arm, tmp_path: Path) -> None:
    """A figure read off a graph, or a typical one, mustn't look like a guaranteed one."""
    for motor in (m for group in MOTORS.values() for m in group):
        _, text = report_for(arm, tmp_path, motor=motor)
        origin = "printed by VEX" if motor.stall_torque in (2.1, 0.5) else "read off VEX's graph"
        assert f"{motor.stall_torque:.2f} N·m, {origin}" in text
    assert "yield strength 193 MPa, a typical figure. The guaranteed minimum is 159 MPa" in text
    _, other = report_for(arm, tmp_path, material="Mild Steel")
    assert "yield strength 250 MPa\n" in other


def test_rolling_is_explained(arm: Arm, tmp_path: Path) -> None:
    _, text = report_for(arm, tmp_path, swing_plane="X-Z")
    assert "The arm stays level" in text and "90° is upright" not in text


def test_only_the_file_name_is_shown(arm: Arm, tmp_path: Path) -> None:
    _, text = report_for(arm, tmp_path)
    assert ARM_STL.name in text and str(ARM_STL.parent) not in text


def test_rough_estimates_are_labelled(tmp_path: Path) -> None:
    whole = channel(0.0254, 0.01397, 0.00157, 0.4)
    trimesh.Trimesh(whole.vertices, whole.faces[:-1], process=False).export(tmp_path / "gaps.stl")
    _, text = report_for(load_arm(tmp_path / "gaps.stl", units="m"), tmp_path)
    assert "isn't one clean solid" in text and "rough estimates" in text


def test_numbers_show_in_engineering_units() -> None:
    from visualisation.units import gpa, grams, mm, mpa, newton_metres, newtons

    assert mpa(142_000_000) == "142 MPa" and mpa(3_327_936) == "3.3 MPa" and mpa(52_000) == "0.05 MPa"
    assert gpa(70e9) == "70 GPa" and gpa(71.7e9) == "71.7 GPa"
    assert mm(0.00042, 2) == "0.42 mm" and mm(0.4445) == "444.5 mm"
    assert newtons(1200) == "1,200 N" and newtons(2.4525) == "2.45 N"
    assert newton_metres(1.049) == "1.05 N·m"
    assert grams(0.25) == "250 g" and grams(1.5) == "1.50 kg"
