"""Write the results to a Markdown report.

The rows come from the same place as the table on screen, so they can't differ.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from simulation.engine import (
    COLUMN_NOTES,
    COLUMNS,
    GRAVITY,
    LIMITATIONS,
    STATUS_RULES,
    Assessment,
    Inputs,
    Verdict,
    safety_text,
)
from simulation.geometry import Arm, describe_arm, plane_label

EXTRA_COLUMNS = ("Sag at payload, mm",)


def _bullets(lines: Iterable[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def _place(position: np.ndarray) -> str:
    return " / ".join(f"{value * 1000:.2f}" for value in position) + " mm"


def _verdict(name: str, verdict: Verdict) -> str:
    title = f"{name}, {verdict.role}" if verdict.role else name
    return f"**{title}: {verdict.headline}.** {verdict.detail}."


def write_report(path: str | Path, arm: Arm, inputs: Inputs, assessment: Assessment) -> None:
    """Save a report of one run. assessment comes from simulation.engine.assess."""
    motor, steps = inputs.motor, assessment.steps
    grams = inputs.load_mass * 1000
    metal = inputs.material
    strength = f"{metal['yield'] / 1e6:.0f} MPa"
    if "yield_note" in metal:
        strength += f", {metal['yield_note']}"
    if inputs.swing_plane == "X-Z":
        angles = "The arm stays level and rolls around its own length, from 0° to 90°."
    else:
        angles = "0° is level and 90° is upright."

    table = [
        "| " + " | ".join((*COLUMNS, *EXTRA_COLUMNS)) + " |",
        "|---:|---:|---:|---:|---:|---:|:---|---:|",
        *(
            "| " + " | ".join((*row.text(), f"{row.sag * 1000:.2f}")) + " |"
            for row in assessment.rows
        ),
    ]

    report = f"""# Robotic Arm Simulation Report

{_verdict("Motor", assessment.motor)}

{_verdict("Metal", assessment.metal)}

## 1. Input Information

{_bullets([
    f"Motor: {motor.label}",
    f"STL file: {arm['stl_path'].name}",
    *(f"Arm: {line}" for line in describe_arm(arm)),
    f"Material: {inputs.material_name}, yield strength {strength}",
    f"Arm weight: {arm['volume'] * metal['density'] * 1000:.0f} g",
    f"Payload: {grams:.0f} g, which pulls down with {inputs.load_mass * GRAVITY:.2f} N",
    f"Arm swings in: {plane_label(inputs.swing_plane)}",
    f"Pivot X / Y / Z: {_place(inputs.pivot_position)}",
    f"Payload X / Y / Z: {_place(inputs.payload_on(arm))}",
])}

## 2. Simulation Results

{_bullets([
    f"Most torque needed: {max(s.torque for s in steps):.2f} N·m",
    f"Highest stress: {max(s.stress for s in steps) / 1e6:.1f} MPa",
    f"Lowest safety factor: {safety_text(min(s.safety_factor for s in steps))}",
    f"Most sag at the payload: {max(s.sag for s in steps) * 1000:.2f} mm",
])}

## 3. Motor Assessment

{_bullets([
    f"Motor limit (stall torque): {assessment.motor_limit:.2f} N·m, "
    + ("read off VEX's graph" if motor.torque_from_graph else "printed by VEX"),
    f"Slows above: {assessment.slow_down:.2f} N·m, read off VEX's graph",
    f"Top speed: {motor.top_speed / inputs.gear_ratio:.0f} rpm",
    f"Extra gearing after the motor: {inputs.gear_ratio:g} to 1",
    f"Figures from: {motor.source}",
])}

The cartridge's ratio is already inside these figures, so it isn't applied again.

## 4. Results by Arm Angle

{angles}

{chr(10).join(table)}

What the columns mean:

{_bullets(f"**{name}:** {note.replace(chr(10), ' ')}" for name, note in COLUMN_NOTES)}

What each result means:

{_bullets(f"**{name}:** {rule}" for name, rule in STATUS_RULES)}

## 5. Model Limitations

{_bullets(LIMITATIONS)}
"""

    Path(path).write_text(report, encoding="utf-8")
