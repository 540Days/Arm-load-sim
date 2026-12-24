"""Loads, beam model, and what the results mean."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

try:
    from Pynite import FEModel3D
except ImportError:
    FEModel3D = None

from simulation.geometry import (
    COORDINATE_TRANSFORM,
    SLICE_SPACING,
    SWING_PLANES,
    Arm,
    arm_to_room,
    gravity_in_arm,
)
from simulation.materials import DEFAULT_MATERIAL, MATERIALS
from simulation.motor_specs import DEFAULT_MOTOR, Motor

Pose = dict[str, float]      # what analyse_pose returns
Range = tuple[float, float]  # from one arm angle to another, in degrees

COLUMNS = (
    "Arm position (°)", "Required motor torque (N·m)", "Motor capacity used (%)", "Estimated motor speed (RPM)",
    "Maximum stress (MPa)", "Structural safety factor", "Assessment",
)

# What the less obvious columns mean, for the table's tooltips and the report. One line per point.
COLUMN_NOTES = (
    ("Required motor torque (N·m)",
     "Torque the motor must give to hold the arm still at this position,\n"
     "from the payload and the arm's own weight."),
    ("Motor capacity used (%)",
     "Required motor torque as a percentage of the modelled motor stall torque.\n"
     "Below 100%: below the modelled stall limit.\n"
     "100%: reaches the modelled stall limit.\n"
     "Above 100%: exceeds the modelled stall limit.\n"
     "The motor already slows down well below 100%: see Estimated motor speed."),
    ("Estimated motor speed (RPM)",
     "Fastest speed while giving the required torque, from VEX's published motor curves.\n"
     "Rounded down to 5 rpm."),
    ("Maximum stress (MPa)", "The highest calculated stress anywhere in the arm at this position."),
    ("Structural safety factor",
     "Yield strength divided by the calculated maximum stress.\n"
     "Below 1.0: calculated stress exceeds the material's yield strength.\n"
     "1.0: reaches the yield threshold.\n"
     "Above 1.0: below the calculated yield threshold.\n"
     "Shown as ≥100 when it is 100 or more."),
)

# What each result is called on screen and in the report.
ASSESSMENT = {"Pass": "OK", "Warning": "SLOW", "Stall": "STALL", "Limit": "LIMIT", "Fail": "FAIL"}

STATUS_RULES = (
    ("OK", "Within the modelled limits: the motor is at or below VEX's slow-down point and the stress "
           "is below the material's yield strength."),
    ("SLOW", "The motor still holds, but it is past its slow-down point and turns slower."),
    ("STALL", "Required motor torque reaches or exceeds its modelled capacity (the stall torque)."),
    ("LIMIT", "The exact position where the required torque reaches the motor's stall torque."),
    ("FAIL", "Calculated stress reaches or exceeds the material's yield strength."),
)

LIMITATIONS = (
    "This is a simple beam model, not a full 3D stress analysis, and it hasn't been checked against a real arm.",
    "Twisting, bolts, buckling, sudden knocks and motors overheating aren't included.",
)


# -------------------- Settings --------------------

class Inputs:
    GRAVITY = 9.81
    LOAD_MASS = 1.0

    # Extra gears between the motor and the arm. It multiplies the motor's
    # torque and divides its speed, once. The cartridge doesn't belong here.
    GEAR_RATIO = 1.0

    START_ANGLE_DEG = 0
    END_ANGLE_DEG = 90
    ANGLE_STEP_DEG = 2
    TABLE_STEP_DEG = 10

    def __init__(
        self,
        stl_path: str | Path | None = None,
        load_mass: float | None = None,
        pivot_position: ArrayLike = (0, 0, 0),
        payload_position: ArrayLike | None = None,
        material: str = DEFAULT_MATERIAL,
        motor: Motor = DEFAULT_MOTOR,
        swing_plane: str = "X-Y",
        gear_ratio: float | None = None,
    ) -> None:
        self.stl_path = stl_path

        self.load_mass = (
            self.LOAD_MASS if load_mass is None else load_mass
        )

        # Coordinates are stored in metres
        self.pivot_position = np.array(pivot_position, dtype=float)

        self.payload_position = (
            None if payload_position is None
            else np.array(payload_position, dtype=float)
        )

        if material not in MATERIALS:
            raise ValueError(f"Unknown material: {material}")
        if swing_plane not in SWING_PLANES:
            raise ValueError(f"Unknown swing plane: {swing_plane}")

        self.material_name = material
        self.material = MATERIALS[material].copy()
        self.motor = motor
        self.swing_plane = swing_plane
        self.gear_ratio = self.GEAR_RATIO if gear_ratio is None else gear_ratio

    def payload_on(self, arm: Arm) -> np.ndarray:
        """Payload position, or the end of the arm if none was given."""
        if self.payload_position is None:
            return np.array([0.0, arm["arm_length"], 0.0])
        return self.payload_position


GRAVITY = Inputs.GRAVITY


# -------------------- Loads --------------------

def payload_force(inputs: Inputs, angle_deg: float) -> np.ndarray:
    """The payload's weight as a force in arm axes: F = mg, along gravity.

    The beam model and the arrow in the 3D view both use this.
    """
    return inputs.load_mass * GRAVITY * gravity_in_arm(inputs.swing_plane, angle_deg)


def weights_on(arm: Arm, inputs: Inputs) -> list[tuple[float, np.ndarray]]:
    """Every weight on the arm, in newtons, and where it acts."""
    own = arm["volume"] * inputs.material["density"] * GRAVITY
    return [
        (inputs.load_mass * GRAVITY, inputs.payload_on(arm)),
        (own, arm["centre"]),
    ]


def motor_torque(arm: Arm, inputs: Inputs, angle_deg: float) -> float:
    """Torque that holds the arm still, in N.m.

    Each weight counts times its level distance from the pivot line. It is
    negative if the weight sits on the other side of the pivot.
    """
    to_room = arm_to_room(inputs.swing_plane, angle_deg)
    return float(sum(
        weight * (to_room @ (place - inputs.pivot_position))[0]
        for weight, place in weights_on(arm, inputs)
    ))


def angles_needing(arm: Arm, inputs: Inputs, torque: float) -> list[float]:
    """Exact angles, from level to upright, where the arm needs this torque."""
    level, upright = (motor_torque(arm, inputs, a) for a in (0, 90))
    peak = math.hypot(level, upright)
    if not 0 < torque <= peak:
        return []
    lean = math.degrees(math.atan2(upright, level))
    swing = math.degrees(math.acos(torque / peak))
    found = {
        round((lean + turn + side * swing) % 360, 9)
        for turn in (0, 180) for side in (-1, 1)
    }
    return sorted(a for a in found if inputs.START_ANGLE_DEG < a < inputs.END_ANGLE_DEG)


# -------------------- Beam model --------------------

# The two positions PyNite solves. Every load follows gravity, and gravity at any
# arm angle is cos(angle) of the first plus sin(angle) of the second. So is every result.
SOLVED_AT = {"level": 0, "upright": 90}

PIECES = 20   # or a few more. The arm's shape can change along it, so each has its own stiffness


class Beam(NamedTuple):
    """The solved beam. Results come in pairs, in the order of SOLVED_AT."""

    model: FEModel3D
    pivot_node: str
    pivot_place: np.ndarray
    bending: np.ndarray    # N.m along X, N.m along Z and pull in N: one row per slice of the arm
    moved: np.ndarray      # m, how far the payload moves, in beam axes


def solve_beam(arm: Arm, inputs: Inputs) -> Beam:
    """Solve the arm with PyNite, once level and once upright.

    The beam runs along the arm through its centre of mass and is held at the
    pivot. The arm stays still and gravity turns around it. Only the arm's own
    metal bends: a pivot or payload that sits off it is joined to it rigidly.
    """
    if FEModel3D is None:
        raise RuntimeError("PyNiteFEA is not installed.")

    section, material, length = arm["section"], inputs.material, arm["arm_length"]
    (_, payload), (own, centre) = weights_on(arm, inputs)

    # The beam needs a point at the pivot, the payload and both ends, with the gaps between them
    # divided evenly. PyNite can't solve very short pieces, least of all far from the pivot, so
    # a point that is almost at one before it in the list is left out.
    pivot_y, payload_y = np.clip([inputs.pivot_position[1], payload[1]], 0, length)
    marks = [pivot_y]
    for y in (payload_y, 0, length):
        shortest = max(abs(y - pivot_y) / 200, length / 1000)
        if all(abs(y - mark) > shortest for mark in marks):
            marks.append(y)
    stations = np.unique(np.concatenate([
        np.linspace(a, b, math.ceil(PIECES * (b - a) / length) + 1) for a, b in pairwise(sorted(marks))
    ]))

    def node_at(y: float) -> tuple[str, np.ndarray]:
        nearest = int(np.abs(stations - y).argmin())
        return f"n{nearest}", np.array([centre[0], stations[nearest], centre[2]])

    model = FEModel3D()
    model.add_material("metal", material["E"], material["G"], material["nu"],
                       material["density"], material["yield"])
    for i, y in enumerate(stations):
        model.add_node(f"n{i}", float(y), 0, 0)
    pieces = list(pairwise(stations))
    for i, (a, b) in enumerate(pieces):
        *stiffness, lean = section.average(a, b)
        model.add_section(f"s{i}", *stiffness)
        # The beam's Y axis points against the arm's X axis, so the lean turns the other way.
        model.add_member(f"m{i}", f"n{i}", f"n{i + 1}", "metal", f"s{i}", rotation=-lean)

    pivot_node, pivot_place = node_at(pivot_y)
    payload_node, payload_place = node_at(payload_y)
    reach = COORDINATE_TRANSFORM @ (payload - payload_place)
    model.def_support(pivot_node, True, True, True, True, True, True)

    # The arm's own weight, spread so its total and balance point are exact.
    base, covered = stations[0], np.ptp(stations)
    slope = own * (12 * (centre[1] - base) / covered - 6) / covered**2
    start = own / covered - slope * covered / 2
    for case, angle in SOLVED_AT.items():
        model.add_load_combo(case, {case: 1.0})
        down = COORDINATE_TRANSFORM @ gravity_in_arm(inputs.swing_plane, angle)
        for i, piece in enumerate(pieces):
            at_a, at_b = (start + slope * (y - base) for y in piece)
            for axis, share in zip(("FX", "FY", "FZ"), down):
                model.add_member_dist_load(f"m{i}", axis, share * at_a, share * at_b, case=case)
        # A payload that sits off the beam's line also turns it.
        force = COORDINATE_TRANSFORM @ payload_force(inputs, angle)
        for axis, value in zip(("FX", "FY", "FZ", "MX", "MY", "MZ"), (*force, *np.cross(reach, force))):
            model.add_node_load(payload_node, axis, float(value), case=case)

    model.analyze()

    # What the metal carries at both ends of each piece: bending along X, along Z, and pull.
    forces = [[model.members[f"m{i}"].F(case) for i in range(len(pieces))] for case in SOLVED_AT]
    forces = np.array(forces, dtype=float).reshape(len(SOLVED_AT), len(pieces), 2, 6)
    at_ends = forces[..., [5, 4, 0]] * [[-1, -1, 1], [1, 1, -1]]

    # Bending at each slice of the arm, on a straight line between the ends of a piece. It is read
    # one slice nearer the pivot, where bending is larger, so it never comes out low. But not past
    # the pivot, where it jumps. Beyond the last point there is nothing left to carry.
    places = section.places
    from_pivot = places - pivot_y
    nearer = pivot_y + np.sign(from_pivot) * np.maximum(np.abs(from_pivot) - SLICE_SPACING, 1e-9)
    piece = np.clip(stations.searchsorted(nearer) - 1, 0, len(pieces) - 1)
    share = np.clip((nearer - stations[piece]) / np.diff(stations)[piece], 0, 1)[:, None]
    loaded = ((places > stations[0]) & (places < stations[-1]))[:, None]
    bending = (at_ends[:, piece, 0] * (1 - share) + at_ends[:, piece, 1] * share) * loaded

    # The payload moves with its point on the beam. If it sits away from that point, the point's
    # tilt moves it further. Twisting is left out.
    node = model.nodes[payload_node]
    shift = np.array([[node.DX[case], node.DY[case], node.DZ[case]] for case in SOLVED_AT], dtype=float)
    tilt = np.array([[0, node.RY[case], node.RZ[case]] for case in SOLVED_AT], dtype=float)
    return Beam(model, pivot_node, pivot_place, bending, shift + np.cross(tilt, reach))


def analyse_pose(arm: Arm, inputs: Inputs, angle_deg: float, beam: Beam | None = None) -> Pose:
    """Return torque, stress, safety factor and sag at one arm angle."""
    if beam is None:
        beam = solve_beam(arm, inputs)
    angle, section = math.radians(angle_deg), arm["section"]
    mix = np.array([math.cos(angle), math.sin(angle)])

    # Every slice is checked with the bending at that slice.
    along_x, along_z, pull = np.tensordot(mix, beam.bending, axes=1)[section.point_slice].T
    points = section.stress_points
    bent = np.abs(points[:, 0] * along_x + points[:, 1] * along_z)
    stress = float((bent + points[:, 2] * np.abs(pull)).max())

    down = COORDINATE_TRANSFORM @ gravity_in_arm(inputs.swing_plane, angle_deg)
    return {
        "angle_deg": float(angle_deg),
        "motor_torque": abs(motor_torque(arm, inputs, angle_deg)),
        "max_stress": stress,
        "safety_factor": inputs.material["yield"] / stress if stress > 1 else math.inf,
        "tip_deflection": abs(float(mix @ beam.moved @ down)),
    }


def run_simulation(arm: Arm, inputs: Inputs, beam: Beam | None = None) -> list[Pose]:
    """Work out every 2 degrees from level to upright.

    A solved beam can be supplied so callers that also need the beam model do
    not have to solve it twice.
    """
    if beam is None:
        beam = solve_beam(arm, inputs)
    steps = round((inputs.END_ANGLE_DEG - inputs.START_ANGLE_DEG) / inputs.ANGLE_STEP_DEG)
    return [
        analyse_pose(arm, inputs, inputs.START_ANGLE_DEG + i * inputs.ANGLE_STEP_DEG, beam)
        for i in range(steps + 1)
    ]


# -------------------- What the results mean --------------------

@dataclass(frozen=True)
class Row:
    """One line of the results table and of the report."""

    angle: float
    torque: float          # N.m
    load: float            # share of the motor's limit
    speed: float           # rpm
    stress: float          # Pa
    safety_factor: float
    sag: float             # m
    motor: str             # Pass, Warning, Stall or Limit
    metal: str             # Pass or Fail

    @property
    def is_limit(self) -> bool:
        return self.motor == "Limit"

    @property
    def result(self) -> str:
        if self.metal == "Pass":
            return self.motor
        return "Fail" if self.motor == "Pass" else f"{self.motor} + Fail"

    def text(self) -> tuple[str, ...]:
        """The row as the table and the report show it, in the order of COLUMNS."""
        # Rounded down to 5 rpm, so a slowed motor never reads as full speed.
        speed = "" if self.is_limit else "stopped" if self.speed == 0 else f"{self.speed // 5 * 5:.0f}"
        percent = 100 * self.load
        digits = 0 if self.is_limit else digits_beside(percent, 100, 0)
        return (
            angle_text(self.angle), f"{self.torque:.2f}", f"{percent:.{digits}f}%", speed,
            f"{self.stress / 1e6:.1f}", safety_text(self.safety_factor), self.assessment,
        )

    @property
    def assessment(self) -> str:
        """The result as the table and the report name it, such as OK or STALL + FAIL."""
        return " + ".join(ASSESSMENT[part] for part in self.result.split(" + "))


@dataclass(frozen=True)
class Verdict:
    status: str            # Pass, Warning, Stall or Fail
    headline: str
    detail: str
    limiting: bool = False

    @property
    def role(self) -> str:
        """What to call the part, motor or metal, that is nearest its limit."""
        if not self.limiting:
            return ""
        return "closest to its limit" if self.status == "Pass" else "limits this setup"


@dataclass(frozen=True)
class Assessment:
    rows: list[Row]        # the table: every 10 degrees plus the limit
    steps: list[Row]       # every solved angle, for the chart and the slider
    motor: Verdict
    metal: Verdict
    motor_limit: float     # N.m
    slow_down: float       # N.m
    stall_ranges: list[Range]   # where the motor stalls

    def step_at(self, angle: float) -> Row:
        """The solved result closest to this angle."""
        return min(self.steps, key=lambda row: abs(row.angle - angle))

    def row_for(self, angle: float) -> int:
        """Which table row to light up: the closest one with the same result."""
        now = self.step_at(angle)
        same = [i for i, row in enumerate(self.rows) if row.result == now.result]
        return min(same or range(len(self.rows)), key=lambda i: abs(self.rows[i].angle - angle))


def angle_text(angle: float) -> str:
    """Whole degrees, with one decimal if that would look like another row of the table."""
    looks_like_a_row = angle != round(angle) and round(angle) % Inputs.TABLE_STEP_DEG == 0
    return f"{angle:.1f}°" if looks_like_a_row else f"{angle:.0f}°"


def digits_beside(value: float, limit: float, usual: int) -> int:
    """How many decimals to show: more than usual if rounding would make a value look equal to its limit."""
    more = (digits for digits in range(usual, usual + 4) if round(value, digits) != round(limit, digits))
    return next(more, usual)


def safety_text(factor: float) -> str:
    if factor >= 100:
        return "≥100"
    return f"{factor:.0f}" if factor >= 10 else f"{factor:.{digits_beside(factor, 1, 1)}f}"


def where(ranges: list[Range], inputs: Inputs) -> str:
    """Say in words which angles a list of (from, to) ranges covers."""
    first, last = inputs.START_ANGLE_DEG, inputs.END_ANGLE_DEG
    if ranges == [(first, last)]:
        return "at every angle"
    parts = [
        f"below {angle_text(b)}" if a == first else f"above {angle_text(a)}" if b == last
        else f"from {angle_text(a)} to {angle_text(b)}"
        for a, b in ranges
    ]
    return " and ".join(parts)


def _ranges(crossings: list[float], holds: Callable[[float], bool], inputs: Inputs) -> list[Range]:
    """Join up the stretches between crossings where holds(angle) is true."""
    edges = [inputs.START_ANGLE_DEG, *crossings, inputs.END_ANGLE_DEG]
    found = []
    for a, b in zip(edges, edges[1:]):
        if holds((a + b) / 2):
            if found and found[-1][1] == a:
                a = found.pop()[0]
            found.append((a, b))
    return found


def _yield_crossings(poses: list[Pose], pose_at: Callable[[float], Pose]) -> list[float]:
    """Angles where the metal starts or stops passing its yield point."""
    fails = [p["safety_factor"] <= 1 for p in poses]
    crossings = []
    for i in range(len(poses) - 1):
        if fails[i] != fails[i + 1]:
            low, high = poses[i]["angle_deg"], poses[i + 1]["angle_deg"]
            while high - low > 0.05:
                middle = (low + high) / 2
                if (pose_at(middle)["safety_factor"] <= 1) == fails[i]:
                    low = middle
                else:
                    high = middle
            crossings.append((low + high) / 2)
    return crossings


def assess(arm: Arm, inputs: Inputs, poses: list[Pose]) -> Assessment:
    """Compare solved poses with the motor and the metal.

    Changing only the motor doesn't need a new run: call this again with the
    same poses.
    """
    motor, gears = inputs.motor, inputs.gear_ratio
    limit = motor.stall_torque * gears
    slow_down = limit * motor.full_speed_load
    beam = solve_beam(arm, inputs)

    def pose_at(angle: float) -> Pose:
        return analyse_pose(arm, inputs, angle, beam)

    def judge(pose: Pose, at_limit: bool = False) -> Row:
        torque = pose["motor_torque"]
        load = torque / limit
        status = (
            "Limit" if at_limit else "Stall" if load >= 1
            else "Warning" if torque > slow_down else "Pass"
        )
        return Row(
            pose["angle_deg"], torque, load, motor.speed(torque / gears) / gears,
            pose["max_stress"], pose["safety_factor"], pose["tip_deflection"],
            status, "Fail" if pose["safety_factor"] <= 1 else "Pass",
        )

    steps = [judge(p) for p in poses]
    rows = [row for row in steps if row.angle % inputs.TABLE_STEP_DEG == 0]
    limits = angles_needing(arm, inputs, limit)
    rows += [judge(pose_at(a), at_limit=True) for a in limits]
    rows.sort(key=lambda row: row.angle)

    def needs(angle: float) -> float:
        return abs(motor_torque(arm, inputs, angle))

    def yields(angle: float) -> bool:
        return pose_at(angle)["safety_factor"] <= 1

    stalls = _ranges(limits, lambda a: needs(a) >= limit, inputs)
    slows = _ranges(angles_needing(arm, inputs, slow_down), lambda a: needs(a) > slow_down, inputs)
    most_torque = max(p["motor_torque"] for p in poses)
    if stalls:
        status, headline = "Stall", f"Stalls {where(stalls, inputs)}"
    elif slows:
        status, headline = "Warning", f"Holds, but slows {where(slows, inputs)}"
    else:
        status, headline = "Pass", "Holds at every angle"
    digits = digits_beside(most_torque, limit, 2)
    motor_verdict = (status, headline, f"Needs {most_torque:.{digits}f}, gives {limit:.{digits}f} N·m")

    crossings = _yield_crossings(poses, pose_at)
    least_safe = min(p["safety_factor"] for p in poses)
    fails = _ranges(crossings, yields, inputs) if least_safe <= 1 else []
    metal_verdict = (
        ("Fail", f"Fails {where(fails, inputs)}") if fails else ("Pass", "Safe at every angle")
    ) + (f"Lowest safety factor {safety_text(least_safe)}",)

    motor_is_closest = most_torque / limit >= 1 / least_safe
    return Assessment(
        rows=rows,
        steps=steps,
        motor=Verdict(*motor_verdict, limiting=motor_is_closest),
        metal=Verdict(*metal_verdict, limiting=not motor_is_closest),
        motor_limit=limit,
        slow_down=slow_down,
        stall_ranges=stalls,
    )
