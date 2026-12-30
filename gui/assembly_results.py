"""Results of an assembly run: each member's stress and each joint's load, at the angle shown and over the swing."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from simulation.assembly import GROUND, REVOLUTE, SHOULDER
from simulation.assembly_solver import AssemblyResult
from simulation.engine import Inputs, safety_text
from simulation.motor_specs import Motor

ANGLES = range(Inputs.START_ANGLE_DEG, Inputs.END_ANGLE_DEG + 1, Inputs.ANGLE_STEP_DEG)
MEMBER_COLUMNS = ("Member", "Name", "Material", "Stress\nnow (MPa)", "Safety factor\nnow", "Lowest safety\nfactor, 0–90°")
JOINT_COLUMNS = ("Joint", "Type", "Joins", "Torque about\nits axis now (N·m)", "Highest torque,\n0–90° (N·m)",
                 "Motor gives\n(N·m)", "Motor check", "Force through\nit now (N)")
CHECK_WORDS = {"Pass": "OK", "Warning": "SLOW", "Stall": "STALL"}
SCOPE = ("Assembly run: every member is a beam and the joints are ideal, with no play or friction. The heatmap "
         "shows each member's beam-model stress on one scale; it is not a solid finite-element result. The torque "
         "chart, cross-section and report cover one-member runs only, so they are hidden.")


def _table(columns: tuple[str, ...], stretch: int | None = None) -> QTableWidget:
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().hide()
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    if stretch is not None:
        table.horizontalHeader().setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    table.verticalHeader().setDefaultSectionSize(24)
    return table


def _fill(table: QTableWidget, rows: list[tuple[str, ...]]) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            item = QTableWidgetItem(text)
            if c >= 3:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(r, c, item)


def motor_check(result: AssemblyResult, joint_id: str, motor: Motor | None, gear_ratio: float = 1.0) -> tuple[str, str]:
    """Whether the motor at a held joint holds it over the swing: Pass, Warning, Stall or Unrated, and in words.

    A joint with no motor rating is never taken to hold any torque: it is reported as not checked.
    """
    joint = result.assembly.joint(joint_id)
    needed = max(abs(result.joint_torque(joint_id, a)) for a in ANGLES)
    name = "Shoulder motor" if joint_id == SHOULDER else f"{joint.id} {joint.name}".strip()
    if motor is None:
        return "Unrated", (f"{name} has no motor rating: it needs up to {needed:.2f} N·m, which isn't checked "
                           "against any capacity. Choose its motor on the joint's page.")
    limit = motor.stall_torque * gear_ratio
    status = "Stall" if needed >= limit else "Warning" if needed > limit * motor.full_speed_load else "Pass"
    words = {"Stall": "stalls", "Warning": "holds, but slows", "Pass": "holds at every angle"}[status]
    return status, f"{name} {words}: needs {needed:.2f} N·m at most, gives {limit:.2f} N·m."


class AssemblyResults(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.summary = QLabel()
        self.summary.setObjectName("summary")
        self.summary.setWordWrap(True)
        self.members = _table(MEMBER_COLUMNS, stretch=1)
        self.joints = _table(JOINT_COLUMNS)
        scope = QLabel(SCOPE)
        scope.setProperty("quiet", True)
        scope.setWordWrap(True)
        tables = QHBoxLayout()
        tables.setSpacing(10)
        tables.addWidget(self.members, 1)
        tables.addWidget(self.joints, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(6)
        layout.addWidget(self.summary)
        layout.addLayout(tables, 1)
        layout.addWidget(scope)

    def show_result(self, result: AssemblyResult, angle: float, motors: dict[str, Motor | None],
                    gear_ratio: float) -> None:
        """motors gives the motor holding each held joint, or None where it has no rating."""
        assembly = result.assembly
        held = [j for j in assembly.joints if j.kind == REVOLUTE and j.held]
        checks = {j.id: motor_check(result, j.id, motors.get(j.id), gear_ratio if j.id == SHOULDER else 1.0)
                  for j in held}
        weakest = min((min(result.safety_factor(m.id, a) for a in ANGLES), m.id) for m in assembly.members)
        force, moment = result.imbalance(angle)
        # Three lines at most, so the tables below keep their rows: rated motors, unrated joints, the rest.
        rated = [words for status, words in checks.values() if status != "Unrated"]
        unrated = [j for j in held if checks[j.id][0] == "Unrated"]
        lines = [" ".join(rated)]
        if unrated:
            needs = ", ".join(f"{j.id} needs up to {max(abs(result.joint_torque(j.id, a)) for a in ANGLES):.2f} N·m"
                              for j in unrated)
            lines.append(f"No motor rating, so not checked against any capacity: {needs}. "
                         "Choose a motor on the joint's page.")
        sags = ", ".join(f"{load.name or load.id} sags {result.deflection(load.id, angle) * 1000:.2f} mm"
                         for load in assembly.loads)
        lines.append(
            f"Metal: lowest safety factor {safety_text(weakest[0])}, in {weakest[1]}"
            + (" (it yields)" if weakest[0] <= 1 else "") + f" · {sags} at {angle:.0f}° · "
            f"balance within {force:.1g} N and {moment:.1g} N·m")
        self.summary.setText("\n".join(lines))

        _fill(self.members, [
            (m.id, m.name, m.material, f"{result.member_stress(m.id, angle) / 1e6:.1f}",
             safety_text(result.safety_factor(m.id, angle)),
             safety_text(min(result.safety_factor(m.id, a) for a in ANGLES)))
            for m in assembly.members
        ])
        rows = []
        for joint in assembly.joints:
            kind = "Fixed" if joint.kind != REVOLUTE else "Revolute, held" if joint.held else "Revolute, free"
            sides = " ↔ ".join("ground" if side == GROUND else side for side in joint.members)
            torque = abs(result.joint_torque(joint.id, angle))
            most = max(abs(result.joint_torque(joint.id, a)) for a in ANGLES)
            force_now = float((result.joint_load(joint.id, angle)[:3] ** 2).sum() ** 0.5)
            free = joint.turns
            motor = motors.get(joint.id)
            ratio = gear_ratio if joint.id == SHOULDER else 1.0
            gives = f"{motor.stall_torque * ratio:.2f}" if joint.id in checks and motor else "—"
            check = CHECK_WORDS.get(checks[joint.id][0], "not checked") if joint.id in checks else "—"
            rows.append((joint.id, kind, sides, "free to turn" if free else f"{torque:.3f}",
                         "—" if free else f"{most:.3f}", gives, check, f"{force_now:.2f}"))
        _fill(self.joints, rows)
