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
                 "Force through\nit now (N)")
SCOPE = ("Assembly run: every member is a beam and the joints are ideal, with no play or friction. "
         "The torque chart, heatmap, cross-section and report cover one-member runs only, so they are hidden.")


def _table(columns: tuple[str, ...]) -> QTableWidget:
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().hide()
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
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


def shoulder_verdict(result: AssemblyResult, motor: Motor, gear_ratio: float) -> tuple[str, str]:
    """Whether the shoulder motor holds the whole assembly: Pass, Warning or Stall, and in words."""
    needed = max(abs(result.joint_torque(SHOULDER, a)) for a in ANGLES)
    limit = motor.stall_torque * gear_ratio
    status = "Stall" if needed >= limit else "Warning" if needed > limit * motor.full_speed_load else "Pass"
    words = {"Stall": "stalls", "Warning": "holds, but slows", "Pass": "holds at every angle"}[status]
    return status, f"Shoulder motor {words}: needs {needed:.2f} N·m at most, gives {limit:.2f} N·m."


class AssemblyResults(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.summary = QLabel()
        self.summary.setObjectName("summary")
        self.summary.setWordWrap(True)
        self.members = _table(MEMBER_COLUMNS)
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

    def show_result(self, result: AssemblyResult, angle: float, motor: Motor, gear_ratio: float) -> None:
        assembly = result.assembly
        _, motor_words = shoulder_verdict(result, motor, gear_ratio)
        weakest = min((min(result.safety_factor(m.id, a) for a in ANGLES), m.id) for m in assembly.members)
        force, moment = result.imbalance(angle)
        lines = [
            motor_words,
            f"Metal: lowest safety factor {safety_text(weakest[0])}, in {weakest[1]}"
            + (" — it yields." if weakest[0] <= 1 else "."),
        ]
        lines += [f"{load.name or load.id} sags {result.deflection(load.id, angle) * 1000:.2f} mm at {angle:.0f}°."
                  for load in assembly.loads]
        lines.append(f"Balance check: weights and reactions agree to {force:.1g} N and {moment:.1g} N·m.")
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
            rows.append((joint.id, kind, sides, "free to turn" if free else f"{torque:.3f}",
                         "—" if free else f"{most:.3f}", f"{force_now:.2f}"))
        _fill(self.joints, rows)
