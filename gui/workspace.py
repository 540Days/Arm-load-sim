"""The pieces of the workspace around the 3D view: the top bar, the workflow steps and the model tree."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.theme import QUIET

APP_NAME = "ROBOT ARM ANALYSER"

# -------------------- Top bar --------------------


class TopBar(QFrame):
    """ROBOT ARM ANALYSER | File | Model | ... with each group's name above its controls."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("topBar")
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(14, 6, 14, 6)
        self._row.setSpacing(12)
        name = QLabel(APP_NAME)
        name.setObjectName("appName")
        self._row.addWidget(name)

    def add_group(self, title: str, widgets: list[QWidget]) -> None:
        line = QFrame()
        line.setObjectName("groupLine")
        line.setFixedWidth(1)
        self._row.addWidget(line)

        group = QVBoxLayout()
        group.setSpacing(3)
        caption = QLabel(title.upper())
        caption.setObjectName("groupName")
        group.addWidget(caption)
        controls = QHBoxLayout()
        controls.setSpacing(4)
        for widget in widgets:
            controls.addWidget(widget)
        group.addLayout(controls)
        self._row.addLayout(group)

    def finish(self) -> None:
        self._row.addStretch()


# -------------------- Workflow --------------------

STEPS = ("Import", "Configure", "Simulate", "Results")
PENDING, PROGRESS, COMPLETE = "pending", "progress", "complete"
STATE_WORDS = {PENDING: "Pending", PROGRESS: "In progress", COMPLETE: "Complete"}
MARKS = {PENDING: "○", PROGRESS: "◐", COMPLETE: "✓"}


class WorkflowBar(QFrame):
    """01 Import → 02 Configure → 03 Simulate → 04 Results, and a hint about what to do next."""

    step_clicked = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("workflow")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 2, 14, 2)
        row.setSpacing(2)
        self.steps = []
        for i, name in enumerate(STEPS):
            if i:
                arrow = QLabel("→")
                arrow.setObjectName("stepArrow")
                row.addWidget(arrow)
            step = QPushButton()
            step.setObjectName("step")
            step.setCursor(Qt.CursorShape.PointingHandCursor)
            step.clicked.connect(lambda _=False, i=i: self.step_clicked.emit(i))
            self.steps.append(step)
            row.addWidget(step)
        row.addSpacing(16)
        self.guidance = QLabel()
        self.guidance.setObjectName("guidance")
        row.addWidget(self.guidance, 1)
        self.show_states([PENDING] * len(STEPS), [""] * len(STEPS))

    def show_states(self, states: list[str], notes: list[str]) -> None:
        for i, (step, state, note) in enumerate(zip(self.steps, states, notes)):
            step.setText(f"{MARKS[state]}  {i + 1:02d} {STEPS[i]}")
            step.setToolTip(f"<b>{STEPS[i]}: {STATE_WORDS[state]}</b><br>{note}" if note else STATE_WORDS[state])
            step.setAccessibleName(f"Step {i + 1}, {STEPS[i]}: {STATE_WORDS[state]}")
            if step.property("state") != state:
                step.setProperty("state", state)
                step.style().unpolish(step)
                step.style().polish(step)

    def state_of(self, i: int) -> str:
        return self.steps[i].property("state")


# -------------------- Model tree --------------------

# Parts drawn in the 3D view can be picked there too. The rest are settings of the model.
IN_VIEW = {"arm", "pivot", "payload"}
IN_VIEW_NOTE = "A part of the model. You can also pick it in the 3D view."
SETTING_NOTE = "A setting of the model, not a separate part of the STL, so it isn't drawn in the 3D view."


class ModelTree(QTreeWidget):
    """Assembly > arm member, the pivot and its motor, the payload, and the material."""

    selected = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setHeaderHidden(True)
        self.setIndentation(14)
        self.setAccessibleName("Model tree")
        self.items = {}

        root = self._item(self, "Assembly", "assembly", "The whole model and the settings that apply to all of it.")
        self._item(root, "Arm member", "arm")
        joints = self._group(root, "Joints")
        pivot = self._item(joints, "Shoulder pivot", "pivot")
        self._item(pivot, "Drive motor", "motor")
        self._item(self._group(root, "Loads"), "Payload", "payload")
        self._item(self._group(root, "Materials"), "Material", "material")
        self.expandAll()
        self.currentItemChanged.connect(self._changed)

    def _item(self, parent: QTreeWidget | QTreeWidgetItem, text: str, key: str, note: str = "") -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [text])
        item.setData(0, Qt.ItemDataRole.UserRole, key)
        item.setToolTip(0, note or (IN_VIEW_NOTE if key in IN_VIEW else SETTING_NOTE))
        if key not in IN_VIEW and key != "assembly":
            item.setForeground(0, QColor(QUIET))
        self.items[key] = item
        return item

    @staticmethod
    def _group(parent: QTreeWidgetItem, text: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [text])
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        item.setForeground(0, QColor(QUIET))
        return item

    def set_text(self, key: str, text: str) -> None:
        self.items[key].setText(0, text)

    def select(self, key: str) -> None:
        """Show this item as selected, without telling anyone."""
        self.blockSignals(True)
        self.setCurrentItem(self.items[key])
        self.blockSignals(False)

    def _changed(self, item: QTreeWidgetItem | None, _: QTreeWidgetItem | None) -> None:
        key = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        if key:
            self.selected.emit(key)


def panel_title(title: str) -> QWidget:
    """The small upper-case title at the top of a side or bottom panel."""
    bar = QFrame()
    bar.setObjectName("dockTitle")
    row = QHBoxLayout(bar)
    row.setContentsMargins(11, 6, 11, 6)
    row.addWidget(QLabel(title.upper()))
    return bar
