"""The verdict boxes and the results table."""

from PySide6.QtCore import QModelIndex, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QResizeEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from gui.theme import ACCENT, PANEL, ROW, ROW_LINE, STATUS, TEXT, icon_path, status_style
from simulation.engine import ASSESSMENT, COLUMN_NOTES, COLUMNS, STATUS_RULES, Assessment, Row, Verdict

ROW_HEIGHT = 22
SPACE = 9            # pixels either side of a cell's text
RESULT_WIDTH = 130   # room for the longest result, "STALL + FAIL"
RULES = "<br>".join(f"<b>{name}</b> — {rule}" for name, rule in STATUS_RULES)
NOTES = {name: f"<b>{name}</b><br>" + note.replace("\n", "<br>") for name, note in COLUMN_NOTES}
NOTES[COLUMNS[-1]] = f"<b>{COLUMNS[-1]}</b><br>{RULES}<br>A row can show more than one."
STATUS_OF = {label: status for status, label in ASSESSMENT.items()}


def heading(name: str) -> str:
    """A column name on two lines, with its unit on the second: the table stays narrow."""
    return name.replace(" (", "\n(")


def summary_text(assessment: Assessment) -> str:
    """One or two sentences on what the run found, from its own verdicts."""
    motor, metal = assessment.motor, assessment.metal

    def where(headline: str, start: str) -> str:
        return headline[len(start):].strip()

    if metal.status == "Fail":
        structure = (
            "The calculated stress exceeds the material's yield strength "
            f"{where(metal.headline, 'Fails')} ({metal.detail.lower()})"
        )
    else:
        structure = f"The arm remains structurally within the modelled yield limit ({metal.detail.lower()})"
    if motor.status == "Stall":
        drive = f"the motor exceeds its torque capacity {where(motor.headline, 'Stalls')}"
    elif motor.status == "Warning":
        drive = f"the motor slows down {where(motor.headline, 'Holds, but slows')}, though it still holds the arm"
    else:
        drive = "the motor holds it at every position at full speed"
    # "but" when one part is within its limits and the other isn't.
    joiner = ", but " if (metal.status == "Fail") != (motor.status != "Pass") else ", and "
    return f"{structure}{joiner}{drive}."


class VerdictBox(QFrame):
    """The motor's or the metal's verdict in three short lines."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.setObjectName("verdict")
        self._name = name
        self._icon, self._title = QLabel(), QLabel()
        self._headline, self._detail = QLabel(), QLabel()
        self._headline.setWordWrap(True)

        top = QHBoxLayout()
        top.setSpacing(5)
        top.addWidget(self._icon)
        top.addWidget(self._title, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(11, 7, 11, 8)
        layout.setSpacing(1)
        layout.addLayout(top)
        layout.addWidget(self._headline)
        layout.addWidget(self._detail)

    def show_verdict(self, verdict: Verdict) -> None:
        background, ink, _, icon = status_style(verdict.status)
        self.setStyleSheet(
            f"#verdict {{ background: {background}; border-radius: 7px; }} QLabel {{ color: {ink}; }}"
        )
        self._headline.setStyleSheet("font-size: 17px; font-weight: 600;")
        self._icon.setPixmap(QIcon(icon_path(icon)).pixmap(QSize(13, 13), self.devicePixelRatioF()))
        self._title.setText(f"{self._name}, {verdict.role}" if verdict.role else self._name)
        self._headline.setText(verdict.headline)
        self._detail.setText(verdict.detail)
        self.setAccessibleName(f"{self._title.text()}: {verdict.headline}. {verdict.detail}")


class Cells(QStyledItemDelegate):
    """Draws a cell: its row colour, its text, and the result's icon beside the text."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        painter.save()
        table, rect = self.parent(), option.rect
        painter.fillRect(rect, QColor(ROW if index.row() == table.lit else PANEL))
        if index.row() < table.rowCount() - 1:
            painter.setPen(QColor(ROW_LINE))
            painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        if option.state & QStyle.StateFlag.State_HasFocus:
            painter.setPen(QColor(ACCENT))
            painter.drawRect(rect.adjusted(0, 0, -1, -1))

        font = QFont(option.font)
        font.setBold(index.row() in table.bold_rows)
        painter.setFont(font)
        ink = index.data(Qt.ItemDataRole.ForegroundRole)
        painter.setPen(ink.color() if ink is not None else QColor(TEXT))
        if index.column() == len(COLUMNS) - 1:
            _paint_badges(painter, rect, index.data())
        else:
            side = index.data(Qt.ItemDataRole.TextAlignmentRole)
            painter.drawText(rect.adjusted(SPACE, 0, -SPACE, 0), side, index.data())
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(60, ROW_HEIGHT)


class Headings(QHeaderView):
    """The table's headings, with an info icon beside each one that has a note."""

    def paintSection(self, painter: QPainter, rect: QRect, index: int) -> None:
        painter.save()
        super().paintSection(painter, rect, index)
        painter.restore()
        if COLUMNS[index] in NOTES:
            font = self.font()
            font.setBold(True)
            painter.setFont(font)
            lines = heading(COLUMNS[index]).split("\n")
            wide = max(painter.fontMetrics().horizontalAdvance(line) for line in lines)
            left = rect.right() - SPACE - wide - 18
            QIcon(icon_path("info")).paint(painter, QRect(left, rect.center().y() - 6, 13, 13))


def _paint_badges(painter: QPainter, rect: QRect, text: str) -> None:
    """OK, SLOW, STALL, LIMIT or FAIL as small coloured labels, right-aligned. A row can have two."""
    font = painter.font()
    font.setBold(True)
    font.setPixelSize(11)
    painter.setFont(font)
    metrics = painter.fontMetrics()
    right = rect.right() - SPACE
    for label in reversed(text.split(" + ")):
        background, ink, _, _ = STATUS[STATUS_OF[label]]
        width = metrics.horizontalAdvance(label) + 12
        badge = QRect(right - width, rect.center().y() - 8, width, 16)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(background))
        painter.drawRoundedRect(badge, 3, 3)
        painter.setPen(QColor(ink))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)
        right -= width + 4


class ResultsTable(QTableWidget):
    """One row every 10 degrees, plus the exact angle where the motor gives up."""

    def __init__(self) -> None:
        super().__init__(0, len(COLUMNS))
        self.setAccessibleName("Results by arm angle")
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setShowGrid(False)
        self.setTabKeyNavigation(False)
        self.setHorizontalHeader(Headings(Qt.Orientation.Horizontal, self))
        self.setItemDelegate(Cells(self))
        self.lit = None            # the row for the arm angle shown
        self.bold_rows = set()     # the exact limits

        for i, name in enumerate(COLUMNS):
            item = QTableWidgetItem(heading(name))
            side = Qt.AlignmentFlag.AlignLeft if i == 0 else Qt.AlignmentFlag.AlignRight
            item.setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
            item.setToolTip(NOTES.get(name, ""))
            item.setData(Qt.ItemDataRole.AccessibleTextRole, name)
            self.setHorizontalHeaderItem(i, item)

        header = self.horizontalHeader()
        header.setHighlightSections(False)
        header.setSectionsClickable(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setStretchLastSection(True)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setMinimumSectionSize(ROW_HEIGHT)
        self.verticalHeader().setDefaultSectionSize(ROW_HEIGHT)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.setMinimumHeight(6 * ROW_HEIGHT)

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Every heading keeps the width it needs, and spare width is shared out."""
        super().resizeEvent(event)
        header = self.horizontalHeader()
        needed = [header.sectionSizeHint(i) for i in range(len(COLUMNS) - 1)]
        spare = self.viewport().width() - sum(needed) - RESULT_WIDTH
        for i, width in enumerate(needed):
            header.resizeSection(i, width + max(spare, 0) // len(COLUMNS))

    def show_rows(self, rows: list[Row]) -> None:
        self.lit = None
        self.bold_rows = {i for i, row in enumerate(rows) if row.is_limit}
        self.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for column, text in enumerate(row.text()):
                item = QTableWidgetItem(text)
                side = Qt.AlignmentFlag.AlignLeft if column == 0 else Qt.AlignmentFlag.AlignRight
                item.setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
                self.setItem(i, column, item)
            self.item(i, len(COLUMNS) - 1).setToolTip(
                "<br>".join(f"<b>{label}</b> — {dict(STATUS_RULES)[label]}" for label in row.assessment.split(" + ")))
        self.updateGeometry()

    def light_up(self, index: int) -> None:
        """Colour the row that matches the arm angle shown."""
        self.lit = index
        self.viewport().update()
        self.scrollToItem(self.item(index, 0))
