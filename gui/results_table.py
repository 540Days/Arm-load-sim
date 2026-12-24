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

from gui.theme import ACCENT, ROW, ROW_LINE, TEXT, icon_path, status_style
from simulation.engine import COLUMN_NOTES, COLUMNS, STATUS_RULES, Row, Verdict

ROW_HEIGHT = 21
SPACE = 9            # pixels either side of a cell's text
RESULT_WIDTH = 130   # room for the longest result, "Warning + Fail"
RULES = "<br>".join(f"<b>{name}:</b> {rule}" for name, rule in STATUS_RULES)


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
        painter.fillRect(rect, QColor(ROW if index.row() == table.lit else "white"))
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
        side = index.data(Qt.ItemDataRole.TextAlignmentRole)
        painter.drawText(rect.adjusted(SPACE, 0, -SPACE, 0), side, index.data())
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if icon is not None:
            _paint_icon(painter, icon, rect, index.data())
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(60, ROW_HEIGHT)


class Headings(QHeaderView):
    """The table's headings, with an info icon beside Result."""

    def paintSection(self, painter: QPainter, rect: QRect, index: int) -> None:
        painter.save()
        super().paintSection(painter, rect, index)
        painter.restore()
        if index == len(COLUMNS) - 1:
            painter.setFont(self.font())
            _paint_icon(painter, QIcon(icon_path("info")), rect, COLUMNS[-1])


def _paint_icon(painter: QPainter, icon: QIcon, rect: QRect, text: str) -> None:
    left = rect.right() - SPACE - painter.fontMetrics().horizontalAdvance(text) - 18
    icon.paint(painter, QRect(left, rect.center().y() - 6, 13, 13))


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

        for i, heading in enumerate(COLUMNS):
            item = QTableWidgetItem(heading)
            side = Qt.AlignmentFlag.AlignLeft if i == 0 else Qt.AlignmentFlag.AlignRight
            item.setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
            item.setToolTip(dict(COLUMN_NOTES).get(heading, ""))
            self.setHorizontalHeaderItem(i, item)
        self.horizontalHeaderItem(len(COLUMNS) - 1).setToolTip(RULES)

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
            _, _, ink, icon = status_style(row.result)
            for column, text in enumerate(row.text()):
                item = QTableWidgetItem(text)
                side = Qt.AlignmentFlag.AlignLeft if column == 0 else Qt.AlignmentFlag.AlignRight
                item.setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
                self.setItem(i, column, item)
            result = self.item(i, len(COLUMNS) - 1)
            result.setForeground(QColor(ink))
            result.setIcon(QIcon(icon_path(icon)))
        self.updateGeometry()

    def light_up(self, index: int) -> None:
        """Colour the row that matches the arm angle shown."""
        self.lit = index
        self.viewport().update()
        self.scrollToItem(self.item(index, 0))
