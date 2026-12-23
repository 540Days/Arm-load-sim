"""The view cube in the corner of the 3D view."""

import math

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from gui.theme import AXIS_COLOURS

Part = tuple[str, str | int]   # "face", "edge", "corner" or "arrow", and which one

CORNERS = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ],
    dtype=float,
)

# Named for the room: TOP is up, and FRONT looks along the pivot line.
FACES = {
    "FRONT": (4, 5, 6, 7),
    "BACK": (3, 2, 1, 0),
    "RIGHT": (1, 2, 6, 5),
    "LEFT": (3, 0, 4, 7),
    "TOP": (2, 3, 7, 6),
    "BOTTOM": (0, 1, 5, 4),
}
FACE_DIRECTIONS = {name: CORNERS[list(corners)].mean(axis=0) for name, corners in FACES.items()}

EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]

# Each arrow moves the camera the way it points: (x, y on screen, turn, degrees)
ARROWS = {
    "left": (-1, 0, "yaw", -15.0),
    "right": (1, 0, "yaw", 15.0),
    "up": (0, -1, "pitch", -15.0),
    "down": (0, 1, "pitch", 15.0),
}

SCALE = 34.0
ARROW_DISTANCE = 70.0   # far enough out that no corner of the cube is ever under an arrow


class ViewCube(QWidget):
    """Shows where the camera is. Click a face, edge or corner to look from there."""

    direction_chosen = Signal(object)    # where to look from, in room axes
    turn_chosen = Signal(str, float)     # "yaw" or "pitch", and degrees

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(172, 172)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAccessibleName("View cube")
        self._camera = np.eye(3)   # columns: right, up, toward the viewer
        self._arm = np.eye(3)      # columns: the arm's own X, Y and Z
        self._hover = None
        self._pressed = None

    def show_view(self, camera_axes: np.ndarray, arm_axes: np.ndarray) -> None:
        self._camera, self._arm = camera_axes, arm_axes
        self.update()

    # -------------------- What is where --------------------

    def _centre(self) -> QPointF:
        return QPointF(self.width() / 2, self.height() / 2 + 4)

    def spots(self) -> list[QPointF]:
        """Where each corner of the cube lands in this widget."""
        middle = self._centre()
        return [
            QPointF(middle.x() + x * SCALE, middle.y() - y * SCALE)
            for x, y, _ in CORNERS @ self._camera
        ]

    def _seen(self) -> tuple[list[str], list[int], list[int]]:
        """The faces, edges and corners that face the viewer."""
        faces = [n for n, d in FACE_DIRECTIONS.items() if d @ self._camera[:, 2] > 0.02]
        edges = [i for i, edge in enumerate(EDGES) if any(set(edge) <= set(FACES[f]) for f in faces)]
        corners = sorted({c for f in faces for c in FACES[f]})
        return faces, edges, corners

    def _arrow_spot(self, name: str) -> QPointF:
        x, y, *_ = ARROWS[name]
        return self._centre() + QPointF(x, y) * ARROW_DISTANCE

    def _hit(self, pos: QPointF) -> Part | None:
        """What is under the pointer. Parts on the far side never count."""
        for name in ARROWS:
            if _distance(pos, self._arrow_spot(name)) <= 11:
                return ("arrow", name)
        spots, (faces, edges, corners) = self.spots(), self._seen()
        for i in corners:
            if _distance(pos, spots[i]) <= 7.5:
                return ("corner", i)
        for i in edges:
            a, b = EDGES[i]
            if _distance_to_line(pos, spots[a], spots[b]) <= 6:
                return ("edge", i)
        for name in faces:
            if QPolygonF([spots[c] for c in FACES[name]]).containsPoint(pos, Qt.FillRule.OddEvenFill):
                return ("face", name)
        return None

    def _choose(self, hit: Part) -> None:
        kind, which = hit
        if kind == "arrow":
            self.turn_chosen.emit(*ARROWS[which][2:])
        elif kind == "face":
            self.direction_chosen.emit(FACE_DIRECTIONS[which])
        elif kind == "edge":
            a, b = EDGES[which]
            self.direction_chosen.emit(CORNERS[a] + CORNERS[b])
        else:
            self.direction_chosen.emit(CORNERS[which])

    # -------------------- Mouse --------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = self._hit(event.position())
            self.update()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        hover = self._hit(event.position())
        if hover != self._hover:
            self._hover = hover
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit(event.position())
            if hit is not None and hit == self._pressed:
                self._choose(hit)
            self._pressed = None
            self.update()
        event.accept()

    def leaveEvent(self, event: QEvent) -> None:
        self._hover = None
        self.update()
        super().leaveEvent(event)

    # -------------------- Drawing --------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = painter.font()
        font.setPixelSize(9)
        font.setBold(True)
        painter.setFont(font)

        painter.setPen(QPen(QColor(95, 108, 128, 140), 1))
        painter.setBrush(QColor(28, 32, 39, 185))
        painter.drawRoundedRect(2, 2, self.width() - 4, self.height() - 4, 10, 10)

        spots, (faces, edges, corners) = self.spots(), self._seen()
        lit = (self._hover, self._pressed)

        for name in faces:
            shape = QPolygonF([spots[c] for c in FACES[name]])
            face = ("face", name)
            fill = "#3B82F6" if self._pressed == face else "#4B6584" if self._hover == face else "#3A414D"
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(fill))
            painter.drawPolygon(shape)
            room = shape.boundingRect()
            font.setPixelSize(9 if room.width() > 40 else 7)
            painter.setFont(font)
            if room.width() < painter.fontMetrics().horizontalAdvance(name) or room.height() < font.pixelSize():
                continue   # seen almost edge-on, so the name won't fit
            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(room.adjusted(-30, -8, 30, 8), Qt.AlignmentFlag.AlignCenter, name)

        for i in edges:
            active = ("edge", i) in lit
            painter.setPen(QPen(QColor("#60A5FA" if active else "#CBD5E1"), 2.6 if active else 1.2))
            painter.drawLine(spots[EDGES[i][0]], spots[EDGES[i][1]])

        for i in corners:
            active = ("corner", i) in lit
            painter.setPen(QPen(QColor("#0F172A"), 1))
            painter.setBrush(QColor("#F59E0B" if active else "#E2E8F0"))
            size = 4.6 if active else 2.8
            painter.drawEllipse(spots[i], size, size)

        # The arm's own X, Y and Z, which are the ones Pivot and Payload use.
        font.setPixelSize(9)
        painter.setFont(font)
        start = QPointF(23, self.height() - 26)
        directions = self._camera.T @ self._arm
        for i in np.argsort(directions[2]):
            name = "XYZ"[i]
            line = QPointF(directions[0, i], -directions[1, i])
            painter.setPen(QPen(QColor(AXIS_COLOURS[name]), 2))
            painter.drawLine(start, start + line * 12)
            if math.hypot(line.x(), line.y()) > 0.3:   # no letter when it points straight at you
                letter = start + line * 17.5
                painter.drawText(
                    QRectF(letter.x() - 6, letter.y() - 6, 12, 12), Qt.AlignmentFlag.AlignCenter, name)

        for name in ARROWS:
            active = ("arrow", name) in lit
            spot = self._arrow_spot(name)
            x, y, *_ = ARROWS[name]
            painter.setPen(QPen(QColor("#93C5FD" if active else "#CBD5E1"), 1.2))
            painter.setBrush(QColor("#2563EB" if active else "#1E293B"))
            painter.drawEllipse(spot, 8, 8)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#F8FAFC"))
            painter.drawPolygon(QPolygonF([
                spot + QPointF(x, y) * 4,
                spot + QPointF(-2 * x + 3.6 * y, -2 * y + 3.6 * x),
                spot + QPointF(-2 * x - 3.6 * y, -2 * y - 3.6 * x),
            ]))
        painter.end()


def _distance(a: QPointF, b: QPointF) -> float:
    return math.hypot(a.x() - b.x(), a.y() - b.y())


def _distance_to_line(point: QPointF, a: QPointF, b: QPointF) -> float:
    along = b - a
    size = along.x() ** 2 + along.y() ** 2
    if size < 1e-9:
        return _distance(point, a)
    share = QPointF.dotProduct(point - a, along) / size
    return _distance(point, a + along * min(max(share, 0), 1))
