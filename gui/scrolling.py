"""Vertical trackpad scrolling in the panels, turned round: fingers up moves the content down.

Only panels and lists: the 3D view handles its own two-finger pan and is never touched, a mouse
wheel is left alone, and so is sideways scrolling.
"""

from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QAbstractScrollArea, QApplication, QWidget


def _from_trackpad(event: QWheelEvent) -> bool:
    """macOS and Wayland give trackpad scrolls a phase, and a mouse wheel none (as in gui/viewport.py)."""
    return event.phase() != Qt.ScrollPhase.NoScrollPhase


class ReversedScrolling(QObject):
    """Swaps each vertical trackpad scroll for the same scroll the other way, then lets Qt carry it out."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sending = False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if self._sending or event.type() != QEvent.Type.Wheel or not _from_trackpad(event):
            return False
        pixels, angle = event.pixelDelta(), event.angleDelta()
        if pixels.y() == 0 and angle.y() == 0:
            return False   # sideways only
        turned = QWheelEvent(
            event.position(), event.globalPosition(), QPoint(pixels.x(), -pixels.y()), QPoint(angle.x(), -angle.y()),
            event.buttons(), event.modifiers(), event.phase(), event.inverted(), event.source(), event.pointingDevice())
        self._sending = True
        try:
            QApplication.sendEvent(watched, turned)
        finally:
            self._sending = False
        return True


def reverse_vertical_scrolling(window: QWidget) -> ReversedScrolling:
    """Turn round vertical trackpad scrolling in every scrolling panel and list of the window."""
    flipper = ReversedScrolling(window)
    for area in window.findChildren(QAbstractScrollArea):
        area.viewport().installEventFilter(flipper)
    return flipper
