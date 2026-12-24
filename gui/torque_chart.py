"""The chart of torque against arm angle."""

from typing import Any

import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.text import Annotation
from matplotlib.ticker import MaxNLocator
from PySide6.QtGui import QResizeEvent, QShowEvent
from PySide6.QtWidgets import QSizePolicy

from gui.theme import CURVE, GRID, LINE, PANEL, QUIET, STATUS, TEXT
from simulation.engine import Assessment

LEFT, RIGHT, TOP, BOTTOM = 40, 16, 40, 42      # space around the plot, in pixels
POINT = 0.72                                   # points in a pixel, at Matplotlib's 100 dots an inch

_installed = {font.name for font in font_manager.fontManager.ttflist}
FONT = next(name for name in ("Helvetica Neue", "Segoe UI", "Arial", "DejaVu Sans") if name in _installed)


class TorqueChart(FigureCanvasQTAgg):
    """Torque needed at each arm angle, against what the motor can give."""

    def __init__(self) -> None:
        super().__init__(Figure(facecolor=PANEL))
        self._axes = self.figure.add_subplot(facecolor=PANEL)
        self._assessment = None
        self._ends = ("0° level", "90° upright")
        self._angle = 0
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(150)
        self.setAccessibleName("Torque chart")

    def show_results(self, assessment: Assessment, ends: tuple[str, str]) -> None:
        self._assessment, self._ends = assessment, ends
        self.setAccessibleDescription(
            f"Torque needed from 0 to 90 degrees. {assessment.motor.headline}. {assessment.motor.detail}."
        )
        self._draw_chart()

    def show_angle(self, angle: float) -> None:
        """Move the dot to this arm angle."""
        self._angle = angle
        if self._assessment is not None:
            self._place_dot()
            self._refresh()

    # -------------------- Drawing --------------------

    def _text(
        self, text: str, xy: tuple[float, float], shift: tuple[float, float] = (0, 0),
        colour: str = QUIET, size: float = 12, **options: Any,
    ) -> Annotation:
        return self._axes.annotate(
            text, xy, xytext=[s * POINT for s in shift], textcoords="offset points",
            color=colour, fontsize=size * POINT, fontfamily=FONT, annotation_clip=False, **options,
        )

    def _draw_chart(self) -> None:
        result, axes = self._assessment, self._axes
        angles = [step.angle for step in result.steps]
        torque = [step.torque for step in result.steps]
        self._top = max(*torque, result.motor_limit) * 1.18
        self._height = max(self.height() - TOP - BOTTOM, 1)

        axes.clear()
        axes.set_xlim(angles[0], angles[-1])
        axes.set_ylim(0, self._top)
        axes.spines[["left", "right", "top"]].set_visible(False)
        axes.spines["bottom"].set_color(LINE)
        axes.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        axes.set_xticks([0, 30, 60, 90], [self._ends[0], "30°", "60°", self._ends[1]])
        axes.tick_params(length=0, labelsize=12 * POINT, labelcolor=QUIET, labelfontfamily=FONT)
        first, *_, last = axes.get_xticklabels()
        first.set_horizontalalignment("left")
        last.set_horizontalalignment("right")
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        self._text("Torque needed, N·m", (0, 1), (-30, 20), xycoords="axes fraction")
        self._text("Arm angle", (0.5, 0), (0, -36), xycoords="axes fraction", ha="center")

        background, _, ink, _ = STATUS["Stall"]
        for start, end in result.stall_ranges:
            axes.axvspan(start, end, color=background, linewidth=0, zorder=0.5)

        across = axes.get_yaxis_transform()
        line = {"color": QUIET, "linewidth": 1.1 * POINT * 1.3, "dashes": (4, 3), "zorder": 2}
        axes.axhline(result.motor_limit, **line)
        # The limit is named at the right, or at the left if the curve runs through there.
        beside = [self._pixels(step.torque - result.motor_limit) for step in result.steps if step.angle >= 75]
        crossed = min(beside) < 18 and max(beside) > 0
        self._text(f"Motor limit {result.motor_limit:.2f}", (0 if crossed else 1, result.motor_limit),
                   (6 if crossed else 0, 3), xycoords=across, ha="left" if crossed else "right", va="bottom")
        lines = [result.motor_limit]
        if self._pixels(result.motor_limit - result.slow_down) > 18:
            axes.axhline(result.slow_down, **line)
            self._text(f"Slows above {result.slow_down:.2f}", (0, result.slow_down), (6, 3),
                       xycoords=across, va="bottom")
            lines.append(result.slow_down)

        axes.plot(angles, torque, color=CURVE, linewidth=2 * POINT * 1.2, solid_capstyle="round",
                  clip_on=False, zorder=3)
        if result.stall_ranges:
            self._label_stall(result, lines, ink)

        self._stem, = axes.plot([], [], color=QUIET, linewidth=0.8, zorder=3.5)
        self._dot, = axes.plot([], [], "o", markersize=9 * POINT, color=CURVE, markeredgecolor=PANEL,
                               markeredgewidth=1.6 * POINT, clip_on=False, zorder=4)
        self._value = self._text("", (0, self._top), (0, 4), colour=TEXT, size=13, va="bottom")
        self._place_dot()
        self._arrange()
        self._refresh()

    def _pixels(self, torque: float) -> float:
        return torque / self._top * self._height

    def _label_stall(self, result: Assessment, lines: list[float], ink: str) -> None:
        """Name the stall zone at a height that is clear of the curve and lines."""
        start, end = max(result.stall_ranges, key=lambda zone: zone[1] - zone[0])
        on_left = start < 45
        low, high = (start, start + 25) if on_left else (end - 25, end)     # the angles its text covers
        near = [step.torque for step in result.steps if low <= step.angle <= high]
        # Each dashed line has its name just above it, from 3 to 17 pixels.
        taken = [self._pixels(line) + up for line in lines for up in (0, 7, 14)]
        taken += [self._pixels(torque) for torque in np.linspace(min(near), max(near), 9)]
        spots = np.linspace(9, self._height - 9, 60)
        room = [min(abs(spot - t) for t in taken) for spot in spots]
        clear = [spot for spot, gap in zip(spots, room) if gap >= 12]
        if not clear:
            return   # a short chart has no room: the shaded zone and the motor's verdict still say it
        spot = clear[0]
        self._text(result.motor.headline, (start if on_left else end, spot / self._height * self._top),
                   (6 if on_left else -6, 0), colour=ink, ha="left" if on_left else "right", va="center")

    def _place_dot(self) -> None:
        step = self._assessment.step_at(self._angle)
        self._stem.set_data([step.angle] * 2, [step.torque, self._top])
        self._dot.set_data([step.angle], [step.torque])
        self._value.set_text(f"{step.torque:.2f} N·m")
        self._value.xy = (step.angle, self._top)
        self._value.set_horizontalalignment("left" if step.angle < 6 else "right" if step.angle > 84 else "center")

    def _arrange(self) -> None:
        width, height = max(self.width(), 1), max(self.height(), 1)
        self._axes.set_position([
            LEFT / width, BOTTOM / height,
            max(1 - (LEFT + RIGHT) / width, 0.05), max(1 - (TOP + BOTTOM) / height, 0.05),
        ])

    def _refresh(self) -> None:
        # Drawing waits until the tab is open, which keeps the slider quick.
        if self.isVisible():
            self.draw_idle()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.draw_idle()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._assessment is not None:
            self._draw_chart()
