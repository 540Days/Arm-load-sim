"""Inspect the estimated stress distribution across one C-channel cross-section.

The section shape is the idealised VEX C-channel used by the structural engine.
Stress at each point is computed with the same formula as the whole-arm heatmap:

    sigma = offset @ softness @ [Mx, Mz] + pull / area

so the cross-section view and the 3D surface heatmap are always consistent.
"""

from dataclasses import dataclass
from typing import Any

import math

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter
from matplotlib.tri import Triangulation
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from simulation.engine import Beam, Inputs
from simulation.geometry import Arm
from visualisation.units import mpa
from visualisation.stress_heatmap import (
    SAFETY_CMAP,
    SAFETY_TITLE,
    SIGNED_CMAP,
    SIGNED_TITLE,
    STRESS_CMAP,
    STRESS_TITLE,
    HeatmapMode,
    StressHeatmap,
    display_values,
)

BACKGROUND, TEXT, QUIET, LINE = "#20232A", "#E6E9EF", "#A0A7B4", "#383D48"   # the window's dark theme

DEFAULT_GRID_SPACING = 0.0005  # metres


@dataclass(frozen=True)
class SectionSnapshot:
    """Everything needed to draw one cross-section."""

    y: float
    centroid: np.ndarray          # (2,) in section (x, z) coordinates
    stress: np.ndarray            # (n_points,)
    points: np.ndarray            # (n_points, 2)
    triangulation: Triangulation
    outline: np.ndarray           # (n_outline, 2), closed loop
    neutral_axis: np.ndarray | None  # (2, 2) end points, or None if undefined
    max_stress: float
    min_stress: float
    max_point: np.ndarray         # (2,)
    min_point: np.ndarray         # (2,)


class SectionInspector:
    """Pure-numeric cross-section stress analysis, independent of any GUI."""

    def __init__(self, arm: Arm, grid_spacing: float = DEFAULT_GRID_SPACING) -> None:
        self.arm = arm
        self.heatmap = StressHeatmap(arm)
        self.section = arm["section"]
        self.web = float(arm["width"])
        self.flange = float(arm["depth"])
        self.thickness = float(self.section.wall)
        self.grid_spacing = grid_spacing
        self._outline = self._build_outline()

    def snapshot(
        self, inputs: Inputs, beam: Beam, angle_deg: float, y: float,
    ) -> SectionSnapshot:
        """Analyse the section at longitudinal position ``y``."""
        points = self._generate_grid()
        stress = self.heatmap.section_stress(inputs, beam, angle_deg, y, points)

        triang = Triangulation(points[:, 0], points[:, 1])
        triang.set_mask(_leaves_outline(points[triang.triangles], self._outline))

        max_idx = int(np.argmax(stress))
        min_idx = int(np.argmin(stress))

        centroid, softness, area, mx, mz, pull = self._structural_state(beam, angle_deg, y)
        neutral_axis = self._neutral_axis(centroid, softness, mx, mz, pull, area)

        return SectionSnapshot(
            y=y,
            centroid=centroid,
            stress=stress,
            points=points,
            triangulation=triang,
            outline=self._outline.copy(),
            neutral_axis=neutral_axis,
            max_stress=float(stress[max_idx]),
            min_stress=float(stress[min_idx]),
            max_point=points[max_idx].copy(),
            min_point=points[min_idx].copy(),
        )

    def _build_outline(self) -> np.ndarray:
        """Closed outline of the idealised C-channel in section coordinates."""
        w, f, t = self.web / 2, self.flange / 2, self.thickness
        return np.array([
            [-w, -f],
            [-w, f],
            [-w + t, f],
            [-w + t, -f + t],
            [w - t, -f + t],
            [w - t, f],
            [w, f],
            [w, -f],
            [-w, -f],
        ])

    def _generate_grid(self) -> np.ndarray:
        """Regular grid of points that lie inside the C-channel metal."""
        w, f = self.web / 2, self.flange / 2
        xs = np.arange(-w, w + self.grid_spacing, self.grid_spacing)
        zs = np.arange(-f, f + self.grid_spacing, self.grid_spacing)
        xg, zg = np.meshgrid(xs, zs)
        points = np.column_stack([xg.ravel(), zg.ravel()])
        inside = MplPath(self._outline).contains_points(points)
        return points[inside]

    def _structural_state(
        self, beam: Beam, angle_deg: float, y: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
        """Return interpolated section properties and internal forces at ``y``."""
        angle = math.radians(angle_deg)
        mix = np.array([math.cos(angle), math.sin(angle)])
        bending = np.tensordot(mix, beam.bending, axes=1)
        places = self.section.places
        y_clamped = float(np.clip(y, places[0], places[-1]))

        if len(places) == 1:
            prev = idx = 0
            t = 0.0
        else:
            idx = int(np.searchsorted(places, y_clamped))
            idx = max(1, min(idx, len(places) - 1))
            prev = idx - 1
            denom = places[idx] - places[prev]
            denom = denom if denom > 0 else 1.0
            t = np.clip((y_clamped - places[prev]) / denom, 0.0, 1.0)

        centroid = self.section.centroids[prev] + t * (self.section.centroids[idx] - self.section.centroids[prev])
        softness = self.section.softness[prev] + t * (self.section.softness[idx] - self.section.softness[prev])
        area = self.section.areas[prev] + t * (self.section.areas[idx] - self.section.areas[prev])
        mx, mz, pull = (
            bending[prev, k] + t * (bending[idx, k] - bending[prev, k])
            for k in range(3)
        )
        return centroid, softness, float(area), float(mx), float(mz), float(pull)

    def _neutral_axis(
        self, centroid: np.ndarray, softness: np.ndarray,
        mx: float, mz: float, pull: float, area: float,
    ) -> np.ndarray | None:
        """Line where signed stress is zero inside the section bounding box."""
        a, b = softness @ [mx, mz]
        c = pull / area - a * centroid[0] - b * centroid[1]

        # Degenerate: no bending and no axial force, or bending about an axis
        # parallel to one side with the whole box on one side.
        if max(abs(a), abs(b)) < 1e-18:
            return None

        w, f = self.web / 2, self.flange / 2
        hits = []
        if abs(b) > 1e-18:
            for x in (-w, w):
                z = -(a * x + c) / b
                if -f - 1e-12 <= z <= f + 1e-12:
                    hits.append((x, z))
        if abs(a) > 1e-18:
            for z in (-f, f):
                x = -(b * z + c) / a
                if -w - 1e-12 <= x <= w + 1e-12:
                    hits.append((x, z))

        # Remove duplicates and keep the two ends of the segment inside the box.
        unique = []
        for p in hits:
            if not any(np.hypot(p[0] - q[0], p[1] - q[1]) < 1e-9 for q in unique):
                unique.append(p)
        if len(unique) >= 2:
            return np.array(unique[:2])
        return None


class SectionView(QWidget):
    """2-D matplotlib view of a single C-channel cross-section."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.inspector: SectionInspector | None = None
        self._mode = HeatmapMode.NORMAL_STRESS
        self._y_fraction = 0.5
        self._last_snapshot: SectionSnapshot | None = None
        self._inputs: Inputs | None = None
        self._beam: Beam | None = None
        self._angle_deg = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self.figure = Figure(figsize=(5.5, 4.5), tight_layout=True, facecolor=BACKGROUND)
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas, 1)

        control = QHBoxLayout()
        control.setSpacing(8)
        control.addWidget(QLabel("Position along arm"))
        self.setStyleSheet(f"background: {BACKGROUND};")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(int(self._y_fraction * 1000))
        self.slider.valueChanged.connect(self._slider_changed)
        control.addWidget(self.slider, 1)
        self.position_label = QLabel("50.0%")
        control.addWidget(self.position_label)
        layout.addLayout(control)

        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.ax = self.figure.add_subplot(111)

    def set_arm(self, arm: Arm | None) -> None:
        """Prepare the view for a new arm."""
        if arm is None:
            self.inspector = None
            self._clear("Import and run an arm to inspect a cross-section.")
            return
        # Results from the last arm don't belong on this one.
        self.inspector = SectionInspector(arm)
        self.clear()
        with self._slider_blocked():
            self.slider.setValue(int(self._y_fraction * 1000))

    def update_state(
        self, inputs: Inputs | None, beam: Beam | None, angle_deg: float,
        mode: HeatmapMode | None = None, y_fraction: float | None = None,
    ) -> None:
        """Refresh the view for new results, angle or display mode."""
        self._inputs = inputs
        self._beam = beam
        self._angle_deg = angle_deg
        if mode is not None:
            self._mode = mode
        if y_fraction is not None:
            self._y_fraction = y_fraction
            with self._slider_blocked():
                self.slider.setValue(int(self._y_fraction * 1000))
        self._update()

    def _slider_changed(self, value: int) -> None:
        self._y_fraction = value / 1000
        self._update()

    def _update(self) -> None:
        if self.inspector is None or self._inputs is None or self._beam is None:
            return
        length = self.arm["arm_length"]
        y = self._y_fraction * length
        snapshot = self.inspector.snapshot(self._inputs, self._beam, self._angle_deg, y)
        self._last_snapshot = snapshot
        self.position_label.setText(f"{self._y_fraction * 100:.1f}%")
        self._draw(snapshot)

    def _draw(self, snap: SectionSnapshot) -> None:
        ax = self._fresh_axes()

        if self._mode == HeatmapMode.NORMAL_STRESS:
            values, cmap, cbar_label = snap.stress, STRESS_CMAP, STRESS_TITLE
        elif self._mode == HeatmapMode.SIGNED_STRESS:
            values, cmap, cbar_label = snap.stress, SIGNED_CMAP, SIGNED_TITLE
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.where(
                    np.abs(snap.stress) > 0,
                    self._inputs.material["yield"] / np.abs(snap.stress),
                    np.inf,
                )
            cmap, cbar_label = SAFETY_CMAP, SAFETY_TITLE
        # The same colours and scale as the 3D heatmap. Only what is drawn changes.
        values, (vmin, vmax), capped = display_values(values, self._mode)

        tc = ax.tripcolor(
            snap.triangulation, values, cmap=cmap, shading="gouraud",
            vmin=vmin, vmax=vmax,
        )
        ax.plot(snap.outline[:, 0], snap.outline[:, 1], color=TEXT, linewidth=1.2)
        ax.plot(*snap.centroid, "+", color=TEXT, markersize=10, markeredgewidth=2, label="centroid")
        if snap.neutral_axis is not None:
            ax.plot(
                snap.neutral_axis[:, 0], snap.neutral_axis[:, 1],
                "--", color=TEXT, linewidth=1.2, label="σ = 0 (neutral axis)",
            )

        ax.set_title(f"Cross-section at Y = {snap.y * 1000:.1f} mm", color=TEXT)
        bar = self.figure.colorbar(tc, ax=ax, extend="max" if capped else "neither")
        bar.set_label(cbar_label, color=TEXT)
        bar.ax.tick_params(colors=QUIET)
        bar.outline.set_edgecolor(LINE)
        ax.legend(loc="center right", bbox_to_anchor=(-0.3, 0.5), fontsize="small",
                  facecolor=BACKGROUND, edgecolor=LINE, labelcolor=TEXT)

        max_mm = snap.max_point * 1000
        min_mm = snap.min_point * 1000
        self.info_label.setText(
            f"Tension peak {mpa(snap.max_stress)} at X {max_mm[0]:.1f}, Z {max_mm[1]:.1f} mm · "
            f"Compression peak {mpa(snap.min_stress)} at X {min_mm[0]:.1f}, Z {min_mm[1]:.1f} mm · "
            f"Centroid X {snap.centroid[0] * 1000:.1f}, Z {snap.centroid[1] * 1000:.1f} mm · "
            + ("Blue is low stress, not missing data." if self._mode == HeatmapMode.NORMAL_STRESS
               else "Red is tension (+), blue is compression (−)." if self._mode == HeatmapMode.SIGNED_STRESS
               else "Red is a low safety factor, blue a high one.")
        )

        self.canvas.draw()

    def _clear(self, message: str) -> None:
        ax = self._fresh_axes()
        ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", color=QUIET)
        self.canvas.draw()
        self.info_label.setText("")

    def _fresh_axes(self):
        """Return a new axes, removing any stale colorbars."""
        self.figure.clear()
        ax = self.figure.add_subplot(111, facecolor=BACKGROUND)
        ax.set_aspect("equal", adjustable="box")
        # The section is worked out in metres. The axes read in millimetres.
        in_mm = FuncFormatter(lambda value, _: f"{value * 1000:g}")
        ax.xaxis.set_major_formatter(in_mm)
        ax.yaxis.set_major_formatter(in_mm)
        ax.set_xlabel("X (mm)", color=QUIET)
        ax.set_ylabel("Z (mm)", color=QUIET)
        ax.tick_params(colors=QUIET)
        for spine in ax.spines.values():
            spine.set_color(LINE)
        return ax

    def _slider_blocked(self) -> QSignalBlocker:
        return QSignalBlocker(self.slider)

    def clear(self) -> None:
        """Keep the arm but remove stale result data from the view."""
        self._inputs = None
        self._beam = None
        self._last_snapshot = None
        self._clear("Run the simulation to inspect a cross-section.")

    @property
    def arm(self) -> Arm | None:
        return self.inspector.arm if self.inspector else None


def _leaves_outline(triangles: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """Which triangles reach outside the section, given as (n, 3, 2) corners inside it.

    Checking only the middle of each triangle misses thin ones that cut across an inside
    corner of the C-channel into its open side. A triangle with its corners inside stays
    inside unless one of its edges crosses the outline.
    """
    middle_out = ~MplPath(outline).contains_points(triangles.mean(axis=1))

    def turn(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Sign of the turn p -> q -> r: which side of p-q the point r is on."""
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                       - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))

    # Triangle edges on the first two axes, outline edges on the last. Touching isn't crossing,
    # so a triangle with a corner on the outline is kept.
    p, q = triangles[:, :, None], np.roll(triangles, -1, axis=1)[:, :, None]
    a, b = outline[:-1], outline[1:]
    crosses = (turn(p, q, a) * turn(p, q, b) < 0) & (turn(a, b, p) * turn(a, b, q) < 0)
    return middle_out | crosses.any(axis=(1, 2))
