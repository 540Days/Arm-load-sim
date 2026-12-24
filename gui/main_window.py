"""The main window: the left panel, the two tabs, and what each control does."""

import copy
import logging
import time
from collections import namedtuple
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QCloseEvent, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from gui.results_table import ResultsTable, VerdictBox
from gui.torque_chart import TorqueChart
from gui.viewport import VIEWS, Viewport
from reports.report_generator import write_report
from simulation.engine import LIMITATIONS, Inputs, assess, run_simulation, solve_beam
from simulation.geometry import (
    PIVOT_AXIS,
    SWING_PLANES,
    closest_on_arm,
    describe_arm,
    load_arm,
    plane_label,
    touches_arm,
)
from simulation.materials import MATERIALS
from simulation.motor_specs import DEFAULT_MOTOR, MOTORS, Motor
from visualisation.stress_heatmap import HeatmapMode, StressHeatmap

log = logging.getLogger(__name__)

# One finished run: the arm and inputs it used, and what came out.
Run = namedtuple("Run", "arm inputs poses assessment settings beam")

SWING_ENDS = ("0° level", "90° upright")
ROLL_ENDS = ("0°", "90° rolled")
OUT_OF_DATE = "Inputs changed. Press Run to update."
OFF_THE_ARM = (
    "Invalid joint placement: Neither the pivot nor the payload point is touching the arm. "
    "Move at least one joint onto the arm before running the simulation."
)


class Menu(QComboBox):
    """A menu the mouse wheel can't change, so scrolling the panel past it is safe."""

    def __init__(self) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()


class NumberBox(QDoubleSpinBox):
    """A number the mouse wheel changes only after you click into it."""

    def __init__(self) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class AngleBar(QFrame):
    """Arm angle | 0° level | slider | 90° upright | 30°"""

    changed = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("angleBar")
        title = QLabel("Arm angle")
        title.setStyleSheet("font-weight: 600;")
        self._start, self._end = QLabel(), QLabel()
        self._start.setProperty("quiet", True)
        self._end.setProperty("quiet", True)
        self.value = QLabel("0°")
        self.value.setStyleSheet("font-weight: 600;")
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.value.setFixedWidth(30)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Arm angle in degrees")
        self.slider.setRange(Inputs.START_ANGLE_DEG, Inputs.END_ANGLE_DEG)
        self.slider.setSingleStep(Inputs.ANGLE_STEP_DEG)
        self.slider.setPageStep(Inputs.TABLE_STEP_DEG)
        self.slider.valueChanged.connect(self._moved)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 3, 12, 3)
        layout.setSpacing(10)
        for widget in (title, self._start):
            layout.addWidget(widget)
        layout.addWidget(self.slider, 1)
        for widget in (self._end, self.value):
            layout.addWidget(widget)
        self.set_ends(SWING_ENDS)

    def set_ends(self, ends: tuple[str, str]) -> None:
        self._start.setText(ends[0])
        self._end.setText(ends[1])

    def set_angle(self, angle: int) -> None:
        with QSignalBlocker(self.slider):
            self.slider.setValue(angle)
        self.value.setText(f"{angle}°")

    def _moved(self, value: int) -> None:
        # The results come in 2 degree steps, so the arm moves in the same steps.
        self.changed.emit(Inputs.ANGLE_STEP_DEG * round(value / Inputs.ANGLE_STEP_DEG))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Arm Load Simulator")
        self.resize(1200, 750)

        self.arm = None
        self.run = None      # the last finished run
        self.angle = Inputs.START_ANGLE_DEG

        self._build_window()
        self.say("Ready")

    # -------------------- Building the window --------------------

    def _build_window(self) -> None:
        left = QWidget()
        left.setObjectName("left")
        column = QVBoxLayout(left)
        column.setContentsMargins(12, 12, 6, 12)
        column.setSpacing(9)
        for section in (self._motor_section(), self._import_section(), self._inputs_section(), self._report_section()):
            column.addWidget(section)
        column.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(322 + 12)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._model_tab(), "3D Model")
        self.tabs.addTab(self._results_tab(), "Results")

        page = QWidget()
        page.setObjectName("page")
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(scroll)
        holder = QVBoxLayout()
        holder.setContentsMargins(0, 12, 10, 8)
        holder.addWidget(self.tabs)
        row.addLayout(holder, 1)
        self.setCentralWidget(page)
        self._show_ends()

    def _motor_section(self) -> QGroupBox:
        box, form = _section("Motor")
        self.motor_choice = self._choice(form, "Motor", MOTORS)
        self.cartridge_choice = self._choice(form, "Cartridge")
        self._fill_cartridges()
        self.motor_choice.setCurrentText(DEFAULT_MOTOR.name)
        self.cartridge_choice.setCurrentText(DEFAULT_MOTOR.cartridge)
        self.motor_choice.currentIndexChanged.connect(self.on_motor_type_changed)
        self.cartridge_choice.currentIndexChanged.connect(self.on_motor_changed)
        return box

    def _import_section(self) -> QGroupBox:
        box, form = _section("1. Import arm")
        self.browse_button = QPushButton("Choose STL…")
        self.browse_button.clicked.connect(self.pick_stl)
        self.arm_info = QLabel("No arm imported yet.")
        self.arm_info.setProperty("quiet", True)
        self.arm_info.setWordWrap(True)
        form.addRow(self.browse_button)
        form.addRow(self.arm_info)

        points, points_form = _section("Mechanical Reference Points")
        points_form.setContentsMargins(9, 3, 9, 9)
        self.plane_choice = self._choice(points_form, "Arm swings in")
        for plane in SWING_PLANES:
            self.plane_choice.addItem(plane_label(plane), plane)
        self.pivot_boxes = [self._number(points_form, f"Pivot {axis}", " mm", low=-100000) for axis in "XYZ"]
        self.payload_boxes = [self._number(points_form, f"Payload {axis}", " mm", low=-100000) for axis in "XYZ"]
        form.addRow(points)

        self.plane_choice.currentIndexChanged.connect(self.on_plane_changed)
        for number in (*self.pivot_boxes, *self.payload_boxes):
            number.valueChanged.connect(self.on_inputs_changed)
        return box

    def _inputs_section(self) -> QGroupBox:
        box, form = _section("2. Inputs + run")
        self.material_choice = self._choice(form, "Material", MATERIALS)
        self.load_box = self._number(form, "Load at tip", " g", value=Inputs.LOAD_MASS * 1000, step=50)
        self.run_button = QPushButton("Run")
        self.run_button.setObjectName("run")
        self.run_button.clicked.connect(self.on_run)
        form.addRow(self.run_button)

        self.material_choice.currentIndexChanged.connect(self.on_inputs_changed)
        self.load_box.valueChanged.connect(self.on_inputs_changed)
        return box

    def _report_section(self) -> QGroupBox:
        box, form = _section("3. Report")
        self.report_button = QPushButton("Save report…")
        self.report_button.clicked.connect(self.on_save_report)
        form.addRow(self.report_button)
        return box

    def _model_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(9, 9, 9, 9)
        layout.setSpacing(8)

        self.viewport = Viewport()
        self.viewport.payload_moved.connect(self.on_payload_dragged)
        self.viewport.payload_dropped.connect(self.on_payload_dropped)
        layout.addWidget(self.viewport, 1)

        row = QHBoxLayout()
        row.setSpacing(4)
        self.view_buttons = {}
        for name in ("Fit", "Isometric", "Front", "Back", "Top", "Bottom", "Left", "Right"):
            button = QPushButton(name)
            if name == "Fit":
                button.clicked.connect(self.viewport.fit)
            else:
                button.clicked.connect(lambda _=False, name=name: self.viewport.look_from(VIEWS[name]))
            button.setProperty("compact", True)
            self.view_buttons[name] = button
            row.addWidget(button)
        row.addStretch()

        self.edges_checkbox = QCheckBox("Show mesh edges")
        self.edges_checkbox.toggled.connect(self.viewport.show_edges)
        self.cube_checkbox = QCheckBox("Show orientation widget")
        self.cube_checkbox.setChecked(True)
        self.cube_checkbox.toggled.connect(self.viewport.cube.setVisible)
        self.projection_checkbox = QCheckBox("Orthographic projection")
        self.projection_checkbox.toggled.connect(self.viewport.set_orthographic)
        for checkbox in (self.edges_checkbox, self.cube_checkbox, self.projection_checkbox):
            checkbox.setProperty("compact", True)
            row.addWidget(checkbox)

        self.heatmap_checkbox = QCheckBox("Show stress heatmap")
        self.heatmap_checkbox.setProperty("compact", True)
        self.heatmap_checkbox.toggled.connect(self.on_heatmap_toggled)
        self.heatmap_mode = Menu()
        self.heatmap_mode.addItem("Normal stress", HeatmapMode.NORMAL_STRESS)
        self.heatmap_mode.addItem("Safety factor", HeatmapMode.SAFETY_FACTOR)
        self.heatmap_mode.setEnabled(False)
        self.heatmap_mode.currentIndexChanged.connect(self.on_heatmap_mode_changed)
        row.addSpacing(12)
        row.addWidget(self.heatmap_checkbox)
        row.addWidget(self.heatmap_mode)
        layout.addLayout(row)

        self.model_angle = AngleBar()
        layout.addWidget(self.model_angle)
        self.model_angle.changed.connect(self.set_angle)
        self.model_angle.setEnabled(False)
        return tab

    def _results_tab(self) -> QWidget:
        self.motor_box, self.metal_box = VerdictBox("Motor"), VerdictBox("Metal")
        self.results_angle = AngleBar()
        self.results_angle.changed.connect(self.set_angle)
        self.chart = TorqueChart()
        self.table = ResultsTable()
        self.out_of_date = QLabel(OUT_OF_DATE)
        self.out_of_date.setObjectName("outOfDate")
        self.out_of_date.hide()

        chart_frame = QFrame()
        chart_frame.setObjectName("chartFrame")
        inside = QVBoxLayout(chart_frame)
        inside.setContentsMargins(2, 2, 2, 2)
        inside.addWidget(self.chart)

        verdicts = QHBoxLayout()
        verdicts.setSpacing(9)
        verdicts.addWidget(self.motor_box, 1)
        verdicts.addWidget(self.metal_box, 1)
        limits = QLabel(" ".join(LIMITATIONS))
        limits.setProperty("quiet", True)
        limits.setWordWrap(True)

        results = QWidget()
        layout = QVBoxLayout(results)
        layout.setContentsMargins(9, 9, 9, 9)
        layout.setSpacing(8)
        layout.addWidget(self.out_of_date)
        layout.addLayout(verdicts)
        layout.addWidget(self.results_angle)
        layout.addWidget(chart_frame, 1)
        layout.addWidget(self.table)
        layout.addWidget(limits)

        nothing = QLabel("No results yet. Import an arm, then press Run.")
        nothing.setProperty("quiet", True)
        nothing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.results_pages = QStackedWidget()
        self.results_pages.addWidget(nothing)
        self.results_pages.addWidget(results)
        return self.results_pages

    def _choice(self, form: QFormLayout, label: str, options: Iterable[str] = ()) -> QComboBox:
        box = Menu()
        box.addItems(list(options))
        box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(8)
        _add_row(form, label, box)
        return box

    def _number(
        self, form: QFormLayout, label: str, unit: str,
        value: float = 0.0, low: float = 0, high: float = 100000, step: float = 1,
    ) -> QDoubleSpinBox:
        box = NumberBox()
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setSuffix(unit)
        box.setValue(value)
        _add_row(form, label, box)
        return box

    def say(self, message: str) -> None:
        self.statusBar().showMessage(message)

    # -------------------- Reading the controls --------------------

    def motor(self) -> Motor:
        return MOTORS[self.motor_choice.currentText()][self.cartridge_choice.currentIndex()]

    def read_inputs(self) -> Inputs:
        """What the controls say now, in the units the sums use."""
        return Inputs(
            stl_path=self.arm["stl_path"] if self.arm else None,
            load_mass=self.load_box.value() / 1000,
            pivot_position=[box.value() / 1000 for box in self.pivot_boxes],
            payload_position=[box.value() / 1000 for box in self.payload_boxes],
            material=self.material_choice.currentText(),
            motor=self.motor(),
            swing_plane=self.plane_choice.currentData(),
        )

    def _settings(self) -> tuple:
        """Everything a run depends on, except the motor."""
        return (
            id(self.arm), self.load_box.value(), self.material_choice.currentText(), self.plane_choice.currentData(),
            *(box.value() for box in (*self.pivot_boxes, *self.payload_boxes)),
        )

    def results_are_current(self) -> bool:
        return self.run is not None and self.run.settings == self._settings()

    # -------------------- Motor --------------------

    def _fill_cartridges(self) -> None:
        motors = MOTORS[self.motor_choice.currentText()]
        with QSignalBlocker(self.cartridge_choice):
            self.cartridge_choice.clear()
            self.cartridge_choice.addItems([motor.cartridge for motor in motors])
        self.cartridge_choice.setEnabled(len(motors) > 1)

    def on_motor_type_changed(self) -> None:
        self._fill_cartridges()
        if DEFAULT_MOTOR in MOTORS[self.motor_choice.currentText()]:
            with QSignalBlocker(self.cartridge_choice):
                self.cartridge_choice.setCurrentText(DEFAULT_MOTOR.cartridge)
        self.on_motor_changed()

    def on_motor_changed(self) -> None:
        """The beam sums don't depend on the motor, so results update at once."""
        if self.run is None:
            return
        inputs = copy.copy(self.run.inputs)
        inputs.motor = self.motor()
        self.run = self.run._replace(inputs=inputs, assessment=assess(self.run.arm, inputs, self.run.poses))
        self.show_results()
        if self.results_are_current():
            self._say_verdicts()

    # -------------------- 1. Import arm --------------------

    def pick_stl(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose arm STL", "", "STL files (*.stl)")
        if path:
            self.import_arm(path)

    def import_arm(self, path: str | Path) -> None:
        self.say("Importing STL…")
        QApplication.processEvents()
        try:
            arm = load_arm(path)
            self.viewport.show_arm(arm)
        except Exception as error:
            log.exception("STL import failed")
            self.say("STL import failed.")
            QMessageBox.critical(self, "STL Import Error", str(error))
            return

        self.arm = arm
        name = self.arm_info.fontMetrics().elidedText(arm["stl_path"].name, Qt.TextElideMode.ElideMiddle, 270)
        self.arm_info.setText("\n".join([name, *describe_arm(arm)]))
        self.arm_info.setToolTip(arm["stl_path"].name)
        self.model_angle.setEnabled(True)

        # The payload starts on the metal at the end of the arm. The middle of the end can be
        # in the open side of a C-channel, which isn't on the arm.
        self._set_payload(closest_on_arm(arm, [0, arm["arm_length"], 0]))
        self.on_inputs_changed()
        self.viewport.open_view()
        self.say(f"Arm imported: {len(arm['faces']):,} triangles")

    # -------------------- Pivot, payload and load --------------------

    def _set_payload(self, place: ArrayLike) -> None:
        for box, value in zip(self.payload_boxes, place):
            with QSignalBlocker(box):
                box.setValue(float(value) * 1000)

    def on_inputs_changed(self) -> None:
        """Redraw the arm, and mark the results if they no longer match."""
        inputs = self.read_inputs()
        self.viewport.show_setup(inputs, self.angle)
        stale = self.run is not None and not self.results_are_current()

        self.out_of_date.setVisible(stale)
        self.heatmap_mode.setEnabled(self.heatmap_checkbox.isChecked() and self.run is not None and not stale)
        if stale:
            self.viewport.hide_heatmap()
        elif self.run is not None and self.heatmap_checkbox.isChecked():
            self.viewport.show_heatmap(
                self.run.inputs, self.run.beam, self.angle, self.heatmap_mode.currentData())
        self.say(OUT_OF_DATE if stale else "Ready")

    def on_heatmap_toggled(self, checked: bool) -> None:
        """Show or hide the structural stress heatmap on the 3D view."""
        self.heatmap_mode.setEnabled(checked and self.run is not None)
        if checked and self.run is not None:
            self.viewport.show_heatmap(
                self.run.inputs, self.run.beam, self.angle, self.heatmap_mode.currentData())
        else:
            self.viewport.hide_heatmap()

    def on_heatmap_mode_changed(self) -> None:
        """Switch between normal-stress and safety-factor colouring."""
        if self.heatmap_checkbox.isChecked() and self.run is not None:
            self.viewport.show_heatmap(
                self.run.inputs, self.run.beam, self.angle, self.heatmap_mode.currentData())

    def on_plane_changed(self) -> None:
        self._show_ends()
        self.on_inputs_changed()
        self.viewport.fit()

    def _show_ends(self) -> None:
        rolls = PIVOT_AXIS[self.plane_choice.currentData()] == "Y"
        self.model_angle.set_ends(ROLL_ENDS if rolls else SWING_ENDS)

    def on_payload_dragged(self, place: np.ndarray) -> None:
        self._set_payload(place)
        self.on_inputs_changed()
        x, y, z = (box.value() for box in self.payload_boxes)
        self.say(f"Payload position: X {x:.1f} mm, Y {y:.1f} mm, Z {z:.1f} mm")

    def on_payload_dropped(self) -> None:
        """Letting go of the sphere runs again, if there are results to refresh."""
        if self.run is not None and not self.results_are_current():
            self.on_run()

    # -------------------- Arm angle --------------------

    def set_angle(self, angle: int) -> None:
        """Swing the arm, and point at the same angle in the chart and table."""
        self.angle = angle
        self.model_angle.set_angle(angle)
        self.results_angle.set_angle(angle)
        if self.arm is not None:
            self.viewport.show_setup(self.read_inputs(), angle)
        if self.run is not None:
            self.chart.show_angle(angle)
            self.table.light_up(self.run.assessment.row_for(angle))
            if self.heatmap_checkbox.isChecked():
                self.viewport.show_heatmap(
                    self.run.inputs, self.run.beam, angle, self.heatmap_mode.currentData())

    # -------------------- 2. Inputs + run --------------------

    def on_run(self) -> None:
        if self.arm is None:
            QMessageBox.warning(self, "No arm imported", "Please import an STL file before running the simulation.")
            return
        inputs = self.read_inputs()
        if not any(touches_arm(self.arm, place) for place in (inputs.pivot_position, inputs.payload_on(self.arm))):
            self.say("Invalid joint placement.")
            QMessageBox.critical(self, "Invalid joint placement", OFF_THE_ARM)
            return
        self.say("Running simulation…")
        QApplication.processEvents()
        try:
            start = time.perf_counter()
            beam = solve_beam(self.arm, inputs)
            poses = run_simulation(self.arm, inputs, beam)
            assessment = assess(self.arm, inputs, poses)
            elapsed = time.perf_counter() - start
        except Exception as error:
            log.exception("Simulation failed")
            self.say("Simulation failed.")
            QMessageBox.critical(self, "Simulation Error", str(error))
            return

        self.run = Run(self.arm, inputs, poses, assessment, self._settings(), beam)
        self.show_results()
        self.heatmap_mode.setEnabled(self.heatmap_checkbox.isChecked())
        if self.heatmap_checkbox.isChecked():
            self.viewport.show_heatmap(inputs, beam, self.angle, self.heatmap_mode.currentData())
        self._say_verdicts(f"Solved {len(poses)} poses in {elapsed:.2f} seconds. ")

    def _say_verdicts(self, start: str = "") -> None:
        result = self.run.assessment
        self.say(f"{start}Motor: {result.motor.headline}. Metal: {result.metal.headline}.")

    def show_results(self) -> None:
        result = self.run.assessment
        rolls = PIVOT_AXIS[self.run.inputs.swing_plane] == "Y"
        ends = ROLL_ENDS if rolls else SWING_ENDS
        self.motor_box.show_verdict(result.motor)
        self.metal_box.show_verdict(result.metal)
        self.results_angle.set_ends(ends)
        self.chart.show_results(result, ends)
        self.chart.show_angle(self.angle)
        self.table.show_rows(result.rows)
        self.table.light_up(result.row_for(self.angle))
        self.out_of_date.setVisible(not self.results_are_current())
        self.results_pages.setCurrentIndex(1)

    # -------------------- 3. Report --------------------

    def on_save_report(self) -> None:
        if not self.results_are_current():
            message = (
                "There are no results to save yet. Press Run first." if self.run is None
                else "The inputs changed after the last run. Press Run, then save the report."
            )
            self.say(message)
            QMessageBox.information(self, "Press Run first", message)
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save report", "arm_report.md", "Markdown (*.md)")
        if not path:
            return
        try:
            write_report(path, self.run.arm, self.run.inputs, self.run.assessment)
            self.say(f"Saved report: {Path(path).name}")
        except Exception as error:
            log.exception("Report export failed")
            QMessageBox.critical(self, "Report Export Error", str(error))

    # -------------------- Closing --------------------

    def closeEvent(self, event: QCloseEvent) -> None:
        self.viewport.shut_down()
        event.accept()


def _section(title: str) -> tuple[QGroupBox, QFormLayout]:
    """A titled panel with a form inside."""
    box = QGroupBox(title)
    form = QFormLayout(box)
    form.setContentsMargins(11, 3, 11, 11)
    form.setHorizontalSpacing(10)
    form.setVerticalSpacing(5)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return box, form


def _add_row(form: QFormLayout, text: str, control: QWidget) -> None:
    """A label and its control. A shared least width keeps the controls in line."""
    label = QLabel(text)
    label.setMinimumWidth(68)
    label.setBuddy(control)
    control.setAccessibleName(text)
    form.addRow(label, control)
