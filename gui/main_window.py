"""The main window: a CAD-style workspace around the 3D view, and what each control does.

    top bar        file, model, material, loads, constraints, simulation and results controls
    workflow       01 Import → 02 Configure → 03 Simulate → 04 Results, and what to do next
    left panel     the model tree
    centre         the 3D view
    right panel    properties of whatever is selected, in the tree or the 3D view
    bottom panel   results, torque chart, cross-section and log
    status bar     model, units and whether the results match the settings
"""

import copy
import logging
import time
from collections import namedtuple
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from PySide6.QtCore import QSignalBlocker, Qt, QTime, Signal
from PySide6.QtGui import QCloseEvent, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from gui.results_table import ResultsTable, VerdictBox, summary_text
from gui.theme import ATTENTION, QUIET, STATUS
from gui.torque_chart import TorqueChart
from gui.viewport import VIEWS, Viewport
from gui.workspace import (
    APP_NAME,
    COMPLETE,
    IN_VIEW,
    IN_VIEW_NOTE,
    PENDING,
    PROGRESS,
    SETTING_NOTE,
    ModelTree,
    TopBar,
    WorkflowBar,
    panel_title,
)
from reports.report_generator import write_report
from simulation.engine import GRAVITY, LIMITATIONS, Inputs, assess, run_simulation, solve_beam
from simulation.geometry import (
    CONTACT_TOLERANCE,
    PIVOT_AXIS,
    SWING_PLANES,
    closest_on_arm,
    describe_arm,
    distance_to_arm,
    load_arm,
    plane_label,
    touches_arm,
)
from simulation.materials import MATERIALS
from simulation.motor_specs import DEFAULT_MOTOR, MOTORS, Motor
from visualisation.section_view import SectionView
from visualisation.stress_heatmap import HeatmapMode
from visualisation.units import gpa, grams, mm, mpa, newton_metres, newtons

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

# Where the simulation stands, for the status bar, the workflow steps and the hint beside them.
NO_MODEL = "Model not loaded"
INCOMPLETE = "Configuration incomplete"
READY = "Ready to simulate"
RUNNING = "Simulation running"
CURRENT = "Results up to date"
CHANGED = "Configuration changed — rerun simulation"
FAILED = "Simulation failed"
GUIDANCE = {
    NO_MODEL: "Import an STL file to begin: File › Import STL.",
    INCOMPLETE: "Move the pivot or the payload onto the arm. Select either one in the model tree to edit it.",
    READY: "Check the pivot, payload, material and motor in the properties panel, then press Run.",
    RUNNING: "Solving the beam model…",
    CURRENT: "Results are up to date. See the results panel below.",
    CHANGED: "Settings changed since the last run, so the results below are out of date. Press Run.",
    FAILED: "The last run failed. See the Log tab for details.",
}
STATE_COLOURS = {
    NO_MODEL: QUIET, INCOMPLETE: ATTENTION[1], READY: QUIET, RUNNING: "#4C9AFF",
    CURRENT: STATUS["Pass"][2], CHANGED: ATTENTION[1], FAILED: STATUS["Fail"][2],
}
UNITS = "Units: mm · g · N · N·m · MPa"

TITLES = {
    "assembly": "Assembly", "arm": "Arm member", "pivot": "Shoulder pivot",
    "motor": "Drive motor", "payload": "Payload", "material": "Material",
}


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
        self.setWindowTitle(APP_NAME.title())
        self.resize(1440, 900)

        self.arm = None
        self.run = None        # the last finished run
        self.angle = Inputs.START_ANGLE_DEG
        self.selected = "assembly"
        self._running = False
        self._failed = False
        self._gaps = (np.inf, np.inf)   # how far the pivot and the payload are from the metal, in metres

        self._build_window()
        self.select("assembly")
        self._refresh_state()
        self.say("Ready")

    # -------------------- Building the window --------------------

    def _build_window(self) -> None:
        # Built first: the panels and the top bar hold its controls.
        self.viewport = Viewport()
        self.viewport.payload_moved.connect(self.on_payload_dragged)
        self.viewport.payload_dropped.connect(self.on_payload_dropped)
        self.viewport.picked.connect(self._picked)

        self._build_properties()
        self._build_top()
        self.setCentralWidget(self._centre())

        self.tree = ModelTree()
        self.tree.selected.connect(self.select)
        self.results_tabs = self._bottom_panel()
        for corner, area in (
            (Qt.Corner.TopLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea),
            (Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.BottomDockWidgetArea),
            (Qt.Corner.TopRightCorner, Qt.DockWidgetArea.RightDockWidgetArea),
            (Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.BottomDockWidgetArea),
        ):
            self.setCorner(corner, area)
        left = self._dock("Model tree", self.tree, Qt.DockWidgetArea.LeftDockWidgetArea)
        right = self._dock("Properties", self.properties, Qt.DockWidgetArea.RightDockWidgetArea)
        bottom = self._dock("Analysis output", self.results_tabs, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.resizeDocks([left, right], [220, 330], Qt.Orientation.Horizontal)
        self.resizeDocks([bottom], [290], Qt.Orientation.Vertical)

        self.model_label, self.units_label, self.state_label = QLabel(), QLabel(UNITS), QLabel()
        for label in (self.model_label, self.units_label, self.state_label):
            self.statusBar().addPermanentWidget(label)
        self._show_ends()

    def _dock(self, title: str, body: QWidget, area: Qt.DockWidgetArea) -> QDockWidget:
        """A side or bottom panel. It can be resized by dragging its edge, but not closed or floated."""
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        dock.setTitleBarWidget(panel_title(title))
        dock.setWidget(body)
        self.addDockWidget(area, dock)
        return dock

    def _tool(self, text: str, tip: str, slot: object) -> QPushButton:
        button = QPushButton(text)
        button.setProperty("compact", True)
        button.setToolTip(tip)
        button.clicked.connect(slot)
        return button

    def _build_top(self) -> None:
        bar = TopBar()
        self.browse_button = self._tool("Import STL…", "Load the arm from an STL file.", self.pick_stl)
        self.report_button = self._tool(
            "Export report…", "Save the current results as a Markdown report.", self.on_save_report)
        self.run_button = self._tool("Run", "Solve the arm from level to upright with the current settings.", self.on_run)
        self.run_button.setObjectName("run")

        def show(key: str) -> object:
            return lambda: self.select(key)

        self.heatmap_checkbox = QCheckBox("Stress heatmap")
        self.heatmap_checkbox.setProperty("compact", True)
        self.heatmap_checkbox.setToolTip("Colour the arm by the stress of the last run, at the angle shown.")
        self.heatmap_checkbox.toggled.connect(self.on_heatmap_toggled)
        self.heatmap_mode = Menu()
        self.heatmap_mode.setAccessibleName("Heatmap shows")
        self.heatmap_mode.addItem("Stress", HeatmapMode.NORMAL_STRESS)
        self.heatmap_mode.addItem("Safety factor", HeatmapMode.SAFETY_FACTOR)
        self.heatmap_mode.setEnabled(False)
        self.heatmap_mode.setFixedWidth(130)
        self.heatmap_mode.currentIndexChanged.connect(self.on_heatmap_mode_changed)

        bar.add_group("File", [self.browse_button, self.report_button])
        bar.add_group("Model", [self._tool("Arm member", "Geometry and cross-section of the arm.", show("arm"))])
        bar.add_group("Material", [self._tool("Material", "The metal or plastic of the arm.", show("material"))])
        bar.add_group("Loads", [self._tool("Payload", "Mass and position of the payload.", show("payload"))])
        bar.add_group("Constraints", [
            self._tool("Pivot", "Where the arm turns, and which way.", show("pivot")),
            self._tool("Motor", "The motor that drives the pivot.", show("motor")),
        ])
        bar.add_group("Simulation", [
            self.run_button,
            self._tool("Settings", "Settings that apply to the whole analysis.", show("assembly")),
        ])
        bar.add_group("Results", [
            self.heatmap_checkbox, self.heatmap_mode,
            self._tool("Results panel", "Show the results table.", self.show_results_panel),
        ])
        bar.finish()

        self.workflow = WorkflowBar()
        self.workflow.step_clicked.connect(self.on_step_clicked)
        top = QWidget()
        column = QVBoxLayout(top)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(bar)
        column.addWidget(self.workflow)
        self.setMenuWidget(top)

    def _centre(self) -> QWidget:
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.setSpacing(6)
        layout.addWidget(self.viewport, 1)

        row = QHBoxLayout()
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(4)
        self.view_buttons = {}
        tips = {
            "Fit": "Centre the arm and fill the view with it.",
            "Reset": "Back to the opening view, in perspective, with the whole swing in the picture.",
            "Isometric": "Look from a corner.",
        }
        for name in ("Fit", "Reset", "Isometric", "Front", "Back", "Top", "Bottom", "Left", "Right"):
            button = QPushButton(name)
            button.setToolTip(tips.get(name, f"Orthographic {name.lower()} view, square to the room's axes."))
            if name == "Fit":
                button.clicked.connect(lambda: self.viewport.fit())
            elif name == "Reset":
                button.clicked.connect(self.viewport.reset_camera)
            else:
                button.clicked.connect(lambda _=False, name=name: self.viewport.look_from(VIEWS[name]))
            button.setProperty("compact", True)
            self.view_buttons[name] = button
            row.addWidget(button)
        row.addStretch()

        self.edges_checkbox = QCheckBox("Mesh edges")
        self.edges_checkbox.toggled.connect(self.viewport.show_edges)
        self.cube_checkbox = QCheckBox("Orientation widget")
        self.cube_checkbox.setChecked(True)
        self.cube_checkbox.toggled.connect(self.viewport.cube.setVisible)
        self.projection_checkbox = QCheckBox("Orthographic")
        self.projection_checkbox.toggled.connect(self.viewport.set_orthographic)
        self.viewport.projection_changed.connect(self._show_projection)
        self.guides_checkbox = QCheckBox("Grid and axes")
        self.guides_checkbox.setToolTip("The floor grid under the swing and the X, Y, Z arrows at the pivot.")
        self.guides_checkbox.setChecked(True)
        self.guides_checkbox.toggled.connect(self.viewport.show_guides)
        for checkbox in (self.edges_checkbox, self.guides_checkbox, self.cube_checkbox, self.projection_checkbox):
            checkbox.setProperty("compact", True)
            row.addWidget(checkbox)
        layout.addLayout(row)

        self.model_angle = AngleBar()
        self.model_angle.changed.connect(self.set_angle)
        self.model_angle.setEnabled(False)
        holder = QHBoxLayout()
        holder.setContentsMargins(8, 0, 8, 0)
        holder.addWidget(self.model_angle)
        layout.addLayout(holder)
        return page

    # -------------------- Properties panel --------------------

    def _build_properties(self) -> None:
        """One page for each thing in the model tree. Only the page for what is selected shows."""
        self.pages = {}
        self.property_pages = QStackedWidget()

        # Assembly: settings for the whole analysis.
        page = self._page("assembly", "Settings for the whole model and analysis.")
        box, form = _section("Model")
        self.arm_info = QLabel("No arm imported yet.")
        self.arm_info.setProperty("quiet", True)
        self.arm_info.setWordWrap(True)
        form.addRow(self.arm_info)
        page.addWidget(box)
        box, form = _section("Analysis settings (fixed)")
        for label, value in (
            ("Arm sweep", f"{Inputs.START_ANGLE_DEG}° to {Inputs.END_ANGLE_DEG}°"),
            ("Solved every", f"{Inputs.ANGLE_STEP_DEG}°"),
            ("Table every", f"{Inputs.TABLE_STEP_DEG}°, plus the motor's exact limit"),
            ("Gravity", f"{GRAVITY} m/s²"),
            ("Extra gearing", f"{Inputs.GEAR_RATIO:g} : 1 (none)"),
            ("Contact tolerance", f"{CONTACT_TOLERANCE * 1000:g} mm"),
        ):
            self._info(form, label).setText(value)
        page.addWidget(box)
        box, form = _section("Limitations")
        limits = QLabel(" ".join(LIMITATIONS))
        limits.setProperty("quiet", True)
        limits.setWordWrap(True)
        form.addRow(limits)
        page.addWidget(box)

        # Arm member: what was read from the STL.
        page = self._page("arm", IN_VIEW_NOTE)
        box, form = _section("Geometry")
        self.arm_values = {
            name: self._info(form, name)
            for name in ("File", "Length (Y)", "Width (X)", "Depth (Z)", "Wall thickness", "Mass")
        }
        page.addWidget(box)
        box, form = _section("Cross-section, averaged along the arm")
        for name in ("Area", "I, bending along X", "I, bending along Z"):
            self.arm_values[name] = self._info(form, name)
        page.addWidget(box)
        box, form = _section("Material")
        self.arm_material = QPushButton()
        self.arm_material.setProperty("link", True)
        self.arm_material.setToolTip("Change the material")
        self.arm_material.clicked.connect(lambda: self.select("material"))
        _add_row(form, "Material", self.arm_material)
        self.arm_values["Yield strength"] = self._info(form, "Yield strength")
        page.addWidget(box)

        # Shoulder pivot.
        page = self._page("pivot", IN_VIEW_NOTE)
        box, form = _section("Position")
        self.pivot_boxes = [self._number(form, f"Pivot {axis}", " mm", low=-100000) for axis in "XYZ"]
        self.pivot_contact = self._info(form, "Contact")
        page.addWidget(box)
        box, form = _section("Rotation")
        self.plane_choice = self._choice(form, "Arm swings in")
        for plane in SWING_PLANES:
            self.plane_choice.addItem(plane_label(plane), plane)
        self.pivot_axis = self._info(form, "Rotation axis")
        page.addWidget(box)
        box, form = _section("Drive")
        self.pivot_motor = QPushButton()
        self.pivot_motor.setProperty("link", True)
        self.pivot_motor.setToolTip("Change the motor")
        self.pivot_motor.clicked.connect(lambda: self.select("motor"))
        _add_row(form, "Motor", self.pivot_motor)
        page.addWidget(box)

        # Drive motor.
        page = self._page("motor", SETTING_NOTE)
        box, form = _section("Motor")
        self.motor_choice = self._choice(form, "Motor", MOTORS)
        self.cartridge_choice = self._choice(form, "Cartridge")
        self._fill_cartridges()
        self.motor_choice.setCurrentText(DEFAULT_MOTOR.name)
        self.cartridge_choice.setCurrentText(DEFAULT_MOTOR.cartridge)
        page.addWidget(box)
        box, form = _section("Ratings at the output")
        self.motor_values = {
            name: self._info(form, name)
            for name in ("Stall torque", "Top speed", "Full speed up to", "Gear ratio", "Source")
        }
        page.addWidget(box)

        # Payload.
        page = self._page("payload", IN_VIEW_NOTE)
        box, form = _section("Load")
        self.load_box = self._number(form, "Mass", " g", value=Inputs.LOAD_MASS * 1000, step=50)
        self.payload_weight = self._info(form, "Weight")
        page.addWidget(box)
        box, form = _section("Position")
        self.payload_boxes = [self._number(form, f"Payload {axis}", " mm", low=-100000) for axis in "XYZ"]
        self.payload_contact = self._info(form, "Contact")
        page.addWidget(box)

        # Material.
        page = self._page("material", SETTING_NOTE)
        box, form = _section("Material")
        self.material_choice = self._choice(form, "Material", MATERIALS)
        self._info(form, "Assigned to").setText("Arm member (the only member in this model)")
        page.addWidget(box)
        box, form = _section("Properties")
        self.material_values = {
            name: self._info(form, name)
            for name in ("Yield strength", "Young's modulus", "Shear modulus", "Poisson's ratio", "Density")
        }
        page.addWidget(box)

        for page in self.pages.values():
            page.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(self.property_pages)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.properties = scroll

        self.motor_choice.currentIndexChanged.connect(self.on_motor_type_changed)
        self.cartridge_choice.currentIndexChanged.connect(self.on_motor_changed)
        self.plane_choice.currentIndexChanged.connect(self.on_plane_changed)
        self.material_choice.currentIndexChanged.connect(self.on_inputs_changed)
        self.load_box.valueChanged.connect(self.on_inputs_changed)
        for number in (*self.pivot_boxes, *self.payload_boxes):
            number.valueChanged.connect(self.on_inputs_changed)

    def _page(self, key: str, note: str) -> QVBoxLayout:
        page = QWidget()
        page.setObjectName("dockBody")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(0)
        title = QLabel(TITLES[key])
        title.setStyleSheet("font-size: 15px; font-weight: 600; padding: 0 11px;")
        kind = QLabel(note)
        kind.setProperty("quiet", True)
        kind.setWordWrap(True)
        kind.setStyleSheet("font-size: 12px; padding: 2px 11px 10px 11px;")
        layout.addWidget(title)
        layout.addWidget(kind)
        self.property_pages.addWidget(page)
        self.pages[key] = layout
        return layout

    def _info(self, form: QFormLayout, label: str) -> QLabel:
        """A value that can be read but not edited."""
        value = QLabel("–")
        value.setWordWrap(True)
        value.setTextFormat(Qt.TextFormat.RichText)
        _add_row(form, label, value)
        return value

    # -------------------- Bottom panel --------------------

    def _bottom_panel(self) -> QTabWidget:
        self.motor_box, self.metal_box = VerdictBox("Motor"), VerdictBox("Metal")
        self.results_angle = AngleBar()
        self.results_angle.changed.connect(self.set_angle)
        self.chart = TorqueChart()
        self.table = ResultsTable()
        self.out_of_date = QLabel(OUT_OF_DATE)
        self.out_of_date.setObjectName("outOfDate")
        self.out_of_date.setWordWrap(True)
        self.out_of_date.hide()
        self.summary = QLabel()
        self.summary.setObjectName("summary")
        self.summary.setWordWrap(True)

        side = QVBoxLayout()
        side.setSpacing(8)
        side.addWidget(self.motor_box)
        side.addWidget(self.metal_box)
        side.addStretch()
        verdicts = QWidget()
        verdicts.setLayout(side)
        verdicts.setFixedWidth(270)
        side.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(verdicts)
        row.addWidget(self.table, 1, Qt.AlignmentFlag.AlignTop)

        results = QWidget()
        layout = QVBoxLayout(results)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)
        layout.addWidget(self.out_of_date)
        layout.addWidget(self.summary)
        layout.addLayout(row, 1)

        nothing = QLabel("No results yet. Import an arm, then press Run.")
        nothing.setProperty("quiet", True)
        nothing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.results_pages = QStackedWidget()
        self.results_pages.addWidget(nothing)
        self.results_pages.addWidget(results)

        chart_tab = QWidget()
        inside = QVBoxLayout(chart_tab)
        inside.setContentsMargins(10, 8, 10, 8)
        inside.setSpacing(6)
        inside.addWidget(self.chart, 1)
        inside.addWidget(self.results_angle)
        self.chart_tab = chart_tab

        self.section_view = SectionView()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setAccessibleName("Log")

        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(self.results_pages, "Results")
        tabs.addTab(chart_tab, "Torque chart")
        tabs.addTab(self.section_view, "Cross-section")
        tabs.addTab(self.log_view, "Log")
        tabs.currentChanged.connect(lambda _: self._refresh_section())
        return tabs

    # -------------------- Small helpers --------------------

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

    def log(self, message: str) -> None:
        """Keep a line in the Log tab, for things worth looking back at."""
        self.log_view.appendPlainText(f"{QTime.currentTime().toString('HH:mm:ss')}  {message}")

    # -------------------- Selection --------------------

    def select(self, key: str) -> None:
        """Show this part's properties, and mark it in the tree and the 3D view."""
        self.selected = key
        self.tree.select(key)
        self.property_pages.setCurrentWidget(self.pages[key].parentWidget())
        self.viewport.set_selected(key if key in IN_VIEW else None)

    def _picked(self, key: str | None) -> None:
        """A click in the 3D view: on a part selects it, anywhere else selects nothing."""
        self.select(key or "assembly")

    def show_results_panel(self) -> None:
        self.results_tabs.setCurrentWidget(self.results_pages)

    def on_step_clicked(self, step: int) -> None:
        """Go to the part of the window where that step is done."""
        if step == 0:
            self.pick_stl() if self.arm is None else self.select("arm")
        elif step == 1:
            pivot_on = self._gaps[0] <= CONTACT_TOLERANCE
            self.select("payload" if pivot_on or self.selected == "pivot" else "pivot")
        elif step == 2:
            self.select("assembly")
            self.run_button.setFocus()
        else:
            self.show_results_panel()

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

    # -------------------- Where things stand --------------------

    def sim_state(self) -> str:
        if self.arm is None:
            return NO_MODEL
        if self._running:
            return RUNNING
        if self._failed:
            return FAILED
        if min(self._gaps) > CONTACT_TOLERANCE:
            return INCOMPLETE
        if self.run is None:
            return READY
        return CURRENT if self.results_are_current() else CHANGED

    def _refresh_state(self) -> None:
        """Bring the status bar, the workflow steps and the hint up to date."""
        state = self.sim_state()
        colour = STATE_COLOURS[state]
        self.state_label.setText(f"<span style='color:{colour}'>●</span>&nbsp; {state}")
        self.state_label.setAccessibleName(state)
        self.model_label.setText(f"Model: {self.arm['stl_path'].name}" if self.arm else "Model: none")

        configured = self.arm is not None and min(self._gaps) <= CONTACT_TOLERANCE
        current = state == CURRENT
        stale_note = "The last results don't match the current settings." if self.run else "Not run yet."
        if state == FAILED:
            stale_note = "The last run failed. See the Log tab."
        self.workflow.show_states(
            [
                COMPLETE if self.arm else PENDING,
                PENDING if self.arm is None else COMPLETE if configured else PROGRESS,
                PROGRESS if state == RUNNING else COMPLETE if current else PENDING,
                COMPLETE if current else PENDING,
            ],
            [
                f"Loaded {self.arm['stl_path'].name}." if self.arm else "Import an STL file of the arm.",
                "The pivot or the payload touches the arm." if configured
                else "Move the pivot or the payload onto the arm." if self.arm else "Import an arm first.",
                "The results match the current settings." if current else stale_note,
                "Results are available below." if current
                else "Showing out-of-date results." if self.run else "No results yet.",
            ],
        )
        hint = GUIDANCE[state]
        if state == FAILED and self.run is not None:
            hint += " The earlier results are kept, marked out of date."
        self.workflow.guidance.setText(hint)

        if self.run is not None and not self.results_are_current():
            self.out_of_date.setText(
                "The last run failed, so these results are from an earlier run and don't match the "
                "current settings. Press Run to try again." if self._failed
                else "These results are out of date: the settings changed after the last run. Press Run to update."
            )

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
        self._show_motor()
        if self.run is None:
            return
        inputs = copy.copy(self.run.inputs)
        inputs.motor = self.motor()
        self.run = self.run._replace(inputs=inputs, assessment=assess(self.run.arm, inputs, self.run.poses))
        self.show_results()
        if self.results_are_current():
            self._say_verdicts()
        self._refresh_state()

    def _show_motor(self) -> None:
        motor = self.motor()
        values = self.motor_values
        estimated = _note("read off VEX's graph") if motor.torque_from_graph else _note("printed by VEX")
        values["Stall torque"].setText(f"{newton_metres(motor.stall_torque)} {estimated}")
        values["Top speed"].setText(f"{motor.top_speed:.0f} rpm")
        values["Full speed up to"].setText(
            f"{motor.full_speed_load * 100:.0f}% of stall torque {_note('read off VEX graph')}")
        values["Gear ratio"].setText(f"{Inputs.GEAR_RATIO:g} : 1 {_note('fixed, no extra gearing')}")
        values["Source"].setText(f"<a href='{motor.source}' style='color:#4C9AFF'>VEX knowledge base</a>")
        values["Source"].setOpenExternalLinks(True)
        self.pivot_motor.setText(f"{motor.label}  ›")
        self.tree.set_text("motor", f"Drive motor · {motor.name}")

    # -------------------- Import --------------------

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
            self.log(f"STL import failed: {error}")
            QMessageBox.critical(self, "STL Import Error", str(error))
            return

        self.arm = arm
        self._failed = False
        self.arm_info.setText("\n".join([arm["stl_path"].name, *describe_arm(arm)]))
        self.arm_info.setToolTip(arm["stl_path"].name)
        self.model_angle.setEnabled(True)
        self.section_view.set_arm(arm)
        self.tree.set_text("arm", f"Arm member · {arm['stl_path'].stem}")

        # The payload starts on the metal at the end of the arm. The middle of the end can be
        # in the open side of a C-channel, which isn't on the arm.
        self._set_payload(closest_on_arm(arm, [0, arm["arm_length"], 0]))
        self.on_inputs_changed()
        self.viewport.open_view()
        self.say(f"Arm imported: {len(arm['faces']):,} triangles")
        self.log(f"Imported {arm['stl_path'].name}: {len(arm['faces']):,} triangles.")
        if self.run is None:
            self.select("arm")

    def _show_arm(self) -> None:
        """The arm member's properties: what was read from the STL, and its material."""
        material = MATERIALS[self.material_choice.currentText()]
        self.arm_material.setText(f"{self.material_choice.currentText()}  ›")
        self.arm_values["Yield strength"].setText(_yield_text(material))
        if self.arm is None:
            return
        arm, values = self.arm, self.arm_values
        stiffness = arm["section"].average()
        values["File"].setText(arm["stl_path"].name)
        values["Length (Y)"].setText(mm(arm["arm_length"]))
        values["Width (X)"].setText(mm(arm["width"]))
        values["Depth (Z)"].setText(mm(arm["depth"]))
        wall = mm(arm["section"].wall, 2)
        values["Wall thickness"].setText(
            f"{wall} {_note('measured from the model')}" if arm["solid"]
            else f"{wall} {_note('assumed: the model is not one clean solid')}")
        values["Mass"].setText(grams(arm["volume"] * material["density"]))
        rough = "" if arm["solid"] else f" {_note('estimated')}"
        values["Area"].setText(f"{stiffness.area * 1e6:.1f} mm²{rough}")
        values["I, bending along X"].setText(f"{stiffness.upright_I * 1e12:,.0f} mm⁴{rough}")
        values["I, bending along Z"].setText(f"{stiffness.flat_I * 1e12:,.0f} mm⁴{rough}")

    def _show_material(self) -> None:
        name = self.material_choice.currentText()
        material, values = MATERIALS[name], self.material_values
        values["Yield strength"].setText(_yield_text(material))
        values["Young's modulus"].setText(gpa(material["E"]))
        values["Shear modulus"].setText(gpa(material["G"]))
        values["Poisson's ratio"].setText(f"{material['nu']:g}")
        values["Density"].setText(f"{material['density']:,} kg/m³")
        self.tree.set_text("material", f"Material · {name}")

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
        self._failed = False

        self._show_arm()
        self._show_material()
        self._show_motor()
        self._show_contact(inputs)
        self.payload_weight.setText(f"{newtons(inputs.load_mass * GRAVITY)}, straight down")
        self.pivot_axis.setText(f"{PIVOT_AXIS[inputs.swing_plane]} axis, through the pivot")

        self.out_of_date.setVisible(stale)
        self.heatmap_mode.setEnabled(self.heatmap_checkbox.isChecked() and self.run is not None and not stale)
        if stale:
            self.viewport.hide_heatmap()
        elif self.run is not None and self.heatmap_checkbox.isChecked():
            self.viewport.show_heatmap(
                self.run.inputs, self.run.beam, self.angle, self.heatmap_mode.currentData())
        self._refresh_section()
        self.say(OUT_OF_DATE if stale else "Ready")
        self._refresh_state()

    def _show_contact(self, inputs: Inputs) -> None:
        """Say whether the pivot and the payload touch the arm's metal."""
        if self.arm is None:
            self._gaps = (np.inf, np.inf)
            for label in (self.pivot_contact, self.payload_contact):
                label.setText(_note("no arm imported"))
            return
        self._gaps = tuple(distance_to_arm(self.arm, p) for p in (inputs.pivot_position, inputs.payload_on(self.arm)))
        for label, gap in zip((self.pivot_contact, self.payload_contact), self._gaps):
            if gap <= CONTACT_TOLERANCE:
                label.setText(f"<span style='color:{STATUS['Pass'][2]}'>On the arm</span>")
            else:
                label.setText(f"<span style='color:{ATTENTION[1]}'>Off the arm, {gap * 1000:.1f} mm from the metal</span>")

    def on_heatmap_toggled(self, checked: bool) -> None:
        """Show or hide the structural stress heatmap on the 3D view."""
        current = self.results_are_current()
        self.heatmap_mode.setEnabled(checked and self.run is not None and current)
        if checked and self.run is not None and current:
            self.viewport.show_heatmap(
                self.run.inputs, self.run.beam, self.angle, self.heatmap_mode.currentData())
        else:
            self.viewport.hide_heatmap()
            if checked:
                self.say("The heatmap shows once there are up-to-date results. Press Run.")

    def on_heatmap_mode_changed(self) -> None:
        """Switch between stress and safety-factor colouring."""
        if self.heatmap_checkbox.isChecked() and self.results_are_current():
            self.viewport.show_heatmap(
                self.run.inputs, self.run.beam, self.angle, self.heatmap_mode.currentData())
        self._refresh_section()

    def _show_projection(self, orthographic: bool) -> None:
        with QSignalBlocker(self.projection_checkbox):
            self.projection_checkbox.setChecked(orthographic)

    def on_plane_changed(self) -> None:
        self._show_ends()
        self.on_inputs_changed()
        self.viewport.fit(whole_swing=True)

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
            if self.heatmap_checkbox.isChecked() and self.results_are_current():
                self.viewport.show_heatmap(
                    self.run.inputs, self.run.beam, angle, self.heatmap_mode.currentData())
            self._refresh_section()

    def _refresh_section(self) -> None:
        """Draw the cross-section for current results only, and only while its tab is open."""
        if self.results_tabs.currentWidget() is not self.section_view:
            return
        if self.results_are_current():
            self.section_view.update_state(
                self.run.inputs, self.run.beam, self.angle, mode=self.heatmap_mode.currentData())
        elif self.section_view._inputs is not None or self.section_view._last_snapshot is not None:
            self.section_view.clear()

    # -------------------- Run --------------------

    def on_run(self) -> None:
        if self.arm is None:
            QMessageBox.warning(self, "No arm imported", "Please import an STL file before running the simulation.")
            return
        inputs = self.read_inputs()
        if not any(touches_arm(self.arm, place) for place in (inputs.pivot_position, inputs.payload_on(self.arm))):
            self.say("Invalid joint placement.")
            self.log("Run refused: neither the pivot nor the payload touches the arm.")
            QMessageBox.critical(self, "Invalid joint placement", OFF_THE_ARM)
            return
        self._running, self._failed = True, False
        self._refresh_state()
        self.say("Running simulation…")
        QApplication.processEvents()
        try:
            start = time.perf_counter()
            beam = solve_beam(self.arm, inputs)
            poses = run_simulation(self.arm, inputs, beam)
            assessment = assess(self.arm, inputs, poses)
            elapsed = time.perf_counter() - start
        except Exception as error:
            # The last good results stay, and are marked as not matching the settings.
            log.exception("Simulation failed")
            self._running, self._failed = False, True
            self.say("Simulation failed.")
            self.log(f"Simulation failed: {error}")
            self._refresh_state()
            QMessageBox.critical(self, "Simulation Error", str(error))
            return

        self._running = False
        self.run = Run(self.arm, inputs, poses, assessment, self._settings(), beam)
        self.show_results()
        self.heatmap_mode.setEnabled(self.heatmap_checkbox.isChecked())
        if self.heatmap_checkbox.isChecked():
            self.viewport.show_heatmap(inputs, beam, self.angle, self.heatmap_mode.currentData())
        if self.results_tabs.currentWidget() is self.log_view:
            self.show_results_panel()
        self._refresh_section()
        self._say_verdicts(f"Solved {len(poses)} poses in {elapsed:.2f} seconds. ")
        self.log(f"Solved {len(poses)} poses in {elapsed:.2f} s. {summary_text(assessment)}")
        self._refresh_state()

    def _say_verdicts(self, start: str = "") -> None:
        result = self.run.assessment
        self.say(f"{start}Motor: {result.motor.headline}. Metal: {result.metal.headline}.")

    def show_results(self) -> None:
        result = self.run.assessment
        rolls = PIVOT_AXIS[self.run.inputs.swing_plane] == "Y"
        ends = ROLL_ENDS if rolls else SWING_ENDS
        self.motor_box.show_verdict(result.motor)
        self.metal_box.show_verdict(result.metal)
        self.summary.setText(summary_text(result))
        self.results_angle.set_ends(ends)
        self.chart.show_results(result, ends)
        self.chart.show_angle(self.angle)
        self.table.show_rows(result.rows)
        self.table.light_up(result.row_for(self.angle))
        self.out_of_date.setVisible(not self.results_are_current())
        self.results_pages.setCurrentIndex(1)

    # -------------------- Report --------------------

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
            self.log(f"Saved report to {path}.")
        except Exception as error:
            log.exception("Report export failed")
            self.log(f"Report export failed: {error}")
            QMessageBox.critical(self, "Report Export Error", str(error))

    # -------------------- Closing --------------------

    def closeEvent(self, event: QCloseEvent) -> None:
        self.viewport.shut_down()
        event.accept()


def _note(text: str) -> str:
    """A quiet remark after a value, such as where it came from."""
    return f"<span style='color:{QUIET}'>· {text}</span>"


def _yield_text(material: dict) -> str:
    text = mpa(material["yield"])
    return f"{text} {_note(material['yield_note'])}" if "yield_note" in material else text


def _section(title: str) -> tuple[QGroupBox, QFormLayout]:
    """A titled group of settings in the properties panel."""
    box = QGroupBox(title.upper())
    form = QFormLayout(box)
    form.setContentsMargins(11, 2, 11, 11)
    form.setHorizontalSpacing(10)
    form.setVerticalSpacing(6)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return box, form


def _add_row(form: QFormLayout, text: str, control: QWidget) -> None:
    """A label and its control. A shared least width keeps the controls in line."""
    label = QLabel(text)
    label.setProperty("quiet", True)
    label.setMinimumWidth(96)
    label.setBuddy(control)
    control.setAccessibleName(text)
    form.addRow(label, control)
