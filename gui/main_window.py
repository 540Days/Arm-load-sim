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
    QLineEdit,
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

from gui.assembly_results import AssemblyResults, motor_check
from gui.results_table import ResultsTable, VerdictBox, summary_text
from gui.scrolling import reverse_vertical_scrolling
from gui.theme import ATTENTION, QUIET, STATUS
from gui.torque_chart import TorqueChart
from gui.viewport import VIEWS, Viewport
from gui.workspace import (
    APP_NAME,
    COMPLETE,
    IN_VIEW_NOTE,
    MEMBER_NOTE,
    PENDING,
    PROGRESS,
    SETTING_NOTE,
    ModelTree,
    TopBar,
    WorkflowBar,
    in_view,
    panel_title,
)
from reports.report_generator import write_report
from simulation.assembly import (
    FIRST_MEMBER,
    FIXED,
    GROUND,
    JOINT_TYPES,
    PAYLOAD,
    REVOLUTE,
    SHOULDER,
    describe_axis,
    downstream_of,
    joint_in_loop,
    posed,
    shoulder_axis,
    single_member,
)
from simulation.assembly_solver import AssemblyError, solve_assembly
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
from simulation.motor_specs import DEFAULT_MOTOR, MOTORS, Motor, motor_called
from simulation.validation import errors, validate
from visualisation.section_view import SectionView
from visualisation.stress_heatmap import HeatmapMode
from visualisation.units import gpa, grams, mm, mpa, newton_metres, newtons

log = logging.getLogger(__name__)

# One finished run: the arm and inputs it used, and what came out.
Run = namedtuple("Run", "arm inputs poses assessment settings beam")
# One finished run of an assembly of more than one member.
AssemblyRun = namedtuple("AssemblyRun", "result settings")
ARM_GEOMETRY = "imported STL"   # the geometry every member is an instance of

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
    "motor": "Drive motor", "payload": "Payload", "material": "Material", "member": "Member", "joint": "Joint",
}
CONSTRAINTS = {
    FIXED: "No movement or turning of one member against the other.",
    REVOLUTE: "Turns freely about its axis, through its position. No other movement or turning.",
    "held": "A revolute joint held still by its motor: no movement, and it carries torque about its axis. "
            "The results give that torque.",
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
        self.run = None        # the last finished run of one member
        self.assembly = None   # members, joints and loads. The first member, shoulder and payload follow the controls
        self.assembly_run = None
        self._checked = (None, [])   # the last checks, and the assembly they were for
        self._editing = None         # the joint whose angle is being adjusted, if any
        self._preview_angle = 0.0    # its angle while adjusting: drawn, never solved or saved
        self.angle = Inputs.START_ANGLE_DEG
        self.selected = "assembly"
        self._running = False
        self._failed = False
        self._gaps = (np.inf, np.inf)   # how far the pivot and the payload are from the metal, in metres

        self._build_window()
        self._scrolling = reverse_vertical_scrolling(self)   # panels only: the 3D view isn't a scroll area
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
        self.tree.shown.connect(self.on_member_shown)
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
        self.heatmap_checkbox.setToolTip("Colour every member by its stress in the last run, at the angle shown, "
                                         "on one scale.")
        self.heatmap_checkbox.toggled.connect(self.on_heatmap_toggled)
        self.heatmap_mode = Menu()
        self.heatmap_mode.setAccessibleName("Heatmap shows")
        self.heatmap_mode.addItem("Stress size", HeatmapMode.NORMAL_STRESS)
        self.heatmap_mode.setItemData(0, "Size of the normal stress, |σ|: tension and compression show the same.",
                                      Qt.ItemDataRole.ToolTipRole)
        self.heatmap_mode.addItem("Safety factor", HeatmapMode.SAFETY_FACTOR)
        self.heatmap_mode.addItem("Normal stress (σ)", HeatmapMode.SIGNED_STRESS)
        self.heatmap_mode.setItemData(2, "Signed normal stress, σ: red is tension (+), blue is compression (−).",
                                      Qt.ItemDataRole.ToolTipRole)
        self.heatmap_mode.setEnabled(False)
        self.heatmap_mode.setFixedWidth(145)
        self.heatmap_mode.currentIndexChanged.connect(self.on_heatmap_mode_changed)

        bar.add_group("File", [self.browse_button, self.report_button])
        self.add_member_button = self._tool(
            "Add member", "Add another instance of the imported STL, joined to the last member by a held revolute joint.",
            self.on_add_member)
        self.add_joint_button = self._tool("Add joint", "Join the first member to the last one.", self.on_add_joint)
        bar.add_group("Model", [
            self._tool("Arm member", "Geometry and cross-section of the arm.", show("arm")),
            self.add_member_button, self.add_joint_button,
        ])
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
        box, form = _section("Assembly")
        self.assembly_values = {
            name: self._info(form, name) for name in ("Members", "Joints", "Loads", "Held to the ground by", "Swings")
        }
        page.addWidget(box)
        box, form = _section("Checks before a run")
        self.checks = QLabel("No arm imported yet.")
        self.checks.setWordWrap(True)
        self.checks.setTextFormat(Qt.TextFormat.RichText)
        form.addRow(self.checks)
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
        box, form = _section("Member")
        self._info(form, "ID").setText(FIRST_MEMBER)
        self._info(form, "Placed").setText(
            f"At the assembly origin {_note('other members and joints are placed in its axes')}")
        page.addWidget(box)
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
        box, form = _section("Joints and loads")
        self.arm_links = {name: self._info(form, name) for name in ("Joints", "Loads")}
        page.addWidget(box)

        # Shoulder pivot.
        page = self._page("pivot", IN_VIEW_NOTE)
        box, form = _section("Joint")
        for label, value in (("ID", SHOULDER), ("Type", "Revolute, held by the drive motor"),
                             ("Joins", f"Ground ↔ {FIRST_MEMBER}"), ("Constraints", CONSTRAINTS["held"])):
            self._info(form, label).setText(value)
        page.addWidget(box)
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
        self.payload_member = self._choice(form, "Carried by", [FIRST_MEMBER])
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

        self._build_member_page()
        self._build_joint_page()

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
        self.payload_member.currentIndexChanged.connect(self.on_payload_member_changed)
        self.load_box.valueChanged.connect(self.on_inputs_changed)
        for number in (*self.pivot_boxes, *self.payload_boxes):
            number.valueChanged.connect(self.on_inputs_changed)

    def _build_member_page(self) -> None:
        """One page for whichever added member is selected."""
        page = self._page("member", MEMBER_NOTE)
        box, form = _section("Member")
        self.member_values = {"ID": self._info(form, "ID")}
        self.member_name = QLineEdit()
        _add_row(form, "Name", self.member_name)
        for name in ("Geometry", "Length", "Cross-section"):
            self.member_values[name] = self._info(form, name)
        page.addWidget(box)
        box, form = _section("Position and rotation")
        box.setToolTip("In the first member's axes, the same as the pivot and payload. Rotation turns about X, then Y, then Z.")
        self.member_position = [self._number(form, f"Position {axis}", " mm", low=-100000) for axis in "XYZ"]
        self.member_rotation = [self._number(form, f"Rotation {axis}", "°", low=-360, high=360, step=5) for axis in "XYZ"]
        page.addWidget(box)
        box, form = _section("Material")
        self.member_material = self._choice(form, "Material", MATERIALS)
        self.member_values["Yield strength"] = self._info(form, "Yield strength")
        page.addWidget(box)
        box, form = _section("Joints and loads")
        for name in ("Joints", "Loads"):
            self.member_values[name] = self._info(form, name)
        self.remove_member_button = QPushButton("Remove member")
        self.remove_member_button.setToolTip("Remove this member, with its joints and loads.")
        self.remove_member_button.clicked.connect(self.on_remove_member)
        form.addRow(self.remove_member_button)
        page.addWidget(box)

        self.member_name.editingFinished.connect(self.on_member_edited)
        self.member_material.currentIndexChanged.connect(self.on_member_edited)
        for number in (*self.member_position, *self.member_rotation):
            number.valueChanged.connect(self.on_member_edited)

    def _build_joint_page(self) -> None:
        """One page for whichever added joint is selected."""
        page = self._page("joint", "A joint between two members. You can also pick it in the 3D view.")
        box, form = _section("Joint")
        self.joint_values = {"ID": self._info(form, "ID")}
        self.joint_name = QLineEdit()
        _add_row(form, "Name", self.joint_name)
        self.joint_kind = self._choice(form, "Type")
        for kind, label in JOINT_TYPES.items():
            self.joint_kind.addItem(label, kind)
        self.joint_sides = [self._choice(form, f"Member {side}") for side in "AB"]
        self.joint_held = QCheckBox("Held still by a motor or brake")
        self.joint_held.setToolTip("A held revolute joint carries torque about its axis. Free, it carries none.")
        _add_row(form, "Held", self.joint_held)
        self.joint_motor = self._choice(form, "Motor")
        self.joint_motor.addItem("No rating", "")
        for motor in (m for motors in MOTORS.values() for m in motors):
            self.joint_motor.addItem(motor.label, motor.label)
        self.joint_motor.setToolTip("The motor that holds this joint. With no rating, its torque is given but not checked.")
        page.addWidget(box)

        # The angle is set only while adjusting, and only drawn until it is saved.
        box, form = _section("Angle")
        self.joint_values["Saved angle"] = self._info(form, "Saved angle")
        self.angle_button = QPushButton("Adjust angle…")
        self.angle_button.setToolTip("Turn the members beyond this joint. Nothing changes until you save.")
        self.angle_button.clicked.connect(self.on_angle_edit)
        form.addRow(self.angle_button)
        self.angle_editor = QWidget()
        editor = QVBoxLayout(self.angle_editor)
        editor.setContentsMargins(0, 0, 0, 0)
        self.angle_slider = QSlider(Qt.Orientation.Horizontal)
        self.angle_slider.setRange(-180, 180)
        self.angle_slider.setAccessibleName("Joint angle preview in degrees")
        self.angle_number = self._number(QFormLayout(), "Preview angle", "°", low=-180, high=180)
        self.angle_number.setDecimals(1)
        row = QHBoxLayout()
        row.addWidget(self.angle_slider, 1)
        row.addWidget(self.angle_number)
        editor.addLayout(row)
        self.angle_note = QLabel()
        self.angle_note.setProperty("quiet", True)
        self.angle_note.setWordWrap(True)
        editor.addWidget(self.angle_note)
        buttons = QHBoxLayout()
        self.angle_save = QPushButton("Save angle")
        self.angle_cancel = QPushButton("Cancel")
        buttons.addWidget(self.angle_save)
        buttons.addWidget(self.angle_cancel)
        editor.addLayout(buttons)
        form.addRow(self.angle_editor)
        self.angle_editor.hide()
        self.joint_values["During a run"] = self._info(form, "During a run")
        self.joint_values["During a run"].setText(
            "Locked at the saved angle. Loads can't turn it; the results give the torque that holds it.")
        page.addWidget(box)
        self.angle_slider.valueChanged.connect(self.on_angle_preview)
        self.angle_number.valueChanged.connect(self.on_angle_preview)
        self.angle_save.clicked.connect(self.on_angle_save)
        self.angle_cancel.clicked.connect(self.on_angle_cancel)
        box, form = _section("Position and axis")
        box.setToolTip("In the first member's axes, the same as the pivot and payload.")
        self.joint_position = [self._number(form, f"Position {axis}", " mm", low=-100000) for axis in "XYZ"]
        self.joint_axis = [self._number(form, f"Axis {axis}", "", low=-1, high=1, step=0.1) for axis in "XYZ"]
        for number in self.joint_axis:
            number.setDecimals(3)
        page.addWidget(box)
        box, form = _section("Constraints")
        self.joint_values["Constraints"] = self._info(form, "Constraints")
        self.joint_values["Contact"] = self._info(form, "Contact")
        self.remove_joint_button = QPushButton("Remove joint")
        self.remove_joint_button.clicked.connect(self.on_remove_joint)
        form.addRow(self.remove_joint_button)
        page.addWidget(box)

        self.joint_name.editingFinished.connect(self.on_joint_edited)
        for control in (self.joint_kind, self.joint_motor, *self.joint_sides):
            control.currentIndexChanged.connect(self.on_joint_edited)
        self.joint_held.toggled.connect(self.on_joint_edited)
        for number in (*self.joint_position, *self.joint_axis):
            number.valueChanged.connect(self.on_joint_edited)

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
        self.assembly_results = AssemblyResults()
        self.assembly_stale = QLabel(OUT_OF_DATE)
        self.assembly_stale.setObjectName("outOfDate")
        self.assembly_stale.hide()
        assembly_page = QWidget()
        column = QVBoxLayout(assembly_page)
        column.setContentsMargins(10, 8, 10, 0)
        column.addWidget(self.assembly_stale)
        column.addWidget(self.assembly_results, 1)

        self.results_pages = QStackedWidget()
        self.results_pages.addWidget(nothing)
        self.results_pages.addWidget(results)
        self.results_pages.addWidget(assembly_page)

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
        if key not in self.tree.items:
            key = "assembly"
        if self._editing and key != f"joint:{self._editing}":
            self._end_angle_edit("Angle not saved: you left the joint.")
        self.selected = key
        self.tree.select(key)
        page, _, part = key.partition(":")
        if page == "member":
            self._show_member(part)
        elif page == "joint":
            self._show_joint(part)
        self.property_pages.setCurrentWidget(self.pages[page].parentWidget())
        self.viewport.set_selected(key if in_view(key) else None)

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
            self.assembly.signature() if self.assembly else None,
        )

    def results_are_current(self) -> bool:
        return self.run is not None and self.run.settings == self._settings()

    def assembly_results_are_current(self) -> bool:
        return self.assembly_run is not None and self.assembly_run.settings == self._settings()

    def has_assembly(self) -> bool:
        """True with more than one member: then Run solves the whole assembly."""
        return self.assembly is not None and len(self.assembly.members) > 1

    def issues(self) -> list:
        """The checks before a run, on the posed assembly, done again only when the assembly changes."""
        if self.assembly is None:
            return []
        signature = self.assembly.signature()
        if self._checked[0] != signature:
            self._checked = (signature, validate(posed(self.assembly)))
        return self._checked[1]

    # -------------------- Where things stand --------------------

    def sim_state(self) -> str:
        if self.arm is None:
            return NO_MODEL
        if self._running:
            return RUNNING
        if self._failed:
            return FAILED
        if self.has_assembly():
            if errors(self.issues()):
                return INCOMPLETE
            if self.assembly_run is None:
                return READY
            return CURRENT if self.assembly_results_are_current() else CHANGED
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

        multi = self.has_assembly()
        problems = errors(self.issues()) if multi else []
        configured = self.arm is not None and (not problems if multi else min(self._gaps) <= CONTACT_TOLERANCE)
        current = state == CURRENT
        ran = self.assembly_run if multi else self.run
        stale_note = "The last results don't match the current settings." if ran else "Not run yet."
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
                ("The assembly passes the checks before a run." if multi else "The pivot or the payload touches the arm.")
                if configured else "Fix the problems listed under Assembly." if multi
                else "Move the pivot or the payload onto the arm." if self.arm else "Import an arm first.",
                "The results match the current settings." if current else stale_note,
                "Results are available below." if current
                else "Showing out-of-date results." if ran else "No results yet.",
            ],
        )
        hint = GUIDANCE[state]
        if state == INCOMPLETE and multi:
            hint = f"Fix the assembly before a run: {problems[0].message} Select Assembly in the tree for every check."
        if state == FAILED and self.run is not None:
            hint += " The earlier results are kept, marked out of date."
        self.workflow.guidance.setText(hint)

        # The single-member views don't describe an assembly, so they are only offered for one member.
        for tab in (self.chart_tab, self.section_view):
            self.results_tabs.setTabEnabled(self.results_tabs.indexOf(tab), not multi)
        self.assembly_stale.setVisible(multi and self.assembly_run is not None and not current)
        if multi and self.assembly_run is not None:
            self.results_pages.setCurrentIndex(2)
        elif self.results_pages.currentIndex() == 2:
            self.results_pages.setCurrentIndex(1 if self.run is not None else 0)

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
        self._show_assembly_results()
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
        if self.assembly is None:
            self.assembly = single_member(arm, ARM_GEOMETRY, (0, 0, 0), (0, arm["arm_length"], 0), Inputs.LOAD_MASS)
        else:
            self.assembly.geometries[ARM_GEOMETRY] = arm   # every member becomes an instance of the new model
        self._draw_assembly()
        self.arm_info.setText("\n".join([arm["stl_path"].name, *describe_arm(arm)]))
        self.arm_info.setToolTip(arm["stl_path"].name)
        self.model_angle.setEnabled(True)
        self.section_view.set_arm(arm)
        self.tree.set_text("arm", f"{FIRST_MEMBER} · Arm member · {arm['stl_path'].stem}")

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
        self._sync_assembly(inputs)
        self._draw_assembly()
        stale = self.run is not None and not self.results_are_current()
        self._failed = False

        self._show_arm()
        self._show_material()
        self._show_motor()
        self._show_contact(inputs)
        self.payload_weight.setText(f"{newtons(inputs.load_mass * GRAVITY)}, straight down")
        self.pivot_axis.setText(f"{PIVOT_AXIS[inputs.swing_plane]} axis, through the pivot")
        self._show_assembly()

        self.out_of_date.setVisible(stale)
        self._refresh_heatmap()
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
        carrier_arm = self.arm
        if self.assembly is not None and any(load.id == PAYLOAD for load in self.assembly.loads):
            carrier = self.assembly.load(PAYLOAD).member
            if self.assembly.has_member(carrier):
                carrier_arm = self.assembly.geometry_of(self.assembly.member(carrier))
        self._gaps = (
            distance_to_arm(self.arm, inputs.pivot_position),
            distance_to_arm(carrier_arm, inputs.payload_on(carrier_arm)),
        )
        for label, gap in zip((self.pivot_contact, self.payload_contact), self._gaps):
            if gap <= CONTACT_TOLERANCE:
                label.setText(f"<span style='color:{STATUS['Pass'][2]}'>On the arm</span>")
            else:
                label.setText(f"<span style='color:{ATTENTION[1]}'>Off the arm, {gap * 1000:.1f} mm from the metal</span>")

    def _refresh_heatmap(self) -> bool:
        """Colour the members by the last run's stress when it is ticked and the run matches the settings.

        One member: the arm's heatmap, as always. Several: every member from the assembly run, on
        one scale. Hidden while previewing a joint angle so stale stress never rides on moved parts.
        Anything else shows plain metal. Returns whether the heatmap is showing.
        """
        checked, mode = self.heatmap_checkbox.isChecked(), self.heatmap_mode.currentData()
        if self._editing:
            showing = False
        elif self.has_assembly():
            showing = checked and self.assembly_results_are_current()
            if showing:
                self.viewport.show_assembly_heatmap(self.assembly_run.result, self.angle, mode)
        else:
            showing = checked and self.results_are_current()
            if showing:
                self.viewport.show_heatmap(self.run.inputs, self.run.beam, self.angle, mode)
        if not showing and self.viewport.heatmap_shown:
            self.viewport.hide_heatmap()
        self.heatmap_mode.setEnabled(showing)
        return showing

    def on_heatmap_toggled(self, checked: bool) -> None:
        """Show or hide the structural stress heatmap on the 3D view."""
        if not self._refresh_heatmap() and checked:
            if self._editing:
                self.say("Finish or cancel adjusting the joint angle to view the heatmap.")
            else:
                self.say("The heatmap shows once there are up-to-date results. Press Run.")

    def on_heatmap_mode_changed(self) -> None:
        """Switch between stress and safety-factor colouring."""
        self._refresh_heatmap()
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
        if self.has_assembly():
            if self.assembly_run is not None and not self.assembly_results_are_current():
                self.on_run()
        elif self.run is not None and not self.results_are_current():
            self.on_run()

    # -------------------- Arm angle --------------------

    def set_angle(self, angle: int) -> None:
        """Swing the arm, and point at the same angle in the chart and table."""
        self.angle = angle
        self.model_angle.set_angle(angle)
        self.results_angle.set_angle(angle)
        if self.arm is not None:
            self.viewport.show_setup(self.read_inputs(), angle)
        self._show_assembly_results()
        self._refresh_heatmap()
        if self.run is not None:
            self.chart.show_angle(angle)
            self.table.light_up(self.run.assessment.row_for(angle))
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
        if self._editing:
            self._end_angle_edit("Angle not saved. The run uses the saved angle.")
        if self.has_assembly():
            self._run_assembly()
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
        self._refresh_heatmap()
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

    # -------------------- Assembly --------------------

    def _sync_assembly(self, inputs: Inputs) -> None:
        """The first member, the shoulder and the payload follow their controls."""
        assembly = self.assembly
        if assembly is None or self.arm is None:
            return
        assembly.swing_plane = inputs.swing_plane
        assembly.update(assembly.member(FIRST_MEMBER), material=inputs.material_name)
        assembly.update(assembly.joint(SHOULDER), position=inputs.pivot_position, axis=shoulder_axis(inputs.swing_plane))
        assembly.update(assembly.load(PAYLOAD), position=inputs.payload_on(self.arm), mass=inputs.load_mass)

    def on_assembly_changed(self) -> None:
        """A member or joint was added, removed or edited."""
        if self._editing:
            self._end_angle_edit("Angle not saved: the assembly changed.")
        members = [(f"member:{m.id}", f"{m.id} · {m.name}", m.visible)
                   for m in self.assembly.members if m.id != FIRST_MEMBER]
        joints = [(f"joint:{j.id}", f"{j.id} · {j.name or 'Joint'} · {_joint_kind(j)}")
                  for j in self.assembly.joints if j.id != SHOULDER]
        self.tree.show_parts(members, joints)
        self.tree.set_text("pivot", f"{SHOULDER} · Shoulder pivot")
        with QSignalBlocker(self.payload_member):
            self.payload_member.clear()
            self.payload_member.addItems([m.id for m in self.assembly.members])
            self.payload_member.setCurrentText(self.assembly.load(PAYLOAD).member)
        self.payload_member.setEnabled(len(self.assembly.members) > 1)
        self._draw_assembly()
        self.on_inputs_changed()
        if self.selected not in self.tree.items:
            self.select("assembly")
        elif self.selected.startswith(("member:", "joint:")):
            self.select(self.selected)

    def on_add_member(self) -> None:
        if self.arm is None:
            self.say("Import an STL first: every member is an instance of it.")
            return
        assembly, depth = self.assembly, self.arm["depth"]
        last = assembly.members[-1]
        length = self.arm["arm_length"]
        # Beside the last member's far end, overlapping it a little, like VEX channel bolted side by side.
        member = assembly.add_member(
            ARM_GEOMETRY, position=last.to_assembly([0, length - 0.02, depth]), rotation=last.rotation,
            material=last.material)
        joint = assembly.add_joint(
            REVOLUTE, last.id, member.id, last.to_assembly([0, length - 0.01, depth / 2]),
            axis=shoulder_axis(assembly.swing_plane), held=True,
            name=("Elbow", "Wrist")[len(assembly.joints) - 1] if len(assembly.joints) < 3 else "Joint")
        self.log(f"Added {member.id}, joined to {last.id} by {joint.id}, a held revolute joint.")
        self.say(f"Added {member.id} and joint {joint.id}. Edit them in the properties panel.")
        self.on_assembly_changed()
        self.select(f"member:{member.id}")

    def on_add_joint(self) -> None:
        assembly = self.assembly
        if assembly is None or len(assembly.members) < 2:
            self.say("Add a member first: a joint joins two members.")
            return
        last = assembly.members[-1]
        joint = assembly.add_joint(FIXED, FIRST_MEMBER, last.id, last.to_assembly([0, 0.01, 0]))
        self.log(f"Added {joint.id}, a fixed joint between {FIRST_MEMBER} and {last.id}.")
        self.on_assembly_changed()
        self.select(f"joint:{joint.id}")

    def on_remove_member(self) -> None:
        member_id = self.selected.partition(":")[2]
        if self.assembly.load(PAYLOAD).member == member_id:
            self.carry_payload_on(FIRST_MEMBER)
        self.assembly.remove_member(member_id)
        self.log(f"Removed {member_id}, with its joints and loads.")
        self.on_assembly_changed()

    def on_remove_joint(self) -> None:
        joint_id = self.selected.partition(":")[2]
        self.assembly.remove_joint(joint_id)
        self.log(f"Removed {joint_id}.")
        self.on_assembly_changed()

    def on_member_shown(self, key: str, shown: bool) -> None:
        member_id = FIRST_MEMBER if key == "arm" else key.partition(":")[2]
        self.assembly.update(self.assembly.member(member_id), visible=shown)
        self._draw_assembly()

    def on_payload_member_changed(self) -> None:
        self.carry_payload_on(self.payload_member.currentText())
        self.on_inputs_changed()

    def carry_payload_on(self, member_id: str) -> None:
        """A new carrier takes the payload to the metal at its far end. Its place is in the carrier's axes."""
        self.assembly.update(self.assembly.load(PAYLOAD), member=member_id)
        arm = self.assembly.geometry_of(self.assembly.member(member_id))
        self._set_payload(closest_on_arm(arm, [0, arm["arm_length"], 0]))

    def _show_member(self, member_id: str) -> None:
        member = self.assembly.member(member_id)
        arm = self.assembly.geometry_of(member)
        controls = (self.member_name, self.member_material, *self.member_position, *self.member_rotation)
        blockers = [QSignalBlocker(control) for control in controls]
        self.member_values["ID"].setText(member.id)
        self.member_name.setText(member.name)
        self.member_values["Geometry"].setText(
            f"Instance of {arm['stl_path'].name} {_note('one shared copy of the mesh')}")
        self.member_values["Length"].setText(mm(arm["arm_length"]))
        stiffness = arm["section"].average()
        self.member_values["Cross-section"].setText(
            f"{stiffness.area * 1e6:.1f} mm², I {stiffness.upright_I * 1e12:,.0f} and {stiffness.flat_I * 1e12:,.0f} mm⁴")
        for box, value in zip(self.member_position, member.position):
            box.setValue(value * 1000)
        for box, value in zip(self.member_rotation, member.rotation):
            box.setValue(value)
        self.member_material.setCurrentText(member.material)
        self.member_values["Yield strength"].setText(_yield_text(MATERIALS[member.material]))
        joints, loads = self._connections(member_id)
        self.member_values["Joints"].setText(joints)
        self.member_values["Loads"].setText(loads)
        del blockers

    def on_member_edited(self) -> None:
        member = self.assembly.member(self.selected.partition(":")[2])
        self.assembly.update(
            member, name=self.member_name.text().strip() or member.name, material=self.member_material.currentText(),
            position=[box.value() / 1000 for box in self.member_position],
            rotation=[box.value() for box in self.member_rotation])
        self.on_assembly_changed()

    def _show_joint(self, joint_id: str) -> None:
        joint = self.assembly.joint(joint_id)
        controls = (self.joint_name, self.joint_kind, *self.joint_sides, self.joint_held, self.joint_motor,
                    *self.joint_position, *self.joint_axis)
        blockers = [QSignalBlocker(control) for control in controls]
        self.joint_values["ID"].setText(joint.id)
        self.joint_name.setText(joint.name)
        self.joint_kind.setCurrentIndex(self.joint_kind.findData(joint.kind))
        for menu, side in zip(self.joint_sides, joint.members):
            menu.clear()
            menu.addItems([m.id for m in self.assembly.members])
            menu.setCurrentText(side)
        revolute = joint.kind == REVOLUTE
        self.joint_held.setChecked(joint.held)
        self.joint_held.setEnabled(revolute)
        held = revolute and joint.held
        self.joint_motor.setCurrentIndex(max(self.joint_motor.findData(joint.motor), 0))
        self.joint_motor.setEnabled(held)
        self.joint_values["Saved angle"].setText(
            f"{joint.angle:g}° {_note('from where it was built')}" if revolute
            else _note("only a revolute joint can turn"))
        self.joint_values["During a run"].setText(
            "Locked at the saved angle. Loads can't turn it; the results give the torque that holds it." if held
            else "Starts at the saved angle and turns freely about its axis (carries no torque about it)." if revolute
            else "Fixed: no relative movement or turning.")
        self.angle_button.setEnabled(revolute and not self._editing)
        for box, value in zip(self.joint_position, joint.position):
            box.setValue(value * 1000)
        for box, value in zip(self.joint_axis, joint.axis):
            box.setValue(value)
            box.setEnabled(revolute)
        rule = CONSTRAINTS["held" if revolute and joint.held else joint.kind]
        axis = f" Axis: {describe_axis(joint.axis)}." if revolute and any(joint.axis) else ""
        self.joint_values["Constraints"].setText(rule + axis)
        notes = [i.message for i in self.issues() if i.subject == joint.id]
        self.joint_values["Contact"].setText(
            "<br>".join(f"<span style='color:{ATTENTION[1]}'>{n}</span>" for n in notes)
            or f"<span style='color:{STATUS['Pass'][2]}'>On the metal of both members</span>")
        del blockers

    def on_joint_edited(self) -> None:
        joint = self.assembly.joint(self.selected.partition(":")[2])
        kind = self.joint_kind.currentData()
        changes = {
            "name": self.joint_name.text().strip(),
            "kind": kind,
            "member_a": self.joint_sides[0].currentText(),
            "member_b": self.joint_sides[1].currentText(),
            "held": self.joint_held.isChecked(),
            "motor": self.joint_motor.currentData() or "",
            "position": [box.value() / 1000 for box in self.joint_position],
            "axis": [box.value() for box in self.joint_axis],
        }
        if kind != REVOLUTE and joint.angle:
            changes["angle"] = 0.0
        self.assembly.update(joint, **changes)
        self.on_assembly_changed()

    # Adjusting a revolute joint's angle: a preview until saved. Held joints stay locked in the solver;
    # free revolute joints start at their saved angle and remain free to turn during a run.

    def on_angle_edit(self) -> None:
        joint = self.assembly.joint(self.selected.partition(":")[2])
        if joint.kind != REVOLUTE:
            return
        self._editing, self._preview_angle = joint.id, joint.angle
        for control in (self.angle_slider, self.angle_number):
            with QSignalBlocker(control):
                control.setValue(round(joint.angle) if control is self.angle_slider else joint.angle)
        moving = downstream_of(self.assembly, joint.id)
        if moving:
            moved_text = ", ".join(sorted(moving))
            note = (f"Preview only: {moved_text} turn about {joint.id} while the rest stays put. "
                    f"Saved angle ({joint.angle:g}°) and results don't change until you save.")
        else:
            note = f"No members lie downstream of {joint.id} to turn."
        if not joint.held:
            note += " Saving sets its starting position; the joint stays free to turn during a run."
        if joint_in_loop(self.assembly, joint.id):
            note += " Note: this joint is part of a closed loop; loop-closing joints are not re-solved automatically."
        self.angle_note.setText(note)
        self.angle_editor.show()
        self.angle_button.setEnabled(False)
        self.viewport.set_joint_edit(joint.id, moving, draw=False)
        self._refresh_heatmap()
        self._draw_assembly()
        self.say(f"Adjusting {joint.id}. Save to keep the new angle.")

    def on_angle_preview(self, value: float) -> None:
        if not self._editing:
            return
        for control in (self.angle_slider, self.angle_number):
            with QSignalBlocker(control):
                control.setValue(round(value) if control is self.angle_slider else value)
        self._preview_angle = float(value)
        self._draw_assembly()
        self.say(f"Preview: {self._editing} at {value:g}°, not saved.")

    def on_angle_save(self) -> None:
        joint_id, angle = self._editing, self._preview_angle
        self._editing = None
        self.angle_editor.hide()
        self.viewport.set_joint_edit(None, draw=False)
        self.assembly.update(self.assembly.joint(joint_id), angle=angle)
        self.log(f"Set {joint_id} to {angle:g}°.")
        self.on_assembly_changed()
        self.say(f"Saved: {joint_id} at {angle:g}°.")

    def on_angle_cancel(self) -> None:
        self._end_angle_edit("Angle not saved.")

    def _end_angle_edit(self, message: str) -> None:
        self._editing = None
        self.angle_editor.hide()
        self.viewport.set_joint_edit(None, draw=False)
        page, _, part = self.selected.partition(":")
        can_edit = (
            page == "joint" and self.assembly is not None
            and any(j.id == part and j.kind == REVOLUTE for j in self.assembly.joints)
        )
        self.angle_button.setEnabled(can_edit)
        self._draw_assembly()
        self._refresh_heatmap()
        self.say(message)

    def _draw_assembly(self) -> None:
        """Draw the assembly posed at its saved angles, or at the preview angle while adjusting."""
        if self.assembly is None:
            return
        preview = {self._editing: self._preview_angle} if self._editing else None
        if self.arm is not None:
            self.viewport.show_assembly(posed(self.assembly, preview), draw=False)
            self.viewport.show_setup(self.read_inputs(), self.angle)

    def _connections(self, member_id: str) -> tuple[str, str]:
        """A member's joints and loads, in words."""
        joints = []
        for joint in self.assembly.joints_on(member_id):
            other = joint.member_b if joint.member_a == member_id else joint.member_a
            joints.append(f"{joint.id} ({_joint_kind(joint).lower()}) to {'the ground' if other == GROUND else other}")
        member = self.assembly.member(member_id)
        own = self.assembly.geometry_of(member)["volume"] * MATERIALS[member.material]["density"]
        loads = [f"{load.id} {load.name}: {grams(load.mass)}" for load in self.assembly.loads_on(member_id)]
        loads.append(f"Own weight: {grams(own)}, {newtons(own * GRAVITY)}")
        return ", ".join(joints) or "None", "<br>".join(loads)

    def _show_assembly(self) -> None:
        """The assembly page: what is in the model, and the checks before a run."""
        assembly = self.assembly
        if assembly is None or self.arm is None:
            return
        values = self.assembly_values
        values["Members"].setText(f"{len(assembly.members)} {_note('instances of one STL')}")
        values["Joints"].setText(f"{len(assembly.joints)} {_note('including the shoulder pivot')}")
        values["Loads"].setText(str(len(assembly.loads)))
        values["Held to the ground by"].setText(", ".join(f"{j.id} {j.name}" for j in assembly.supports) or "Nothing")
        values["Swings"].setText(
            f"{plane_label(assembly.swing_plane)}, {Inputs.START_ANGLE_DEG}° to {Inputs.END_ANGLE_DEG}°, all of it together")
        issues = self.issues()
        colours = {True: STATUS["Fail"][2], False: ATTENTION[1]}
        self.checks.setText(
            "<br><br>".join(f"<span style='color:{colours[i.is_error]}'>{'Error' if i.is_error else 'Warning'}:</span> "
                            f"{i.message}" for i in issues)
            or f"<span style='color:{STATUS['Pass'][2]}'>No problems found.</span>")
        joints, loads = self._connections(FIRST_MEMBER)
        self.arm_links["Joints"].setText(joints)
        self.arm_links["Loads"].setText(loads)

    def _run_assembly(self) -> None:
        problems = errors(self.issues())
        if problems:
            self._refuse_assembly(problems)
            return
        self._running, self._failed = True, False
        self._refresh_state()
        self.say("Solving the assembly…")
        QApplication.processEvents()
        try:
            start = time.perf_counter()
            result = solve_assembly(self.assembly)
            elapsed = time.perf_counter() - start
        except AssemblyError as error:
            self._running = False
            self._refuse_assembly(error.issues)
            return
        except Exception as error:
            log.exception("Assembly solve failed")
            self._running, self._failed = False, True
            self.say("Simulation failed.")
            self.log(f"Assembly solve failed: {error}")
            self._refresh_state()
            QMessageBox.critical(self, "Simulation Error", str(error))
            return
        self._running = False
        self.assembly_run = AssemblyRun(result, self._settings())
        self._refresh_heatmap()
        for issue in result.warnings:
            self.log(f"Warning: {issue.message}")
        self._show_assembly_results()
        self.results_pages.setCurrentIndex(2)
        self.show_results_panel()
        _, words = motor_check(result, SHOULDER, self.motor(), Inputs.GEAR_RATIO)
        self.say(f"Solved the assembly of {len(self.assembly.members)} members in {elapsed:.2f} seconds. {words}")
        self.log(f"Solved the assembly of {len(self.assembly.members)} members in {elapsed:.2f} s. {words}")
        self._refresh_state()

    def _refuse_assembly(self, problems: list) -> None:
        self.say("The assembly can't be solved yet.")
        for problem in problems:
            self.log(f"Run refused: {problem.message}")
        self._refresh_state()
        QMessageBox.critical(self, "Assembly can't be solved", "\n\n".join(p.message for p in problems))

    def _joint_motors(self) -> dict:
        """The motor holding each held joint: the drive motor at the shoulder, else the joint's own, or None."""
        motors = {j.id: motor_called(j.motor) for j in self.assembly.joints if j.kind == REVOLUTE and j.held}
        motors[SHOULDER] = self.motor()
        return motors

    def _show_assembly_results(self) -> None:
        if self.assembly_run is not None:
            self.assembly_results.show_result(self.assembly_run.result, self.angle, self._joint_motors(), Inputs.GEAR_RATIO)

    # -------------------- Report --------------------

    def on_save_report(self) -> None:
        if self.has_assembly():
            message = "Reports cover one-member runs only for now. The assembly's results are in the Results panel."
            self.say(message)
            QMessageBox.information(self, "Report", message)
            return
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


def _joint_kind(joint: object) -> str:
    if joint.kind != REVOLUTE:
        return "Fixed"
    return "Revolute, held" if joint.held else "Revolute"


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
