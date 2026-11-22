"""
Arm Load Simulator GUI
----------------------
This file contains the PySide6 interface and interactive PyVista viewport.
The simulation calculations remain in c_channel_3d_simulator.py.

Run with:
    python app.py

Viewport mouse controls use PyVista/VTK defaults:
    Left mouse drag   - rotate/orbit
    Middle mouse drag - pan
    Right mouse drag  - zoom
    Mouse wheel       - zoom
"""

import sys
import time

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

import c_channel_3d_simulator as sim


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Arm Load Simulator")
        self.resize(1200, 750)

        self.defaults = sim.Inputs()
        self.stl_path = None
        self.arm = None
        self.results = None
        self.inputs = None

        # Viewport state
        self.display_mesh = None
        self.mesh_actor = None
        self.axes_actor = None
        self.show_mesh_edges = False
        self.show_coordinate_axes = True

        # ============ 1. IMPORT ARM ============

        browse = QPushButton("Choose STL…")
        browse.clicked.connect(self.pick_stl)

        self.arm_info = QLabel("No arm imported yet.")
        self.arm_info.setWordWrap(True)

        self.import_form = QFormLayout()

        # ============ MECHANICAL REFERENCE POINTS ============

        self.point_form = QFormLayout()

        self.pivot_x = self.add_number(
            self.point_form, "Pivot X", " mm", 0,
            low=-100000, high=100000
        )
        self.pivot_y = self.add_number(
            self.point_form, "Pivot Y", " mm", 0,
            low=-100000, high=100000
        )
        self.pivot_z = self.add_number(
            self.point_form, "Pivot Z", " mm", 0,
            low=-100000, high=100000
        )

        self.mass_x = self.add_number(
            self.point_form, "Payload X", " mm", 0,
            low=-100000, high=100000
        )
        self.mass_y = self.add_number(
            self.point_form, "Payload Y", " mm", 0,
            low=-100000, high=100000
        )
        self.mass_z = self.add_number(
            self.point_form, "Payload Z", " mm", 0,
            low=-100000, high=100000
        )

        # Manual coordinate edits move the viewport marker too.
        self.mass_x.valueChanged.connect(self.update_payload_marker)
        self.mass_y.valueChanged.connect(self.update_payload_marker)
        self.mass_z.valueChanged.connect(self.update_payload_marker)

        point_box = QGroupBox("Mechanical Reference Points")
        point_layout = QVBoxLayout(point_box)
        point_layout.addLayout(self.point_form)

        box1 = QGroupBox("1. Import arm")
        col1 = QVBoxLayout(box1)
        col1.addWidget(browse)
        col1.addLayout(self.import_form)
        col1.addWidget(self.arm_info)
        col1.addWidget(point_box)

        # ============ 2. INPUTS + RUN ============

        self.input_form = QFormLayout()

        self.load_g = self.add_number(
            self.input_form,
            "Load at tip",
            " g",
            self.defaults.LOAD_MASS * 1000,
            step=50,
        )

        run_button = QPushButton("Run")
        run_button.clicked.connect(self.on_run)

        self.verdict = QLabel("")
        self.verdict.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.verdict.setWordWrap(True)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(
            ["Angle (°)", "Torque (N·m)", "Safety factor"]
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        box2 = QGroupBox("2. Inputs + run")
        col2 = QVBoxLayout(box2)
        col2.addLayout(self.input_form)
        col2.addWidget(run_button)

        # ============ 3. REPORT ============

        report_button = QPushButton("Save report…")
        report_button.clicked.connect(self.on_save_report)

        box3 = QGroupBox("3. Report")
        col3 = QVBoxLayout(box3)
        col3.addWidget(report_button)

        # ============ LEFT SIDE ============

        left = QVBoxLayout()
        left.addWidget(box1)
        left.addWidget(box2)
        left.addWidget(box3)
        left.addStretch()

        # ============ RIGHT SIDE: TABS ============

        self.tabs = QTabWidget()

        # 3D model tab
        self.model_tab = QWidget()
        model_layout = QVBoxLayout(self.model_tab)
        model_layout.setContentsMargins(0, 0, 0, 0)

        self.plotter = QtInteractor(self.model_tab)
        model_layout.addWidget(self.plotter.interactor)
        self.plotter.set_background("#252525")

        self.payload_hint = QLabel(
            "Payload position: drag the orange sphere on the model, "
            "or edit Payload X / Y / Z."
        )
        self.payload_hint.setStyleSheet("color: #B8C0CC; padding: 4px;")
        model_layout.addWidget(self.payload_hint)

        # Controls are embedded in the 3D tab, not the application toolbar.
        self.create_view_toolbar(model_layout)
        self.orientation_widget = None
        self.payload_widget = None
        self.payload_widget_radius = 0.0
        self._updating_payload_fields = False

        # Results tab
        self.results_tab = QWidget()
        results_layout = QVBoxLayout(self.results_tab)
        results_layout.addWidget(self.verdict)
        results_layout.addWidget(self.table)

        self.tabs.addTab(self.model_tab, "3D Model")
        self.tabs.addTab(self.results_tab, "Results Table")

        right = QVBoxLayout()
        right.addWidget(self.tabs)

        # ============ MAIN PAGE ============

        page = QHBoxLayout()
        page.addLayout(left, 1)
        page.addLayout(right, 2)

        central = QWidget()
        central.setLayout(page)
        self.setCentralWidget(central)

        self.statusBar().showMessage("Ready")

    # ------------------------------------------------------------------
    # VIEWPORT TOOLBAR
    # ------------------------------------------------------------------

    def create_view_toolbar(self, parent_layout):
        """Create a compact, boxed set of controls inside the 3D Model tab."""
        controls_box = QGroupBox("View controls")
        controls_box.setStyleSheet(
            "QGroupBox { font-weight: bold; border: 1px solid #555; "
            "border-radius: 6px; margin-top: 8px; padding: 6px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; "
            "padding: 0 4px; }"
        )

        controls_layout = QVBoxLayout(controls_box)
        camera_row = QHBoxLayout()
        display_row = QHBoxLayout()

        def add_view_button(label, callback):
            button = QPushButton(label)
            button.clicked.connect(callback)
            camera_row.addWidget(button)

        add_view_button("Fit", self.fit_model)
        add_view_button("Isometric", self.view_isometric)
        add_view_button("Front", lambda: self.set_model_view("front"))
        add_view_button("Back", lambda: self.set_model_view("back"))
        add_view_button("Top", lambda: self.set_model_view("top"))
        add_view_button("Bottom", lambda: self.set_model_view("bottom"))
        add_view_button("Left", lambda: self.set_model_view("left"))
        add_view_button("Right", lambda: self.set_model_view("right"))

        self.edges_checkbox = QCheckBox("Show mesh edges")
        self.edges_checkbox.setChecked(False)
        self.edges_checkbox.toggled.connect(self.toggle_mesh_edges)
        display_row.addWidget(self.edges_checkbox)

        self.axes_checkbox = QCheckBox("Show orientation widget")
        self.axes_checkbox.setChecked(True)
        self.axes_checkbox.toggled.connect(self.toggle_coordinate_axes)
        display_row.addWidget(self.axes_checkbox)

        self.projection_checkbox = QCheckBox("Orthographic projection")
        self.projection_checkbox.setChecked(False)
        self.projection_checkbox.toggled.connect(self.toggle_projection)
        display_row.addWidget(self.projection_checkbox)

        display_row.addStretch()
        controls_layout.addLayout(camera_row)
        controls_layout.addLayout(display_row)
        parent_layout.addWidget(controls_box)

    # GENERAL HELPERS
    # ------------------------------------------------------------------

    def add_number(
        self, form, label, suffix, default,
        low=0, high=100000, step=1
    ):
        box = QDoubleSpinBox()
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setSuffix(suffix)
        box.setValue(default)
        form.addRow(label, box)
        return box

    def add_choice(self, form, label, options):
        box = QComboBox()
        box.addItems(options)
        form.addRow(label, box)
        return box

    def read_point_coordinates(self):
        """Return pivot and payload coordinates in metres."""
        pivot = (
            self.pivot_x.value() / 1000,
            self.pivot_y.value() / 1000,
            self.pivot_z.value() / 1000,
        )

        payload = (
            self.mass_x.value() / 1000,
            self.mass_y.value() / 1000,
            self.mass_z.value() / 1000,
        )

        return pivot, payload

    def say(self, message):
        self.statusBar().showMessage(message)

    # ------------------------------------------------------------------
    # 1. IMPORT ARM
    # ------------------------------------------------------------------

    def pick_stl(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose arm STL",
            "",
            "STL files (*.stl)",
        )

        if path:
            self.stl_path = path
            self.import_arm()

    def import_arm(self):
        if not self.stl_path:
            return

        try:
            self.say("Importing STL…")
            QApplication.processEvents()

            import_start = time.perf_counter()
            self.arm = sim.load_arm(self.stl_path)
            import_seconds = time.perf_counter() - import_start

            self.arm_info.setText(
                f"Successfully imported: {self.arm['stl_path'].name}\n"
                f"Units: {self.arm['units_used']}\n"
                f"Arm length: {self.arm['arm_length']:.3f} m\n"
                f"Width: {self.arm['flange_width']:.3f} m\n"
                f"Depth: {self.arm['section_depth']:.3f} m"
            )

            render_start = time.perf_counter()
            self.load_diagram()
            render_seconds = time.perf_counter() - render_start

            # Default payload position: end of the arm
            self.mass_x.setValue(0)
            self.mass_y.setValue(self.arm["arm_length"] * 1000)
            self.mass_z.setValue(0)

            # The model was loaded before the default payload coordinates
            # were assigned, so reposition its draggable marker now.
            self.update_payload_marker()

            face_count = len(self.arm["faces"])
            self.say(
                f"Arm imported: {face_count:,} triangles | "
                f"STL {import_seconds:.2f}s | "
                f"viewport {render_seconds:.2f}s"
            )

            print(f"STL import time: {import_seconds:.2f}s")
            print(f"Viewport load time: {render_seconds:.2f}s")
            print(f"Original STL triangles: {face_count:,}")

        except Exception as e:
            self.say("STL import failed.")
            QMessageBox.critical(
                self,
                "STL Import Error",
                str(e),
            )
            print("STL import error:", repr(e))

    # ------------------------------------------------------------------
    # 1.5. LOAD AND DISPLAY THE MODEL
    # ------------------------------------------------------------------

    def load_diagram(self):
        if self.arm is None:
            return

        vertices = self.arm["vertices"]
        faces = self.arm["faces"]

        if len(vertices) == 0 or len(faces) == 0:
            raise ValueError("The imported STL contains no usable mesh geometry.")

        # Efficiently create the triangle connectivity array.
        pv_faces = np.empty((len(faces), 4), dtype=np.int64)
        pv_faces[:, 0] = 3
        pv_faces[:, 1:] = faces
        pv_faces = pv_faces.ravel()

        # Do not decimate: the previous 50% reduction could erase small
        # holes, thin walls and detailed features in the robotic arm.
        self.display_mesh = pv.PolyData(vertices, pv_faces)

        # Recompute normals for more consistent STL surface shading.
        self.display_mesh = self.display_mesh.compute_normals(
            cell_normals=False,
            point_normals=True,
            consistent_normals=True,
            auto_orient_normals=True,
            inplace=False,
        )

        if self.payload_widget is not None:
            try:
                self.payload_widget.Off()
            except Exception:
                pass
            self.payload_widget = None

        self.plotter.clear()
        self.mesh_actor = None
        self.orientation_widget = None

        # Softer lighting and a neutral grey material reduce glare.
        self.mesh_actor = self.plotter.add_mesh(
            self.display_mesh,
            color="#B8C0CC",
            show_edges=self.show_mesh_edges,
            smooth_shading=True,
            lighting=True,
            ambient=0.24,
            diffuse=0.70,
            specular=0.06,
            specular_power=15,
        )

        if self.show_coordinate_axes:
            self.add_orientation_control()

        self.plotter.view_isometric()
        self.plotter.reset_camera()

        # Add the draggable payload marker after the model is in the scene.
        self.add_payload_widget()
        self.plotter.render()

    def add_orientation_control(self):
        """Add a clickable camera-orientation widget where supported."""
        try:
            # Click faces/edges/corners to jump to standard/isometric views.
            self.orientation_widget = self.plotter.add_camera_orientation_widget(
                animate=True,
                n_frames=12,
            )
        except AttributeError:
            # Older PyVista fallback: interactive corner axes.
            self.orientation_widget = self.plotter.add_axes(interactive=True)

    # ------------------------------------------------------------------
    # DRAGGABLE PAYLOAD / FORCE APPLICATION POINT
    # ------------------------------------------------------------------

    def current_payload_position(self):
        """Return payload coordinates in the STL's displayed metre system."""
        return (
            self.mass_x.value() / 1000,
            self.mass_y.value() / 1000,
            self.mass_z.value() / 1000,
        )

    def add_payload_widget(self):
        """Create the draggable orange sphere representing the payload point."""
        if self.display_mesh is None:
            return

        if self.payload_widget is not None:
            try:
                self.payload_widget.Off()
            except Exception:
                pass
            self.payload_widget = None

        bounds = self.display_mesh.bounds
        dimensions = (
            bounds[1] - bounds[0],
            bounds[3] - bounds[2],
            bounds[5] - bounds[4],
        )
        largest_dimension = max(dimensions)
        self.payload_widget_radius = max(largest_dimension * 0.018, 0.002)

        self.payload_widget = self.plotter.add_sphere_widget(
            self.on_payload_moved,
            center=self.current_payload_position(),
            radius=self.payload_widget_radius,
            color="#FF8C32",
            selected_color="#FFD166",
            theta_resolution=20,
            phi_resolution=20,
            interaction_event="always",
        )

    def on_payload_moved(self, center):
        """Update the GUI coordinates whenever the sphere is dragged."""
        if self._updating_payload_fields:
            return

        x, y, z = np.asarray(center, dtype=float) * 1000

        self._updating_payload_fields = True
        try:
            self.mass_x.setValue(float(x))
            self.mass_y.setValue(float(y))
            self.mass_z.setValue(float(z))
        finally:
            self._updating_payload_fields = False

        self.say(
            f"Payload position: X {x:.1f} mm, "
            f"Y {y:.1f} mm, Z {z:.1f} mm"
        )

    def update_payload_marker(self):
        """Move the sphere to match manually edited coordinate fields."""
        if self.payload_widget is None:
            return

        center = self.current_payload_position()
        try:
            # vtkSphereWidget exposes SetCenter; use it to reposition the
            # existing widget without rebuilding the whole viewport.
            self.payload_widget.SetCenter(*center)
            self.plotter.render()
        except AttributeError:
            # Recreate the widget if this VTK/PyVista version does not
            # expose SetCenter on the widget wrapper.
            self.add_payload_widget()
            self.plotter.render()

    # VIEWPORT CAMERA CONTROLS
    # ------------------------------------------------------------------

    def fit_model(self):
        if self.display_mesh is None:
            return

        self.plotter.reset_camera()
        self.plotter.render()

    def view_isometric(self):
        if self.display_mesh is None:
            return

        self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.plotter.render()

    def set_model_view(self, view):
        if self.display_mesh is None:
            return

        if view == "front":
            self.plotter.view_xz()
        elif view == "back":
            self.plotter.view_xz(negative=True)
        elif view == "top":
            self.plotter.view_xy()
        elif view == "bottom":
            self.plotter.view_xy(negative=True)
        elif view == "right":
            self.plotter.view_yz()
        elif view == "left":
            self.plotter.view_yz(negative=True)
        else:
            return

        self.plotter.reset_camera()
        self.plotter.render()

    # ------------------------------------------------------------------
    # VIEWPORT DISPLAY CONTROLS
    # ------------------------------------------------------------------

    def toggle_mesh_edges(self, enabled):
        self.show_mesh_edges = enabled

        if self.display_mesh is None:
            return

        if self.mesh_actor is not None:
            self.plotter.remove_actor(self.mesh_actor, render=False)

        self.mesh_actor = self.plotter.add_mesh(
            self.display_mesh,
            color="#B8C0CC",
            show_edges=enabled,
            smooth_shading=True,
            lighting=True,
            ambient=0.24,
            diffuse=0.70,
            specular=0.06,
            specular_power=15,
        )

        self.plotter.render()

    def toggle_coordinate_axes(self, enabled):
        self.show_coordinate_axes = enabled

        if enabled:
            if self.orientation_widget is None:
                self.add_orientation_control()
        elif self.orientation_widget is not None:
            try:
                self.plotter.clear_camera_widgets()
            except AttributeError:
                # Fallback for older PyVista versions.
                try:
                    self.orientation_widget.SetEnabled(0)
                except Exception:
                    pass
            self.orientation_widget = None

        self.plotter.render()

    def toggle_projection(self, enabled):
        # Parallel projection is commonly called orthographic projection
        # in CAD applications.
        self.plotter.camera.parallel_projection = enabled
        self.plotter.render()

    # ------------------------------------------------------------------
    # 2. INPUTS + RUN
    # ------------------------------------------------------------------

    def read_inputs(self):
        """Convert GUI values to the units expected by the simulator."""
        pivot, payload = self.read_point_coordinates()

        return sim.Inputs(
            stl_path=self.stl_path,
            load_mass=self.load_g.value() / 1000,
            pivot_position=pivot,
            payload_position=payload,
        )

    def on_run(self):
        if self.arm is None:
            QMessageBox.warning(
                self,
                "No arm imported",
                "Please import an STL file before running the simulation.",
            )
            return

        try:
            self.inputs = self.read_inputs()

            self.say("Running simulation…")
            QApplication.processEvents()

            start = time.perf_counter()
            self.results = sim.run_simulation(self.arm, self.inputs)
            elapsed = time.perf_counter() - start

            if not self.results:
                raise ValueError("The simulation returned no results.")

            self.show_results()
            self.say(
                f"Solved {len(self.results)} poses in {elapsed:.2f} seconds."
            )

        except Exception as e:
            self.say("Simulation failed.")
            QMessageBox.critical(
                self,
                "Simulation Error",
                str(e),
            )
            print("Simulation error:", repr(e))

    def show_results(self):
        if not self.results:
            return

        max_torque = max(r["motor_torque"] for r in self.results)
        min_sf = min(r["safety_factor"] for r in self.results)

        motor_capacity = sim.MOTOR_CAPACITY_NM * sim.GEAR_RATIO

        if min_sf < 1:
            verdict = "FAIL — Estimated structural limit exceeded"
        elif max_torque > motor_capacity:
            verdict = "STALL — Required torque exceeds motor capacity"
        else:
            verdict = "OK — Within estimated limits"

        self.verdict.setText(verdict)

        self.table.setRowCount(len(self.results))

        for i, result in enumerate(self.results):
            self.table.setItem(
                i, 0,
                QTableWidgetItem(f"{result['angle_deg']:.1f}")
            )
            self.table.setItem(
                i, 1,
                QTableWidgetItem(f"{result['motor_torque']:.2f}")
            )
            self.table.setItem(
                i, 2,
                QTableWidgetItem(f"{result['safety_factor']:.2f}")
            )

        self.table.resizeColumnsToContents()

    # ------------------------------------------------------------------
    # 3. REPORT
    # ------------------------------------------------------------------

    def on_save_report(self):
        if self.results is None:
            self.say("Run the simulation first.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save report",
            "arm_report.md",
            "Markdown (*.md)",
        )

        if not path:
            return

        try:
            sim.write_report(
                path,
                self.arm,
                self.inputs,
                self.results,
            )
            self.say(f"Saved report: {path}")

        except Exception as e:
            QMessageBox.critical(
                self,
                "Report Export Error",
                str(e),
            )
            print("Report export error:", repr(e))

    # ------------------------------------------------------------------
    # CLEAN SHUTDOWN
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        self.payload_widget = None
        try:
            self.plotter.close()
        except Exception:
            pass

        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
