"""
app.py: the Arm Load Simulator window (PySide6). Your Nov 14 core feature:

    1. IMPORT ARM    pick an STL and see what the simulator measured
    2. INPUTS + RUN  the values a teammate knows -> OK or STALL
    3. REPORT        a file a teammate can read and act on

This file has NO physics in it. It only reads the window, calls your
simulator, and shows what comes back.

How to use it:
  - FIRST fill in the import on the line marked "START HERE". Then the window opens.
  - Do the sections in order: 1, then 2, then 3. Run after each blank:
        python app.py
  - Fill in every ___ and TODO. If your simulator uses different names, use yours.
"""

import sys
import time

from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

import c_channel_3d_simulator as sim        # START HERE: the name of your simulator file, without .py

___ = None               # placeholder for the blanks. Replace every ___.


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Arm Load Simulator")
        self.defaults = sim.Inputs()     # every box starts at your simulator's defaults
        self.stl_path = None             # set in section 1
        self.arm = None                  # set in section 1
        self.results = None              # set in section 2
        self.inputs = None               # set in section 2

        # ============ 1. IMPORT ARM ============
        browse = QPushButton("Choose STL…")
        browse.clicked.connect(self.pick_stl)
        self.arm_info = QLabel("No arm imported yet.")
        self.arm_info.setWordWrap(True)
        self.import_form = QFormLayout()
        # TODO 1b: does load_arm need anything else from the user? If so, add it here, e.g.
        #   self.units = self.add_choice(self.import_form, "STL units", ["auto", "mm", "m"])

        box1 = QGroupBox("1. Import arm")
        col1 = QVBoxLayout(box1)
        col1.addWidget(browse)
        col1.addLayout(self.import_form)
        col1.addWidget(self.arm_info)

        # ============ 2. INPUTS + RUN ============
        self.input_form = QFormLayout()
        # Example (done for you). One line per input:
        self.load_g = self.add_number(self.input_form, "Load at tip", " g",
                                      self.defaults.LOAD_MASS * 1000, step=50)
        # TODO 2a: one line for each other input a teammate would know.
        #   Which unit will THEY think in? (Look at the example: grams, not kg.)

        run_button = QPushButton("Run")
        run_button.clicked.connect(self.on_run)
        self.verdict = QLabel("")
        self.verdict.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.verdict.setWordWrap(True)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Angle (°)", "Torque (N·m)", "Safety factor"])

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

        # ---- Page layout (done): sections on the left, results on the right ----
        left = QVBoxLayout()
        left.addWidget(box1)
        left.addWidget(box2)
        left.addWidget(box3)
        left.addStretch()
        right = QVBoxLayout()
        right.addWidget(self.verdict)
        right.addWidget(self.table)
        page = QHBoxLayout()
        page.addLayout(left, 1)
        page.addLayout(right, 2)
        central = QWidget()
        central.setLayout(page)
        self.setCentralWidget(central)
        self.resize(1000, 650)

    # ------------------------------------------------------------------
    # Helpers (done). Each one adds a row to a form and returns the widget.
    # ------------------------------------------------------------------
    def add_number(self, form, label, suffix, default, low=0, high=100000, step=1):
        box = QDoubleSpinBox()
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setSuffix(suffix)
        box.setValue(default)
        form.addRow(label, box)
        return box               # read it later with  box.value()

    def add_choice(self, form, label, options):
        box = QComboBox()
        box.addItems(options)
        form.addRow(label, box)
        return box               # read it later with  box.currentText()

    def say(self, message):
        self.statusBar().showMessage(message)

    # ------------------------------------------------------------------
    # 1. IMPORT ARM
    # ------------------------------------------------------------------
    def pick_stl(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose arm STL", "", "STL files (*.stl)")
        if path:
            self.stl_path = path
            self.import_arm()

    def import_arm(self):
        # TODO 1a: load the arm with your simulator.
        self.arm = sim.load_arm(self.stl_path)

        # TODO 1c: what should a teammate see to know the import worked?
        #   (What did your simulator measure from the STL? In which units?)
        self.arm_info.setText(
        f"Successfully imported: {self.arm['stl_path'].name}\n"
        f"Units: {self.arm['units_used']}\n"
        f"Arm length: {self.arm['arm_length']:.3f} m\n"
        f"Width: {self.arm['flange_width']:.3f} m\n"
        f"Depth: {self.arm['section_depth']:.3f} m"
)
        self.say("Arm imported.")
        print(self.arm)

    # ------------------------------------------------------------------
    # 2. INPUTS + RUN
    # ------------------------------------------------------------------
    def read_inputs(self):
        """Window -> Inputs. The ONLY place where units get converted."""
        return sim.Inputs(
            stl_path=self.stl_path,
            load_mass=self.load_g.value() / 1000,       # grams -> kg
            # TODO 2a (continued): one line per input you added
        )

    def on_run(self):
        try:
            self.inputs = self.read_inputs()

            if self.arm is None:
                raise ValueError("Please import an STL file first.")

            self.results = sim.run_simulation(self.arm, self.inputs)
            self.show_results()

        except Exception as e:
        #    QMessageBox.critical(self, "Simulation Error", str(e))
            print("Simulation Error")
        # #if self.arm is None:
        #     self.say("Import an arm first (section 1).")
        #     return
        # self.inputs = self.read_inputs()

        # # TODO 2c: which inputs mean we CAN'T solve, and which only look suspicious?
        # #   Can't solve -> QMessageBox.critical(self, "title", "message") and return.
        # #   Suspicious  -> warn, but still run.

        # # TODO 2b: run the simulation.
        # start = time.perf_counter()
        # self.results = sim.run_simulation(self.arm, self.inputs)
        # self.say(f"Solved {len(self.results)} poses in {time.perf_counter() - start:.2f} s")
        # self.show_results()

    def show_results(self):
        # TODO 2d: what should a teammate see FIRST after pressing Run?
        max_torque = max(r["motor_torque"] for r in self.results)
        min_sf = min(r["safety_factor"] for r in self.results)

        if min_sf < 1:
            verdict = "FAIL — Estimated structural limit exceeded"
        elif max_torque > sim.MOTOR_CAPACITY_NM * sim.GEAR_RATIO:
            verdict = "STALL — Required torque exceeds motor capacity"
        else:
            verdict = "OK — Within estimated limits"

        self.verdict.setText(verdict)

        self.table.setRowCount(len(self.results))
        for i, r in enumerate(self.results):
            self.table.setItem(i, 0, QTableWidgetItem(f"{r['angle_deg']}"))
            self.table.setItem(i, 1, QTableWidgetItem(f"{r['motor_torque']:.2f}"))
            self.table.setItem(i, 2, QTableWidgetItem(f"{r['safety_factor']:.2f}"))

    # ------------------------------------------------------------------
    # 3. REPORT
    # ------------------------------------------------------------------
    def on_save_report(self):
        if self.results is None:
            self.say("Run first (section 2).")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save report", "arm_report.md",
                                              "Markdown (*.md)")
        if not path:
            return
        # TODO 3: write write_report() in your SIMULATOR (not here), so the
        #   command line can make the same report. Then call it here.
        #   Ask yourself: what does a teammate need to read to ACT on this?
        sim.write_report(path, ___)
        self.say(f"Saved {path}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
