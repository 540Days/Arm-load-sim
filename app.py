"""
Arm Load Simulator GUI
----------------------
This file contains the PySide6 interface and interactive PyVista viewport.
The simulation calculations remain in c_channel_3d_simulator.py.

Run with:
    python app.py

Viewport mouse controls:
    Left mouse drag (on payload) - move payload marker only
    Left mouse click/drag (on cube) - highlight/select or snap view cube
    Right mouse drag            - rotate/orbit camera
    Middle mouse drag           - pan camera
    Mouse wheel                 - zoom in/out
"""

import math
import sys
import time

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
import vtk

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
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
    QVBoxLayout,
    QWidget,
)

import c_channel_3d_simulator as sim


class CadInteractorStyle(vtk.vtkInteractorStyleTrackballCamera):
    """Custom VTK interactor style separating payload dragging and camera controls."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self._dragging_payload = False
        self._drag_plane_origin = None
        self._drag_plane_normal = None

        self.AddObserver("LeftButtonPressEvent", self._on_left_button_down)
        self.AddObserver("LeftButtonReleaseEvent", self._on_left_button_up)
        self.AddObserver("RightButtonPressEvent", self._on_right_button_down)
        self.AddObserver("RightButtonReleaseEvent", self._on_right_button_up)
        self.AddObserver("MiddleButtonPressEvent", self._on_middle_button_down)
        self.AddObserver("MiddleButtonReleaseEvent", self._on_middle_button_up)
        self.AddObserver("MouseMoveEvent", self._on_mouse_move)
        self.AddObserver("MouseWheelForwardEvent", self._on_wheel_forward)
        self.AddObserver("MouseWheelBackwardEvent", self._on_wheel_backward)

    def _hit_payload_marker(self, click_pos):
        """Return True if screen coordinates (x, y) hit the orange payload sphere."""
        marker_actor = self.window.payload_marker_actor
        if marker_actor is None or self.window.display_mesh is None:
            return False

        renderer = self.GetDefaultRenderer()
        if renderer is None:
            return False

        picker = vtk.vtkPropPicker()
        picker.PickFromListOn()
        picker.AddPickList(marker_actor)
        picker.Pick(click_pos[0], click_pos[1], 0, renderer)
        return picker.GetActor() is marker_actor

    def _screen_ray(self, display_xy):
        """Return the world-space ray (origin, direction) for the given pixel."""
        renderer = self.GetDefaultRenderer()
        if renderer is None:
            return None, None

        x, y = float(display_xy[0]), float(display_xy[1])
        renderer.SetDisplayPoint(x, y, 0.0)
        renderer.DisplayToWorld()
        near_pt = np.array(renderer.GetWorldPoint()[:3], dtype=float)

        renderer.SetDisplayPoint(x, y, 1.0)
        renderer.DisplayToWorld()
        far_pt = np.array(renderer.GetWorldPoint()[:3], dtype=float)

        ray_dir = far_pt - near_pt
        norm = np.linalg.norm(ray_dir)
        if norm < 1e-12:
            return None, None

        return near_pt, ray_dir / norm

    def _screen_to_drag_point(self, display_xy):
        """Intersect cursor ray with the camera-facing drag plane."""
        if self._drag_plane_origin is None:
            return None

        near_pt, ray_dir = self._screen_ray(display_xy)
        if near_pt is None:
            return None

        denom = float(np.dot(ray_dir, self._drag_plane_normal))
        if abs(denom) < 1e-12:
            return None

        t = float(
            np.dot(self._drag_plane_origin - near_pt, self._drag_plane_normal)
            / denom
        )
        t = float(np.clip(t, 0.0, 1.0))
        return near_pt + t * ray_dir

    def _screen_to_mesh_point(self, display_xy):
        """Return the point on the arm mesh under the cursor, if any."""
        near_pt, ray_dir = self._screen_ray(display_xy)
        if near_pt is None:
            return None
        return self.window.ray_to_mesh_point(near_pt, ray_dir)

    def _on_left_button_down(self, obj, event):
        interactor = self.GetInteractor()
        if interactor is None:
            return

        self.window.stop_camera_transition()
        click_pos = interactor.GetEventPosition()

        if self._hit_payload_marker(click_pos):
            self._dragging_payload = True

            renderer = self.GetDefaultRenderer()
            camera = renderer.GetActiveCamera() if renderer else None
            current_pos = np.asarray(
                self.window.current_payload_position(), dtype=float
            )
            self._drag_plane_origin = current_pos.copy()

            if camera is not None:
                view_dir = np.asarray(camera.GetDirectionOfProjection(), dtype=float)
                norm = np.linalg.norm(view_dir)
                self._drag_plane_normal = (
                    -view_dir / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
                )
            else:
                self._drag_plane_normal = np.array([0.0, 0.0, 1.0])
            # Intentionally do NOT call camera rotation on left-click.
            return

        self._dragging_payload = False
        # Intentionally do NOT call StartRotate() so left-click never orbits camera.

    def _on_left_button_up(self, obj, event):
        if self._dragging_payload:
            self._dragging_payload = False
            self._drag_plane_origin = None
            self._drag_plane_normal = None
            self.window.on_payload_drag_finished()
            return

        if self.state == vtk.VTKIS_ROTATE:
            self.EndRotate()

    def _on_right_button_down(self, obj, event):
        self.window.stop_camera_transition()
        if self.state != vtk.VTKIS_ROTATE:
            self.StartRotate()

    def _on_right_button_up(self, obj, event):
        if self.state == vtk.VTKIS_ROTATE:
            self.EndRotate()

    def _on_middle_button_down(self, obj, event):
        self.window.stop_camera_transition()
        if self.state != vtk.VTKIS_PAN:
            self.StartPan()

    def _on_middle_button_up(self, obj, event):
        if self.state == vtk.VTKIS_PAN:
            self.EndPan()

    def _on_mouse_move(self, obj, event):
        interactor = self.GetInteractor()
        if interactor is None:
            return

        if self._dragging_payload:
            pos = interactor.GetEventPosition()
            new_world_pos = self._screen_to_mesh_point(pos)
            if new_world_pos is None:
                new_world_pos = self._screen_to_drag_point(pos)
            if new_world_pos is not None:
                self.window.on_payload_moved(new_world_pos)
            return

        if self.state == vtk.VTKIS_ROTATE:
            self.Rotate()
        elif self.state == vtk.VTKIS_PAN:
            self.Pan()

    def _on_wheel_forward(self, obj, event):
        self.window.stop_camera_transition()
        self.OnMouseWheelForward()

    def _on_wheel_backward(self, obj, event):
        self.window.stop_camera_transition()
        self.OnMouseWheelBackward()


class CadViewCubeWidget(QWidget):
    """Onshape-inspired 3D CAD orientation cube overlaid in the top-right corner."""

    CUBE_CORNERS = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=float,
    )

    CUBE_FACES = [
        (0, 1, 5, 4, "FRONT"),
        (2, 3, 7, 6, "BACK"),
        (1, 2, 6, 5, "RIGHT"),
        (3, 0, 4, 7, "LEFT"),
        (4, 5, 6, 7, "TOP"),
        (3, 2, 1, 0, "BOTTOM"),
    ]

    CUBE_EDGES = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.window = window
        self.setFixedSize(164, 164)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._hover_target = None
        self._selected_target = None
        self._left_pressed = False

    def sync_from_camera(self):
        self.update()

    def _view_basis(self):
        """Derive camera right, up, and out-of-screen basis vectors in world space."""
        plotter = self.window.plotter
        camera = plotter.camera if plotter is not None else None
        if camera is None:
            forward = np.array([-0.577, -0.577, -0.577], dtype=float)
            up = np.array([0.0, 0.0, 1.0], dtype=float)
        else:
            forward = np.asarray(camera.direction, dtype=float)
            if np.linalg.norm(forward) < 1e-9:
                forward = np.array([0.0, 1.0, 0.0], dtype=float)
            forward = forward / np.linalg.norm(forward)
            up = np.asarray(camera.up, dtype=float)
            if np.linalg.norm(up) < 1e-9:
                up = np.array([0.0, 0.0, 1.0], dtype=float)
            up = up / np.linalg.norm(up)

        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-9:
            right = np.array([1.0, 0.0, 0.0], dtype=float)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)
        out = -forward
        return right, up, out

    def _project_point(self, pt_3d, center_2d, scale):
        right, up, out = self._view_basis()
        vx = float(np.dot(pt_3d, right))
        vy = float(np.dot(pt_3d, up))
        vz = float(np.dot(pt_3d, out))
        px = center_2d.x() + vx * scale
        py = center_2d.y() - vy * scale
        return QPointF(px, py), vz

    def _compute_arrow_hitboxes(self, center_2d, radius):
        r = radius + 16.0
        cx, cy = center_2d.x(), center_2d.y()
        return {
            "rot_left": (QPointF(cx - r, cy), "yaw", -15.0),
            "rot_right": (QPointF(cx + r, cy), "yaw", 15.0),
            "rot_up": (QPointF(cx, cy - r), "pitch", 15.0),
            "rot_down": (QPointF(cx, cy + r), "pitch", -15.0),
        }

    @staticmethod
    def _dist_point_to_segment(pt, a, b):
        abx, aby = b.x() - a.x(), b.y() - a.y()
        apx, apy = pt.x() - a.x(), pt.y() - a.y()
        ab_len2 = abx * abx + aby * aby
        if ab_len2 < 1e-9:
            return math.hypot(apx, apy)
        t = max(0.0, min(1.0, (apx * abx + apy * aby) / ab_len2))
        proj_x = a.x() + t * abx
        proj_y = a.y() + t * aby
        return math.hypot(pt.x() - proj_x, pt.y() - proj_y)

    def _hit_test(self, pos):
        center_2d = QPointF(self.width() * 0.5, self.height() * 0.5 + 4.0)
        scale = 34.0
        arrow_boxes = self._compute_arrow_hitboxes(center_2d, scale * 1.45)

        for key, (pt, _, _) in arrow_boxes.items():
            if math.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= 11.0:
                return ("arrow", key)

        proj_pts = []
        depths = []
        for corner in self.CUBE_CORNERS:
            p2, z = self._project_point(corner, center_2d, scale)
            proj_pts.append(p2)
            depths.append(z)

        # Corners first (highest precision)
        for idx, pt in enumerate(proj_pts):
            if math.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= 7.5:
                vec = self.CUBE_CORNERS[idx]
                return ("corner", f"corner_{idx}", vec)

        # Edges next
        for e_idx, (i0, i1) in enumerate(self.CUBE_EDGES):
            d = self._dist_point_to_segment(pos, proj_pts[i0], proj_pts[i1])
            if d <= 6.0:
                vec = self.CUBE_CORNERS[i0] + self.CUBE_CORNERS[i1]
                return ("edge", f"edge_{e_idx}", vec)

        # Visible faces ordered front-to-back
        face_entries = []
        for idx0, idx1, idx2, idx3, label in self.CUBE_FACES:
            avg_z = (depths[idx0] + depths[idx1] + depths[idx2] + depths[idx3]) / 4.0
            n_vec = np.cross(
                self.CUBE_CORNERS[idx1] - self.CUBE_CORNERS[idx0],
                self.CUBE_CORNERS[idx3] - self.CUBE_CORNERS[idx0],
            )
            _, _, out = self._view_basis()
            if np.dot(n_vec, out) > -0.05:
                poly = QPolygonF([proj_pts[idx0], proj_pts[idx1], proj_pts[idx2], proj_pts[idx3]])
                face_entries.append((avg_z, label, poly, n_vec))

        face_entries.sort(key=lambda item: item[0], reverse=True)
        for _, label, poly, n_vec in face_entries:
            if poly.containsPoint(pos, Qt.FillRule.OddEvenFill):
                return ("face", label, n_vec)

        return None

    def _activate_target(self, hit):
        if hit is None:
            return
        kind = hit[0]
        if kind == "arrow":
            _, key = hit
            center_2d = QPointF(self.width() * 0.5, self.height() * 0.5 + 4.0)
            boxes = self._compute_arrow_hitboxes(center_2d, 34.0 * 1.45)
            _, axis_mode, deg = boxes[key]
            self.window.rotate_camera_increment(axis_mode, deg)
        elif kind in ("face", "edge", "corner"):
            _, _, direction_vec = hit
            self.window.animate_camera_to_direction(direction_vec)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._left_pressed = True
            hit = self._hit_test(event.position())
            self._selected_target = hit[1] if hit else None
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        hit = self._hit_test(event.position())
        new_hover = hit[1] if hit else None
        if new_hover != self._hover_target:
            self._hover_target = new_hover
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._left_pressed:
            self._left_pressed = False
            hit = self._hit_test(event.position())
            if hit is not None and hit[1] == self._selected_target:
                self._activate_target(hit)
            self._selected_target = None
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        self._hover_target = None
        if not self._left_pressed:
            self._selected_target = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w, h = float(self.width()), float(self.height())
        center_2d = QPointF(w * 0.5, h * 0.5 + 4.0)
        scale = 34.0

        # Subtle backdrop badge in top-right corner
        painter.setPen(QPen(QColor(95, 108, 128, 140), 1.0))
        painter.setBrush(QBrush(QColor(28, 32, 39, 185)))
        painter.drawRoundedRect(2, 2, int(w - 4), int(h - 4), 10, 10)

        right, up, out = self._view_basis()

        proj_pts = []
        depths = []
        for corner in self.CUBE_CORNERS:
            p2, z = self._project_point(corner, center_2d, scale)
            proj_pts.append(p2)
            depths.append(z)

        # Draw visible faces back-to-front
        visible_faces = []
        for idx0, idx1, idx2, idx3, label in self.CUBE_FACES:
            avg_z = (depths[idx0] + depths[idx1] + depths[idx2] + depths[idx3]) / 4.0
            n_vec = np.cross(
                self.CUBE_CORNERS[idx1] - self.CUBE_CORNERS[idx0],
                self.CUBE_CORNERS[idx3] - self.CUBE_CORNERS[idx0],
            )
            if np.dot(n_vec, out) > -0.05:
                visible_faces.append((avg_z, idx0, idx1, idx2, idx3, label))

        visible_faces.sort(key=lambda item: item[0])

        font = QFont("Sans Serif", 7, QFont.Weight.Bold)
        painter.setFont(font)

        for _, i0, i1, i2, i3, label in visible_faces:
            poly = QPolygonF([proj_pts[i0], proj_pts[i1], proj_pts[i2], proj_pts[i3]])
            is_selected = self._selected_target == label
            is_hover = self._hover_target == label

            if is_selected:
                fill = QColor("#3B82F6")
            elif is_hover:
                fill = QColor("#4B6584")
            else:
                fill = QColor("#3A414D")

            painter.setPen(QPen(QColor("#CBD5E1"), 1.2))
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(poly)

            cx = (
                proj_pts[i0].x() + proj_pts[i1].x() + proj_pts[i2].x() + proj_pts[i3].x()
            ) / 4.0
            cy = (
                proj_pts[i0].y() + proj_pts[i1].y() + proj_pts[i2].y() + proj_pts[i3].y()
            ) / 4.0
            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(
                QPointF(cx - 18.0, cy + 3.0),
                label,
            )

        # Draw edges with hover/selection highlight
        for e_idx, (a, b) in enumerate(self.CUBE_EDGES):
            edge_id = f"edge_{e_idx}"
            active = edge_id in (self._hover_target, self._selected_target)
            painter.setPen(
                QPen(
                    QColor("#60A5FA" if active else "#94A3B8"),
                    2.6 if active else 1.2,
                )
            )
            painter.drawLine(proj_pts[a], proj_pts[b])

        # Draw corners with hover/selection highlight
        for c_idx, pt in enumerate(proj_pts):
            corner_id = f"corner_{c_idx}"
            active = corner_id in (self._hover_target, self._selected_target)
            radius = 4.6 if active else 2.8
            painter.setPen(QPen(QColor("#0F172A"), 1.0))
            painter.setBrush(QBrush(QColor("#F59E0B" if active else "#E2E8F0")))
            painter.drawEllipse(pt, radius, radius)

        # Draw coloured X, Y, Z axis indicators from bottom-left origin badge
        axis_origin = QPointF(24.0, h - 22.0)
        axis_len = 15.0
        axes_spec = [
            (np.array([1.0, 0.0, 0.0]), QColor("#EF4444"), "X"),
            (np.array([0.0, 1.0, 0.0]), QColor("#22C55E"), "Y"),
            (np.array([0.0, 0.0, 1.0]), QColor("#3B82F6"), "Z"),
        ]
        painter.setFont(QFont("Sans Serif", 7, QFont.Weight.Bold))
        for vec, col, axis_label in axes_spec:
            dx = float(np.dot(vec, right)) * axis_len
            dy = -float(np.dot(vec, up)) * axis_len
            tip = QPointF(axis_origin.x() + dx, axis_origin.y() + dy)
            painter.setPen(QPen(col, 2.0))
            painter.drawLine(axis_origin, tip)
            painter.drawText(QPointF(tip.x() + 2.0, tip.y() + 3.0), axis_label)

        # Draw incremental rotation arrow handles around cube
        arrow_boxes = self._compute_arrow_hitboxes(center_2d, scale * 1.45)
        arrow_symbols = {
            "rot_left": "◀",
            "rot_right": "▶",
            "rot_up": "▲",
            "rot_down": "▼",
        }
        for key, (pt, _, _) in arrow_boxes.items():
            active = key in (self._hover_target, self._selected_target)
            painter.setPen(QPen(QColor("#93C5FD" if active else "#CBD5E1"), 1.2))
            painter.setBrush(
                QBrush(QColor("#2563EB" if active else "#1E293B"))
            )
            painter.drawEllipse(pt, 8.0, 8.0)
            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(QPointF(pt.x() - 4.0, pt.y() + 3.5), arrow_symbols[key])

        painter.end()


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
        self.show_mesh_edges = False
        self.show_coordinate_axes = True

        # Camera transition animation state
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._step_camera_transition)
        self._anim_step = 0
        self._anim_total_steps = 14
        self._anim_start_pos = None
        self._anim_target_pos = None
        self._anim_start_up = None
        self._anim_target_up = None

        self._build_ui()
        self.statusBar().showMessage("Ready")

    def _build_ui(self):
        left = QVBoxLayout()
        left.addWidget(self._build_import_section())
        left.addWidget(self._build_inputs_section())
        left.addWidget(self._build_report_section())
        left.addStretch()

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_model_tab(), "3D Model")
        self.tabs.addTab(self._build_results_tab(), "Results Table")

        page = QHBoxLayout()
        page.addLayout(left, 1)
        page.addWidget(self.tabs, 2)

        central = QWidget()
        central.setLayout(page)
        self.setCentralWidget(central)

    def _build_import_section(self):
        browse = QPushButton("Choose STL…")
        browse.clicked.connect(self.pick_stl)

        self.arm_info = QLabel("No arm imported yet.")
        self.arm_info.setWordWrap(True)

        point_form = QFormLayout()
        for label, attr in [
            ("Pivot X", "pivot_x"),
            ("Pivot Y", "pivot_y"),
            ("Pivot Z", "pivot_z"),
            ("Payload X", "mass_x"),
            ("Payload Y", "mass_y"),
            ("Payload Z", "mass_z"),
        ]:
            setattr(
                self, attr,
                self.add_number(point_form, label, " mm", 0,
                                low=-100000, high=100000)
            )

        self.mass_x.valueChanged.connect(self.update_payload_visuals)
        self.mass_y.valueChanged.connect(self.update_payload_visuals)
        self.mass_z.valueChanged.connect(self.update_payload_visuals)

        point_box = QGroupBox("Mechanical Reference Points")
        point_layout = QVBoxLayout(point_box)
        point_layout.addLayout(point_form)

        box = QGroupBox("1. Import arm")
        layout = QVBoxLayout(box)
        layout.addWidget(browse)
        layout.addWidget(self.arm_info)
        layout.addWidget(point_box)
        return box

    def _build_inputs_section(self):
        input_form = QFormLayout()
        self.material_choice = self.add_choice(
            input_form, "Material", list(sim.MATERIALS.keys())
        )
        self.load_g = self.add_number(
            input_form, "Load at tip", " g",
            self.defaults.LOAD_MASS * 1000, step=50,
        )
        self.load_g.valueChanged.connect(self.update_payload_visuals)

        run_button = QPushButton("Run")
        run_button.clicked.connect(self.on_run)

        box = QGroupBox("2. Inputs + run")
        layout = QVBoxLayout(box)
        layout.addLayout(input_form)
        layout.addWidget(run_button)
        return box

    def _build_report_section(self):
        report_button = QPushButton("Save report…")
        report_button.clicked.connect(self.on_save_report)

        box = QGroupBox("3. Report")
        layout = QVBoxLayout(box)
        layout.addWidget(report_button)
        return box

    def _build_model_tab(self):
        self.model_tab = QWidget()
        layout = QVBoxLayout(self.model_tab)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plotter = QtInteractor(self.model_tab)
        layout.addWidget(self.plotter.interactor)
        self.plotter.set_background("#252525")

        self.view_cube = CadViewCubeWidget(self, parent=self.plotter.interactor)
        self.view_cube.setVisible(self.show_coordinate_axes)
        self._position_view_cube()

        self.payload_hint = QLabel(
            "Payload position: drag the orange sphere across the model surface, "
            "or edit Payload X / Y / Z. Right-drag orbits, middle-drag pans."
        )
        self.payload_hint.setStyleSheet("color: #B8C0CC; padding: 4px;")
        layout.addWidget(self.payload_hint)

        self.create_view_toolbar(layout)

        self.payload_marker_actor = None
        self.payload_widget_radius = 0.0
        self.force_arrow_actor = None
        self.force_label_actor = None
        self._updating_payload_fields = False
        self._updating_payload_marker = False

        # Simulation gravity acts as -FY; express that in the viewport/STL
        # coordinate system so the arrow points the right way.
        inv_transform = np.linalg.inv(sim.COORDINATE_TRANSFORM)
        self.gravity_direction_viewport = (
            inv_transform @ np.array([0, -1, 0], dtype=float)
        )

        self._configure_interactor_style()
        self.plotter.camera.AddObserver(
            "ModifiedEvent", lambda *_: self.view_cube.sync_from_camera()
        )

        return self.model_tab

    def _build_results_tab(self):
        self.verdict = QLabel("")
        self.verdict.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.verdict.setWordWrap(True)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(
            ["Angle (°)", "Torque (N·m)", "Safety factor"]
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(self.verdict)
        layout.addWidget(self.table)
        return tab

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_view_cube()

    def _position_view_cube(self):
        if hasattr(self, "view_cube") and hasattr(self, "plotter"):
            parent_w = self.plotter.interactor.width()
            margin = 12
            x = max(margin, parent_w - self.view_cube.width() - margin)
            self.view_cube.move(x, margin)
            self.view_cube.raise_()

    def _configure_interactor_style(self):
        """Attach custom non-conflicting interaction style to the VTK interactor."""
        if self.plotter is None or self.plotter.interactor is None:
            return
        style = CadInteractorStyle(self)
        self.plotter.interactor.SetInteractorStyle(style)
        self._interactor_style = style

    def stop_camera_transition(self):
        if self._anim_timer.isActive():
            self._anim_timer.stop()

    def _start_camera_transition(self, target_pos, target_up):
        if self.display_mesh is None:
            return
        cam = self.plotter.camera
        self._anim_start_pos = np.asarray(cam.position, dtype=float)
        self._anim_target_pos = np.asarray(target_pos, dtype=float)
        self._anim_start_up = np.asarray(cam.up, dtype=float)
        self._anim_target_up = np.asarray(target_up, dtype=float)
        self._anim_step = 0
        self._anim_timer.start()

    def _step_camera_transition(self):
        self._anim_step += 1
        t = min(1.0, self._anim_step / float(self._anim_total_steps))
        # Smooth ease-in-out cubic interpolation
        ease = t * t * (3.0 - 2.0 * t)

        pos = (1.0 - ease) * self._anim_start_pos + ease * self._anim_target_pos
        up = (1.0 - ease) * self._anim_start_up + ease * self._anim_target_up
        norm_up = np.linalg.norm(up)
        if norm_up > 1e-9:
            up = up / norm_up

        cam = self.plotter.camera
        cam.position = tuple(pos)
        cam.up = tuple(up)
        self.plotter.render()
        self.view_cube.sync_from_camera()

        if self._anim_step >= self._anim_total_steps:
            self._anim_timer.stop()

    def animate_camera_to_direction(self, direction_vec):
        """Smoothly move camera along direction_vec looking at focal_point."""
        if self.display_mesh is None:
            return
        vec = np.asarray(direction_vec, dtype=float)
        norm = np.linalg.norm(vec)
        if norm < 1e-9:
            return
        unit_dir = vec / norm

        cam = self.plotter.camera
        focal = np.asarray(cam.focal_point, dtype=float)
        dist = max(float(np.linalg.norm(np.asarray(cam.position) - focal)), 1e-3)

        # Choose sensible view-up perpendicular to unit_dir
        world_up = np.array([0.0, 0.0, 1.0], dtype=float)
        if abs(float(np.dot(unit_dir, world_up))) > 0.96:
            world_up = np.array([0.0, 1.0, 0.0], dtype=float)
        right = np.cross(world_up, unit_dir)
        right = right / np.linalg.norm(right)
        target_up = np.cross(unit_dir, right)
        target_up = target_up / np.linalg.norm(target_up)

        target_pos = focal + unit_dir * dist
        self._start_camera_transition(target_pos, target_up)

    def rotate_camera_increment(self, axis_mode, deg):
        """Rotate camera around focal point by deg in yaw (screen up) or pitch (screen right)."""
        if self.display_mesh is None:
            return
        cam = self.plotter.camera
        focal = np.asarray(cam.focal_point, dtype=float)
        pos = np.asarray(cam.position, dtype=float)
        offset = pos - focal
        up = np.asarray(cam.up, dtype=float)
        up = up / max(float(np.linalg.norm(up)), 1e-9)

        view_dir = -offset / max(float(np.linalg.norm(offset)), 1e-9)
        right = np.cross(view_dir, up)
        right = right / max(float(np.linalg.norm(right)), 1e-9)

        axis = up if axis_mode == "yaw" else right
        rad = math.radians(deg)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)

        # Rodrigues' rotation formula
        rot_offset = (
            offset * cos_a
            + np.cross(axis, offset) * sin_a
            + axis * float(np.dot(axis, offset)) * (1.0 - cos_a)
        )
        rot_up = (
            up * cos_a
            + np.cross(axis, up) * sin_a
            + axis * float(np.dot(axis, up)) * (1.0 - cos_a)
        )
        self._start_camera_transition(focal + rot_offset, rot_up)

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

            # Default payload position: end of the arm.  Block the field
            # callbacks to avoid redundant viewport updates while setting
            # all three coordinates, then refresh the marker and arrow once.
            self._updating_payload_fields = True
            try:
                self.mass_x.setValue(0)
                self.mass_y.setValue(self.arm["arm_length"] * 1000)
                self.mass_z.setValue(0)
            finally:
                self._updating_payload_fields = False

            self.update_payload_visuals()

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

    def _add_mesh_actor(self, show_edges=None):
        """Add the arm mesh to the plotter using the shared CAD material."""
        if show_edges is None:
            show_edges = self.show_mesh_edges
        self.mesh_actor = self.plotter.add_mesh(
            self.display_mesh,
            color="#B8C0CC",
            show_edges=show_edges,
            smooth_shading=True,
            lighting=True,
            ambient=0.25,
            diffuse=0.72,
            specular=0.05,
            specular_power=16,
        )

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

        # Do not decimate: preserve holes, thin walls, and detailed features.
        self.display_mesh = pv.PolyData(vertices, pv_faces)

        # Recompute normals for consistent STL surface shading.
        self.display_mesh = self.display_mesh.compute_normals(
            cell_normals=False,
            point_normals=True,
            consistent_normals=True,
            auto_orient_normals=True,
            inplace=False,
        )

        self.stop_camera_transition()
        self.plotter.clear()
        self.mesh_actor = None
        self.payload_marker_actor = None
        self.force_arrow_actor = None
        self.force_label_actor = None

        self._add_mesh_actor()

        self.plotter.view_isometric()
        self.plotter.reset_camera()

        # Add the draggable payload marker actor and force arrow.
        self.add_payload_widget()
        self.update_payload_visuals()
        self._position_view_cube()
        self.view_cube.sync_from_camera()
        self.plotter.render()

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

    def ray_to_mesh_point(self, ray_origin, ray_direction):
        """Return the intersection of a world ray with the imported arm mesh."""
        if self.arm is None:
            return None
        return sim.ray_intersect_arm(self.arm, ray_origin, ray_direction)

    def _sphere_widget_radius(self):
        """Return a radius that is readable but not obstructive for the mesh."""
        if self.display_mesh is None:
            return 0.002

        bounds = self.display_mesh.bounds
        dimensions = (
            bounds[1] - bounds[0],
            bounds[3] - bounds[2],
            bounds[5] - bounds[4],
        )
        return max(max(dimensions) * 0.022, 0.0025)

    def add_payload_widget(self):
        """Create the orange sphere actor representing the payload point."""
        if self.display_mesh is None:
            return

        if self.payload_marker_actor is not None:
            self.plotter.remove_actor(self.payload_marker_actor, render=False)
            self.payload_marker_actor = None

        self.payload_widget_radius = self._sphere_widget_radius()
        sphere = pv.Sphere(
            radius=self.payload_widget_radius,
            center=(0.0, 0.0, 0.0),
            theta_resolution=24,
            phi_resolution=24,
        )
        self.payload_marker_actor = self.plotter.add_mesh(
            sphere,
            color="#FF8C32",
            smooth_shading=True,
            lighting=True,
            ambient=0.30,
            diffuse=0.70,
            specular=0.08,
            specular_power=16,
        )
        center = np.asarray(self.current_payload_position(), dtype=float)
        self.payload_marker_actor.SetPosition(
            float(center[0]), float(center[1]), float(center[2])
        )

    def on_payload_moved(self, center):
        """Update the GUI coordinates whenever the payload sphere is dragged."""
        if self._updating_payload_fields or self._updating_payload_marker:
            return

        x, y, z = np.asarray(center, dtype=float) * 1000

        self._updating_payload_fields = True
        try:
            self.mass_x.setValue(float(x))
            self.mass_y.setValue(float(y))
            self.mass_z.setValue(float(z))
        finally:
            self._updating_payload_fields = False

        self.update_payload_visuals(update_marker=True)

        self.say(
            f"Payload position: X {x:.1f} mm, "
            f"Y {y:.1f} mm, Z {z:.1f} mm"
        )

    def on_payload_drag_finished(self):
        """Re-run the simulation after the user releases the payload marker."""
        if self.arm is not None and self.results is not None:
            self.on_run()

    def update_payload_visuals(self, update_marker=True):
        """Synchronise the payload marker, force arrow and label."""
        if self.display_mesh is None or self._updating_payload_marker:
            return

        self._updating_payload_marker = True
        try:
            if update_marker:
                center = np.asarray(self.current_payload_position(), dtype=float)
                if self.payload_marker_actor is None:
                    self.add_payload_widget()
                else:
                    self.payload_marker_actor.SetPosition(
                        float(center[0]), float(center[1]), float(center[2])
                    )

            self._update_force_arrow()
            self.plotter.render()
        finally:
            self._updating_payload_marker = False

    def _force_arrow_length(self, force):
        """Scale arrow length with force, clamped to keep it usable."""
        bounds = self.display_mesh.bounds
        dimensions = (
            bounds[1] - bounds[0],
            bounds[3] - bounds[2],
            bounds[5] - bounds[4],
        )
        largest_dimension = max(dimensions)

        min_length = max(largest_dimension * 0.05, 0.005)
        max_length = largest_dimension * 0.4
        scaled = force * (largest_dimension / 200.0)

        return float(np.clip(scaled, min_length, max_length))

    def _update_force_arrow(self):
        """Draw/re-draw the gravitational force arrow and magnitude label."""
        if self.display_mesh is None:
            return

        if self.force_arrow_actor is not None:
            self.plotter.remove_actor(self.force_arrow_actor, render=False)
            self.force_arrow_actor = None

        if self.force_label_actor is not None:
            self.plotter.remove_actor(self.force_label_actor, render=False)
            self.force_label_actor = None

        payload_pos = np.asarray(self.current_payload_position(), dtype=float)
        mass_kg = self.load_g.value() / 1000.0
        force = mass_kg * sim.GRAVITY
        length = self._force_arrow_length(force)

        arrow = pv.Arrow(
            start=(0, 0, 0),
            direction=self.gravity_direction_viewport,
            tip_length=0.25,
            tip_radius=0.12,
            shaft_radius=0.05,
            shaft_resolution=16,
        )
        arrow.points = arrow.points * length + payload_pos

        self.force_arrow_actor = self.plotter.add_mesh(
            arrow,
            color="#E63946",
            smooth_shading=True,
            lighting=True,
            ambient=0.30,
            diffuse=0.70,
            specular=0.08,
            specular_power=16,
        )

        label_pos = payload_pos + self.gravity_direction_viewport * length
        self.force_label_actor = self.plotter.add_point_labels(
            [label_pos],
            [f"{force:.1f} N"],
            font_size=14,
            text_color="white",
            show_points=False,
            shape=None,
            always_visible=True,
        )

    # ------------------------------------------------------------------
    # VIEWPORT CAMERA CONTROLS
    # ------------------------------------------------------------------

    def fit_model(self):
        if self.display_mesh is None:
            return

        self.stop_camera_transition()
        self.plotter.reset_camera()
        self.view_cube.sync_from_camera()
        self.plotter.render()

    def view_isometric(self):
        if self.display_mesh is None:
            return

        self.animate_camera_to_direction(np.array([1.0, -1.0, 1.0], dtype=float))

    def set_model_view(self, view):
        if self.display_mesh is None:
            return

        direction_map = {
            "front": np.array([0.0, -1.0, 0.0], dtype=float),
            "back": np.array([0.0, 1.0, 0.0], dtype=float),
            "top": np.array([0.0, 0.0, 1.0], dtype=float),
            "bottom": np.array([0.0, 0.0, -1.0], dtype=float),
            "right": np.array([1.0, 0.0, 0.0], dtype=float),
            "left": np.array([-1.0, 0.0, 0.0], dtype=float),
        }
        target_dir = direction_map.get(view)
        if target_dir is None:
            return

        self.animate_camera_to_direction(target_dir)

    # ------------------------------------------------------------------
    # VIEWPORT DISPLAY CONTROLS
    # ------------------------------------------------------------------

    def toggle_mesh_edges(self, enabled):
        self.show_mesh_edges = enabled

        if self.display_mesh is None:
            return

        if self.mesh_actor is not None:
            self.plotter.remove_actor(self.mesh_actor, render=False)

        self._add_mesh_actor(show_edges=enabled)
        self.plotter.render()

    def toggle_coordinate_axes(self, enabled):
        self.show_coordinate_axes = enabled
        self.view_cube.setVisible(enabled)
        if enabled:
            self._position_view_cube()
            self.view_cube.sync_from_camera()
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
            material=self.material_choice.currentText()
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
        self.stop_camera_transition()
        self.payload_marker_actor = None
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