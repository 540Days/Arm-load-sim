"""The 3D view: the arm and any other members, the joints, the pivot line, the payload and the force arrow.

Everything is drawn in room axes (see simulation/geometry.py), so up on the
screen is up in the room. The model itself is never rebuilt when the arm
swings. Only the matrix that places it changes. Other members are instances of the same mesh: one
copy of the triangles, drawn again with each member's own matrix.
"""

import math
import os
from typing import Any

os.environ["QT_API"] = "pyside6"   # pyvistaqt has to use the same Qt as the window

import numpy as np
import pyvista as pv
from numpy.typing import ArrayLike
from PySide6.QtCore import QEasingCurve, QEvent, QObject, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QCursor, QGuiApplication, QWheelEvent
from PySide6.QtWidgets import QFrame, QLabel, QToolTip, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from scipy.spatial.transform import Rotation, Slerp
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import VTKIS_NONE, VTKIS_PAN, VTKIS_ROTATE

from gui.theme import ACCENT, AXIS_COLOURS, WINDOW
from gui.view_cube import FACE_DIRECTIONS, ViewCube
from simulation.assembly import FIRST_MEMBER, PAYLOAD, REVOLUTE, SHOULDER, Assembly, describe_axis
from simulation.engine import GRAVITY, Beam, Inputs, payload_force
from simulation.geometry import PIVOT_AXIS, SWING_PLANES, Arm, arm_pose, plane_label, ray_intersect_arm
from visualisation.force_display import LONGEST, ForceDisplay, Label, aim, draw_on_top
from simulation.materials import MATERIALS
from visualisation.stress_heatmap import (
    MEMBER_ARRAY,
    HeatmapMode,
    StressHeatmap,
    StressPeak,
    lookup_table,
    scalar_bar_for,
    shared_scale,
)
from visualisation.units import grams, mpa, newtons, safety_text

BACKGROUND = WINDOW
ARM_COLOUR = "#B8C0CC"
PAYLOAD_COLOUR = "#FF8C32"
PIVOT_COLOUR = "#FFFFFF"
GRID_COLOUR = "#3A404C"
MEMBER_COLOUR = "#9AA6B6"   # added members, a little darker than the first, so it stays easy to find
JOINT_COLOUR = "#C084FC"
# A part under the pointer, and the selected part. The arm keeps its heatmap colours either way.
HOVER = {"arm": "#D6DEEA", "pivot": "#9CC6FF", "payload": "#FFB070", "member": "#C8D2DE", "joint": "#DDB8FF"}
SELECTED = {"arm": "#8DB4EE", "pivot": ACCENT, "payload": ACCENT, "member": "#8DB4EE", "joint": ACCENT}
EDIT_JOINT_COLOUR = "#F59E0B"    # active joint and its axis line while adjusting its angle
EDIT_MOVING_COLOUR = "#9BC4F8"   # downstream members rotating during joint-angle preview
CLICK_SLOP = 4   # pixels the pointer may move between press and release and still count as a click

VIEWS = {name.title(): direction for name, direction in FACE_DIRECTIONS.items()}
VIEWS["Isometric"] = np.array([1.0, 1.0, 1.0])
OPENING_VIEW = np.array([0.43, 0.34, 0.84])   # mostly from the front

START_HINT = "Choose an STL file to see the arm here."
HINT = ("Click a part to select it · drag the payload to move it · orbit: right-drag or twist · "
        "pan: middle-drag or two fingers · zoom: wheel or pinch")
ROLL_HINT = "The arm stays level and rolls around its own length.\n" + HINT

TURN_KEYS = {
    Qt.Key.Key_Left: ("yaw", -15.0),
    Qt.Key.Key_Right: ("yaw", 15.0),
    Qt.Key.Key_Up: ("pitch", -15.0),
    Qt.Key.Key_Down: ("pitch", 15.0),
}
ORBIT_SPEED = 200.0   # degrees for a drag across the whole view, as in VTK
ZOOM_KEYS = {Qt.Key.Key_Plus: 1.1, Qt.Key.Key_Equal: 1.1, Qt.Key.Key_Minus: 1 / 1.1}
WHEEL_ZOOM = 1.21   # per notch of the wheel, the step VTK's own wheel used
NOTCH = 120         # what Qt counts for one notch


def view_axes(direction: ArrayLike) -> np.ndarray:
    """Right, up and toward-the-viewer for a camera that looks from here."""
    out = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    up = np.array([0.0, 1.0, 0.0])
    if abs(out[1]) > 0.96:
        up = np.array([0.0, 0.0, -out[1]])   # from above or below, X still points right
    right = np.cross(up, out)
    right /= np.linalg.norm(right)
    return np.column_stack([right, np.cross(out, right), out])


def turned(axes: np.ndarray, yaw: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    """Camera axes after turning sideways and down by these degrees.

    Sideways is always around the vertical, so the picture stays level and
    gravity points down on screen. The camera can't go over the top or under.
    """
    height = math.degrees(math.asin(np.clip(axes[1, 2], -1, 1)))
    pitch = min(max(pitch, height - 90), height + 90)
    down = Rotation.from_rotvec(axes[:, 0] * math.radians(pitch))
    return (Rotation.from_rotvec([0, math.radians(yaw), 0]) * down).as_matrix() @ axes


def placed(turn: np.ndarray, shift: ArrayLike) -> np.ndarray:
    """A 4x4 matrix from a 3x3 turn (which may also scale) and a shift."""
    matrix = np.eye(4)
    matrix[:3, :3] = turn
    matrix[:3, 3] = shift
    return matrix


class MouseControls(vtkInteractorStyleTrackballCamera):
    """Left drag moves the payload, right drag orbits, middle drag pans. The wheel is handled by the Viewport."""

    def __init__(self, view: "Viewport") -> None:
        super().__init__()
        self._view = view
        self._dragging = False
        self._pressed_at = None
        for event, action in {
            "LeftButtonPressEvent": self._left_down,
            "LeftButtonReleaseEvent": self._left_up,
            "RightButtonPressEvent": self._right_down,
            "RightButtonReleaseEvent": self._right_up,
            "MiddleButtonPressEvent": self._middle_down,
            "MiddleButtonReleaseEvent": self._middle_up,
            "MouseMoveEvent": self._move,
        }.items():
            self.AddObserver(event, action)

    def _grab(self) -> tuple[int, int]:
        """Stop any camera move and tell VTK which view the pointer is in."""
        self._view.stop_motion()
        x, y = self.GetInteractor().GetEventPosition()
        self.FindPokedRenderer(x, y)
        return x, y

    def _left_down(self, *_: Any) -> None:
        self._pressed_at = self._grab()
        self._dragging = self._view.payload_under(*self._pressed_at)
        if self._dragging:
            self._view.picked.emit("payload")

    def _left_up(self, *_: Any) -> None:
        if self._dragging:
            self._dragging = False
            self._view.payload_dropped.emit()
            return
        # A click, not a drag, picks what is under the pointer, or nothing.
        x, y = self.GetInteractor().GetEventPosition()
        if self._pressed_at is not None and math.dist(self._pressed_at, (x, y)) <= CLICK_SLOP:
            self._view.picked.emit(self._view.part_at(x, y))
        self._pressed_at = None

    def _right_down(self, *_: Any) -> None:
        self._grab()
        self.StartRotate()

    def _right_up(self, *_: Any) -> None:
        if self.GetState() == VTKIS_ROTATE:
            self.EndRotate()

    def _middle_down(self, *_: Any) -> None:
        self._grab()
        self.StartPan()

    def _middle_up(self, *_: Any) -> None:
        if self.GetState() == VTKIS_PAN:
            self.EndPan()

    def _move(self, *_: Any) -> None:
        if self._dragging:
            self._view.drag_payload(*self.GetInteractor().GetEventPosition())
        elif self.GetState() == VTKIS_ROTATE:
            pointer = self.GetInteractor()
            across, up = np.subtract(pointer.GetEventPosition(), pointer.GetLastEventPosition()) / pointer.GetSize()
            self._view.orbit(-ORBIT_SPEED * across, ORBIT_SPEED * up)
        elif self.GetState() == VTKIS_PAN:
            self.Pan()
        elif self.GetState() == VTKIS_NONE:
            self._view.hover_at(*self.GetInteractor().GetEventPosition())


class Viewport(QFrame):
    payload_moved = Signal(object)   # new payload place in arm axes, metres
    payload_dropped = Signal()
    picked = Signal(object)          # "arm", "pivot", "payload", "member:M2", "joint:J1", or None for empty space
    projection_changed = Signal(bool)   # the view switched itself to or from orthographic

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewport")
        self.arm = None
        self.mesh = None
        self.arm_actor = None
        self.pose = np.eye(4)
        self.payload_place = np.zeros(3)   # in room axes
        self._inputs = None
        self._edges = False
        self._heatmap = None
        self._heatmap_mode = HeatmapMode.NORMAL_STRESS
        self._heatmap_scalar_bar = None
        self._heatmap_peak = None
        self._heatmap_cap = None
        self._heatmap_visible = False
        self._hover = None
        self._selected = None
        self._edit_joint = None       # joint id currently in angle-preview mode, if any
        self._edit_moving = set()     # member ids rotating downstream of _edit_joint
        self._guides = True      # the floor grid and the axis arrows
        self._grid_key = None
        self.assembly = None
        self.member_actors = {}   # member id -> actor, for every member but the first
        self.joint_actors = {}    # joint id -> (dot, axis line), for every joint but the shoulder
        self._geometry_meshes = {}    # id(arm) -> pv.PolyData with smooth normals
        self._geometry_heatmaps = {}  # id(arm) -> StressHeatmap
        self._member_geometry = {}    # member id -> id(arm) currently bound to its actor

        self.plotter = QtInteractor(self)
        self.plotter.set_background(BACKGROUND)
        self.plotter.setAcceptDrops(False)   # a dropped file would be drawn but never analysed
        self.plotter.setAccessibleName("3D view of the arm")
        self.plotter.setAccessibleDescription("Arrow keys turn the view. Plus and minus zoom.")
        self.plotter.installEventFilter(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(self.plotter)

        self.cube = ViewCube(self.plotter)
        self.cube.direction_chosen.connect(self.look_from)
        self.cube.turn_chosen.connect(self.turn)
        self.hint = QLabel(START_HINT, self.plotter)
        self.hint.setObjectName("hint")
        self.hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hint.setWordWrap(True)

        self._heatmap_info = QLabel("", self.plotter)
        self._heatmap_info.setObjectName("heatmapInfo")
        self._heatmap_info.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._heatmap_info.setVisible(False)

        self._peak_marker = self.plotter.add_mesh(
            pv.Sphere(radius=1, theta_resolution=16, phi_resolution=16),
            color="#FF3333", smooth_shading=True, ambient=0.4, diffuse=0.7,
            pickable=False, reset_camera=False, render=False,
        )
        draw_on_top(self._peak_marker)
        self._peak_label = Label(self.plotter, "", colour="#FF8A8A", size=12, centred=False)
        self._peak_marker.SetVisibility(False)
        self._peak_label.SetVisibility(False)

        self._build_markers()

        self._motion = QVariantAnimation(self)
        self._motion.setDuration(224)
        self._motion.setStartValue(0.0)
        self._motion.setEndValue(1.0)
        self._motion.setEasingCurve(QEasingCurve.Type.InOutQuad)
        self._motion.valueChanged.connect(self._motion_step)
        self._goal = None

        self._set_camera(view_axes(OPENING_VIEW), np.zeros(3), 1.0)
        self.plotter.camera.AddObserver("ModifiedEvent", lambda *_: (self._sync_cube(), self._size_markers()))
        self._sync_cube()
        self._controls = MouseControls(self)
        self.plotter.iren.style = self._controls

    # -------------------- Drawing --------------------

    def _build_markers(self) -> None:
        """Everything except the arm. Hidden until an arm is loaded."""
        plotter, ratio = self.plotter, self.devicePixelRatioF()
        options = {"pickable": False, "reset_camera": False, "render": False}

        self._dashes = pv.line_segments_from_points(np.zeros((24, 3)))
        self.pivot_line = plotter.add_mesh(
            self._dashes, color="white", line_width=1.5 * ratio, lighting=False, **options)
        self.pivot_label = Label(plotter, " Pivot line ", size=13)

        self.axis_arrows, self.axis_labels = {}, {}
        for i, (name, colour) in enumerate(AXIS_COLOURS.items()):
            arrow = pv.Arrow(direction=np.eye(3)[i], tip_length=0.24, tip_radius=0.075, shaft_radius=0.022)
            self.axis_arrows[name] = plotter.add_mesh(
                arrow, color=colour, smooth_shading=True, ambient=0.5, diffuse=0.6, **options)
            self.axis_labels[name] = Label(plotter, name, colour, size=14, bold=True)

        # A floor grid under the whole swing, in round steps, to judge size and level by.
        self._grid_lines = pv.line_segments_from_points(np.zeros((2, 3)))
        self.grid = plotter.add_mesh(self._grid_lines, color=GRID_COLOUR, line_width=ratio, lighting=False, **options)

        self.pivot_dot = plotter.add_mesh(pv.Sphere(radius=1), color="white", lighting=False, **options)
        self.payload = plotter.add_mesh(
            pv.Sphere(radius=1, theta_resolution=32, phi_resolution=32), color=PAYLOAD_COLOUR,
            smooth_shading=True, ambient=0.35, diffuse=0.7, specular=0.08, specular_power=16, **options)
        self.force = ForceDisplay(plotter, ratio)

        self._markers = [self.pivot_line, self.pivot_label, self.pivot_dot, self.payload]
        self._guide_actors = [self.grid, *self.axis_arrows.values(), *self.axis_labels.values()]
        for marker in (*self.axis_arrows.values(), self.pivot_dot, self.payload):
            draw_on_top(marker)
        for marker in (*self._markers, *self._guide_actors, self.force.arrow, self.force.label):
            marker.SetVisibility(False)

    def show_arm(self, arm: Arm) -> None:
        """Draw a new model: the same triangles and size as the STL file."""
        mesh = _polydata_for(arm)
        if self.arm_actor is not None:
            self.plotter.remove_actor(self.arm_actor, reset_camera=False, render=False)
        if self._heatmap_scalar_bar is not None:
            self.plotter.remove_scalar_bar(render=False)
            self._heatmap_scalar_bar = None
        self.arm_actor = self.plotter.add_mesh(
            mesh, color=ARM_COLOUR, show_edges=self._edges, smooth_shading=True, split_sharp_edges=True,
            ambient=0.25, diffuse=0.72, specular=0.05, specular_power=16,
            pickable=False, reset_camera=False, render=False,
        )
        self.arm, self.mesh = arm, mesh
        self._clear_parts()
        self._heatmap = StressHeatmap(arm)
        self._geometry_meshes = {id(arm): mesh}
        self._geometry_heatmaps = {id(arm): self._heatmap}
        self._heatmap_visible = False
        for marker in self._markers:
            marker.SetVisibility(True)
        for guide in self._guide_actors:
            guide.SetVisibility(self._guides)
        self._grid_key = None
        self._paint_parts()

    def _mesh_for(self, arm: Arm) -> pv.PolyData:
        key = id(arm)
        if key not in self._geometry_meshes:
            self._geometry_meshes[key] = _polydata_for(arm)
        return self._geometry_meshes[key]

    def _heatmap_for(self, arm: Arm) -> StressHeatmap:
        key = id(arm)
        if key not in self._geometry_heatmaps:
            self._geometry_heatmaps[key] = StressHeatmap(arm)
        return self._geometry_heatmaps[key]

    def show_setup(self, inputs: Inputs, angle: float) -> None:
        """Place the arm and every marker for these inputs and this arm angle."""
        if self.arm is None:
            return
        self._inputs = inputs
        length = self.arm["arm_length"]
        self.pose = arm_pose(inputs.swing_plane, angle, inputs.pivot_position)
        self.arm_actor.user_matrix = self.pose @ self._member_matrix(FIRST_MEMBER)
        turn = self.pose[:3, :3]

        # The force is the one the sums use, turned with the arm.
        self.payload_place = self._to_room(self._carried(inputs.payload_on(self.arm)))
        self.payload.user_matrix = placed(np.eye(3) * self._payload_radius(), self.payload_place)
        self.force.show(self.payload_place, turn @ payload_force(inputs, angle), length)

        pivot = self._to_room(inputs.pivot_position)
        self.pivot_dot.user_matrix = placed(np.eye(3) * self._marker(0.011, 0.0125), pivot)
        near, far = self._pivot_line_ends()
        self._dashes.points = near + np.linspace(0, 1, 24)[:, None] * (far - near)
        ratio = self.devicePixelRatioF()
        self.pivot_label.put(near, (0, -14 * ratio))
        up = SWING_PLANES[inputs.swing_plane][1]   # the side of the arm that faces up when it is level
        half_height = np.abs(up) @ [self.arm["width"], 0, self.arm["depth"]] / 2
        beside_arm = turn @ up * (half_height + 0.03 * length)
        for i, name in enumerate(AXIS_COLOURS):
            self.axis_arrows[name].user_matrix = placed(turn * 0.15 * length, pivot)
            tip = pivot + turn[:, i] * 0.18 * length + (beside_arm if name == "Y" else 0)
            on_pivot_line = name == PIVOT_AXIS[inputs.swing_plane]
            self.axis_labels[name].put(tip, (0, 13 * ratio if on_pivot_line else 0))

        self._place_parts()
        self._place_grid()
        self.hint.setText(ROLL_HINT if PIVOT_AXIS[inputs.swing_plane] == "Y" else HINT)
        if self._heatmap_visible:
            self._update_peak_marker()
        self._place_overlays()
        self._sync_cube()
        self.draw()

    def draw(self) -> None:
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def show_heatmap(self, inputs: Inputs, beam: Beam, angle_deg: float, mode: HeatmapMode) -> None:
        """Colour the arm by the chosen structural scalar and add a legend."""
        if self.arm is None or self._heatmap is None or self.mesh is None:
            return
        self._heatmap_mode = mode
        if self._heatmap_scalar_bar is not None:
            self.plotter.remove_scalar_bar(render=False)
            self._heatmap_scalar_bar = None
        info = self._heatmap.apply_to_mesh(
            self.mesh, self.arm_actor, self.plotter, inputs, beam, angle_deg, mode)
        self._heatmap_scalar_bar = info["scalar_bar"]
        self._heatmap_peak = info["peak"]
        self._heatmap_cap = info["scalar_range"][1] if info["capped"] else None
        self._update_peak_marker()
        self._update_heatmap_info()
        self._heatmap_info.setVisible(True)
        self._heatmap_visible = True
        self.draw()

    def show_assembly_heatmap(self, result: Any, angle_deg: float, mode: HeatmapMode) -> None:
        """Colour every member by its own stress from an assembly run, on one scale with one legend.

        Each member's values come from its own geometry, beam result and material in that member's
        own axes, so they move with the member's matrix and stay independent even when members share
        one STL mesh.
        """
        if self.arm is None or self._heatmap is None or self.mesh is None:
            return
        self._heatmap_mode = mode
        if self._heatmap_scalar_bar is not None:
            self.plotter.remove_scalar_bar(render=False)
            self._heatmap_scalar_bar = None
        members = result.assembly.members
        active_names = {MEMBER_ARRAY + m.id for m in members}
        member_arms = {m.id: result.assembly.geometry_of(m) for m in members}
        member_heatmaps = {m.id: self._heatmap_for(member_arms[m.id]) for m in members}
        raw = {
            m.id: member_heatmaps[m.id].member_values(
                getattr(result.members.get(m.id), "bending", None),
                MATERIALS[m.material]["yield"],
                angle_deg,
                mode,
            )
            for m in members
        }
        shown, scalar_range, capped = shared_scale(raw, mode)
        lut = lookup_table(mode, scalar_range)
        actors = {FIRST_MEMBER: self.arm_actor, **self.member_actors}
        touched_meshes = {id(self._mesh_for(arm)): self._mesh_for(arm) for arm in member_arms.values()}
        for geom_mesh in touched_meshes.values():
            for name in [*geom_mesh.point_data.keys()]:
                if name.startswith(MEMBER_ARRAY) and name not in active_names:
                    del geom_mesh.point_data[name]
        for member_id, values in shown.items():
            name = MEMBER_ARRAY + member_id
            geom_mesh = self._mesh_for(member_arms[member_id])
            geom_mesh.point_data[name] = values
            if member_id not in actors:
                continue
            mapper = actors[member_id].GetMapper()
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray(name)
            mapper.SetColorModeToMapScalars()
            mapper.SetLookupTable(lut)
            mapper.SetScalarRange(*scalar_range)
            mapper.SetScalarVisibility(True)
            mapper.Update()
        missing = any(np.isnan(values).any() for values in shown.values())
        self._heatmap_scalar_bar = scalar_bar_for(self.plotter, lut, mode, scalar_range, missing)
        self._heatmap_peak = _assembly_peak(result, member_heatmaps, angle_deg)
        self._heatmap_cap = scalar_range[1] if capped else None
        self._update_peak_marker()
        self._update_heatmap_info()
        self._heatmap_info.setVisible(True)
        self._heatmap_visible = True
        self.draw()

    @property
    def heatmap_shown(self) -> bool:
        return self._heatmap_visible

    def hide_heatmap(self) -> None:
        """Restore every member to its default colour and remove the legend."""
        if self.arm is None or self._heatmap is None or self.mesh is None or self.arm_actor is None:
            return
        for actor in self.member_actors.values():
            mapper = actor.GetMapper()
            mapper.SetScalarVisibility(False)
            mapper.SetLookupTable(None)
            mapper.SetScalarModeToDefault()
            mapper.Update()
        for geom_mesh in self._geometry_meshes.values():
            if geom_mesh is self.mesh:
                continue
            for name in [*geom_mesh.point_data.keys()]:
                if name in (
                    HeatmapMode.NORMAL_STRESS.value,
                    HeatmapMode.SIGNED_STRESS.value,
                    HeatmapMode.SAFETY_FACTOR.value,
                ) or name.startswith(MEMBER_ARRAY):
                    del geom_mesh.point_data[name]
            geom_mesh.point_data.active_scalars_name = None
        StressHeatmap.remove_from_mesh(self.mesh, self.arm_actor, self._heatmap_scalar_bar)
        if self._heatmap_scalar_bar is not None:
            self.plotter.remove_scalar_bar(render=False)
            self._heatmap_scalar_bar = None
        # Re-apply the arm's colour in case scalar visibility left it grey.
        self._paint_parts()
        self._heatmap_info.setVisible(False)
        self._peak_marker.SetVisibility(False)
        self._peak_label.SetVisibility(False)
        self._heatmap_visible = False
        self.draw()

    # -------------------- Other members and joints --------------------

    def show_assembly(self, assembly: Assembly, draw: bool = True) -> None:
        """Draw every member after the first, and every joint after the shoulder, as the assembly says."""
        self.assembly = assembly
        if self.arm is None:
            return
        members = {m.id: m for m in assembly.members if m.id != FIRST_MEMBER}
        joints = {j.id: j for j in assembly.joints if j.id != SHOULDER}
        for member_id in set(self.member_actors) - set(members):
            self.plotter.remove_actor(self.member_actors.pop(member_id), reset_camera=False, render=False)
            self._member_geometry.pop(member_id, None)
        for joint_id in set(self.joint_actors) - set(joints):
            for actor in self.joint_actors.pop(joint_id):
                self.plotter.remove_actor(actor, reset_camera=False, render=False)
        for member_id, member in members.items():
            member_arm = assembly.geometry_of(member)
            geom_id = id(member_arm)
            if member_id in self.member_actors and self._member_geometry.get(member_id) != geom_id:
                self.plotter.remove_actor(self.member_actors.pop(member_id), reset_camera=False, render=False)
            if member_id not in self.member_actors:
                # Members sharing one STL share its PolyData mesh; each keeps its own mapper and scalar array.
                mapper = pv.DataSetMapper(self._mesh_for(member_arm))
                mapper.scalar_visibility = False
                actor = pv.Actor(mapper=mapper)
                actor.prop.color = MEMBER_COLOUR
                actor.prop.ambient, actor.prop.diffuse, actor.prop.specular = 0.25, 0.72, 0.05
                actor.prop.interpolation = "phong"
                actor.prop.show_edges = self._edges
                actor.SetPickable(False)
                self.plotter.add_actor(actor, reset_camera=False, render=False, pickable=False)
                self.member_actors[member_id] = actor
                self._member_geometry[member_id] = geom_id
        options = {"pickable": False, "reset_camera": False, "render": False}
        for joint_id in joints:
            if joint_id not in self.joint_actors:
                dot = self.plotter.add_mesh(pv.Sphere(radius=1, theta_resolution=16, phi_resolution=16),
                                            color=JOINT_COLOUR, smooth_shading=True, ambient=0.4, **options)
                line = self.plotter.add_mesh(pv.Line((0, 0, -1), (0, 0, 1)), color=JOINT_COLOUR,
                                             line_width=2 * self.devicePixelRatioF(), lighting=False, **options)
                for actor in (dot, line):
                    draw_on_top(actor)
                self.joint_actors[joint_id] = (dot, line)
        self.arm_actor.SetVisibility(assembly.member(FIRST_MEMBER).visible if assembly.has_member(FIRST_MEMBER) else True)
        self._place_parts()
        self._paint_parts()
        if self._heatmap_visible:
            self._update_peak_marker()
            self._update_heatmap_info()
        if draw:
            self.draw()

    def _clear_parts(self) -> None:
        for actor in [*self.member_actors.values(), *(a for pair in self.joint_actors.values() for a in pair)]:
            self.plotter.remove_actor(actor, reset_camera=False, render=False)
        self.member_actors, self.joint_actors = {}, {}
        self._member_geometry = {}
        self._edit_joint, self._edit_moving = None, set()

    def _place_parts(self) -> None:
        """Put the other members and the joint markers where the assembly says, swung with the arm."""
        if self.assembly is None or self.arm is None:
            return
        for member_id, actor in self.member_actors.items():
            member = self.assembly.member(member_id)
            actor.user_matrix = self.pose @ member.matrix()
            actor.SetVisibility(member.visible)
        size = self._marker(0.013, 0.015)
        for joint_id, (dot, line) in self.joint_actors.items():
            joint = self.assembly.joint(joint_id)
            place = self._to_room(joint.position)
            dot.user_matrix = placed(np.eye(3) * size, place)
            line.SetVisibility(joint.kind == REVOLUTE)
            if joint.kind == REVOLUTE and np.linalg.norm(joint.axis) > 0:
                axis = self.pose[:3, :3] @ joint.unit_axis()
                half = (0.11 if joint_id == self._edit_joint else 0.06) * self.arm["arm_length"]
                line.user_matrix = placed(aim(axis)[:, [1, 2, 0]] * half, place)

    def _member_matrix(self, member_id: str) -> np.ndarray:
        if self.assembly is None or not self.assembly.has_member(member_id):
            return np.eye(4)
        return self.assembly.member(member_id).matrix()

    def _carrier_id(self) -> str:
        if self.assembly is None or not any(load.id == PAYLOAD for load in self.assembly.loads):
            return FIRST_MEMBER
        return self.assembly.load(PAYLOAD).member

    def _carrier_matrix(self) -> np.ndarray:
        """Where the member that carries the payload sits in assembly axes."""
        return self._member_matrix(self._carrier_id())

    def _carried(self, local: ArrayLike) -> np.ndarray:
        """A place in the carrying member's axes, in assembly axes."""
        matrix = self._carrier_matrix()
        return matrix[:3, :3] @ np.asarray(local, dtype=float) + matrix[:3, 3]

    def _member_boxes(self, pose: np.ndarray) -> list[np.ndarray]:
        """The corners of each drawn added member, placed in the room with this pose."""
        if self.assembly is None:
            return []
        return [
            self._box_points(self.assembly.geometry_of(m)) @ (pose[:3, :3] @ m.turn).T
            + pose[:3, :3] @ m.position + pose[:3, 3]
            for m in self.assembly.members if m.id in self.member_actors and m.visible
        ]

    def _peak_member_visible(self) -> bool:
        peak = self._heatmap_peak
        if peak is None or not peak.member or self.assembly is None or not self.assembly.has_member(peak.member):
            return True
        return self.assembly.member(peak.member).visible

    def _update_peak_marker(self) -> None:
        """Place the red sphere and label at the current peak-stress vertex."""
        if self._heatmap_peak is None or self.arm is None:
            return
        if not self._peak_member_visible():
            self._peak_marker.SetVisibility(False)
            self._peak_label.SetVisibility(False)
            return
        radius = self._marker(0.015, 0.017)
        room_place = self._to_room(self._heatmap_peak.location)
        self._peak_marker.user_matrix = placed(np.eye(3) * radius, room_place)
        self._peak_marker.SetVisibility(True)
        self._peak_label.SetVisibility(True)
        self._peak_label.put(room_place, (14 * self.devicePixelRatioF(), 0))
        if self._heatmap_mode == HeatmapMode.SIGNED_STRESS:
            sign = "+" if self._heatmap_peak.value > 0 else "−" if self._heatmap_peak.value < 0 else ""
            peak_text = f"{sign}{mpa(abs(self._heatmap_peak.value))}"
        else:
            peak_text = mpa(abs(self._heatmap_peak.value))
        self._peak_label.actor.SetInput(
            f" Peak {peak_text} \n SF {safety_text(self._heatmap_peak.safety_factor)} ")

    def _update_heatmap_info(self) -> None:
        """Refresh the overlay that names the peak stress vertex and safety factor."""
        if self._heatmap_peak is None:
            return
        peak = self._heatmap_peak
        hidden = " (hidden)" if not self._peak_member_visible() else ""
        where = f"in {peak.member}{hidden}, {peak.along * 1000:.1f} mm along it" if peak.member \
            else f"{peak.along * 1000:.1f} mm along the arm"
        if self._heatmap_mode == HeatmapMode.SAFETY_FACTOR:
            low = "red is a low safety factor"
            peak_desc = f"Peak stress {mpa(abs(peak.value))}"
        elif self._heatmap_mode == HeatmapMode.SIGNED_STRESS:
            low = "red is tension (+), blue is compression (−)"
            kind = "tension" if peak.value > 0 else "compression" if peak.value < 0 else "zero"
            sign = "+" if peak.value > 0 else "−" if peak.value < 0 else ""
            peak_desc = f"Peak normal stress {sign}{mpa(abs(peak.value))} ({kind})"
        else:
            low = "blue is low stress"
            peak_desc = f"Peak stress {mpa(abs(peak.value))}"
        scale = "\nOne scale for every member" if peak.member else ""
        self._heatmap_info.setText(
            f"{peak_desc}, {where}{scale}\n"
            f"Lowest safety factor {safety_text(peak.safety_factor)}\n"
            f"Beam-model estimate: {low}, not missing data"
            + (f"\nFactors of {self._heatmap_cap:.0f} or more show at the top of the scale"
               if self._heatmap_cap is not None else "")
        )
        self._place_overlays()

    def _to_room(self, place: ArrayLike) -> np.ndarray:
        return self.pose[:3, :3] @ np.asarray(place) + self.pose[:3, 3]

    def _visible_height(self) -> float:
        """How tall the picture is, in metres, at the focal point."""
        camera = self.plotter.camera
        if camera.GetParallelProjection():
            return 2 * camera.GetParallelScale()
        return 2 * camera.GetDistance() * math.tan(math.radians(camera.GetViewAngle() / 2))

    def _marker(self, share_of_arm: float, share_of_view: float) -> float:
        """A marker's radius: a share of the arm's length, but never more than a share of the picture,
        so close up, as when looking along the arm, the markers don't hide its shape."""
        return min(max(self.arm["arm_length"] * share_of_arm, 0.002), share_of_view * self._visible_height())

    def _payload_radius(self) -> float:
        return self._marker(0.022, 0.025)

    def _size_markers(self) -> None:
        """Resize the spheres when the camera moves in or out."""
        if self.arm is None or self._inputs is None:
            return
        self.payload.user_matrix = placed(np.eye(3) * self._payload_radius(), self.payload_place)
        pivot = self._to_room(self._inputs.pivot_position)
        self.pivot_dot.user_matrix = placed(np.eye(3) * self._marker(0.011, 0.0125), pivot)
        if self.assembly is not None and self.joint_actors:
            joint_size = self._marker(0.013, 0.015)
            for joint_id, (dot, _) in self.joint_actors.items():
                dot.user_matrix = placed(np.eye(3) * joint_size, self._to_room(self.assembly.joint(joint_id).position))
        if self._heatmap_peak is not None:
            place = self._to_room(self._heatmap_peak.location)
            self._peak_marker.user_matrix = placed(np.eye(3) * self._marker(0.015, 0.017), place)

    def _place_grid(self) -> None:
        """Lay the floor grid just under everything the arm swings through, in round steps."""
        points = self._frame_points(whole_swing=True)
        step = _round_step(self.arm["arm_length"] / 5)
        low, high = points.min(axis=0), points.max(axis=0)
        xs, zs = (np.arange(math.floor(low[i] / step) - 1, math.ceil(high[i] / step) + 2) * step for i in (0, 2))
        floor = low[1] - 0.02 * self.arm["arm_length"]
        key = (xs[0], xs[-1], zs[0], zs[-1], floor, step)
        if key == self._grid_key:
            return
        self._grid_key = key
        ends = [((x, floor, zs[0]), (x, floor, zs[-1])) for x in xs]
        ends += [((xs[0], floor, z), (xs[-1], floor, z)) for z in zs]
        self._grid_lines.copy_from(pv.line_segments_from_points(np.array(ends, dtype=float).reshape(-1, 3)))

    def _box_points(self, arm: Arm | None = None) -> np.ndarray:
        """Points along the four long edges of the box around an arm geometry, in its own axes."""
        target = self.arm if arm is None else arm
        x, z = target["width"] / 2, target["depth"] / 2
        along = np.linspace(0, target["arm_length"], 5)
        return np.array([[i, j, k] for i in (-x, x) for j in along for k in (-z, z)])

    def _pivot_line_ends(self) -> tuple[np.ndarray, np.ndarray]:
        """The pivot line sticks out past the arm on both sides."""
        pivot, spare = self._to_room(self._inputs.pivot_position), 0.2 * self.arm["arm_length"]
        depths = [*(self._to_room(c)[2] for c in self._box_points()), pivot[2]]
        return (np.array([*pivot[:2], max(depths) + spare]), np.array([*pivot[:2], min(depths) - spare]))

    # -------------------- Picking parts --------------------

    def part_at(self, x: int, y: int) -> str | None:
        """Which part is drawn at this pixel: the payload, the pivot, the arm, or none."""
        if self.arm is None:
            return None
        if self.payload_under(x, y):
            return "payload"
        pivot = self._to_room(self._inputs.pivot_position)
        side = pivot + self._camera_axes()[:, 0] * 0.011 * self.arm["arm_length"]
        spot, edge = (self.pixel(p) for p in (pivot, side))
        if math.dist(spot, (x, y)) <= max(math.dist(spot, edge), 10 * self.devicePixelRatioF()):
            return "pivot"
        for joint_id in self.joint_actors:
            spot = self.pixel(self._to_room(self.assembly.joint(joint_id).position))
            if math.dist(spot, (x, y)) <= 10 * self.devicePixelRatioF():
                return f"joint:{joint_id}"
        # The nearest member along the line of sight.
        start, direction = self._sight_line(x, y)
        turn, shift = self.pose[:3, :3], self.pose[:3, 3]
        start, direction = turn.T @ (start - shift), turn.T @ direction   # in assembly axes
        hits = []
        if self.arm_actor.GetVisibility():
            m1_matrix = self._member_matrix(FIRST_MEMBER)
            m1_spin, m1_pos = m1_matrix[:3, :3], m1_matrix[:3, 3]
            hits.append((
                ray_intersect_arm(self.arm, m1_spin.T @ (start - m1_pos), m1_spin.T @ direction),
                m1_spin, m1_pos, "arm",
            ))
        for member_id in self.member_actors:
            member = self.assembly.member(member_id)
            if member.visible:
                spin = member.turn
                member_arm = self.assembly.geometry_of(member)
                hit = ray_intersect_arm(member_arm, spin.T @ (start - member.position), spin.T @ direction)
                hits.append((hit, spin, np.asarray(member.position), f"member:{member_id}"))
        hits = [(np.linalg.norm(spin @ hit + offset - start), key) for hit, spin, offset, key in hits if hit is not None]
        return min(hits)[1] if hits else None

    def hover_at(self, x: int, y: int) -> None:
        """Light up the part under the pointer and say what it is."""
        part = self.part_at(x, y)
        if part != self._hover:
            self._hover = part
            self._paint_parts()
            self.draw()
        if part is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(QCursor.pos(), self._describe(part), self.plotter)

    def set_selected(self, part: str | None) -> None:
        if part != self._selected:
            self._selected = part
            self._paint_parts()
            if self.arm is not None:
                self.draw()

    def set_joint_edit(self, joint_id: str | None, moving: set[str] | None = None, draw: bool = True) -> None:
        """Highlight the active joint axis and the downstream members rotating during angle preview."""
        moving_set = set(moving) if moving else set()
        if joint_id == self._edit_joint and moving_set == self._edit_moving:
            return
        self._edit_joint = joint_id
        self._edit_moving = moving_set
        self._place_parts()
        self._paint_parts()
        if draw and self.arm is not None:
            self.draw()

    def _describe(self, part: str) -> str:
        inputs, arm = self._inputs, self.arm
        if part == "arm":
            body = f"M1 · {arm['arm_length'] * 1000:.1f} mm long · {inputs.material_name}"
            title = "Arm member"
        elif part.startswith("member:"):
            member = self.assembly.member(part.split(":")[1])
            member_arm = self.assembly.geometry_of(member)
            body = f"{member.id} · {member_arm['arm_length'] * 1000:.1f} mm long · {member.material}"
            title = member.name
        elif part.startswith("joint:"):
            joint = self.assembly.joint(part.split(":")[1])
            kind = ("held revolute" if joint.held else "revolute") if joint.kind == REVOLUTE else "fixed"
            axis = f", turns on {describe_axis(joint.axis)}" if joint.kind == REVOLUTE else ""
            body = f"{joint.id} · {kind}{axis}<br>Joins {joint.member_a} and {joint.member_b}"
            title = joint.name or f"Joint {joint.id}"
        elif part == "pivot":
            x, y, z = inputs.pivot_position * 1000
            body = f"X {x:.1f}  Y {y:.1f}  Z {z:.1f} mm<br>Swings in {plane_label(inputs.swing_plane)}"
            title = "Shoulder pivot"
        else:
            x, y, z = inputs.payload_on(arm) * 1000
            carrier = self._carrier_id()
            body = (f"{grams(inputs.load_mass)} · {newtons(inputs.load_mass * GRAVITY)}"
                    f"<br>X {x:.1f}  Y {y:.1f}  Z {z:.1f} mm, in {carrier}'s axes<br>Drag to move it")
            title = "Payload"
        return f"<b>{title}</b><br>{body}<br><i>Click to edit its properties</i>"

    def _paint_parts(self) -> None:
        """Colour each part as plain, under the pointer, or selected."""
        if self.arm_actor is None:
            return
        parts = [
            ("arm", "arm", self.arm_actor, ARM_COLOUR),
            ("pivot", "pivot", self.pivot_dot, PIVOT_COLOUR),
            ("payload", "payload", self.payload, PAYLOAD_COLOUR),
        ]
        parts += [(f"member:{i}", "member", actor, MEMBER_COLOUR) for i, actor in self.member_actors.items()]
        parts += [(f"joint:{i}", "joint", actor, JOINT_COLOUR) for i, pair in self.joint_actors.items() for actor in pair]
        for key, kind, actor, plain in parts:
            if self._edit_joint is not None and key == f"joint:{self._edit_joint}":
                actor.prop.color = EDIT_JOINT_COLOUR
            elif self._edit_joint is not None and (
                (key == "arm" and FIRST_MEMBER in self._edit_moving)
                or (key.startswith("member:") and key.partition(":")[2] in self._edit_moving)
            ):
                actor.prop.color = EDIT_MOVING_COLOUR
            else:
                actor.prop.color = SELECTED[kind] if key == self._selected else HOVER[kind] if key == self._hover else plain

    # -------------------- Dragging the payload --------------------

    def payload_under(self, x: int, y: int) -> bool:
        """True when this pixel is on the orange sphere."""
        if self.arm is None:
            return False
        side = self.payload_place + self._camera_axes()[:, 0] * self._payload_radius()
        spot, edge = (self.pixel(p) for p in (self.payload_place, side))
        reach = max(math.dist(spot, edge), 12 * self.devicePixelRatioF())
        return math.dist(spot, (x, y)) <= reach

    def pixel(self, place: ArrayLike) -> tuple[float, float]:
        """The pixel where a place in the room is drawn, counted from the bottom left."""
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(*place, 1.0)
        renderer.WorldToDisplay()
        return renderer.GetDisplayPoint()[:2]

    def _sight_line(self, x: int, y: int) -> tuple[np.ndarray, np.ndarray]:
        """Start and direction of the line of sight through a pixel."""
        renderer, ends = self.plotter.renderer, []
        for depth in (0.0, 1.0):
            renderer.SetDisplayPoint(x, y, depth)
            renderer.DisplayToWorld()
            *place, scale = renderer.GetWorldPoint()
            ends.append(np.array(place) / scale)
        direction = ends[1] - ends[0]
        return ends[0], direction / np.linalg.norm(direction)

    def drag_payload(self, x: int, y: int) -> None:
        """Follow the carrying member's surface. Over a hole or off it, slide along its flat side.

        Places are worked out, and sent, in the carrying member's own axes.
        """
        start, direction = self._sight_line(x, y)
        placing = self.pose @ self._carrier_matrix()
        turn, shift = placing[:3, :3], placing[:3, 3]
        start, direction = turn.T @ (start - shift), turn.T @ direction
        carrier = self._carrier_id()
        carrier_arm = (
            self.assembly.geometry_of(self.assembly.member(carrier))
            if self.assembly is not None and self.assembly.has_member(carrier)
            else self.arm
        )
        place = ray_intersect_arm(carrier_arm, start, direction)
        if place is None:
            # Keep the depth it has, measured along the arm axis that faces the viewer most.
            facing = int(np.argmax(np.abs(direction)))
            depth = self._inputs.payload_on(carrier_arm)[facing] - start[facing]
            place = start + direction * (depth / direction[facing])
        self.payload_moved.emit(place)

    # -------------------- Camera --------------------

    def _camera_axes(self) -> np.ndarray:
        camera = self.plotter.camera
        out = -np.array(camera.GetDirectionOfProjection())
        right = np.cross(camera.GetViewUp(), out)
        right /= np.linalg.norm(right)
        return np.column_stack([right, np.cross(out, right), out])

    def _set_camera(self, axes: np.ndarray, focus: ArrayLike, distance: float) -> None:
        camera = self.plotter.camera
        camera.SetFocalPoint(*focus)
        camera.SetPosition(*(focus + axes[:, 2] * distance))
        camera.SetViewUp(*axes[:, 1])

    def _sync_cube(self) -> None:
        self.cube.show_view(self._camera_axes(), self.pose[:3, :3])

    def open_view(self) -> None:
        """Go straight to the opening view, with the whole swing in the picture."""
        self.stop_motion()
        camera = self.plotter.camera
        self._set_camera(view_axes(OPENING_VIEW), np.array(camera.GetFocalPoint()), camera.GetDistance())
        self.fit(whole_swing=True)

    def reset_camera(self) -> None:
        """Back to the opening view, in perspective, with the whole swing in the picture."""
        self.set_orthographic(False)
        self.projection_changed.emit(False)
        self.open_view()

    def _frame_points(self, whole_swing: bool) -> np.ndarray:
        """What a fit keeps in the picture: the arm as it is now, or every angle it swings through."""
        length, box, inputs = self.arm["arm_length"], self._box_points(), self._inputs
        if not whole_swing:
            pivot = self._to_room(inputs.pivot_position)
            return np.array([*(box @ self.pose[:3, :3].T + self.pose[:3, 3]), *np.reshape(self._member_boxes(self.pose),
                             (-1, 3)), self.payload_place, self.force.end, pivot])
        points = list(self._pivot_line_ends())
        for angle in range(0, 91, 5):
            pose = arm_pose(inputs.swing_plane, angle, inputs.pivot_position)
            payload = pose[:3, :3] @ self._carried(inputs.payload_on(self.arm)) + pose[:3, 3]
            points += [*(box @ pose[:3, :3].T + pose[:3, 3]), *np.reshape(self._member_boxes(pose), (-1, 3)),
                       payload, payload - [0, LONGEST * length, 0]]
        return np.array(points)

    def _framing(self, axes: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Focus, distance and orthographic scale of the nearest camera along these axes that sees every point."""
        camera = self.plotter.camera
        across, up, depth = (points @ axes).T
        rise = math.tan(math.radians(camera.GetViewAngle() / 2))
        width, height = max(self.plotter.width(), 1), max(self.plotter.height(), 1)
        run = rise * width / height

        left, free_top, bottom = self._free_shares(rise, run)

        def frame(right: float, top: float = free_top) -> tuple[list[float], float]:
            """The nearest camera whose four sides of view all clear every point."""
            sides = [
                ((along + high * depth).max(), (low * depth - along).max(), high, low)
                for along, high, low in ((across, right, left), (up, top, bottom))
            ]
            distance = max((top + bottom) / (high + low) for top, bottom, high, low in sides)
            return [(top - bottom + (low - high) * distance) / 2 for top, bottom, high, low in sides], distance

        if camera.GetParallelProjection():
            return self._flat_framing(axes, points, rise, run)
        middle, distance = frame(run * 0.92)
        if not self.cube.isHidden():
            # If any point would end up behind the view cube, keep everything left of it or below it,
            # whichever leaves the bigger picture. Only left of it, a long level arm was squeezed
            # away from the right edge of the view.
            edge, base = self._cube_edges(width, height)
            behind = ((across - middle[0]) / (distance - depth) > edge * run) & (
                (up - middle[1]) / (distance - depth) > base * rise)
            if behind.any():
                options = [frame(max(edge, 0.3) * run)]
                if (base - 0.2) * rise + bottom > 0:   # at least a tenth of the view is free under the cube
                    options.append(frame(run * 0.92, min(base * rise, free_top)))
                middle, distance = min(options, key=lambda framing: framing[1])
        centre = (depth.max() + depth.min()) / 2
        return axes @ [*middle, centre], distance - centre, (distance - centre) * rise

    def _flat_framing(
        self, axes: np.ndarray, points: np.ndarray, rise: float, run: float,
    ) -> tuple[np.ndarray, float, float]:
        """The same as _framing, without perspective: how far away a point is doesn't change its size."""
        across, up, depth = (points @ axes).T
        width, height = max(self.plotter.width(), 1), max(self.plotter.height(), 1)

        # Shares of the half height that are free on each side: left, top, bottom.
        left, free_top, bottom = (share / rise for share in self._free_shares(rise, run))

        def frame(right: float, top: float = free_top) -> tuple[list[float], float]:
            spans = [(across, right / rise, left), (up, top, bottom)]
            half = max((values.max() - values.min()) / (high + low) for values, high, low in spans)
            return [(values.max() - half * high + values.min() + half * low) / 2 for values, high, low in spans], half

        middle, half = frame(run * 0.92)
        if not self.cube.isHidden():
            edge, base = self._cube_edges(width, height)
            behind = ((across - middle[0]) / half > edge * run / rise) & ((up - middle[1]) / half > base)
            if behind.any():
                options = [frame(max(edge, 0.3) * run)]
                if base - 0.2 + bottom > 0:
                    options.append(frame(run * 0.92, min(base, free_top)))
                middle, half = min(options, key=lambda framing: framing[1])
        centre = (depth.max() + depth.min()) / 2
        # Far enough back to be in front of everything, so nothing is clipped.
        distance = max(half / rise, depth.max() - centre + 0.2 * self.arm["arm_length"])
        return axes @ [*middle, centre], distance, half

    def _cube_edges(self, width: int, height: int) -> tuple[float, float]:
        """Where the view cube starts, as shares of the half width and half height from the centre."""
        return tuple(1 - 2 * (self.cube.width() + 16) / size for size in (width, height))

    def _free_shares(self, rise: float, run: float) -> tuple[float, float, float]:
        """How much of the view, left, top and bottom of its centre, isn't under an overlay.

        A margin all round, the hint along the bottom, and with the heatmap on, its legend
        on the left and its notes at the top. The view cube on the right is handled on its own.
        """
        width, height = max(self.plotter.width(), 1), max(self.plotter.height(), 1)
        left, top, bottom = 0.04 * width, 0.06 * height, 0.06 * height + self.hint.height() + 8
        if self._heatmap_visible:
            left += 0.11 * width
            top += self._heatmap_info.height() + 8
        return tuple(max(1 - 2 * px / size, 0.2) * half for px, size, half in (
            (left, width, run), (top, height, rise), (bottom, height, rise)))

    def fit(self, whole_swing: bool = False) -> None:
        """Centre the arm and fill the view with it, with a margin. With whole_swing, frame
        every angle it swings through, so swinging it never takes it out of the picture."""
        if self.arm is None:
            return
        self.stop_motion()
        axes = self._camera_axes()
        focus, distance, scale = self._framing(axes, self._frame_points(whole_swing))
        self._set_camera(axes, focus, distance)
        self.plotter.camera.SetParallelScale(scale)
        self.draw()

    def look_from(self, direction: ArrayLike) -> None:
        """Turn the camera to look from this direction, and frame the arm.

        Straight along an axis is a standard engineering view, so it is drawn without
        perspective: a true side view shows no other faces. Corners and edges keep the projection.
        """
        direction = np.asarray(direction, dtype=float)
        if np.count_nonzero(np.round(direction, 9)) == 1:
            if not self.plotter.camera.GetParallelProjection():
                self.set_orthographic(True)
                self.projection_changed.emit(True)
        self._move_to(view_axes(direction), frame=True)

    def turn(self, kind: str, degrees: float) -> None:
        """Turn the camera sideways ("yaw") or up and down ("pitch")."""
        axes = self._goal if self._goal is not None else self._camera_axes()
        self._move_to(turned(axes, **{kind: degrees}))

    def orbit(self, yaw: float, pitch: float) -> None:
        """Turn the camera at once, to follow the mouse."""
        camera = self.plotter.camera
        axes = turned(self._camera_axes(), yaw, pitch)
        self._set_camera(axes, np.array(camera.GetFocalPoint()), camera.GetDistance())
        self.draw()

    def zoom(self, factor: float) -> None:
        self.stop_motion()
        camera = self.plotter.camera
        if camera.GetParallelProjection():
            camera.SetParallelScale(camera.GetParallelScale() / factor)
        else:
            camera.Dolly(factor)
        self.draw()

    def pan(self, right: float, up: float) -> None:
        """Slide the picture this many pixels right and up, as if dragging the arm."""
        self.stop_motion()
        camera = self.plotter.camera
        if camera.GetParallelProjection():
            size = 2 * camera.GetParallelScale()
        else:
            size = 2 * camera.GetDistance() * math.tan(math.radians(camera.GetViewAngle() / 2))
        axes = self._camera_axes()
        shift = (axes[:, 0] * -right + axes[:, 1] * -up) * size / max(self.plotter.height(), 1)
        self._set_camera(axes, np.array(camera.GetFocalPoint()) + shift, camera.GetDistance())
        self.draw()

    def _move_to(self, axes: np.ndarray, frame: bool = False) -> None:
        if self.arm is None:
            return
        self._motion.stop()
        camera = self.plotter.camera
        self._goal = axes
        self._path = Slerp([0, 1], Rotation.from_matrix(np.array([self._camera_axes(), axes])))
        self._focus, self._distance = np.array(camera.GetFocalPoint()), camera.GetDistance()
        self._scale = camera.GetParallelScale()
        # The framing for the new direction is worked out first, so the camera slides into it.
        self._end = self._framing(axes, self._frame_points(False)) if frame else None
        if _less_motion():
            self._motion_step(1.0)
        else:
            self._motion.start()

    def _motion_step(self, share: float) -> None:
        if self._goal is None:
            return
        focus, distance, scale = self._focus, self._distance, self._scale
        if self._end is not None:
            focus = focus + (self._end[0] - focus) * share
            distance += (self._end[1] - distance) * share
            scale += (self._end[2] - scale) * share
        self._set_camera(self._path(share).as_matrix(), focus, distance)
        self.plotter.camera.SetParallelScale(scale)
        self.draw()
        if share >= 1:
            self._goal = None

    def stop_motion(self) -> None:
        self._motion.stop()
        self._goal = None

    # -------------------- View options --------------------

    def show_edges(self, on: bool) -> None:
        self._edges = on
        if self.arm_actor is not None:
            for actor in (self.arm_actor, *self.member_actors.values()):
                actor.prop.show_edges = on
            self.draw()

    def show_guides(self, on: bool) -> None:
        """Show or hide the floor grid and the axis arrows at the pivot."""
        self._guides = on
        if self.arm is None:
            return
        for guide in self._guide_actors:
            guide.SetVisibility(on)
        self.draw()

    def set_orthographic(self, on: bool) -> None:
        """Switch between the two kinds of view without a jump in size."""
        camera = self.plotter.camera
        if bool(camera.GetParallelProjection()) == on:
            return
        self.stop_motion()
        rise = math.tan(math.radians(camera.GetViewAngle() / 2))
        if on:
            camera.SetParallelScale(camera.GetDistance() * rise)
        else:
            focus = np.array(camera.GetFocalPoint())
            self._set_camera(self._camera_axes(), focus, camera.GetParallelScale() / rise)
        camera.SetParallelProjection(on)
        self.draw()

    # -------------------- Qt --------------------

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if kind == QEvent.Type.Resize:
            self._place_overlays()
        elif kind == QEvent.Type.Wheel:
            if _from_trackpad(event):
                # Two fingers slide the picture, like scrolling a page.
                if event.phase() != Qt.ScrollPhase.ScrollMomentum:
                    delta = event.pixelDelta() if not event.pixelDelta().isNull() else event.angleDelta() / 8
                    self.pan(delta.x(), delta.y())
            else:
                self.zoom(_wheel_zoom(event))
            return True
        elif kind == QEvent.Type.NativeGesture:
            gesture = event.gestureType()
            if gesture == Qt.NativeGestureType.ZoomNativeGesture:
                self.zoom(1 + event.value())
            elif gesture == Qt.NativeGestureType.RotateNativeGesture:
                self.orbit(-event.value(), 0)
            elif gesture == Qt.NativeGestureType.SmartZoomNativeGesture:
                self.fit()
            else:
                return super().eventFilter(watched, event)
            return True
        elif kind == QEvent.Type.Leave and self._hover is not None:
            self._hover = None
            self._paint_parts()
            self.draw()
        elif kind in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            self.setProperty("active", kind == QEvent.Type.FocusIn)
            self.style().unpolish(self)
            self.style().polish(self)
        elif kind == QEvent.Type.KeyPress and event.key() not in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            # VTK's own single-key shortcuts would change the picture without a word.
            if event.key() in TURN_KEYS:
                self.turn(*TURN_KEYS[event.key()])
            elif event.key() in ZOOM_KEYS:
                self.zoom(ZOOM_KEYS[event.key()])
            else:
                event.ignore()
            return True
        return super().eventFilter(watched, event)

    def _place_overlays(self) -> None:
        self.cube.move(max(12, self.plotter.width() - self.cube.width() - 12), 12)
        self.cube.raise_()
        self.hint.setFixedWidth(max(self.plotter.width() - 28, 100))
        self.hint.adjustSize()
        self.hint.move(14, self.plotter.height() - self.hint.height() - 12)
        self.hint.raise_()
        self._heatmap_info.adjustSize()
        self._heatmap_info.move(12, 12)
        self._heatmap_info.raise_()

    def shut_down(self) -> None:
        """Close the 3D view before the window goes."""
        self.stop_motion()
        self.plotter.removeEventFilter(self)
        self.plotter.close()


def _from_trackpad(event: QWheelEvent) -> bool:
    """True for two fingers on a trackpad, False for a mouse wheel.

    macOS and Wayland give trackpad scrolls a phase (begin, update, end) and a mouse wheel none.
    The device type isn't used: Qt can report the trackpad for a mouse that shares its pointer.
    Pinching is a separate gesture, or Ctrl + wheel on Windows, and zooms.
    """
    if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
        return False
    return event.phase() != Qt.ScrollPhase.NoScrollPhase


def _polydata_for(arm: Arm) -> pv.PolyData:
    """Build a PolyData with smooth vertex normals while preserving exact STL vertex indexing."""
    mesh = pv.PolyData.from_regular_faces(arm["vertices"], arm["faces"])
    mesh.compute_normals(cell_normals=False, point_normals=True, split_vertices=False, inplace=True)
    return mesh


def _assembly_peak(
    result: Any, heatmaps: StressHeatmap | dict[str, StressHeatmap], angle_deg: float,
) -> StressPeak | None:
    """The vertex with the largest stress in any member, from that member's own result, in assembly axes."""
    best = None
    for member in result.assembly.members:
        heatmap = heatmaps[member.id] if isinstance(heatmaps, dict) else heatmaps
        sigma = heatmap.member_values(getattr(result.members.get(member.id), "bending", None), 0.0, angle_deg,
                                      HeatmapMode.NORMAL_STRESS)
        if not np.isfinite(sigma).any():
            continue
        index = int(np.nanargmax(np.abs(sigma)))
        value = float(sigma[index])
        if best is None or abs(value) > abs(best.value):
            strength = MATERIALS[member.material]["yield"]
            best = StressPeak(value, index, member.to_assembly(heatmap.vertices[index]),
                              strength / abs(value) if value else math.inf, member.id,
                              float(heatmap.vertices[index, 1]))
    return best


def _round_step(size: float) -> float:
    """The nearest 1, 2 or 5 times a power of ten at or below this size."""
    power = 10 ** math.floor(math.log10(size))
    return max(step * power for step in (1, 2, 5) if step * power <= size)


def _wheel_zoom(event: QWheelEvent) -> float:
    """How much a turn of the mouse wheel zooms: forward (away from you) zooms in, as VTK's own wheel did."""
    return WHEEL_ZOOM ** (event.angleDelta().y() / NOTCH)


def _less_motion() -> bool:
    """True when the computer is set to reduce motion."""
    hints = QGuiApplication.styleHints()
    return hints.accessibility().motionPreference() == Qt.MotionPreference.ReducedMotion
