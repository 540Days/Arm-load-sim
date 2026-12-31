"""The real window, driven by real mouse and key events. Needs a screen."""

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
import trimesh
from numpy.typing import ArrayLike
from PySide6.QtCore import QPoint, QPointF, QSignalBlocker, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QWidget

from app import create_app
from conftest import ARM_STL, channel
from gui.main_window import OFF_THE_ARM, MainWindow
from gui.view_cube import CORNERS, EDGES, FACE_DIRECTIONS, FACES
from gui.viewport import VIEWS
from simulation import geometry
from simulation.engine import COLUMNS, GRAVITY, motor_torque, payload_force
from simulation.geometry import DOWN, SWING_PLANES, arm_to_room

pytestmark = pytest.mark.window

LEFT, RIGHT, MIDDLE = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton


@pytest.fixture(scope="module")
def opened() -> Iterator[MainWindow]:
    create_app()
    window = MainWindow()
    window.show()
    QTest.qWaitForWindowExposed(window)
    yield window
    window.close()


@pytest.fixture
def window(opened: MainWindow, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    """The window with the arm loaded, 250 g, level, and no results yet."""
    opened.messages = []
    for kind in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, kind, lambda _, title, text: opened.messages.append((title, text)))
    opened.run = None
    opened.assembly_run = None
    if opened.assembly is not None:   # back to the one-member model
        opened._editing = None
        opened.assembly.update(opened.assembly.load("L1"), member="M1")
        for member in opened.assembly.members[1:]:
            opened.assembly.remove_member(member.id)
        opened.assembly.update(opened.assembly.member("M1"), visible=True)
        opened.on_assembly_changed()
    opened.results_pages.setCurrentIndex(0)
    opened.results_tabs.setCurrentIndex(0)
    opened._failed = False
    opened.motor_choice.setCurrentText("11 W")
    opened.cartridge_choice.setCurrentIndex(1)
    opened.plane_choice.setCurrentIndex(0)
    opened.material_choice.setCurrentIndex(0)
    for box in opened.pivot_boxes:
        box.setValue(0)
    opened.projection_checkbox.setChecked(False)
    opened.viewport._motion.setDuration(10)   # the real 224 ms is only used where a test sets it
    opened.import_arm(ARM_STL)
    opened.load_box.setValue(250)
    opened.set_angle(0)
    settle()
    return opened


def settle(ms: int = 30) -> None:
    QTest.qWait(ms)


def spot(window: MainWindow, place: ArrayLike) -> QPoint:
    """Where a place in the room is on the 3D view, as Qt counts pixels."""
    view, ratio = window.viewport, window.devicePixelRatioF()
    x, y = view.pixel(place)
    return QPoint(round(x / ratio), round(view.plotter.height() - y / ratio))


def drag(window: MainWindow, button: Qt.MouseButton, start: QPoint, end: QPoint, steps: int = 6) -> None:
    view = window.viewport.plotter
    QTest.mousePress(view, button, pos=start)
    for i in range(1, steps + 1):
        QTest.mouseMove(view, start + (end - start) * i / steps)
    QTest.mouseRelease(view, button, pos=end)
    settle()


def spin_wheel(over: QWidget, place: QPoint, notch: int) -> None:
    """One click of the mouse wheel, 120 up or -120 down, with the pointer at this place."""
    event = QWheelEvent(QPointF(place), over.mapToGlobal(QPointF(place)), QPoint(), QPoint(0, notch),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(over, event)


def camera_direction(window: MainWindow) -> np.ndarray:
    return -np.array(window.viewport.plotter.camera.GetDirectionOfProjection())


def wait_for_camera(window: MainWindow) -> None:
    while window.viewport._goal is not None:
        settle(10)


# -------------------- Import --------------------

def test_the_arm_on_screen_is_a_copy_of_the_stl(window: MainWindow) -> None:
    stl = trimesh.load_mesh(ARM_STL)
    shown = window.viewport.mesh
    assert shown.n_cells == len(stl.faces) == 25136
    lengths = [shown.bounds[2 * i + 1] - shown.bounds[2 * i] for i in range(3)]
    assert lengths == pytest.approx(stl.extents, rel=1e-6)
    drawn = window.viewport.arm_actor.mapper.dataset.triangulate()
    assert drawn.n_cells == len(stl.faces) and drawn.area == pytest.approx(stl.area, rel=1e-5)
    assert "444.5 × 25.4 × 14.0 mm, read as metres" in window.arm_info.text()
    assert "Metal 1.57 mm thick, measured from the model" in window.arm_info.text()
    assert window.payload_boxes[1].value() == pytest.approx(444.5)


def test_a_bad_file_is_refused_and_the_old_arm_stays(window: MainWindow, tmp_path: Path) -> None:
    before = window.arm
    (tmp_path / "broken.stl").write_text("not a model")
    window.import_arm(tmp_path / "broken.stl")
    assert window.messages and window.messages[0][0] == "STL Import Error"
    assert window.arm is before and window.viewport.arm is before


# -------------------- Force arrow --------------------

@pytest.mark.parametrize("plane", SWING_PLANES)
def test_the_arrow_is_the_force_in_the_sums_and_points_straight_down(window: MainWindow, plane: str) -> None:
    window.plane_choice.setCurrentIndex(window.plane_choice.findData(plane))
    for angle in (0, 24, 90):
        window.set_angle(angle)
        view, inputs = window.viewport, window.read_inputs()
        force = arm_to_room(plane, angle) @ payload_force(inputs, angle)
        assert force == pytest.approx(DOWN * 0.25 * GRAVITY)
        assert view.force.start == pytest.approx(view.payload_place)
        arrow = view.force.arrow.user_matrix
        assert arrow[:3, 3] == pytest.approx(view.payload_place)
        tip = arrow @ [1, 0, 0, 1]
        assert (tip[:3] - view.payload_place) / np.linalg.norm(tip[:3] - view.payload_place) == pytest.approx(DOWN)
        assert view.force.label.actor.GetInput() == "2.45 N"


def test_the_arrow_grows_with_the_load_and_goes_at_zero(window: MainWindow) -> None:
    force, sizes = window.viewport.force, []
    for grams in (10, 100, 250, 1000, 5000, 90000):
        window.load_box.setValue(grams)
        sizes.append(np.linalg.norm(force.end - force.start))
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)
    assert sizes[-1] <= 0.4 * window.arm["arm_length"]
    window.load_box.setValue(0)
    assert not force.arrow.GetVisibility() and not force.label.actor.GetVisibility()


# -------------------- Payload --------------------

def test_typing_moves_the_sphere_even_to_zero(window: MainWindow) -> None:
    for values in ((5, 200, -3), (0, 0, 0)):
        for box, value in zip(window.payload_boxes, values):
            box.setValue(value)
        x, y, z = np.array(values) / 1000
        assert window.viewport.payload_place == pytest.approx([y, -x, z])
        assert window.viewport.payload.user_matrix[:3, 3] == pytest.approx([y, -x, z])
        assert window.viewport.force.start == pytest.approx([y, -x, z])


@pytest.mark.parametrize("angle", [0, 40])
def test_dragging_the_sphere_moves_the_boxes_and_runs_again(window: MainWindow, angle: int) -> None:
    window.set_angle(angle)
    # The pivot sits on the metal, so the run after the drop doesn't hang on where the payload lands.
    set_boxes(window.pivot_boxes, geometry.closest_on_arm(window.arm, [0, 0, 0]))
    window.on_run()
    first = window.run
    window.viewport.plotter._render()
    target = window.viewport._to_room([0, 0.2, 0])
    drag(window, LEFT, spot(window, window.viewport.payload_place), spot(window, target))
    x, y, z = (box.value() for box in window.payload_boxes)
    assert y == pytest.approx(200, abs=8), "the payload follows the pointer along the arm"
    assert abs(x) < 13 and abs(z) < 8, "it stays on the arm's surface"
    assert spot(window, window.viewport.payload_place).x() == pytest.approx(spot(window, target).x(), abs=3)
    assert window.run is not first and window.results_are_current()
    assert window.run.inputs.payload_position * 1000 == pytest.approx([x, y, z])


# -------------------- Mouse and camera --------------------

def test_orbit_pan_and_zoom_work_at_the_first_try(opened: MainWindow, window: MainWindow) -> None:
    view = window.viewport
    camera, middle = view.plotter.camera, QPoint(400, 200)
    before = camera_direction(window)
    drag(window, RIGHT, middle, middle + QPoint(80, 30))
    assert np.linalg.norm(camera_direction(window) - before) > 0.05

    focus, before = np.array(camera.GetFocalPoint()), camera_direction(window)
    drag(window, MIDDLE, middle, middle + QPoint(60, 40))
    assert np.linalg.norm(np.array(camera.GetFocalPoint()) - focus) > 0.01
    assert camera_direction(window) == pytest.approx(before)

    # The wheel forward zooms in and back zooms out, in perspective and orthographic views.
    for orthographic in (False, True):
        window.projection_checkbox.setChecked(orthographic)
        size = camera.GetParallelScale if orthographic else camera.GetDistance
        before = size()
        for notch, closer in ((120, True), (-120, False), (-120, False)):
            spin_wheel(view.plotter, middle, notch)
            assert (size() < before) is closer, (orthographic, notch)
            before = size()


def test_the_view_stays_level_so_down_is_always_down_on_screen(window: MainWindow) -> None:
    view, camera = window.viewport, window.viewport.plotter.camera

    def check(case: object) -> None:
        wait_for_camera(window)
        right, up = view._camera_axes()[:, 0], view._camera_axes()[:, 1]
        assert abs(right[1]) < 1e-9 and up[1] > -1e-9, case

    start = QPoint(400, 250)
    for move in ((160, 60), (-240, 120), (90, 400), (200, -30), (-60, -700), (310, 40), (0, 260)):
        drag(window, RIGHT, start, start + QPoint(*move))
        check(move)
    for seen_from in VIEWS:
        for name in ("left", "right", "up", "down"):
            view.look_from(VIEWS[seen_from])
            wait_for_camera(window)
            for _ in range(3):
                QTest.mouseClick(view.cube, LEFT, pos=view.cube._arrow_spot(name).toPoint())
                check((seen_from, name))

    view.look_from((0.6, 0.4, 0.7))
    drag(window, RIGHT, start, start + QPoint(120, -40))
    window.projection_checkbox.setChecked(True)
    top, tip = spot(window, view.force.start), spot(window, view.force.end)
    assert abs(tip.x() - top.x()) <= 1 and tip.y() > top.y() + 20
    assert camera.GetParallelProjection()


def test_left_drag_off_the_sphere_changes_nothing(window: MainWindow) -> None:
    before, place = camera_direction(window), window.viewport.payload_place.copy()
    drag(window, LEFT, QPoint(300, 120), QPoint(380, 200))
    assert camera_direction(window) == pytest.approx(before)
    assert window.viewport.payload_place == pytest.approx(place)


@pytest.mark.parametrize("plane", SWING_PLANES)
def test_nothing_hides_behind_the_view_cube(window: MainWindow, plane: str) -> None:
    window.plane_choice.setCurrentIndex(window.plane_choice.findData(plane))
    view = window.viewport
    for direction in (None, *VIEWS.values()):
        view.open_view() if direction is None else view.look_from(direction)
        wait_for_camera(window)
        view.fit(whole_swing=True)
        for angle in (0, 30, 60, 90):
            window.set_angle(angle)
            places = [view._to_room(p) for p in (*view._box_points(), [0, 0, 0])] + [view.force.end]
            assert not any(view.cube.geometry().contains(spot(window, p)) for p in places), (plane, direction, angle)
        for angle in (0, 30, 90):
            window.set_angle(angle)
            view.fit()   # the arm as it is now
            places = [view._to_room(p) for p in (*view._box_points(), [0, 0, 0])] + [view.force.end]
            assert not any(view.cube.geometry().contains(spot(window, p)) for p in places), ("fit", plane, angle)
            assert all(view.plotter.rect().contains(spot(window, p)) for p in places), ("fit", plane, angle)


def test_every_view_button_goes_to_its_own_view(window: MainWindow) -> None:
    window.viewport._motion.setDuration(224)
    for name, direction in VIEWS.items():
        QTest.mouseClick(window.view_buttons[name], LEFT)
        wait_for_camera(window)
        assert camera_direction(window) == pytest.approx(direction / np.linalg.norm(direction), abs=1e-6), name


@pytest.mark.parametrize("seen_from", [None, "Front", "Back", "Top", "Isometric"])
def test_every_visible_part_of_the_cube_goes_to_its_own_view(window: MainWindow, seen_from: str | None) -> None:
    view, cube = window.viewport, window.viewport.cube

    def go_back() -> None:
        view.open_view() if seen_from is None else view.look_from(VIEWS[seen_from])
        wait_for_camera(window)

    go_back()
    faces, edges, corners = cube._seen()
    parts = [(FACE_DIRECTIONS[f], FACES[f]) for f in faces]
    parts += [(CORNERS[a] + CORNERS[b], (a, b)) for a, b in (EDGES[i] for i in edges)]
    parts += [(CORNERS[i], (i,)) for i in corners]
    for direction, which in parts:
        go_back()
        spots = cube.spots()
        middle = QPointF(sum(spots[i].x() for i in which), sum(spots[i].y() for i in which)) / len(which)
        QTest.mouseClick(cube, LEFT, pos=middle.toPoint())
        wait_for_camera(window)
        assert camera_direction(window) == pytest.approx(direction / np.linalg.norm(direction), abs=1e-6)


def test_cube_arrows_turn_the_camera_the_way_they_point(window: MainWindow) -> None:
    cube = window.viewport.cube
    for name, part, sign in (("left", 0, -1), ("right", 0, 1), ("up", 1, 1), ("down", 1, -1)):
        window.viewport.look_from(VIEWS["Front"])
        wait_for_camera(window)
        QTest.mouseClick(cube, LEFT, pos=cube._arrow_spot(name).toPoint())
        wait_for_camera(window)
        assert camera_direction(window)[part] == pytest.approx(sign * math.sin(math.radians(15)), abs=1e-6)


def test_the_whole_swing_stays_in_the_picture(window: MainWindow) -> None:
    for plane in range(3):
        window.plane_choice.setCurrentIndex(plane)
        for angle in range(0, 91, 10):
            window.set_angle(angle)
            for corner in window.viewport._box_points():
                place = spot(window, window.viewport._to_room(corner))
                assert window.viewport.plotter.rect().contains(place), (plane, angle)


def test_view_options(window: MainWindow) -> None:
    camera = window.viewport.plotter.camera
    window.edges_checkbox.setChecked(True)
    assert window.viewport.arm_actor.prop.show_edges
    window.import_arm(ARM_STL)
    assert window.viewport.arm_actor.prop.show_edges, "a new arm keeps the setting"
    window.edges_checkbox.setChecked(False)
    assert not window.viewport.arm_actor.prop.show_edges
    window.guides_checkbox.setChecked(False)
    assert not window.viewport.grid.GetVisibility() and not window.viewport.axis_arrows["X"].GetVisibility()
    window.import_arm(ARM_STL)
    assert not window.viewport.grid.GetVisibility(), "a new arm keeps the setting"
    window.guides_checkbox.setChecked(True)
    assert window.viewport.grid.GetVisibility() and window.viewport.axis_labels["Y"].actor.GetVisibility()
    window.cube_checkbox.setChecked(False)
    assert not window.viewport.cube.isVisible()
    window.cube_checkbox.setChecked(True)
    assert window.viewport.cube.isVisible()

    def size() -> float:
        return math.dist(spot(window, [0, 0, 0]).toTuple(), spot(window, [0.4, 0, 0]).toTuple())

    before = size()
    window.projection_checkbox.setChecked(True)
    assert camera.GetParallelProjection() and size() == pytest.approx(before, rel=0.08)
    window.projection_checkbox.setChecked(False)
    assert not camera.GetParallelProjection() and size() == pytest.approx(before, rel=0.01)


# -------------------- Arm angle --------------------

def test_the_slider_swings_the_arm_and_points_at_the_results(window: MainWindow) -> None:
    window.on_run()
    for bar in (window.model_angle, window.results_angle):
        for angle in (0, 30, 34, 90):
            bar.slider.setValue(angle)
            assert window.model_angle.slider.value() == window.results_angle.slider.value() == window.angle == angle
            swing = math.radians(angle)
            # The payload starts on the metal at the tip: the back of the channel, 5.41 mm below its middle.
            tip = [0.4445 * math.cos(swing), 0.4445 * math.sin(swing), -0.00541]
            assert window.viewport.payload_place == pytest.approx(tip, abs=1e-6)
            step = window.run.assessment.step_at(angle)
            assert window.chart._dot.get_xydata()[0] == pytest.approx([angle, step.torque])
            lit = window.table.item(window.table.lit, 6).text()
            assert lit == step.assessment, "the lit row says the same as the angle shown"


def test_the_slider_moves_in_two_degree_steps(window: MainWindow) -> None:
    seen = set()
    for value in range(0, 91):
        window.model_angle.slider.setValue(value)
        seen.add(window.angle)
    assert seen == set(range(0, 91, 2))


# -------------------- Motor --------------------

def table_text(window: MainWindow) -> list[tuple[str, ...]]:
    table = window.table
    return [tuple(table.item(r, c).text() for c in range(table.columnCount())) for r in range(table.rowCount())]


def test_a_new_motor_updates_the_results_at_once(window: MainWindow) -> None:
    window.on_run()
    seen = []
    for motor, cartridge, limit in (("11 W", 0, 2.1), ("11 W", 1, 1.05), ("11 W", 2, 0.35), ("5.5 W", 0, 0.5)):
        window.motor_choice.setCurrentText(motor)
        window.cartridge_choice.setCurrentIndex(cartridge)
        assert window.run.assessment.motor_limit == pytest.approx(limit)
        assert f"gives {limit:.2f}" in window.motor_box._detail.text()
        assert table_text(window) == [row.text() for row in window.run.assessment.rows]
        assert not window.out_of_date.isVisibleTo(window)
        assert window.run.assessment.motor.headline in window.statusBar().currentMessage()
        seen.append((table_text(window)[0][2], table_text(window)[-1][3]))
    assert seen == [("60%", "100"), ("119%", "200"), ("358%", "600"), ("251%", "200")]
    assert not window.cartridge_choice.isEnabled(), "the 5.5 W motor has one fixed cartridge"
    window.motor_choice.setCurrentText("11 W")
    assert window.cartridge_choice.isEnabled() and window.motor().top_speed == 200


def test_a_motor_change_that_fails_keeps_the_old_results_whole(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Otherwise a saved report could name the new motor above the old motor's results."""
    window.on_run()
    before = window.run
    monkeypatch.setattr("gui.main_window.assess", lambda *_: 1 / 0)
    with QSignalBlocker(window.cartridge_choice):
        window.cartridge_choice.setCurrentIndex(0)
    with pytest.raises(ZeroDivisionError):
        window.on_motor_changed()
    assert window.run is before and window.run.inputs.motor.top_speed == 200


def test_chart_labels_never_cover_each_other_or_the_curve(window: MainWindow) -> None:
    window.results_tabs.setCurrentWidget(window.chart_tab)
    chart = window.chart
    for grams in (50, 100, 250, 500, 1000, 3000, 30000):
        window.load_box.setValue(grams)
        window.on_run()
        for motor in range(2):
            window.motor_choice.setCurrentIndex(motor)
            for cartridge in range(window.cartridge_choice.count()):
                window.cartridge_choice.setCurrentIndex(cartridge)
                chart.draw()
                texts = [t for t in chart._axes.texts if t is not chart._value]
                boxes = [t.get_window_extent() for t in texts]
                case = (grams, window.motor().label)
                for i, box in enumerate(boxes):
                    for other in boxes[:i]:
                        assert not box.overlaps(other), (case, [t.get_text() for t in texts])
                steps = [(s.angle, s.torque) for s in window.run.assessment.steps]
                curve = chart._axes.transData.transform(steps)
                for text, box in zip(texts, boxes):
                    inside = (curve > box.min + 2).all(axis=1) & (curve < box.max - 2).all(axis=1)
                    assert not inside.any(), (case, text.get_text())


def test_a_stall_and_a_metal_failure_both_show(window: MainWindow) -> None:
    window.load_box.setValue(30000)
    window.material_choice.setCurrentText("ABS Plastic")
    window.on_run()
    assert window.motor_box._headline.text().startswith("Stalls")
    assert window.metal_box._headline.text().startswith("Fails")
    assert table_text(window)[0][6] == "STALL + FAIL", "both problems show, not just one"


# -------------------- Out of date --------------------

def test_changed_inputs_mark_the_results_out_of_date(window: MainWindow) -> None:
    window.on_run()
    changes = [
        (window.load_box.setValue, 300, 250),
        (window.payload_boxes[1].setValue, 400, 444.5),
        (window.pivot_boxes[1].setValue, 20, 0),
        (window.material_choice.setCurrentIndex, 3, 0),
        (window.plane_choice.setCurrentIndex, 1, 0),
    ]
    for change, new, old in changes:
        change(new)
        assert window.out_of_date.isVisibleTo(window.results_pages) and not window.results_are_current()
        assert window.statusBar().currentMessage() == "Inputs changed. Press Run to update."
        change(old)
        assert not window.out_of_date.isVisibleTo(window.results_pages) and window.results_are_current()


def test_scrolling_past_a_setting_never_changes_it(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    menus = [window.motor_choice, window.cartridge_choice, window.plane_choice, window.material_choice]
    numbers = [*window.pivot_boxes, *window.payload_boxes, window.load_box]

    before = (window.motor(), window._settings())
    for control in (*menus, *numbers):
        spin_wheel(control, control.rect().center(), -120)
        assert (window.motor(), window._settings()) == before, control.accessibleName()
        assert control.focusPolicy() == Qt.FocusPolicy.StrongFocus, "the wheel mustn't click into it either"

    monkeypatch.setattr(type(window.load_box), "hasFocus", lambda _: True)
    spin_wheel(window.load_box, window.load_box.rect().center(), -120)
    assert window.load_box.value() == 200, "a box you have clicked into still follows the wheel"


def test_a_new_arm_marks_the_results_out_of_date(window: MainWindow, tmp_path: Path) -> None:
    window.on_run()
    channel(25.4, 14, 1.6, 300).export(tmp_path / "short.stl")
    window.import_arm(tmp_path / "short.stl")
    assert window.payload_boxes[1].value() == pytest.approx(300)
    assert "read as millimetres" in window.arm_info.text()
    assert window.out_of_date.isVisibleTo(window.results_pages)
    window.motor_choice.setCurrentText("5.5 W")
    assert window.out_of_date.isVisibleTo(window.results_pages), "a new motor alone doesn't make old results current"
    window.on_run()
    assert not window.out_of_date.isVisibleTo(window.results_pages)


# -------------------- Run and report --------------------

def test_run_needs_an_arm(window: MainWindow) -> None:
    window.arm = None
    window.on_run()
    assert window.messages == [("No arm imported", "Please import an STL file before running the simulation.")]


def set_boxes(boxes: list, place: ArrayLike) -> None:
    for box, value in zip(boxes, place):
        box.setValue(float(value) * 1000)


def test_a_new_arm_starts_with_the_payload_on_the_metal(window: MainWindow) -> None:
    payload = [box.value() / 1000 for box in window.payload_boxes]
    assert payload[1] == pytest.approx(window.arm["arm_length"], abs=1e-5)
    assert geometry.touches_arm(window.arm, payload)


@pytest.mark.parametrize("pivot_on, payload_on", [(True, True), (True, False), (False, True), (False, False)])
def test_run_needs_the_pivot_or_the_payload_on_the_arm(window: MainWindow, pivot_on: bool, payload_on: bool) -> None:
    arm, length = window.arm, window.arm["arm_length"]
    # The middle of the channel is its open side: inside the bounding box but off the metal.
    pivot_off, payload_off = [0, 0.02, 0], [0, length - 0.02, 0]
    set_boxes(window.pivot_boxes, geometry.closest_on_arm(arm, pivot_off) if pivot_on else pivot_off)
    set_boxes(window.payload_boxes, geometry.closest_on_arm(arm, payload_off) if payload_on else payload_off)
    window.on_run()
    if pivot_on or payload_on:
        assert window.messages == [] and window.results_are_current()
    else:
        assert window.messages == [("Invalid joint placement", OFF_THE_ARM)]
        assert window.run is None and window.statusBar().currentMessage() == "Invalid joint placement."
        assert "Neither the pivot nor the payload point is touching the arm" in OFF_THE_ARM


def test_columns_explain_themselves(window: MainWindow) -> None:
    window.on_run()
    header = [window.table.horizontalHeaderItem(i) for i in range(window.table.columnCount())]
    tips = {item.text().replace("\n", " "): item.toolTip() for item in header}
    assert list(tips) == list(COLUMNS)
    assert "Below 100%" in tips["Motor capacity used (%)"] and "slows down" in tips["Motor capacity used (%)"]
    assert "Below 1.0" in tips["Structural safety factor"] and "≥100" in tips["Structural safety factor"]
    assert tips["Maximum stress (MPa)"] and "STALL" in tips["Assessment"] and "FAIL" in tips["Assessment"]
    stress = [float(window.table.item(r, 4).text()) for r in range(window.table.rowCount())]
    assert stress == pytest.approx([row.stress / 1e6 for row in window.run.assessment.rows], abs=0.05)


def test_the_report_matches_the_window(window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "report.md"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    window.on_save_report()
    assert not path.exists() and "Press Run first" in window.messages[-1][1]
    window.on_run()
    window.load_box.setValue(260)
    window.on_save_report()
    assert not path.exists() and "Press Run" in window.messages[-1][1]
    window.load_box.setValue(250)
    QTest.mouseClick(window.report_button, LEFT)
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    assert [tuple(c.strip() for c in line.strip("|").split("|"))[:7] for line in lines[2:]] == table_text(window)


# -------------------- Keyboard --------------------

def test_everything_can_be_reached_and_used_from_the_keyboard(window: MainWindow) -> None:
    window.activateWindow()
    # The properties panel shows one part at a time, so each part's controls are checked with it selected.
    always = [
        window.browse_button, window.report_button, window.run_button, window.heatmap_checkbox, window.tree,
        window.viewport.plotter, *window.view_buttons.values(), window.edges_checkbox, window.cube_checkbox,
        window.projection_checkbox, window.guides_checkbox, window.model_angle.slider, *window.workflow.steps,
    ]
    for part, controls in (
        ("motor", [window.motor_choice, window.cartridge_choice]),
        ("pivot", [window.plane_choice, *window.pivot_boxes]),
        ("payload", [window.load_box, *window.payload_boxes]),
        ("material", [window.material_choice]),
    ):
        window.select(part)
        window.browse_button.setFocus()
        reached, control = set(), window.focusWidget()
        while control not in reached:
            reached.add(control)
            QTest.keyClick(control, Qt.Key.Key_Tab)
            control = window.focusWidget()
        assert [c.accessibleName() for c in (*always, *controls) if c not in reached] == [], part

    QTest.keyClick(window.run_button, Qt.Key.Key_Space)
    assert window.run is not None
    QTest.keyClick(window.model_angle.slider, Qt.Key.Key_Right)
    assert window.angle == 2
    window.viewport.look_from(VIEWS["Front"])
    wait_for_camera(window)
    QTest.keyClick(window.viewport.plotter, Qt.Key.Key_Up)
    wait_for_camera(window)
    assert camera_direction(window)[1] == pytest.approx(math.sin(math.radians(15)), abs=1e-6)


# -------------------- Workspace: state, workflow and selection --------------------

from gui import main_window as mw  # noqa: E402
from gui.viewport import SELECTED  # noqa: E402
from gui.workspace import COMPLETE, PENDING, PROGRESS  # noqa: E402


def steps(window: MainWindow) -> list[str]:
    return [window.workflow.state_of(i) for i in range(4)]


def put_pivot_on_the_arm(window: MainWindow) -> None:
    set_boxes(window.pivot_boxes, geometry.closest_on_arm(window.arm, [0, 0, 0]))


def test_the_state_follows_the_settings_and_the_last_run(window: MainWindow) -> None:
    assert window.sim_state() == mw.READY and steps(window) == [COMPLETE, COMPLETE, PENDING, PENDING]
    assert window.state_label.accessibleName() == mw.READY
    window.on_run()
    assert window.sim_state() == mw.CURRENT and steps(window) == [COMPLETE] * 4
    window.load_box.setValue(300)
    assert window.sim_state() == mw.CHANGED and steps(window)[2:] == [PENDING, PENDING]
    assert "out of date" in window.workflow.guidance.text()
    window.load_box.setValue(250)
    assert window.sim_state() == mw.CURRENT

    length = window.arm["arm_length"]
    set_boxes(window.pivot_boxes, [0, 0.02, 0])
    set_boxes(window.payload_boxes, [0, length - 0.02, 0])
    assert window.sim_state() == mw.INCOMPLETE and steps(window)[:2] == [COMPLETE, PROGRESS]
    assert "Off the arm" in window.pivot_contact.text() and "Off the arm" in window.payload_contact.text()
    window.arm = None
    window.on_inputs_changed()
    assert window.sim_state() == mw.NO_MODEL and steps(window) == [PENDING] * 4


def test_a_failed_run_keeps_the_last_results_and_says_so(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window.on_run()
    good = window.run
    window.load_box.setValue(300)
    monkeypatch.setattr("gui.main_window.solve_beam", lambda *_: 1 / 0)
    window.on_run()
    assert window.run is good and window.sim_state() == mw.FAILED
    assert window.messages[-1][0] == "Simulation Error"
    assert window.out_of_date.isVisibleTo(window.results_pages) and "failed" in window.out_of_date.text()
    assert "Simulation failed" in window.log_view.toPlainText()
    assert not window.heatmap_mode.isEnabled() or not window.heatmap_checkbox.isChecked()


def test_stale_results_are_never_drawn_as_current(window: MainWindow) -> None:
    window.results_tabs.setCurrentWidget(window.section_view)
    window.heatmap_checkbox.setChecked(True)
    window.on_run()
    assert window.section_view._last_snapshot is not None and window.viewport._heatmap_visible
    window.load_box.setValue(400)
    assert window.section_view._last_snapshot is None, "the cross-section clears"
    assert not window.viewport._heatmap_visible, "the heatmap goes"
    window.on_run()
    assert window.section_view._last_snapshot is not None and window.viewport._heatmap_visible
    window.heatmap_checkbox.setChecked(False)


def test_the_tree_the_panel_and_the_view_select_the_same_part(window: MainWindow) -> None:
    for key in ("arm", "pivot", "motor", "payload", "material", "assembly"):
        window.tree.setCurrentItem(window.tree.items[key])
        assert window.selected == key
        assert window.property_pages.currentWidget() is window.pages[key].parentWidget()
        assert window.viewport._selected == (key if key in ("arm", "pivot", "payload") else None)
    window.viewport.picked.emit("payload")
    assert window.tree.currentItem() is window.tree.items["payload"]
    assert window.viewport.payload.prop.color == pv.Color(SELECTED["payload"])
    window.viewport.picked.emit(None)
    assert window.selected == "assembly" and window.viewport._selected is None


def test_clicking_in_the_view_picks_what_is_drawn_there(window: MainWindow) -> None:
    put_pivot_on_the_arm(window)
    view = window.viewport
    view.plotter._render()
    ratio = window.devicePixelRatioF()

    def device(place: ArrayLike) -> tuple[int, int]:
        point = spot(window, place)
        return round(point.x() * ratio), round((view.plotter.height() - point.y()) * ratio)

    assert view.part_at(*device(view.payload_place)) == "payload"
    assert view.part_at(*device(view._to_room(window.read_inputs().pivot_position))) == "pivot"
    on_metal = geometry.closest_on_arm(window.arm, [0, 0.25, -0.01])
    assert view.part_at(*device(view._to_room(on_metal))) == "arm"
    assert view.part_at(5, 5) is None

    QTest.mouseClick(view.plotter, LEFT, pos=spot(window, view._to_room(on_metal)))
    settle()
    assert window.selected == "arm"
    QTest.mouseClick(view.plotter, LEFT, pos=QPoint(8, 8))
    settle()
    assert window.selected == "assembly", "a click on empty space selects nothing"


def test_workflow_steps_go_to_their_place(window: MainWindow) -> None:
    window.workflow.steps[0].click()
    assert window.selected == "arm"
    window.workflow.steps[1].click()
    assert window.selected in ("pivot", "payload")
    window.results_tabs.setCurrentWidget(window.log_view)
    window.workflow.steps[3].click()
    assert window.results_tabs.currentWidget() is window.results_pages


def test_the_summary_matches_the_verdicts(window: MainWindow) -> None:
    window.on_run()
    assert window.summary.text() == mw.summary_text(window.run.assessment)
    assert "torque capacity below 33°" in window.summary.text()


# -------------------- Trackpad, standard views and framing --------------------

from PySide6.QtGui import QNativeGestureEvent, QPointingDevice  # noqa: E402

from gui.viewport import OPENING_VIEW, view_axes  # noqa: E402
from visualisation.force_display import CHIP  # noqa: E402
from visualisation.stress_heatmap import HeatmapMode  # noqa: E402


def two_fingers(over: QWidget, dx: int, dy: int, phase: Qt.ScrollPhase = Qt.ScrollPhase.ScrollUpdate) -> None:
    place = QPointF(400, 200)
    event = QWheelEvent(place, over.mapToGlobal(place), QPoint(dx, dy), QPoint(dx * 2, dy * 2),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, phase, False)
    QApplication.sendEvent(over, event)


def gesture(over: QWidget, kind: Qt.NativeGestureType, value: float) -> None:
    place = QPointF(400, 200)
    event = QNativeGestureEvent(kind, QPointingDevice.primaryPointingDevice(), 2, place, place,
                                over.mapToGlobal(place), value, QPointF(), 0)
    QApplication.sendEvent(over, event)


def test_two_fingers_pan_pinch_zooms_and_twist_orbits(window: MainWindow) -> None:
    view, camera = window.viewport, window.viewport.plotter.camera
    focus, direction, distance = np.array(camera.GetFocalPoint()), camera_direction(window), camera.GetDistance()
    two_fingers(view.plotter, 30, -20)
    moved = np.array(camera.GetFocalPoint()) - focus
    assert np.linalg.norm(moved) > 0.005 and camera.GetDistance() == pytest.approx(distance)
    assert camera_direction(window) == pytest.approx(direction), "panning doesn't turn the view"
    right, up = view._camera_axes()[:, 0], view._camera_axes()[:, 1]
    assert moved @ right < 0 and moved @ up > 0, "the picture follows the fingers: right and up"

    focus = np.array(camera.GetFocalPoint())
    two_fingers(view.plotter, 30, 0, Qt.ScrollPhase.ScrollMomentum)
    assert np.array(camera.GetFocalPoint()) == pytest.approx(focus), "no coasting after the fingers lift"

    gesture(view.plotter, Qt.NativeGestureType.ZoomNativeGesture, 0.2)
    assert camera.GetDistance() < distance and camera_direction(window) == pytest.approx(direction)
    gesture(view.plotter, Qt.NativeGestureType.RotateNativeGesture, 20)
    assert np.linalg.norm(camera_direction(window) - direction) > 0.1
    assert abs(view._camera_axes()[1, 0]) < 1e-9, "twisting orbits around the vertical, so the view stays level"


@pytest.mark.parametrize("name", ["Front", "Back", "Left", "Right", "Top", "Bottom"])
def test_standard_views_are_true_orthographic_projections(window: MainWindow, name: str) -> None:
    view = window.viewport
    QTest.mouseClick(window.view_buttons[name], LEFT)
    wait_for_camera(window)
    direction = VIEWS[name] / np.linalg.norm(VIEWS[name])
    assert camera_direction(window) == pytest.approx(direction, abs=1e-12)
    assert view.plotter.camera.GetParallelProjection() and window.projection_checkbox.isChecked()
    # Points one behind the other along the line of sight land on the same pixel: no other face shows.
    for corner in view._box_points():
        near, far = view._to_room(corner), view._to_room(corner) - direction * 0.05
        assert view.pixel(near) == pytest.approx(view.pixel(far), abs=1e-6)
    assert window.arm["vertices"][0] == pytest.approx(window.viewport.mesh.points[0]), "the model isn't moved"


def test_fit_centres_the_arm_and_fills_the_view(window: MainWindow) -> None:
    view = window.viewport
    for name in ("Front", "Right", "Top"):
        view.look_from(VIEWS[name])
        wait_for_camera(window)
        # The arm and the force arrow, which is part of what is drawn and is framed with it.
        places = [view._to_room(p) for p in view._box_points()] + [view.force.end]
        spots = np.array([spot(window, p).toTuple() for p in places])
        width, height = view.plotter.width(), view.plotter.height()
        assert (spots >= 0).all() and (spots[:, 0] <= width).all() and (spots[:, 1] <= height).all(), name
        filled = max(np.ptp(spots[:, 0]) / width, np.ptp(spots[:, 1]) / height)
        assert filled > 0.4, (name, filled)


def test_reset_goes_back_to_the_opening_perspective_view(window: MainWindow) -> None:
    QTest.mouseClick(window.view_buttons["Right"], LEFT)
    wait_for_camera(window)
    QTest.mouseClick(window.view_buttons["Reset"], LEFT)
    wait_for_camera(window)
    assert not window.viewport.plotter.camera.GetParallelProjection() and not window.projection_checkbox.isChecked()
    assert camera_direction(window) == pytest.approx(view_axes(OPENING_VIEW)[:, 2])


def test_the_heatmap_is_red_at_the_highest_stress_and_blue_at_the_lowest(window: MainWindow) -> None:
    put_pivot_on_the_arm(window)
    window.on_run()
    window.heatmap_checkbox.setChecked(True)
    mapper, mesh = window.viewport.arm_actor.GetMapper(), window.viewport.mesh
    lut, (low, high) = mapper.GetLookupTable(), mapper.GetScalarRange()
    values = mesh.point_data[HeatmapMode.NORMAL_STRESS.value]
    assert (low, high) == pytest.approx((0, values.max())), "the scale runs from 0 to the peak, in MPa"
    assert values.max() == pytest.approx(abs(window.viewport._heatmap_peak.value) / 1e6)
    top, bottom = (np.array(lut.map_value(v)[:3]) for v in (values.max(), 0))
    assert top[0] > 0.8 and top[2] < 0.3, "highest stress is red"
    assert bottom[2] > 0.8 and bottom[0] < 0.3, "lowest stress is blue"
    assert window.viewport._heatmap_scalar_bar.GetLookupTable() is lut, "the legend is the same scale"
    window.heatmap_checkbox.setChecked(False)


def test_text_in_the_3d_view_is_light_on_dark(window: MainWindow) -> None:
    view = window.viewport
    labels = [view.pivot_label, *view.axis_labels.values(), view.force.label, view._peak_label]
    for label in labels:
        style = label.actor.GetTextProperty()
        red, green, blue = style.GetColor()
        assert 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.35, label.actor.GetInput()
        assert style.GetBackgroundOpacity() > 0.5 and style.GetBackgroundColor() == pytest.approx(CHIP)
    put_pivot_on_the_arm(window)
    window.on_run()
    window.heatmap_checkbox.setChecked(True)
    bar = view._heatmap_scalar_bar
    for style in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty()):
        assert min(style.GetColor()) > 0.8, "the legend is near white"
    window.heatmap_checkbox.setChecked(False)


# -------------------- Assembly of several members --------------------

def add_member(window: MainWindow) -> None:
    QTest.mouseClick(window.add_member_button, LEFT)
    settle()


def test_an_added_member_is_another_copy_of_the_same_mesh(window: MainWindow) -> None:
    add_member(window)
    assembly, view = window.assembly, window.viewport
    assert [m.id for m in assembly.members] == ["M1", "M2"] and [j.id for j in assembly.joints] == ["J0", "J1"]
    assert {"member:M2", "joint:J1"} <= set(window.tree.items)
    assert window.selected == "member:M2" and window.property_pages.currentWidget() is window.pages["member"].parentWidget()
    actor = view.member_actors["M2"]
    assert actor.mapper.dataset is view.mesh, "one copy of the triangles, drawn twice"
    assert np.asarray(actor.user_matrix) == pytest.approx(view.pose @ assembly.member("M2").matrix())

    window.member_position[0].setValue(30)
    assert assembly.member("M2").position[0] == pytest.approx(0.03)
    assert np.asarray(actor.user_matrix)[:3, 3] == pytest.approx(view._to_room(assembly.member("M2").position))
    window.member_material.setCurrentText("Mild Steel")
    assert assembly.member("M2").material == "Mild Steel" and assembly.member("M1").material != "Mild Steel"


def test_members_can_be_hidden_one_by_one(window: MainWindow) -> None:
    add_member(window)
    window.tree.items["member:M2"].setCheckState(0, Qt.CheckState.Unchecked)
    assert not window.viewport.member_actors["M2"].GetVisibility() and window.viewport.arm_actor.GetVisibility()
    window.tree.items["arm"].setCheckState(0, Qt.CheckState.Unchecked)
    assert not window.viewport.arm_actor.GetVisibility()
    window.tree.items["arm"].setCheckState(0, Qt.CheckState.Checked)
    assert window.viewport.arm_actor.GetVisibility() and not window.viewport.member_actors["M2"].GetVisibility()


def test_an_added_member_and_joint_can_be_picked_and_lit_up(window: MainWindow) -> None:
    add_member(window)
    window.payload_boxes[1].setValue(200)   # off the elbow, which the payload would cover
    view = window.viewport
    view.look_from(VIEWS["Front"])   # looking along -Z, at the side of M2 that faces +Z
    wait_for_camera(window)
    view.plotter._render()
    ratio = window.devicePixelRatioF()

    def device(place: ArrayLike) -> tuple[int, int]:
        point = spot(window, place)
        return round(point.x() * ratio), round((view.plotter.height() - point.y()) * ratio)

    member = window.assembly.member("M2")
    middle = member.to_assembly(geometry.closest_on_arm(window.arm, [0.005, 0.3, window.arm["depth"]]))
    assert view.part_at(*device(view._to_room(middle))) == "member:M2"
    assert view.part_at(*device(view._to_room(window.assembly.joint("J1").position))) == "joint:J1"
    view.picked.emit("joint:J1")
    assert window.selected == "joint:J1" and window.joint_values["ID"].text() == "J1"
    assert view.joint_actors["J1"][0].prop.color == pv.Color(SELECTED["joint"])


def test_run_solves_the_whole_assembly(window: MainWindow) -> None:
    put_pivot_on_the_arm(window)
    add_member(window)
    assert window.sim_state() == mw.READY
    window.on_run()
    assert window.assembly_run is not None and window.run is None and window.messages == []
    assert window.sim_state() == mw.CURRENT and window.results_pages.currentIndex() == 2
    result = window.assembly_run.result
    assert window.assembly_results.members.rowCount() == 2 and window.assembly_results.joints.rowCount() == 2
    assert "Shoulder motor" in window.assembly_results.summary.text()
    assert not window.results_tabs.isTabEnabled(window.results_tabs.indexOf(window.chart_tab))
    # The shoulder holds both members, so it needs more torque than for the first alone.
    one = abs(motor_torque(window.arm, window.read_inputs(), 0))
    assert abs(result.joint_torque("J0", 0)) > one
    window.member_rotation[2].setValue(-30)
    assert window.sim_state() == mw.CHANGED and window.assembly_stale.isVisibleTo(window.results_pages)


def test_an_assembly_that_would_fold_is_refused_with_the_reason(window: MainWindow) -> None:
    add_member(window)
    window.select("joint:J1")
    window.joint_held.setChecked(False)
    assert window.sim_state() == mw.INCOMPLETE
    assert "Unstable" in window.workflow.guidance.text()
    window.select("assembly")
    assert "Unstable" in window.checks.text()
    window.on_run()
    assert window.assembly_run is None
    assert window.messages and window.messages[-1][0] == "Assembly can't be solved" and "J1" in window.messages[-1][1]


def test_removing_the_added_member_goes_back_to_the_one_member_model(window: MainWindow) -> None:
    add_member(window)
    window.payload_member.setCurrentText("M2")
    window.select("member:M2")
    QTest.mouseClick(window.remove_member_button, LEFT)
    assert window.assembly.load("L1").member == "M1", "the payload goes back to M1, it isn't deleted"
    assert [m.id for m in window.assembly.members] == ["M1"] and [j.id for j in window.assembly.joints] == ["J0"]
    assert window.selected == "assembly" and "member:M2" not in window.tree.items and not window.viewport.member_actors
    window.on_run()
    assert window.run is not None and window.results_tabs.isTabEnabled(window.results_tabs.indexOf(window.chart_tab))


# -------------------- Scrolling the panels --------------------

def scroll(over: QWidget, dy: int, dx: int = 0, phase: Qt.ScrollPhase = Qt.ScrollPhase.ScrollUpdate) -> None:
    place = QPointF(over.width() / 2, over.height() / 2)
    event = QWheelEvent(place, over.mapToGlobal(place), QPoint(dx, dy), QPoint(dx * 2, dy * 2),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, phase, False)
    QApplication.sendEvent(over, event)


def test_trackpad_scrolling_in_the_panels_is_turned_round(window: MainWindow) -> None:
    from PySide6.QtWidgets import QPlainTextEdit
    plain = QPlainTextEdit("\n".join(map(str, range(400))))   # an ordinary panel, as Qt scrolls it
    plain.resize(300, 200)
    plain.show()
    window.results_tabs.setCurrentWidget(window.log_view)
    window.log_view.setPlainText("\n".join(map(str, range(400))))
    settle()
    ours = window.log_view
    for area in (plain, ours):
        area.verticalScrollBar().setValue(200)
    scroll(plain.viewport(), -60)
    scroll(ours.viewport(), -60)
    normal = plain.verticalScrollBar().value() - 200
    turned = ours.verticalScrollBar().value() - 200
    assert normal != 0 and turned == -normal, "the same fingers move our panel the other way"

    # A mouse wheel and sideways scrolling are left alone.
    for area in (plain, ours):
        area.verticalScrollBar().setValue(200)
        scroll(area.viewport(), -120, phase=Qt.ScrollPhase.NoScrollPhase)
    assert ours.verticalScrollBar().value() == plain.verticalScrollBar().value()
    plain.close()


def test_the_3d_view_is_not_turned_round(window: MainWindow) -> None:
    """Two fingers still drag the picture the way they move: right and up."""
    view, camera = window.viewport, window.viewport.plotter.camera
    focus = np.array(camera.GetFocalPoint())
    two_fingers(view.plotter, 30, -20)
    moved = np.array(camera.GetFocalPoint()) - focus
    assert moved @ view._camera_axes()[:, 0] < 0 and moved @ view._camera_axes()[:, 1] > 0


# -------------------- Adjusting a held joint --------------------

def test_a_held_joint_turns_only_while_it_is_being_adjusted(window: MainWindow) -> None:
    put_pivot_on_the_arm(window)
    add_member(window)
    window.on_run()
    view, before = window.viewport, np.asarray(window.viewport.member_actors["M2"].user_matrix).copy()
    window.select("joint:J1")
    assert not window.angle_editor.isVisible() and window.angle_button.isEnabled(), "no turning until you ask"

    QTest.mouseClick(window.angle_button, LEFT)
    assert window.angle_editor.isVisible()
    window.angle_slider.setValue(40)
    assert window.angle_number.value() == 40
    moved = np.asarray(view.member_actors["M2"].user_matrix)
    assert not np.allclose(moved, before), "the member beyond the joint follows the preview"
    assert window.assembly.joint("J1").angle == 0, "a preview isn't saved"
    assert window.sim_state() == mw.CURRENT, "nor does it touch the results"

    QTest.mouseClick(window.angle_cancel, LEFT)
    assert not window.angle_editor.isVisible()
    assert np.asarray(view.member_actors["M2"].user_matrix) == pytest.approx(before)

    QTest.mouseClick(window.angle_button, LEFT)
    window.angle_number.setValue(-25)
    QTest.mouseClick(window.angle_save, LEFT)
    assert window.assembly.joint("J1").angle == -25 and not window.angle_editor.isVisible()
    assert window.sim_state() == mw.CHANGED and "-25°" in window.joint_values["Saved angle"].text()
    window.on_run()
    assert window.assembly_run.result.assembly.member("M2") != window.assembly.member("M2"), "solved where it's drawn"
    assert window.assembly_run.result.assembly.joint("J1").held, "and still held during the run"


def test_leaving_or_running_while_adjusting_keeps_the_saved_angle(window: MainWindow) -> None:
    add_member(window)
    for leave in (lambda: window.select("assembly"), window.on_run):
        window.select("joint:J1")
        QTest.mouseClick(window.angle_button, LEFT)
        window.angle_slider.setValue(70)
        leave()
        assert window._editing is None and window.assembly.joint("J1").angle == 0


def test_a_free_revolute_joint_can_be_previewed_and_saved_while_staying_free(window: MainWindow) -> None:
    put_pivot_on_the_arm(window)
    add_member(window)
    window.select("joint:J1")
    window.joint_held.setChecked(False)
    assert window.angle_button.isEnabled(), "free revolute joints can be previewed and positioned too"
    before = np.asarray(window.viewport.member_actors["M2"].user_matrix).copy()

    QTest.mouseClick(window.angle_button, LEFT)
    window.angle_slider.setValue(35)
    assert not np.allclose(np.asarray(window.viewport.member_actors["M2"].user_matrix), before)
    assert window.assembly.joint("J1").angle == 0, "preview does not mutate the assembly"

    QTest.mouseClick(window.angle_save, LEFT)
    assert window.assembly.joint("J1").angle == 35 and not window.assembly.joint("J1").held
    assert window.sim_state() == mw.INCOMPLETE
    window.on_run()
    assert window.assembly_run is None and "Unstable" in window.messages[-1][1]


def test_previewing_a_joint_hides_stale_heatmap_and_cancel_restores_it(window: MainWindow) -> None:
    put_pivot_on_the_arm(window)
    add_member(window)
    window.on_run()
    window.heatmap_checkbox.setChecked(True)
    view = window.viewport
    assert view.heatmap_shown and view._peak_marker.GetVisibility()

    window.select("joint:J1")
    QTest.mouseClick(window.angle_button, LEFT)
    window.angle_slider.setValue(45)
    assert not view.heatmap_shown and not view._peak_marker.GetVisibility()
    assert view._edit_joint == "J1" and view._edit_moving == {"M2"}

    QTest.mouseClick(window.angle_cancel, LEFT)
    assert view.heatmap_shown and view._peak_marker.GetVisibility()
    assert view._edit_joint is None and not view._edit_moving

    QTest.mouseClick(window.angle_button, LEFT)
    window.angle_slider.setValue(30)
    QTest.mouseClick(window.angle_save, LEFT)
    assert not view.heatmap_shown and view._edit_joint is None
    window.heatmap_checkbox.setChecked(False)


def test_switching_a_joint_to_fixed_resets_its_saved_angle(window: MainWindow) -> None:
    add_member(window)
    window.select("joint:J1")
    QTest.mouseClick(window.angle_button, LEFT)
    window.angle_slider.setValue(40)
    QTest.mouseClick(window.angle_save, LEFT)
    assert window.assembly.joint("J1").angle == 40
    window.joint_kind.setCurrentIndex(window.joint_kind.findData(mw.FIXED))
    assert window.assembly.joint("J1").angle == 0.0 and not window.angle_button.isEnabled()
    window.joint_kind.setCurrentIndex(window.joint_kind.findData(mw.REVOLUTE))
    assert window.assembly.joint("J1").angle == 0.0 and window.angle_button.isEnabled()


def test_gui_checks_validate_the_posed_assembly(window: MainWindow) -> None:
    add_member(window)
    window.on_add_joint()   # J2 fixed between M1 and M2
    window.select("joint:J1")
    QTest.mouseClick(window.angle_button, LEFT)
    window.angle_slider.setValue(30)
    QTest.mouseClick(window.angle_save, LEFT)
    assert window.issues() == mw.validate(mw.posed(window.assembly))


def test_the_payload_rides_on_the_member_that_carries_it(window: MainWindow) -> None:
    add_member(window)
    window.select("payload")
    window.payload_member.setCurrentText("M2")
    view = window.viewport
    tip = window.assembly.member("M2").to_assembly(window.read_inputs().payload_on(window.arm))
    assert view.payload_place == pytest.approx(view._to_room(tip))
    window.select("joint:J1")
    QTest.mouseClick(window.angle_button, LEFT)
    window.angle_slider.setValue(60)
    QTest.mouseClick(window.angle_save, LEFT)
    turned = mw.posed(window.assembly).member("M2").to_assembly(window.read_inputs().payload_on(window.arm))
    assert view.payload_place == pytest.approx(view._to_room(turned))


def test_a_held_joint_without_a_motor_is_not_taken_as_unlimited(window: MainWindow) -> None:
    put_pivot_on_the_arm(window)
    add_member(window)
    window.on_run()
    joints = window.assembly_results.joints
    checks = {joints.item(r, 0).text(): joints.item(r, 6).text() for r in range(joints.rowCount())}
    assert checks["J1"] == "not checked" and "No motor rating" in window.assembly_results.summary.text()
    window.select("joint:J1")
    window.joint_motor.setCurrentIndex(window.joint_motor.findData(mw.DEFAULT_MOTOR.label))
    window.on_run()
    checks = {joints.item(r, 0).text(): joints.item(r, 6).text() for r in range(joints.rowCount())}
    assert checks["J1"] in ("OK", "SLOW", "STALL")


# -------------------- Heatmap of an assembly --------------------

def test_the_heatmap_shows_every_member_of_an_assembly_on_one_scale(window: MainWindow) -> None:
    from visualisation.stress_heatmap import MEMBER_ARRAY
    put_pivot_on_the_arm(window)
    add_member(window)
    window.member_rotation[2].setValue(-35)   # turned, so a misplaced heatmap would show
    window.on_run()
    window.heatmap_checkbox.setChecked(True)
    view, result = window.viewport, window.assembly_run.result
    actors = {"M1": view.arm_actor, "M2": view.member_actors["M2"]}
    ranges = set()
    for member_id, actor in actors.items():
        mapper = actor.GetMapper()
        assert mapper.GetScalarVisibility() and mapper.GetArrayName() == MEMBER_ARRAY + member_id
        # What the mapper draws (for the first member, a smoothed copy made from the mesh) carries the array.
        assert mapper.GetInput().GetPointData().HasArray(MEMBER_ARRAY + member_id)
        ranges.add(tuple(np.round(mapper.GetScalarRange(), 9)))
        values = view.mesh.point_data[MEMBER_ARRAY + member_id]
        assert np.nanmax(values) == pytest.approx(result.member_stress(member_id, window.angle) / 1e6, rel=0.05)
    assert len(ranges) == 1, "both members use the same colour scale"
    assert not np.allclose(view.mesh.point_data[MEMBER_ARRAY + "M1"], view.mesh.point_data[MEMBER_ARRAY + "M2"])
    assert view._heatmap_scalar_bar is not None and window.heatmap_mode.isEnabled()

    # The peak marker sits on the vertex the peak came from, wherever that member has been turned.
    peak = view._heatmap_peak
    member = result.assembly.member(peak.member)
    place = view._to_room(member.to_assembly(view.mesh.points[peak.vertex_index]))
    assert np.asarray(view._peak_marker.user_matrix)[:3, 3] == pytest.approx(place)

    window.heatmap_mode.setCurrentIndex(1)   # safety factor: the legend follows
    assert view._heatmap_scalar_bar.GetTitle() == "Safety factor"
    window.set_angle(60)
    assert view.heatmap_shown

    window.member_position[0].setValue(5)    # out of date: plain metal until Run
    assert not view.heatmap_shown and not view.member_actors["M2"].GetMapper().GetScalarVisibility()
    window.heatmap_mode.setCurrentIndex(0)
    window.heatmap_checkbox.setChecked(False)


def test_a_member_without_a_result_is_grey_not_a_copy(window: MainWindow) -> None:
    from visualisation.stress_heatmap import MEMBER_ARRAY
    from visualisation.stress_heatmap import HeatmapMode
    put_pivot_on_the_arm(window)
    add_member(window)
    window.on_run()
    result = window.assembly_run.result
    partial = result.__class__(**{**result.__dict__, "members": {"M1": result.members["M1"]}})
    window.viewport.show_assembly_heatmap(partial, 0, HeatmapMode.NORMAL_STRESS)
    assert np.isnan(window.viewport.mesh.point_data[MEMBER_ARRAY + "M2"]).all()
    assert np.isfinite(window.viewport.mesh.point_data[MEMBER_ARRAY + "M1"]).all()
    window.viewport.hide_heatmap()
    assert not any(name.startswith(MEMBER_ARRAY) for name in window.viewport.mesh.point_data.keys())


def test_signed_normal_stress_mode_shows_tension_and_compression_on_both_members(window: MainWindow) -> None:
    from visualisation.stress_heatmap import MEMBER_ARRAY

    put_pivot_on_the_arm(window)
    add_member(window)
    window.payload_member.setCurrentText("M2")
    window.member_rotation[2].setValue(-35)
    window.on_run()
    window.heatmap_checkbox.setChecked(True)
    window.heatmap_mode.setCurrentIndex(2)   # Normal stress (σ)

    view = window.viewport
    assert view._heatmap_scalar_bar.GetTitle() == "Normal stress (MPa)"
    low, high = view.arm_actor.GetMapper().GetScalarRange()
    assert low == pytest.approx(-high) and high > 0
    assert tuple(np.round(view.member_actors["M2"].GetMapper().GetScalarRange(), 9)) == tuple(
        np.round((low, high), 9))
    for member_id in ("M1", "M2"):
        vals = view.mesh.point_data[MEMBER_ARRAY + member_id]
        assert np.nanmin(vals) < 0 < np.nanmax(vals), f"{member_id} shows both compression and tension"
    lut = view.arm_actor.GetMapper().GetLookupTable()
    pos_rgb, neg_rgb = np.array(lut.map_value(high)[:3]), np.array(lut.map_value(low)[:3])
    assert pos_rgb[0] > 0.8 and pos_rgb[2] < 0.3, "tension (+) is red"
    assert neg_rgb[2] > 0.8 and neg_rgb[0] < 0.3, "compression (-) is blue"
    window.heatmap_mode.setCurrentIndex(0)
    window.heatmap_checkbox.setChecked(False)


def test_hiding_peak_member_hides_peak_marker_without_losing_scale(window: MainWindow) -> None:
    put_pivot_on_the_arm(window)
    add_member(window)
    window.on_run()
    window.heatmap_checkbox.setChecked(True)
    view = window.viewport
    peak_member = view._heatmap_peak.member
    key = "arm" if peak_member == "M1" else f"member:{peak_member}"
    assert view._peak_marker.GetVisibility()

    window.tree.items[key].setCheckState(0, Qt.CheckState.Unchecked)
    assert not view._peak_marker.GetVisibility() and not view._peak_label.actor.GetVisibility()
    assert "(hidden)" in view._heatmap_info.text()

    window.tree.items[key].setCheckState(0, Qt.CheckState.Checked)
    assert view._peak_marker.GetVisibility()
    window.heatmap_checkbox.setChecked(False)


def test_assembly_with_two_different_geometries_renders_independent_heatmaps(window: MainWindow, tmp_path: Path) -> None:
    from visualisation.stress_heatmap import MEMBER_ARRAY

    put_pivot_on_the_arm(window)
    add_member(window)
    short_stl = tmp_path / "short_channel.stl"
    channel(0.0254, 0.014, 0.0016, 0.2).export(short_stl)
    short_arm = geometry.load_arm(short_stl, units="m")
    window.assembly.geometries["short"] = short_arm
    length, depth = window.arm["arm_length"], window.arm["depth"]
    window.assembly.update(window.assembly.member("M2"), geometry="short", position=(0, length, depth))
    window.assembly.update(window.assembly.joint("J1"), position=(0, length, depth / 2))
    window.payload_member.setCurrentText("M2")
    window.on_assembly_changed()
    window.on_run()
    window.heatmap_checkbox.setChecked(True)

    view, result = window.viewport, window.assembly_run.result
    m2_mesh = view.member_actors["M2"].mapper.dataset
    assert m2_mesh is not view.mesh and m2_mesh.n_points == len(short_arm["vertices"])
    assert np.isfinite(m2_mesh.point_data[MEMBER_ARRAY + "M2"]).all()
    assert np.nanmax(m2_mesh.point_data[MEMBER_ARRAY + "M2"]) == pytest.approx(
        result.member_stress("M2", window.angle) / 1e6, rel=0.05)
    assert tuple(np.round(view.arm_actor.GetMapper().GetScalarRange(), 9)) == tuple(
        np.round(view.member_actors["M2"].GetMapper().GetScalarRange(), 9))

    window.heatmap_checkbox.setChecked(False)
    assert not any(name.startswith(MEMBER_ARRAY) for name in m2_mesh.point_data.keys())
