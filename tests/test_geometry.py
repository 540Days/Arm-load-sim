"""The arm is measured from the model, and "down" is right for every pivot plane."""

from collections.abc import Callable

import numpy as np
import pytest
import trimesh

from conftest import ARM_STL, angle_bar, angle_bar_I, box, channel
from simulation import geometry
from simulation.engine import Inputs, analyse_pose
from simulation.geometry import DOWN, SWING_PLANES, Arm, arm_pose, arm_to_room, describe_arm, load_arm

MM = 1000


def test_real_arm_is_measured_from_its_coordinates(arm: Arm) -> None:
    section = arm["section"]
    assert arm["solid"]
    assert arm["arm_length"] * MM == pytest.approx(444.5, abs=0.01)
    assert (arm["width"] * MM, arm["depth"] * MM) == pytest.approx((25.4, 13.97), abs=0.01)
    assert section.wall * MM == pytest.approx(1.57, abs=0.005)
    assert arm["volume"] * MM**3 == pytest.approx(28069, rel=1e-3)
    assert arm["centre"] * MM == pytest.approx([0, 222.25, -2.49], abs=0.01)


def test_real_arm_weakest_and_average_slices(arm: Arm) -> None:
    """Holes counted. Figures from a separate hand-written slicer."""
    section = arm["section"]
    assert 1 / np.abs(section.stress_points[:, 0]).max() * MM**3 == pytest.approx(369.0, rel=0.005)
    assert 1 / np.abs(section.stress_points[:, 1]).max() * MM**3 == pytest.approx(101.7, rel=0.005)
    average = section.average()
    assert average.upright_I * MM**4 == pytest.approx(6017, rel=0.01)
    assert average.flat_I * MM**4 == pytest.approx(1218, rel=0.01)


def test_plain_box_matches_the_textbook(save_stl: Callable) -> None:
    b, h = 0.010, 0.030                           # Z and X sizes
    section = load_arm(save_stl(box(h, b, 0.4)), units="m")["section"]
    average = section.average()
    assert average.area == pytest.approx(b * h, rel=1e-6)
    assert average.upright_I == pytest.approx(b * h**3 / 12, rel=1e-6)
    assert average.flat_I == pytest.approx(h * b**3 / 12, rel=1e-6)
    assert np.abs(section.stress_points[:, 0]).max() == pytest.approx(6 / (b * h**2), rel=1e-6)


def test_plain_channel_matches_the_textbook(save_stl: Callable) -> None:
    web, flange, t = 0.0254, 0.01397, 0.00157
    section = load_arm(save_stl(channel(web, flange, t, 0.4)), units="m")["section"]
    inner = web - 2 * t
    assert section.wall == pytest.approx(t, rel=1e-4)
    average, estimate = section.average(), geometry.c_channel_properties(web, flange, t)
    assert average.upright_I == pytest.approx(flange * web**3 / 12 - (flange - t) * inner**3 / 12, rel=1e-6)
    assert estimate[0] == pytest.approx(average.area, rel=1e-6), "corners are counted twice"
    assert estimate[2] == pytest.approx(average.upright_I, rel=1e-6)
    assert estimate[1] == pytest.approx(average.flat_I, rel=1e-6)


@pytest.mark.parametrize("drawn_along", ["X", "Y", "Z"])
def test_length_is_the_longest_side_however_it_is_drawn(save_stl: Callable, drawn_along: str, arm: Arm) -> None:
    mesh = trimesh.load_mesh(ARM_STL)
    turn = {"X": np.roll(np.eye(3), -1, axis=0), "Z": np.roll(np.eye(3), 1, axis=0), "Y": np.eye(3)}[drawn_along]
    mesh.vertices = mesh.vertices @ turn.T
    assert "XYZ"[int(np.argmax(mesh.extents))] == drawn_along
    turned = load_arm(save_stl(mesh))
    assert turned["turned_from"] == (None if drawn_along == "Y" else drawn_along)
    assert turned["arm_length"] == pytest.approx(arm["arm_length"], rel=1e-5)
    assert sorted((turned["width"], turned["depth"])) == pytest.approx(sorted((arm["width"], arm["depth"])), rel=1e-4)
    assert turned["volume"] == pytest.approx(arm["volume"], rel=1e-4)
    assert turned["vertices"][:, 1].min() == pytest.approx(0, abs=1e-9)
    assert turned["solid"] and trimesh.Trimesh(turned["vertices"], turned["faces"]).volume > 0, "turned, not mirrored"


def test_millimetre_files_are_read_as_millimetres(save_stl: Callable, arm: Arm) -> None:
    mesh = trimesh.load_mesh(ARM_STL)
    mesh.apply_scale(1000)
    big = load_arm(save_stl(mesh))
    assert big["arm_length"] == pytest.approx(arm["arm_length"], rel=1e-5)
    assert big["units_used"] == "millimetres" and arm["units_used"] == "metres"


@pytest.mark.parametrize("scale, units", [(1 / 0.0254, "inches"), (100, "centimetres")])
def test_an_unusual_size_is_pointed_out(save_stl: Callable, arm: Arm, scale: float, units: str) -> None:
    mesh = trimesh.load_mesh(ARM_STL)
    mesh.apply_scale(scale)
    assert "unusual size" in " ".join(describe_arm(load_arm(save_stl(mesh)))), units
    assert "unusual size" not in " ".join(describe_arm(arm))


def test_an_arm_in_separate_pieces_is_refused(save_stl: Callable) -> None:
    parts = [box(0.02, 0.005, 0.1), box(0.02, 0.005, 0.1)]
    parts[1].apply_translation([0, 0.15, 0])
    with pytest.raises(ValueError, match="separate pieces"):
        load_arm(save_stl(trimesh.util.concatenate(parts)), units="m")


def test_inside_out_files_are_put_right(save_stl: Callable, arm: Arm) -> None:
    mesh = trimesh.load_mesh(ARM_STL)
    mesh.invert()
    flipped = load_arm(save_stl(mesh))
    assert flipped["solid"] and flipped["volume"] == pytest.approx(arm["volume"])
    stress = [analyse_pose(a, Inputs(), 20)["max_stress"] for a in (arm, flipped)]
    assert stress[1] == pytest.approx(stress[0], rel=1e-6)


@pytest.mark.parametrize("tall", ["X", "Z"])
def test_model_with_gaps_gets_a_labelled_estimate(save_stl: Callable, tall: str) -> None:
    whole = channel(0.0254, 0.01397, 0.00157, 0.4)
    turn = np.eye(3) if tall == "X" else [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    holed = trimesh.Trimesh(whole.vertices @ turn, whole.faces[:-1], process=False)
    arm = load_arm(save_stl(holed), units="m")
    assert not arm["solid"] and "isn't one clean solid" in describe_arm(arm)[1]
    _, lip, web, _ = geometry.c_channel_properties(0.0254, 0.01397, geometry.WALL_THICKNESS)
    average = arm["section"].average()
    along = {"X": average.upright_I, "Z": average.flat_I}
    assert along[tall] == pytest.approx(web, rel=1e-4), "the tall side must be the stiff one"
    assert along["Z" if tall == "X" else "X"] == pytest.approx(lip, rel=1e-4)
    # Swinging along its tall side, the metal at the edge is half the tall side from the middle.
    bending = 9.81 * 0.4 + arm["volume"] * 2680 * 9.81 * 0.2
    pose = analyse_pose(arm, Inputs(swing_plane="X-Y" if tall == "X" else "Y-Z"), 0)
    assert pose["max_stress"] == pytest.approx(bending * 0.0127 / web, rel=0.01)


@pytest.mark.parametrize("plane", SWING_PLANES)
@pytest.mark.parametrize("angle", [0, 17, 45, 90])
def test_down_is_straight_down_and_nothing_is_mirrored(plane: str, angle: int) -> None:
    turn = arm_to_room(plane, angle)
    assert turn @ turn.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(turn) == pytest.approx(1)
    assert turn @ geometry.gravity_in_arm(plane, angle) == pytest.approx(DOWN, abs=1e-12)
    pivot_axis = np.eye(3)["XYZ".index(geometry.PIVOT_AXIS[plane])]
    assert turn @ pivot_axis == pytest.approx([0, 0, 1], abs=1e-12), "the pivot line stays level"


@pytest.mark.parametrize("plane", SWING_PLANES)
def test_pivot_point_stays_put_when_the_arm_swings(plane: str) -> None:
    pivot = np.array([0.003, 0.05, -0.002])
    places = [arm_pose(plane, a, pivot) @ [*pivot, 1] for a in (0, 30, 90)]
    assert places[1] == pytest.approx(places[0]) and places[2] == pytest.approx(places[0])


def test_original_axes_are_kept() -> None:
    assert np.array_equal(SWING_PLANES["X-Y"], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def test_lopsided_bar_is_not_treated_as_symmetrical(save_stl: Callable) -> None:
    """An equal L-shaped bar is stiffest and softest along lines that lean 45 degrees."""
    average = load_arm(save_stl(angle_bar(0.0254, 0.0016, 0.4)), units="m")["section"].average()
    ixx, ixz = angle_bar_I(0.0254, 0.0016)
    assert abs(average.lean) == pytest.approx(45, abs=0.01)
    assert sorted([average.upright_I, average.flat_I]) == pytest.approx([ixx - abs(ixz), ixx + abs(ixz)], rel=1e-5)


def test_surface_picking_still_works(arm: Arm) -> None:
    hit = geometry.ray_intersect_arm(arm, [0.0095, 0.2, 1.0], [0, 0, -1])
    assert hit is not None and abs(hit[2]) <= arm["depth"] / 2 + 1e-9
    assert geometry.ray_intersect_arm(arm, [1.0, 0.2, 1.0], [0, 0, -1]) is None


# -------------------- Is a joint on the metal? --------------------

# STLs store float32, so places on the model are good to about 0.1 µm.
# A plain channel like the VEX arm once centred: web 25.4 mm along X with its back at Z = -7 mm,
# lips 14 mm deep, metal 1.6 mm thick, 300 mm long.
WEB, LIP, WALL, LONG = 0.0254, 0.014, 0.0016, 0.3
BACK = -LIP / 2


@pytest.fixture
def plain_channel(save_stl: Callable) -> Arm:
    return load_arm(save_stl(channel(WEB, LIP, WALL, LONG)), units="m")


def test_a_point_on_or_in_the_metal_touches(plain_channel: Arm) -> None:
    assert geometry.distance_to_arm(plain_channel, [0, 0.1, BACK]) == pytest.approx(0, abs=1e-9)
    assert geometry.distance_to_arm(plain_channel, [0, 0.1, BACK + WALL / 2]) == 0   # inside the web
    assert geometry.distance_to_arm(plain_channel, [WEB / 2 - WALL / 2, 0.2, 0]) == 0   # inside a lip


def test_the_open_side_of_the_channel_is_off_the_arm(plain_channel: Arm) -> None:
    """Inside the bounding box but not on the metal, like the middle of the end of the real arm."""
    for place in ([0, 0, 0], [0, LONG, 0], [0, 0.15, 0.003]):
        assert not geometry.touches_arm(plain_channel, place), place
    assert geometry.distance_to_arm(plain_channel, [0, 0.15, 0]) == pytest.approx(-BACK - WALL, abs=1e-9)


def test_contact_tolerance(plain_channel: Arm) -> None:
    gap = geometry.CONTACT_TOLERANCE
    assert gap == pytest.approx(0.001)
    behind = lambda d: [0, 0.1, BACK - d]   # noqa: E731
    assert geometry.distance_to_arm(plain_channel, behind(0.0007)) == pytest.approx(0.0007, abs=1e-9)
    assert geometry.touches_arm(plain_channel, behind(gap * 0.99))
    assert not geometry.touches_arm(plain_channel, behind(gap * 1.01))
    assert geometry.touches_arm(plain_channel, behind(0.003), tolerance=0.0031)
    assert not geometry.touches_arm(plain_channel, behind(0.003), tolerance=0.0029)


def test_a_point_off_the_end_measures_to_the_end(plain_channel: Arm) -> None:
    assert geometry.distance_to_arm(plain_channel, [0, LONG + 0.002, BACK + WALL / 2]) == pytest.approx(0.002, abs=1e-7)
    assert geometry.closest_on_arm(plain_channel, [0, LONG + 0.002, BACK + WALL / 2]) == pytest.approx(
        [0, LONG, BACK + WALL / 2], abs=1e-7)


def test_a_model_that_is_not_one_solid_still_measures_to_its_surface(save_stl: Callable) -> None:
    mesh = box(0.02, 0.01, 0.2)
    mesh.faces = mesh.faces[:-1]   # one face missing, so it isn't a solid
    open_box = load_arm(save_stl(mesh), units="m")
    assert not open_box["solid"]
    assert geometry.touches_arm(open_box, [0.01, 0.1, 0])
    assert not geometry.touches_arm(open_box, [0.03, 0.1, 0])


def test_the_real_arm_end_middle_is_off_the_metal(arm: Arm) -> None:
    """Where the payload used to start: the middle of the tip is in the open side of the channel."""
    assert geometry.distance_to_arm(arm, [0, arm["arm_length"], 0]) * MM == pytest.approx(5.41, abs=0.01)
    on_metal = geometry.closest_on_arm(arm, [0, arm["arm_length"], 0])
    assert geometry.touches_arm(arm, on_metal)
