"""Assemblies: the model, the checks before a run, and the multi-member solver against hand sums."""

from collections.abc import Callable

import numpy as np
import pytest
from Pynite import FEModel3D

from conftest import box
from simulation import materials
from simulation.assembly import (
    FIXED,
    GROUND,
    REVOLUTE,
    Assembly,
    downstream_of,
    joint_in_loop,
    posed,
    single_member,
)
from simulation.assembly_solver import AssemblyError, _roll, solve_assembly
from simulation.engine import Inputs, analyse_pose, motor_torque, solve_beam
from simulation.geometry import Arm, closest_on_arm, gravity_in_arm, load_arm
from simulation.materials import DEFAULT_MATERIAL, MATERIALS
from simulation.validation import errors, validate

G = 9.81
WIDTH, DEPTH = 0.02, 0.01       # m: the box bar's side along X, which bends at level, and along Z
METAL = MATERIALS[DEFAULT_MATERIAL]


@pytest.fixture
def bar(save_stl: Callable) -> Callable[[float], Arm]:
    def make(length: float) -> Arm:
        return load_arm(save_stl(box(WIDTH, DEPTH, length), f"bar{length}.stl"), units="m")
    return make


def cantilever_by_hand(length: float, mass: float) -> tuple[float, float]:
    """Root stress (Pa) and tip sag (m) of a level box bar held at one end, with its own weight and a tip mass."""
    inertia = DEPTH * WIDTH**3 / 12
    per_metre = METAL["density"] * WIDTH * DEPTH * G
    tip = mass * G
    stress = (tip * length + per_metre * length**2 / 2) * (WIDTH / 2) / inertia
    sag = (tip * length**3 / 3 + per_metre * length**4 / 8) / (METAL["E"] * inertia)
    return stress, sag


def two_bars(bar: Callable[[float], Arm], kind: str, held: bool, mass: float = 0.5) -> Assembly:
    """Two 0.2 m bars end to end, joined at the middle, held at one end, carrying a mass at the other."""
    assembly = single_member(bar(0.2), "bar", (0, 0, 0), (0, 0.4, 0), mass)
    assembly.loads[0] = assembly.update(assembly.loads[0], member="M2", position=(0, 0.2, 0))   # M2's far end
    assembly.add_member("bar", position=(0, 0.2, 0))
    assembly.add_joint(kind, "M1", "M2", (0, 0.2, 0), held=held)
    return assembly


# -------------------- Test 1: one member, against the textbook --------------------

@pytest.mark.parametrize("mass", [0.0, 0.5, 2.0])
def test_single_cantilever_matches_hand_sums(bar: Callable, mass: float) -> None:
    length = 0.4
    arm = bar(length)
    stress, sag = cantilever_by_hand(length, mass)
    inputs = Inputs(load_mass=mass, pivot_position=(0, 0, 0), payload_position=(0, length, 0))
    old = analyse_pose(arm, inputs, 0, solve_beam(arm, inputs))
    result = solve_assembly(single_member(arm, "bar", (0, 0, 0), (0, length, 0), mass))
    for got_stress, got_sag in ((old["max_stress"], old["tip_deflection"]),
                                (result.member_stress("M1", 0), result.deflection("L1", 0))):
        assert got_stress == pytest.approx(stress, rel=0.01)
        assert got_sag == pytest.approx(sag, rel=0.01)


@pytest.mark.parametrize("plane", ["X-Y", "Y-Z", "X-Z"])
def test_one_member_assembly_matches_the_single_member_engine(arm: Arm, plane: str) -> None:
    """The arm the app has always solved gives the same answers, solved as an assembly of one."""
    pivot, payload = closest_on_arm(arm, [0, 0, 0]), closest_on_arm(arm, [0, arm["arm_length"], 0])
    inputs = Inputs(load_mass=0.25, pivot_position=pivot, payload_position=payload, swing_plane=plane)
    beam = solve_beam(arm, inputs)
    result = solve_assembly(single_member(arm, "arm", pivot, payload, 0.25, swing_plane=plane))
    for angle in (0, 30, 64, 90):
        pose = analyse_pose(arm, inputs, angle, beam)
        # solve_beam reads stress half a slice nearer the pivot, so it is a hair higher.
        assert result.member_stress("M1", angle) == pytest.approx(pose["max_stress"], rel=0.005, abs=1e3)
        assert abs(result.joint_torque("J0", angle)) == pytest.approx(
            abs(motor_torque(arm, inputs, angle)), rel=1e-4, abs=1e-5)
        force, moment = result.imbalance(angle)
        assert force < 1e-4 and moment < 1e-4


# -------------------- Test 2: two members, connected --------------------

@pytest.mark.parametrize("kind, held", [(FIXED, False), (REVOLUTE, True)])
def test_two_bars_joined_act_as_one_long_bar(bar: Callable, kind: str, held: bool) -> None:
    mass = 0.5
    result = solve_assembly(two_bars(bar, kind, held, mass))
    stress, sag = cantilever_by_hand(0.4, mass)
    assert result.member_stress("M1", 0) == pytest.approx(stress, rel=0.01)
    assert result.deflection("L1", 0) == pytest.approx(sag, rel=0.01)
    force, moment = result.imbalance(0)
    assert force < 1e-5 and moment < 1e-5


def test_the_joint_passes_on_the_weight_beyond_it(bar: Callable) -> None:
    """At the joint, the outer bar's weight and the payload come through as shear and bending."""
    mass = 0.5
    result = solve_assembly(two_bars(bar, REVOLUTE, held=True, mass=mass))
    outer = METAL["density"] * WIDTH * DEPTH * 0.2 * G
    shear = mass * G + outer
    bending = mass * G * 0.2 + outer * 0.1
    for angle in (0, 35, 90):
        load = result.joint_load("J1", angle)
        down = gravity_in_arm("X-Y", angle)
        assert -load[:3] @ down == pytest.approx(shear, rel=1e-5), "the joint holds the outer part up"
        assert abs(result.joint_torque("J1", angle)) == pytest.approx(bending * np.cos(np.radians(angle)), rel=1e-4,
                                                                        abs=1e-6)
    # The outer bar's own stress is what a 0.2 m cantilever with that payload has.
    assert result.member_stress("M2", 0) == pytest.approx(cantilever_by_hand(0.2, mass)[0], rel=0.01)


def test_a_free_hinge_carries_no_torque_about_its_axis(bar: Callable) -> None:
    """Two hinges side by side at the same joint lock each other only if their axes differ."""
    assembly = two_bars(bar, REVOLUTE, held=False)
    # A second, sideways hinge between the same bars holds the first one still.
    assembly.add_joint(REVOLUTE, "M1", "M2", (0, 0.19, 0), axis=(1, 0, 0), held=True)
    result = solve_assembly(assembly)
    for angle in (0, 50):
        assert abs(result.joint_torque("J1", angle)) < 1e-6 * np.abs(result.joint_load("J2", angle)[3:]).max()


def test_a_free_hinge_with_nothing_else_holding_it_is_refused(bar: Callable) -> None:
    assembly = two_bars(bar, REVOLUTE, held=False)
    problems = errors(validate(assembly))
    assert [issue.subject for issue in problems] == ["J1"] and "Unstable" in problems[0].message
    with pytest.raises(AssemblyError, match="Unstable"):
        solve_assembly(assembly)


def test_a_loop_of_hinges_on_one_line_is_found_unstable(bar: Callable) -> None:
    """Two free hinges on the same line let the outer bar spin, though each joins it twice. Only the
    stiffness matrix shows this. On two different lines they lock it."""
    for axis_through_both, stable in ((True, False), (False, True)):
        assembly = single_member(bar(0.3), "bar", (0, 0, 0), (0, 0.2, 0), 0.2)
        assembly.loads[0] = assembly.update(assembly.loads[0], member="M2")
        assembly.add_member("bar", position=(0.03, 0.05, 0))
        axis = (0, 1, 0) if axis_through_both else (0, 0, 1)
        assembly.add_joint(REVOLUTE, "M1", "M2", (0.015, 0.1, 0), axis=axis)
        assembly.add_joint(REVOLUTE, "M1", "M2", (0.015, 0.2, 0), axis=axis)
        assert not errors(validate(assembly)), "the checks before solving can't see it"
        if stable:
            result = solve_assembly(assembly)
            assert result.imbalance(0)[0] < 1e-5
        else:
            with pytest.raises(AssemblyError, match="Unstable.*M2"):
                solve_assembly(assembly)


def test_members_lying_along_one_line_are_not_silently_joined(bar: Callable) -> None:
    assembly = two_bars(bar, FIXED, held=False)
    assembly.members[1] = assembly.update(assembly.members[1], position=(0, 0.1, 0))   # overlaps M1 by 0.1 m
    with pytest.raises(AssemblyError, match="lies exactly along"):
        solve_assembly(assembly)


# -------------------- Test 3: a three-member robot arm --------------------

def robot_arm(arm: Arm, elbow_held: bool = True) -> Assembly:
    """Three instances of the real arm: shoulder, elbow and wrist, side by side like VEX channel."""
    length = arm["arm_length"]
    assembly = single_member(arm, "arm", closest_on_arm(arm, [0, 0.01, 0]), (0, 0, 0), 0.3)
    assembly.add_member("arm", position=(0.0, length - 0.02, 0.014), rotation=(0, 0, -40))
    upper = assembly.member("M2")
    assembly.add_member("arm", position=upper.to_assembly([0, length - 0.02, 0.014]), rotation=(0, 0, -100))
    assembly.add_joint(REVOLUTE, "M1", "M2", (0, length - 0.01, 0.007), held=elbow_held, name="Elbow")
    assembly.add_joint(REVOLUTE, "M2", "M3", upper.to_assembly([0, length - 0.01, 0.007]), held=True, name="Wrist")
    assembly.loads[0] = assembly.update(assembly.loads[0], member="M3", position=closest_on_arm(arm, [0, length, 0]))
    return assembly


def test_three_members_share_one_mesh(arm: Arm) -> None:
    assembly = robot_arm(arm)
    assert len(assembly.members) == 3 and len(assembly.geometries) == 1
    assert all(assembly.geometry_of(m) is arm for m in assembly.members)
    places = {tuple(np.round(m.matrix()[:3].ravel(), 9)) for m in assembly.members}
    assert len(places) == 3, "each instance has its own placement"


def test_three_member_arm_is_in_balance_and_each_motor_holds_what_is_beyond_it(arm: Arm) -> None:
    assembly = robot_arm(arm)
    assert not errors(validate(assembly))
    result = solve_assembly(assembly)
    own = arm["volume"] * METAL["density"] * G
    weights = {m.id: (own, m.to_assembly(arm["centre"])) for m in assembly.members}
    payload = assembly.loads[0]
    beyond = {"J0": ["M1", "M2", "M3"], "J1": ["M2", "M3"], "J2": ["M3"]}
    for angle in (0, 45, 90):
        down = gravity_in_arm(assembly.swing_plane, angle)
        force, moment = result.imbalance(angle)
        weight = 3 * own + payload.mass * G
        assert force < 1e-5 * weight and moment < 1e-5 * weight * 1.0, "within a millionth or so, at a reach of 1 m"
        for joint_id, members in beyond.items():
            joint = assembly.joint(joint_id)
            place, axis = np.asarray(joint.position), joint.unit_axis()
            carried = assembly.member(payload.member).to_assembly(payload.position)
            items = [weights[m] for m in members] + [(payload.mass * G, carried)]
            by_hand = sum(np.cross(where - place, weight * down) @ axis for weight, where in items)
            assert result.joint_torque(joint_id, angle) == pytest.approx(-by_hand, rel=1e-4, abs=1e-5), joint_id
        for member in assembly.members:
            assert 0 < result.member_stress(member.id, angle) < METAL["yield"]


def test_a_free_elbow_makes_the_arm_fold(arm: Arm) -> None:
    problems = errors(validate(robot_arm(arm, elbow_held=False)))
    assert [issue.subject for issue in problems] == ["J1"]


def test_each_member_has_its_own_material(arm: Arm) -> None:
    assembly = robot_arm(arm)
    before = solve_assembly(assembly)
    assembly.members[2] = assembly.update(assembly.members[2], material="Mild Steel")
    after = solve_assembly(assembly)
    assert abs(after.joint_torque("J2", 0)) > abs(before.joint_torque("J2", 0)), "steel is heavier"
    assert after.member_stress("M3", 0) > before.member_stress("M3", 0)


# -------------------- Checks before a run --------------------

def test_checks_find_each_kind_of_problem(bar: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    def problems(assembly: Assembly) -> list[str]:
        return [issue.message for issue in errors(validate(assembly))]

    assembly = two_bars(bar, FIXED, held=False)
    assert problems(assembly) == []

    assembly.add_member("bar", position=(0.1, 0, 0))
    assert any("M3 is disconnected" in p for p in problems(assembly))
    assembly.remove_member("M3")

    assembly.joints.append(assembly.joints[1].__class__("J5", FIXED, "M1", "M9", (0, 0.2, 0)))
    assert any("J5 is undefined" in p and "M9" in p for p in problems(assembly))
    assembly.remove_joint("J5")

    no_ground = two_bars(bar, FIXED, held=False)
    no_ground.remove_joint("J0")
    assert any("Missing boundary condition" in p for p in problems(no_ground))

    two_grounds = two_bars(bar, FIXED, held=False)
    two_grounds.add_joint(FIXED, GROUND, "M2", (0, 0.4, 0))
    assert any("More than one joint holds" in p for p in problems(two_grounds))

    heavy = two_bars(bar, FIXED, held=False, mass=-1)
    assert any("needs a mass of zero or more" in p for p in problems(heavy))

    monkeypatch.setitem(materials.MATERIALS, DEFAULT_MATERIAL, {**METAL, "E": 0, "nu": 0.7})
    bad = problems(two_bars(bar, FIXED, held=False))
    assert any("Young's modulus must be a number above zero" in p for p in bad)
    assert any("Poisson's ratio" in p for p in bad)


def test_a_joint_off_the_metal_is_a_warning_not_an_error(bar: Callable) -> None:
    assembly = two_bars(bar, FIXED, held=False)
    assembly.joints[1] = assembly.update(assembly.joints[1], position=(0.03, 0.2, 0))
    issues = validate(assembly)
    assert not errors(issues)
    assert any(i.subject == "J1" and "stiff, weightless link" in i.message for i in issues)
    assert solve_assembly(assembly).warnings


def test_removing_a_member_takes_its_joints_and_loads(bar: Callable) -> None:
    assembly = two_bars(bar, FIXED, held=False)
    assembly.remove_member("M2")
    assert [j.id for j in assembly.joints] == ["J0"] and assembly.loads == []


def test_pynite_turns_members_the_way_the_solver_expects() -> None:
    """The solver aims each beam's local y axis itself, so it must agree with PyNite on where it starts."""
    rng = np.random.default_rng(3)
    directions = [*np.eye(3), -np.eye(3)[1], *rng.normal(size=(8, 3))]
    for along in directions:
        along = along / np.linalg.norm(along)
        wanted = np.cross(along, rng.normal(size=3))
        wanted /= np.linalg.norm(wanted)
        model = FEModel3D()
        model.add_node("a", 0, 0, 0)
        model.add_node("b", *along)
        model.add_material("m", 1, 1, 0.3, 1, 1)
        model.add_section("s", 1, 1, 1, 1)
        model.add_member("e", "a", "b", "m", "s", rotation=_roll(along, wanted))
        assert np.asarray(model.members["e"].T())[1, :3] == pytest.approx(wanted, abs=1e-9)


# -------------------- Held joint angles: configuration, not freedom --------------------

def test_posing_turns_only_what_lies_beyond_the_joint(arm: Arm) -> None:
    assembly = robot_arm(arm)
    turned = posed(assembly, {"J1": 30})
    assert turned.member("M1") == assembly.member("M1"), "the side towards the ground stays put"
    elbow = assembly.joint("J1")
    for member_id in ("M2", "M3"):
        # Each point beyond the elbow turns 30° about the elbow's axis.
        local = np.array([0.003, 0.2, 0.004])
        before = assembly.member(member_id).to_assembly(local) - elbow.position
        after = turned.member(member_id).to_assembly(local) - elbow.position
        axis = elbow.unit_axis()
        assert after @ axis == pytest.approx(before @ axis)
        flat_before, flat_after = before - (before @ axis) * axis, after - (after @ axis) * axis
        angle = np.degrees(np.arctan2(np.cross(flat_before, flat_after) @ axis, flat_before @ flat_after))
        assert angle == pytest.approx(30)
    assert turned.joint("J2").position != pytest.approx(assembly.joint("J2").position), "the wrist goes with it"
    assert turned.load("L1") == assembly.load("L1"), "the payload stays put on its member, which moves"
    assert assembly.joint("J1").angle == 0, "a preview never changes the saved model"


def test_a_held_joint_at_an_angle_solves_like_the_same_shape_built_that_way(arm: Arm) -> None:
    """The angle only places members. Saved at 25°, the elbow is as locked as one built at 25°."""
    angled = robot_arm(arm)
    angled.joints[1] = angled.update(angled.joint("J1"), angle=25)
    built = posed(angled)
    for joint in built.joints:
        built.update(joint, angle=0)
    first, second = solve_assembly(angled), solve_assembly(built)
    for angle in (0, 40, 90):
        for joint_id in ("J0", "J1", "J2"):
            assert first.joint_torque(joint_id, angle) == pytest.approx(second.joint_torque(joint_id, angle), rel=1e-9)
        for member_id in ("M1", "M2", "M3"):
            assert first.member_stress(member_id, angle) == pytest.approx(second.member_stress(member_id, angle),
                                                                          rel=1e-9)


@pytest.mark.parametrize("elbow", [-60, 35, 90])
def test_turning_a_held_elbow_changes_what_each_motor_holds(arm: Arm, elbow: float) -> None:
    assembly = robot_arm(arm)
    assembly.joints[1] = assembly.update(assembly.joint("J1"), angle=elbow)
    result = solve_assembly(assembly)
    shape = result.assembly   # posed: where everything is during the run
    own = arm["volume"] * METAL["density"] * G
    payload = shape.load("L1")
    carried = shape.member(payload.member).to_assembly(payload.position)
    down = gravity_in_arm(shape.swing_plane, 0)
    for joint_id, members in {"J1": ["M2", "M3"], "J2": ["M3"]}.items():
        joint = shape.joint(joint_id)
        items = [(own, shape.member(m).to_assembly(arm["centre"])) for m in members] + [(payload.mass * G, carried)]
        by_hand = sum(np.cross(where - np.asarray(joint.position), weight * down) @ joint.unit_axis()
                      for weight, where in items)
        assert result.joint_torque(joint_id, 0) == pytest.approx(-by_hand, rel=1e-4, abs=1e-5)
    assert not errors(validate(assembly)), "still held: turning it to an angle adds no freedom"
    assert abs(result.joint_torque("J1", 0)) > 0.01, "the held elbow resists turning, and says how hard"


def test_previewing_never_mutates_assembly_or_accumulates_transforms(arm: Arm) -> None:
    assembly = robot_arm(arm)
    before_sig = assembly.signature()
    direct = posed(assembly, {"J1": 35.0})
    for angle in (10.0, -45.0, 120.0, -170.0, 0.0, 35.0):
        latest = posed(assembly, {"J1": angle})
    assert assembly.signature() == before_sig, "previewing never mutates the structural assembly"
    assert assembly.joint("J1").angle == 0.0
    for member_id in ("M1", "M2", "M3"):
        assert latest.member(member_id).matrix() == pytest.approx(direct.member(member_id).matrix(), abs=1e-12)


def test_free_revolute_joint_can_be_posed_and_stays_free_during_simulation(bar: Callable) -> None:
    assembly = two_bars(bar, REVOLUTE, held=False, mass=0.5)
    previewed = posed(assembly, {"J1": 30.0})
    assert previewed.member("M1") == assembly.member("M1")
    assert previewed.member("M2").matrix() != pytest.approx(assembly.member("M2").matrix())
    assert assembly.joint("J1").angle == 0.0, "preview does not modify the saved angle"

    # Saving the angle poses M2 at 30°, while J1 remains free (so unbraced, the solver still refuses it).
    assembly.update(assembly.joint("J1"), angle=30.0)
    assert assembly.joint("J1").turns and posed(assembly).member("M2") == previewed.member("M2")
    with pytest.raises(AssemblyError, match="Unstable"):
        solve_assembly(assembly)

    # Restrained by a perpendicular held hinge on the posed pair, it solves in the 30° pose with zero torque on J1.
    posed_m2 = posed(assembly).member("M2")
    assembly.add_joint(REVOLUTE, "M1", "M2", posed_m2.to_assembly([0, 0.01, 0]), axis=(1, 0, 0), held=True)
    result = solve_assembly(assembly)
    assert result.assembly.member("M2").matrix() == pytest.approx(posed_m2.matrix(), abs=1e-9)
    assert abs(result.joint_torque("J1", 0)) < 1e-6 * np.abs(result.joint_load("J2", 0)[3:]).max()


def test_downstream_of_joint_in_loop_and_disconnected_subassembly(arm: Arm) -> None:
    chain = robot_arm(arm)
    assert downstream_of(chain, "J0") == set(), "shoulder sweep is separate from internal joint articulation"
    assert downstream_of(chain, "J1") == {"M2", "M3"}
    assert downstream_of(chain, "J2") == {"M3"}
    assert not joint_in_loop(chain, "J1") and not joint_in_loop(chain, "J2")

    # Shoulder joint J0 is never rotated by posed().
    assert posed(chain, {"J0": 45.0}).member("M1") == chain.member("M1")

    # Closed loop detection.
    loop = robot_arm(arm)
    loop.add_joint(FIXED, "M1", "M3", (0, 0.05, 0.02))
    assert joint_in_loop(loop, "J1") and joint_in_loop(loop, "J2") and joint_in_loop(loop, "J3")

    # Branching: turning one branch leaves the sibling branch stationary.
    branched = single_member(arm, "arm", (0, 0, 0), (0, arm["arm_length"], 0), 0.2)
    branched.add_member("arm", position=(0, 0.2, 0.014))
    branched.add_member("arm", position=(0, 0.2, -0.014))
    branched.add_joint(REVOLUTE, "M1", "M2", (0, 0.2, 0.007), held=True)
    branched.add_joint(REVOLUTE, "M1", "M3", (0, 0.2, -0.007), held=True)
    assert downstream_of(branched, "J1") == {"M2"} and downstream_of(branched, "J2") == {"M3"}
    turned = posed(branched, {"J1": 40.0})
    assert turned.member("M3") == branched.member("M3") and turned.member("M2") != branched.member("M2")

    # Disconnected subassembly still articulates around its internal joint.
    m4 = branched.add_member("arm", position=(0.2, 0, 0))
    m5 = branched.add_member("arm", position=(0.2, arm["arm_length"], 0.014))
    disc = branched.add_joint(REVOLUTE, m4.id, m5.id, (0.2, arm["arm_length"], 0.007), held=False)
    assert downstream_of(branched, disc.id) == {m5.id}
    disc_posed = posed(branched, {disc.id: 25.0})
    assert disc_posed.member(m4.id) == m4 and disc_posed.member(m5.id) != m5


@pytest.mark.parametrize("angle", [-90.0, 90.0])
def test_posing_at_90_degree_y_rotation_emits_no_gimbal_lock_warning(arm: Arm, angle: float) -> None:
    import warnings
    from scipy.spatial.transform import Rotation

    assembly = single_member(arm, "arm", (0, 0, 0), (0, arm["arm_length"], 0), 0.2)
    assembly.add_member("arm", position=(0, arm["arm_length"], 0))
    assembly.add_joint(REVOLUTE, "M1", "M2", (0, arm["arm_length"], 0), axis=(0, 1, 0), held=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        turned = posed(assembly, {"J1": angle})
    assert not caught
    expected = Rotation.from_rotvec(np.array([0.0, 1.0, 0.0]) * np.radians(angle)).as_matrix()
    assert turned.member("M2").turn == pytest.approx(expected, abs=1e-12)
