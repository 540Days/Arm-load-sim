"""Solve a whole assembly with PyNite: every member a beam, every joint a real connection.

How the model is built:

- Each member is a chain of beam pieces along the line through its centre of mass, the same way
  solve_beam builds the single arm: each piece has the stiffness of the slices of metal it covers,
  and the member's own weight is spread so its total and its balance point are exact.
- A joint sits at its own position. Where that is off a member's beam line, a stiff, weightless
  link joins it to the nearest point of the line, as solve_beam does for a pivot or payload off the metal.
- The two sides of a joint meet through a short stiff link that lies along the joint's axis.
  For a fixed joint, or a revolute joint held by its motor, the link carries everything. For a
  free revolute joint the link's twist is released at one end, so the joint carries forces and
  bending but no torque about its axis: the two sides can turn against each other about that
  line, and about nothing else. Any two points on the axis give the same hinge line, which is why the
  link can lie along it.
- The ground side of a joint is a point held still in every direction.

As in solve_beam, the assembly is solved twice, level and upright, and every angle in between
is an exact mix of the two, because the whole assembly swings rigidly about the shoulder.

What this is not: the joints are ideal (no play, no friction, no bolt slip), the members are beams
(no local buckling of the thin metal, no stress concentrations at holes beyond what the slices
measure), and twisting stress is left out as in the single-member model.
"""

import math
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

try:
    from Pynite import Analysis, FEModel3D
    from Pynite.PhysMember import PhysMember
except ImportError:
    FEModel3D = None

from simulation.assembly import GROUND, Assembly, Joint, Member, posed
from simulation.engine import GRAVITY, PIECES, SOLVED_AT
from simulation.geometry import gravity_in_arm
from simulation.materials import MATERIALS
from simulation.validation import Issue, errors, validate

ON_LINE = 1e-6        # metres. A joint or load this close to a beam line sits on it, with no link
# How many times stiffer than the stiffest member a link is. Stiffer links are more nearly rigid, but
# the sums lose precision: at 100 the balance of a three-member arm is off by 0.1 %, at 1000 by 30 %.
# At 10 the payload's sag is within 0.01 % of the value with 100.
LINK_STIFFER = 10.0
BALANCE = 1e-4        # the most the solved weights and reactions may fail to balance, as a share of the weight
DIRECTIONS = ("FX", "FY", "FZ", "MX", "MY", "MZ")


class AssemblyError(ValueError):
    """The assembly can't be solved. The issues say why, in words for the window."""

    def __init__(self, issues: list[Issue]) -> None:
        self.issues = issues
        super().__init__(" ".join(issue.message for issue in issues))


@dataclass(frozen=True)
class MemberResult:
    """What one member carries, level and upright, at each slice of its metal."""

    id: str
    bending: np.ndarray     # (2, slices, 3): N.m along X, N.m along Z, and pull in N, like Beam.bending
    nodes: list[str]        # its beam points in the PyNite model, from its origin to its far end


@dataclass(frozen=True)
class AssemblyResult:
    assembly: Assembly
    model: object                      # the solved FEModel3D, for anyone who wants more
    members: dict[str, MemberResult]
    joint_loads: dict[str, np.ndarray]   # (2, 6): force and moment side A puts on side B, assembly axes
    load_moved: dict[str, np.ndarray]    # (2, 3): m, how far each load moves, assembly axes
    applied: np.ndarray                  # (2, 6): total weight and its moment about the origin
    reactions: np.ndarray                # (2, 6): what the ground gives, the same way
    warnings: list[Issue] = field(default_factory=list)

    # -------------------- Any angle, as a mix of level and upright --------------------

    @staticmethod
    def mix(angle_deg: float) -> np.ndarray:
        angle = math.radians(angle_deg)
        return np.array([math.cos(angle), math.sin(angle)])

    def member_stress(self, member_id: str, angle_deg: float) -> float:
        """The highest stress in a member at this arm angle, in Pa. Checked at every slice, as in analyse_pose."""
        member = self.assembly.member(member_id)
        section = self.assembly.geometry_of(member)["section"]
        along_x, along_z, pull = np.tensordot(
            self.mix(angle_deg), self.members[member_id].bending, axes=1)[section.point_slice].T
        points = section.stress_points
        return float((np.abs(points[:, 0] * along_x + points[:, 1] * along_z) + points[:, 2] * np.abs(pull)).max())

    def safety_factor(self, member_id: str, angle_deg: float) -> float:
        stress = self.member_stress(member_id, angle_deg)
        return MATERIALS[self.assembly.member(member_id).material]["yield"] / stress if stress > 1 else math.inf

    def joint_load(self, joint_id: str, angle_deg: float) -> np.ndarray:
        return self.mix(angle_deg) @ self.joint_loads[joint_id]

    def joint_torque(self, joint_id: str, angle_deg: float) -> float:
        """Torque about the joint's own axis, in N.m. For a held joint, what its motor must give."""
        return float(self.joint_load(joint_id, angle_deg)[3:] @ self.assembly.joint(joint_id).unit_axis())

    def load_place(self, load_id: str) -> np.ndarray:
        """Where a load is, in assembly axes, with the joints at their saved angles."""
        load = self.assembly.load(load_id)
        return self.assembly.member(load.member).to_assembly(load.position)

    def deflection(self, load_id: str, angle_deg: float) -> float:
        """How far a load sinks along gravity at this angle, in metres."""
        down = gravity_in_arm(self.assembly.swing_plane, angle_deg)
        return float(abs(self.mix(angle_deg) @ self.load_moved[load_id] @ down))

    def imbalance(self, angle_deg: float) -> tuple[float, float]:
        """What is left over when the ground's reactions are added to the weights: force in N, moment in N.m.

        Zero means the solved assembly is in equilibrium as a whole.
        """
        left = self.mix(angle_deg) @ (self.applied + self.reactions)
        return float(np.linalg.norm(left[:3])), float(np.linalg.norm(left[3:]))


# -------------------- Building the model --------------------

def _pynite_y(x: np.ndarray) -> np.ndarray:
    """The local y axis PyNite gives a member along x before any rotation (Member3D.T in PyNite 3.3)."""
    if math.isclose(x[0], 0, abs_tol=1e-9) and math.isclose(x[2], 0, abs_tol=1e-9):
        return np.array([-1.0, 0, 0]) if x[1] > 0 else np.array([1.0, 0, 0])
    if math.isclose(x[1], 0, abs_tol=1e-9):
        return np.array([0.0, 1, 0])
    level = np.array([x[0], 0, x[2]])
    z = np.cross(level, x) if x[1] > 0 else np.cross(x, level)
    z /= np.linalg.norm(z)
    return np.cross(z, x)


def _roll(x: np.ndarray, y: np.ndarray) -> float:
    """Degrees PyNite must turn a member about x so its local y axis points along y."""
    start = _pynite_y(x)
    return math.degrees(math.atan2(np.cross(start, y) @ x, start @ y))


def _stations(marks: list[float], length: float) -> np.ndarray:
    """Points along a member: every mark, with the gaps between them divided evenly, as in solve_beam."""
    kept = []
    for mark in sorted(np.clip(marks, 0, length)):
        if all(abs(mark - k) > length / 200 for k in kept):   # PyNite can't solve very short pieces
            kept.append(float(mark))
    return np.unique(np.concatenate([
        np.linspace(a, b, math.ceil(PIECES * (b - a) / length) + 1) for a, b in pairwise(kept)
    ]))


class _Builder:
    def __init__(self, assembly: Assembly, link_stiffer: float = LINK_STIFFER) -> None:
        self.assembly = assembly
        self.model = FEModel3D()
        self.places: dict[str, np.ndarray] = {}
        self.stations: dict[str, np.ndarray] = {}
        self.grounded: list[str] = []
        self.weights: list[tuple[float, np.ndarray]] = []   # each member's own weight, N, and where it acts
        self.links = 0

        members = assembly.members
        sections = [assembly.geometry_of(m)["section"].average() for m in members]
        for name in {m.material for m in members}:
            metal = MATERIALS[name]
            self.model.add_material(name, metal["E"], metal["G"], metal["nu"], metal["density"], metal["yield"])
        stiffest = max(members, key=lambda m: MATERIALS[m.material]["E"])
        metal = MATERIALS[stiffest.material]
        self.model.add_material("link", link_stiffer * metal["E"], link_stiffer * metal["G"], metal["nu"], 0, 1e30)
        bend = max(max(s.flat_I, s.upright_I, s.torsion) for s in sections)
        self.model.add_section("link", link_stiffer * max(s.area for s in sections), *(3 * [link_stiffer * bend]))
        # Short, so it is stiff, but long enough for PyNite: a hundredth of the shortest member.
        self.hinge_length = min(assembly.geometry_of(m)["arm_length"] for m in members) / 100

    def node(self, name: str, place: np.ndarray) -> str:
        self.model.add_node(name, *(float(v) for v in place))
        self.places[name] = np.asarray(place, dtype=float)
        return name

    def link(self, start: str, end: str, free_twist: bool = False) -> str:
        """A stiff, weightless bar between two nodes. With free_twist it doesn't carry torque about its own length."""
        self.links += 1
        name = f"link{self.links}"
        self.model.add_member(name, start, end, "link", "link")
        if free_twist:
            self.model.def_releases(name, Rxi=True)
        return name

    # Members

    def add_member(self, member: Member) -> MemberResult:
        arm = self.assembly.geometry_of(member)
        length, centre, section = arm["arm_length"], arm["centre"], arm["section"]
        marks = [0.0, length]
        for joint in self.assembly.joints_on(member.id):
            marks.append(member.to_member(joint.position)[1])
        for load in self.assembly.loads_on(member.id):
            marks.append(load.position[1])
        stations = _stations(marks, length)
        self.stations[member.id] = stations

        nodes = [self.node(f"{member.id}.{i}", member.to_assembly([centre[0], y, centre[2]]))
                 for i, y in enumerate(stations)]
        turn = member.turn
        along, local_y = turn[:, 1], -turn[:, 0]   # as in solve_beam: beam y points against the arm's X
        roll = _roll(along, local_y)
        metal = member.material
        own = arm["volume"] * MATERIALS[metal]["density"] * GRAVITY

        # The member's own weight, spread so its total and balance point are exact (as in solve_beam).
        covered = length
        slope = own * (12 * centre[1] / covered - 6) / covered**2
        start = own / covered - slope * covered / 2
        pieces = []
        for i, (a, b) in enumerate(pairwise(stations)):
            *stiffness, lean = section.average(a, b)
            name = f"{member.id}.s{i}"
            self.model.add_section(name, *stiffness)
            self.model.add_member(name, nodes[i], nodes[i + 1], metal, name, rotation=roll - lean)
            pieces.append((name, a, b))
        for case, angle in SOLVED_AT.items():
            down = gravity_in_arm(self.assembly.swing_plane, angle)
            for name, a, b in pieces:
                at_a, at_b = start + slope * a, start + slope * b
                for axis, share in zip(("FX", "FY", "FZ"), down):
                    if share:
                        self.model.add_member_dist_load(name, axis, share * at_a, share * at_b, case=case)
        self.weights.append((own, member.to_assembly(centre)))
        return MemberResult(member.id, np.empty(0), nodes)

    def attach(self, member_id: str, place: np.ndarray, tag: str) -> str:
        """The node of a member at this place: its beam point if the place is on the line, else a link to it."""
        member = self.assembly.member(member_id)
        arm = self.assembly.geometry_of(member)
        stations = self.stations[member_id]
        y = np.clip(member.to_member(place)[1], 0, arm["arm_length"])
        nearest = f"{member_id}.{int(np.abs(stations - y).argmin())}"
        if np.linalg.norm(self.places[nearest] - place) <= ON_LINE:
            return nearest
        end = self.node(f"{tag}.{member_id}", place)
        self.link(nearest, end)
        return end

    # Joints

    def add_joint(self, joint: Joint) -> str:
        """Join the two sides. Returns the name of the link whose forces are the joint's."""
        place = np.asarray(joint.position, dtype=float)
        if joint.member_a == GROUND:
            side_a = self.node(f"{joint.id}.ground", place)
            self.model.def_support(side_a, True, True, True, True, True, True)
            self.grounded.append(side_a)
        else:
            side_a = self.attach(joint.member_a, place, joint.id)
        axis = joint.unit_axis() if np.linalg.norm(joint.axis) > 0 else np.array([0.0, 0, 1])
        middle = self.node(f"{joint.id}.axis", place + axis * self.hinge_length)
        hinge = self.link(side_a, middle, free_twist=joint.turns)
        if joint.member_b == GROUND:
            side_b = self.node(f"{joint.id}.ground", place)
            self.model.def_support(side_b, True, True, True, True, True, True)
            self.grounded.append(side_b)
        else:
            side_b = self.attach(joint.member_b, place, f"{joint.id}.b")
        self.link(middle, side_b)
        return hinge

    def add_everything(self) -> tuple[dict[str, MemberResult], dict[str, str], dict[str, str]]:
        """Every member, joint and load point. Returns the members, each joint's hinge link and each load's node."""
        members = {m.id: self.add_member(m) for m in self.assembly.members}
        hinges = {j.id: self.add_joint(j) for j in self.assembly.joints}
        # A load acts at the beam point it is nearest, turned by how far it sits off it.
        loads = {load.id: self.attach(load.member, self.assembly.member(load.member).to_assembly(load.position), load.id)
                 for load in self.assembly.loads}
        for case in SOLVED_AT:
            self.model.add_load_combo(case, {case: 1.0})
        _keep_twins_apart(self.model)
        return members, hinges, loads


def solve_assembly(assembly: Assembly) -> AssemblyResult:
    """Check and solve an assembly, level and upright, with its held joints at their saved angles.

    The angles only place the members: every held joint is still held still. The result describes
    the posed assembly. Raises AssemblyError, with every reason, if it can't be solved.
    """
    if FEModel3D is None:
        raise RuntimeError("PyNiteFEA is not installed.")
    assembly = posed(assembly)
    issues = validate(assembly)
    if errors(issues):
        raise AssemblyError(errors(issues))

    _refuse_mechanisms(assembly)
    build = _Builder(assembly)
    results, hinges, load_nodes = build.add_everything()
    for load in assembly.loads:
        node = load_nodes[load.id]
        for case, angle in SOLVED_AT.items():
            force = load.mass * GRAVITY * gravity_in_arm(assembly.swing_plane, angle)
            for axis, value in zip(DIRECTIONS[:3], force):
                if value:
                    build.model.add_node_load(node, axis, float(value), case=case)

    model = build.model
    _refuse_overlaps(build)
    model.analyze_linear(check_stability=False)
    _refuse_crossings(model)

    # What each member carries at its slices: bending along X, along Z, and pull. PyNite's F() is in
    # global axes. Turned into the member's own beam axes, the numbers mean what they do in solve_beam,
    # whose beam lies along global X.
    for member in assembly.members:
        result = results[member.id]
        pieces = len(result.nodes) - 1
        forces = np.array([[model.members[f"{member.id}.s{i}"].F(case) for i in range(pieces)] for case in SOLVED_AT],
                          dtype=float).reshape(len(SOLVED_AT), pieces, 2, 2, 3)
        turn = member.turn
        beam_axes = np.column_stack([turn[:, 1], -turn[:, 0], turn[:, 2]])
        forces = (forces @ beam_axes).reshape(len(SOLVED_AT), pieces, 2, 6)
        at_ends = forces[..., [5, 4, 0]] * [[-1, -1, 1], [1, 1, -1]]
        stations = build.stations[member.id]
        places = assembly.geometry_of(member)["section"].places
        piece = np.clip(stations.searchsorted(places) - 1, 0, pieces - 1)
        share = np.clip((places - stations[piece]) / np.diff(stations)[piece], 0, 1)[:, None]
        bending = at_ends[:, piece, 0] * (1 - share) + at_ends[:, piece, 1] * share
        results[member.id] = MemberResult(member.id, bending, result.nodes)

    # What each joint passes on: the forces at side A's end of its hinge link, in global (assembly) axes.
    joint_loads = {
        joint_id: np.array([model.members[hinge].F(case) for case in SOLVED_AT], dtype=float).reshape(
            len(SOLVED_AT), 12)[:, :6]
        for joint_id, hinge in hinges.items()
    }

    moved = {}
    for load in assembly.loads:
        node = model.nodes[load_nodes[load.id]]
        moved[load.id] = np.array([[node.DX[case], node.DY[case], node.DZ[case]] for case in SOLVED_AT], dtype=float)

    # The whole assembly's balance: every weight against what the ground gives back.
    applied, reactions = np.zeros((2, 6)), np.zeros((2, 6))
    weights = list(build.weights)
    weights += [(load.mass * GRAVITY, assembly.member(load.member).to_assembly(load.position)) for load in assembly.loads]
    for i, angle in enumerate(SOLVED_AT.values()):
        down = gravity_in_arm(assembly.swing_plane, angle)
        for weight, place in weights:
            applied[i, :3] += weight * down
            applied[i, 3:] += np.cross(place, weight * down)
        for name in build.grounded:
            node = model.nodes[name]
            case = list(SOLVED_AT)[i]
            force = np.array([node.RxnFX[case], node.RxnFY[case], node.RxnFZ[case]])
            reactions[i, :3] += force
            reactions[i, 3:] += np.array([node.RxnMX[case], node.RxnMY[case], node.RxnMZ[case]]) + np.cross(
                build.places[name], force)

    result = AssemblyResult(assembly, model, results, joint_loads, moved, applied, reactions,
                            [issue for issue in issues if not issue.is_error])
    weight = sum(w for w, _ in weights) or 1.0
    reach = max(max(np.linalg.norm(place) for _, place in weights), 1e-3)
    for angle in SOLVED_AT.values():
        force, moment = result.imbalance(angle)
        if force > BALANCE * weight or moment > BALANCE * weight * reach:
            raise AssemblyError([Issue("error", "assembly", (
                f"The solved assembly doesn't balance: {force:.2g} N is left over out of {weight:.3g} N of weight. "
                "The numbers can't be trusted, so none are shown."))])
    return result


def _refuse_mechanisms(assembly: Assembly) -> None:
    """Stop before solving if the assembly can move without bending anything.

    validate() catches a free joint with nothing else holding it. This catches the rest, such
    as a loop of free joints whose axes line up, from the stiffness matrix itself: a way to move
    that takes no force shows as a stiffness of nothing. Whether there is such a way doesn't depend
    on how stiff the links are, so this copy of the model has links only as stiff as the members.
    That keeps the matrix well scaled, so a real zero stands out from a merely soft direction.
    """
    build = _Builder(assembly, link_stiffer=1.0)
    build.add_everything()
    model = build.model
    Analysis._prepare_model(model)
    free, _, _ = Analysis._partition_D(model)
    stiffness = model.Ke(list(model.load_combos)[0], check_stability=False, sparse=False)[np.ix_(free, free)]
    scale = 1 / np.sqrt(np.abs(np.diag(stiffness)))
    values, shapes = np.linalg.eigh(stiffness * scale[:, None] * scale[None, :])
    if values[0] > 1e-10:
        return
    # Name the members that move in that way.
    shape = np.abs(shapes[:, 0])
    moving = set()
    nodes = sorted(model.nodes.values(), key=lambda node: node.ID)
    for index, amount in zip(free, shape):
        if amount > 0.2 * shape.max():
            name = nodes[index // 6].name
            moving.add(name.split(".")[0])
    names = ", ".join(sorted(m for m in moving if assembly.has_member(m))) or "part of it"
    raise AssemblyError([Issue("error", "assembly", (
        f"Unstable: the assembly can move without anything bending ({names} can turn or slide freely). "
        "Hold one of its revolute joints with a motor, or make it fixed."))])


def _keep_twins_apart(model: object) -> None:
    """Stop PyNite splitting a member at a node that sits on one of its own ends.

    Two members that meet end to end each have a node at the meeting point. PyNite splits a member
    at any other node on its line, and rounding can put the twin a hair inside the member, leaving a
    piece of no length. So while a member is split, the nodes at its own ends' places are hidden.
    Nodes truly inside a member are still found, and refused by _refuse_crossings.
    """
    places = {name: np.array([node.X, node.Y, node.Z]) for name, node in model.nodes.items()}
    for member in model.members.values():
        ends = {member.i_node.name, member.j_node.name}
        twins = [name for name, place in places.items() if name not in ends and min(
            np.linalg.norm(place - places[end]) for end in ends) < 1e-9]
        if not twins:
            continue

        def descritize(member: PhysMember = member, twins: list[str] = twins) -> None:
            hidden = {name: model.nodes.pop(name) for name in twins}
            try:
                PhysMember.descritize(member)
            finally:
                model.nodes.update(hidden)

        member.descritize = descritize


def _refuse_overlaps(build: _Builder) -> None:
    """Two members whose beam lines run along each other for some length would be joined all along it."""
    lines = {}
    for member in build.assembly.members:
        nodes = build.places
        start, end = nodes[f"{member.id}.0"], nodes[f"{member.id}.{len(build.stations[member.id]) - 1}"]
        lines[member.id] = (start, end)
    ids = list(lines)
    for i, first in enumerate(ids):
        a0, a1 = lines[first]
        along = (a1 - a0) / np.linalg.norm(a1 - a0)
        for second in ids[i + 1:]:
            b0, b1 = lines[second]
            off = [np.linalg.norm(np.cross(b - a0, along)) for b in (b0, b1)]
            if max(off) > 1e-9:
                continue
            low, high = sorted([(b0 - a0) @ along, (b1 - a0) @ along])
            if min(high, np.linalg.norm(a1 - a0)) - max(low, 0) > 1e-9:
                raise AssemblyError([Issue("error", second, (
                    f"{second} lies exactly along {first}'s beam line, so the solver would join them all along "
                    "where they overlap. Move one of them slightly, or join them with a joint."))])


def _refuse_crossings(model: object) -> None:
    """PyNite joins any two beams that cross exactly at a point. A real assembly isn't joined there."""
    for name, member in model.members.items():
        if len(member.sub_members) > 1:
            raise AssemblyError([Issue("error", name.split(".")[0], (
                f"{name.split('.')[0]} lies exactly along another member's beam line, so the solver would join "
                "them where they cross. Move one of them slightly, or join them with a joint."))])
