"""An assembly: members joined by joints, the loads on them, and what holds it to the ground.

This is only the description of the model. Drawing it is in gui/viewport.py, checking it in
simulation/validation.py and solving it in simulation/assembly_solver.py.

Members and joints are placed in assembly axes, which are the first member's arm axes (see
simulation/geometry.py), in metres, as built: with every held joint at 0°. A load sits in the axes
of the member that carries it, so it moves with that member. For the first member those are the
same axes the Pivot and Payload X / Y / Z have always been typed in. The whole assembly swings
about the shoulder pivot, so the arm-angle slider turns all of it together.

A held revolute joint has a configured angle. posed() turns everything beyond it to that angle
before it is drawn or solved. That is configuration only: the solver still holds the joint still.

Members are instances of a geometry. Many members can share one STL: it is read and measured
once, and each member only adds where it sits and what it is made of.
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation

from simulation.geometry import SWING_PLANES, Arm
from simulation.materials import DEFAULT_MATERIAL

Vector = tuple[float, float, float]

GROUND = "ground"   # the other side of a joint that holds the assembly to the room
FIXED, REVOLUTE = "fixed", "revolute"
JOINT_TYPES = {FIXED: "Fixed", REVOLUTE: "Revolute"}

# The shoulder pivot is always joint J0, between the ground and the first member M1.
FIRST_MEMBER, SHOULDER, PAYLOAD = "M1", "J0", "L1"


def _vector(values: ArrayLike) -> Vector:
    x, y, z = (float(v) for v in values)
    return x, y, z


@dataclass(frozen=True)
class Member:
    """One rigid part of the arm: an instance of a geometry, placed and given a material."""

    id: str
    name: str
    geometry: str                          # key into Assembly.geometries
    position: Vector = (0.0, 0.0, 0.0)     # m, where the member's own origin (the bottom of its length) sits
    rotation: Vector = (0.0, 0.0, 0.0)     # degrees about assembly X, then Y, then Z
    material: str = DEFAULT_MATERIAL
    visible: bool = field(default=True, compare=False)   # drawing only, never changes a result

    @property
    def turn(self) -> np.ndarray:
        """The 3x3 turn from the member's own axes to assembly axes."""
        return Rotation.from_euler("xyz", self.rotation, degrees=True).as_matrix()

    def matrix(self) -> np.ndarray:
        """The 4x4 matrix that places the member in assembly axes."""
        matrix = np.eye(4)
        matrix[:3, :3] = self.turn
        matrix[:3, 3] = self.position
        return matrix

    def to_assembly(self, local: ArrayLike) -> np.ndarray:
        return np.asarray(local, dtype=float) @ self.turn.T + self.position

    def to_member(self, place: ArrayLike) -> np.ndarray:
        return (np.asarray(place, dtype=float) - self.position) @ self.turn


@dataclass(frozen=True)
class Joint:
    """A connection between two members, or between a member and the ground.

    Fixed: no relative movement or turning at all.
    Revolute: turns freely about its axis, through its position. Nothing else moves.
    A held revolute joint is stopped by a motor or a brake, so it also carries torque about its
    axis. The solver reports that torque: it is what the motor has to give.
    """

    id: str
    kind: str
    member_a: str
    member_b: str
    position: Vector
    axis: Vector = (0.0, 0.0, 1.0)
    held: bool = False
    name: str = ""
    angle: float = 0.0     # degrees side B is turned about the axis from where it was built. Held joints only
    motor: str = ""        # label of the motor that holds it (motor_specs), or "" for no rating

    @property
    def members(self) -> tuple[str, str]:
        return self.member_a, self.member_b

    @property
    def grounded(self) -> bool:
        return GROUND in self.members

    @property
    def turns(self) -> bool:
        """True for a joint that lets one side turn against the other."""
        return self.kind == REVOLUTE and not self.held

    def unit_axis(self) -> np.ndarray:
        axis = np.asarray(self.axis, dtype=float)
        return axis / np.linalg.norm(axis)


@dataclass(frozen=True)
class Load:
    """A mass carried by a member. Its weight follows gravity."""

    id: str
    member: str
    position: Vector  # m, in the carrying member's own axes
    mass: float      # kg
    name: str = ""


@dataclass
class Assembly:
    geometries: dict[str, Arm] = field(default_factory=dict)
    members: list[Member] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)
    swing_plane: str = "X-Y"

    # -------------------- Looking things up --------------------

    def member(self, member_id: str) -> Member:
        return next(m for m in self.members if m.id == member_id)

    def joint(self, joint_id: str) -> Joint:
        return next(j for j in self.joints if j.id == joint_id)

    def load(self, load_id: str) -> Load:
        return next(load for load in self.loads if load.id == load_id)

    def has_member(self, member_id: str) -> bool:
        return any(m.id == member_id for m in self.members)

    def geometry_of(self, member: Member) -> Arm:
        return self.geometries[member.geometry]

    @property
    def supports(self) -> list[Joint]:
        """The joints that hold the assembly to the ground: its boundary conditions."""
        return [j for j in self.joints if j.grounded]

    def joints_on(self, member_id: str) -> list[Joint]:
        return [j for j in self.joints if member_id in j.members]

    def loads_on(self, member_id: str) -> list[Load]:
        return [load for load in self.loads if load.member == member_id]

    def signature(self) -> tuple:
        """Everything a result depends on, to tell whether results still match the model."""
        geometry = tuple((key, id(arm)) for key, arm in sorted(self.geometries.items()))
        return geometry, tuple(self.members), tuple(self.joints), tuple(self.loads), self.swing_plane

    # -------------------- Changing it --------------------

    def next_id(self, prefix: str) -> str:
        used = {item.id for item in (*self.members, *self.joints, *self.loads)}
        number = 0 if prefix == "J" else 1   # J0 is the shoulder
        while f"{prefix}{number}" in used:
            number += 1
        return f"{prefix}{number}"

    def add_member(self, geometry: str, **settings: object) -> Member:
        """A new instance of a geometry that is already in the assembly."""
        if geometry not in self.geometries:
            raise KeyError(f"No geometry called {geometry}")
        member_id = self.next_id("M")
        settings = {key: _vector(value) if key in ("position", "rotation") else value for key, value in settings.items()}
        member = Member(member_id, settings.pop("name", f"Member {member_id[1:]}"), geometry, **settings)
        self.members.append(member)
        return member

    def add_joint(self, kind: str, member_a: str, member_b: str, position: ArrayLike, **settings: object) -> Joint:
        if "axis" in settings:
            settings["axis"] = _vector(settings["axis"])
        joint = Joint(self.next_id("J"), kind, member_a, member_b, _vector(position), **settings)
        self.joints.append(joint)
        return joint

    def update(self, item: Member | Joint | Load, **changes: object) -> Member | Joint | Load:
        """Replace a member, joint or load with a changed copy, and return the copy."""
        for key in ("position", "rotation", "axis"):
            if key in changes:
                changes[key] = _vector(changes[key])
        new = replace(item, **changes)
        for items in (self.members, self.joints, self.loads):
            for i, old in enumerate(items):
                if old.id == item.id:
                    items[i] = new
                    return new
        raise KeyError(item.id)

    def remove_member(self, member_id: str) -> None:
        """Remove a member, with the joints and loads that only make sense with it."""
        self.members = [m for m in self.members if m.id != member_id]
        self.joints = [j for j in self.joints if member_id not in j.members]
        self.loads = [load for load in self.loads if load.member != member_id]

    def remove_joint(self, joint_id: str) -> None:
        self.joints = [j for j in self.joints if j.id != joint_id]


def _turn_about(place: ArrayLike, axis: np.ndarray, degrees: float) -> np.ndarray:
    """A 4x4 matrix that turns things this many degrees about a line through place, along axis."""
    turn = np.eye(4)
    turn[:3, :3] = Rotation.from_rotvec(axis * math.radians(degrees)).as_matrix()
    turn[:3, 3] = np.asarray(place, dtype=float) - turn[:3, :3] @ np.asarray(place, dtype=float)
    return turn


def posed(assembly: Assembly, preview: dict[str, float] | None = None) -> Assembly:
    """A copy with every held revolute joint turned to its angle, carrying what lies beyond it.

    preview gives angles to use instead of the saved ones, for drawing a joint while it is edited.
    "Beyond" is the side away from the ground. A closed loop is posed along the first path found
    to each member, and the joint that closes it is not checked for fit.
    """
    angles = {j.id: j.angle for j in assembly.joints} | (preview or {})
    moves, joint_moves, todo = {GROUND: np.eye(4)}, {}, [GROUND]
    while todo:
        here = todo.pop(0)
        for joint in assembly.joints:
            if here not in joint.members or joint.id in joint_moves:
                continue
            joint_moves[joint.id] = moves[here]
            other = joint.member_b if joint.member_a == here else joint.member_a
            if other in moves or not assembly.has_member(other):
                continue
            turn = np.eye(4)
            angle = angles.get(joint.id, 0.0)
            if joint.kind == REVOLUTE and joint.held and not joint.grounded and angle and np.linalg.norm(joint.axis):
                turn = _turn_about(joint.position, joint.unit_axis(), angle if joint.member_a == here else -angle)
            moves[other] = moves[here] @ turn
            todo.append(other)

    copy = Assembly(dict(assembly.geometries), list(assembly.members), list(assembly.joints), list(assembly.loads),
                    assembly.swing_plane)
    for i, member in enumerate(copy.members):
        move = moves.get(member.id, np.eye(4))
        if not np.allclose(move, np.eye(4)):
            matrix = move @ member.matrix()
            copy.members[i] = replace(member, position=_vector(matrix[:3, 3]), rotation=_vector(
                Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz", degrees=True)))
    for i, joint in enumerate(copy.joints):
        move = joint_moves.get(joint.id, np.eye(4))
        if not np.allclose(move, np.eye(4)):
            copy.joints[i] = replace(joint, position=_vector(move[:3, :3] @ joint.position + move[:3, 3]),
                                     axis=_vector(move[:3, :3] @ joint.axis))
    return copy


def shoulder_axis(swing_plane: str) -> Vector:
    """The pivot line in assembly axes: the axis the arm swings about."""
    return _vector(SWING_PLANES[swing_plane][2])


def single_member(arm: Arm, key: str, pivot: ArrayLike, payload: ArrayLike, mass: float,
                  material: str = DEFAULT_MATERIAL, swing_plane: str = "X-Y") -> Assembly:
    """The model the app has always solved: one member, held at the shoulder by its motor, carrying the payload."""
    assembly = Assembly(geometries={key: arm}, swing_plane=swing_plane)
    assembly.members.append(Member(FIRST_MEMBER, "Arm member", key, material=material))
    assembly.joints.append(Joint(
        SHOULDER, REVOLUTE, GROUND, FIRST_MEMBER, _vector(pivot), shoulder_axis(swing_plane), held=True,
        name="Shoulder pivot"))
    assembly.loads.append(Load(PAYLOAD, FIRST_MEMBER, _vector(payload), float(mass), name="Payload"))
    return assembly


def describe_axis(axis: ArrayLike) -> str:
    """An axis in words: "Z" for a room axis, else its direction."""
    axis = np.asarray(axis, dtype=float)
    for i, name in enumerate("XYZ"):
        if np.allclose(np.abs(axis / np.linalg.norm(axis)), np.eye(3)[i]):
            return f"{'-' if axis[i] < 0 else ''}{name}"
    return "({:.2f}, {:.2f}, {:.2f})".format(*axis / np.linalg.norm(axis))

