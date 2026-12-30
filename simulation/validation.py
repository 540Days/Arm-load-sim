"""Checks on an assembly before it is solved, in words the window can show.

An error stops the run, because no answer could be trusted. A warning lets it run, but says what
the solver will assume.
"""

import math
from dataclasses import dataclass

import numpy as np

from simulation.assembly import GROUND, JOINT_TYPES, REVOLUTE, Assembly, Joint
from simulation.geometry import CONTACT_TOLERANCE, distance_to_arm
from simulation.materials import MATERIALS

ERROR, WARNING = "error", "warning"


@dataclass(frozen=True)
class Issue:
    level: str       # error or warning
    subject: str     # the member, joint or load it is about, or "assembly"
    message: str

    @property
    def is_error(self) -> bool:
        return self.level == ERROR


def validate(assembly: Assembly) -> list[Issue]:
    """Every problem found, errors first."""
    issues = [
        *_check_members(assembly),
        *_check_joints(assembly),
        *_check_supports(assembly),
        *_check_connections(assembly),
        *_check_loads(assembly),
    ]
    return sorted(issues, key=lambda issue: not issue.is_error)


def errors(issues: list[Issue]) -> list[Issue]:
    return [issue for issue in issues if issue.is_error]


def _finite(values: object) -> bool:
    return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))


def material_problems(material: dict) -> list[str]:
    """What is wrong with a material's numbers, if anything."""
    problems = []
    for key, name in (("E", "Young's modulus"), ("G", "Shear modulus"), ("density", "Density"),
                      ("yield", "Yield strength")):
        value = material.get(key)
        if value is None or not math.isfinite(value) or value <= 0:
            problems.append(f"{name} must be a number above zero")
    nu = material.get("nu")
    if nu is None or not -1 < nu < 0.5:
        problems.append("Poisson's ratio must be between -1 and 0.5")
    return problems


def _check_members(assembly: Assembly) -> list[Issue]:
    issues = []
    if not assembly.members:
        issues.append(Issue(ERROR, "assembly", "The assembly has no members. Import an STL first."))
    seen = set()
    for member in assembly.members:
        if member.id in seen:
            issues.append(Issue(ERROR, member.id, f"Two members are called {member.id}."))
        seen.add(member.id)
        if member.geometry not in assembly.geometries:
            issues.append(Issue(ERROR, member.id, f"{member.id} has no geometry: its STL isn't loaded."))
        if not (_finite(member.position) and _finite(member.rotation)):
            issues.append(Issue(ERROR, member.id, f"{member.id}'s position or rotation isn't a number."))
        if member.material not in MATERIALS:
            issues.append(Issue(ERROR, member.id, f"{member.id} is made of an unknown material, {member.material}."))
        else:
            for problem in material_problems(MATERIALS[member.material]):
                issues.append(Issue(ERROR, member.id, f"{member.id}'s material {member.material}: {problem}."))
    return issues


def _joint_problems(assembly: Assembly, joint: Joint) -> list[str]:
    """Why a joint can't be used at all. Empty if it is well defined."""
    problems = []
    if joint.kind not in JOINT_TYPES:
        problems.append(f"its type, {joint.kind}, isn't fixed or revolute")
    for side in joint.members:
        if side != GROUND and not assembly.has_member(side):
            problems.append(f"it joins {side or 'nothing'}, which isn't a member of the assembly")
    if joint.member_a == joint.member_b:
        problems.append("both of its sides are the same member")
    if not _finite(joint.position):
        problems.append("its position isn't a number")
    if joint.kind == REVOLUTE and (not _finite(joint.axis) or np.linalg.norm(joint.axis) < 1e-9):
        problems.append("a revolute joint needs an axis to turn about")
    return problems


def _check_joints(assembly: Assembly) -> list[Issue]:
    issues = []
    for joint in assembly.joints:
        problems = _joint_problems(assembly, joint)
        if problems:
            issues.append(Issue(ERROR, joint.id, f"Joint {joint.id} is undefined: {'; '.join(problems)}."))
            continue
        for side in joint.members:
            if side == GROUND:
                continue
            member = assembly.member(side)
            gap = distance_to_arm(assembly.geometry_of(member), member.to_member(joint.position))
            if gap > CONTACT_TOLERANCE:
                issues.append(Issue(WARNING, joint.id, (
                    f"Joint {joint.id} is {gap * 1000:.1f} mm from {side}'s metal. The solver joins it to {side} "
                    "with a stiff, weightless link, which a real bracket may not be.")))
    return issues


def _check_supports(assembly: Assembly) -> list[Issue]:
    supports = assembly.supports
    if not supports:
        return [Issue(ERROR, "assembly",
                      "Missing boundary condition: no joint holds the assembly to the ground, so it would fall.")]
    if len(supports) > 1:
        names = ", ".join(j.id for j in supports)
        return [Issue(ERROR, "assembly", (
            f"More than one joint holds the assembly to the ground ({names}). The whole assembly swings about "
            "the shoulder pivot, so only that one can be on the ground."))]
    return []


def _links(assembly: Assembly) -> list[Joint]:
    return [j for j in assembly.joints if not _joint_problems(assembly, j)]


def _reached(links: list[Joint], start: str = GROUND) -> set[str]:
    """Everything joined to start, through these joints."""
    reached, todo = {start}, [start]
    while todo:
        here = todo.pop()
        for joint in links:
            if here in joint.members:
                other = joint.member_b if joint.member_a == here else joint.member_a
                if other not in reached:
                    reached.add(other)
                    todo.append(other)
    return reached


def _check_connections(assembly: Assembly) -> list[Issue]:
    """Members not held by anything, and joints that leave a member free to turn."""
    links = _links(assembly)
    issues = []
    if assembly.supports:
        reached = _reached(links)
        for member in assembly.members:
            if member.id not in reached:
                issues.append(Issue(ERROR, member.id, (
                    f"{member.id} is disconnected: no chain of joints joins it to the shoulder pivot. "
                    "Add a joint between it and a member that is joined.")))

    # A joint that turns freely, with no other path between its two sides, lets the assembly fold
    # under its own weight. Inside a closed loop it may be held by the loop: the solver checks that.
    for joint in links:
        if not joint.turns:
            continue
        others = [j for j in links if j is not joint]
        if joint.member_b not in _reached(others, joint.member_a):
            free = joint.member_b if joint.member_a == GROUND else joint.member_a if joint.member_b == GROUND \
                else f"{joint.member_a} and {joint.member_b}"
            issues.append(Issue(ERROR, joint.id, (
                f"Unstable: joint {joint.id} turns freely and nothing else stops {free} turning about it, so the "
                "assembly can't hold still. Mark it as held by a motor, or make it a fixed joint.")))
    return issues


def _check_loads(assembly: Assembly) -> list[Issue]:
    issues = []
    for load in assembly.loads:
        if not assembly.has_member(load.member):
            issues.append(Issue(ERROR, load.id, f"Load {load.id} is on {load.member}, which isn't a member."))
            continue
        if not math.isfinite(load.mass) or load.mass < 0:
            issues.append(Issue(ERROR, load.id, f"Load {load.id} needs a mass of zero or more."))
        if not _finite(load.position):
            issues.append(Issue(ERROR, load.id, f"Load {load.id}'s position isn't a number."))
            continue
        member = assembly.member(load.member)
        gap = distance_to_arm(assembly.geometry_of(member), load.position)   # loads sit in their member's axes
        if gap > CONTACT_TOLERANCE:
            issues.append(Issue(WARNING, load.id, (
                f"Load {load.id} is {gap * 1000:.1f} mm from {load.member}'s metal. The solver hangs it from "
                f"{load.member} on a stiff, weightless link.")))
    return issues
