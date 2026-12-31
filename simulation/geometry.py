"""STL import, measuring the arm, and which way is down.

Arm axes (used by Pivot and Payload X / Y / Z): the arm's length runs along Y
from 0, and X and Z are centred on the arm. Everything is in metres.

Room axes (used by the sums and the 3D view): X points along the arm at 0
degrees, Y points straight up, and Z runs along the pivot line.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import trimesh
from numpy.typing import ArrayLike
from scipy.spatial import ConvexHull

Arm = dict[str, Any]     # what load_arm returns

SLICE_SPACING = 0.0005   # metres, the most between two slices when the arm is measured
WALL_THICKNESS = 0.001   # metres, only used to estimate a model that isn't a clean solid
USUAL_LENGTH = (100, 2000)   # millimetres. Outside this, the model's units were probably misread

# -------------------- Which way is down --------------------

DOWN = np.array([0.0, -1.0, 0.0])   # in room axes

# Arm axes -> room axes at 0 degrees, for each plane the arm can swing in.
# The rows are where the arm reaches, which way is up, and the pivot line.
SWING_PLANES = {
    "X-Y": np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=float),
    "Y-Z": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float),
    "X-Z": np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float),
}
PIVOT_AXIS = {"X-Y": "Z", "Y-Z": "X", "X-Z": "Y"}

# The beam model always runs along the arm: X = length, Y = vertical when the
# arm swings in X-Y, Z = depth.
COORDINATE_TRANSFORM = SWING_PLANES["X-Y"]


def plane_label(plane: str) -> str:
    return f"{plane} plane (turns on {PIVOT_AXIS[plane]})"


def arm_to_room(plane: str, angle_deg: float) -> np.ndarray:
    """Return the 3x3 turn from arm axes to room axes.

    This is the only place that decides which way is down. The sums, the 3D
    view and the report all use it.
    """
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    swing = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return swing @ SWING_PLANES[plane]


def gravity_in_arm(plane: str, angle_deg: float) -> np.ndarray:
    """Return the direction of gravity as seen from the arm."""
    return arm_to_room(plane, angle_deg).T @ DOWN


def arm_pose(plane: str, angle_deg: float, pivot: ArrayLike) -> np.ndarray:
    """Return the 4x4 matrix that places the arm in the room, turned about the pivot."""
    pivot = np.asarray(pivot, dtype=float)
    turn = arm_to_room(plane, angle_deg)
    pose = np.eye(4)
    pose[:3, :3] = turn
    pose[:3, 3] = (SWING_PLANES[plane] - turn) @ pivot
    return pose


# -------------------- Measuring the arm --------------------

class Stiffness(NamedTuple):
    """In the order PyNite takes them."""

    area: float           # m2
    flat_I: float         # m4, against bending along Z
    upright_I: float      # m4, against bending along X
    torsion: float        # m4
    lean: float           # degrees that those two directions lean from Z and X. 0 unless the shape is lopsided


@dataclass(frozen=True)
class Section:
    """The arm's strength and stiffness, in thin slices along its length."""

    wall: float               # m, metal thickness
    places: np.ndarray        # m, where along the arm each slice is
    areas: np.ndarray         # m2, one per slice
    softness: np.ndarray      # 1/m4, a 2 x 2 table per slice: bending along X and Z to curving along X and Z
    # One row per outer corner of each slice, where stress is highest. Stress there is
    # row[0] * (bending along X) + row[1] * (bending along Z) + row[2] * (pull).
    stress_points: np.ndarray
    point_slice: np.ndarray   # which slice each of those rows belongs to
    centroids: np.ndarray     # m, (x, z) of the structural centroid of each slice

    def average(self, start: float = -math.inf, end: float = math.inf) -> Stiffness:
        """Average stiffness between two places along the arm, or of all of it if they miss the arm."""
        inside = (self.places > start) & (self.places < end)
        if not inside.any():
            inside[:] = True
        area = float(self.areas[inside].mean())
        (along_x, both), (_, along_z) = self.softness[inside].mean(axis=0).tolist()

        # Bent along X, a lopsided shape also curves along Z. Along its own two leaning lines it doesn't.
        gap = along_x - along_z
        lean = math.atan2(math.copysign(2, gap) * both, abs(gap)) / 2
        c, s = math.cos(lean), math.sin(lean)
        near_x = along_x * c**2 + 2 * both * c * s + along_z * s**2
        near_z = along_x + along_z - near_x
        return Stiffness(area, 1 / near_z, 1 / near_x, area * self.wall**2 / 3, math.degrees(lean))


def slice_places(length: float) -> np.ndarray:
    """The middle of each slice."""
    count = max(math.ceil(length / SLICE_SPACING), 1)
    return (np.arange(count) + 0.5) * length / count


def measure_section(vertices: np.ndarray, faces: np.ndarray) -> Section:
    """Cut a closed model across its length every 0.5 mm and measure each slice.

    Holes and cut-outs are counted, because the slices come from the model's
    own coordinates. Areas and second moments use Green's theorem on the
    outline, so no polygon library is needed.
    """
    corners = vertices[faces]
    heights = corners[:, :, 1]
    cuts = slice_places(vertices[:, 1].max())

    # List every (triangle, cut) pair that crosses.
    first = np.searchsorted(cuts, heights.min(axis=1))
    crossings = np.searchsorted(cuts, heights.max(axis=1)) - first
    tri = np.repeat(np.arange(len(faces)), crossings)
    cut = np.arange(len(tri)) - np.repeat(np.cumsum(crossings) - crossings, crossings) + first[tri]

    # Each crossing leaves one straight piece of outline, between the two
    # edges that meet at the corner sitting alone on its side of the cut.
    above = heights[tri] > cuts[cut, None]
    lone_above = above.sum(axis=1) == 1
    lone = np.where(lone_above, above.argmax(axis=1), above.argmin(axis=1))
    a, b, c = (corners[tri, (lone + i) % 3] for i in range(3))

    def point_on(other: np.ndarray) -> np.ndarray:
        share = (cuts[cut] - a[:, 1]) / (other[:, 1] - a[:, 1])
        return a[:, ::2] + share[:, None] * (other - a)[:, ::2]

    start, end = point_on(b), point_on(c)
    start[~lone_above], end[~lone_above] = end[~lone_above], start[~lone_above]
    (x0, z0), (x1, z1) = start.T, end.T
    turn = x0 * z1 - x1 * z0

    def total(values: np.ndarray) -> np.ndarray:
        return np.bincount(cut, weights=values, minlength=len(cuts))

    area = total(turn) / 2
    sign = np.sign(area.sum())
    area = sign * area
    if area.min() <= 0:
        raise ValueError(
            f"This model is in separate pieces: there is no metal {cuts[area.argmin()] * 1000:.0f} mm along the arm. "
            "Join the parts into one solid, then export it again."
        )
    mid_x = sign * total((x0 + x1) * turn) / 6 / area
    mid_z = sign * total((z0 + z1) * turn) / 6 / area
    ixx = sign * total((x0**2 + x0 * x1 + x1**2) * turn) / 12 - area * mid_x**2
    izz = sign * total((z0**2 + z0 * z1 + z1**2) * turn) / 12 - area * mid_z**2
    ixz = sign * total((x0 * z1 + 2 * x0 * z0 + 2 * x1 * z1 + x1 * z0) * turn) / 24 - area * mid_x * mid_z

    # Inverting the full 2x2 keeps lopsided shapes right as well.
    bend = np.linalg.inv(np.array([[ixx, ixz], [ixz, izz]]).transpose(2, 0, 1))

    # Stress is a straight-line sum across a slice, so it is always highest at
    # one of the slice's outer corners. The rest of the outline can go. Dividing
    # by the arm's size keeps thin slices easy for ConvexHull.
    outline = start / np.ptp(start, axis=0)
    by_slice = np.split(np.argsort(cut, kind="stable"), np.cumsum(np.bincount(cut))[:-1])
    outer = np.concatenate([points[ConvexHull(outline[points]).vertices] for points in by_slice])
    of = cut[outer]
    offset = start[outer] - np.column_stack([mid_x, mid_z])[of]
    stress_points = np.column_stack([np.einsum("ij,ijk->ik", offset, bend[of]), 1 / area[of]])

    # Metal thickness, from a slice that misses the holes: an open strip of
    # thickness t has area A and outline P with 2t2 - Pt + 2A = 0.
    solid = int(area.argmax())
    around = total(np.hypot(x1 - x0, z1 - z0))[solid]
    spread = around**2 - 16 * area[solid]
    wall = (around - math.sqrt(spread)) / 4 if spread > 0 else min(np.ptp(vertices[:, 0]), np.ptp(vertices[:, 2]))

    return Section(
        wall=float(wall),
        places=cuts,
        areas=area,
        softness=bend,
        stress_points=stress_points,
        point_slice=of,
        centroids=np.column_stack([mid_x, mid_z]),
    )


def c_channel_properties(web_h: float, flange_w: float, t: float) -> tuple[float, float, float, float]:
    """Estimate a plain C-channel with no holes: area, iy, iz, j.

    web_h is the tall side and flange_w the depth of the two lips.
    """
    t = min(t, web_h / 3, flange_w / 3)

    sections = [
        (t, web_h - 2 * t, t / 2, 0),
        (flange_w, t, flange_w / 2, web_h / 2 - t / 2),
        (flange_w, t, flange_w / 2, -(web_h / 2 - t / 2)),
    ]

    area = sum(w * h for w, h, _, _ in sections)
    x_bar = sum(w * h * x for w, h, x, _ in sections) / area

    iz = sum(
        w * h**3 / 12 + w * h * y**2
        for w, h, _, y in sections
    )

    iy = sum(
        h * w**3 / 12 + w * h * (x - x_bar)**2
        for w, h, x, _ in sections
    )

    j = (web_h + 2 * flange_w) * t**3 / 3
    return area, iy, iz, j


def estimate_section(width: float, depth: float, length: float) -> Section:
    """Rough strength for a model that isn't a clean solid, from its outside size only."""
    web, lip = max(width, depth), min(width, depth)
    area, lip_I, web_I, _ = c_channel_properties(web, lip, WALL_THICKNESS)
    wall = min(WALL_THICKNESS, web / 3, lip / 3)
    back = (web * wall * wall / 2 + 2 * (lip - wall) * wall * (lip + wall) / 2) / area
    corners = np.array([[s * web / 2 / web_I, z / lip_I, 1 / area]
                        for s in (-1, 1) for z in (-back, lip - back)])
    softness = np.diag([1 / web_I, 1 / lip_I])
    if width < depth:
        corners, softness = corners[:, [1, 0, 2]], softness[::-1, ::-1]

    # The same slice all the way along.
    places = slice_places(length)
    count = len(places)
    return Section(
        wall=wall,
        places=places,
        areas=np.full(count, area),
        softness=np.tile(softness, (count, 1, 1)),
        stress_points=np.tile(corners, (count, 1)),
        point_slice=np.repeat(np.arange(count), len(corners)),
        centroids=np.tile([0.0, back], (count, 1)),
    )


# -------------------- STL Import --------------------

def load_arm(stl: str | Path, units: str = "auto") -> Arm:
    """Read an STL and measure it. Its longest side becomes the arm's length."""
    path = Path(stl)

    if not path.exists():
        raise FileNotFoundError(f"Cannot find STL: {path}")

    mesh = trimesh.load_mesh(path)

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("Could not load a valid STL mesh.")

    raw_extents = np.asarray(mesh.extents, dtype=float)
    scale = 0.001 if units == "mm" or (
        units == "auto" and raw_extents.max() > 10
    ) else 1.0

    vertices = np.asarray(mesh.vertices, dtype=float) * scale
    faces = np.asarray(mesh.faces, dtype=int)

    # Turn the arm a quarter so its longest side runs along Y. Never mirrored.
    longest = int(np.argmax(raw_extents))
    if longest == 0:
        vertices = np.column_stack([-vertices[:, 1], vertices[:, 0], vertices[:, 2]])
    elif longest == 2:
        vertices = np.column_stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]])

    # Centre X and Z; place the bottom of the arm at Y = 0.
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    vertices -= [(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2]
    width, arm_length, depth = (float(v) for v in high - low)

    if min(arm_length, width, depth) <= 0:
        raise ValueError("Invalid STL dimensions.")

    placed = trimesh.Trimesh(vertices, faces, process=False)
    if placed.is_watertight and placed.volume < 0:
        placed.invert()
    solid = bool(placed.is_volume)
    if solid:
        section = measure_section(vertices, faces)
        volume = float(placed.volume)
        centre = np.asarray(placed.center_mass, dtype=float)
    else:
        section = estimate_section(width, depth, arm_length)
        volume = section.average().area * arm_length
        centre = np.array([placed.centroid[0], arm_length / 2, placed.centroid[2]])

    return {
        "stl_path": path,
        "vertices": vertices,
        "faces": faces,
        "units_used": "millimetres" if scale == 0.001 else "metres",
        "turned_from": None if longest == 1 else "XYZ"[longest],
        "arm_length": arm_length,
        "width": width,
        "depth": depth,
        "solid": solid,
        "section": section,
        "volume": volume,
        "centre": centre,
    }


def describe_arm(arm: Arm) -> list[str]:
    """What was read from the model, in lines for the left panel and the report."""
    length, width, depth = (arm[k] * 1000 for k in ("arm_length", "width", "depth"))
    wall = arm["section"].wall * 1000
    lines = [f"{length:.1f} × {width:.1f} × {depth:.1f} mm, read as {arm['units_used']}"]
    if not USUAL_LENGTH[0] <= length <= USUAL_LENGTH[1]:
        lines.append(
            "That's an unusual size for an arm. If it was drawn in inches or centimetres, "
            "export it in millimetres and import it again."
        )
    if arm["solid"]:
        lines.append(f"Metal {wall:.2f} mm thick, measured from the model")
    else:
        lines.append(
            "This model isn't one clean solid: it has gaps, flipped faces or parts that only touch. So its "
            f"strength and weight are rough estimates from its outside size: a C-channel of {wall:.1f} mm "
            "metal with no holes."
        )
    if arm["turned_from"]:
        lines.append(f"Drawn along {arm['turned_from']}, so it was turned: its length now runs along Y.")
    return lines


RAY_SLACK = 1e-9   # metres. A triangle this close to the ray's side still gets the full test


def _ray_triangle_intersections(
    orig: np.ndarray, direction: np.ndarray, vertices: np.ndarray, faces: np.ndarray,
) -> np.ndarray:
    """Vectorised Möller–Trumbore ray/triangle intersection.

    Returns an array of intersection distances along the ray for each face.
    Non-hits are returned as ``np.inf``.

    Most triangles are nowhere near the ray, so they are ruled out first, cheaply: seen along the
    ray, a triangle whose three corners are all on one side of it can't be crossed. Only the few
    left get the full test.
    """
    distances = np.full(len(faces), np.inf, dtype=float)
    # Two directions across the ray. Seen along it, the ray is the point (0, 0).
    across = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
    across /= np.linalg.norm(across)
    other = np.cross(direction, across)
    other /= np.linalg.norm(other)
    seen = (np.asarray(vertices) - orig) @ np.column_stack([across, other])
    # One bit for each side a corner is on: right, left, above, below. A triangle with a bit
    # set in all three corners is wholly on that side.
    sides = ((seen[:, 0] > RAY_SLACK) | (seen[:, 0] < -RAY_SLACK) << 1
             | (seen[:, 1] > RAY_SLACK) << 2 | (seen[:, 1] < -RAY_SLACK) << 3).astype(np.uint8)
    near = np.flatnonzero((sides[faces[:, 0]] & sides[faces[:, 1]] & sides[faces[:, 2]]) == 0)
    if near.size:
        distances[near] = _moller_trumbore(orig, direction, vertices, faces[near])
    return distances


def _moller_trumbore(orig: np.ndarray, direction: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The full ray/triangle test, for each face: how far along the ray it is crossed, or inf."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(direction, edge2)
    a = np.sum(edge1 * h, axis=1)
    # Avoid parallel rays and division by zero
    valid = np.abs(a) > 1e-12
    distances = np.full(len(faces), np.inf, dtype=float)

    if not np.any(valid):
        return distances

    f = 1.0 / a[valid]
    s = orig - v0[valid]
    u = f * np.sum(s * h[valid], axis=1)

    u_ok = (u >= 0.0) & (u <= 1.0)
    if not np.any(u_ok):
        return distances

    valid_idx = np.nonzero(valid)[0][u_ok]
    q = np.cross(s[u_ok], edge1[valid][u_ok])
    v = f[u_ok] * np.sum(direction * q, axis=1)

    v_ok = (v >= 0.0) & (u[u_ok] + v <= 1.0)
    if not np.any(v_ok):
        return distances

    hit_idx = valid_idx[v_ok]
    t = f[u_ok][v_ok] * np.sum(edge2[valid][u_ok][v_ok] * q[v_ok], axis=1)
    distances[hit_idx] = np.where(t > 1e-12, t, np.inf)
    return distances


def ray_intersect_arm(arm: Arm | None, origin: ArrayLike, direction: ArrayLike) -> np.ndarray | None:
    """Return the nearest world-space intersection of a ray with the arm mesh.

    The ray is defined in the same STL/viewport coordinate system used by
    ``arm["vertices"]``. If the ray does not intersect the mesh, ``None`` is
    returned.
    """
    if arm is None or "vertices" not in arm or "faces" not in arm:
        return None

    vertices = arm["vertices"]
    faces = arm["faces"]
    if len(vertices) == 0 or len(faces) == 0:
        return None

    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(direction)
    if norm < 1e-12:
        return None
    direction = direction / norm

    distances = _ray_triangle_intersections(origin, direction, vertices, faces)
    nearest = np.argmin(distances)
    if distances[nearest] == np.inf:
        return None
    return origin + distances[nearest] * direction


# -------------------- Is a joint on the metal? --------------------

CONTACT_TOLERANCE = 0.001   # metres. A pivot or payload this close to the metal counts as on the arm

# Any direction works for the inside test. A slanted one keeps the ray off the edges of a model's faces.
_INSIDE_RAY = np.array([0.5773, 0.5774, 0.5775]) / np.linalg.norm([0.5773, 0.5774, 0.5775])


def closest_on_arm(arm: Arm, point: ArrayLike) -> np.ndarray:
    """The nearest place on the arm's surface to a point. Both are in arm axes, like Pivot and Payload."""
    point = np.asarray(point, dtype=float)
    triangles = arm["vertices"][arm["faces"]]
    nearest = trimesh.triangles.closest_point(triangles, np.tile(point, (len(triangles), 1)))
    return nearest[np.linalg.norm(nearest - point, axis=1).argmin()]


def distance_to_arm(arm: Arm, point: ArrayLike) -> float:
    """How far a point is from the arm's metal, in metres: 0 inside the metal, else to its surface.

    This follows the real model, not its bounding box, so a point in the open side of a
    C-channel is off the arm.
    """
    point = np.asarray(point, dtype=float)
    if arm["solid"]:
        crossings = np.isfinite(_ray_triangle_intersections(point, _INSIDE_RAY, arm["vertices"], arm["faces"]))
        if crossings.sum() % 2:
            return 0.0
    return float(np.linalg.norm(closest_on_arm(arm, point) - point))


def touches_arm(arm: Arm, point: ArrayLike, tolerance: float = CONTACT_TOLERANCE) -> bool:
    return distance_to_arm(arm, point) <= tolerance
