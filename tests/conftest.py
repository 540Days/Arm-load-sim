"""Shapes and helpers shared by the tests."""

import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.geometry import Arm, load_arm  # noqa: E402

ARM_STL = ROOT / "assets" / "c_channel_arm.stl"

CHANNEL_CAP = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 7), (4, 5, 6), (4, 6, 7)]
ANGLE_CAP = [(3, 4, 5), (3, 5, 0), (3, 0, 1), (3, 1, 2)]
BOX_CAP = [(0, 1, 2), (0, 2, 3)]


def prism(outline: list[tuple[float, float]], cap: list[tuple[int, int, int]], length: float) -> trimesh.Trimesh:
    """A closed bar along Y with this outline in X and Z. Sizes in metres."""
    n = len(outline)
    points = [(x, y, z) for y in (0, length) for x, z in outline]
    faces = [(a, b, c) for a, b, c in cap] + [(c + n, b + n, a + n) for a, b, c in cap]
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, i + n, j), (j, i + n, j + n)]
    mesh = trimesh.Trimesh(points, faces, process=False)
    assert mesh.is_watertight
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def box(width: float, depth: float, length: float) -> trimesh.Trimesh:
    x, z = width / 2, depth / 2
    return prism([(-x, -z), (x, -z), (x, z), (-x, z)], BOX_CAP, length)


def channel(web: float, flange: float, t: float, length: float) -> trimesh.Trimesh:
    """Tall side along X, open towards +Z, like the VEX arm."""
    outline = [(0, 0), (0, flange), (t, flange), (t, t), (web - t, t), (web - t, flange), (web, flange), (web, 0)]
    return prism(outline, CHANNEL_CAP, length)


def angle_bar(leg: float, t: float, length: float) -> trimesh.Trimesh:
    return prism([(0, 0), (leg, 0), (leg, t), (t, t), (t, leg), (0, leg)], ANGLE_CAP, length)


def angle_bar_I(leg: float, t: float) -> tuple[float, float]:
    """Textbook values for the shape above: the same along X and Z, then the part that links the two."""
    a1, a2 = leg * t, (leg - t) * t
    x1, x2 = leg / 2, t / 2
    z1, z2 = t / 2, t + (leg - t) / 2
    cx, cz = (a1 * x1 + a2 * x2) / (a1 + a2), (a1 * z1 + a2 * z2) / (a1 + a2)
    along = t * leg**3 / 12 + a1 * (x1 - cx)**2 + (leg - t) * t**3 / 12 + a2 * (x2 - cx)**2
    return along, a1 * (x1 - cx) * (z1 - cz) + a2 * (x2 - cx) * (z2 - cz)


def flat_bar(widths: list[tuple[float, float]], thick: float) -> trimesh.Trimesh:
    """A closed flat bar along Y that changes width. widths lists (place along Y, width in X)."""
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    points = [(x * width / 2, y, z * thick / 2) for y, width in widths for x, z in corners]
    last = len(points) - 4
    faces = [(0, 1, 2), (0, 2, 3), (last, last + 2, last + 1), (last, last + 3, last + 2)]
    for a in range(0, last, 4):
        for i in range(4):
            j = (i + 1) % 4
            faces += [(a + i, a + 4 + i, a + j), (a + j, a + 4 + i, a + 4 + j)]
    mesh = trimesh.Trimesh(points, faces, process=False)
    assert mesh.is_watertight
    if mesh.volume < 0:
        mesh.invert()
    return mesh


@pytest.fixture
def save_stl(tmp_path: Path) -> Callable[..., Path]:
    def save(mesh: trimesh.Trimesh, name: str = "arm.stl") -> Path:
        path = tmp_path / name
        mesh.export(path)
        return path
    return save


@pytest.fixture(scope="session")
def arm() -> Arm:
    return load_arm(ARM_STL)
