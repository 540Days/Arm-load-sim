"""The force arrow and its label."""

import numpy as np
import pyvista as pv
from numpy.typing import ArrayLike
from vtkmodules.vtkRenderingCore import vtkCoordinate, vtkTextActor

from visualisation.units import newtons

ARROW_COLOUR = "#E63946"
CHIP = (0.09, 0.10, 0.12)   # the dark chip behind labels in the 3D view, so they read over the light arm too
TEXT = "#E6E9EF"
LONGEST = 0.4          # longest arrow, as a share of the arm's length
HALFWAY_FORCE = 3.0    # newtons that give half of the longest arrow


def arrow_length(force: float, arm_length: float) -> float:
    """Always grows with the force, but never gets longer than 0.4 of the arm.

    The length is only a guide. The label gives the real number.
    """
    return LONGEST * arm_length * force / (force + HALFWAY_FORCE)


def draw_on_top(actor: pv.Actor) -> None:
    """Keep a marker in sight when the arm is in front of it."""
    actor.prop.culling = "back"
    mapper = actor.GetMapper()
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -66000)
    mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, -66000)


class Label:
    """Text pinned to a place in the scene. It keeps its size and is never hidden."""

    def __init__(
        self, plotter: pv.BasePlotter, text: str = "", colour: str = TEXT,
        size: int = 14, bold: bool = False, centred: bool = True,
    ) -> None:
        self.actor = vtkTextActor()
        self.actor.SetInput(text)
        style = self.actor.GetTextProperty()
        style.SetFontFamilyToArial()
        style.SetFontSize(size)
        style.SetBold(bold)
        style.SetColor(pv.Color(colour).float_rgb)
        style.SetVerticalJustificationToCentered()
        style.SetBackgroundColor(*CHIP)
        style.SetBackgroundOpacity(0.72)
        style.SetShadow(False)
        if centred:
            style.SetJustificationToCentered()
        self._place = vtkCoordinate()
        self._place.SetCoordinateSystemToWorld()
        self._spot = self.actor.GetPositionCoordinate()
        self._spot.SetCoordinateSystemToViewport()
        self._spot.SetReferenceCoordinate(self._place)
        plotter.add_actor(self.actor, reset_camera=False, render=False, pickable=False)

    def put(self, place: ArrayLike, shift: tuple[float, float] = (0, 0)) -> None:
        """Pin the text here, moved by this many pixels to the right and up."""
        self._place.SetValue(*place)
        self._spot.SetValue(*shift)

    def SetVisibility(self, on: bool) -> None:
        self.actor.SetVisibility(on)


def aim(direction: ArrayLike) -> np.ndarray:
    """A turn that takes the X axis to this direction."""
    x = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    helper = np.eye(3)[int(np.argmin(np.abs(x)))]
    y = np.cross(helper, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


class ForceDisplay:
    """A red arrow from the payload along its weight, labelled in newtons."""

    def __init__(self, plotter: pv.BasePlotter, pixel_ratio: float = 1.0) -> None:
        arrow = pv.Arrow(tip_length=0.22, tip_radius=0.10, shaft_radius=0.03,
                         tip_resolution=32, shaft_resolution=24)
        self.arrow = plotter.add_mesh(
            arrow, color=ARROW_COLOUR, smooth_shading=True, ambient=0.7, diffuse=0.45,
            specular=0.05, pickable=False, reset_camera=False, render=False,
        )
        draw_on_top(self.arrow)
        self.label = Label(plotter, size=15, centred=False)
        self._gap = 18 * pixel_ratio
        self.start = self.end = np.zeros(3)

    def show(self, start: ArrayLike, force: ArrayLike, arm_length: float) -> None:
        """Draw the arrow for a force in newtons, given in room axes."""
        size = float(np.linalg.norm(force))
        visible = size > 0
        self.arrow.SetVisibility(visible)
        self.label.SetVisibility(visible)
        self.start = np.asarray(start, dtype=float)
        if not visible:
            self.end = self.start
            return

        length = arrow_length(size, arm_length)
        placed = np.eye(4)
        placed[:3, :3] = aim(force) * length
        placed[:3, 3] = self.start
        self.arrow.user_matrix = placed
        self.end = self.start + np.asarray(force) / size * length
        self.label.put(self.end, (self._gap, 0))
        self.label.actor.SetInput(newtons(size))
