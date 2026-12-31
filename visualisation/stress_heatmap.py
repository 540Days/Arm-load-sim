"""Map estimated structural normal stress onto the original STL surface.

The calculation mirrors ``simulation.engine.analyse_pose``: at each cross-section
slice the stress is

    sigma = offset @ softness @ [Mx, Mz] + pull / area

where ``offset`` is the vertex's (x, z) position relative to the structural
centroid of that slice, ``softness`` is the inverse of the slice's full 2x2
area moment matrix, and ``Mx, Mz, pull`` are the internal bending moments and
axial force from the solved beam.  The sign convention is the same one used by
PyNite and the existing engine, so the heatmap is consistent with the table's
"max stress" and "safety factor" values.

Vertices that lie on holes are still coloured, but the section properties used
for them come from the idealised solid slice, not from the local absence of
metal.  This is a visualisation of the beam model, not a separate FEA result.

In an assembly every member is an instance of the same STL, solved as its own beam. Each member's
stress comes from its own bending (simulation.assembly_solver.MemberResult) and its own yield
strength, on the same vertices, which are in the member's own axes. So a member's colours move
with it, and one scale covers every member.
"""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pyvista as pv
from matplotlib.colors import Colormap, LinearSegmentedColormap

from simulation.engine import Beam, Inputs
from simulation.geometry import Arm
from visualisation.units import stress_digits

# Pa, a floor used only to keep the colour scale readable when stress is zero
MIN_STRESS_PLOT = 1e-3

# The safety-factor colour scale tops out at 10 times its lowest factor, or this if that is more
SAFETY_DISPLAY_CAP = 50.0
# ...and never starts above this, which the results table already shows as ≥100
SAFE_ENOUGH = 100.0

# One continuous scale, low to high: blue, light blue, green, yellow, red. There is no white in it,
# so blue always means low stress. Stress is drawn by its size, tension and compression alike, so high
# stress is red. For safety factors the scale is turned round: a low factor is red.
SCALE = ("#2457D6", "#5AB4F0", "#3FBF68", "#F2D33C", "#E23D2E")
# Missing values, if any ever came, show in this grey, which isn't on the scale.
MISSING_COLOUR = "#5A5F6A"
STRESS_CMAP: Colormap = LinearSegmentedColormap.from_list("stress", SCALE, N=256).with_extremes(bad=MISSING_COLOUR)
SAFETY_CMAP: Colormap = STRESS_CMAP.reversed()
# Signed normal stress: compression (-) is blue, zero is neutral light slate, tension (+) is red.
SIGNED_SCALE = ("#2457D6", "#64B5F6", "#D2D9E3", "#F48B6C", "#E23D2E")
SIGNED_CMAP: Colormap = LinearSegmentedColormap.from_list("signed_stress", SIGNED_SCALE, N=256).with_extremes(
    bad=MISSING_COLOUR)

# Stress is shown by its size, so tension and compression look the same. The title says so, in plain
# letters: VTK turns "|σ|" into maths text and drops the bars.
STRESS_TITLE = "Stress size (MPa)"
SIGNED_TITLE = "Normal stress (MPa)"
SAFETY_TITLE = "Safety factor"


def display_values(values: np.ndarray, mode: "HeatmapMode") -> tuple[np.ndarray, tuple[float, float], bool]:
    """What the colours show, their range, and whether the top is capped. Shared by the 3D view
    and the section view. Only the drawing changes: stress becomes MPa (magnitude or signed), and
    safety factors past the top of the range are drawn at the top. Missing values stay missing.
    """
    if mode == HeatmapMode.NORMAL_STRESS:
        shown = np.abs(values) / 1e6
        top = np.nanmax(shown) if np.isfinite(shown).any() else 0.0
        return shown, (0.0, max(float(top), MIN_STRESS_PLOT / 1e6)), False
    if mode == HeatmapMode.SIGNED_STRESS:
        shown = values / 1e6
        finite = shown[np.isfinite(shown)]
        top = max(float(np.abs(finite).max()) if finite.size else 0.0, MIN_STRESS_PLOT / 1e6)
        return shown, (-top, top), False
    low, high = safety_display_range(values)
    capped = bool((values[~np.isnan(values)] > high).any())
    return np.where(np.isnan(values), np.nan, np.clip(values, low, high)), (low, high), capped


def safety_display_range(values: np.ndarray) -> tuple[float, float]:
    """Colour-scale range for safety factors, shared by the 3D heatmap and the section view.

    Near-zero stress gives enormous or infinite safety factors that would collapse the
    scale, so its top is capped to keep variation visible. Only the display is capped.
    """
    finite = values[np.isfinite(values)]
    if not finite.size:
        # No stress anywhere: everything shows at the safe top of the scale, not at 1.
        return SAFE_ENOUGH, 10.0 * SAFE_ENOUGH
    lo = min(float(np.nanmin(finite)), SAFE_ENOUGH)
    cap = max(lo * 10.0, SAFETY_DISPLAY_CAP) if lo > 0 else SAFETY_DISPLAY_CAP
    hi = min(float(np.nanmax(finite)), cap)
    if hi <= lo:
        hi = cap if cap > lo else lo + 1.0
    return lo, hi


class HeatmapMode(Enum):
    """What the colour scale represents."""

    NORMAL_STRESS = "normal stress"
    SIGNED_STRESS = "signed normal stress"
    SAFETY_FACTOR = "safety factor"


@dataclass(frozen=True)
class StressPeak:
    """The vertex that carries the largest stress magnitude."""

    value: float            # Pa, signed normal stress
    vertex_index: int
    location: np.ndarray    # arm axes (assembly axes for an assembly), metres
    safety_factor: float
    member: str = ""        # in an assembly, the member it is in
    along: float = 0.0      # metres along that member, or along the arm


class StressHeatmap:
    """Estimated normal stress at every vertex of the original STL.

    The computation is independent of the GUI; ``apply_to_mesh`` is the only
    method that touches PyVista.
    """

    def __init__(self, arm: Arm) -> None:
        self.arm = arm
        self.section = arm["section"]
        self.vertices = np.asarray(arm["vertices"], dtype=float)
        self._signed_stress: np.ndarray | None = None
        self._angle_deg: float | None = None
        self._inputs: Inputs | None = None
        self._prepare()

    def _prepare(self) -> None:
        """Work out once what never changes between runs: where each vertex sits between two slices,
        and how much stress one unit of Mx, Mz and pull gives there. Only the bending changes."""
        places = self.section.places
        y = np.clip(self.vertices[:, 1], places[0], places[-1])

        # Find the slice interval each vertex falls in and interpolate.
        if len(places) == 1:
            prev = idx = np.zeros(len(y), dtype=int)
            t = np.zeros(len(y))
        else:
            idx = np.searchsorted(places, y)
            idx = np.clip(idx, 1, len(places) - 1)
            prev = idx - 1
            denom = places[idx] - places[prev]
            denom = np.where(denom > 0, denom, 1.0)
            t = np.clip((y - places[prev]) / denom, 0.0, 1.0)
        self._prev, self._idx, self._t = prev.astype(np.int32), idx.astype(np.int32), t[:, None]

        # Interpolate section properties linearly.
        centroid = self._interp2d(self.section.centroids, prev, idx, t)
        bend = self._interp3d(self.section.softness, prev, idx, t)
        area = self._interp1d(self.section.areas, prev, idx, t)

        # Offset from the structural centroid, not the STL geometric centre.
        offset = self.vertices[:, [0, 2]] - centroid
        # Stress per unit [Mx, Mz, pull]: offset @ bend for the bending, 1 / area for the pull.
        self._per_unit = np.column_stack([np.einsum("ij,ijk->ik", offset, bend), 1.0 / area])

    # -------------------- Structural calculation --------------------

    def compute(self, inputs: Inputs, beam: Beam, angle_deg: float) -> np.ndarray:
        """Return signed normal stress (Pa) at every STL vertex.

        Positive values are tension, negative values are compression.
        """
        sigma = self.stress_from(beam.bending, angle_deg)
        self._signed_stress = sigma
        self._angle_deg = angle_deg
        self._inputs = inputs
        return sigma

    def stress_from(self, bending_pair: np.ndarray, angle_deg: float) -> np.ndarray:
        """Signed normal stress (Pa) at every vertex, from bending solved level and upright.

        bending_pair has the shape of Beam.bending and MemberResult.bending: (2, slices, 3).
        """
        angle = math.radians(angle_deg)
        mix = np.array([math.cos(angle), math.sin(angle)])
        bending = np.tensordot(mix, bending_pair, axes=1)  # (n_slices, 3)

        # Mx, Mz and pull at each vertex, interpolated between its two slices.
        low = bending[self._prev]
        at_vertex = low + self._t * (bending[self._idx] - low)   # (n_vertices, 3)
        return np.einsum("ij,ij->i", self._per_unit, at_vertex)

    def member_values(self, bending_pair: np.ndarray | None, yield_stress: float, angle_deg: float,
                      mode: "HeatmapMode") -> np.ndarray:
        """Stress (Pa, signed) or safety factor at every vertex for one member of an assembly.

        A member with no usable result gets missing values, drawn grey, never another member's.
        """
        expected = (2, len(self.section.places), 3)
        if bending_pair is None or np.shape(bending_pair) != expected or not np.isfinite(bending_pair).all():
            return np.full(len(self.vertices), np.nan)
        sigma = self.stress_from(bending_pair, angle_deg)
        return sigma if mode in (HeatmapMode.NORMAL_STRESS, HeatmapMode.SIGNED_STRESS) else safety_from(sigma, yield_stress)

    def safety_factors(self) -> np.ndarray:
        """Return yield / |sigma| for the stress last computed by ``compute``."""
        if self._signed_stress is None or self._inputs is None:
            raise RuntimeError("compute() must be called before safety_factors()")
        return safety_from(self._signed_stress, self._inputs.material["yield"])

    def peak(self) -> StressPeak:
        """Information about the vertex with the largest stress magnitude."""
        if self._signed_stress is None or self._inputs is None:
            raise RuntimeError("compute() must be called before peak()")
        idx = int(np.argmax(np.abs(self._signed_stress)))
        value = float(self._signed_stress[idx])
        sf = self._inputs.material["yield"] / abs(value) if value != 0 else math.inf
        return StressPeak(value, idx, self.vertices[idx].copy(), sf, along=float(self.vertices[idx, 1]))

    def scalar_values(
        self, inputs: Inputs, beam: Beam, angle_deg: float, mode: HeatmapMode,
    ) -> np.ndarray:
        """Return the scalar array to attach to the mesh for the chosen mode."""
        self.compute(inputs, beam, angle_deg)
        if mode in (HeatmapMode.NORMAL_STRESS, HeatmapMode.SIGNED_STRESS):
            return self._signed_stress.copy()
        if mode == HeatmapMode.SAFETY_FACTOR:
            return self.safety_factors()
        raise ValueError(f"Unknown heatmap mode: {mode}")

    def section_stress(
        self, inputs: Inputs, beam: Beam, angle_deg: float, y: float, xz: np.ndarray,
    ) -> np.ndarray:
        """Signed normal stress at arbitrary (x, z) points for one slice at ``y``.

        This is the same beam-theory formula used by ``compute``, but evaluated
        at points supplied by the caller instead of at the STL vertices.
        """
        xz = np.asarray(xz, dtype=float)
        if xz.ndim == 1:
            xz = xz.reshape(1, 2)

        angle = math.radians(angle_deg)
        mix = np.array([math.cos(angle), math.sin(angle)])
        bending = np.tensordot(mix, beam.bending, axes=1)  # (n_slices, 3)

        places = self.section.places
        y_clamped = float(np.clip(y, places[0], places[-1]))

        if len(places) == 1:
            prev = idx = 0
            t = 0.0
        else:
            idx = int(np.searchsorted(places, y_clamped))
            idx = max(1, min(idx, len(places) - 1))
            prev = idx - 1
            denom = places[idx] - places[prev]
            denom = denom if denom > 0 else 1.0
            t = np.clip((y_clamped - places[prev]) / denom, 0.0, 1.0)

        centroid = self.section.centroids[prev] + t * (self.section.centroids[idx] - self.section.centroids[prev])
        softness = self.section.softness[prev] + t * (self.section.softness[idx] - self.section.softness[prev])
        area = self.section.areas[prev] + t * (self.section.areas[idx] - self.section.areas[prev])
        mx, mz, pull = (
            bending[prev, k] + t * (bending[idx, k] - bending[prev, k])
            for k in range(3)
        )

        offset = xz - centroid
        if softness.ndim == 2:
            coeff = offset @ softness
        else:
            coeff = np.einsum("ij,ijk->ik", offset, softness)
        sigma = coeff[:, 0] * mx + coeff[:, 1] * mz + pull / area
        return sigma

    # -------------------- PyVista integration --------------------

    def apply_to_mesh(
        self,
        mesh: pv.PolyData,
        actor: pv.Actor,
        plotter: pv.BasePlotter,
        inputs: Inputs,
        beam: Beam,
        angle_deg: float,
        mode: HeatmapMode,
    ) -> dict[str, Any]:
        """Colour the mesh by the chosen scalar and add a scalar bar.

        Returns a dict with the scalar bar actor and the current peak so the
        caller can annotate the view without recomputing.
        """
        values = self.scalar_values(inputs, beam, angle_deg, mode)
        array_name = mode.value
        values, scalar_range, capped = display_values(values, mode)

        mesh.point_data[array_name] = values
        mesh.set_active_scalars(array_name, preference="point")
        lut = lookup_table(mode, scalar_range)

        mapper = actor.GetMapper()
        mapper.SetScalarModeToUsePointData()
        mapper.SetColorModeToMapScalars()
        mapper.SetScalarVisibility(True)
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(*scalar_range)
        mapper.Update()

        scalar_bar = scalar_bar_for(plotter, lut, mode, scalar_range, bool(np.isnan(values).any()))

        return {
            "scalar_bar": scalar_bar,
            "peak": self.peak(),
            "mode": mode,
            "scalar_range": scalar_range,
            "capped": capped,
        }

    @staticmethod
    def remove_from_mesh(mesh: pv.PolyData, actor: pv.Actor, scalar_bar: Any | None) -> None:
        """Restore the mesh to its original single-colour appearance."""
        plain_colour(actor)
        if scalar_bar is not None:
            scalar_bar.SetVisibility(False)
        clear_heatmap_arrays(mesh)

    # -------------------- Helpers --------------------

    @staticmethod
    def _interp1d(values: np.ndarray, prev: np.ndarray, idx: np.ndarray, t: np.ndarray) -> np.ndarray:
        return values[prev] + t * (values[idx] - values[prev])

    @staticmethod
    def _interp2d(values: np.ndarray, prev: np.ndarray, idx: np.ndarray, t: np.ndarray) -> np.ndarray:
        return values[prev] + t[:, None] * (values[idx] - values[prev])

    @staticmethod
    def _interp3d(values: np.ndarray, prev: np.ndarray, idx: np.ndarray, t: np.ndarray) -> np.ndarray:
        return values[prev] + t[:, None, None] * (values[idx] - values[prev])


MEMBER_ARRAY = "member stress "   # the point array for each member is this plus its id


def plain_colour(actor: pv.Actor) -> None:
    """Draw an actor in its own single colour again, not from a heatmap array."""
    mapper = actor.GetMapper()
    mapper.SetScalarVisibility(False)
    mapper.SetLookupTable(None)
    mapper.SetScalarModeToDefault()
    mapper.Update()


def clear_heatmap_arrays(mesh: pv.PolyData) -> None:
    """Drop every heatmap array from a mesh, so it holds only its shape and normals."""
    modes = {mode.value for mode in HeatmapMode}
    for name in [*mesh.point_data.keys()]:
        if name in modes or name.startswith(MEMBER_ARRAY):
            del mesh.point_data[name]
    mesh.point_data.active_scalars_name = None


def safety_from(sigma: np.ndarray, yield_stress: float) -> np.ndarray:
    """yield / |sigma| at every point: infinite where there is no stress, and missing where it is missing."""
    with np.errstate(divide="ignore"):
        return yield_stress / np.abs(sigma)


def lookup_table(mode: HeatmapMode, scalar_range: tuple[float, float]) -> pv.LookupTable:
    cmap = (
        STRESS_CMAP if mode == HeatmapMode.NORMAL_STRESS
        else SIGNED_CMAP if mode == HeatmapMode.SIGNED_STRESS
        else SAFETY_CMAP
    )
    lut = pv.LookupTable(cmap=cmap)
    lut.SetRange(*scalar_range)
    lut.nan_color = MISSING_COLOUR
    return lut


def scalar_bar_for(plotter: pv.BasePlotter, lut: pv.LookupTable, mode: HeatmapMode,
                   scalar_range: tuple[float, float], has_missing: bool) -> Any:
    """The legend on the left of the 3D view: one for the arm, or one for every member together."""
    stress = mode in (HeatmapMode.NORMAL_STRESS, HeatmapMode.SIGNED_STRESS)
    title = (
        STRESS_TITLE if mode == HeatmapMode.NORMAL_STRESS
        else SIGNED_TITLE if mode == HeatmapMode.SIGNED_STRESS
        else SAFETY_TITLE
    )
    return plotter.add_scalar_bar(
            title=title,
            lookup_table=lut,
            vertical=True,
            height=0.5,
            width=0.08,
            position_x=0.04,
            position_y=0.25,
            label_font_size=12,
            title_font_size=13,
            color="#E6E9EF",
            fmt=f"%.{stress_digits(max(abs(scalar_range[0]), abs(scalar_range[1]))) if stress else 1}f",
            n_labels=5,
            bold=False,
            shadow=True,
            nan_annotation=has_missing,
        )


def shared_scale(values: dict[str, np.ndarray], mode: HeatmapMode) -> tuple[dict[str, np.ndarray], tuple[float, float], bool]:
    """Display values for several members on one colour scale, from the range over all of them.

    So 20 MPa is the same colour in every member. Returns each member's display values, the range
    and whether the top is capped, as display_values does for one.
    """
    keys = list(values)
    if not keys:
        floor = MIN_STRESS_PLOT / 1e6
        default_range = (-floor, floor) if mode == HeatmapMode.SIGNED_STRESS else (0.0, floor)
        return {}, default_range, False
    shown, scalar_range, capped = display_values(np.concatenate([values[k] for k in keys]), mode)
    pieces = np.split(shown, np.cumsum([len(values[k]) for k in keys])[:-1])
    return dict(zip(keys, pieces)), scalar_range, capped
