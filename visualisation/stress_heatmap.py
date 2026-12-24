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
"""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pyvista as pv

from simulation.engine import Beam, Inputs
from simulation.geometry import Arm

# Pa, a floor used only to keep the colour scale readable when stress is zero
MIN_STRESS_PLOT = 1e-3

# The safety-factor colour scale tops out at 10 times its lowest factor, or this if that is more
SAFETY_DISPLAY_CAP = 50.0
# ...and never starts above this, which the results table already shows as ≥100
SAFE_ENOUGH = 100.0

STRESS_CMAP = "coolwarm"      # signed normal stress: blue compression, red tension
SAFETY_CMAP = "viridis_r"     # lower safety factor = warmer / more alarming

STRESS_TITLE = "Normal stress (Pa)"
SAFETY_TITLE = "Safety factor"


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
    hi = float(np.nanmax(finite))
    return lo, min(hi, max(lo * 10.0, SAFETY_DISPLAY_CAP))


class HeatmapMode(Enum):
    """What the colour scale represents."""

    NORMAL_STRESS = "normal stress"
    SAFETY_FACTOR = "safety factor"


@dataclass(frozen=True)
class StressPeak:
    """The vertex that carries the largest stress magnitude."""

    value: float            # Pa, signed normal stress
    vertex_index: int
    location: np.ndarray    # arm axes, metres
    safety_factor: float


class StressHeatmap:
    """Estimated normal stress at every vertex of the original STL.

    The computation is independent of the GUI; ``apply_to_mesh`` is the only
    method that touches PyVista.
    """

    def __init__(self, arm: Arm) -> None:
        self.arm = arm
        self.section = arm["section"]
        self.vertices = np.asarray(arm["vertices"], dtype=float)
        self._y = self.vertices[:, 1]
        self._signed_stress: np.ndarray | None = None
        self._angle_deg: float | None = None
        self._inputs: Inputs | None = None

    # -------------------- Structural calculation --------------------

    def compute(self, inputs: Inputs, beam: Beam, angle_deg: float) -> np.ndarray:
        """Return signed normal stress (Pa) at every STL vertex.

        Positive values are tension, negative values are compression.
        """
        angle = math.radians(angle_deg)
        mix = np.array([math.cos(angle), math.sin(angle)])
        # beam.bending shape: (2, n_slices, 3); mix projects level/upright.
        bending = np.tensordot(mix, beam.bending, axes=1)  # (n_slices, 3)

        places = self.section.places
        y = np.clip(self._y, places[0], places[-1])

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

        # Interpolate section properties and internal forces linearly.
        centroid = self._interp2d(self.section.centroids, prev, idx, t)
        bend = self._interp3d(self.section.softness, prev, idx, t)
        area = self._interp1d(self.section.areas, prev, idx, t)
        mx, mz, pull = (self._interp1d(bending[:, k], prev, idx, t) for k in range(3))

        # Offset from the structural centroid, not the STL geometric centre.
        offset = self.vertices[:, [0, 2]] - centroid

        # Signed bending stress: offset @ bend @ [Mx, Mz].
        coeff = np.einsum("ij,ijk->ik", offset, bend)  # (n_vertices, 2)
        sigma_bending = coeff[:, 0] * mx + coeff[:, 1] * mz
        sigma = sigma_bending + pull / area

        self._signed_stress = sigma
        self._angle_deg = angle_deg
        self._inputs = inputs
        return sigma

    def safety_factors(self) -> np.ndarray:
        """Return yield / |sigma| for the stress last computed by ``compute``."""
        if self._signed_stress is None or self._inputs is None:
            raise RuntimeError("compute() must be called before safety_factors()")
        yield_stress = self._inputs.material["yield"]
        with np.errstate(divide="ignore", invalid="ignore"):
            sf = np.where(
                np.abs(self._signed_stress) > 0,
                yield_stress / np.abs(self._signed_stress),
                math.inf,
            )
        return sf

    def peak(self) -> StressPeak:
        """Information about the vertex with the largest stress magnitude."""
        if self._signed_stress is None or self._inputs is None:
            raise RuntimeError("compute() must be called before peak()")
        idx = int(np.argmax(np.abs(self._signed_stress)))
        value = float(self._signed_stress[idx])
        sf = self._inputs.material["yield"] / abs(value) if value != 0 else math.inf
        return StressPeak(value, idx, self.vertices[idx].copy(), sf)

    def scalar_values(
        self, inputs: Inputs, beam: Beam, angle_deg: float, mode: HeatmapMode,
    ) -> np.ndarray:
        """Return the scalar array to attach to the mesh for the chosen mode."""
        self.compute(inputs, beam, angle_deg)
        if mode == HeatmapMode.NORMAL_STRESS:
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

        if mode == HeatmapMode.NORMAL_STRESS:
            cmap = STRESS_CMAP
            title = STRESS_TITLE
            # Symmetric scale around zero, with a small floor so the scale
            # does not collapse when stress is negligible.
            amax = max(np.nanmax(np.abs(values)), MIN_STRESS_PLOT)
            scalar_range = (-amax, amax)
        else:
            cmap = SAFETY_CMAP
            title = SAFETY_TITLE
            scalar_range = safety_display_range(values)

        # Clamp safety-factor infinities to the display range so the mapper
        # receives finite values while the scalar bar still spans the useful band.
        if mode == HeatmapMode.SAFETY_FACTOR:
            values = np.clip(values, scalar_range[0], scalar_range[1])

        mesh.point_data[array_name] = values
        mesh.set_active_scalars(array_name, preference="point")

        lut = pv.LookupTable(cmap=cmap)
        lut.SetRange(*scalar_range)

        mapper = actor.GetMapper()
        mapper.SetScalarModeToUsePointData()
        mapper.SetColorModeToMapScalars()
        mapper.SetScalarVisibility(True)
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(*scalar_range)
        mapper.Update()

        scalar_bar = plotter.add_scalar_bar(
            title=title,
            lookup_table=lut,
            vertical=True,
            height=0.5,
            width=0.08,
            position_x=0.02,
            position_y=0.25,
            label_font_size=12,
            title_font_size=13,
        )

        return {
            "scalar_bar": scalar_bar,
            "peak": self.peak(),
            "mode": mode,
            "scalar_range": scalar_range,
        }

    @staticmethod
    def remove_from_mesh(mesh: pv.PolyData, actor: pv.Actor, scalar_bar: Any | None) -> None:
        """Restore the mesh to its original single-colour appearance."""
        mapper = actor.GetMapper()
        mapper.SetScalarVisibility(False)
        mapper.SetLookupTable(None)
        mapper.Update()
        if scalar_bar is not None:
            scalar_bar.SetVisibility(False)
        for name in (HeatmapMode.NORMAL_STRESS.value, HeatmapMode.SAFETY_FACTOR.value):
            if name in mesh.point_data:
                del mesh.point_data[name]
        mesh.point_data.active_scalars_name = None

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
