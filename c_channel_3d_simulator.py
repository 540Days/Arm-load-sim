
from pathlib import Path
import math
import numpy as np
import trimesh

try:
    from Pynite import FEModel3D
except ImportError:
    FEModel3D = None


# -------------------- Settings --------------------

class Inputs:
    GRAVITY = 9.81
    LOAD_MASS = 1.0

    E_ALUMINIUM = 70e9
    G_ALUMINIUM = 26e9
    NU_ALUMINIUM = 0.33
    RHO_ALUMINIUM = 2680
    YIELD_ALUMINIUM = 190e6

    MOTOR_CAPACITY_NM = 11.0
    GEAR_RATIO = 1.0

    START_ANGLE_DEG = 0
    END_ANGLE_DEG = 90
    ANGLE_STEP_DEG = 2

    WALL_THICKNESS = 0.001

    def __init__(
        self,
        stl_path=None,
        load_mass=None,
        pivot_position=(0, 0, 0),
        payload_position=None
    ):
        self.stl_path = stl_path

        self.load_mass = (
            self.LOAD_MASS if load_mass is None else load_mass
        )

        # Coordinates are stored in metres
        self.pivot_position = np.array(pivot_position, dtype=float)

        self.payload_position = (
            None if payload_position is None
            else np.array(payload_position, dtype=float)
        )


# Keep these names available for compatibility with app.py
GRAVITY = Inputs.GRAVITY
LOAD_MASS = Inputs.LOAD_MASS
E_ALUMINIUM = Inputs.E_ALUMINIUM
G_ALUMINIUM = Inputs.G_ALUMINIUM
NU_ALUMINIUM = Inputs.NU_ALUMINIUM
RHO_ALUMINIUM = Inputs.RHO_ALUMINIUM
YIELD_ALUMINIUM = Inputs.YIELD_ALUMINIUM
MOTOR_CAPACITY_NM = Inputs.MOTOR_CAPACITY_NM
GEAR_RATIO = Inputs.GEAR_RATIO
START_ANGLE_DEG = Inputs.START_ANGLE_DEG
END_ANGLE_DEG = Inputs.END_ANGLE_DEG
ANGLE_STEP_DEG = Inputs.ANGLE_STEP_DEG
WALL_THICKNESS = Inputs.WALL_THICKNESS


# -------------------- STL Import --------------------

def load_arm(stl, units="auto"):
    path = Path(stl)

    if not path.exists():
        raise FileNotFoundError(f"Cannot find STL: {path}")

    mesh = trimesh.load_mesh(path, force="mesh")

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("Could not load a valid STL mesh.")

    raw_extents = np.asarray(mesh.extents, dtype=float)
    scale = 0.001 if units == "mm" or (
        units == "auto" and raw_extents.max() > 10
    ) else 1.0

    vertices = np.asarray(mesh.vertices, dtype=float).copy() * scale
    faces = np.asarray(mesh.faces, dtype=int)
    extents = raw_extents * scale

    bounds = mesh.bounds.copy() * scale

    # Centre X and Z; place the bottom of the arm at Y = 0.
    vertices[:, 0] -= (bounds[0, 0] + bounds[1, 0]) / 2
    vertices[:, 1] -= bounds[0, 1]
    vertices[:, 2] -= (bounds[0, 2] + bounds[1, 2]) / 2

    arm_length, flange_width, section_depth = (
        float(extents[1]),
        float(extents[0]),
        float(extents[2])
    )

    if min(arm_length, flange_width, section_depth) <= 0:
        raise ValueError("Invalid STL dimensions.")

    return {
        "stl_path": path,
        "mesh": mesh,
        "vertices": vertices,
        "faces": faces,
        "extents": extents,
        "units_used": "mm (converted to metres)" if scale == 0.001 else "m",
        "arm_length": arm_length,
        "flange_width": flange_width,
        "section_depth": section_depth,
    }


# -------------------- Structural Analysis --------------------

def c_channel_properties(web_h, flange_w, t):
    t = min(t, web_h / 3, flange_w / 3)

    sections = [
        (t, web_h, t / 2, 0),
        (flange_w, t, flange_w / 2, web_h / 2 - t / 2),
        (flange_w, t, flange_w / 2, -(web_h / 2 - t / 2))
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


def analyse_pose(
    angle,
    pivot_position,
    payload_position,
    area, iy, iz, j,
    load_mass,
    depth
):
    if FEModel3D is None:
        raise RuntimeError("PyNiteFEA is not installed.")

    angle_rad = math.radians(angle)
    model = FEModel3D()

    # Convert positions into NumPy arrays
    pivot = np.asarray(pivot_position, dtype=float)
    payload = np.asarray(payload_position, dtype=float)
    # Convert STL coordinates into simulation coordinates.
    # STL: X = width, Y = length, Z = depth
    # Simulation: X = arm length, Y = vertical, Z = rotation axis

    coordinate_transform = np.array([
        [0,  1, 0],
        [-1, 0, 0],
        [0,  0, 1]
    ])

    pivot = coordinate_transform @ pivot
    payload = coordinate_transform @ payload
    # Position of payload relative to pivot
    relative_position = payload - pivot
    if np.linalg.norm(relative_position) < 1e-9:
        raise ValueError(
            "Pivot and payload positions cannot be identical."
    )

    # Rotate the arm around the Z-axis
    rotation_matrix = np.array([
        [math.cos(angle_rad), -math.sin(angle_rad), 0],
        [math.sin(angle_rad),  math.cos(angle_rad), 0],
        [0,                   0,                  1]
    ])

    rotated_position = rotation_matrix @ relative_position

    # Final payload position
    tip_position = pivot + rotated_position

    model.add_node(
        "shoulder",
        pivot[0], pivot[1], pivot[2]
    )

    model.add_node(
        "tip",
        tip_position[0],
        tip_position[1],
        tip_position[2]
    )

    model.add_material(
        "aluminium", E_ALUMINIUM, G_ALUMINIUM,
        NU_ALUMINIUM, RHO_ALUMINIUM, YIELD_ALUMINIUM
    )

    model.add_section("c_channel", area, iy, iz, j)
    model.add_member("arm", "shoulder", "tip", "aluminium", "c_channel")
    model.def_support("shoulder", True, True, True, True, True, True)

    model.add_node_load("tip", "FY", -load_mass * GRAVITY)

    weight = RHO_ALUMINIUM * area * GRAVITY
    model.add_member_dist_load("arm", "FY", -weight, -weight)

    model.analyze()

    combo = "Combo 1"
    shoulder = model.nodes["shoulder"]
    member = model.members["arm"]

    torque = abs(shoulder.RxnMZ[combo])

    moment = max(
        abs(member.max_moment("Mz", combo)),
        abs(member.min_moment("Mz", combo))
    )

    stress = moment * (depth / 2) / max(iz, 1e-12)
    safety_factor = YIELD_ALUMINIUM / stress if stress > 1 else math.inf

    return {
        "angle_deg": math.degrees(angle),
        "motor_torque": torque,
        "max_stress": stress,
        "safety_factor": safety_factor,
        "tip_deflection": abs(model.nodes["tip"].DY[combo])
    }


# -------------------- GUI Simulation Function --------------------

def run_simulation(arm, inputs):

    area, iy, iz, j = c_channel_properties(
        arm["section_depth"],
        arm["flange_width"],
        WALL_THICKNESS
    )

    pivot = inputs.pivot_position

    # Default to the end of the arm if no payload position was supplied
    payload = inputs.payload_position

    if payload is None:
        payload = np.array([
            0,
            arm["arm_length"],
            0
        ])

    angles = np.linspace(
        START_ANGLE_DEG,
        END_ANGLE_DEG,
        45
    )

    return [
        analyse_pose(
            angle,
            pivot,
            payload,
            area, iy, iz, j,
            inputs.load_mass,
            arm["section_depth"]
        )
        for angle in angles
    ]

# -------------------- Write Report --------------------

def write_report(path, arm, inputs, results):
    if not results:
        raise ValueError("No simulation results to save.")

    max_torque = max(r["motor_torque"] for r in results)
    min_sf = min(r["safety_factor"] for r in results)
    max_stress = max(r["max_stress"] for r in results)
    max_deflection = max(r["tip_deflection"] for r in results)

    report = f"""# Robotic Arm Simulation Report

## 1. Input Information

- STL file: {arm['stl_path']}
- Payload mass: {inputs.load_mass:.3f} kg
- Arm length: {arm['arm_length'] * 1000:.2f} mm
- Flange width: {arm['flange_width'] * 1000:.2f} mm
- Section depth: {arm['section_depth'] * 1000:.2f} mm

## 2. Simulation Results

- Maximum required motor torque: {max_torque:.3f} Nm
- Maximum estimated stress: {max_stress / 1e6:.2f} MPa
- Minimum estimated safety factor: {min_sf:.2f}
- Maximum tip deflection: {max_deflection * 1000:.3f} mm

## 3. Motor Assessment

- Motor capacity: {MOTOR_CAPACITY_NM * GEAR_RATIO:.2f} Nm
- Torque assessment: {"EXCEEDS CAPACITY" if max_torque > MOTOR_CAPACITY_NM * GEAR_RATIO else "WITHIN CAPACITY"}

## 4. Results by Arm Angle

| Angle (degrees) | Torque (Nm) | Stress (MPa) | Safety Factor | Deflection (mm) |
|---:|---:|---:|---:|---:|
"""

    for r in results:
        sf = (
            "Infinite" if math.isinf(r["safety_factor"])
            else f"{r['safety_factor']:.2f}"
        )

        report += (
            f"| {r['angle_deg']:.1f} "
            f"| {r['motor_torque']:.3f} "
            f"| {r['max_stress'] / 1e6:.2f} "
            f"| {sf} "
            f"| {r['tip_deflection'] * 1000:.3f} |\n"
        )

    report += """
## 5. Model Limitations

This report uses a simplified single-beam PyNite model.
The STL geometry is used to estimate the arm dimensions, but the
simulation is not a full 3D solid finite-element analysis.

The cross-section and wall thickness are approximations.
Joints, fasteners, local buckling, and detailed geometry are not included.
Results should therefore be treated as estimates, not validated
structural predictions.
"""

    Path(path).write_text(report, encoding="utf-8")