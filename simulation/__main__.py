"""Compare every material on one arm.

Run with: python -m simulation assets/c_channel_arm.stl
"""

import sys

from simulation.engine import Inputs, run_simulation, safety_text
from simulation.geometry import load_arm
from simulation.materials import MATERIALS

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Give one STL file, for example: python -m simulation assets/c_channel_arm.stl")
    arm = load_arm(sys.argv[1])
    for material in MATERIALS:
        poses = run_simulation(arm, Inputs(load_mass=1.0, material=material))
        print(f"{material}: highest stress {max(p['max_stress'] for p in poses) / 1e6:.1f} MPa, "
              f"lowest safety factor {safety_text(min(p['safety_factor'] for p in poses))}")
