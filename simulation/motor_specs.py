"""VEX V5 motors and cartridges.

Torque and speed are measured at the motor's output, so the cartridge ratio is
already inside them. Never multiply by it again.

To add a motor or cartridge, add one line to MOTORS.
"""

from dataclasses import dataclass

PAGE_11W = "https://kb.vex.com/hc/en-us/articles/360044325872-Understanding-V5-Smart-Motor-11W-Performance"
PAGE_5_5W = "https://kb.vex.com/hc/en-us/articles/10002101702932-Understanding-V5-Smart-Motor-5-5W-Performance"


@dataclass(frozen=True)
class Motor:
    name: str
    ratio: str | None         # cartridge ratio, or None when it can't be changed
    top_speed: float          # rpm
    stall_torque: float       # N.m
    full_speed_load: float    # share of stall torque it can carry at full speed
    stall_speed: float        # share of full speed left just before it stalls
    source: str
    torque_from_graph: bool = False   # True if VEX doesn't print stall_torque and it was read off a graph

    @property
    def cartridge(self) -> str:
        return f"{self.top_speed:.0f} rpm ({self.ratio or 'fixed'})"

    @property
    def label(self) -> str:
        return f"{self.name}, {self.cartridge}"

    def speed(self, torque: float) -> float:
        """Fastest speed in rpm while pushing this torque. 0 once stalled."""
        load = torque / self.stall_torque
        if load >= 1:
            return 0.0
        slowed = max(load - self.full_speed_load, 0) / (1 - self.full_speed_load)
        return self.top_speed * (1 - slowed * (1 - self.stall_speed))


# VEX prints 2.1 N.m for the 36:1 cartridge and 0.5 N.m for the 5.5 W motor.
# The 18:1 and 6:1 torques, and the speed shares, are read off VEX's graphs.
MOTORS = {
    "11 W": [
        Motor("11 W", "36:1", 100, 2.1, 0.35, 0.58, PAGE_11W),
        Motor("11 W", "18:1", 200, 1.05, 0.35, 0.58, PAGE_11W, torque_from_graph=True),
        Motor("11 W", "6:1", 600, 0.35, 0.35, 0.58, PAGE_11W, torque_from_graph=True),
    ],
    "5.5 W": [
        Motor("5.5 W", None, 200, 0.5, 0.40, 0.53, PAGE_5_5W),
    ],
}

DEFAULT_MOTOR = MOTORS["11 W"][1]


def motor_called(label: str) -> Motor | None:
    """The motor with this label, such as "11 W, 200 rpm (18:1)", or None."""
    return next((m for motors in MOTORS.values() for m in motors if m.label == label), None)
