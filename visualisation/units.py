"""How numbers are shown: engineering units with a fixed number of decimals.

The sums all work in SI units (Pa, m, N, kg). These only turn a value into text.
"""

from simulation.engine import safety_text

__all__ = ["gpa", "grams", "mm", "mpa", "newtons", "newton_metres", "safety_text", "stress_digits"]


def stress_digits(megapascals: float) -> int:
    """Decimals for a stress in MPa: fewer for big values, more for small ones."""
    size = abs(megapascals)
    return 0 if size >= 100 else 1 if size >= 1 else 2 if size >= 0.01 else 3


def mpa(pascals: float) -> str:
    """142000000 -> '142 MPa'."""
    value = pascals / 1e6
    return f"{value:,.{stress_digits(value)}f} MPa"


def gpa(pascals: float) -> str:
    """70000000000 -> '70 GPa'."""
    return f"{pascals / 1e9:g} GPa"


def mm(metres: float, digits: int = 1) -> str:
    """0.00042 -> '0.42 mm' with digits=2."""
    return f"{metres * 1000:,.{digits}f} mm"


def newtons(force: float) -> str:
    """2.4525 -> '2.45 N', 1200 -> '1,200 N'."""
    return f"{force:,.2f} N" if abs(force) < 100 else f"{force:,.0f} N"


def newton_metres(torque: float) -> str:
    return f"{torque:,.2f} N·m"


def grams(kilograms: float) -> str:
    """Grams below a kilogram, kilograms above."""
    return f"{kilograms * 1000:,.0f} g" if abs(kilograms) < 1 else f"{kilograms:,.2f} kg"
