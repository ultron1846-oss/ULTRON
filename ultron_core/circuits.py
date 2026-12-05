"""Exact DC circuits, with AC where it can be stated honestly.

Resistance arithmetic is rational, Kirchhoff's laws are linear equations, and
power is a product. All three are computed exactly here, and mesh analysis is
solved through :mod:`ultron_core.exact_linear_algebra` so a multi-loop network
gets an exact answer rather than an iterated approximation.

What is exact:

* Ohm's law in all three rearrangements;
* equivalent resistance for series and parallel combinations of any length;
* voltage and current dividers;
* power in its three forms (``VI``, ``I²R``, ``V²/R``) and energy in joules and
  kilowatt-hours;
* capacitors in series and parallel, and stored energy ``CV²/2``;
* mesh analysis: loop currents from a resistance matrix and a source vector,
  verified by checking that every loop's voltage drops sum to its sources;
* Thevenin resistance from open-circuit voltage and short-circuit current.

What is not:

* RC and RL transients - exponentials;
* capacitive and inductive reactance - ``1/(2πfC)`` and ``2πfL`` contain π;
* impedance magnitudes - square roots;
* resonant frequency - both pi and a square root.

Those return :class:`~ultron_core.mechanics.InexactValue` with the exact inputs
recorded, which is the same convention as the mechanics and thermodynamics
modules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

from .exact_linear_algebra import SingularMatrixError, solve
from .mechanics import InexactValue

__all__ = [
    "CircuitError",
    "MeshResult",
    "capacitance_parallel",
    "capacitance_series",
    "capacitive_reactance",
    "charge",
    "current",
    "current_divider",
    "electrical_energy",
    "energy_kwh",
    "equivalent_resistance",
    "impedance_magnitude",
    "inductive_reactance",
    "ohms_law",
    "power_current_resistance",
    "power_voltage_current",
    "power_voltage_resistance",
    "parallel_resistance",
    "rc_time_constant",
    "resonant_frequency",
    "series_resistance",
    "solve_mesh",
    "stored_capacitor_energy",
    "thevenin_resistance",
    "voltage",
    "voltage_divider",
]


class CircuitError(ValueError):
    """A circuit question is ill-posed or a network is singular."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise CircuitError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise CircuitError(
            f"{where}: floats are refused; pass an int, Fraction or decimal string"
        )
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise CircuitError(f"{where}: {value!r} is not an exact number") from None
    raise CircuitError(f"{where}: expected a number, got {type(value).__name__}")


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise CircuitError(f"{where}: must be positive")
    return result


# --------------------------------------------------------------------------- #
# Ohm's law and resistors
# --------------------------------------------------------------------------- #

def voltage(current_value, resistance) -> Fraction:
    """``V = I R``."""
    return _exact(current_value, "current") * _exact(resistance, "resistance")


def current(voltage_value, resistance) -> Fraction:
    """``I = V / R``."""
    r = _positive(resistance, "resistance")
    return _exact(voltage_value, "voltage") / r


def ohms_law(*, voltage=None, current=None, resistance=None) -> Fraction:
    """Solve for whichever of V, I, R is omitted."""
    known = {"voltage": voltage, "current": current, "resistance": resistance}
    missing = [name for name, value in known.items() if value is None]
    if len(missing) != 1:
        raise CircuitError(f"exactly one of V, I, R must be omitted; missing {missing}")
    values = {name: (_exact(value, name) if value is not None else None)
              for name, value in known.items()}
    if missing[0] == "voltage":
        return values["current"] * values["resistance"]
    if missing[0] == "current":
        return values["voltage"] / _positive(values["resistance"], "resistance")
    return _exact(values["voltage"], "voltage") / _positive(
        values["current"], "current"
    )


def series_resistance(resistances: Iterable) -> Fraction:
    """Sum of resistances in series, exact."""
    values = [_exact(value, f"resistance {index}")
              for index, value in enumerate(resistances)]
    if not values:
        raise CircuitError("series combination needs at least one resistor")
    if any(value < 0 for value in values):
        raise CircuitError("resistances cannot be negative")
    return sum(values, Fraction(0))


def parallel_resistance(resistances: Iterable) -> Fraction:
    """Reciprocal of the sum of reciprocals, exact."""
    values = [_positive(value, f"resistance {index}")
              for index, value in enumerate(resistances)]
    if not values:
        raise CircuitError("parallel combination needs at least one resistor")
    return 1 / sum((1 / value for value in values), Fraction(0))


def equivalent_resistance(groups: Iterable[Iterable]) -> Fraction:
    """A series of parallel groups: the usual ladder, exact."""
    group_values = [parallel_resistance(group) for group in groups]
    if not group_values:
        raise CircuitError("a network needs at least one group")
    return series_resistance(group_values)


def voltage_divider(input_voltage, upper, lower) -> Fraction:
    """Output across the lower resistor: ``Vin R2 / (R1 + R2)``, exact."""
    total = _positive(upper, "upper resistance") + _positive(lower, "lower resistance")
    return _exact(input_voltage, "input voltage") * _positive(lower, "lower") / total


def current_divider(total_current, branch, other) -> Fraction:
    """Current through one branch of two in parallel: ``I R_other/(R + R_other)``."""
    b = _positive(branch, "branch resistance")
    o = _positive(other, "other resistance")
    return _exact(total_current, "total current") * o / (b + o)


def thevenin_resistance(open_circuit_voltage, short_circuit_current) -> Fraction:
    """``Rth = Voc / Isc``, exact."""
    return _positive(open_circuit_voltage, "open-circuit voltage") / _positive(
        short_circuit_current, "short-circuit current"
    )


# --------------------------------------------------------------------------- #
# Power and energy
# --------------------------------------------------------------------------- #

def power_voltage_current(voltage_value, current_value) -> Fraction:
    return _exact(voltage_value, "voltage") * _exact(current_value, "current")


def power_current_resistance(current_value, resistance) -> Fraction:
    """``P = I² R``."""
    i = _exact(current_value, "current")
    return i * i * _exact(resistance, "resistance")


def power_voltage_resistance(voltage_value, resistance) -> Fraction:
    """``P = V² / R``."""
    v = _exact(voltage_value, "voltage")
    return v * v / _positive(resistance, "resistance")


def electrical_energy(power_value, seconds) -> Fraction:
    """``E = P t`` in joules."""
    duration = _exact(seconds, "time")
    if duration < 0:
        raise CircuitError("time cannot be negative")
    return _exact(power_value, "power") * duration


def energy_kwh(power_watts, hours) -> Fraction:
    """Energy in kilowatt-hours, exact (one kWh is 3.6 MJ exactly)."""
    return _exact(power_watts, "power") * _exact(hours, "hours") / 1000


# --------------------------------------------------------------------------- #
# Capacitors
# --------------------------------------------------------------------------- #

def capacitance_series(capacitances: Iterable) -> Fraction:
    """``1/C = 1/C1 + 1/C2 + ...``: the opposite rule to resistors."""
    values = [_positive(value, f"capacitance {index}")
              for index, value in enumerate(capacitances)]
    if not values:
        raise CircuitError("series capacitance needs at least one capacitor")
    return 1 / sum((1 / value for value in values), Fraction(0))


def capacitance_parallel(capacitances: Iterable) -> Fraction:
    values = [_exact(value, f"capacitance {index}")
              for index, value in enumerate(capacitances)]
    if not values:
        raise CircuitError("parallel capacitance needs at least one capacitor")
    if any(value <= 0 for value in values):
        raise CircuitError("capacitances must be positive")
    return sum(values, Fraction(0))


def charge(capacitance, voltage_value) -> Fraction:
    """``Q = C V``."""
    return _exact(capacitance, "capacitance") * _exact(voltage_value, "voltage")


def stored_capacitor_energy(capacitance, voltage_value) -> Fraction:
    """``E = C V² / 2``, exact."""
    c = _exact(capacitance, "capacitance")
    v = _exact(voltage_value, "voltage")
    return c * v * v / 2


def rc_time_constant(resistance, capacitance) -> Fraction:
    """``τ = R C``, exact; the transient itself is exponential."""
    return _exact(resistance, "resistance") * _exact(capacitance, "capacitance")


# --------------------------------------------------------------------------- #
# Mesh analysis
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MeshResult:
    """Loop currents of a planar network, with the residual of each equation."""

    currents: tuple[Fraction, ...]
    sources: tuple[Fraction, ...]
    resistance_matrix: tuple[tuple[Fraction, ...], ...]

    def loop_voltage_drops(self) -> tuple[Fraction, ...]:
        """``R i`` recomputed from the returned currents."""
        return tuple(
            sum((value * current for value, current in zip(row, self.currents)),
                Fraction(0))
            for row in self.resistance_matrix
        )

    def residuals(self) -> tuple[Fraction, ...]:
        """Each loop's drops minus its source; all zero for a correct solution."""
        return tuple(drop - source for drop, source
                     in zip(self.loop_voltage_drops(), self.sources))

    def is_consistent(self) -> bool:
        return all(residual == 0 for residual in self.residuals())

    def __str__(self) -> str:
        loops = ", ".join(f"i{k}={float(value):.6g} A"
                          for k, value in enumerate(self.currents))
        return f"mesh currents: {loops}"


def solve_mesh(
    resistance_matrix: Sequence[Sequence],
    sources: Sequence,
) -> MeshResult:
    """Solve ``R i = V`` for loop currents, exactly.

    ``resistance_matrix[k][j]`` is the resistance shared by loops ``k`` and ``j``
    (the diagonal is the loop's own total), and ``sources[k]`` is the voltage
    source driving loop ``k``. A singular matrix means the network is
    underdetermined - two loops that are really one - and raises rather than
    returning a plausible vector.
    """
    matrix = [[_exact(value, f"R[{k}][{j}]") for j, value in enumerate(row)]
              for k, row in enumerate(resistance_matrix)]
    if not matrix:
        raise CircuitError("a network needs at least one loop")
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise CircuitError("the resistance matrix must be square")
    if len(matrix) != width:
        raise CircuitError("the resistance matrix must be square")
    voltage_vector = [_exact(value, f"source {k}") for k, value in enumerate(sources)]
    if len(voltage_vector) != width:
        raise CircuitError("one source per loop is required")
    try:
        solution = solve(matrix, voltage_vector)
    except SingularMatrixError:
        raise CircuitError(
            "the network is singular: two loops are not independent"
        ) from None
    return MeshResult(
        currents=tuple(solution),
        sources=tuple(voltage_vector),
        resistance_matrix=tuple(tuple(row) for row in matrix),
    )


# --------------------------------------------------------------------------- #
# AC quantities that are not rational
# --------------------------------------------------------------------------- #

def capacitive_reactance(frequency, capacitance) -> InexactValue:
    """``Xc = 1/(2 π f C)`` - pi, therefore inexact."""
    f = _positive(frequency, "frequency")
    c = _positive(capacitance, "capacitance")
    magnitude = 1 / (math.tau * float(f * c))
    return InexactValue(
        f"1/(2*pi*{f}*{c})", Fraction(magnitude).limit_denominator(10 ** 9), "ohm"
    )


def inductive_reactance(frequency, inductance) -> InexactValue:
    """``Xl = 2 π f L``."""
    f = _positive(frequency, "frequency")
    l = _positive(inductance, "inductance")
    magnitude = math.tau * float(f * l)
    return InexactValue(
        f"2*pi*{f}*{l}", Fraction(magnitude).limit_denominator(10 ** 9), "ohm"
    )


def impedance_magnitude(resistance, reactance) -> InexactValue:
    """``|Z| = sqrt(R² + X²)``."""
    r = _exact(resistance, "resistance")
    x = _exact(reactance, "reactance")
    magnitude = math.hypot(float(r), float(x))
    return InexactValue(
        f"sqrt({r}^2+{x}^2)", Fraction(magnitude).limit_denominator(10 ** 9), "ohm"
    )


def resonant_frequency(inductance, capacitance) -> InexactValue:
    """``f0 = 1/(2 π sqrt(LC))``."""
    l = _positive(inductance, "inductance")
    c = _positive(capacitance, "capacitance")
    magnitude = 1 / (math.tau * math.sqrt(float(l * c)))
    return InexactValue(
        f"1/(2*pi*sqrt({l}*{c}))", Fraction(magnitude).limit_denominator(10 ** 9), "Hz"
    )
