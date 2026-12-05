"""Electrostatic fields and energies, with one measured constant made explicit.

Every formula here contains ``ε₀``, the vacuum permittivity, which is a
*measured* constant. That does not stop the arithmetic being exact: ``ε₀`` is
stored as an exact rational approximation of its measured value, and the products,
quotients and squares that follow are exact rational operations on that number.

The distinction that matters is where π enters. ``k = 1/(4πε₀)`` is irrational and
so are force, field and potential; but ``Q/ε₀`` (flux), ``ε₀ A / d``
(capacitance), ``E d`` (voltage), ``ε₀ E²/2`` (energy density) and ``C V²/2``
are rational. Those are returned as :class:`~fractions.Fraction`, the others as
:class:`~ultron_core.mechanics.InexactValue` carrying the exact inputs.

So a caller can tell at a glance whether a number they received could have been
wrong by rounding, or only by measurement.
"""

from __future__ import annotations

import math
from fractions import Fraction

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "EPSILON_0_IS_MEASURED",
    "ElectrostaticsError",
    "capacitance_parallel_plate",
    "coulomb_force",
    "electric_field",
    "electric_flux",
    "electric_potential",
    "energy_density",
    "field_from_uniform",
    "force_from_field",
    "parallel_plate_energy_density",
    "plate_charge",
    "potential_energy",
    "potential_from_work",
    "voltage_across",
    "work_to_move",
]

#: ε₀ in F/m, as an exact rational approximation of the measured value. Every
#: result that uses it inherits that measurement, which is why this flag exists
#: rather than a comment nobody reads.
EPSILON_0_IS_MEASURED = True

EPSILON_0 = lookup("vacuum permittivity").value


class ElectrostaticsError(ValueError):
    """An electrostatic question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise ElectrostaticsError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise ElectrostaticsError(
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
            raise ElectrostaticsError(f"{where}: {value!r} is not exact") from None
    raise ElectrostaticsError(f"{where}: expected a number, got {type(value).__name__}")


def _distance(value, where: str = "distance") -> Fraction:
    result = _exact(value, where)
    if result == 0:
        raise ElectrostaticsError(f"{where}: a zero separation is singular")
    return result


def _inexact(expression: str, magnitude: float, unit: str) -> InexactValue:
    return InexactValue(expression, Fraction(magnitude).limit_denominator(10 ** 12), unit)


def coulomb_force(first_charge, second_charge, separation) -> InexactValue:
    """``F = q1 q2 / (4 π ε₀ r²)`` - π makes this irrational."""
    q1 = _exact(first_charge, "first charge")
    q2 = _exact(second_charge, "second charge")
    r = _distance(separation)
    magnitude = float(q1 * q2) / (4 * math.pi * float(EPSILON_0) * float(r) ** 2)
    return _inexact(f"{q1}*{q2}/(4*pi*eps0*{r}^2)", magnitude, "N")


def electric_field(charge_value, separation) -> InexactValue:
    """``E = q / (4 π ε₀ r²)``."""
    q = _exact(charge_value, "charge")
    r = _distance(separation)
    magnitude = float(q) / (4 * math.pi * float(EPSILON_0) * float(r) ** 2)
    return _inexact(f"{q}/(4*pi*eps0*{r}^2)", magnitude, "V/m")


def electric_potential(charge_value, separation) -> InexactValue:
    """``V = q / (4 π ε₀ r)``."""
    q = _exact(charge_value, "charge")
    r = _distance(separation)
    magnitude = float(q) / (4 * math.pi * float(EPSILON_0) * float(r))
    return _inexact(f"{q}/(4*pi*eps0*{r})", magnitude, "V")


def potential_energy(first_charge, second_charge, separation) -> InexactValue:
    """``U = q1 q2 / (4 π ε₀ r)``."""
    q1 = _exact(first_charge, "first charge")
    q2 = _exact(second_charge, "second charge")
    r = _distance(separation)
    magnitude = float(q1 * q2) / (4 * math.pi * float(EPSILON_0) * float(r))
    return _inexact(f"{q1}*{q2}/(4*pi*eps0*{r})", magnitude, "J")


def electric_flux(enclosed_charge) -> Fraction:
    """Gauss's law: ``Φ = Q/ε₀``, exact - no π survives the division."""
    return _exact(enclosed_charge, "enclosed charge") / EPSILON_0


def capacitance_parallel_plate(area, separation) -> Fraction:
    """``C = ε₀ A / d``, exact."""
    a = _exact(area, "area")
    d = _distance(separation, "separation")
    if a <= 0:
        raise ElectrostaticsError("area must be positive")
    return EPSILON_0 * a / d


def plate_charge(capacitance, voltage_value) -> Fraction:
    """``Q = C V``, exact."""
    return _exact(capacitance, "capacitance") * _exact(voltage_value, "voltage")


def energy_density(field_strength) -> Fraction:
    """``u = ε₀ E² / 2``, exact."""
    e = _exact(field_strength, "field strength")
    return EPSILON_0 * e * e / 2


def parallel_plate_energy_density(capacitance, voltage_value, volume) -> Fraction:
    """Energy per unit volume from a capacitor, exact.

    An independent route to the same quantity as :func:`energy_density`, which is
    what makes the two checkable against each other.
    """
    c = _exact(capacitance, "capacitance")
    v = _exact(voltage_value, "voltage")
    vol = _exact(volume, "volume")
    if vol <= 0:
        raise ElectrostaticsError("volume must be positive")
    return c * v * v / (2 * vol)


def voltage_across(field_strength, separation) -> Fraction:
    """Uniform field: ``V = E d``, exact."""
    return _exact(field_strength, "field strength") * _exact(separation, "separation")


def field_from_uniform(voltage_value, separation) -> Fraction:
    """``E = V / d``, exact."""
    d = _distance(separation, "separation")
    return _exact(voltage_value, "voltage") / d


def force_from_field(charge_value, field_strength) -> Fraction:
    """``F = q E``, exact - the force magnitude, not its direction."""
    return _exact(charge_value, "charge") * _exact(field_strength, "field strength")


def work_to_move(charge_value, potential_difference) -> Fraction:
    """``W = q ΔV``, exact."""
    return _exact(charge_value, "charge") * _exact(potential_difference, "potential difference")


def potential_from_work(work_value, charge_value) -> Fraction:
    """``ΔV = W / q``."""
    q = _exact(charge_value, "charge")
    if q == 0:
        raise ElectrostaticsError("a zero charge carries no potential difference")
    return _exact(work_value, "work") / q
