"""Magnetism and induction, with the exact/inexact line drawn at ``μ₀``.

``μ₀`` is measured and contains no π in the modern SI (it was redefined so that
``μ₀ = 4π × 10⁻⁷`` is no longer exact). The formulas split accordingly:

    F = qvB              exact
    F = BIL              exact
    Φ = BA               exact
    emf = -N ΔΦ/Δt       exact
    V_s/V_p = N_s/N_p    exact
    L = NΦ/I             exact
    τ = L/R              exact
    B = μ₀I/(2πr)        inexact - π in the denominator
    Z = √(R² + X²)       inexact - square root
    P = V I cos φ        inexact whenever cos φ is

So a transformer ratio, a flux, an induced emf, a solenoid's inductance and an RL
time constant are all rational and checkable to the last digit. A field strength
around a wire is not, and the module says which is which by return type.

The induction functions take care to report the *magnitude* of an emf and, where
it matters, the direction as a separate field, because Lenz's law is a statement
about sign and a sign error is the most common mistake in the topic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "InducedEmf",
    "MagnetismError",
    "Transformer",
    "ac_power",
    "average_power_factor_corrected",
    "b_field_straight_wire",
    "b_field_solenoid",
    "capacitive_reactance_ac",
    "emf_motional",
    "force_on_current",
    "force_on_charge",
    "impedance",
    "induced_emf",
    "inductive_reactance_ac",
    "magnetic_energy",
    "magnetic_flux",
    "mutual_inductance_from_flux",
    "power_factor",
    "resonance_frequency_hz",
    "solenoid_inductance",
    "time_constant_rl",
    "transformer_current",
    "transformer_voltage",
]

MU_0 = lookup("vacuum permeability").value


class MagnetismError(ValueError):
    """A magnetic question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise MagnetismError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise MagnetismError(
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
            raise MagnetismError(f"{where}: {value!r} is not exact") from None
    raise MagnetismError(f"{where}: expected a number, got {type(value).__name__}")


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise MagnetismError(f"{where}: must be positive")
    return result


def force_on_charge(charge_value, speed, field_strength) -> Fraction:
    """``F = qvB`` for a charge moving perpendicular to the field, exact."""
    return (
        abs(_exact(charge_value, "charge"))
        * _positive(speed, "speed")
        * _positive(field_strength, "field strength")
    )


def force_on_current(current_value, length, field_strength) -> Fraction:
    """``F = BIL`` for a wire perpendicular to the field, exact."""
    return (
        _positive(current_value, "current")
        * _positive(length, "length")
        * _positive(field_strength, "field strength")
    )


def b_field_straight_wire(current_value, distance) -> InexactValue:
    """``B = μ₀I/(2πr)`` around a long straight wire - π makes it inexact."""
    i = _positive(current_value, "current")
    r = _positive(distance, "distance")
    magnitude = float(MU_0) * float(i) / (2 * math.pi * float(r))
    return InexactValue(
        f"mu0*{i}/(2*pi*{r})", Fraction(magnitude).limit_denominator(10 ** 12), "T"
    )


def b_field_solenoid(current_value, turns, length) -> InexactValue:
    """``B = μ₀nI`` with ``n = N/L``, inexact for the same reason."""
    i = _positive(current_value, "current")
    n = _positive(turns, "turns") / _positive(length, "length")
    magnitude = float(MU_0) * float(n) * float(i)
    return InexactValue(
        f"mu0*({turns}/{length})*{i}", Fraction(magnitude).limit_denominator(10 ** 12), "T"
    )


def magnetic_flux(field_strength, area, angle_degrees=90) -> Fraction:
    """``Φ = BA cos θ``, exact when ``cos θ`` is rational.

    Accepts 0, 60, 90 and 180 degrees - the angles whose cosines are rational -
    and refuses the rest rather than quietly substituting a float.
    """
    b = _exact(field_strength, "field strength")
    a = _exact(area, "area")
    cosines = {0: Fraction(1), 60: Fraction(1, 2), 90: Fraction(0), 180: Fraction(-1)}
    if angle_degrees not in cosines:
        raise MagnetismError(
            f"angle {angle_degrees} degrees has an irrational cosine; use 0, 60, 90 or 180"
        )
    return b * a * cosines[angle_degrees]


@dataclass(frozen=True)
class InducedEmf:
    """An induced emf with its sign, where the sign encodes Lenz's law."""

    magnitude: Fraction
    direction: str

    def __str__(self) -> str:
        return f"{self.magnitude} V ({self.direction})"


def induced_emf(turns, initial_flux, final_flux, time, increasing_direction="clockwise") -> InducedEmf:
    """``emf = -N ΔΦ/Δt``.

    The reported direction is the one that *opposes* the change: if flux
    increases in the stated direction, the induced current circulates the other
    way. Returning this as data rather than a comment is what lets a test check
    Lenz's law instead of a number.
    """
    n = _positive(turns, "turns")
    dt = _positive(time, "time")
    change = _exact(final_flux, "final flux") - _exact(initial_flux, "initial flux")
    if change == 0:
        raise MagnetismError("no flux change, so no induced emf")
    magnitude = abs(n * change / dt)
    opposed = (
        "counterclockwise" if increasing_direction == "clockwise" else "clockwise"
    )
    return InducedEmf(magnitude, opposed if change > 0 else increasing_direction)


def emf_motional(field_strength, length, speed) -> Fraction:
    """``emf = Bℓv`` for a rod moving perpendicular to the field, exact."""
    return (
        _exact(field_strength, "field strength")
        * _positive(length, "length")
        * _positive(speed, "speed")
    )


def solenoid_inductance(turns, area, length) -> InexactValue:
    """``L = μ₀N²A/ℓ``, inexact because ``μ₀`` is measured."""
    n = _positive(turns, "turns")
    a = _positive(area, "area")
    ell = _positive(length, "length")
    magnitude = float(MU_0 * n * n * a / ell)
    return InexactValue(
        f"mu0*{n}^2*{a}/{ell}", Fraction(magnitude).limit_denominator(10 ** 15), "H"
    )


def mutual_inductance_from_flux(turns, flux, current_value) -> Fraction:
    """``L = NΦ/I``, exact - the definition, with no measured constant in it."""
    return _positive(turns, "turns") * _exact(flux, "flux") / _positive(current_value, "current")


def magnetic_energy(inductance, current_value) -> Fraction:
    """``U = ½LI²``, exact."""
    return _exact(inductance, "inductance") * _positive(current_value, "current") ** 2 / 2


def time_constant_rl(inductance, resistance) -> Fraction:
    """``τ = L/R``, exact."""
    return _exact(inductance, "inductance") / _positive(resistance, "resistance")


@dataclass(frozen=True)
class Transformer:
    """An ideal transformer, where everything is a ratio of turns."""

    primary_turns: Fraction
    secondary_turns: Fraction
    primary_voltage: Fraction

    def __post_init__(self) -> None:
        if self.primary_turns <= 0 or self.secondary_turns <= 0:
            raise MagnetismError("turns counts must be positive")
        if self.primary_voltage <= 0:
            raise MagnetismError("primary voltage must be positive")

    def ratio(self) -> Fraction:
        return self.secondary_turns / self.primary_turns

    def secondary_voltage(self) -> Fraction:
        """``V_s = V_p N_s/N_p``, exact."""
        return self.primary_voltage * self.ratio()

    def secondary_current(self, primary_current) -> Fraction:
        """Ideal transformer conserves power: ``I_s = I_p V_p/V_s``, exact."""
        power = self.primary_voltage * _positive(primary_current, "primary current")
        return power / self.secondary_voltage()

    def step_up(self) -> bool:
        return self.secondary_turns > self.primary_turns


def transformer_voltage(primary_voltage, primary_turns, secondary_turns) -> Fraction:
    """The bare turn ratio, for callers who do not want a dataclass."""
    return (
        _positive(primary_voltage, "primary voltage")
        * _exact(secondary_turns, "secondary turns")
        / _positive(primary_turns, "primary turns")
    )


def transformer_current(primary_current, primary_turns, secondary_turns) -> Fraction:
    """Ideal current ratio, the inverse of the voltage ratio, exact."""
    return (
        _positive(primary_current, "primary current")
        * _positive(primary_turns, "primary turns")
        / _positive(secondary_turns, "secondary turns")
    )


def inductive_reactance_ac(frequency, inductance) -> InexactValue:
    """``X_L = 2πfL``, inexact."""
    f = _positive(frequency, "frequency")
    ell = _positive(inductance, "inductance")
    return InexactValue(
        f"2*pi*{f}*{ell}", Fraction(2 * math.pi * float(f) * float(ell)).limit_denominator(10 ** 12), "ohm"
    )


def capacitive_reactance_ac(frequency, capacitance) -> InexactValue:
    """``X_C = 1/(2πfC)``, inexact."""
    f = _positive(frequency, "frequency")
    c = _positive(capacitance, "capacitance")
    magnitude = 1 / (2 * math.pi * float(f) * float(c))
    return InexactValue(
        f"1/(2*pi*{f}*{c})", Fraction(magnitude).limit_denominator(10 ** 12), "ohm"
    )


def impedance(resistance, reactance) -> InexactValue:
    """``Z = √(R² + X²)``, inexact because of the square root."""
    r = _exact(resistance, "resistance")
    x = _exact(reactance, "reactance")
    magnitude = math.hypot(float(r), float(x))
    return InexactValue(
        f"sqrt({r}^2+{x}^2)", Fraction(magnitude).limit_denominator(10 ** 12), "ohm"
    )


def power_factor(resistance, reactance) -> InexactValue:
    """``cos φ = R/Z``, inexact."""
    r = _exact(resistance, "resistance")
    x = _exact(reactance, "reactance")
    magnitude = float(r) / math.hypot(float(r), float(x))
    return InexactValue(
        f"{r}/sqrt({r}^2+{x}^2)", Fraction(magnitude).limit_denominator(10 ** 12), ""
    )


def ac_power(voltage_rms, current_rms, resistance, reactance) -> InexactValue:
    """Real power ``P = V I cos φ``, inexact through ``cos φ``."""
    v = _positive(voltage_rms, "voltage")
    i = _positive(current_rms, "current")
    factor = power_factor(resistance, reactance)
    return InexactValue(
        f"{v}*{i}*{factor.expression}",
        Fraction(v * i * factor.approx).limit_denominator(10 ** 12),
        "W",
    )


def average_power_factor_corrected(voltage_rms, current_rms, resistance, reactance, corrected_reactance) -> InexactValue:
    """Real power after power-factor correction, for comparison with the before case."""
    v = _positive(voltage_rms, "voltage")
    i = _positive(current_rms, "current")
    factor = power_factor(resistance, corrected_reactance)
    return InexactValue(
        f"{v}*{i}*{factor.expression}",
        Fraction(v * i * factor.approx).limit_denominator(10 ** 12),
        "W",
    )


def resonance_frequency_hz(inductance, capacitance) -> InexactValue:
    """``f = 1/(2π√(LC))``, inexact twice over."""
    ell = _positive(inductance, "inductance")
    c = _positive(capacitance, "capacitance")
    magnitude = 1 / (2 * math.pi * math.sqrt(float(ell) * float(c)))
    return InexactValue(
        f"1/(2*pi*sqrt({ell}*{c}))", Fraction(magnitude).limit_denominator(10 ** 12), "Hz"
    )
