"""Heat transfer: conduction, convection, radiation and calorimetry.

The three mechanisms split cleanly along exactness lines, which is a useful thing
for a student to see stated plainly:

    Q = k A ΔT / L          conduction, exact
    R = L/(kA)              thermal resistance, exact
    1/R_total = Σ 1/R_i     resistance networks, exact
    Q = h A ΔT              convection at a stated coefficient, exact
    Q = m c ΔT              sensible heat, exact
    Q = m L                 latent heat, exact
    T_mix = Σ m c T / Σ m c calorimetry, exact
    σ T^4                   radiation, inexact once σ is needed
    LMTD                    heat-exchanger logs, inexact

The radiation case is where this module earns its keep. The Stefan-Boltzmann
constant is **not** in ``physical_constants`` on purpose - it contains π⁵, so it
has no exact decimal value. Here it is *derived* from constants that are exact by
definition:

    σ = 2π⁵k⁴/(15h³c²)

with ``k``, ``h`` and ``c`` all exact since 2019. The derivation is the honest
route to σ: one rounding, at the point of use, instead of a table entry that
pretends to be exact.

Calorimetry is the exact mirror image. Mixing two substances and solving for the
final temperature is a linear equation with a rational answer, so it is returned
as a :class:`Fraction` - and this is exactly the calculation an exam question
asks for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "HeatTransferError",
    "OverallCoefficient",
    "calorimetry_mix_temperature",
    "conduction_rate",
    "convection_rate",
    "equilibrium_temperature_of_mixture",
    "heat_required",
    "latent_heat_energy",
    "lmtd",
    "net_radiation",
    "overall_u_value",
    "radiation_power",
    "resistance_parallel",
    "resistance_series",
    "sensible_heat",
    "stefan_boltzmann_constant",
    "thermal_diffusivity",
    "thermal_resistance_conduction",
    "thermal_resistance_convection",
    "time_to_heat",
]

#: Exact by definition in the current SI, so σ is a ratio of exact constants and
#: π⁵, and only the π⁵ makes it irrational.
K_B = lookup("Boltzmann constant").value
H_PLANCK = lookup("Planck constant").value
C_LIGHT = lookup("speed of light in vacuum").value


class HeatTransferError(ValueError):
    """A heat-transfer question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise HeatTransferError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise HeatTransferError(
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
            raise HeatTransferError(f"{where}: {value!r} is not exact") from None
    raise HeatTransferError(f"{where}: expected a number, got {type(value).__name__}")


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise HeatTransferError(f"{where}: must be positive")
    return result


def stefan_boltzmann_constant() -> InexactValue:
    """``σ = 2π⁵k⁴/(15h³c²)`` derived from exact constants, not looked up.

    The result is irrational only because of π⁵; every other factor is exact by
    definition, so the reported value is as good as a double allows and the
    derivation is visible.
    """
    exact_part = 2 * K_B ** 4 / (15 * H_PLANCK ** 3 * C_LIGHT ** 2)
    magnitude = math.pi ** 5 * float(exact_part)
    return InexactValue(
        "2*pi^5*k^4/(15*h^3*c^2)",
        Fraction(magnitude).limit_denominator(10 ** 12),
        "W/(m^2 K^4)",
    )


def conduction_rate(conductivity, area, temperature_difference, thickness) -> Fraction:
    """Fourier conduction ``Q/t = kAΔT/L``, exact."""
    return (
        _positive(conductivity, "conductivity")
        * _positive(area, "area")
        * _exact(temperature_difference, "temperature difference")
        / _positive(thickness, "thickness")
    )


def thermal_resistance_conduction(thickness, conductivity, area) -> Fraction:
    """``R = L/(kA)`` in K/W, exact."""
    return _positive(thickness, "thickness") / (
        _positive(conductivity, "conductivity") * _positive(area, "area")
    )


def thermal_resistance_convection(coefficient, area) -> Fraction:
    """``R = 1/(hA)`` in K/W, exact given the coefficient."""
    return 1 / (_positive(coefficient, "coefficient") * _positive(area, "area"))


def resistance_series(resistances) -> Fraction:
    """Thermal resistances in series add, exactly as electrical ones do."""
    values = [_positive(r, "resistance") for r in resistances]
    if not values:
        raise HeatTransferError("at least one resistance is required")
    return sum(values, Fraction(0))


def resistance_parallel(resistances) -> Fraction:
    """Parallel paths share the heat, so their conductances add."""
    values = [_positive(r, "resistance") for r in resistances]
    if not values:
        raise HeatTransferError("at least one resistance is required")
    return 1 / sum((1 / r for r in values), Fraction(0))


@dataclass(frozen=True)
class OverallCoefficient:
    """The overall heat-transfer coefficient through a layered wall.

    ``U = 1/(R_total A)``, where the resistances include the surface films. This
    is the quantity that makes a composite wall a single number, and it is exact
    whenever every layer's properties are.
    """

    resistances: tuple[Fraction, ...]
    area: Fraction

    def __post_init__(self) -> None:
        if not self.resistances:
            raise HeatTransferError("a wall needs at least one layer")
        if self.area <= 0:
            raise HeatTransferError("area must be positive")
        for r in self.resistances:
            if r <= 0:
                raise HeatTransferError("each resistance must be positive")

    def total_resistance(self) -> Fraction:
        return resistance_series(self.resistances)

    def u_value(self) -> Fraction:
        return 1 / (self.total_resistance() * self.area)

    def heat_flow(self, temperature_difference) -> Fraction:
        return _exact(temperature_difference, "temperature difference") / self.total_resistance()


def overall_u_value(resistances, area) -> Fraction:
    """Functional form of :class:`OverallCoefficient.u_value`."""
    return 1 / (resistance_series(resistances) * _positive(area, "area"))


def convection_rate(coefficient, area, temperature_difference) -> Fraction:
    """Newton's law of cooling ``Q/t = hAΔT``, exact given ``h``."""
    return (
        _positive(coefficient, "coefficient")
        * _positive(area, "area")
        * _exact(temperature_difference, "temperature difference")
    )


def radiation_power(emissivity, area, temperature) -> InexactValue:
    """``ε σ A T⁴``, inexact through σ."""
    eps = _exact(emissivity, "emissivity")
    if not 0 <= eps <= 1:
        raise HeatTransferError("emissivity lies between 0 and 1")
    a = _positive(area, "area")
    t = _positive(temperature, "temperature")
    sigma = stefan_boltzmann_constant().approx
    magnitude = eps * sigma * a * t ** 4
    return InexactValue(
        f"{eps}*sigma*{a}*{t}^4", Fraction(float(magnitude)).limit_denominator(10 ** 12), "W"
    )


def net_radiation(emissivity, area, object_temperature, surroundings_temperature) -> InexactValue:
    """Net radiated power to the surroundings: ``ε σ A (T⁴ - T_s⁴)``, inexact."""
    eps = _exact(emissivity, "emissivity")
    a = _positive(area, "area")
    t = _positive(object_temperature, "object temperature")
    ts = _positive(surroundings_temperature, "surroundings temperature")
    sigma = stefan_boltzmann_constant().approx
    magnitude = eps * sigma * a * (t ** 4 - ts ** 4)
    return InexactValue(
        f"{eps}*sigma*{a}*({t}^4-{ts}^4)",
        Fraction(float(magnitude)).limit_denominator(10 ** 12),
        "W",
    )


def sensible_heat(mass, specific_heat, temperature_change) -> Fraction:
    """``Q = mcΔT``, exact; the change may be negative for cooling."""
    return (
        _positive(mass, "mass")
        * _exact(specific_heat, "specific heat")
        * _exact(temperature_change, "temperature change")
    )


def latent_heat_energy(mass, latent_heat) -> Fraction:
    """``Q = mL``, exact; latent heat may be of fusion or vaporisation."""
    return _positive(mass, "mass") * _exact(latent_heat, "latent heat")


def heat_required(mass, specific_heat, temperature_change) -> Fraction:
    """Alias for :func:`sensible_heat` under the name exam questions use."""
    return sensible_heat(mass, specific_heat, temperature_change)


def calorimetry_mix_temperature(first_mass, first_heat, first_temperature,
                                second_mass, second_heat, second_temperature) -> Fraction:
    """Final temperature of two bodies in an insulated container, exact.

    Energy conservation gives a weighted mean of the temperatures, weighted by
    heat capacity - a linear equation whose solution is rational whenever the
    inputs are. The result is guaranteed to lie between the two starting
    temperatures, which is the check worth making.
    """
    c1 = _positive(first_mass, "first mass") * _positive(first_heat, "first specific heat")
    c2 = _positive(second_mass, "second mass") * _positive(second_heat, "second specific heat")
    t1 = _exact(first_temperature, "first temperature")
    t2 = _exact(second_temperature, "second temperature")
    return (c1 * t1 + c2 * t2) / (c1 + c2)


def equilibrium_temperature_of_mixture(*bodies) -> Fraction:
    """Weighted mean over any number of ``(mass, specific_heat, temperature)`` bodies."""
    if not bodies:
        raise HeatTransferError("at least one body is required")
    total_capacity = Fraction(0)
    total_energy = Fraction(0)
    for index, body in enumerate(bodies):
        try:
            mass, specific_heat, temperature = body
        except (TypeError, ValueError):
            raise HeatTransferError(
                f"body {index}: expected (mass, specific_heat, temperature)"
            ) from None
        capacity = _positive(mass, f"body {index} mass") * _positive(
            specific_heat, f"body {index} specific heat"
        )
        total_capacity += capacity
        total_energy += capacity * _exact(temperature, f"body {index} temperature")
    return total_energy / total_capacity


def time_to_heat(mass, specific_heat, temperature_change, power) -> Fraction:
    """How long a heater of the given power takes, exact."""
    energy = sensible_heat(mass, specific_heat, temperature_change)
    rate = _positive(power, "power")
    if energy == 0:
        return Fraction(0)
    if energy < 0:
        raise HeatTransferError("heating power cannot cool a body; the sign is wrong")
    return energy / rate


def thermal_diffusivity(conductivity, density, specific_heat) -> Fraction:
    """``α = k/(ρ c)``, exact."""
    return (
        _positive(conductivity, "conductivity")
        / (_positive(density, "density") * _positive(specific_heat, "specific heat"))
    )


def lmtd(hot_in, hot_out, cold_in, cold_out) -> InexactValue:
    """Log-mean temperature difference for a heat exchanger, inexact.

    Both ends must differ, and the two differences must have the same sign -
    a temperature cross is a physical impossibility in a simple exchanger, not a
    numerical inconvenience.
    """
    dh = _exact(hot_in, "hot inlet") - _exact(cold_out, "cold outlet")
    dc = _exact(hot_out, "hot outlet") - _exact(cold_in, "cold inlet")
    if dh == 0 or dc == 0:
        raise HeatTransferError("a zero terminal difference makes the mean undefined")
    if dh * dc < 0:
        raise HeatTransferError("the exchanger has a temperature cross")
    if dh == dc:
        return InexactValue(f"({dh}+{dc})/2", Fraction(dh), "K")
    magnitude = (float(dh) - float(dc)) / math.log(float(dh) / float(dc))
    return InexactValue(
        f"({dh}-{dc})/ln({dh}/{dc})", Fraction(magnitude).limit_denominator(10 ** 12), "K"
    )
