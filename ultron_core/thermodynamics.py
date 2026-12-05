"""Exact thermodynamics: ideal-gas state changes, cycles, and efficiencies.

Thermodynamics is checkable in a way most of chemistry is not, because its
bookkeeping is arithmetic: the first law is a conservation statement, a Carnot
efficiency is a ratio, and the ideal-gas law is an equation. What is *not*
rational is anything with a logarithm in it - isothermal work, entropy of
expansion - and those are returned as :class:`~ultron_core.mechanics.InexactValue`
carrying the exact ratio they came from.

The split, stated once:

* exact - temperatures, pressures, volumes, moles, heat capacities, work and heat
  for isobaric and isochoric processes, Carnot and heat-pump efficiencies, energy
  balances around a cycle, temperature conversions;
* inexact - isothermal and adiabatic work, entropy changes, anything with ``ln``.

A cycle's net energy must be zero. That is the strongest check available here and
the tests use it as the oracle: a sequence of steps that returns to its starting
state must sum to exactly zero heat minus work, with no tolerance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "CYCLE_TOLERANCE_NOTE",
    "R",
    "GasState",
    "Process",
    "ThermodynamicsError",
    "adiabatic_work",
    "carnot_efficiency",
    "celsius",
    "celsius_to_kelvin",
    "cycle_efficiency",
    "check_cycle",
    "cubic_expansion",
    "degrees_of_freedom_heat_capacity",
    "fahrenheit_to_celsius",
    "heat_pump_cop",
    "ideal_gas_pressure",
    "ideal_gas_temperature",
    "ideal_gas_volume",
    "isobaric_heat",
    "isobaric_work",
    "isochoric_heat",
    "isothermal_work",
    "kelvin",
    "moles_from_pvt",
    "refrigerator_cop",
    "stefan_boltzmann_power",
    "thermal_energy_change",
]

#: R is exact in SI (it is defined as N_A k_B, both exact), so gas arithmetic is
#: rational whenever the amounts are.
R = lookup("molar gas constant").value

#: The Stefan-Boltzmann constant is measured (it contains pi and h), so radiative
#: power is not rational; this note travels with anything that uses it.
CYCLE_TOLERANCE_NOTE = "cycles balance exactly; no tolerance is applied anywhere"


class ThermodynamicsError(ValueError):
    """A thermodynamic state or process is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise ThermodynamicsError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise ThermodynamicsError(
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
            raise ThermodynamicsError(f"{where}: {value!r} is not an exact number") from None
    raise ThermodynamicsError(f"{where}: expected a number, got {type(value).__name__}")


def kelvin(value) -> Fraction:
    """An absolute temperature in kelvin; must be non-negative."""
    temperature = _exact(value, "temperature")
    if temperature < 0:
        raise ThermodynamicsError("absolute temperature cannot be negative")
    return temperature


def celsius(value) -> Fraction:
    """Celsius to kelvin."""
    return kelvin(_exact(value, "temperature") + Fraction("273.15"))


def celsius_to_kelvin(value) -> Fraction:
    return celsius(value)


def fahrenheit_to_celsius(value) -> Fraction:
    """``(F - 32) * 5/9``, exact."""
    fahrenheit = _exact(value, "temperature")
    return (fahrenheit - 32) * Fraction(5, 9)


@dataclass(frozen=True)
class GasState:
    """An ideal-gas state: pressure (Pa), volume (m^3), moles, temperature (K)."""

    pressure: Fraction
    volume: Fraction
    moles: Fraction
    temperature: Fraction

    def __post_init__(self) -> None:
        if self.pressure <= 0 or self.volume <= 0 or self.moles <= 0:
            raise ThermodynamicsError("pressure, volume and moles must be positive")
        if self.temperature <= 0:
            raise ThermodynamicsError("temperature must be positive in kelvin")
        # The state must satisfy the ideal-gas law, which is the whole point of
        # calling it a state: an inconsistent triple is rejected on construction.
        expected = self.moles * R * self.temperature / self.volume
        if expected != self.pressure:
            raise ThermodynamicsError(
                f"state is not consistent with PV = nRT: expected P = {expected}, "
                f"got {self.pressure}"
            )

    @classmethod
    def from_parts(cls, *, pressure=None, volume=None, moles=None, temperature=None):
        """Fill in whichever of P, V, n, T is missing."""
        known = {"pressure": pressure, "volume": volume, "moles": moles,
                 "temperature": temperature}
        missing = [name for name, value in known.items() if value is None]
        if len(missing) != 1:
            raise ThermodynamicsError(
                f"exactly one of P, V, n, T must be omitted; missing {missing}"
            )
        values = {
            name: (_exact(value, name) if value is not None else None)
            for name, value in known.items()
        }
        if values["temperature"] is not None:
            values["temperature"] = kelvin(values["temperature"])
        target = missing[0]
        if target == "pressure":
            values["pressure"] = (values["moles"] * R * values["temperature"]
                                  / values["volume"])
        elif target == "volume":
            values["volume"] = (values["moles"] * R * values["temperature"]
                                / values["pressure"])
        elif target == "moles":
            values["moles"] = (values["pressure"] * values["volume"]
                               / (R * values["temperature"]))
        else:
            values["temperature"] = (values["pressure"] * values["volume"]
                                     / (values["moles"] * R))
        return cls(**values)

    def isothermal(self, volume: Fraction) -> "GasState":
        """Another state at the same temperature."""
        return GasState.from_parts(moles=self.moles, temperature=self.temperature,
                                   volume=_exact(volume, "volume"))

    def isobaric(self, temperature: Fraction) -> "GasState":
        return GasState.from_parts(moles=self.moles, pressure=self.pressure,
                                   temperature=kelvin(temperature))

    def __str__(self) -> str:
        return (f"P={float(self.pressure):.6g} Pa, V={float(self.volume):.6g} m^3, "
                f"n={float(self.moles):.6g} mol, T={float(self.temperature):.6g} K")


def ideal_gas_pressure(moles, volume, temperature) -> Fraction:
    """``P = nRT/V``."""
    n = _exact(moles, "moles")
    v = _exact(volume, "volume")
    t = kelvin(temperature)
    if v <= 0 or n <= 0:
        raise ThermodynamicsError("moles and volume must be positive")
    return n * R * t / v


def ideal_gas_volume(moles, pressure, temperature) -> Fraction:
    n = _exact(moles, "moles")
    p = _exact(pressure, "pressure")
    t = kelvin(temperature)
    if p <= 0:
        raise ThermodynamicsError("pressure must be positive")
    return n * R * t / p


def ideal_gas_temperature(pressure, volume, moles) -> Fraction:
    p = _exact(pressure, "pressure")
    v = _exact(volume, "volume")
    n = _exact(moles, "moles")
    if n <= 0:
        raise ThermodynamicsError("moles must be positive")
    return p * v / (n * R)


def moles_from_pvt(pressure, volume, temperature) -> Fraction:
    return _exact(pressure, "pressure") * _exact(volume, "volume") / (
        R * kelvin(temperature)
    )


def degrees_of_freedom_heat_capacity(degrees: int) -> tuple[Fraction, Fraction]:
    """``(Cv, Cp)`` for an ideal gas with ``degrees`` of freedom, exact.

    Monatomic gases have 3, diatomic 5 at ordinary temperatures, polyatomic 6.
    ``Cp - Cv = R`` must hold, and it does because both come from the same R.
    """
    if isinstance(degrees, bool) or not isinstance(degrees, int):
        raise ThermodynamicsError("degrees of freedom must be an int")
    if degrees < 1 or degrees > 12:
        raise ThermodynamicsError("degrees of freedom must lie in 1..12")
    cv = Fraction(degrees, 2) * R
    return cv, cv + R


def isobaric_work(moles, temperature_change) -> Fraction:
    """``W = n R ΔT``: expansion work at constant pressure, exact."""
    n = _exact(moles, "moles")
    delta = _exact(temperature_change, "temperature change")
    return n * R * delta


def isobaric_heat(moles, temperature_change, *, degrees: int = 5) -> Fraction:
    """``Q = n Cp ΔT``, exact."""
    _, cp = degrees_of_freedom_heat_capacity(degrees)
    return _exact(moles, "moles") * cp * _exact(temperature_change, "temperature change")


def isochoric_heat(moles, temperature_change, *, degrees: int = 5) -> Fraction:
    """``Q = n Cv ΔT`` at constant volume, exact."""
    cv, _ = degrees_of_freedom_heat_capacity(degrees)
    return _exact(moles, "moles") * cv * _exact(temperature_change, "temperature change")


def thermal_energy_change(heat, work_done) -> Fraction:
    """First law: ``ΔU = Q - W`` with ``W`` the work done *by* the gas."""
    return _exact(heat, "heat") - _exact(work_done, "work")


def isothermal_work(moles, temperature, volume_ratio) -> InexactValue:
    """``W = n R T ln(V2/V1)`` - irrational whenever the ratio is not 1."""
    n = _exact(moles, "moles")
    t = kelvin(temperature)
    ratio = _exact(volume_ratio, "volume ratio")
    if ratio <= 0:
        raise ThermodynamicsError("volume ratio must be positive")
    exact_part = n * R * t
    if ratio == 1:
        return InexactValue("0", Fraction(0), "J")
    approximate = Fraction(
        float(exact_part) * math.log(float(ratio))
    ).limit_denominator(10 ** 12)
    return InexactValue(f"n*R*T*ln({ratio})", approximate, "J")


def adiabatic_work(moles, initial_temperature, final_temperature, *, degrees: int = 5):
    """``W = n Cv (T1 - T2)`` for a reversible adiabatic expansion, exact."""
    cv, _ = degrees_of_freedom_heat_capacity(degrees)
    n = _exact(moles, "moles")
    t1 = kelvin(initial_temperature)
    t2 = kelvin(final_temperature)
    return n * cv * (t1 - t2)


def carnot_efficiency(hot, cold) -> Fraction:
    """``1 - Tc/Th``, exact, and rejected when the temperatures are impossible."""
    hot_k = kelvin(hot)
    cold_k = kelvin(cold)
    if hot_k == 0:
        raise ThermodynamicsError("hot reservoir must be above absolute zero")
    if cold_k > hot_k:
        raise ThermodynamicsError("cold reservoir cannot exceed the hot one")
    return 1 - cold_k / hot_k


def heat_pump_cop(hot, cold) -> Fraction:
    """Coefficient of performance for heating: ``Th / (Th - Tc)``, exact."""
    hot_k = kelvin(hot)
    cold_k = kelvin(cold)
    if hot_k <= cold_k:
        raise ThermodynamicsError("hot reservoir must exceed the cold one")
    return hot_k / (hot_k - cold_k)


def refrigerator_cop(hot, cold) -> Fraction:
    """Coefficient of performance for cooling: ``Tc / (Th - Tc)``, exact."""
    hot_k = kelvin(hot)
    cold_k = kelvin(cold)
    if hot_k <= cold_k:
        raise ThermodynamicsError("hot reservoir must exceed the cold one")
    return cold_k / (hot_k - cold_k)


@dataclass(frozen=True)
class Process:
    """One step of a cycle: heat absorbed and work done by the gas."""

    name: str
    heat: Fraction
    work: Fraction

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ThermodynamicsError("a process needs a name")

    @property
    def energy_change(self) -> Fraction:
        return self.heat - self.work


def check_cycle(steps: Iterable[Process]) -> bool:
    """True when a sequence of steps returns the gas to its starting energy.

    A complete cycle has ``ΔU = 0``, so the total heat absorbed must equal the
    total work done. This is the conservation check available to a system with no
    state variables modelled, and it is exact.
    """
    steps = list(steps)
    if not steps:
        raise ThermodynamicsError("a cycle needs at least one step")
    net_heat = sum((step.heat for step in steps), Fraction(0))
    net_work = sum((step.work for step in steps), Fraction(0))
    return net_heat == net_work


def cycle_efficiency(steps: Sequence[Process]) -> Fraction:
    """``W_net / Q_in`` over a cycle, exact; raises if no heat is absorbed."""
    net_work = sum((step.work for step in steps), Fraction(0))
    heat_in = sum((step.heat for step in steps if step.heat > 0), Fraction(0))
    if heat_in <= 0:
        raise ThermodynamicsError("the cycle absorbs no heat, so efficiency is undefined")
    return net_work / heat_in


def cubic_expansion(initial_length, coefficient, temperature_change) -> Fraction:
    """Linear expansion ``ΔL = α L ΔT``, exact. Volume follows as ``3α`` to first order."""
    length = _exact(initial_length, "initial length")
    alpha = _exact(coefficient, "expansion coefficient")
    delta = _exact(temperature_change, "temperature change")
    return length * alpha * delta


def stefan_boltzmann_power(area, temperature, emissivity=1) -> InexactValue:
    """Radiated power ``ε σ A T^4``.

    The Stefan-Boltzmann constant contains pi, so this cannot be rational; the
    value is computed from the published constant and reported as inexact.
    """
    sigma = _sigma()
    area_value = _exact(area, "area")
    temperature_value = kelvin(temperature)
    epsilon = _exact(emissivity, "emissivity")
    if area_value <= 0:
        raise ThermodynamicsError("area must be positive")
    magnitude = epsilon * sigma * area_value * temperature_value ** 4
    return InexactValue(
        "eps*sigma*A*T^4", Fraction(float(magnitude)).limit_denominator(10 ** 12), "W"
    )


def _sigma() -> Fraction:
    """The Stefan-Boltzmann constant, derived rather than looked up.

    It is absent from the constants table because it contains pi^5 and therefore
    has no exact value; computing it here from k, h and c (all exact by
    definition) puts the single rounding at the point of use. Returning zero when
    the table lacked it - which this used to do - silently turned every radiated
    power into zero.
    """
    from .heat_transfer import stefan_boltzmann_constant

    return stefan_boltzmann_constant().approx
    return True
