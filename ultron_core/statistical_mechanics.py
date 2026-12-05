"""Statistical mechanics: exact where the physics is algebraic.

The subject is introduced through exponentials - ``e^(-E/kT)``, partition
functions, Boltzmann factors - and every one of those is irrational. What
textbooks then do for a whole chapter is quadratic:

    ⟨E⟩ = (f/2) kT          equipartition, exact
    ⟨v²⟩ = 3kT/m            exact
    v_rms²/v_p² = 3/2       exact ratio, no square roots needed
    C_v = (f/2) R           exact, and it must match the gas-law result
    W = 2^N                 microstates of N two-state systems, exact

So this module keeps two families of functions apart on purpose:

* **exact** - equipartition energies, heat capacities, mean-square speeds,
  microstate counts, and ratios of squared speeds;
* **inexact** - anything that evaluates a Boltzmann factor, a partition function,
  a logarithm of a microstate count, or an actual speed rather than its square.

The ratio ``v_rms²/v_p² = 3/2`` is the clearest illustration: both speeds are
irrational, their ratio is not. A caller who asks for the ratio never touches a
square root.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "StatisticalMechanicsError",
    "TwoLevelSystem",
    "boltzmann_ratio",
    "degenerate_boltzmann_ratio",
    "equipartition_energy",
    "heat_capacity_from_degrees",
    "mean_speed_squared",
    "microstate_count",
    "most_probable_speed_squared",
    "partition_function",
    "planck_peak_wavelength",
    "rms_speed_squared",
    "speed_ratio_squared",
    "entropy_from_microstates",
    "entropy_of_two_state_system",
]

_K_B = lookup("Boltzmann constant").value
_H = lookup("Planck constant").value
_C = lookup("speed of light in vacuum").value
_R = lookup("molar gas constant").value


class StatisticalMechanicsError(ValueError):
    """A statistical-mechanics question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise StatisticalMechanicsError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise StatisticalMechanicsError(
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
            raise StatisticalMechanicsError(f"{where}: {value!r} is not exact") from None
    raise StatisticalMechanicsError(
        f"{where}: expected a number, got {type(value).__name__}"
    )


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise StatisticalMechanicsError(f"{where}: must be positive")
    return result


def equipartition_energy(degrees_of_freedom, temperature) -> Fraction:
    """``⟨E⟩ = (f/2) kT``, exact - ``k`` is exact by definition since 2019."""
    f = _positive(degrees_of_freedom, "degrees of freedom")
    t = _positive(temperature, "temperature")
    return f * _K_B * t / 2


def heat_capacity_from_degrees(degrees_of_freedom) -> Fraction:
    """``C_v = (f/2) R``, exact; the same result thermodynamics derives from cp - cv."""
    f = _positive(degrees_of_freedom, "degrees of freedom")
    return f * _R / 2


def rms_speed_squared(temperature, mass) -> Fraction:
    """``⟨v²⟩ = 3kT/m``, exact - the square of the rms speed, before the root."""
    return 3 * _K_B * _positive(temperature, "temperature") / _positive(mass, "mass")


def mean_speed_squared(temperature, mass) -> InexactValue:
    """``⟨v²⟩ = 3kT/m`` reported as a value; identical to the exact form above."""
    squared = rms_speed_squared(temperature, mass)
    return InexactValue(
        f"3*k*{temperature}/{mass}",
        Fraction(float(squared)).limit_denominator(10 ** 15),
        "m^2/s^2",
    )


def most_probable_speed_squared(temperature, mass) -> Fraction:
    """``v_p² = 2kT/m``, exact."""
    return 2 * _K_B * _positive(temperature, "temperature") / _positive(mass, "mass")


def speed_ratio_squared() -> Fraction:
    """``v_rms²/v_p² = 3/2`` for any ideal gas.

    Both speeds depend on temperature and mass, and both of those cancel - which
    is why this is a constant of the theory rather than a number to compute.
    """
    return Fraction(3, 2)


def microstate_count(two_state_systems) -> Fraction:
    """``W = 2^N`` for N independent two-state systems, exact."""
    if isinstance(two_state_systems, bool) or not isinstance(two_state_systems, int):
        raise StatisticalMechanicsError("the system count must be an integer")
    if two_state_systems < 0:
        raise StatisticalMechanicsError("the system count cannot be negative")
    return Fraction(2) ** two_state_systems


def entropy_from_microstates(count) -> InexactValue:
    """``S = k ln W``, inexact because of the logarithm."""
    w = _positive(count, "microstate count")
    magnitude = float(_K_B) * math.log(float(w))
    return InexactValue(
        f"k*ln({w})", Fraction(magnitude).limit_denominator(10 ** 24), "J/K"
    )


def entropy_of_two_state_system(systems) -> InexactValue:
    """``S = N k ln 2``, inexact; the entropy of N independent bits."""
    n = microstate_count(systems)
    magnitude = float(_K_B) * math.log(float(n))
    return InexactValue(
        f"k*ln(2^{int(systems)})", Fraction(magnitude).limit_denominator(10 ** 24), "J/K"
    )


def boltzmann_ratio(first_energy, second_energy, temperature) -> InexactValue:
    """``P₁/P₂ = e^(-(E₁-E₂)/kT)``, inexact."""
    e1 = _exact(first_energy, "first energy")
    e2 = _exact(second_energy, "second energy")
    t = _positive(temperature, "temperature")
    magnitude = math.exp(-float(e1 - e2) / (float(_K_B) * float(t)))
    return InexactValue(
        f"exp(-({e1}-{e2})/(k*{t}))",
        Fraction(magnitude).limit_denominator(10 ** 18),
        "",
    )


def degenerate_boltzmann_ratio(first_energy, first_degeneracy, second_energy,
                               second_degeneracy, temperature) -> InexactValue:
    """The same ratio weighted by degeneracies, inexact."""
    g1 = _positive(first_degeneracy, "first degeneracy")
    g2 = _positive(second_degeneracy, "second degeneracy")
    base = boltzmann_ratio(first_energy, second_energy, temperature)
    return InexactValue(
        f"({g1}/{g2})*{base.expression}",
        Fraction(float(g1) / float(g2) * base.approx).limit_denominator(10 ** 18),
        "",
    )


def partition_function(energies, temperature, degeneracies=None) -> InexactValue:
    """``Z = Σ g_i e^(-E_i/kT)``, inexact; the normaliser for every probability."""
    levels = [_exact(e, "level energy") for e in energies]
    if not levels:
        raise StatisticalMechanicsError("a partition function needs at least one level")
    if degeneracies is None:
        weights = [Fraction(1)] * len(levels)
    else:
        weights = [_positive(g, "degeneracy") for g in degeneracies]
        if len(weights) != len(levels):
            raise StatisticalMechanicsError("energies and degeneracies must pair up")
    t = _positive(temperature, "temperature")
    magnitude = sum(
        float(weight) * math.exp(-float(level) / (float(_K_B) * float(t)))
        for weight, level in zip(weights, levels)
    )
    return InexactValue(
        f"sum(g_i*exp(-E_i/(k*{t})))",
        Fraction(magnitude).limit_denominator(10 ** 18),
        "",
    )


def planck_peak_wavelength(temperature) -> InexactValue:
    """Wien's displacement law: ``λ_max = b/T`` with ``b`` derived, not looked up.

    ``b = hc/(k·x)`` where ``x ≈ 4.965114`` solves ``x = 5(1 - e^-x)``; that root
    is found by Newton iteration here, which is the only place in the module where
    a number is computed rather than evaluated.
    """
    t = _positive(temperature, "temperature")
    x = 4.965114231744276
    for _ in range(40):
        # f(x) = 5(1-e^-x) - x, f'(x) = 5e^-x - 1
        f = 5 * (1 - math.exp(-x)) - x
        derivative = 5 * math.exp(-x) - 1
        if derivative == 0:
            break
        x -= f / derivative
    b = float(_H) * float(_C) / (float(_K_B) * x)
    magnitude = b / float(t)
    return InexactValue(
        f"(h*c/(k*{Fraction(x).limit_denominator(10 ** 6)}))/{t}",
        Fraction(magnitude).limit_denominator(10 ** 18),
        "m",
    )


@dataclass(frozen=True)
class TwoLevelSystem:
    """A two-level system with an exact degeneracy and an inexact population ratio."""

    gap: Fraction
    upper_degeneracy: Fraction

    def __post_init__(self) -> None:
        if self.gap <= 0:
            raise StatisticalMechanicsError("the gap must be positive")
        if self.upper_degeneracy <= 0:
            raise StatisticalMechanicsError("the degeneracy must be positive")

    def population_ratio(self, temperature) -> InexactValue:
        """``N_upper/N_lower = g·e^(-gap/kT)``, inexact."""
        return degenerate_boltzmann_ratio(
            self.gap, self.upper_degeneracy, Fraction(0), Fraction(1), temperature
        )

    def is_inverted(self, temperature) -> bool:
        """Whether the upper population exceeds the lower - a comparison, not a value."""
        return self.population_ratio(temperature).as_float() > 1
