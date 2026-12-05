"""Special relativity, split by whether a square root is involved.

Relativity looks like the least exact branch of physics and is in fact one of the
most exact, because ``c`` is exact by definition:

    E = mc²                   exact
    p = mv (non-relativistic)  exact
    u ⊕ v = (u+v)/(1+uv/c²)   exact
    s² = c²Δt² - Δx²          exact
    Δt' = γΔt                 inexact - γ contains a square root
    L' = L/γ                  inexact
    K = (γ-1)mc²              inexact

The exact group is large enough to carry the subject: the velocity-addition
formula, invariant intervals, rest energy, light travel time, and the energy
released in a mass defect are all rational operations on rational inputs. The
inexact group is exactly the set of quantities that need ``1/√(1-β²)``.

That split is also physically meaningful: a problem that only adds velocities or
converts mass to energy can be marked to the last digit, while one asking for a
dilated lifetime can only be marked to the precision of ``c`` - which is infinite,
since ``c`` is exact, and of the input speed, which is not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "C",
    "RelativityError",
    "Lorentz",
    "beta",
    "energy_from_momentum",
    "invariant_interval",
    "relativistic_kinetic_energy",
    "length_contraction",
    "light_travel_time",
    "lorentz_factor",
    "gamma_minus_one",
    "mass_defect_energy",
    "relativistic_momentum",
    "proper_interval",
    "rapidity",
    "relativistic_doppler",
    "rest_energy",
    "rest_energy_ev",
    "time_dilation",
    "total_energy",
    "velocity_addition",
]

#: Exact by definition, so no result built only from ``c`` and rationals is
#: approximate.
C = lookup("speed of light in vacuum").value


class RelativityError(ValueError):
    """A relativistic question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise RelativityError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise RelativityError(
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
            raise RelativityError(f"{where}: {value!r} is not exact") from None
    raise RelativityError(f"{where}: expected a number, got {type(value).__name__}")


def _speed(value, where: str = "speed") -> Fraction:
    """A speed that must be strictly below ``c``."""
    speed = _exact(value, where)
    if abs(speed) >= C:
        raise RelativityError(
            f"{where}: {speed} m/s is at or beyond c; only slower-than-light frames "
            "have a Lorentz factor"
        )
    return speed


def beta(speed) -> Fraction:
    """``β = v/c``, exact, and below 1 for any valid speed."""
    return _speed(speed) / C


def lorentz_factor(speed) -> InexactValue:
    """``γ = 1/√(1-β²)``, inexact because of the square root."""
    b = beta(speed)
    magnitude = 1 / math.sqrt(1 - float(b) ** 2)
    return InexactValue(f"1/sqrt(1-({b})^2)", Fraction(magnitude).limit_denominator(10 ** 12), "")


def time_dilation(proper_time, speed) -> InexactValue:
    """``Δt = γ Δt₀``: moving clocks run slow relative to the lab."""
    t0 = _exact(proper_time, "proper time")
    gamma = lorentz_factor(speed)
    return InexactValue(
        f"{t0}/sqrt(1-({beta(speed)})^2)",
        Fraction(t0 * gamma.approx).limit_denominator(10 ** 12),
        "s",
    )


def length_contraction(proper_length, speed) -> InexactValue:
    """``L = L₀/γ``: moving objects measure short."""
    length = _exact(proper_length, "proper length")
    b = beta(speed)
    magnitude = float(length) * math.sqrt(1 - float(b) ** 2)
    return InexactValue(
        f"{length}*sqrt(1-({b})^2)", Fraction(magnitude).limit_denominator(10 ** 12), "m"
    )


def rest_energy(mass) -> Fraction:
    """``E₀ = mc²`` in joules - exact, because ``c`` is exact."""
    return _exact(mass, "mass") * C * C


def rest_energy_ev(mass) -> Fraction:
    """Rest energy in electron volts, exact for the same reason."""
    charge = lookup("elementary charge").value
    return rest_energy(mass) / charge


def total_energy(mass, speed) -> InexactValue:
    """``E = γmc²``, inexact because of γ."""
    m = _exact(mass, "mass")
    gamma = lorentz_factor(speed)
    return InexactValue(
        f"{m}*{C}^2/sqrt(1-({beta(speed)})^2)",
        Fraction(gamma.approx * m * C * C).limit_denominator(10 ** 12),
        "J",
    )


def gamma_minus_one(b: Fraction) -> float:
    """``γ-1`` computed without cancellation: ``β²/(√(1-β²)(1+√(1-β²)))``.

    Forming ``γ`` and subtracting one loses every significant digit once β is
    small - at 1 m/s, ``γ-1`` is about 5.6e-18, and the subtraction returns zero.
    The rationalised form is algebraically identical and numerically usable, which
    is the difference between "the answer is tiny" and "the answer is zero".
    """
    value = float(b)
    root = math.sqrt(1 - value * value)
    return value * value / (root * (1 + root))


def relativistic_kinetic_energy(mass, speed) -> InexactValue:
    """``K = (γ-1)mc²``, inexact, computed in the cancellation-free form."""
    m = _exact(mass, "mass")
    b = beta(speed)
    factor = gamma_minus_one(b)
    return InexactValue(
        f"({m}*{C}^2)*(1/sqrt(1-({b})^2)-1)",
        Fraction(factor * m * C * C).limit_denominator(10 ** 12),
        "J",
    )


def relativistic_momentum(mass, speed) -> InexactValue:
    """``p = γmv``, inexact."""
    m = _exact(mass, "mass")
    v = _speed(speed)
    b = v / C
    factor = 1 / math.sqrt(1 - float(b) ** 2)
    return InexactValue(
        f"{m}*{v}/sqrt(1-({b})^2)",
        Fraction(factor * m * v).limit_denominator(10 ** 12),
        "kg m/s",
    )


def energy_from_momentum(mass, momentum_value) -> InexactValue:
    """``E = √(p²c² + m²c⁴)``, inexact."""
    m = _exact(mass, "mass")
    p = _exact(momentum_value, "momentum")
    magnitude = math.sqrt(float(p * p * C * C + m * m * C ** 4))
    return InexactValue(
        f"sqrt(({p}*{C})^2+({m}*{C}^2)^2)",
        Fraction(magnitude).limit_denominator(10 ** 12),
        "J",
    )


def velocity_addition(first_speed, second_speed) -> Fraction:
    """``u ⊕ v = (u+v)/(1+uv/c²)``, exact - and never reaching ``c``.

    This is the formula that makes the speed of light invariant: for any ``u`` and
    ``v`` below ``c`` the result is below ``c``, and for ``u = c`` it is ``c``.
    Being exact, it can be tested by the inequality rather than by agreement to
    some number of digits.
    """
    u = _exact(first_speed, "first speed")
    v = _exact(second_speed, "second speed")
    if abs(u) > C or abs(v) > C:
        raise RelativityError("no inertial observer moves faster than light")
    return (u + v) / (1 + u * v / (C * C))


@dataclass(frozen=True)
class Lorentz:
    """A Lorentz boost by ``β``, kept exact in its off-diagonal terms.

    ``γ`` itself is irrational, so the boost matrix cannot be exact. The class
    therefore stores ``β`` and exposes the factor separately, which lets a caller
    check the identities (``γ² - (γβ)² = 1``) to floating precision knowing
    exactly where the inexactness entered.
    """

    speed: Fraction

    def __post_init__(self) -> None:
        _speed(self.speed)

    def beta(self) -> Fraction:
        return self.speed / C

    def gamma(self) -> InexactValue:
        return lorentz_factor(self.speed)

    def gamma_beta(self) -> InexactValue:
        b = self.beta()
        magnitude = float(b) / math.sqrt(1 - float(b) ** 2)
        return InexactValue(f"({b})/sqrt(1-({b})^2)", Fraction(magnitude).limit_denominator(10 ** 12), "")

    def identity_residual(self) -> float:
        """``γ² - (γβ)² - 1``, which should be zero to floating precision."""
        return self.gamma().approx ** 2 - self.gamma_beta().approx ** 2 - 1


def invariant_interval(time_gap, space_gap) -> Fraction:
    """``s² = c²Δt² - Δx²``, exact.

    Called a *squared* interval on purpose: the interval itself needs a square
    root and is only comparable through this exact quantity.
    """
    dt = _exact(time_gap, "time gap")
    dx = _exact(space_gap, "space gap")
    return C * C * dt * dt - dx * dx


def proper_interval(time_gap, space_gap) -> InexactValue:
    """``√|s²|`` with its sign, since the interval can be spacelike."""
    squared = invariant_interval(time_gap, space_gap)
    magnitude = math.sqrt(abs(float(squared)))
    kind = "timelike" if squared > 0 else ("lightlike" if squared == 0 else "spacelike")
    return InexactValue(
        f"sqrt(|{squared}|) [{kind}]", Fraction(magnitude).limit_denominator(10 ** 12), "m"
    )


def light_travel_time(distance) -> Fraction:
    """``t = d/c``, exact."""
    return _exact(distance, "distance") / C


def mass_defect_energy(initial_mass, final_mass) -> Fraction:
    """Energy released when mass disappears: ``(m_i - m_f)c²``, exact."""
    return (_exact(initial_mass, "initial mass") - _exact(final_mass, "final mass")) * C * C


def rapidity(speed) -> InexactValue:
    """``η = artanh β``, inexact; rapidities add where velocities do not."""
    b = beta(speed)
    magnitude = math.atanh(float(b))
    return InexactValue(f"artanh({b})", Fraction(magnitude).limit_denominator(10 ** 12), "")


def relativistic_doppler(rest_frequency, speed, approaching: bool = True) -> InexactValue:
    """``f = f₀ √((1∓β)/(1±β))``, inexact."""
    f0 = _exact(rest_frequency, "frequency")
    b = beta(speed)
    sign = 1 if approaching else -1
    magnitude = float(f0) * math.sqrt((1 + sign * float(b)) / (1 - sign * float(b)))
    return InexactValue(
        f"{f0}*sqrt((1{'+' if approaching else '-'}{b})/(1{'-' if approaching else '+'}{b}))",
        Fraction(magnitude).limit_denominator(10 ** 12),
        "Hz",
    )
