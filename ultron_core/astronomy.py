"""Orbital mechanics and stellar arithmetic, exact where the geometry is.

Kepler's third law is a proportion, and proportions are exact:

    T₁² / a₁³ = T₂² / a₂³     exact, the constant cancels
    d = 1/p  parsecs          exact (parallax in arcseconds)
    v² = GM(2/r - 1/a)        exact before the square root
    synodic period            exact reciprocal difference
    r_s = 2GM/c²              exact (G is measured, c is not)
    1 ly = c × 365.25 d       exact, since the second and the light-second are

and where it is not exact:

    T = 2π√(a³/GM)            π, √ and a measured G
    v_esc = √(2GM/r)          square root
    m - M = 5 log₁₀(d/10)     logarithm
    flux ratio for 1 magnitude irrational (100^(1/5))

The pattern is worth naming: *ratios* between two orbits are exact even when
neither period is, because every irrational factor cancels. This module therefore
offers the ratio forms as first-class functions - :func:`kepler_ratio_check`,
:func:`period_ratio_squared`, :func:`synodic_period` - instead of forcing a
caller to subtract two floats and hope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "AU_IN_METRES",
    "AstronomyError",
    "Orbit",
    "circular_orbital_speed",
    "distance_modulus",
    "escape_speed",
    "flux_ratio_exact",
    "flux_ratio_for_magnitudes",
    "kepler_ratio_check",
    "light_year_in_metres",
    "orbital_period",
    "parallax_distance_parsecs",
    "period_ratio_squared",
    "schwarzschild_radius",
    "solar_mass_parameter",
    "surface_gravity",
    "synodic_period",
    "tidal_ratio",
    "vis_viva_squared",
]

#: The astronomical unit is defined, not measured: exactly 149 597 870 700 m.
AU_IN_METRES = Fraction(149597870700)

G = lookup("gravitational constant").value
_C = lookup("speed of light in vacuum").value

#: A Julian year is exactly 365.25 days of 86 400 s, so a light-year is exact.
_JULIAN_YEAR_SECONDS = Fraction(36525, 100) * 86400


class AstronomyError(ValueError):
    """An astronomical question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise AstronomyError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise AstronomyError(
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
            raise AstronomyError(f"{where}: {value!r} is not exact") from None
    raise AstronomyError(f"{where}: expected a number, got {type(value).__name__}")


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise AstronomyError(f"{where}: must be positive")
    return result


def light_year_in_metres() -> Fraction:
    """One Julian light-year in metres, exact."""
    return _C * _JULIAN_YEAR_SECONDS


def solar_mass_parameter(mass) -> Fraction:
    """``GM`` for a body of the given mass, exact given the measured ``G``."""
    return G * _positive(mass, "mass")


def orbital_period(semi_major_axis, central_mass) -> InexactValue:
    """``T = 2π√(a³/GM)`` in seconds, inexact three ways over."""
    a = _positive(semi_major_axis, "semi-major axis")
    mu = solar_mass_parameter(central_mass)
    squared = a ** 3 / mu
    magnitude = 2 * math.pi * math.sqrt(float(squared))
    return InexactValue(
        f"2*pi*sqrt({a}^3/(G*M))", Fraction(magnitude).limit_denominator(10 ** 12), "s"
    )


def period_ratio_squared(first_axis, second_axis) -> Fraction:
    """``(T₁/T₂)² = (a₁/a₂)³``, exact.

    Returning the square avoids the cube root, which is the only irrational step
    in the ratio; a caller who needs ``T₁/T₂`` itself must accept an approximation
    and can take the square root of an exact quantity.
    """
    a1 = _positive(first_axis, "first semi-major axis")
    a2 = _positive(second_axis, "second semi-major axis")
    return (a1 / a2) ** 3


def kepler_ratio_check(first_axis, first_period, second_axis, second_period) -> bool:
    """Whether two orbits satisfy Kepler's third law, exactly.

    Compares ``T₁²a₂³`` with ``T₂²a₁³`` by cross-multiplication, so no division or
    rounding is involved and the answer is a decision rather than a tolerance.
    """
    a1 = _positive(first_axis, "first semi-major axis")
    t1 = _positive(first_period, "first period")
    a2 = _positive(second_axis, "second semi-major axis")
    t2 = _positive(second_period, "second period")
    return t1 * t1 * a2 ** 3 == t2 * t2 * a1 ** 3


def vis_viva_squared(semi_major_axis, radius, central_mass) -> Fraction:
    """``v² = GM(2/r - 1/a)``, exact - the orbital speed before its square root."""
    a = _positive(semi_major_axis, "semi-major axis")
    r = _positive(radius, "radius")
    return solar_mass_parameter(central_mass) * (2 / r - 1 / a)


def circular_orbital_speed(radius, central_mass) -> InexactValue:
    """``v = √(GM/r)``, inexact."""
    r = _positive(radius, "radius")
    squared = solar_mass_parameter(central_mass) / r
    return InexactValue(
        f"sqrt(G*M/{r})", Fraction(math.sqrt(float(squared))).limit_denominator(10 ** 12), "m/s"
    )


def escape_speed(mass, radius) -> InexactValue:
    """``v = √(2GM/r)``, inexact; exactly ``√2`` times the circular speed."""
    r = _positive(radius, "radius")
    squared = 2 * solar_mass_parameter(mass) / r
    return InexactValue(
        f"sqrt(2*G*M/{r})", Fraction(math.sqrt(float(squared))).limit_denominator(10 ** 12), "m/s"
    )


def surface_gravity(mass, radius) -> Fraction:
    """``g = GM/r²``, exact given the measured masses and radii."""
    r = _positive(radius, "radius")
    return solar_mass_parameter(mass) / (r * r)


def synodic_period(first_period, second_period) -> Fraction:
    """The beat between two orbital periods: ``P₁P₂/|P₁-P₂|``, exact.

    This is a reciprocal difference - the same structure as parallel resistance
    and beat frequency - which is why it is rational whenever the periods are.
    """
    p1 = _positive(first_period, "first period")
    p2 = _positive(second_period, "second period")
    if p1 == p2:
        raise AstronomyError("two bodies with the same period never catch up")
    return p1 * p2 / abs(p1 - p2)


def parallax_distance_parsecs(parallax_arcseconds) -> Fraction:
    """``d = 1/p`` parsecs, exact for an exact parallax angle."""
    return 1 / _positive(parallax_arcseconds, "parallax")


def distance_modulus(distance_parsecs) -> InexactValue:
    """``m - M = 5 log₁₀(d/10)``, inexact."""
    d = _positive(distance_parsecs, "distance")
    magnitude = 5 * math.log10(float(d) / 10)
    return InexactValue(
        f"5*log10({d}/10)", Fraction(magnitude).limit_denominator(10 ** 12), "mag"
    )


def flux_ratio_for_magnitudes(first_magnitude, second_magnitude) -> InexactValue:
    """How much brighter the first object is: ``100^((m₂-m₁)/5)``.

    A five-magnitude difference is exactly a factor of a hundred; anything else
    needs a fifth root and comes back as an :class:`InexactValue`.
    """
    m1 = _exact(first_magnitude, "first magnitude")
    m2 = _exact(second_magnitude, "second magnitude")
    difference = m2 - m1
    magnitude = 100 ** (float(difference) / 5)
    return InexactValue(
        f"100^(({m2}-{m1})/5)", Fraction(magnitude).limit_denominator(10 ** 12), ""
    )


def flux_ratio_exact(first_magnitude, second_magnitude) -> Fraction:
    """The flux ratio when the magnitude difference is a multiple of five.

    Refuses other differences rather than approximating: a caller who wants a
    rational answer has to ask a question that has one.
    """
    m1 = _exact(first_magnitude, "first magnitude")
    m2 = _exact(second_magnitude, "second magnitude")
    steps = (m2 - m1) / 5
    if steps.denominator != 1:
        raise AstronomyError(
            f"a magnitude difference of {m2 - m1} is not a multiple of 5, so the "
            "flux ratio is irrational"
        )
    return Fraction(100) ** steps.numerator


def schwarzschild_radius(mass) -> Fraction:
    """``r_s = 2GM/c²``, exact given the measured ``G``."""
    return 2 * solar_mass_parameter(mass) / (_C * _C)


def tidal_ratio(near_mass, near_distance, far_mass, far_distance) -> Fraction:
    """Ratio of two tidal forces: ``(M₁/M₂)(r₂/r₁)³``, exact.

    Tidal force falls off as the cube of distance, which is the single most
    commonly misremembered power in the subject; keeping it as a ratio makes the
    exponent testable.
    """
    return (
        _positive(near_mass, "near mass")
        / _positive(far_mass, "far mass")
        * (_positive(far_distance, "far distance") / _positive(near_distance, "near distance")) ** 3
    )


@dataclass(frozen=True)
class Orbit:
    """A circular orbit, with the exact quantities kept separate from the rest."""

    semi_major_axis: Fraction
    central_mass: Fraction

    def __post_init__(self) -> None:
        # Coerce before validating: a caller passing "4" or 4 must get the same
        # orbit, and a frozen dataclass has to be set through object.__setattr__.
        object.__setattr__(self, "semi_major_axis", _positive(self.semi_major_axis, "semi-major axis"))
        object.__setattr__(self, "central_mass", _positive(self.central_mass, "central mass"))

    def parameter(self) -> Fraction:
        return solar_mass_parameter(self.central_mass)

    def speed_squared(self) -> Fraction:
        """Circular speed squared, exact."""
        return self.parameter() / self.semi_major_axis

    def period_squared(self) -> Fraction:
        """Period squared: ``4π²a³/GM`` - irrational because of π², but exact in its rational part."""
        return 4 * self.semi_major_axis ** 3 / self.parameter()

    def escape_speed_squared(self) -> Fraction:
        return 2 * self.speed_squared()

    def period(self) -> InexactValue:
        return orbital_period(self.semi_major_axis, self.central_mass)

    def circular_speed(self) -> InexactValue:
        return circular_orbital_speed(self.semi_major_axis, self.central_mass)
