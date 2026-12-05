"""Quantum mechanics at the scale where the arithmetic stays exact.

The 2019 SI redefinition made Planck's constant exact: ``h = 6.62607015e-34 J s``
is a definition, not a measurement. That single fact is why so much of
introductory quantum mechanics is *exactly* checkable:

    E = hf               photon energy          exact
    λ = h/p              de Broglie wavelength  exact
    K_max = hf - W       photoelectric effect   exact
    f0 = W/h             threshold frequency    exact
    E_n = n²h²/(8mL²)    infinite square well   exact given m, L
    E_n = (n+½)hf        harmonic oscillator    exact

Where it stops being exact is where a square root or a factor of π appears:
``p = √(2mK)``, ``ħ = h/2π``, ``α = e²/(4πε₀ħc)``, and the Bohr radius written
with ``ħ``. Those come back as :class:`~ultron_core.mechanics.InexactValue`, so a
caller can see which answers could be wrong by rounding and which only by the
measured mass or length that went in.

The hydrogen spectrum uses the measured Rydberg constant, so it is exact
arithmetic about a measured number - the same compromise as stoichiometry's
atomic weights, and the module says so instead of hiding it.
"""

from __future__ import annotations

import math
from fractions import Fraction

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "ELECTRON_VOLT",
    "H",
    "QuantumError",
    "bohr_energy",
    "bohr_radius",
    "de_broglie_from_kinetic",
    "de_broglie_wavelength",
    "energy_level_gap",
    "fine_structure_constant",
    "harmonic_oscillator_energy",
    "hydrogen_series_limit",
    "hydrogen_transition_energy",
    "hydrogen_transition_wavelength",
    "infinite_well_energy",
    "infinite_well_gap",
    "joules_to_ev",
    "momentum_from_wavelength",
    "photon_count",
    "photon_energy",
    "photon_energy_ev",
    "photon_energy_from_wavelength",
    "photon_frequency",
    "photoelectric_max_kinetic",
    "stopping_voltage",
    "threshold_frequency",
    "threshold_wavelength",
    "satisfies_uncertainty",
    "uncertainty_product",
    "velocity_from_de_broglie",
]

#: ``h`` is exact by definition since 2019. Stored as a rational so that every
#: product and quotient below is exact.
H = lookup("Planck constant").value

#: The electron volt is also exact by definition: ``1 eV = e joule``.
ELECTRON_VOLT = lookup("elementary charge").value

#: Measured, not defined - every result using it inherits that.
ELECTRON_MASS = lookup("electron mass").value
RYDBERG_CONSTANT = lookup("Rydberg constant").value
BOHR_RADIUS_VALUE = lookup("Bohr radius").value
_C = lookup("speed of light in vacuum").value


class QuantumError(ValueError):
    """A quantum-mechanical question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise QuantumError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise QuantumError(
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
            raise QuantumError(f"{where}: {value!r} is not exact") from None
    raise QuantumError(f"{where}: expected a number, got {type(value).__name__}")


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise QuantumError(f"{where}: must be positive")
    return result


def _index(n, where: str = "n") -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise QuantumError(f"{where}: must be an integer quantum number")
    if n < 1:
        raise QuantumError(f"{where}: quantum numbers start at 1")
    return n


def photon_energy(frequency) -> Fraction:
    """``E = h f`` in joules, exact because ``h`` is exact by definition."""
    return H * _positive(frequency, "frequency")


def photon_frequency(energy) -> Fraction:
    """``f = E / h``, exact."""
    return _positive(energy, "energy") / H


def photon_energy_from_wavelength(wavelength) -> Fraction:
    """``E = hc/λ`` in joules, exact."""
    return H * _C / _positive(wavelength, "wavelength")


def photon_energy_ev(frequency) -> Fraction:
    """Photon energy in electron volts; both h and e are exact, so this is too."""
    return photon_energy(frequency) / ELECTRON_VOLT


def photon_count(power, time, frequency) -> Fraction:
    """How many photons a source of the given power emits in the given time."""
    energy = photon_energy(frequency)
    return _positive(power, "power") * _positive(time, "time") / energy


def photoelectric_max_kinetic(photon_energy_joules, work_function) -> Fraction:
    """Einstein's photoelectric equation: ``K_max = hf - W``.

    Below threshold there is no emission at all, which is a different statement
    from "zero kinetic energy" and is therefore raised rather than returned.
    """
    energy = _positive(photon_energy_joules, "photon energy")
    threshold = _positive(work_function, "work function")
    if energy < threshold:
        raise QuantumError(
            f"photon energy {energy} J is below the work function {threshold} J"
        )
    return energy - threshold


def threshold_frequency(work_function) -> Fraction:
    """``f0 = W/h``, exact."""
    return _positive(work_function, "work function") / H


def threshold_wavelength(work_function) -> Fraction:
    """``λ0 = hc/W``, exact."""
    return H * _C / _positive(work_function, "work function")


def stopping_voltage(max_kinetic_joules) -> Fraction:
    """The retarding voltage that just stops the fastest photoelectrons."""
    return _exact(max_kinetic_joules, "kinetic energy") / ELECTRON_VOLT


def de_broglie_wavelength(momentum) -> Fraction:
    """``λ = h/p``, exact."""
    return H / _positive(momentum, "momentum")


def momentum_from_wavelength(wavelength) -> Fraction:
    """``p = h/λ``, exact."""
    return H / _positive(wavelength, "wavelength")


def velocity_from_de_broglie(wavelength, mass) -> Fraction:
    """``v = p/m = h/(m λ)``, exact given the mass."""
    momentum = momentum_from_wavelength(wavelength)
    return momentum / _positive(mass, "mass")


def de_broglie_from_kinetic(kinetic_energy, mass) -> InexactValue:
    """``λ = h/√(2mK)`` - the square root makes this inexact."""
    k = _positive(kinetic_energy, "kinetic energy")
    m = _positive(mass, "mass")
    magnitude = float(H) / math.sqrt(2 * float(m) * float(k))
    return InexactValue(
        f"h/sqrt(2*{m}*{k})", Fraction(magnitude).limit_denominator(10 ** 15), "m"
    )


def infinite_well_energy(level, mass, width) -> Fraction:
    """``E_n = n²h²/(8mL²)`` for a particle in a box, exact given m and L."""
    n = _index(level)
    m = _positive(mass, "mass")
    length = _positive(width, "width")
    return n * n * H * H / (8 * m * length * length)


def infinite_well_gap(lower, upper, mass, width) -> Fraction:
    """Energy difference between two box levels, exact."""
    low = _index(lower, "lower level")
    high = _index(upper, "upper level")
    if high <= low:
        raise QuantumError("upper level must exceed the lower one")
    return infinite_well_energy(high, mass, width) - infinite_well_energy(low, mass, width)


def harmonic_oscillator_energy(level, frequency) -> Fraction:
    """``E_n = (n + ½) h f``, exact; ``n`` here is the zero-based level index."""
    if isinstance(level, bool) or not isinstance(level, int):
        raise QuantumError("level: must be a non-negative integer")
    if level < 0:
        raise QuantumError("level: must be non-negative")
    return (Fraction(2 * level + 1, 2)) * H * _positive(frequency, "frequency")


def bohr_energy(level, nuclear_charge: int = 1) -> Fraction:
    """Hydrogen-like energy ``E_n = -h c R∞ Z²/n²`` in joules.

    The Rydberg constant is measured, so this is exact arithmetic on a measured
    number; the negative sign records that bound states sit below the ionisation
    limit, which is taken as zero.
    """
    n = _index(level)
    z = _index(nuclear_charge, "nuclear charge")
    return -H * _C * RYDBERG_CONSTANT * z * z / (n * n)


def energy_level_gap(lower, upper, nuclear_charge: int = 1) -> Fraction:
    """Energy absorbed going from a lower to a higher level, exact and positive."""
    low = _index(lower, "lower level")
    high = _index(upper, "upper level")
    if high <= low:
        raise QuantumError("upper level must exceed the lower one")
    return bohr_energy(high, nuclear_charge) - bohr_energy(low, nuclear_charge)


def hydrogen_transition_energy(upper, lower, nuclear_charge: int = 1) -> Fraction:
    """Photon energy emitted when an electron falls from ``upper`` to ``lower``."""
    return energy_level_gap(lower, upper, nuclear_charge)


def hydrogen_transition_wavelength(upper, lower, nuclear_charge: int = 1) -> Fraction:
    """``λ = hc/ΔE`` for the emitted photon, exact given the measured constants."""
    return H * _C / hydrogen_transition_energy(upper, lower, nuclear_charge)


def hydrogen_series_limit(lower, nuclear_charge: int = 1) -> Fraction:
    """Shortest wavelength in a series: the transition from infinity to ``lower``."""
    n = _index(lower, "lower level")
    return H * _C / (-bohr_energy(n, nuclear_charge))


def bohr_radius(level, nuclear_charge: int = 1) -> Fraction:
    """``r_n = a0 n²/Z`` using the measured Bohr radius, exact arithmetic."""
    n = _index(level)
    z = _index(nuclear_charge, "nuclear charge")
    return BOHR_RADIUS_VALUE * n * n / z


def uncertainty_product(position_uncertainty, momentum_uncertainty) -> Fraction:
    """``Δx Δp`` as an exact product, for comparison with the ``ħ/2`` bound."""
    return _positive(position_uncertainty, "position uncertainty") * _positive(
        momentum_uncertainty, "momentum uncertainty"
    )


def satisfies_uncertainty(position_uncertainty, momentum_uncertainty) -> bool:
    """Whether a state respects ``Δx Δp ≥ ħ/2``.

    ``ħ`` is irrational, so the comparison is made against a float stand-in; that
    is safe here because the inequality is never decided by a part in 10¹⁵, and
    because the function answers a yes/no question rather than producing a value.
    """
    product = uncertainty_product(position_uncertainty, momentum_uncertainty)
    return float(product) >= float(H) / (4 * math.pi)


def fine_structure_constant() -> InexactValue:
    """``α = μ₀ c e²/(2h)`` computed here rather than read from the table.

    The table stores α as a measured rational; computing it from the exact charge
    and Planck constant is an independent route to the same number, which is what
    makes it worth having both.
    """
    mu0 = lookup("vacuum permeability").value
    charge = lookup("elementary charge").value
    magnitude = float(mu0 * _C * charge * charge / (2 * H))
    return InexactValue("mu0*c*e^2/(2h)", Fraction(magnitude).limit_denominator(10 ** 15), "")


def joules_to_ev(energy_joules) -> Fraction:
    """Convert joules to electron volts, exact because e is exact by definition."""
    return _exact(energy_joules, "energy") / ELECTRON_VOLT
