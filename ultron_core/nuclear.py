"""Radioactive decay and nuclear energetics.

Decay is exponential, so almost everything about it is irrational:

    N = N₀ e^(-λt)            inexact
    λ = ln2 / T½              inexact
    t½ = ln2 / λ              inexact
    r = r₀ A^(1/3)            inexact (cube root)

Two things are exact, and they happen to be the two things exam questions ask
about most often:

    N = N₀ (1/2)^n            exact for a whole number of half-lives
    Q = (Σm_reactants - Σm_products) c²    exact, from a mass table
    E = Δm c²                 exact, because c is exact

So :func:`remaining_fraction` and :func:`q_value_mev` return :class:`Fraction`,
while :func:`activity` and :func:`decay_constant` return
:class:`~ultron_core.mechanics.InexactValue`. A problem that asks "after three
half-lives, what fraction remains" has the answer 1/8 and not 0.125-ish; this
module preserves that distinction.

Masses are a measured table, so Q-values are exact arithmetic about measured
numbers. That is stated on the function rather than left for a reader to assume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .mechanics import InexactValue
from .physical_constants import lookup

__all__ = [
    "NuclearError",
    "DecayChain",
    "activity",
    "binding_energy_joules",
    "binding_energy_mev",
    "decay_constant",
    "energy_per_nucleon_mev",
    "half_life_from_decay_constant",
    "mass_energy_joules",
    "mass_energy_mev",
    "mean_life",
    "nuclear_radius_fermi",
    "q_value_mev",
    "remaining_amount",
    "remaining_fraction",
    "specific_activity",
    "u_to_kg",
]

_C = lookup("speed of light in vacuum").value
_E = lookup("elementary charge").value
_N_A = lookup("Avogadro constant").value
_ATOMIC_MASS = lookup("atomic mass constant").value

#: Joules in one MeV: 10⁶ electron volts, exact.
MEV_IN_JOULES = 10 ** 6 * _E


class NuclearError(ValueError):
    """A nuclear question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise NuclearError(f"{where}: booleans are not quantities")
    if isinstance(value, float):
        raise NuclearError(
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
            raise NuclearError(f"{where}: {value!r} is not exact") from None
    raise NuclearError(f"{where}: expected a number, got {type(value).__name__}")


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise NuclearError(f"{where}: must be positive")
    return result


def _whole(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise NuclearError(f"{where}: must be a whole number of half-lives")
    if value < 0:
        raise NuclearError(f"{where}: cannot be negative")
    return value


def remaining_fraction(halvings: int) -> Fraction:
    """Fraction left after ``n`` whole half-lives: ``(1/2)^n``, exact."""
    n = _whole(halvings, "halvings")
    return Fraction(1, 2 ** n)


def remaining_amount(initial, halvings: int) -> Fraction:
    """Amount left after a whole number of half-lives, exact."""
    return _exact(initial, "initial amount") * remaining_fraction(halvings)


def decay_constant(half_life) -> InexactValue:
    """``λ = ln2/T½``, inexact; ``T½`` is in seconds."""
    t = _positive(half_life, "half-life")
    magnitude = math.log(2) / float(t)
    return InexactValue(
        f"ln(2)/{t}", Fraction(magnitude).limit_denominator(10 ** 18), "1/s"
    )


def half_life_from_decay_constant(decay_rate) -> InexactValue:
    """``T½ = ln2/λ``, inexact."""
    lam = _positive(decay_rate, "decay constant")
    magnitude = math.log(2) / float(lam)
    return InexactValue(
        f"ln(2)/{lam}", Fraction(magnitude).limit_denominator(10 ** 12), "s"
    )


def mean_life(half_life) -> InexactValue:
    """``τ = T½/ln2``, inexact; the mean lifetime, not the half-life."""
    t = _positive(half_life, "half-life")
    magnitude = float(t) / math.log(2)
    return InexactValue(
        f"{t}/ln(2)", Fraction(magnitude).limit_denominator(10 ** 12), "s"
    )


def activity(initial_activity_value, half_life, elapsed_time) -> InexactValue:
    """``A = A₀(1/2)^(t/T½)``, inexact for non-integer ratios.

    When ``t/T½`` happens to be a whole number the answer is rational, and this
    function still reports it as inexact - use :func:`remaining_amount` for the
    case where exactness is available, rather than trusting a float to be one.
    """
    a0 = _positive(initial_activity_value, "initial activity")
    t = _positive(half_life, "half-life")
    elapsed = _exact(elapsed_time, "elapsed time")
    magnitude = float(a0) * 0.5 ** (float(elapsed) / float(t))
    return InexactValue(
        f"{a0}*(1/2)^({elapsed}/{t})",
        Fraction(magnitude).limit_denominator(10 ** 12),
        "Bq",
    )


def mass_energy_joules(mass) -> Fraction:
    """``E = mc²``, exact because ``c`` is exact."""
    return _exact(mass, "mass") * _C * _C


def mass_energy_mev(mass) -> Fraction:
    """The same energy in MeV, exact."""
    return mass_energy_joules(mass) / MEV_IN_JOULES


def binding_energy_joules(mass_defect) -> Fraction:
    """Binding energy from a mass defect in kilograms, exact."""
    return mass_energy_joules(mass_defect)


def binding_energy_mev(mass_defect) -> Fraction:
    """Binding energy from a mass defect in kilograms, in MeV, exact."""
    return mass_energy_mev(mass_defect)


def energy_per_nucleon_mev(mass_defect, nucleons) -> Fraction:
    """Binding energy per nucleon - the curve that peaks near iron, exactly divided."""
    count = _exact(nucleons, "nucleon count")
    if count <= 0:
        raise NuclearError("a nucleus needs at least one nucleon")
    return binding_energy_mev(mass_defect) / count


def q_value_mev(reactant_masses, product_masses) -> Fraction:
    """``Q = (Σm_r - Σm_p)c²`` in MeV, exact arithmetic on a measured mass table.

    A positive Q means the reaction releases energy. Accepts a sequence of masses
    in kilograms; masses in atomic mass units can be converted with
    :func:`u_to_kg` first so the unit is not silently assumed.
    """
    reactants = sum((_positive(m, "reactant mass") for m in reactant_masses), Fraction(0))
    products = sum((_positive(m, "product mass") for m in product_masses), Fraction(0))
    if not reactant_masses or not product_masses:
        raise NuclearError("both sides of the reaction are needed")
    return (reactants - products) * _C * _C / MEV_IN_JOULES


def u_to_kg(atomic_mass_units) -> Fraction:
    """Atomic mass units to kilograms, exact given the measured atomic mass constant."""
    return _exact(atomic_mass_units, "atomic mass units") * _ATOMIC_MASS


def nuclear_radius_fermi(mass_number, r0_fermi="1.2") -> InexactValue:
    """``r ≈ r₀ A^(1/3)``, inexact because of the cube root."""
    a = _positive(mass_number, "mass number")
    r0 = _positive(r0_fermi, "r0")
    magnitude = float(r0) * float(a) ** (1 / 3)
    return InexactValue(
        f"{r0}*{a}^(1/3)", Fraction(magnitude).limit_denominator(10 ** 12), "fm"
    )


def specific_activity(half_life, molar_mass) -> InexactValue:
    """Becquerels per gram: ``N_A ln2/(T½ M)``, inexact."""
    t = _positive(half_life, "half-life")
    molar = _positive(molar_mass, "molar mass")
    magnitude = float(_N_A) * math.log(2) / (float(t) * float(molar))
    return InexactValue(
        f"N_A*ln(2)/({t}*{molar})", Fraction(magnitude).limit_denominator(10 ** 12), "Bq/g"
    )


@dataclass(frozen=True)
class DecayChain:
    """A sequence of whole half-lives, tracked exactly.

    ``steps`` is how many half-lives elapse at each stage; each stage's remaining
    fraction is a power of a half, and their product is the final fraction. Being
    exact, the stages can be checked to multiply to the total, which is the
    invariant that a floating-point version cannot demonstrate.
    """

    initial_amount: Fraction
    steps: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.initial_amount <= 0:
            raise NuclearError("initial amount must be positive")
        if not self.steps:
            raise NuclearError("a decay chain needs at least one stage")
        for step in self.steps:
            _whole(step, "step")

    def total_halvings(self) -> int:
        return sum(self.steps)

    def final_amount(self) -> Fraction:
        return remaining_amount(self.initial_amount, self.total_halvings())

    def stage_amounts(self) -> tuple[Fraction, ...]:
        """The amount present after each stage, in order."""
        amounts = []
        remaining = self.initial_amount
        for step in self.steps:
            remaining = remaining * remaining_fraction(step)
            amounts.append(remaining)
        return tuple(amounts)

    def verified(self) -> bool:
        """Whether the stages multiply to the final amount - the exactness check."""
        product = Fraction(1)
        for value in self.stage_amounts():
            product = value
        return product == self.final_amount()
