"""Chemical equilibrium: exact bookkeeping around a logarithmic core.

Equilibrium calculations have two halves that get mixed up constantly. The
*bookkeeping* is exact - dilution, mole balances, the equilibrium expression
evaluated at given concentrations, charge balance, and the decision of whether a
solution is acidic or basic. The *scale* is logarithmic - pH, pKa, pOH - and a
logarithm of a rational is almost never rational.

So this module returns:

* :class:`Fraction` for equilibrium constants computed from concentrations, for
  dilution, for percent dissociation, for solubility products, and for the
  comparisons that decide acidity;
* :class:`~ultron_core.mechanics.InexactValue` for pH, pOH, pKa, pKb, and the
  Henderson-Hasselbalch buffer ratio.

The ``pH`` of a 0.1 M strong acid is exactly 1 because that logarithm is rational;
the ``pH`` of 0.05 M is not, and says so. ``Kw = 1e-14`` exactly at 25 °C is a
convention, not a measurement, and is stored as such.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .mechanics import InexactValue

__all__ = [
    "KW_AT_25C",
    "Buffer",
    "EquilibriumError",
    "charge_balance",
    "dilution",
    "dissociation_fraction",
    "equilibrium_constant",
    "from_exponent",
    "is_acidic",
    "ka_from_ph_approximation",
    "kw_at_temperature_note",
    "percent_dissociation",
    "ph",
    "ph_of_strong_acid",
    "ph_of_strong_base",
    "pka",
    "poh",
    "solubility_product",
    "to_exponent",
]

#: ``Kw = 1e-14`` at 25 °C is the conventional value used by every textbook; it is
#: a convention because the true value depends on temperature and pressure.
KW_AT_25C = Fraction(1, 10 ** 14)

kw_at_temperature_note = (
    "Kw = 1e-14 is exact as a convention at 25 C; real water varies with T"
)


class EquilibriumError(ValueError):
    """An equilibrium question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise EquilibriumError(f"{where}: booleans are not concentrations")
    if isinstance(value, float):
        raise EquilibriumError(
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
            raise EquilibriumError(f"{where}: {value!r} is not exact") from None
    raise EquilibriumError(f"{where}: expected a number, got {type(value).__name__}")


def _positive(value, where: str) -> Fraction:
    result = _exact(value, where)
    if result <= 0:
        raise EquilibriumError(f"{where}: must be positive")
    return result


def to_exponent(value) -> InexactValue:
    """``-log10(x)``: the operation that turns concentrations into pH-like scales."""
    x = _positive(value, "value")
    if x == 1:
        return InexactValue("-log10(1)", Fraction(0), "")
    magnitude = -math.log10(float(x))
    return InexactValue(
        f"-log10({x})", Fraction(magnitude).limit_denominator(10 ** 12), ""
    )


def from_exponent(exponent) -> Fraction:
    """``10^-x`` when the result is rational, otherwise refused.

    Only negative integer exponents are accepted, because those are the only ones
    whose powers of ten are exact rationals. Anything else would require returning
    a float, which is not what this module is for.
    """
    value = _exact(exponent, "exponent")
    if value.denominator != 1:
        raise EquilibriumError(
            f"10^({value}) is irrational; this module only inverts integer exponents"
        )
    return Fraction(1, 10 ** abs(value.numerator)) if value < 0 else Fraction(
        10 ** value.numerator
    )


def ph(hydrogen_ion) -> InexactValue:
    """``pH = -log10[H+]``."""
    return InexactValue(
        f"-log10({_positive(hydrogen_ion, 'hydrogen ion')})",
        to_exponent(hydrogen_ion).approx,
        "",
    )


def poh(hydroxide) -> InexactValue:
    """``pOH = -log10[OH-]``."""
    return InexactValue(
        f"-log10({_positive(hydroxide, 'hydroxide')})",
        to_exponent(hydroxide).approx,
        "",
    )


def ph_of_strong_acid(concentration) -> InexactValue:
    """A strong acid dissociates completely, so ``[H+]`` equals its concentration."""
    return ph(concentration)


def ph_of_strong_base(concentration) -> InexactValue:
    """``[OH-]`` equals the base concentration; ``[H+] = Kw/[OH-]``."""
    hydroxide = _positive(concentration, "concentration")
    hydrogen = KW_AT_25C / hydroxide
    return ph(hydrogen)


def is_acidic(hydrogen_ion, hydroxide) -> bool:
    """Decide acidity by comparing ion concentrations, exactly.

    Comparing ``[H+]`` with ``[OH-]`` avoids the logarithm entirely, which is why
    a question about whether a solution is acidic has an exact answer even when
    its pH does not.
    """
    return _exact(hydrogen_ion, "hydrogen ion") > _exact(hydroxide, "hydroxide")


def equilibrium_constant(products, reactants) -> Fraction:
    """``K = Π[products] / Π[reactants]`` from a mapping of concentrations.

    Each mapping maps species to ``(concentration, coefficient)`` pairs; the
    coefficient is applied as an exponent, so only integer stoichiometry is
    allowed. A zero reactant concentration makes K undefined and is rejected.
    """
    numerator = Fraction(1)
    for species, entry in products.items():
        concentration, coefficient = entry
        if isinstance(coefficient, bool) or not isinstance(coefficient, int):
            raise EquilibriumError(f"{species}: coefficient must be an int")
        numerator *= _positive(concentration, f"[{species}]") ** coefficient
    denominator = Fraction(1)
    for species, entry in reactants.items():
        concentration, coefficient = entry
        if isinstance(coefficient, bool) or not isinstance(coefficient, int):
            raise EquilibriumError(f"{species}: coefficient must be an int")
        denominator *= _positive(concentration, f"[{species}]") ** coefficient
    return numerator / denominator


def pka(ka) -> InexactValue:
    """``pKa = -log10(Ka)``."""
    return InexactValue(
        f"-log10({_positive(ka, 'Ka')})", to_exponent(ka).approx, ""
    )


@dataclass(frozen=True)
class Buffer:
    """A weak-acid buffer, reported with its exact ratio and inexact pH."""

    acid: Fraction
    base: Fraction
    ka: Fraction

    def __post_init__(self) -> None:
        if self.acid <= 0 or self.base <= 0:
            raise EquilibriumError("buffer components must be positive")
        if self.ka <= 0:
            raise EquilibriumError("Ka must be positive")

    def ratio(self) -> Fraction:
        """``[A-]/[HA]``, exact."""
        return self.base / self.acid

    def ph(self) -> InexactValue:
        """Henderson-Hasselbalch: ``pKa + log10(base/acid)``, hence inexact."""
        magnitude = -math.log10(float(self.ka)) + math.log10(float(self.ratio()))
        return InexactValue(
            f"-log10({self.ka}) + log10({self.ratio()})",
            Fraction(magnitude).limit_denominator(10 ** 12),
            "",
        )


def dilution(initial_concentration, initial_volume, final_volume) -> Fraction:
    """``C1 V1 = C2 V2`` solved for ``C2``, exact."""
    c1 = _positive(initial_concentration, "initial concentration")
    v1 = _positive(initial_volume, "initial volume")
    v2 = _positive(final_volume, "final volume")
    return c1 * v1 / v2


def percent_dissociation(dissociated, initial) -> Fraction:
    """``100 * x / c0``, exact."""
    return 100 * _exact(dissociated, "dissociated amount") / _positive(
        initial, "initial concentration"
    )


def dissociation_fraction(dissociated, initial) -> Fraction:
    """``x / c0`` without the percentage scaling."""
    return _exact(dissociated, "dissociated amount") / _positive(
        initial, "initial concentration"
    )


def solubility_product(concentrations) -> Fraction:
    """``Ksp = Π[ion]^n``, exact."""
    total = Fraction(1)
    for ion, entry in concentrations.items():
        concentration, coefficient = entry
        if isinstance(coefficient, bool) or not isinstance(coefficient, int):
            raise EquilibriumError(f"{ion}: coefficient must be an int")
        if coefficient < 1:
            raise EquilibriumError(f"{ion}: coefficient must be at least 1")
        total *= _positive(concentration, f"[{ion}]") ** coefficient
    if not concentrations:
        raise EquilibriumError("Ksp needs at least one ion")
    return total


def charge_balance(cations, anions) -> Fraction:
    """Net charge: zero means the solution is electroneutral, exactly.

    Returns ``Σ z[cat] - Σ |z|[an]``; the result is a number rather than a
    boolean so a test can see *how far* a proposed composition is from balance.
    """
    positive = Fraction(0)
    for ion, (concentration, charge) in cations.items():
        positive += _positive(concentration, f"[{ion}]") * _exact(charge, f"z({ion})")
    negative = Fraction(0)
    for ion, (concentration, charge) in anions.items():
        negative += _positive(concentration, f"[{ion}]") * abs(_exact(charge, f"z({ion})"))
    return positive - negative


def ka_from_ph_approximation(hydrogen_ion, initial_concentration) -> Fraction:
    """``Ka ≈ [H+]² / (c0 - [H+])`` for a weak monoprotic acid, exact.

    This is the standard approximation and it holds only when the acid is weak;
    the function name says so rather than leaving the caller to discover it.
    """
    x = _positive(hydrogen_ion, "hydrogen ion")
    c0 = _positive(initial_concentration, "initial concentration")
    if x >= c0:
        raise EquilibriumError("[H+] cannot reach the initial concentration here")
    return x * x / (c0 - x)
