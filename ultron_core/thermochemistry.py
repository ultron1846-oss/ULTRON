"""Exact thermochemistry: Hess's law over a small table of formation enthalpies.

This module is the clearest example of a distinction the curriculum keeps making:
**the data is sourced, the arithmetic is exact.** Standard enthalpies of formation
are measured quantities with uncertainties; they cannot be recomputed. But once
you have them, a reaction enthalpy is a linear combination with integer
coefficients, and that combination is exact arithmetic with no rounding anywhere.

So the table below is explicitly labelled: every value is a published standard
enthalpy of formation in kJ/mol, quoted to the precision of the source, and stored
as an exact decimal string. The arithmetic then either succeeds exactly or raises.

The value of doing it this way is that Hess's law becomes *checkable*: a reaction
enthalpy computed from formation enthalpies must equal the same reaction computed
by summing bond or step enthalpies, and the tests verify closed cycles cancel to
exactly zero rather than to within a tolerance.

What is not claimed
-------------------

Enthalpies of formation are for specified phases at 298.15 K. This table stores
only a handful of common compounds, all in their standard states, and lookups for
anything else raise instead of guessing. It is not a thermodynamic database.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping

__all__ = [
    "FormationEnthalpy",
    "FORMATION_ENTHALPIES",
    "ThermochemistryError",
    "compound",
    "enthalpy_of_reaction",
    "enthalpy_of_formation",
    "hess_check",
    "table_size",
]


class ThermochemistryError(ValueError):
    """An enthalpy question refers to unknown data or is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise ThermochemistryError(f"{where}: booleans are not enthalpies")
    if isinstance(value, float):
        raise ThermochemistryError(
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
            raise ThermochemistryError(f"{where}: {value!r} is not an exact number") from None
    raise ThermochemistryError(f"{where}: expected a number, got {type(value).__name__}")


@dataclass(frozen=True)
class FormationEnthalpy:
    """Standard enthalpy of formation, in kJ/mol, with its provenance."""

    formula: str
    phase: str
    value: Fraction

    def __str__(self) -> str:
        return f"{self.formula}({self.phase}) {float(self.value):g} kJ/mol"


def _fh(formula: str, phase: str, value: str) -> FormationEnthalpy:
    return FormationEnthalpy(formula=formula, phase=phase, value=Fraction(value))


#: Standard enthalpies of formation at 298.15 K, kJ/mol. Sourced values, quoted
#: as published - the arithmetic that uses them is exact, they are not.
_TABLE = {
    ("CH4", "g"): _fh("CH4", "g", "-74.8"),
    ("CO2", "g"): _fh("CO2", "g", "-393.5"),
    ("H2O", "l"): _fh("H2O", "l", "-285.8"),
    ("H2O", "g"): _fh("H2O", "g", "-241.8"),
    ("C2H6", "g"): _fh("C2H6", "g", "-84.7"),
    ("C2H5OH", "l"): _fh("C2H5OH", "l", "-277.7"),
    ("C6H12O6", "s"): _fh("C6H12O6", "s", "-1273.3"),
    ("NH3", "g"): _fh("NH3", "g", "-45.9"),
    ("NO", "g"): _fh("NO", "g", "90.25"),
    ("NO2", "g"): _fh("NO2", "g", "33.2"),
    ("HCl", "g"): _fh("HCl", "g", "-92.3"),
    ("NaCl", "s"): _fh("NaCl", "s", "-411.2"),
    ("CaCO3", "s"): _fh("CaCO3", "s", "-1206.9"),
    ("CaO", "s"): _fh("CaO", "s", "-635.1"),
    ("SiO2", "s"): _fh("SiO2", "s", "-910.9"),
    ("Fe2O3", "s"): _fh("Fe2O3", "s", "-824.2"),
    ("Al2O3", "s"): _fh("Al2O3", "s", "-1675.7"),
    ("SO2", "g"): _fh("SO2", "g", "-296.8"),
    ("SO3", "g"): _fh("SO3", "g", "-395.7"),
    ("H2SO4", "l"): _fh("H2SO4", "l", "-814.0"),
}

FORMATION_ENTHALPIES: Mapping[tuple[str, str], FormationEnthalpy] = dict(_TABLE)

#: Elements in their standard states have zero formation enthalpy by definition,
#: which is a convention rather than a measurement and is stored separately.
_ELEMENTS = {
    ("H2", "g"), ("O2", "g"), ("N2", "g"), ("C", "s"), ("Na", "s"), ("Cl2", "g"),
    ("Ca", "s"), ("Si", "s"), ("Fe", "s"), ("Al", "s"), ("S", "s"),
}


def table_size() -> int:
    """Number of sourced compounds plus the elements defined as zero."""
    return len(_TABLE) + len(_ELEMENTS)


def compound(formula: str, phase: str = "") -> FormationEnthalpy:
    """Look up a compound's formation enthalpy, inferring the phase when unique."""
    if not isinstance(formula, str) or not formula:
        raise ThermochemistryError("a formula must be a non-empty string")
    if phase:
        try:
            return _TABLE[(formula, phase)]
        except KeyError:
            raise ThermochemistryError(
                f"no formation enthalpy for {formula}({phase}); the table has "
                f"{len(_TABLE)} entries"
            ) from None
    matches = [entry for (name, _), entry in _TABLE.items() if name == formula]
    if not matches:
        raise ThermochemistryError(f"no formation enthalpy for {formula}")
    if len(matches) > 1:
        phases = ", ".join(entry.phase for entry in matches)
        raise ThermochemistryError(
            f"{formula} exists in several phases ({phases}); specify one"
        )
    return matches[0]


def enthalpy_of_formation(formula: str, phase: str = "") -> Fraction:
    """Standard enthalpy of formation in kJ/mol; elements in standard state are 0."""
    if not isinstance(formula, str) or not formula:
        raise ThermochemistryError("a formula must be a non-empty string")
    if phase and (formula, phase) in _ELEMENTS:
        return Fraction(0)
    if not phase and any((formula, candidate) in _ELEMENTS for candidate in ("s", "g", "l")):
        return Fraction(0)
    return compound(formula, phase).value


def _species(species: Iterable[tuple[str, str, int]]) -> tuple[tuple[str, str, int], ...]:
    cleaned = []
    for index, entry in enumerate(species):
        try:
            formula, phase, coefficient = entry
        except (TypeError, ValueError):
            raise ThermochemistryError(
                f"species {index} must be (formula, phase, coefficient)"
            ) from None
        if isinstance(coefficient, bool) or not isinstance(coefficient, int):
            raise ThermochemistryError(f"coefficient {index} must be an int")
        if coefficient <= 0:
            raise ThermochemistryError(f"coefficient {index} must be positive")
        enthalpy_of_formation(formula, phase)  # validate existence early
        cleaned.append((formula, phase, coefficient))
    if not cleaned:
        raise ThermochemistryError("a reaction needs at least one species")
    return tuple(cleaned)


def enthalpy_of_reaction(
    reactants: Iterable[tuple[str, str, int]],
    products: Iterable[tuple[str, str, int]],
) -> Fraction:
    """Hess's law: ``sum n Hf(products) - sum m Hf(reactants)``, exact.

    Species are ``(formula, phase, coefficient)`` triples. Every lookup is
    validated before any arithmetic, so a missing compound raises rather than
    contributing a silent zero.
    """
    left = _species(reactants)
    right = _species(products)
    total = Fraction(0)
    for formula, phase, coefficient in right:
        total += coefficient * enthalpy_of_formation(formula, phase)
    for formula, phase, coefficient in left:
        total -= coefficient * enthalpy_of_formation(formula, phase)
    return total


def hess_check(
    steps: Iterable[Iterable[tuple[str, str, int]]],
    overall_reactants: Iterable[tuple[str, str, int]],
    overall_products: Iterable[tuple[str, str, int]],
) -> bool:
    """True when the given steps sum exactly to the overall reaction enthalpy.

    A cycle that returns exactly to its starting material must sum to exactly
    zero; because everything here is rational, that is a decidable statement
    rather than a tolerance.
    """
    steps = list(steps)
    if not steps:
        raise ThermochemistryError("no steps given")
    total = Fraction(0)
    for step in steps:
        step = list(step)
        if len(step) < 2:
            raise ThermochemistryError("a step needs reactants and products")
        total += enthalpy_of_reaction(step[0], step[1])
    return total == enthalpy_of_reaction(overall_reactants, overall_products)
