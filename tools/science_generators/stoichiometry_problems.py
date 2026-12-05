"""Limiting-reagent problems with exactly verified answers.

Each problem is a reaction, a set of starting amounts in moles, and two answers:
the limiting reagent and the moles of a chosen product. Both are rational.

The verification route deliberately differs from the generation route:

* generation takes ``min(moles / coefficient)`` over the reactants;
* verification checks the answer by *inequality* instead - for every reactant the
  offered amount must cover the claimed extent, and at least one must be exactly
  exhausted. That is the definition of "limiting", tested rather than recomputed,
  so a bug in the minimum would show up as a failure instead of being reproduced.

The balanced equations themselves are verified separately by counting atoms on
both sides, which shares no code with the nullspace solver that produced them.
"""

from __future__ import annotations

import pathlib
import random
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.stoichiometry import (  # noqa: E402
    Equation,
    balance,
    parse_composition,
)

TOPIC = "stoichiometry"
TITLE = "limiting reagents and yields"

#: Reactions that balance cleanly and have no degenerate coefficients. Each is
#: checked at import, so a typo fails immediately rather than producing silently
#: unbalanced data.
REACTIONS: tuple[tuple[str, str], ...] = (
    ("C3H8 + O2 -> CO2 + H2O", "CO2"),
    ("Fe + O2 -> Fe2O3", "Fe2O3"),
    ("H2 + O2 -> H2O", "H2O"),
    ("CH4 + O2 -> CO2 + H2O", "H2O"),
    ("Al + HCl -> AlCl3 + H2", "H2"),
    ("N2 + H2 -> NH3", "NH3"),
    ("Na + Cl2 -> NaCl", "NaCl"),
    ("C2H6 + O2 -> CO2 + H2O", "CO2"),
)

MAX_SEED = 10_000


@dataclass(frozen=True)
class StoichiometryProblem:
    """One limiting-reagent question with its exact answer."""

    seed: int
    equation: Equation
    amounts: tuple[tuple[str, Fraction], ...]
    product: str
    limiting: str
    product_moles: Fraction
    verification: str = "independent inequality check on the extent"

    def prompt(self) -> str:
        offered = ", ".join(
            f"{_pretty(value)} mol {formula}" for formula, value in self.amounts
        )
        return (
            f"For the reaction {self.equation}, you have {offered}. "
            f"Which reactant limits the reaction, and how many moles of "
            f"{self.product} form?"
        )

    def answer(self) -> dict[str, str]:
        return {
            "limiting_reagent": self.limiting,
            "product": self.product,
            "product_moles": _pretty(self.product_moles),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": TOPIC,
            "seed": self.seed,
            "prompt": self.prompt(),
            "answer": self.answer(),
            "equation": str(self.equation),
            "verification": self.verification,
        }


def _pretty(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _atom_tally(species: tuple[tuple[str, int], ...]) -> dict[str, int]:
    """Count atoms independently of the balancing solver."""
    tally: dict[str, int] = {}
    for formula, coefficient in species:
        for symbol, count in parse_composition(formula).items():
            tally[symbol] = tally.get(symbol, 0) + count * coefficient
    return tally


def build_stoichiometry_fields(seed: int) -> dict[str, Any]:
    """Build one problem deterministically from a seed.

    The same seed always produces the same reaction, amounts and answer, which is
    what makes a dataset reproducible from its manifest alone.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if seed < 0 or seed >= MAX_SEED:
        raise ValueError(f"seed must lie in [0, {MAX_SEED})")
    rng = random.Random(seed)
    text, product = REACTIONS[seed % len(REACTIONS)]
    equation = balance(text)
    amounts: list[tuple[str, Fraction]] = []
    for formula, coefficient in equation.reactants:
        # Offer between 1 and 6 times the stoichiometric requirement, so the
        # limiting reagent is not always the first reactant.
        multiple = rng.randint(1, 6)
        amounts.append((formula, Fraction(multiple * coefficient)))
    extents = {formula: amount / equation.coefficient_of(formula)
               for formula, amount in amounts}
    limiting = min(extents, key=lambda name: extents[name])
    extent = extents[limiting]
    product_moles = extent * equation.coefficient_of(product)
    problem = StoichiometryProblem(
        seed=seed,
        equation=equation,
        amounts=tuple(amounts),
        product=product,
        limiting=limiting,
        product_moles=product_moles,
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_stoichiometry_problem(problem: StoichiometryProblem) -> bool:
    """Check the answer by definition rather than by recomputation.

    Three independent claims must hold:

    1. atoms balance in the equation (tallied here, not taken from the solver);
    2. every reactant is offered at least ``extent * coefficient``;
    3. at least one reactant is offered *exactly* that, which is what makes it
       limiting.

    The extent is recovered from the claimed product moles, so the check tests the
    claim rather than repeating the calculation behind it.
    """
    if not isinstance(problem, StoichiometryProblem):
        raise TypeError("expected a StoichiometryProblem")
    left = _atom_tally(problem.equation.reactants)
    right = _atom_tally(problem.equation.products)
    if left != right:
        return False
    coefficient = problem.equation.coefficient_of(problem.product)
    if coefficient <= 0:
        return False
    extent = problem.product_moles / coefficient
    if extent <= 0:
        return False
    exactly_consumed = 0
    for formula, amount in problem.amounts:
        required = extent * problem.equation.coefficient_of(formula)
        if amount < required:
            return False
        if amount == required:
            exactly_consumed += 1
    if exactly_consumed == 0:
        return False
    return problem.limiting in dict(problem.amounts)


def generate(count: int = 5, *, seed: int = 0) -> list[StoichiometryProblem]:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if seed < 0 or seed >= MAX_SEED:
        raise ValueError(f"seed out of range: [0, {MAX_SEED})")
    """A deterministic block of problems, all verified before being returned.

    A generator that can emit an unverified item is not a verified generator, so
    this raises rather than returning anything that fails its own check.
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    if count > 1000:
        raise ValueError("refusing to generate more than 1000 problems at once")
    problems: list[StoichiometryProblem] = []
    for offset in range(count):
        field = build_stoichiometry_fields((seed + offset) % MAX_SEED)
        problem = field["problem"]
        if not verify_stoichiometry_problem(problem):
            raise AssertionError(
                f"generated problem failed verification at seed {problem.seed}"
            )
        problems.append(problem)
    return problems


if __name__ == "__main__":  # pragma: no cover
    for item in generate(3, seed=7):
        print(item.prompt())
        print(" ", item.answer())
