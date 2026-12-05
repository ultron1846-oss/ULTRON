"""Relativity problems with exact answers, built on Pythagorean triples.

The relativistic factor is rational exactly when ``β`` comes from a Pythagorean
triple: ``β = 3/5`` gives ``γ = 5/4``, ``β = 5/13`` gives ``γ = 13/12``. Choosing
those speeds turns time dilation and length contraction into exact rational
questions, which is unusual for the subject and entirely honest - the physics is
the same, only the input speed is special.

Two shapes:

* *velocity addition* - two rational speeds composed. Verified through rapidity:
  ``artanh(u) + artanh(v)`` must equal ``artanh(u⊕v)`` to twelve digits, which is
  the hyperbolic statement of the same law and a different computation.
* *time dilation* - proper time and the dilated time with a Pythagorean speed.
  Verified by the identity ``γ² - (γβ)² = 1`` computed exactly from the returned
  factor, and by confirming length contraction inverts it.
"""

from __future__ import annotations

import math
import pathlib
import random
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.relativity import C, velocity_addition  # noqa: E402

TOPIC = "relativity"
TITLE = "velocity addition and time dilation"

MAX_SEED = 10_000

#: Pythagorean (β numerator, β denominator, γ) triples: the speed and the factor
#: it implies. Storing the factor rather than deriving it keeps the generator from
#: using the same formula it is trying to verify.
PYTHAGOREAN = ((3, 5, (5, 4)), (5, 13, (13, 12)), (8, 17, (17, 15)), (7, 25, (25, 24)))


@dataclass(frozen=True)
class AdditionProblem:
    """Composition of two relativistic speeds, answered as a fraction of c."""

    seed: int
    first_beta: Fraction
    second_beta: Fraction
    result_beta: Fraction
    verification: str = "rapidities add: artanh(u) + artanh(v) = artanh(u+v) to 1e-12"

    def prompt(self) -> str:
        return (
            f"A ship moves at {_pretty(self.first_beta)}c relative to a station, and "
            f"a probe moves at {_pretty(self.second_beta)}c relative to the ship in "
            "the same direction. What is the probe's speed relative to the station, "
            "as a fraction of c?"
        )

    def answer(self) -> dict[str, str]:
        return {"beta": _pretty(self.result_beta)}

    def to_dict(self) -> dict[str, Any]:
        return {"topic": TOPIC, "seed": self.seed, "prompt": self.prompt(),
                "answer": self.answer(), "verification": self.verification}


@dataclass(frozen=True)
class DilationProblem:
    """Dilated time for a Pythagorean speed, answered exactly."""

    seed: int
    beta: Fraction
    gamma: Fraction
    proper_time: Fraction
    dilated_time: Fraction
    verification: str = "gamma^2 - (gamma*beta)^2 = 1 exactly, and 1/gamma inverts it"

    def prompt(self) -> str:
        return (
            f"A clock moves at {_pretty(self.beta)}c relative to the lab and measures "
            f"{_pretty(self.proper_time)} s between two events. How long is that "
            "interval in the lab frame, in seconds?"
        )

    def answer(self) -> dict[str, str]:
        return {"dilated_time_s": _pretty(self.dilated_time)}

    def to_dict(self) -> dict[str, Any]:
        return {"topic": TOPIC, "seed": self.seed, "prompt": self.prompt(),
                "answer": self.answer(), "verification": self.verification}


def _pretty(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _check_seed(seed: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if seed < 0 or seed >= MAX_SEED:
        raise ValueError(f"seed must lie in [0, {MAX_SEED})")


def build_addition_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    first = Fraction(*PYTHAGOREAN[rng.randrange(len(PYTHAGOREAN))][:2])
    second = Fraction(*PYTHAGOREAN[rng.randrange(len(PYTHAGOREAN))][:2])
    result = velocity_addition(first * C, second * C) / C
    problem = AdditionProblem(
        seed=seed, first_beta=first, second_beta=second, result_beta=result
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_addition_problem(problem: AdditionProblem) -> bool:
    """Rapidities must add; that is a different law from the algebraic form."""
    if not isinstance(problem, AdditionProblem):
        raise TypeError("expected an AdditionProblem")
    if abs(problem.result_beta) >= 1:
        return False
    total = math.atanh(float(problem.first_beta)) + math.atanh(float(problem.second_beta))
    recovered = math.atanh(float(problem.result_beta))
    if abs(total - recovered) > 1e-12:
        return False
    # And the result must be the same whichever order the speeds are given in.
    swapped = velocity_addition(problem.second_beta * C, problem.first_beta * C) / C
    return swapped == problem.result_beta


def build_dilation_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    numerator, denominator, (gamma_numerator, gamma_denominator) = PYTHAGOREAN[
        rng.randrange(len(PYTHAGOREAN))
    ]
    beta = Fraction(numerator, denominator)
    gamma = Fraction(gamma_numerator, gamma_denominator)
    proper = Fraction(rng.choice((1, 2, 3, 4, 5, 10)))
    problem = DilationProblem(
        seed=seed, beta=beta, gamma=gamma, proper_time=proper, dilated_time=gamma * proper
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_dilation_problem(problem: DilationProblem) -> bool:
    """The Lorentz identity must hold exactly, and contraction must invert it."""
    if not isinstance(problem, DilationProblem):
        raise TypeError("expected a DilationProblem")
    beta, gamma = problem.beta, problem.gamma
    if gamma * gamma - (gamma * beta) ** 2 != 1:
        return False
    if problem.dilated_time != problem.proper_time * gamma:
        return False
    if problem.dilated_time <= problem.proper_time:
        return False
    # Contraction by 1/gamma returns the proper length.
    return problem.dilated_time / gamma == problem.proper_time


def generate(count: int = 5, *, seed: int = 0) -> list:
    """A deterministic block of relativity problems, each verified."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if seed < 0 or seed >= MAX_SEED:
        raise ValueError(f"seed out of range: [0, {MAX_SEED})")
    if count < 0:
        raise ValueError("count must be non-negative")
    if count > 1000:
        raise ValueError("refusing to generate more than 1000 problems at once")
    problems: list = []
    for offset in range(count):
        current = (seed + offset) % MAX_SEED
        if offset % 2 == 0:
            problem = build_addition_fields(current)["problem"]
            if not verify_addition_problem(problem):
                raise AssertionError(f"velocity addition failed verification at {current}")
        else:
            problem = build_dilation_fields(current)["problem"]
            if not verify_dilation_problem(problem):
                raise AssertionError(f"time dilation failed verification at {current}")
        problems.append(problem)
    return problems
