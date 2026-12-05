"""Mendelian genetics problems with exactly verified answers.

Generation uses the core's crosses; verification re-derives the answer from the
gamete distributions directly, so a bug in the cross machinery cannot mask itself.

Two question shapes:

* *phenotype probability* - cross two genotypes and ask the chance of the
  recessive phenotype. Verified by counting favourable genotype cells out of the
  four that a Punnett square has, which is a different computation from summing
  the collapsed distribution.
* *Hardy-Weinberg* - given allele frequencies, ask for a genotype frequency.
  Verified by expanding ``(p + q)^2`` symbolically as ``p^2 + 2pq + q^2`` and
  checking the three frequencies sum to one and match the returned values.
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

from ultron_core.genetics import (  # noqa: E402
    cross,
    dominant_phenotype,
    gametes,
    hardy_weinberg,
)

TOPIC = "genetics"
TITLE = "Mendelian ratios and Hardy-Weinberg"

MAX_SEED = 10_000

#: Parental genotypes for the cross problems.
GENOTYPES = ("AA", "Aa", "aa")

#: Ordered pairs in which at least one parent carries the recessive allele. A cross
#: of AA by AA has a recessive probability of exactly zero, which is a true answer
#: and a useless question, so those pairs are excluded rather than generated.
CROSS_PAIRS = tuple(
    (mother, father)
    for mother in GENOTYPES
    for father in GENOTYPES
    if "a" in mother + father
)


@dataclass(frozen=True)
class CrossProblem:
    """Probability of a recessive phenotype from a stated cross."""

    seed: int
    mother: str
    father: str
    recessive_probability: Fraction
    verification: str = "counted from gamete combinations, not from the collapsed cross"

    def prompt(self) -> str:
        return (
            f"In a cross between {self.mother} and {self.father} at a single locus "
            "with complete dominance, what is the probability that an offspring "
            "shows the recessive phenotype?"
        )

    def answer(self) -> dict[str, str]:
        return {"recessive_probability": _pretty(self.recessive_probability)}

    def to_dict(self) -> dict[str, Any]:
        return {"topic": TOPIC, "seed": self.seed, "prompt": self.prompt(),
                "answer": self.answer(), "verification": self.verification}


@dataclass(frozen=True)
class HardyWeinbergProblem:
    """Genotype frequency from allele frequencies at equilibrium."""

    seed: int
    allele: str
    frequency: Fraction
    genotype: str
    genotype_frequency: Fraction
    verification: str = "expansion of (p + q)^2, recomputed independently"

    def prompt(self) -> str:
        return (
            f"A population is at Hardy-Weinberg equilibrium with allele {self.allele} "
            f"at frequency {_pretty(self.frequency)}. What is the frequency of "
            f"genotype {self.genotype}?"
        )

    def answer(self) -> dict[str, str]:
        return {"genotype_frequency": _pretty(self.genotype_frequency)}

    def to_dict(self) -> dict[str, Any]:
        return {"topic": TOPIC, "seed": self.seed, "prompt": self.prompt(),
                "answer": self.answer(), "verification": self.verification}


def _pretty(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def build_cross_fields(seed: int) -> dict[str, Any]:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if seed < 0 or seed >= MAX_SEED:
        raise ValueError(f"seed must lie in [0, {MAX_SEED})")
    rng = random.Random(seed)
    mother, father = CROSS_PAIRS[rng.randrange(len(CROSS_PAIRS))]
    result = cross(mother, father)
    ratios = dominant_phenotype(result, dominant_allele="A")
    problem = CrossProblem(
        seed=seed,
        mother=mother,
        father=father,
        recessive_probability=ratios["recessive"],
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_cross_problem(problem: CrossProblem) -> bool:
    """Count recessive offspring from gamete pairs, independently of the cross."""
    if not isinstance(problem, CrossProblem):
        raise TypeError("expected a CrossProblem")
    mother_gametes = gametes(problem.mother)
    father_gametes = gametes(problem.father)
    total = Fraction(0)
    for mother_allele, mother_probability in mother_gametes.items():
        for father_allele, father_probability in father_gametes.items():
            # Recessive phenotype requires two recessive (lowercase) alleles.
            if mother_allele.islower() and father_allele.islower():
                total += mother_probability * father_probability
    return total == problem.recessive_probability


def build_hardy_weinberg_fields(seed: int) -> dict[str, Any]:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if seed < 0 or seed >= MAX_SEED:
        raise ValueError(f"seed must lie in [0, {MAX_SEED})")
    rng = random.Random(seed)
    # Frequencies with denominator 10 keep the arithmetic readable by hand.
    numerator = rng.randint(1, 9)
    frequency = Fraction(numerator, 10)
    genotype = rng.choice(("AA", "Aa", "aa"))
    frequencies = hardy_weinberg({"A": frequency, "a": 1 - frequency})
    problem = HardyWeinbergProblem(
        seed=seed,
        allele="A",
        frequency=frequency,
        genotype=genotype,
        genotype_frequency=frequencies[genotype],
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_hardy_weinberg_problem(problem: HardyWeinbergProblem) -> bool:
    """Expand (p + q)^2 by hand and check the claimed coefficient."""
    if not isinstance(problem, HardyWeinbergProblem):
        raise TypeError("expected a HardyWeinbergProblem")
    p = problem.frequency
    q = 1 - p
    if p < 0 or q < 0:
        return False
    expected = {"AA": p * p, "Aa": 2 * p * q, "aa": q * q}
    if sum(expected.values()) != 1:
        return False
    if problem.genotype not in expected:
        return False
    return expected[problem.genotype] == problem.genotype_frequency


def generate(count: int = 5, *, seed: int = 0) -> list:
    """A deterministic block of genetics problems, each verified before return."""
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
            problem = build_cross_fields(current)["problem"]
            if not verify_cross_problem(problem):
                raise AssertionError(f"cross problem failed verification at {current}")
        else:
            problem = build_hardy_weinberg_fields(current)["problem"]
            if not verify_hardy_weinberg_problem(problem):
                raise AssertionError(f"Hardy-Weinberg problem failed at {current}")
        problems.append(problem)
    return problems


if __name__ == "__main__":  # pragma: no cover
    for item in generate(4, seed=2):
        print(item.prompt())
        print(" ", item.answer())
