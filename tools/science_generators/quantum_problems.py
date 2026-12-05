"""Quantum problems with exact answers, all in electron volts.

Two shapes, both chosen so the answer is a small number a student can reach
without a calculator, which is what makes them useful for exact verification:

* *photoelectric effect* - photon energy and work function in whole electron
  volts; the maximum kinetic energy is their difference. Verification checks
  that kinetic plus work function returns the photon energy, and that the
  threshold frequency, fed back through ``E = hf``, reproduces the work function.
  Three quantities have to agree, not one formula.
* *hydrogen lines* - the ratio of a Balmer line's wavelength to the series
  limit, which is ``n^2/(n^2-4)``. Verification computes both wavelengths from
  the core's Bohr machinery and divides them, a different route from the closed
  form the generator used.

Nothing here needs a square root, so every answer is a rational.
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

from ultron_core.quantum import (  # noqa: E402
    ELECTRON_VOLT,
    hydrogen_series_limit,
    hydrogen_transition_wavelength,
    photon_energy,
    photoelectric_max_kinetic,
    threshold_frequency,
)

TOPIC = "quantum"
TITLE = "photoelectric thresholds and hydrogen lines"

MAX_SEED = 10_000


@dataclass(frozen=True)
class PhotoelectricProblem:
    """Maximum kinetic energy of a photoelectron, in electron volts."""

    seed: int
    photon_ev: Fraction
    work_ev: Fraction
    kinetic_ev: Fraction
    verification: str = "energy conservation plus the threshold frequency round trip"

    def prompt(self) -> str:
        return (
            f"Light of photon energy {_pretty(self.photon_ev)} eV falls on a metal "
            f"with work function {_pretty(self.work_ev)} eV. What is the maximum "
            "kinetic energy of the emitted electrons, in eV?"
        )

    def answer(self) -> dict[str, str]:
        return {"max_kinetic_energy_ev": _pretty(self.kinetic_ev)}

    def to_dict(self) -> dict[str, Any]:
        return {"topic": TOPIC, "seed": self.seed, "prompt": self.prompt(),
                "answer": self.answer(), "verification": self.verification}


@dataclass(frozen=True)
class HydrogenLineProblem:
    """How much longer a Balmer line is than the series limit."""

    seed: int
    upper: int
    ratio: Fraction
    verification: str = "both wavelengths computed from Bohr levels and divided"

    def prompt(self) -> str:
        return (
            f"In the hydrogen Balmer series, how many times longer is the "
            f"wavelength of the transition from n={self.upper} to n=2 than the "
            "series limit (the transition from n=infinity to n=2)? Give the ratio "
            "as a fraction."
        )

    def answer(self) -> dict[str, str]:
        return {"wavelength_ratio": _pretty(self.ratio)}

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


def build_photoelectric_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    photon_ev = Fraction(rng.choice((3, 4, 5, 6)))
    work_ev = Fraction(rng.choice((1, 2)))
    if work_ev >= photon_ev:
        work_ev = Fraction(1)
    kinetic_ev = photoelectric_max_kinetic(photon_ev * ELECTRON_VOLT,
                                           work_ev * ELECTRON_VOLT) / ELECTRON_VOLT
    problem = PhotoelectricProblem(
        seed=seed, photon_ev=photon_ev, work_ev=work_ev, kinetic_ev=kinetic_ev
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_photoelectric_problem(problem: PhotoelectricProblem) -> bool:
    """Kinetic plus work must return the photon energy, and the threshold must invert."""
    if not isinstance(problem, PhotoelectricProblem):
        raise TypeError("expected a PhotoelectricProblem")
    if problem.kinetic_ev + problem.work_ev != problem.photon_ev:
        return False
    work_joules = problem.work_ev * ELECTRON_VOLT
    threshold = threshold_frequency(work_joules)
    if photon_energy(threshold) != work_joules:
        return False
    return problem.kinetic_ev >= 0


def build_hydrogen_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    upper = rng.choice((3, 4, 5, 6, 7, 8))
    ratio = Fraction(upper * upper, upper * upper - 4)
    problem = HydrogenLineProblem(seed=seed, upper=upper, ratio=ratio)
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_hydrogen_problem(problem: HydrogenLineProblem) -> bool:
    """Divide the two wavelengths the core computes from Bohr levels."""
    if not isinstance(problem, HydrogenLineProblem):
        raise TypeError("expected a HydrogenLineProblem")
    if problem.upper <= 2:
        return False
    line = hydrogen_transition_wavelength(problem.upper, 2)
    limit = hydrogen_series_limit(2)
    if line <= limit:
        return False
    return line / limit == problem.ratio


def generate(count: int = 5, *, seed: int = 0) -> list:
    """A deterministic block of quantum problems, each verified."""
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
            problem = build_photoelectric_fields(current)["problem"]
            if not verify_photoelectric_problem(problem):
                raise AssertionError(f"photoelectric failed verification at {current}")
        else:
            problem = build_hydrogen_fields(current)["problem"]
            if not verify_hydrogen_problem(problem):
                raise AssertionError(f"hydrogen line failed verification at {current}")
        problems.append(problem)
    return problems
