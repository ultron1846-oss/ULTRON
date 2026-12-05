"""Ideal-gas and heat-engine problems with exactly verified answers.

Two shapes, each verified through a different route than the one that produced it:

* *volume ratio* - a fixed amount of gas moves between two (P, T) states; find
  the ratio of the final to the initial volume. Asking for the ratio rather than
  the volume is deliberate: the gas constant is a long rational, so a literal
  volume answer is exact but unreadable, while the ratio cancels it and comes out
  as a small fraction a student can check by hand. Verification builds *both*
  states through ``GasState.from_parts`` and divides the volumes it gets back, a
  different route from the ratio formula the generator used.
* *heat engine* - find the Carnot efficiency of a pair of reservoirs.
  Verification uses the absolute-temperature ratio directly and then checks the
  refrigerator COP is exactly one less than the heat-pump COP at the same
  temperatures, which is an identity the efficiency formula does not use.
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

from ultron_core.thermodynamics import (  # noqa: E402
    GasState,
    carnot_efficiency,
    heat_pump_cop,
    refrigerator_cop,
)

TOPIC = "thermodynamics"
TITLE = "ideal-gas states and Carnot limits"

MAX_SEED = 10_000

#: Reservoir pairs in kelvin, kept small enough to do the ratio by hand.
RESERVOIRS = ((600, 300), (500, 300), (400, 200), (800, 400), (450, 300), (300, 100))


@dataclass(frozen=True)
class VolumeRatioProblem:
    """How the volume of a fixed amount of gas changes between two states."""

    seed: int
    first_pressure: Fraction
    first_temperature: Fraction
    second_pressure: Fraction
    second_temperature: Fraction
    volume_ratio: Fraction
    verification: str = "both states rebuilt through GasState.from_parts, then divided"

    def prompt(self) -> str:
        return (
            f"A fixed amount of ideal gas starts at {_pretty(self.first_pressure)} Pa "
            f"and {_pretty(self.first_temperature)} K, and ends at "
            f"{_pretty(self.second_pressure)} Pa and {_pretty(self.second_temperature)} K. "
            "By what factor has its volume changed? Give final volume divided by "
            "initial volume, as a fraction."
        )

    def answer(self) -> dict[str, str]:
        return {"volume_ratio": _pretty(self.volume_ratio)}

    def to_dict(self) -> dict[str, Any]:
        return {"topic": TOPIC, "seed": self.seed, "prompt": self.prompt(),
                "answer": self.answer(), "verification": self.verification}


@dataclass(frozen=True)
class CarnotProblem:
    """Carnot efficiency between two reservoirs."""

    seed: int
    hot: Fraction
    cold: Fraction
    efficiency: Fraction
    verification: str = "temperature ratio plus the COP identity COP_hp = COP_r + 1"

    def prompt(self) -> str:
        return (
            f"A Carnot engine operates between a hot reservoir at "
            f"{_pretty(self.hot)} K and a cold reservoir at {_pretty(self.cold)} K. "
            "What is its maximum possible efficiency, as a fraction?"
        )

    def answer(self) -> dict[str, str]:
        return {"efficiency": _pretty(self.efficiency)}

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


def build_volume_ratio_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    temperatures = (200, 300, 400, 600)
    pressures = (50000, 100000, 200000)
    first_temperature = Fraction(rng.choice(temperatures))
    second_temperature = Fraction(rng.choice(temperatures))
    first_pressure = Fraction(rng.choice(pressures))
    second_pressure = Fraction(rng.choice(pressures))
    if first_temperature == second_temperature and first_pressure == second_pressure:
        second_temperature = Fraction(600)
    ratio = (second_temperature / first_temperature) * (first_pressure / second_pressure)
    problem = VolumeRatioProblem(
        seed=seed,
        first_pressure=first_pressure,
        first_temperature=first_temperature,
        second_pressure=second_pressure,
        second_temperature=second_temperature,
        volume_ratio=ratio,
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_volume_ratio_problem(problem: VolumeRatioProblem) -> bool:
    """Build both states independently and divide the volumes."""
    if not isinstance(problem, VolumeRatioProblem):
        raise TypeError("expected a VolumeRatioProblem")
    moles = Fraction(1)
    first = GasState.from_parts(
        pressure=problem.first_pressure, temperature=problem.first_temperature, moles=moles
    )
    second = GasState.from_parts(
        pressure=problem.second_pressure, temperature=problem.second_temperature, moles=moles
    )
    return second.volume / first.volume == problem.volume_ratio


def build_carnot_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    hot, cold = RESERVOIRS[rng.randrange(len(RESERVOIRS))]
    problem = CarnotProblem(
        seed=seed,
        hot=Fraction(hot),
        cold=Fraction(cold),
        efficiency=carnot_efficiency(hot, cold),
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_carnot_problem(problem: CarnotProblem) -> bool:
    """Recompute from the ratio and cross-check the COP identity."""
    if not isinstance(problem, CarnotProblem):
        raise TypeError("expected a CarnotProblem")
    if problem.cold >= problem.hot:
        return False
    ratio_check = problem.efficiency == 1 - problem.cold / problem.hot
    cop_check = (heat_pump_cop(problem.hot, problem.cold)
                 == refrigerator_cop(problem.hot, problem.cold) + 1)
    bounds = 0 <= problem.efficiency < 1
    return ratio_check and cop_check and bounds


def generate(count: int = 5, *, seed: int = 0) -> list:
    """A deterministic block of thermodynamics problems, each verified."""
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
            problem = build_volume_ratio_fields(current)["problem"]
            if not verify_volume_ratio_problem(problem):
                raise AssertionError(f"volume ratio failed verification at {current}")
        else:
            problem = build_carnot_fields(current)["problem"]
            if not verify_carnot_problem(problem):
                raise AssertionError(f"Carnot problem failed verification at {current}")
        problems.append(problem)
    return problems
