"""Fluid problems whose answers are checked against a conservation law.

Two shapes:

* *continuity and Bernoulli* - a pipe that narrows, so the speed rises and the
  pressure falls. The answer is the pressure drop. Verification is not the
  formula: it rebuilds a :class:`~ultron_core.fluids.BernoulliPoint` at each end
  and demands the Bernoulli constant come out identical, which is the physical
  statement the formula encodes.
* *floating bodies* - what fraction of a body sits below the surface. Verified by
  Archimedes directly: the weight of the displaced fluid is computed from the
  density ratio and compared with the body's own weight.

Both answers are small fractions, which is what makes them useful as verified
training data rather than as approximations.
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

from ultron_core.fluids import (  # noqa: E402
    BernoulliPoint,
    bernoulli_pressure_drop,
    buoyant_force,
    continuity_speed,
    floating_fraction,
    flow_rate,
)

TOPIC = "fluids"
TITLE = "continuity, Bernoulli and buoyancy"

MAX_SEED = 10_000

#: Area ratios that keep the areas and speeds as small integers.
AREAS = (1, 2, 3, 4, 5)
SPEEDS = (1, 2, 3, 4, 6)

#: Densities in kg/m^3; the second of each pair must be the denser fluid.
DENSITY_PAIRS = ((600, 1000), (800, 1000), (900, 1000), (500, 1000))


@dataclass(frozen=True)
class PipeProblem:
    """Pressure drop where a horizontal pipe narrows."""

    seed: int
    density: Fraction
    first_area: Fraction
    first_speed: Fraction
    second_area: Fraction
    second_speed: Fraction
    pressure_drop: Fraction
    verification: str = "Bernoulli constants recomputed at both ends and compared"

    def prompt(self) -> str:
        return (
            f"Water of density {_pretty(self.density)} kg/m^3 flows at "
            f"{_pretty(self.first_speed)} m/s through a pipe of cross-section "
            f"{_pretty(self.first_area)} m^2, which narrows to "
            f"{_pretty(self.second_area)} m^2. By how much does the pressure fall, "
            "in pascals?"
        )

    def answer(self) -> dict[str, str]:
        return {"pressure_drop_pa": _pretty(self.pressure_drop)}

    def to_dict(self) -> dict[str, Any]:
        return {"topic": TOPIC, "seed": self.seed, "prompt": self.prompt(),
                "answer": self.answer(), "verification": self.verification}


@dataclass(frozen=True)
class FlotationProblem:
    """Fraction of a floating body that is submerged."""

    seed: int
    body_density: Fraction
    fluid_density: Fraction
    submerged_fraction: Fraction
    verification: str = "Archimedes: weight of displaced fluid equals the body weight"

    def prompt(self) -> str:
        return (
            f"A body of density {_pretty(self.body_density)} kg/m^3 floats in a "
            f"fluid of density {_pretty(self.fluid_density)} kg/m^3. What fraction "
            "of its volume is below the surface? Give a fraction."
        )

    def answer(self) -> dict[str, str]:
        return {"submerged_fraction": _pretty(self.submerged_fraction)}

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


def build_pipe_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    density = Fraction(1000)
    # The upstream area must be the larger one, otherwise the pipe widens and
    # the question stops being about a pressure drop.
    first_area = Fraction(rng.choice([a for a in AREAS if a > 1]))
    second_area = Fraction(rng.choice([a for a in AREAS if a < first_area]))
    first_speed = Fraction(rng.choice(SPEEDS))
    second_speed = continuity_speed(first_area, first_speed, second_area)
    drop = bernoulli_pressure_drop(density, first_speed, second_speed)
    problem = PipeProblem(
        seed=seed, density=density, first_area=first_area, first_speed=first_speed,
        second_area=second_area, second_speed=second_speed, pressure_drop=drop,
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_pipe_problem(problem: PipeProblem) -> bool:
    """Rebuild both stations and compare Bernoulli constants."""
    if not isinstance(problem, PipeProblem):
        raise TypeError("expected a PipeProblem")
    if flow_rate(problem.first_area, problem.first_speed) != flow_rate(
        problem.second_area, problem.second_speed
    ):
        return False
    supply = Fraction(101325)
    upstream = BernoulliPoint(
        pressure=supply, speed=problem.first_speed, height=Fraction(0),
        density=problem.density,
    )
    downstream = BernoulliPoint(
        pressure=supply - problem.pressure_drop, speed=problem.second_speed,
        height=Fraction(0), density=problem.density,
    )
    return upstream.constant() == downstream.constant()


def build_flotation_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    body, fluid = DENSITY_PAIRS[rng.randrange(len(DENSITY_PAIRS))]
    problem = FlotationProblem(
        seed=seed, body_density=Fraction(body), fluid_density=Fraction(fluid),
        submerged_fraction=floating_fraction(body, fluid),
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_flotation_problem(problem: FlotationProblem) -> bool:
    """Compare the displaced weight with the body's weight, in a unit volume."""
    if not isinstance(problem, FlotationProblem):
        raise TypeError("expected a FlotationProblem")
    volume = Fraction(1)
    displaced = problem.submerged_fraction * volume
    lift = buoyant_force(problem.fluid_density, displaced)
    weight = buoyant_force(problem.body_density, volume)
    if lift != weight:
        return False
    # A floating body is lighter than the fluid, so the fraction is below one.
    return 0 < problem.submerged_fraction < 1


def generate(count: int = 5, *, seed: int = 0) -> list:
    """A deterministic block of fluid problems, each verified."""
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
            problem = build_pipe_fields(current)["problem"]
            if not verify_pipe_problem(problem):
                raise AssertionError(f"pipe problem failed verification at {current}")
        else:
            problem = build_flotation_fields(current)["problem"]
            if not verify_flotation_problem(problem):
                raise AssertionError(f"flotation failed verification at {current}")
        problems.append(problem)
    return problems
