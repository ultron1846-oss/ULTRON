"""Constant-acceleration problems with exactly verified answers.

Generation uses the core's kinematics; verification uses a *different* pair of
identities, so the two routes cannot share a bug:

* the generator computes ``s = u t + a t^2 / 2`` and ``v = u + a t``;
* the verifier checks the same answer against the average-velocity identity
  ``s = (u + v) t / 2`` and the work-energy identity ``v^2 - u^2 = 2 a s``.

If either identity fails, the problem is rejected before it can enter a dataset.
All quantities are rational, so these are equalities, not tolerance checks.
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

from ultron_core.mechanics import motion  # noqa: E402
from ultron_core.units import quantity  # noqa: E402

TOPIC = "mechanics"
TITLE = "constant-acceleration kinematics"

MAX_SEED = 10_000


@dataclass(frozen=True)
class MechanicsProblem:
    """One kinematics question with its exact answer."""

    seed: int
    initial_velocity: Fraction
    acceleration: Fraction
    time: Fraction
    displacement: Fraction
    final_velocity: Fraction
    verification: str = "average-velocity and work-energy identities"

    def prompt(self) -> str:
        return (
            f"A body starts at {_pretty(self.initial_velocity)} m/s and accelerates "
            f"at {_pretty(self.acceleration)} m/s^2 for {_pretty(self.time)} s. "
            "What is its displacement, and its final velocity?"
        )

    def answer(self) -> dict[str, str]:
        return {
            "displacement_m": _pretty(self.displacement),
            "final_velocity_m_s": _pretty(self.final_velocity),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": TOPIC,
            "seed": self.seed,
            "prompt": self.prompt(),
            "answer": self.answer(),
            "verification": self.verification,
        }


def _pretty(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def build_mechanics_fields(seed: int) -> dict[str, Any]:
    """Build one problem deterministically from a seed."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if seed < 0 or seed >= MAX_SEED:
        raise ValueError(f"seed must lie in [0, {MAX_SEED})")
    rng = random.Random(seed)
    initial = Fraction(rng.randint(-10, 20))
    acceleration = Fraction(rng.randint(-5, 6))
    duration = Fraction(rng.randint(1, 12))
    result = motion(quantity(initial, "m/s"), quantity(acceleration, "m/s^2"),
                    quantity(duration, "s"))
    problem = MechanicsProblem(
        seed=seed,
        initial_velocity=initial,
        acceleration=acceleration,
        time=duration,
        displacement=result.displacement.si_value,
        final_velocity=result.final_velocity.si_value,
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_mechanics_problem(problem: MechanicsProblem) -> bool:
    """Check the answer against two identities the generator did not use.

    ``s = (u + v) t / 2`` and ``v^2 - u^2 = 2 a s`` together pin down the triple,
    and neither is the expression the generator evaluated.
    """
    if not isinstance(problem, MechanicsProblem):
        raise TypeError("expected a MechanicsProblem")
    if problem.time <= 0:
        return False
    average_form = (problem.initial_velocity + problem.final_velocity) * problem.time / 2
    if average_form != problem.displacement:
        return False
    energy_form = (problem.final_velocity ** 2 - problem.initial_velocity ** 2)
    if energy_form != 2 * problem.acceleration * problem.displacement:
        return False
    return problem.final_velocity == problem.initial_velocity + problem.acceleration * problem.time


def generate(count: int = 5, *, seed: int = 0) -> list[MechanicsProblem]:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if seed < 0 or seed >= MAX_SEED:
        raise ValueError(f"seed out of range: [0, {MAX_SEED})")
    if count < 0:
        raise ValueError("count must be non-negative")
    if count > 1000:
        raise ValueError("refusing to generate more than 1000 problems at once")
    problems: list[MechanicsProblem] = []
    for offset in range(count):
        field = build_mechanics_fields((seed + offset) % MAX_SEED)
        problem = field["problem"]
        if not verify_mechanics_problem(problem):
            raise AssertionError(
                f"generated problem failed verification at seed {problem.seed}"
            )
        problems.append(problem)
    return problems


if __name__ == "__main__":  # pragma: no cover
    for item in generate(3, seed=11):
        print(item.prompt())
        print(" ", item.answer())
