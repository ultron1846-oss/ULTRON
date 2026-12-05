"""Optics problems with rational answers.

Two shapes chosen so the trigonometry disappears:

* *critical angle* - the answer asked for is ``sin θ_c = n₂/n₁``, which is a
  ratio of refractive indices and therefore rational, while the angle itself is
  not. Verification checks the physics on both sides of the answer: total internal
  reflection must occur at a sine slightly above the critical value and must fail
  slightly below it.
* *lens imaging* - integer object distances and focal lengths with the thin-lens
  equation, which is linear in reciprocals and gives a rational image distance and
  magnification. Verification feeds the result back through the core's
  image-equation checker.

Asking for the sine rather than the angle is the whole trick: it turns an
irrational answer into an exact one without approximating anything.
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

from ultron_core.waves import (  # noqa: E402
    check_image_equation,
    critical_angle_sine,
    image_distance,
    magnification,
    total_internal_reflection,
)

TOPIC = "waves"
TITLE = "critical angles and lens imaging"

MAX_SEED = 10_000

#: Index pairs with the denser medium first, so a critical angle exists.
INDEX_PAIRS = (("1.5", "1"), ("2", "1"), ("1.33", "1"), ("1.6", "1.5"), ("2.5", "1"))


@dataclass(frozen=True)
class CriticalAngleProblem:
    """The sine of the critical angle between two media."""

    seed: int
    denser: Fraction
    rarer: Fraction
    sine: Fraction
    verification: str = "reflection required just above the sine and refused just below"

    def prompt(self) -> str:
        return (
            f"Light travels in a medium of refractive index {_pretty(self.denser)} "
            f"towards a boundary with a medium of index {_pretty(self.rarer)}. "
            "What is the sine of the critical angle? Give a fraction."
        )

    def answer(self) -> dict[str, str]:
        return {"sin_critical_angle": _pretty(self.sine)}

    def to_dict(self) -> dict[str, Any]:
        return {"topic": TOPIC, "seed": self.seed, "prompt": self.prompt(),
                "answer": self.answer(), "verification": self.verification}


@dataclass(frozen=True)
class LensProblem:
    """Image distance and magnification for a converging lens."""

    seed: int
    focal_length: Fraction
    object_distance: Fraction
    image_distance: Fraction
    magnification: Fraction
    verification: str = "fed back through the core's image-equation checker"

    def prompt(self) -> str:
        return (
            f"An object stands {_pretty(self.object_distance)} cm from a converging "
            f"lens of focal length {_pretty(self.focal_length)} cm. Where is the "
            "image, in cm, and what is its magnification?"
        )

    def answer(self) -> dict[str, str]:
        return {
            "image_distance_cm": _pretty(self.image_distance),
            "magnification": _pretty(self.magnification),
        }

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


def build_critical_angle_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    denser, rarer = INDEX_PAIRS[rng.randrange(len(INDEX_PAIRS))]
    sine = critical_angle_sine(denser, rarer)
    problem = CriticalAngleProblem(
        seed=seed, denser=Fraction(denser), rarer=Fraction(rarer), sine=sine
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_critical_angle_problem(problem: CriticalAngleProblem) -> bool:
    """Reflection just above the sine, refraction just below it."""
    if not isinstance(problem, CriticalAngleProblem):
        raise TypeError("expected a CriticalAngleProblem")
    above = min(problem.sine + Fraction(1, 1000), Fraction(999, 1000))
    below = problem.sine - Fraction(1, 1000)
    if above <= problem.sine or below < 0:
        return False
    if not total_internal_reflection(problem.denser, problem.rarer, above):
        return False
    return not total_internal_reflection(problem.denser, problem.rarer, below)


def build_lens_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    focal = Fraction(rng.choice((4, 5, 6, 8, 10)))
    distance = Fraction(rng.choice((12, 15, 18, 20, 24, 30)))
    if distance <= focal:
        distance = 3 * focal
    image = image_distance(focal, distance)
    problem = LensProblem(
        seed=seed,
        focal_length=focal,
        object_distance=distance,
        image_distance=image,
        magnification=magnification(distance, image),
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_lens_problem(problem: LensProblem) -> bool:
    """Check the image equation and the magnification definition."""
    if not isinstance(problem, LensProblem):
        raise TypeError("expected a LensProblem")
    if not check_image_equation(problem.focal_length, problem.object_distance,
                                problem.image_distance):
        return False
    expected = -problem.image_distance / problem.object_distance
    if expected != problem.magnification:
        return False
    # A real image from a converging lens is inverted beyond the focal point.
    return problem.image_distance > 0


def generate(count: int = 5, *, seed: int = 0) -> list:
    """A deterministic block of optics problems, each verified."""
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
            problem = build_critical_angle_fields(current)["problem"]
            if not verify_critical_angle_problem(problem):
                raise AssertionError(f"critical angle failed verification at {current}")
        else:
            problem = build_lens_fields(current)["problem"]
            if not verify_lens_problem(problem):
                raise AssertionError(f"lens failed verification at {current}")
        problems.append(problem)
    return problems
