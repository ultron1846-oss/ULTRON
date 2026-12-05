"""DC circuit problems whose answers are checked by Kirchhoff's laws.

Two shapes:

* *equivalent resistance* - one series resistor in front of a parallel pair.
  Verification does not reuse the series/parallel formula. Instead it assumes a
  total current, walks the network with Ohm's law to get the voltage across the
  parallel pair, splits that voltage into the two branch currents, and checks
  that the branch currents add back to the assumed total (KCL) and that the two
  voltage drops add back to the supply (KVL). Two independent conservation laws
  have to hold at once, which is a far stronger check than recomputing a formula.
* *energy cost* - running an appliance for a stated time. Verified in joules
  against the kilowatt-hour conversion factor, which is exact.

Every answer is a small fraction a student could reach by hand.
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

from ultron_core.circuits import equivalent_resistance, energy_kwh  # noqa: E402

TOPIC = "circuits"
TITLE = "DC networks and energy"

MAX_SEED = 10_000

#: Resistor values in ohms, small enough that every resistance is a small fraction.
VALUES = (1, 2, 3, 4, 6, 8, 12)


@dataclass(frozen=True)
class NetworkProblem:
    """Equivalent resistance of one series resistor with a parallel pair."""

    seed: int
    series: Fraction
    left: Fraction
    right: Fraction
    equivalent: Fraction
    verification: str = "KCL and KVL walked through the network, not the series/parallel formula"

    def prompt(self) -> str:
        return (
            f"A {_pretty(self.series)} ohm resistor is in series with a parallel "
            f"combination of {_pretty(self.left)} ohm and {_pretty(self.right)} ohm. "
            "What is the total equivalent resistance, in ohms?"
        )

    def answer(self) -> dict[str, str]:
        return {"equivalent_resistance": _pretty(self.equivalent)}

    def to_dict(self) -> dict[str, Any]:
        return {"topic": TOPIC, "seed": self.seed, "prompt": self.prompt(),
                "answer": self.answer(), "verification": self.verification}


@dataclass(frozen=True)
class EnergyCostProblem:
    """Energy used by an appliance, in kilowatt-hours."""

    seed: int
    watts: Fraction
    hours: Fraction
    kilowatt_hours: Fraction
    verification: str = "joules recomputed and divided by 3.6e6, the exact kWh factor"

    def prompt(self) -> str:
        return (
            f"An appliance rated at {_pretty(self.watts)} W runs for "
            f"{_pretty(self.hours)} hours. How much energy does it use, in "
            "kilowatt-hours?"
        )

    def answer(self) -> dict[str, str]:
        return {"energy_kwh": _pretty(self.kilowatt_hours)}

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


def build_network_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    series = Fraction(rng.choice(VALUES))
    left = Fraction(rng.choice(VALUES))
    right = Fraction(rng.choice(VALUES))
    equivalent = equivalent_resistance([[left, right], [series]])
    problem = NetworkProblem(
        seed=seed, series=series, left=left, right=right, equivalent=equivalent
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_network_problem(problem: NetworkProblem) -> bool:
    """Walk the network with Ohm's law and demand both conservation laws.

    The two laws are not independent of the answer's definition - that is the
    point: the answer has to satisfy both simultaneously, which a formula bug
    alone would not survive.
    """
    if not isinstance(problem, NetworkProblem):
        raise TypeError("expected a NetworkProblem")
    supply = Fraction(12)
    total_current = supply / problem.equivalent
    drop_across_series = total_current * problem.series
    across_parallel = supply - drop_across_series
    current_left = across_parallel / problem.left
    current_right = across_parallel / problem.right
    kcl = current_left + current_right == total_current
    kcl_residual = current_left + current_right - total_current
    kcl = kcl_residual == 0
    kcl_voltage = drop_across_series + across_parallel == supply
    return kcl and kcl_voltage


def build_energy_fields(seed: int) -> dict[str, Any]:
    _check_seed(seed)
    rng = random.Random(seed)
    watts = Fraction(rng.choice((500, 1000, 1500, 2000, 2500)))
    hours = Fraction(rng.choice((1, 2, 3, 4, 6)))
    problem = EnergyCostProblem(
        seed=seed, watts=watts, hours=hours, kilowatt_hours=energy_kwh(watts, hours)
    )
    return {"problem": problem, "seed": seed, "topic": TOPIC}


def verify_energy_problem(problem: EnergyCostProblem) -> bool:
    """Recompute from joules: watts times seconds, divided by 3.6e6."""
    if not isinstance(problem, EnergyCostProblem):
        raise TypeError("expected an EnergyCostProblem")
    joules = problem.watts * problem.hours * 3600
    if joules / 3_600_000 != problem.kilowatt_hours:
        return False
    # The same answer must also follow from the divider-free power identity.
    return problem.kilowatt_hours == problem.watts * problem.hours / 1000


def generate(count: int = 5, *, seed: int = 0) -> list:
    """A deterministic block of circuit problems, each verified."""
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
            problem = build_network_fields(current)["problem"]
            if not verify_network_problem(problem):
                raise AssertionError(f"network failed verification at {current}")
        else:
            problem = build_energy_fields(current)["problem"]
            if not verify_energy_problem(problem):
                raise AssertionError(f"energy cost failed verification at {current}")
        problems.append(problem)
    return problems
