"""Bounded exact permutations and combinations exercise family."""
from __future__ import annotations

import math
import random
from typing import Any

TOPIC = "permutations_and_combinations"
VERIFIER = "independent_multiplicative_recurrence_permutation_combination_check"


def _maximum_population(difficulty: int) -> int:
    return min(20, 4 * difficulty + 4)


def _canonical(
    seed: int,
    difficulty: int,
    population: int,
    selected: int,
    selection_type: str,
) -> dict[str, Any]:
    numerator = math.factorial(population)
    if selection_type == "permutation":
        denominator = math.factorial(population - selected)
        expression = f"{population}P{selected}"
        description = "ordered selections"
        formula = "n!/(n-r)!"
    else:
        denominator = math.factorial(selected) * math.factorial(population - selected)
        expression = f"{population}C{selected}"
        description = "unordered selections"
        formula = "n!/(r!(n-r)!)"
    count = numerator // denominator
    order_text = "order matters" if selection_type == "permutation" else "order does not matter"
    return {
        "id": f"university-{TOPIC}-{seed}-{difficulty}",
        "seed": seed,
        "grade_band": "University",
        "topic": TOPIC,
        "subtopic": "permutations and combinations of distinct elements without replacement",
        "difficulty": difficulty,
        "problem": (
            f"There are {population} distinct elements. How many {description} of "
            f"{selected} elements can be made without replacement, when {order_text}?"
        ),
        "steps": [
            "Identify the population n and selection size r.",
            f"Use the {selection_type} counting formula {formula}.",
            f"Evaluate {expression} exactly to obtain {count}.",
        ],
        "answer": str(count),
        "answer_type": "integer",
        "ingredients": {
            "topic": TOPIC,
            "population": population,
            "selected": selected,
            "selection_type": selection_type,
            "count": count,
        },
        "verifier": VERIFIER,
    }


def build_permutations_combinations_fields(rng: random.Random, difficulty: int):
    maximum = _maximum_population(difficulty)
    population = rng.randint(2, maximum)
    selected = rng.randint(0, population)
    selection_type = rng.choice(("permutation", "combination"))
    fields = _canonical(0, difficulty, population, selected, selection_type)
    fields.pop("id")
    fields.pop("seed")
    return fields, lambda: verify_permutations_combinations_problem({
        **fields,
        "id": f"university-{TOPIC}-0-{difficulty}",
        "seed": 0,
    })


def _independent_count(population: int, selected: int, selection_type: str) -> int:
    """Compute nPr/nCr via multiplicative recurrences, separate from factorial formatting."""
    if selection_type == "permutation":
        result = 1
        for value in range(population - selected + 1, population + 1):
            result *= value
        return result

    smaller_side = min(selected, population - selected)
    result = 1
    for index in range(1, smaller_side + 1):
        result = (result * (population - smaller_side + index)) // index
    return result


def verify_permutations_combinations_problem(problem: dict) -> bool:
    """Independently recompute nPr/nCr, then validate the canonical exercise object."""
    try:
        if not isinstance(problem, dict) or problem.get("topic") != TOPIC:
            return False
        seed = problem.get("seed")
        difficulty = problem.get("difficulty")
        if not isinstance(seed, int) or isinstance(seed, bool):
            return False
        if (
            not isinstance(difficulty, int)
            or isinstance(difficulty, bool)
            or difficulty not in (1, 2, 3, 4, 5)
        ):
            return False
        data = problem.get("ingredients")
        if not isinstance(data, dict) or data.get("topic") != TOPIC:
            return False
        population = data.get("population")
        selected = data.get("selected")
        selection_type = data.get("selection_type")
        if (
            not isinstance(population, int)
            or isinstance(population, bool)
            or not 2 <= population <= _maximum_population(difficulty)
            or not isinstance(selected, int)
            or isinstance(selected, bool)
            or not 0 <= selected <= population
            or selection_type not in ("permutation", "combination")
        ):
            return False
        independently_recomputed = _independent_count(
            population, selected, selection_type
        )
        expected = _canonical(seed, difficulty, population, selected, selection_type)
        return (
            expected["ingredients"]["count"] == independently_recomputed
            and problem == expected
        )
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
        return False
