"""Bounded exact Chinese Remainder Theorem exercises for pairwise-coprime prime moduli."""
from __future__ import annotations

import math
import random
from typing import Any

TOPIC = "Chinese_remainder_theorem"
VERIFIER = "independent_exact_chinese_remainder_theorem_check"
_PRIMES_BY_DIFFICULTY = {
    1: (2, 3, 5, 7),
    2: (2, 3, 5, 7, 11),
    3: (2, 3, 5, 7, 11, 13),
    4: (2, 3, 5, 7, 11, 13, 17),
    5: (2, 3, 5, 7, 11, 13, 17, 19, 23),
}


def _canonical(
    seed: int,
    difficulty: int,
    moduli: tuple[int, ...],
    residues: tuple[int, ...],
    solution: int,
) -> dict[str, Any]:
    period = math.prod(moduli)
    congruences = "; ".join(
        f"x ≡ {residue} (mod {modulus})"
        for residue, modulus in zip(residues, moduli)
    )
    return {
        "id": f"university-{TOPIC}-{seed}-{difficulty}",
        "seed": seed,
        "grade_band": "University",
        "topic": TOPIC,
        "subtopic": "Chinese remainder theorem for pairwise-coprime prime moduli",
        "difficulty": difficulty,
        "problem": (
            f"Find the least nonnegative integer x satisfying {congruences}. "
            "The moduli are pairwise coprime."
        ),
        "steps": [
            "Confirm that the moduli are pairwise coprime.",
            "Combine the congruences using the Chinese remainder theorem.",
            f"Reduce the result to the least nonnegative representative modulo {period}.",
        ],
        "answer": f"x={solution} (mod {period})",
        "answer_type": "integer_congruence",
        "ingredients": {
            "topic": TOPIC,
            "moduli": list(moduli),
            "residues": list(residues),
            "combined_modulus": period,
        },
        "verifier": VERIFIER,
    }


def build_chinese_remainder_fields(rng: random.Random, difficulty: int):
    """Generate congruences from a hidden bounded solution, not by calling the verifier."""
    candidates = _PRIMES_BY_DIFFICULTY[difficulty]
    congruence_count = 2 if difficulty <= 2 else 3
    moduli = tuple(rng.sample(candidates, congruence_count))
    period = math.prod(moduli)
    hidden_solution = rng.randrange(period)
    residues = tuple(hidden_solution % modulus for modulus in moduli)
    fields = _canonical(0, difficulty, moduli, residues, hidden_solution)
    fields.pop("id")
    fields.pop("seed")
    return fields, lambda: verify_chinese_remainder_problem({
        **fields,
        "id": f"university-{TOPIC}-0-{difficulty}",
        "seed": 0,
    })


def verify_chinese_remainder_problem(problem: dict) -> bool:
    """Independently reconstruct the unique least nonnegative CRT solution."""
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
            or difficulty not in _PRIMES_BY_DIFFICULTY
        ):
            return False

        data = problem.get("ingredients")
        if not isinstance(data, dict) or data.get("topic") != TOPIC:
            return False
        raw_moduli = data.get("moduli")
        raw_residues = data.get("residues")
        expected_count = 2 if difficulty <= 2 else 3
        if (
            not isinstance(raw_moduli, list)
            or len(raw_moduli) != expected_count
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value not in _PRIMES_BY_DIFFICULTY[difficulty]
                for value in raw_moduli
            )
            or not isinstance(raw_residues, list)
            or len(raw_residues) != expected_count
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 0 <= value < modulus
                for value, modulus in zip(raw_residues, raw_moduli)
            )
        ):
            return False

        moduli = tuple(raw_moduli)
        residues = tuple(raw_residues)
        if any(math.gcd(left, right) != 1 for i, left in enumerate(moduli) for right in moduli[i + 1:]):
            return False

        period = math.prod(moduli)
        # Independent CRT reconstruction; pairwise coprimality guarantees each
        # modular inverse exists and the least representative is unique modulo M.
        reconstructed = 0
        for residue, modulus in zip(residues, moduli):
            partial_period = period // modulus
            inverse = pow(partial_period, -1, modulus)
            reconstructed += residue * partial_period * inverse
        reconstructed %= period

        expected = _canonical(seed, difficulty, moduli, residues, reconstructed)
        return problem == expected
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
        return False
