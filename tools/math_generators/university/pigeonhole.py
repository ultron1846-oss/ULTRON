"""Bounded exact Pigeonhole Principle guarantee exercises."""
from __future__ import annotations

import random
from typing import Any

TOPIC = "pigeonhole_principle"
VERIFIER = "independent_division_remainder_pigeonhole_check"


def _maximum_boxes(difficulty: int) -> int:
    return min(12, 2 * difficulty + 2)


def _maximum_objects(difficulty: int) -> int:
    return min(120, 18 * difficulty + 24)


def _canonical(seed: int, difficulty: int, objects: int, boxes: int) -> dict[str, Any]:
    guaranteed = (objects + boxes - 1) // boxes
    return {
        "id": f"university-{TOPIC}-{seed}-{difficulty}",
        "seed": seed,
        "grade_band": "University",
        "topic": TOPIC,
        "subtopic": "finite Pigeonhole Principle occupancy guarantees",
        "difficulty": difficulty,
        "problem": (
            f"Distribute {objects} distinct objects among {boxes} boxes. "
            "What is the smallest number of objects that must be in at least one box?"
        ),
        "steps": [
            "Let q be the proposed guaranteed occupancy in one box.",
            f"If every box held at most q−1 objects, the total would be at most {boxes}×(q−1).",
            f"The Pigeonhole Principle gives q=ceil({objects}/{boxes})={guaranteed}.",
        ],
        "answer": f"at least {guaranteed} objects",
        "answer_type": "integer",
        "ingredients": {
            "topic": TOPIC,
            "object_count": objects,
            "box_count": boxes,
            "guaranteed_occupancy": guaranteed,
        },
        "verifier": VERIFIER,
    }


def build_pigeonhole_fields(rng: random.Random, difficulty: int):
    boxes = rng.randint(2, _maximum_boxes(difficulty))
    objects = rng.randint(boxes + 1, _maximum_objects(difficulty))
    fields = _canonical(0, difficulty, objects, boxes)
    fields.pop("id")
    fields.pop("seed")
    return fields, lambda: verify_pigeonhole_problem({
        **fields,
        "id": f"university-{TOPIC}-0-{difficulty}",
        "seed": 0,
    })


def verify_pigeonhole_problem(problem: dict) -> bool:
    """Independently derive the ceiling with quotient/remainder, then compare the full item."""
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
        objects = data.get("object_count")
        boxes = data.get("box_count")
        if (
            not isinstance(objects, int)
            or isinstance(objects, bool)
            or not 1 <= objects <= _maximum_objects(difficulty)
            or not isinstance(boxes, int)
            or isinstance(boxes, bool)
            or not 2 <= boxes <= _maximum_boxes(difficulty)
            or objects <= boxes
        ):
            return False

        quotient, remainder = divmod(objects, boxes)
        independently_guaranteed = quotient + (1 if remainder else 0)
        expected = _canonical(seed, difficulty, objects, boxes)
        return (
            expected["ingredients"]["guaranteed_occupancy"] == independently_guaranteed
            and problem == expected
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
