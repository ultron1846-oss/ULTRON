"""Seeded, exhaustive-boundary, and adversarial Pigeonhole Principle tests."""
from __future__ import annotations

from copy import deepcopy
import unittest

from tools.math_generators.university import generate, verify
from tools.math_generators.university.pigeonhole import TOPIC


class PigeonholePrincipleTests(unittest.TestCase):
    def test_500_seeded_items_match_division_remainder_invariants(self):
        for seed in range(500):
            difficulty = 1 + seed % 5
            item = generate(seed, difficulty, TOPIC)
            self.assertTrue(verify(item), (seed, difficulty, item))
            values = item["ingredients"]
            objects = values["object_count"]
            boxes = values["box_count"]
            quotient, remainder = divmod(objects, boxes)
            expected = quotient + (1 if remainder else 0)

            self.assertEqual(values["guaranteed_occupancy"], expected)
            self.assertEqual(item["answer"], f"at least {expected} objects")
            self.assertLessEqual(boxes, min(12, 2 * difficulty + 2))
            self.assertLessEqual(objects, min(120, 18 * difficulty + 24))
            self.assertGreater(objects, boxes)
            self.assertLess(boxes * (expected - 1), objects)
            self.assertLessEqual(objects, boxes * expected)

    def test_exhaustive_small_integer_domain_satisfies_sharp_bound(self):
        for boxes in range(2, 13):
            for objects in range(boxes + 1, 121):
                guaranteed = (objects + boxes - 1) // boxes
                self.assertLess(boxes * (guaranteed - 1), objects)
                self.assertLessEqual(objects, boxes * guaranteed)
                self.assertEqual(guaranteed, (objects + boxes - 1) // boxes)

    def test_negative_and_extreme_seed_replay(self):
        for difficulty in range(1, 6):
            for seed in (-2**63, -1, 0, 1, 2**63 - 1):
                item = generate(seed, difficulty, TOPIC)
                self.assertTrue(verify(item))
                self.assertEqual(item, generate(seed, difficulty, TOPIC))

    def test_verifier_rejects_tampered_and_invalid_items(self):
        original = generate(1846, 5, TOPIC)

        changed_guarantee = deepcopy(original)
        changed_guarantee["ingredients"]["guaranteed_occupancy"] += 1
        self.assertFalse(verify(changed_guarantee))

        changed_answer = deepcopy(original)
        changed_answer["answer"] = "at least 1 object"
        self.assertFalse(verify(changed_answer))

        boolean_objects = deepcopy(original)
        boolean_objects["ingredients"]["object_count"] = True
        self.assertFalse(verify(boolean_objects))

        boolean_boxes = deepcopy(original)
        boolean_boxes["ingredients"]["box_count"] = False
        self.assertFalse(verify(boolean_boxes))

        too_few_objects = deepcopy(original)
        too_few_objects["ingredients"]["object_count"] = (
            too_few_objects["ingredients"]["box_count"]
        )
        self.assertFalse(verify(too_few_objects))

        zero_boxes = deepcopy(original)
        zero_boxes["ingredients"]["box_count"] = 0
        self.assertFalse(verify(zero_boxes))

        missing_field = deepcopy(original)
        del missing_field["ingredients"]["box_count"]
        self.assertFalse(verify(missing_field))

        changed_topic = deepcopy(original)
        changed_topic["topic"] = "counting_principles"
        self.assertFalse(verify(changed_topic))

        for invalid_difficulty in (True, 0, 6, 1.5):
            with self.assertRaises(ValueError):
                generate(1, invalid_difficulty, TOPIC)


if __name__ == "__main__":
    unittest.main()
