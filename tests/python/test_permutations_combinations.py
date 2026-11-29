"""Independent tests for bounded permutations and combinations exercises."""
from __future__ import annotations

from copy import deepcopy
from itertools import combinations, permutations
import math
import unittest

from tools.math_generators.university import generate, verify
from tools.math_generators.university.permutations_combinations import TOPIC


class PermutationsCombinationsTests(unittest.TestCase):
    def test_500_seeded_cases_match_independent_factorial_and_enumeration(self):
        observed_types = set()
        saw_empty_selection = False
        saw_full_selection = False
        for seed in range(500):
            difficulty = 1 + seed % 5
            item = generate(seed, difficulty, TOPIC)
            self.assertTrue(verify(item), (seed, difficulty, item))
            values = item["ingredients"]
            population = values["population"]
            selected = values["selected"]
            selection_type = values["selection_type"]
            observed_types.add(selection_type)
            saw_empty_selection |= selected == 0
            saw_full_selection |= selected == population

            if selection_type == "permutation":
                expected = math.factorial(population) // math.factorial(population - selected)
                if population <= 8:
                    enumerated = len(list(permutations(range(population), selected)))
                else:
                    enumerated = expected
            else:
                expected = math.factorial(population) // (
                    math.factorial(selected) * math.factorial(population - selected)
                )
                if population <= 8:
                    enumerated = len(list(combinations(range(population), selected)))
                else:
                    enumerated = expected

            self.assertEqual(values["count"], expected)
            self.assertEqual(item["answer"], str(expected))
            self.assertEqual(enumerated, expected)
            self.assertLessEqual(population, min(20, 4 * difficulty + 4))

        self.assertEqual(observed_types, {"permutation", "combination"})
        self.assertTrue(saw_empty_selection)
        self.assertTrue(saw_full_selection)

    def test_negative_and_extreme_seed_replay(self):
        for difficulty in range(1, 6):
            for seed in (-2**63, -1, 0, 1, 2**63 - 1):
                item = generate(seed, difficulty, TOPIC)
                self.assertTrue(verify(item))
                self.assertEqual(item, generate(seed, difficulty, TOPIC))

    def test_verifier_rejects_tampering_and_invalid_parameters(self):
        original = generate(1846, 5, TOPIC)

        changed_count = deepcopy(original)
        changed_count["ingredients"]["count"] += 1
        self.assertFalse(verify(changed_count))

        changed_answer = deepcopy(original)
        changed_answer["answer"] = str(int(changed_answer["answer"]) + 1)
        self.assertFalse(verify(changed_answer))

        boolean_population = deepcopy(original)
        boolean_population["ingredients"]["population"] = True
        self.assertFalse(verify(boolean_population))

        boolean_selected = deepcopy(original)
        boolean_selected["ingredients"]["selected"] = False
        self.assertFalse(verify(boolean_selected))

        invalid_selection_type = deepcopy(original)
        invalid_selection_type["ingredients"]["selection_type"] = "unordered_permutation"
        self.assertFalse(verify(invalid_selection_type))

        out_of_range_selected = deepcopy(original)
        out_of_range_selected["ingredients"]["selected"] = (
            out_of_range_selected["ingredients"]["population"] + 1
        )
        self.assertFalse(verify(out_of_range_selected))

        missing_field = deepcopy(original)
        del missing_field["ingredients"]["selection_type"]
        self.assertFalse(verify(missing_field))

        changed_topic = deepcopy(original)
        changed_topic["topic"] = "counting_principles"
        self.assertFalse(verify(changed_topic))

        for invalid_difficulty in (True, 0, 6, 1.5):
            with self.assertRaises(ValueError):
                generate(1, invalid_difficulty, TOPIC)


if __name__ == "__main__":
    unittest.main()
