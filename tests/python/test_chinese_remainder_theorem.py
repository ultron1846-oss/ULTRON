"""Independent seeded and adversarial tests for the bounded Chinese remainder family."""
from __future__ import annotations

from copy import deepcopy
import math
import unittest

from tools.math_generators.university import generate, verify
from tools.math_generators.university.chinese_remainder import TOPIC


class ChineseRemainderTheoremTests(unittest.TestCase):
    def test_independent_crt_invariants_and_boundaries(self):
        for seed in range(500):
            difficulty = 1 + seed % 5
            item = generate(seed, difficulty, TOPIC)
            self.assertTrue(verify(item), (seed, difficulty, item))

            ingredients = item["ingredients"]
            moduli = ingredients["moduli"]
            residues = ingredients["residues"]
            expected_count = 2 if difficulty <= 2 else 3
            self.assertEqual(len(moduli), expected_count)
            self.assertEqual(len(residues), expected_count)
            self.assertEqual(len(set(moduli)), expected_count)
            self.assertTrue(all(2 <= value <= (7, 11, 13, 17, 23)[difficulty - 1] for value in moduli))
            self.assertTrue(
                all(math.gcd(left, right) == 1
                    for index, left in enumerate(moduli)
                    for right in moduli[index + 1:])
            )

            period = math.prod(moduli)
            self.assertEqual(ingredients["combined_modulus"], period)
            reconstructed = 0
            for residue, modulus in zip(residues, moduli):
                partial_period = period // modulus
                reconstructed += (
                    residue * partial_period * pow(partial_period, -1, modulus)
                )
            reconstructed %= period
            expected_answer = f"x={reconstructed} (mod {period})"
            self.assertEqual(item["answer"], expected_answer)
            self.assertTrue(all(reconstructed % m == r for r, m in zip(residues, moduli)))

            # Exhaustively check uniqueness for a deterministic subset of seeds.
            if seed % 17 == 0:
                solutions = [
                    value for value in range(period)
                    if all(value % modulus == residue for residue, modulus in zip(residues, moduli))
                ]
                self.assertEqual(solutions, [reconstructed])

        for difficulty in range(1, 6):
            for seed in (-2**63, -1, 0, 1, 2**63 - 1):
                self.assertTrue(verify(generate(seed, difficulty, TOPIC)))

    def test_independent_verifier_rejects_tampered_and_malformed_items(self):
        original = generate(731, 5, TOPIC)

        non_coprime = deepcopy(original)
        non_coprime["ingredients"]["moduli"][1] = non_coprime["ingredients"]["moduli"][0]
        non_coprime["ingredients"]["residues"][1] %= non_coprime["ingredients"]["moduli"][1]
        self.assertFalse(verify(non_coprime))

        out_of_range_residue = deepcopy(original)
        out_of_range_residue["ingredients"]["residues"][0] = (
            out_of_range_residue["ingredients"]["moduli"][0]
        )
        self.assertFalse(verify(out_of_range_residue))

        boolean_residue = deepcopy(original)
        boolean_residue["ingredients"]["residues"][0] = True
        self.assertFalse(verify(boolean_residue))

        wrong_period = deepcopy(original)
        wrong_period["ingredients"]["combined_modulus"] += 1
        self.assertFalse(verify(wrong_period))

        noncanonical_representative = deepcopy(original)
        period = noncanonical_representative["ingredients"]["combined_modulus"]
        solution = int(noncanonical_representative["answer"].split("=", 1)[1].split(" ", 1)[0])
        noncanonical_representative["answer"] = f"x={solution + period} (mod {period})"
        self.assertFalse(verify(noncanonical_representative))

        malformed_moduli = deepcopy(original)
        malformed_moduli["ingredients"]["moduli"] = [2, False, 5]
        self.assertFalse(verify(malformed_moduli))

        missing_ingredient = deepcopy(original)
        del missing_ingredient["ingredients"]["residues"]
        self.assertFalse(verify(missing_ingredient))

        wrong_topic = deepcopy(original)
        wrong_topic["topic"] = "modular_arithmetic"
        self.assertFalse(verify(wrong_topic))

    def test_seed_difficulty_and_replay_contract(self):
        for difficulty in range(1, 6):
            first = generate(20261129 + difficulty, difficulty, TOPIC)
            replay = generate(20261129 + difficulty, difficulty, TOPIC)
            self.assertEqual(first, replay)
            self.assertEqual(first["verifier"], "independent_exact_chinese_remainder_theorem_check")

        with self.assertRaises(ValueError):
            generate(1, True, TOPIC)
        with self.assertRaises(ValueError):
            generate(1, 6, TOPIC)
        with self.assertRaises(ValueError):
            generate(1, 1, "unknown_topic")


if __name__ == "__main__":
    unittest.main()
