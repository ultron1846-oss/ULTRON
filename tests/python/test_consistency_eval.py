"""The arithmetic of generation 13, tested without a model.

The tool's claims are all of the form "at this coverage, that precision". If the counting is
wrong, a model result reads fine and means nothing, so the counting is what gets tested.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from consistency_eval import (  # noqa: E402
    Draw,
    apply_policies,
    consensus_answer,
    greedy_answer,
    majority,
    policies_for,
    score,
    union_answer,
)


def draw(question="47 + 58", reference="105", greedy="105 <|endoftext|>",
         samples=None, task="double") -> Draw:
    return Draw(question, reference, greedy, samples if samples is not None else [], task)


class MajorityTests(unittest.TestCase):
    def test_counts_duplicates(self):
        self.assertEqual(majority(["105", "105", "113"]), ("105", 2))

    def test_no_answer_is_empty_not_zero(self):
        self.assertEqual(majority(["", "", "the answer is"]), ("", 0))

    def test_tie_breaks_independently_of_insertion_order(self):
        # Numerically smallest wins, so the answer does not depend on draw order.
        self.assertEqual(majority(["9", "47"]), ("9", 1))
        self.assertEqual(majority(["47", "9"]), ("9", 1))

    def test_only_the_final_integer_is_read(self):
        self.assertEqual(majority(["47 + 58 = 105"])[0], "105")


class ScoreTests(unittest.TestCase):
    def test_precision_of_nothing_answered_is_zero(self):
        self.assertEqual(score([]), {"answered": 0, "correct": 0, "precision": 0.0})

    def test_precision_counts_exact_matches(self):
        self.assertEqual(score([("105", "105"), ("113", "105")])["precision"], 0.5)


class PolicyTests(unittest.TestCase):
    def test_greedy_reads_the_greedy_field_not_the_samples(self):
        # The defect this test exists for: samples[0] is a temperature-0.8 draw.
        d = draw(greedy="105 <|endoftext|>", samples=["113", "113"])
        self.assertEqual(greedy_answer(d), "105")

    def test_consensus_abstains_below_k(self):
        two = draw(samples=["105", "105", "113", "113", "113"])
        self.assertEqual(consensus_answer(3)(two), "113")
        self.assertEqual(consensus_answer(4)(two), "")

    def test_union_prefers_the_verifier_over_the_majority(self):
        # 47 + 58 = 105; three samples say 113 and one says 105, which the checker confirms.
        d = draw(question="47 + 58", reference="105",
                 samples=["113", "113", "113", "105"])
        self.assertEqual(union_answer(3)(d), "105")

    def test_policies_cover_every_k_asked_for(self):
        names = policies_for(5)
        self.assertEqual(list(names)[:2], ["greedy", "verifier"])
        self.assertIn("consensus_2", names)
        self.assertIn("consensus_5", names)
        self.assertIn("union_3", names)
        self.assertIn("union_4", names)


class ApplyTests(unittest.TestCase):
    def test_coverage_and_by_task_are_per_task(self):
        draws = [draw(reference="105", samples=["105"], task="double"),
                 draw(reference="7", samples=["8"], task="single")]
        results = apply_policies(draws, {"consensus": consensus_answer(1)})
        self.assertEqual(results["consensus"]["coverage"], 1.0)
        self.assertEqual(results["consensus"]["by_task"]["double"]["correct"], 1)
        self.assertEqual(results["consensus"]["by_task"]["single"]["correct"], 0)

    def test_abstaining_policy_reports_zero_coverage_rather_than_vanishing(self):
        draws = [draw(samples=["105"])]
        results = apply_policies(draws, {"strict": consensus_answer(5)})
        self.assertEqual(results["strict"]["coverage"], 0.0)
        self.assertEqual(results["strict"]["by_task"]["double"]["coverage"], 0.0)


if __name__ == "__main__":
    unittest.main()
