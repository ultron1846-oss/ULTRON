"""The four renderings must say the same arithmetic, or the comparison is between tasks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultron_core.prompt_variants import ARMS, PromptError, operands, variants  # noqa: E402


class OperandTests(unittest.TestCase):
    def test_two_operands_are_read_in_order(self):
        self.assertEqual(operands("What is 47 + 58?"), (47, 58))

    def test_three_operands_are_read_in_order(self):
        self.assertEqual(operands("What is 1 + 4 + 5?"), (1, 4, 5))

    def test_zero_and_multi_digit_operands_survive(self):
        self.assertEqual(operands("What is 0 + 105?"), (0, 105))

    def test_a_question_without_numbers_is_refused(self):
        with self.assertRaises(PromptError):
            operands("What is the answer?")


class VariantTests(unittest.TestCase):
    def test_every_arm_is_present_in_the_reported_order(self):
        self.assertEqual(tuple(variants("What is 47 + 58?")), ARMS)

    def test_the_control_is_the_question_unchanged(self):
        self.assertEqual(variants("What is 47 + 58?")["control"], "What is 47 + 58?")

    def test_the_reworded_arm_keeps_both_operands(self):
        text = variants("What is 47 + 58?")["reworded"]
        self.assertEqual(operands(text), (47, 58))
        self.assertNotIn("What is", text)

    def test_the_reworded_arm_reads_as_a_three_term_sentence(self):
        self.assertEqual(variants("What is 1 + 4 + 5?")["reworded"], "Add 1, 4, and 5.")

    def test_the_decorated_arm_contains_the_training_wording(self):
        text = variants("What is 47 + 58?")["decorated"]
        self.assertIn("What is 47 + 58?", text)
        self.assertTrue(text.startswith("Please"))

    def test_the_compressed_arm_is_the_bare_expression(self):
        self.assertEqual(variants("What is 47 + 58?")["compressed"], "47 + 58 =")

    def test_no_arm_changes_the_answer_format(self):
        # Every arm ends where the answer starts; none of them asks for working or words.
        for text in variants("What is 47 + 58?").values():
            self.assertNotIn("show your work", text.lower())
            self.assertNotIn("explain", text.lower())


if __name__ == "__main__":
    unittest.main()
