"""Traces must be replayable, and the replay must actually refuse bad ones.

The value of a scratchpad target is that the intermediate work is checkable. A
test that only asserts "the trace exists" would pass on the restatement traces
this module replaces, so every test here asserts either that a correct trace
replays to the right integer or that a corrupted one is rejected.
"""

from __future__ import annotations

import random
import unittest

from ultron_core.column_arithmetic import (
    SUPPORTED_OPERATORS,
    TraceError,
    exact,
    record,
    replay,
    trace,
    verify,
)
from ultron_core.math_tokenizer import MathTokenizer


class ExactTests(unittest.TestCase):
    def test_operators_agree_with_python(self):
        self.assertEqual(exact("+", 4, 5), 9)
        self.assertEqual(exact("-", 9, 4), 5)
        self.assertEqual(exact("*", 6, 7), 42)

    def test_invalid_operands_and_operators_are_rejected(self):
        for args in ((True, 1), (1.5, 1), (-1, 2)):
            with self.subTest(args=args):
                with self.assertRaises((TypeError, ValueError)):
                    exact("+", *args)
        with self.assertRaises(ValueError):
            exact("-", 1, 2)
        with self.assertRaises(ValueError):
            exact("/", 4, 2)


class TraceShapeTests(unittest.TestCase):
    def test_addition_states_both_carries(self):
        lines = trace("+", 248, 319)
        self.assertTrue(lines[0].startswith("col 0: 8 + 9 + carry in 0 = 17"))
        self.assertIn("write 7 carry out 1", lines[0])
        self.assertEqual(lines[-1], "answer: 567")

    def test_a_final_carry_becomes_its_own_column(self):
        lines = trace("+", 999, 1)
        self.assertEqual(len(lines), 5)  # four columns plus the answer
        self.assertIn("carry in 1 = 1", lines[-2])
        self.assertEqual(replay("+", lines), 1000)

    def test_subtraction_shows_the_borrow_chain(self):
        lines = trace("-", 1000, 1)
        self.assertIn("borrow out 1", lines[0])
        self.assertIn("= -1", lines[0])
        self.assertEqual(replay("-", lines), 999)

    def test_multiplication_lists_one_partial_per_digit(self):
        lines = trace("*", 248, 39)
        self.assertEqual(len(lines), 3)  # two partials plus the answer
        self.assertIn("partial 0: 248 * 9 = 2232", lines)
        self.assertIn("partial 1: 248 * 3 = 744", lines)
        self.assertEqual(replay("*", lines), 9672)

    def test_zero_operands_produce_a_valid_trace(self):
        for operator in ("+", "*"):
            with self.subTest(operator=operator):
                lines = trace(operator, 0, 7)
                self.assertEqual(replay(operator, lines), exact(operator, 0, 7))

    def test_unsupported_operator_is_refused(self):
        with self.assertRaises(ValueError):
            trace("^", 2, 3)


class ReplayTests(unittest.TestCase):
    def test_every_random_trace_replays_and_verifies(self):
        rng = random.Random(20261204)
        for _ in range(120):
            a, b = rng.randrange(0, 1000), rng.randrange(0, 1000)
            lines = trace("+", a, b)
            self.assertEqual(replay("+", lines), a + b)
            self.assertEqual(verify("+", a, b, lines), a + b)
            lines = trace("*", a, b)
            self.assertEqual(replay("*", lines), a * b)
            self.assertEqual(verify("*", a, b, lines), a * b)
            large, small = max(a, b), min(a, b)
            lines = trace("-", large, small)
            self.assertEqual(replay("-", lines), large - small)
            self.assertEqual(verify("-", large, small, lines), large - small)

    def test_a_changed_digit_is_caught(self):
        lines = trace("+", 248, 319)
        lines[0] = lines[0].replace("write 7 carry out 1", "write 8 carry out 1")
        with self.assertRaisesRegex(TraceError, "digit/carry disagree"):
            replay("+", lines)

    def test_a_changed_carry_is_caught(self):
        lines = trace("+", 248, 319)
        lines[1] = lines[1].replace("carry in 1", "carry in 0")
        with self.assertRaisesRegex(TraceError, "receives carry 0"):
            replay("+", lines)

    def test_a_changed_answer_line_is_caught(self):
        lines = trace("-", 306, 34)
        lines[-1] = "answer: 271"
        with self.assertRaisesRegex(TraceError, "assembles to 272"):
            replay("-", lines)

    def test_a_partial_product_that_is_wrong_is_caught(self):
        lines = trace("*", 248, 39)
        lines[0] = "partial 0: 248 * 9 = 2233"
        with self.assertRaisesRegex(TraceError, "product is wrong"):
            replay("*", lines)

    def test_reordering_columns_is_caught(self):
        lines = trace("+", 248, 319)
        lines[0], lines[1] = lines[1], lines[0]
        with self.assertRaisesRegex(TraceError, "out of order"):
            replay("+", lines)

    def test_missing_answer_line_is_caught(self):
        lines = trace("+", 2, 3)[:-1]
        with self.assertRaisesRegex(TraceError, "no well-formed answer line"):
            replay("+", lines)

    def test_grammar_violations_are_caught(self):
        with self.assertRaisesRegex(TraceError, "grammar"):
            replay("+", ["col 0: 2 + 3 = 5", "answer: 5"])
        with self.assertRaises(TraceError):
            replay("+", [])
        with self.assertRaises(TypeError):
            replay("+", "col 0: 2 + 3 + carry in 0 = 5, write 5 carry out 0")

    def test_unwritten_carry_is_caught(self):
        lines = trace("+", 999, 1)[:-1]
        lines[-1] = lines[-1].replace("write 1 carry out 0", "write 1 carry out 1")
        lines.append("answer: 0001")
        with self.assertRaises(TraceError):
            replay("+", lines)


class VerifyTests(unittest.TestCase):
    def test_a_self_consistent_trace_of_different_operands_is_caught(self):
        """replay() cannot see the operands; verify() must.

        Swapping 248 and 319 yields an internally perfect trace of the right
        total, so only the operand check can tell it apart from the real one.
        """
        impostor = trace("+", 319, 248)
        self.assertEqual(replay("+", impostor), 567)
        with self.assertRaisesRegex(TraceError, "where 248 has 8"):
            verify("+", 248, 319, impostor)

    def test_a_trace_of_a_different_question_is_caught(self):
        impostor = trace("+", 111, 222)
        self.assertEqual(replay("+", impostor), 333)
        with self.assertRaisesRegex(TraceError, "replays to 333"):
            verify("+", 248, 319, impostor)

    def test_a_wrong_multiplier_digit_is_caught(self):
        lines = trace("*", 248, 39)
        tampered = list(lines)
        tampered[1] = "partial 1: 248 * 4 = 992"
        with self.assertRaisesRegex(TraceError, "12152"):
            verify("*", 248, 39, tampered)


class RecordTests(unittest.TestCase):
    def test_records_carry_provenance_and_the_trace_as_target(self):
        item = record("+", 248, 319).to_dict()
        self.assertEqual(item["input_text"], "248 + 319")
        self.assertEqual(item["exact_answer"], "567")
        self.assertEqual(item["topic"], "column_arithmetic")
        self.assertEqual(item["validation_status"], "trace_replayed")
        self.assertIn("replay()", item["provenance"])
        self.assertTrue(item["target_text"].startswith("col 0:"))
        self.assertTrue(item["target_text"].endswith("answer: 567"))

    def test_records_refuse_operands_that_cannot_be_traced(self):
        with self.assertRaises(ValueError):
            record("-", 1, 9)

    def test_trace_text_is_inside_the_model_vocabulary(self):
        """A trace the tokenizer cannot represent is not a usable target."""
        tokenizer = MathTokenizer()
        for operator in SUPPORTED_OPERATORS:
            item = record(operator, 248, 39)
            ids = tokenizer.encode(item.target_text, add_bos=True, add_eos=True)
            self.assertGreater(len(ids), 3)
            self.assertLess(len(ids), 2048)
            # Round trip through the vocabulary: decoding must reproduce the text.
            self.assertEqual(tokenizer.decode(ids[1:-1]), item.target_text)


if __name__ == "__main__":
    unittest.main()
