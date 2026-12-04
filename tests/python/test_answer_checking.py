"""Tests for recomputing an answer from its question.

The failure that matters is a checker that says "verified" because it did not
understand the question. So every template gets three tests: a true row, a row
whose answer has been changed (must be *disagreed*, not "unchecked"), and a
question outside its scope (must be refused, never guessed).
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core import answer_checking as checking  # noqa: E402


def check(question: str, answer: str) -> dict:
    return checking.identify_and_check(question, answer)


class ExpressionTests(unittest.TestCase):
    def test_arithmetic_expressions_are_recomputed(self) -> None:
        for question, answer in (
            ("29 + (53 - -1) - 38", "45"),
            ("What is (-303)/(-70) - 1052/(-14728)?", "22/5"),
            ("(-7)/2*(-46172)/(-9506)", "-17"),
            ("0.1199796731825+0.5", "0.6199796731825"),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertIs(verdict["verified"], True)
                self.assertEqual(verdict["checker"], "expression_evaluation")

    def test_long_decimals_are_exact_not_rounded(self) -> None:
        # A float literal loses digits at this magnitude; the checker must not.
        verdict = check("0.046732 - 18471244668", "-18471244667.953268")
        self.assertIs(verdict["verified"], True)

    def test_symbolic_polynomial_answers_are_recomputed(self) -> None:
        verdict = check("Expand (2 - x**2 - 2)*(2 - 2 + 1).", "-x**2")
        self.assertIs(verdict["verified"], True)

    def test_a_wrong_expansion_disagrees(self) -> None:
        verdict = check("Expand (2 - x**2 - 2)*(2 - 2 + 1).", "-53*x**2")
        self.assertIs(verdict["verified"], False)

    def test_a_changed_answer_is_disagreement_not_silence(self) -> None:
        verdict = check("29 + (53 - -1) - 38", "46")
        self.assertIs(verdict["checked"], True)
        self.assertIs(verdict["verified"], False)


class SpecificTemplateTests(unittest.TestCase):
    def test_division(self) -> None:
        self.assertIs(check("Divide 317650 by 22.", "158825/11")["verified"], True)
        self.assertIs(check("Divide 317650 by 22.", "158825/12")["verified"], False)

    def test_remainder(self) -> None:
        self.assertIs(check("Calculate the remainder when 12765 is divided by 2286.", "1335")["verified"], True)
        self.assertIs(check("Calculate the remainder when 12765 is divided by 2286.", "1336")["verified"], False)

    def test_greatest_common_divisor(self) -> None:
        self.assertIs(check("Calculate the highest common factor of 8016 and 15469544.", "1336")["verified"], True)

    def test_least_common_denominator(self) -> None:
        self.assertIs(check("Calculate the common denominator of 49/480 and 169/108960.", "108960")["verified"], True)

    def test_multiple_and_factor_mean_opposite_things(self) -> None:
        # "16 is a multiple of 8" and "16 is a factor of 39094576" are not the
        # same predicate; getting the operands backwards would pass both.
        self.assertIs(check("Is 16 a multiple of 8?", "True")["verified"], True)
        self.assertIs(check("Is 16 a factor of 39094576?", "True")["verified"], True)
        self.assertIs(check("Is 16 a multiple of 39094576?", "False")["verified"], True)
        self.assertIs(check("Is 33 a factor of 32622711?", "False")["verified"], False)

    def test_linear_equation(self) -> None:
        self.assertIs(check("Solve 3578*j - 176670 = -348*j for j.", "45")["verified"], True)
        self.assertIs(check("Solve 3578*j - 176670 = -348*j for j.", "44")["verified"], False)

    def test_comparisons_in_every_phrasing(self) -> None:
        for question, answer in (
            ("Is 11041/3 > -8979?", "True"),
            ("Is -142 smaller than -16225/7?", "False"),
            ("Does 11495 = 11481?", "False"),
            ("Is 2070 != 2092?", "True"),
            ("Which is bigger: 11/2772084 or 1?", "1"),
            ("Which is smaller: 0 or 642975?", "0"),
        ):
            with self.subTest(question=question):
                self.assertIs(check(question, answer)["verified"], True)

    def test_which_is_smaller_disagrees_with_the_larger_value(self) -> None:
        self.assertIs(check("Which is smaller: 0 or 642975?", "642975")["verified"], False)

    def test_polynomial_evaluation(self) -> None:
        self.assertIs(
            check("Let q(t) = -t**2 - 276704*t - 1383576. What is q(-5)?", "-81")["verified"], True)
        self.assertIs(
            check("Let q(t) = -t**2 - 276704*t - 1383576. What is q(-5)?", "-82")["verified"], False)


class RefusalTests(unittest.TestCase):
    def test_an_unknown_question_shape_is_refused_not_guessed(self) -> None:
        verdict = check("Three letters picked without replacement from qqqkkklkqqk.", "1/110")
        self.assertIs(verdict["checked"], False)
        self.assertIs(verdict["verified"], None)
        self.assertIn("no checker recognises", verdict["reason"])

    def test_calculus_is_outside_the_scope(self) -> None:
        verdict = check("What is the first derivative of 2*i**3 + 3?", "6*i**2")
        self.assertIs(verdict["checked"], False)

    def test_a_prose_word_problem_is_outside_the_scope(self) -> None:
        verdict = check(
            "Natalia sold clips to 48 friends in April and half as many in May. How many in total?",
            "72")
        self.assertIs(verdict["checked"], False)

    def test_empty_input_is_refused(self) -> None:
        self.assertIs(check("", "42")["checked"], False)

    def test_non_string_input_raises(self) -> None:
        with self.assertRaises(checking.AnswerCheckError):
            checking.identify_and_check(None, "42")

    def test_an_oversized_question_is_refused(self) -> None:
        verdict = check("1+" * 400 + "1", "401")
        self.assertIs(verdict["checked"], False)

    def test_division_by_zero_in_a_question_is_a_disagreement_not_a_crash(self) -> None:
        verdict = check("Divide 5 by 0.", "0")
        self.assertIs(verdict["verified"], False)


class CliTests(unittest.TestCase):
    def test_cli_exit_codes_separate_verified_refused_and_wrong(self) -> None:
        self.assertEqual(checking.main(["--question", "29 + (53 - -1) - 38", "--answer", "45"]), 0)
        self.assertEqual(checking.main(["--question", "29 + 1", "--answer", "31"]), 1)
        self.assertEqual(checking.main(["--question", "Explain maths", "--answer", "42"]), 2)

    def test_cli_prints_a_json_verdict(self) -> None:
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            checking.main(["--question", "Divide 8 by 2.", "--answer", "4"])
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["checker"], "division")
        self.assertIs(payload["verified"], True)


if __name__ == "__main__":
    unittest.main()
