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

    def test_unevaluated_numeric_echo_is_rejected(self) -> None:
        for question, echo in (
            ("What is 2 + 3?", "2 + 3"),
            ("What is 2 + 3?", "1 + 4"),
            ("What is 0 + 0?", "0 + 0"),
            ("29 + (53 - -1) - 38", "29 + (53 - -1) - 38"),
        ):
            with self.subTest(question=question, echo=echo):
                verdict = check(question, echo)
                self.assertIs(verdict["checked"], True)
                self.assertIs(verdict["verified"], False)

    def test_expected_answer_refuses_bare_literals_without_operator(self) -> None:
        for literal in ("42", "0", "-7", "+3", "3.14", "What is 42?", "What is 0?"):
            with self.subTest(literal=literal):
                self.assertIsNone(checking.expected_answer(literal))
        self.assertEqual(checking.expected_answer("What is 6/3?"), "2")
        self.assertEqual(checking.expected_answer("What is 7/3 + 1/6?"), "5/2")
        self.assertEqual(checking.expected_answer("What is -5 + 3?"), "-2")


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

    def test_integration_is_outside_the_scope(self) -> None:
        # Differentiation is a checker now; integration is not, and must not be guessed.
        verdict = check("What is the integral of 2*i**3 + 3 with respect to i?", "i**4/2 + 3*i")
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


class PlaceValueAndRoundingTests(unittest.TestCase):
    def test_place_value_is_read_off_the_numeral(self) -> None:
        for question, answer, expected in (
            ("What is the tens digit of 1616451?", "5", True),
            ("What is the ten millions digit of 1540496235?", "4", True),
            ("What is the hundreds digit of 24040979?", "9", True),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "place_value")
                self.assertIs(verdict["verified"], expected)

    def test_rounding_including_negative_ties(self) -> None:
        for question, answer, expected in (
            ("What is 745939 rounded to the nearest one hundred thousand?", "700000", True),
            ("Round 171255.6359 to the nearest 10.", "171260", True),
            ("What is 0.218061577 rounded to two dps?", "0.22", True),
            ("Round 0.218941555 to 1 dp.", "0.2", True),
            ("What is -605 rounded to the nearest ten?", "-610", True),
            ("What is -8500000 rounded to the nearest one million?", "-8000000", False),
            ("What is 745939 rounded to the nearest one hundred thousand?", "800000", False),
        ):
            with self.subTest(question=question, answer=answer):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "rounding")
                self.assertIs(verdict["verified"], expected)

    def test_place_value_refuses_a_question_about_an_expression(self) -> None:
        self.assertIs(check("What is the tens digit of forty?", "4")["checked"], False)


class BaseNotationTests(unittest.TestCase):
    def test_conversions_are_exact_in_both_directions(self) -> None:
        for question, answer, expected in (
            ("300313 (base 4) to base 9", "4254", True),
            ("Convert 19 (base 11) to base 15.", "15", True),
            ("What is -10333310 (base 4) in base 12?", "-ba18", True),
            ("What is -10333310 (base 4) in base 12?", "ba18", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "base_conversion")
                self.assertIs(verdict["verified"], expected)

    def test_arithmetic_inside_a_base_handles_double_signs(self) -> None:
        for question, answer, expected in (
            ("In base 13, what is -80515 + 1?", "-80514", True),
            ("In base 11, what is 228 - 2860a?", "-28392", True),
            ("In base 14, what is -10 + -10d99?", "-10da9", True),
            ("In base 3, what is 120111200111 - -2?", "120111200120", True),
            ("In base 14, what is -10 + -10d99?", "-10da8", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "base_arithmetic")
                self.assertIs(verdict["verified"], expected)

    def test_a_digit_outside_the_base_is_refused_not_guessed(self) -> None:
        self.assertIs(check("300313 (base 4) to base 9", "4254")["verified"], True)
        # "3" is not a base-2 digit: the question is malformed, so nothing is verified.
        refused = check("300313 (base 2) to base 9", "4254")
        self.assertIs(refused["verified"], False)
        self.assertIn("not a base-2 digit", refused["reason"])


class FactorisationAndOrderingTests(unittest.TestCase):
    def test_distinct_prime_divisors_not_a_factorisation(self) -> None:
        # Upstream lists each prime once: 24040980 = 2^2*3^2*... but the answer is
        # "2, 3, 5, 23, 5807", so multiplying the list is the wrong check.
        for question, answer, expected in (
            ("What are the prime factors of 24040980?", "2, 3, 5, 23, 5807", True),
            ("What are the prime factors of 1616452?", "2, 404113", True),
            ("List the prime factors of 1540496236.", "2, 353, 1091003", True),
            ("What are the prime factors of 24040980?", "2, 3, 5, 23", False),
            ("What are the prime factors of 24040980?", "2, 4, 5, 23, 5807", False),
        ):
            with self.subTest(question=question, answer=answer):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "prime_factorisation")
                self.assertIs(verdict["verified"], expected)

    def test_sorting_defaults_to_ascending(self) -> None:
        for question, answer, expected in (
            ("Sort 5, 1/6, -1/3, 43/5, 2, -3 in descending order.",
             "43/5, 5, 2, 1/6, -1/3, -3", True),
            ("Put -13, 18, 3, -2, 58, -843 in ascending order.",
             "-843, -13, -2, 3, 18, 58", True),
            ("Sort 75, -3, 0, -5.", "-5, -3, 0, 75", True),
            ("Sort 75, -3, 0, -5.", "-5, -3, 75, 0", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "sorting")
                self.assertIs(verdict["verified"], expected)

    def test_kth_biggest_in_both_phrasings(self) -> None:
        for question, answer, expected in (
            ("Which is the third biggest value?  (a) 0  (b) 1/6  (c) -1/3  (d) -51/7", "c", True),
            ("What is the fourth smallest value in -4, 0.1, -2/21, -0.2, -655?", "-2/21", True),
            ("Which is the third biggest value?  (a) 0  (b) 1/6  (c) -1/3  (d) -51/7", "b", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "kth_biggest")
                self.assertIs(verdict["verified"], expected)

    def test_closest_does_not_let_the_option_list_leak_into_the_target(self) -> None:
        # Regression: a lazy target capture read "-2/21" as the target and picked (b).
        for question, answer, expected in (
            ("Which is the nearest to 2/223?  (a) -2/21  (b) 3  (c) -1", "a", True),
            ("Which is the closest to 28?  (a) 1/6  (b) -1/3  (c) 10/9", "c", True),
            ("What is the nearest to -39 in 0.8, -67, -2/9, 2/9?", "-67", True),
            ("Which is the nearest to 2/223?  (a) -2/21  (b) 3  (c) -1", "b", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "closest_value")
                self.assertIs(verdict["verified"], expected)


class SymbolicTests(unittest.TestCase):
    def test_derivatives_of_a_polynomial(self) -> None:
        for question, answer, expected in (
            ("What is the derivative of 781*k*o**4 - 79062*k + 70*o**4 wrt o?",
             "3124*k*o**3 + 280*o**3", True),
            ("What is the third derivative of -k**3*o**6 + 184266*k**3*o**2 - 5677*k**2*o**6"
             " - 3*o**6 wrt o?", "-120*k**3*o**3 - 681240*k**2*o**3 - 360*o**3", True),
            ("Find the third derivative of -9562805*q**3 + 510404*q**2.", "-57376830", True),
            ("What is the derivative of 781*k*o**4 - 79062*k + 70*o**4 wrt o?",
             "3124*k*o**2 + 280*o**3", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "derivative")
                self.assertIs(verdict["verified"], expected)

    def test_a_named_coefficient_is_read_from_the_requested_shape(self) -> None:
        for question, answer, expected in (
            ("Rearrange 220 - 4388*d - 430 + 210 to g*d + p and give g.", "-4388", True),
            ("Rearrange 219*y + 144*y - 112*y + 135*y + (-2 + 4 - 4)*(-2*y + 4*y - 4*y)"
             " to j + u*y and give u.", "390", True),
            ("Rearrange 220 - 4388*d - 430 + 210 to g*d + p and give g.", "220", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "named_coefficient")
                self.assertIs(verdict["verified"], expected)

    def test_two_equation_systems_are_solved_exactly(self) -> None:
        for question, answer, expected in (
            ("Solve 5*j - 155 = 2*n, -3*j = 28*n - 438 + 199 for n.", "5", True),
            ("Solve -5*n + 2*c - 10 = 0, -2*n - 15 = -c - 12 for n.", "-4", True),
            ("Solve 5*j - 155 = 2*n, -3*j = 28*n - 438 + 199 for n.", "4", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "linear_system")
                self.assertIs(verdict["verified"], expected)

    def test_a_parallel_system_is_refused_rather_than_solved(self) -> None:
        self.assertIs(check("Solve 2*x + y = 3, 4*x + 2*y = 6 for x.", "1")["checked"], False)


class SequenceTests(unittest.TestCase):
    def test_the_next_term_is_extrapolated_exactly(self) -> None:
        for question, answer, expected in (
            ("What is the next term in 207, 208, 209?", "210", True),
            ("What comes next: 5, 38, 73, 110, 149?", "190", True),
            ("What is next in -432, -1122, -1822, -2526, -3228, -3922, -4602?", "-5262", True),
            ("What is the next term in 207, 208, 209?", "211", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "sequence_next_term")
                self.assertIs(verdict["verified"], expected)

    def test_the_nth_term_must_be_the_unique_polynomial_through_the_terms(self) -> None:
        for question, answer, expected in (
            ("What is the x'th term of 431116, 862225, 1293338, 1724455?",
             "2*x**2 + 431103*x + 11", True),
            ("What is the a'th term of 122, 266, 410?", "144*a - 22", True),
            ("What is the a'th term of 122, 266, 410?", "144*a - 21", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "sequence_nth_term")
                self.assertIs(verdict["verified"], expected)

    def test_a_higher_degree_fit_is_refused_not_accepted(self) -> None:
        # a**2 + 143*a - 22 also hits 122, 266, 410, but it is not *the* sequence:
        # only degree <= len(terms) - 2 pins the answer down.
        verdict = check("What is the a'th term of 122, 266, 410?", "a**2 + 143*a - 22")
        self.assertIs(verdict["checked"], False)


class RootAndClockTests(unittest.TestCase):
    def test_nearest_integer_root_rounds_the_root_not_the_radicand(self) -> None:
        # 10705430 ** (1/8) is 7.56, so upstream's answer is 8 even though 7**8 is nearer.
        for question, answer, expected in (
            ("What is 10705430 to the power of 1/8, to the nearest integer?", "8", True),
            ("What is 7669 to the power of 1/9, to the nearest integer?", "3", True),
            ("What is the square root of 1032 to the nearest integer?", "32", True),
            ("What is the cube root of 184599939 to the nearest integer?", "569", True),
            ("What is the seventh root of 18304398 to the nearest integer?", "11", True),
            ("What is 10705430 to the power of 1/8, to the nearest integer?", "7", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "integer_root")
                self.assertIs(verdict["verified"], expected)

    def test_clock_arithmetic_crosses_midnight(self) -> None:
        for question, answer, expected in (
            ("What is 466 minutes after 4:59 AM?", "12:45 PM", True),
            ("How many minutes are there between 7:51 PM and 5:04 AM?", "553", True),
            ("How many minutes are there between 5:04 AM and 4:37 PM?", "693", True),
            ("What is 466 minutes after 4:59 AM?", "12:46 PM", False),
            ("What is 30 minutes before 12:10 AM?", "11:40 PM", True),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "clock_time")
                self.assertIs(verdict["verified"], expected)


class UnitConversionTests(unittest.TestCase):
    def test_unit_conversions_use_exact_factors(self) -> None:
        for question, answer, expected in (
            ("How many milligrams are there in 29/2 of a gram?", "14500", True),
            ("What is 81011.1us in milliseconds?", "81.0111", True),
            ("What is 26366.59 millilitres in litres?", "26.36659", True),
            ("How many years are there in eleven tenths of a decade?", "11", True),
            ("How many centimeters are there in twenty-six fifths of a meter?", "520", True),
            ("What is fourty-one halves of a litre in millilitres?", "20500", True),
            ("How many milligrams are there in 29/2 of a gram?", "1450", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "unit_conversion")
                self.assertIs(verdict["verified"], expected)

    def test_cross_dimension_conversion_is_refused(self) -> None:
        verdict = check("How many grams are there in 3 metres?", "3")
        self.assertIs(verdict["verified"], False)
        self.assertIn("different dimensions", verdict["reason"])


class SamplingWithoutReplacementTests(unittest.TestCase):
    def test_sequence_probability(self) -> None:
        for question, answer, expected in (
            ("Two letters picked without replacement from wwhhdhrh. What is prob of sequence wr?",
             "1/28", True),
            ("What is prob of sequence ee when two letters picked without replacement from"
             " {e: 5, b: 2, c: 1, n: 2, x: 2, r: 1}?", "5/39", True),
            ("Calculate prob of sequence ltl when three letters picked without replacement from"
             " {t: 1, v: 1, f: 1, s: 1, l: 2, k: 1}.", "1/105", True),
            ("Two letters picked without replacement from wwhhdhrh. What is prob of sequence wr?",
             "1/14", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "sampling_without_replacement")
                self.assertIs(verdict["verified"], expected)

    def test_level_set_probability(self) -> None:
        for question, answer, expected in (
            ("Calculate prob of picking 1 v and 1 x when two letters picked without replacement"
             " from rrrvrurrx.", "1/36", True),
            ("Three letters picked without replacement from fcsevee. What is prob of picking"
             " 1 s and 2 e?", "3/35", True),
            ("What is prob of picking 2 r when two letters picked without replacement from"
             " wwhhdhrh?", "0", True),
            ("Three letters picked without replacement from fcsevee. What is prob of picking"
             " 1 s and 2 e?", "3/34", False),
        ):
            with self.subTest(question=question):
                verdict = check(question, answer)
                self.assertEqual(verdict["checker"], "sampling_without_replacement")
                self.assertIs(verdict["verified"], expected)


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
