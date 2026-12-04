"""Tests for the axiom layer: naming what licenses a step, refusing what doesn't.

The dangerous failure here is a checker that *seems* to justify anything. So the
tests are weighted towards refusal and towards honest labelling: a numeric sum is
"arithmetic_evaluation", not "distributivity"; two expressions that differ are
invalid even if the difference is small; a step that changes the solution set is
rejected no matter how plausible it looks.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core import axioms  # noqa: E402


class EquivalenceTests(unittest.TestCase):
    def test_distributive_expansion_is_equivalent(self) -> None:
        self.assertTrue(axioms.equivalent("2*(x+3)", "2*x+6"))
        self.assertTrue(axioms.equivalent("a*(b+c)", "a*c+a*b"))

    def test_exponent_expansion_is_equivalent(self) -> None:
        self.assertTrue(axioms.equivalent("(x+1)^2", "x^2+2*x+1"))

    def test_close_but_wrong_is_not_equivalent(self) -> None:
        self.assertFalse(axioms.equivalent("2*(x+3)", "2*x+3"))
        self.assertFalse(axioms.equivalent("(x+1)^2", "x^2+1"))
        self.assertFalse(axioms.equivalent("x+x", "x"))

    def test_signs_and_fractions_are_exact(self) -> None:
        self.assertTrue(axioms.equivalent("x/2", "0.5*x"))
        self.assertTrue(axioms.equivalent("1/3 + 1/6", "1/2"))
        self.assertFalse(axioms.equivalent("1/3", "0.333"))


class DifferentiationTests(unittest.TestCase):
    def test_derivatives_are_exact_polynomials(self) -> None:
        cases = (
            ("781*k*o**4 - 79062*k + 70*o**4", "o", 1, "3124*k*o**3 + 280*o**3"),
            ("-k**3*o**6 + 184266*k**3*o**2 - 5677*k**2*o**6 - 3*o**6", "o", 3,
             "-120*k**3*o**3 - 681240*k**2*o**3 - 360*o**3"),
            ("x**3", "x", 2, "6*x"),
            ("5", "x", 1, "0"),
            ("3*t", "t", 0, "3*t"),
        )
        for expression, variable, order, expected in cases:
            with self.subTest(expression=expression, order=order):
                self.assertEqual(axioms.differentiate(expression, variable, order),
                                 axioms.canonical(expected))

    def test_a_derivative_of_the_wrong_order_is_not_equal(self) -> None:
        self.assertNotEqual(axioms.differentiate("x**3", "x", 1), axioms.canonical("6*x"))

    def test_only_single_letter_variables_and_natural_orders(self) -> None:
        for bad_variable in ("", "xy", "1"):
            with self.assertRaises(axioms.AxiomError):
                axioms.differentiate("x**2", bad_variable)
        for bad_order in (-1, 1.5, True):
            with self.assertRaises(axioms.AxiomError):
                axioms.differentiate("x**2", "x", bad_order)


class ScopeTests(unittest.TestCase):
    def test_decimal_literals_are_exact_not_binary_floats(self) -> None:
        # A float literal at this magnitude loses its last digits; decimals are
        # rewritten to exact fractions before parsing so verification stays exact.
        self.assertTrue(axioms.equivalent("0.046732 - 18471244668",
                                          "-18471244667.953268"))
        self.assertFalse(axioms.equivalent("0.046732 - 18471244668",
                                           "-18471244667.953269"))

    def test_multivariate_equivalence_is_supported(self) -> None:
        """Expansion handles several variables; only *solving* is single-variable."""
        self.assertTrue(axioms.equivalent("x*(y+1)", "x*y + x"))

    def test_solving_rejects_two_variables(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.solve_linear("x + y = 3")

    def test_division_by_a_variable_is_refused(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.canonical("1/x")

    def test_non_integer_exponent_is_refused(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.canonical("x^0.5")

    def test_relations_are_refused(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.parse_expression("x < 3")

    def test_function_calls_are_refused(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.parse_expression("sqrt(x)")

    def test_multiletter_names_are_refused(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.parse_expression("alpha + 1")

    def test_oversized_input_is_refused(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.parse_expression("x+" * 200 + "1")

    def test_empty_input_is_refused(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.parse_expression("   ")


class AttributionTests(unittest.TestCase):
    def test_distributivity_is_named(self) -> None:
        names, proven = axioms.identify_axioms("2*(x+3)", "2*x+6")
        self.assertTrue(proven)
        self.assertIn("distributivity", names)

    def test_additive_identity_is_named(self) -> None:
        self.assertIn("additive_identity", axioms.identify_axioms("x+0", "x")[0])

    def test_multiplicative_identity_is_named(self) -> None:
        self.assertIn("multiplicative_identity", axioms.identify_axioms("x*1", "x")[0])

    def test_multiplicative_zero_is_named(self) -> None:
        self.assertIn("multiplicative_zero", axioms.identify_axioms("x*0", "0")[0])

    def test_exponent_expansion_is_named(self) -> None:
        self.assertIn("exponent_expansion", axioms.identify_axioms("(x+1)^2", "x^2+2*x+1")[0])

    def test_subtraction_as_addition_is_named(self) -> None:
        self.assertIn("subtraction_as_addition", axioms.identify_axioms("a-b", "a+(-b)")[0])

    def test_numeric_arithmetic_is_labelled_honestly(self) -> None:
        names, proven = axioms.identify_axioms("6*7", "42")
        self.assertTrue(proven)
        self.assertEqual(names, ["arithmetic_evaluation"])

    def test_invalid_step_gets_no_axiom(self) -> None:
        names, proven = axioms.identify_axioms("2*(x+3)", "2*x+3")
        self.assertFalse(proven)
        self.assertEqual(names, [])

    def test_every_named_axiom_exists_in_the_registry(self) -> None:
        for left, right in (("2*(x+3)", "2*x+6"), ("x+0", "x"), ("x*1", "x"),
                            ("x*0", "0"), ("(x+1)^2", "x^2+2*x+1"), ("a-b", "a+(-b)"),
                            ("6*7", "42")):
            for name in axioms.identify_axioms(left, right)[0]:
                self.assertIn(name, axioms.AXIOMS, name)


class LinearEquationTests(unittest.TestCase):
    def test_unique_solution(self) -> None:
        self.assertEqual(axioms.solve_linear("2*x + 3 = 7")["value"], 2)
        self.assertEqual(axioms.solve_linear("3*x = 12")["value"], 4)
        self.assertEqual(axioms.solve_linear("x/2 + 1 = 4")["value"], 6)

    def test_fractional_solution_is_exact(self) -> None:
        self.assertEqual(axioms.solve_linear("3*x = 10")["value"], Fraction(10, 3))

    def test_identity_is_reported_not_solved(self) -> None:
        self.assertEqual(axioms.solve_linear("2*x + 3 = 2*x + 3")["kind"], "identity")

    def test_inconsistent_is_reported(self) -> None:
        self.assertEqual(axioms.solve_linear("2*x + 3 = 2*x + 4")["kind"], "inconsistent")

    def test_nonlinear_is_refused(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.solve_linear("x^2 = 4")

    def test_missing_equals_is_refused(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.solve_linear("2*x + 3")


class EquationStepTests(unittest.TestCase):
    def test_adding_the_same_constant_is_valid_and_named(self) -> None:
        verdict = axioms.check_equation_step("2*x + 3 = 7", "2*x = 4")
        self.assertTrue(verdict["valid"])
        self.assertEqual(verdict["axiom"], "equality_congruence_additive")

    def test_scaling_both_sides_is_valid_and_named(self) -> None:
        verdict = axioms.check_equation_step("2*x = 4", "x = 2")
        self.assertTrue(verdict["valid"])
        self.assertEqual(verdict["axiom"], "equality_congruence_multiplicative")

    def test_rewriting_a_side_without_adding_anything_is_not_called_additive(self) -> None:
        # "1*x + 0 = 6" -> "x = 6" adds nothing to either side. Naming the
        # additive congruence here would credit a law that did no work.
        verdict = axioms.check_equation_step("1*x + 0 = 6", "x = 6")
        self.assertTrue(verdict["valid"])
        self.assertNotEqual(verdict["axiom"], "equality_congruence_additive")

    def test_a_zero_side_does_not_veto_the_other_sides_scale_factor(self) -> None:
        # 0 -> 0 holds for every k; it must not hide the real factor on the left.
        verdict = axioms.check_equation_step("-3*x = 0", "x = 0")
        self.assertTrue(verdict["valid"])
        self.assertEqual(verdict["axiom"], "equality_congruence_multiplicative")
        self.assertIn("-1/3", verdict["reason"])

    def test_an_already_solved_equation_still_yields_one_honest_step(self) -> None:
        trace = axioms.worked_linear_trace("1*x + 0 = 6")
        self.assertEqual(len(trace["steps"]), 1)
        self.assertEqual(trace["steps"][0]["equation"], "x = 6")
        self.assertTrue(trace["verified"])

    def test_a_step_that_changes_the_solution_is_invalid(self) -> None:
        verdict = axioms.check_equation_step("2*x + 3 = 7", "2*x = 5")
        self.assertFalse(verdict["valid"])
        self.assertEqual(verdict["verdict"], "invalid")
        self.assertIn("changes the solution", verdict["reason"])

    def test_a_step_that_drops_a_solution_is_invalid(self) -> None:
        verdict = axioms.check_equation_step("2*x + 3 = 2*x + 3", "x = 0")
        self.assertFalse(verdict["valid"])

    def test_unparseable_step_is_not_called_valid(self) -> None:
        verdict = axioms.check_equation_step("sin(x) = 1", "x = 1")
        self.assertEqual(verdict["verdict"], "unparsed")
        self.assertIsNone(verdict["valid"])


class WorkedTraceTests(unittest.TestCase):
    def test_trace_steps_are_all_verified(self) -> None:
        trace = axioms.worked_linear_trace("2*x + 3 = 7")
        self.assertTrue(trace["verified"])
        self.assertEqual(trace["answer"], "2")
        self.assertEqual([step["axiom"] for step in trace["steps"]],
                         ["equality_congruence_additive", "equality_congruence_multiplicative"])

    def test_trace_has_no_noop_steps(self) -> None:
        for equation in ("3*x = 12", "x = 5", "x + 0 = 7"):
            trace = axioms.worked_linear_trace(equation)
            for step in trace["steps"]:
                self.assertNotEqual(step["from"], step["equation"], equation)

    def test_trace_solves_negative_cases(self) -> None:
        trace = axioms.worked_linear_trace("-4*x - 8 = 0")
        self.assertEqual(trace["answer"], "-2")
        self.assertTrue(trace["verified"])

    def test_trace_refuses_an_unsolvable_equation(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.worked_linear_trace("2*x + 3 = 2*x + 3")

    def test_trace_refuses_an_equation_without_a_variable(self) -> None:
        with self.assertRaises(axioms.AxiomError):
            axioms.worked_linear_trace("3 + 4 = 7")


class AuditTests(unittest.TestCase):
    def test_strict_step_valid_and_invalid(self) -> None:
        self.assertEqual(axioms.audit_step("2*(x+3) = 2*x+6")["verdict"], "valid")
        self.assertEqual(axioms.audit_step("2*(x+3) = 2*x+3")["verdict"], "invalid")

    def test_prose_step_with_annotations_is_checked(self) -> None:
        verdict = axioms.audit_prose_step("she sold 48/2 = <<48/2=24>>24 clips")
        self.assertEqual(verdict["verdict"], "valid")
        self.assertEqual(verdict["checked"], 1)

    def test_prose_step_with_wrong_annotation_is_invalid(self) -> None:
        verdict = axioms.audit_prose_step("she sold 48/2 = <<48/2=25>>25 clips")
        self.assertEqual(verdict["verdict"], "invalid")

    def test_prose_step_without_annotations_is_unparsed(self) -> None:
        self.assertEqual(axioms.audit_prose_step("she sold half as many")["verdict"], "unparsed")

    def test_audit_solution_counts_and_first_failure(self) -> None:
        report = axioms.audit_solution(["x+0 = x", "2*(x+3) = 2*x+3", "she sold half"])
        self.assertEqual(report["steps"], 3)
        self.assertEqual(report["valid"], 1)
        self.assertEqual(report["invalid"], 1)
        self.assertEqual(report["unparsed"], 1)
        self.assertEqual(report["first_invalid"]["line"], "2*(x+3) = 2*x+3")
        self.assertIn("additive_identity", report["axioms_used"])

    def test_audit_without_prose_mode_marks_sentences_unparsed(self) -> None:
        report = axioms.audit_solution(["she sold 48/2 = <<48/2=24>>24 clips"], prose=False)
        self.assertEqual(report["unparsed"], 1)


class CliTests(unittest.TestCase):
    def _run(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = axioms.main(argv)
        return code, out.getvalue()

    def test_check_exit_codes(self) -> None:
        self.assertEqual(self._run(["--check", "x+0", "x"])[0], 0)
        self.assertEqual(self._run(["--check", "2*(x+3)", "2*x+3"])[0], 1)

    def test_step_command(self) -> None:
        code, out = self._run(["--step", "2*x + 3 = 7", "2*x = 4"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["axiom"], "equality_congruence_additive")

    def test_solve_and_trace_commands(self) -> None:
        code, out = self._run(["--solve", "3*x = 12"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["value"], "4")
        code, out = self._run(["--trace", "2*x + 3 = 7"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["verified"])

    def test_axiom_list_is_complete(self) -> None:
        code, out = self._run(["--axioms"])
        self.assertEqual(code, 0)
        self.assertEqual(set(json.loads(out)), set(axioms.AXIOMS))

    def test_audit_file_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.txt"
            path.write_text("x+0 = x\n2*(x+3) = 2*x+6\n", encoding="utf-8")
            code, out = self._run(["--audit", str(path)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["invalid"], 0)
            path.write_text("2*(x+3) = 2*x+3\n", encoding="utf-8")
            self.assertEqual(self._run(["--audit", str(path)])[0], 1)

    def test_bad_expression_exits_2(self) -> None:
        self.assertEqual(self._run(["--check", "sin(x)", "1"])[0], 2)
        self.assertEqual(self._run(["--solve", "x^2 = 4"])[0], 2)


if __name__ == "__main__":
    unittest.main()
