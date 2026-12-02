import unittest

from ultron_core.agent_tools import execute_tool, get_tool_specs
from ultron_core.math_solver_tool import run_math_solver, solve_linear


class MathSolverToolTests(unittest.TestCase):
    def test_exact_evaluation(self):
        result = run_math_solver({"operation": "evaluate", "expression": "1/3 + 1/6"})
        self.assertEqual(result["value"], "1/2")
        self.assertTrue(result["exact"])

    def test_evaluation_with_exact_variable_binding(self):
        result = run_math_solver({
            "operation": "evaluate",
            "expression": "2x + 1",
            "variables": {"x": "3/2"},
        })
        self.assertEqual(result["value"], "4")

    def test_symbolic_simplification(self):
        result = run_math_solver({"operation": "simplify", "expression": "x + 0"})
        self.assertEqual(result["expression"], "x")

    def test_linear_equation_solution(self):
        result = solve_linear("2x + 3 = 7")
        self.assertEqual(result["status"], "solved")
        self.assertEqual(result["value"], "2")
        self.assertEqual(result["variable"], "x")

    def test_linear_equation_fraction_solution(self):
        result = solve_linear("3x = 1")
        self.assertEqual(result["value"], "1/3")

    def test_linear_equation_with_shifted_factor(self):
        self.assertEqual(solve_linear("2(x + 1) = 8")["value"], "3")
        self.assertEqual(solve_linear("x + 1 = 5")["value"], "4")

    def test_identity_and_no_solution(self):
        self.assertEqual(solve_linear("x = x")["status"], "identity")
        self.assertEqual(solve_linear("x + 1 = x")["status"], "no_solution")

    def test_rejects_nonlinear_equations(self):
        with self.assertRaisesRegex(ValueError, "nonlinear"):
            solve_linear("x^2 = 4")

    def test_rejects_unknown_functions_for_exact_evaluation(self):
        with self.assertRaisesRegex(ValueError, "exact evaluator"):
            run_math_solver({"operation": "evaluate", "expression": "sqrt(4)"})

    def test_rejects_extra_arguments(self):
        with self.assertRaisesRegex(ValueError, "unknown argument"):
            run_math_solver({"operation": "simplify", "expression": "x", "shell": "no"})

    def test_agent_registry_is_allow_listed(self):
        self.assertEqual(get_tool_specs()[0]["name"], "math_solver")
        self.assertEqual(execute_tool("math_solver", {"operation": "solve", "expression": "x + 2 = 5"})["value"], "3")
        with self.assertRaisesRegex(ValueError, "unknown or unavailable"):
            execute_tool("shell", {})

    def test_evaluation_binding_accepts_scientific_notation(self):
        result = run_math_solver({"operation": "evaluate", "expression": "x", "variables": {"x": "1e-3"}})
        self.assertEqual(result["value"], "1/1000")

    def test_evaluation_binding_rejects_out_of_budget_values(self):
        with self.assertRaisesRegex(ValueError, "exponent"):
            run_math_solver({"operation": "evaluate", "expression": "x", "variables": {"x": "1e1025"}})
        with self.assertRaisesRegex(ValueError, "2048"):
            run_math_solver({"operation": "evaluate", "expression": "x", "variables": {"x": "9" * 2049}})
        with self.assertRaisesRegex(ValueError, "bits"):
            run_math_solver({"operation": "evaluate", "expression": "x", "variables": {"x": "9" * 1300}})
        with self.assertRaises(TypeError):
            run_math_solver({"operation": "evaluate", "expression": "x", "variables": {"x": 1.5}})
        with self.assertRaises(TypeError):
            run_math_solver({"operation": "evaluate", "expression": "x", "variables": {"x": True}})

    def test_rejects_non_string_operation_cleanly(self):
        with self.assertRaisesRegex(ValueError, "operation must be"):
            run_math_solver({"operation": ["evaluate"], "expression": "1"})
        with self.assertRaisesRegex(ValueError, "operation must be"):
            run_math_solver({"operation": None, "expression": "1"})

    def test_rejects_non_string_argument_keys_cleanly(self):
        with self.assertRaisesRegex(ValueError, "keys must be strings"):
            run_math_solver({7: "x", "operation": "evaluate", "expression": "1"})


if __name__ == "__main__":
    unittest.main()
