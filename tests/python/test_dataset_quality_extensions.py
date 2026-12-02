"""Regression tests for conservative semantic and boundary diagnostics."""
import time
import unittest

from ultron_core.dataset_quality_extensions import (
    boundary_case_tags,
    semantic_task_signature,
)


class DatasetQualityExtensionTests(unittest.TestCase):
    def _signature(self, topic, parameters):
        result = semantic_task_signature({
            "topic": topic,
            "generation_parameters": parameters,
        })
        self.assertIsNotNone(result)
        return result[0]

    def test_integer_arithmetic_commutative_and_ordered_operations(self):
        self.assertEqual(
            self._signature("arithmetic", {"a": 7, "operator": "+", "b": -3}),
            self._signature("arithmetic", {"a": -3, "operator": "+", "b": 7}),
        )
        self.assertEqual(
            self._signature("arithmetic", {"a": 7, "operator": "*", "b": -3}),
            self._signature("arithmetic", {"a": -3, "operator": "*", "b": 7}),
        )
        self.assertNotEqual(
            self._signature("arithmetic", {"a": 7, "operator": "-", "b": -3}),
            self._signature("arithmetic", {"a": -3, "operator": "-", "b": 7}),
        )

    def test_rational_arithmetic_uses_reduced_exact_values(self):
        self.assertEqual(
            self._signature("rational_arithmetic", {"a": "2/3", "operator": "+", "b": "1/4"}),
            self._signature("rational_arithmetic", {"a": "1/4", "operator": "+", "b": "2/3"}),
        )
        self.assertNotEqual(
            self._signature("rational_arithmetic", {"a": "2/3", "operator": "/", "b": "1/4"}),
            self._signature("rational_arithmetic", {"a": "1/4", "operator": "/", "b": "2/3"}),
        )
        self.assertIsNone(semantic_task_signature({
            "topic": "rational_arithmetic",
            "generation_parameters": {"a": "2/6", "operator": "+", "b": "1/4"},
        }))

    def test_unbounded_exponent_rational_parameters_fail_closed(self):
        # Regression: the canonical-rational parse of a caller-supplied
        # parameter used to reach Fraction() unguarded ("1e999999999"
        # does not terminate in reasonable time).
        started = time.monotonic()
        self.assertIsNone(semantic_task_signature({
            "topic": "rational_arithmetic",
            "generation_parameters": {"a": "1e999999999", "operator": "+", "b": "1/4"},
        }))
        self.assertLess(time.monotonic() - started, 5.0)

    def test_linear_equations_normalize_nonzero_scalar_multiples(self):
        first = {"coefficient": 2, "constant": 4, "rhs": 8}
        scaled = {"coefficient": -1, "constant": -2, "rhs": -4}
        different = {"coefficient": 2, "constant": 4, "rhs": 9}
        self.assertEqual(
            self._signature("linear_equations", first),
            self._signature("linear_equations", scaled),
        )
        self.assertNotEqual(
            self._signature("linear_equations", first),
            self._signature("linear_equations", different),
        )

    def test_derivative_equivalence_ignores_only_the_additive_constant(self):
        first = {"degree": 2, "coefficients": "[[0, 7], [1, 2], [2, 3]]"}
        shifted = {"degree": 2, "coefficients": "[[0, -4], [1, 2], [2, 3]]"}
        changed = {"degree": 2, "coefficients": "[[0, 7], [1, 3], [2, 3]]"}
        self.assertEqual(
            self._signature("polynomial_derivative", first),
            self._signature("polynomial_derivative", shifted),
        )
        self.assertNotEqual(
            self._signature("polynomial_derivative", first),
            self._signature("polynomial_derivative", changed),
        )

    def test_linear_system_equivalence_normalizes_row_order_and_scale(self):
        first = {
            "a": 1, "b": 1, "c": 3,
            "d": 2, "e": -1, "f": 0,
            "determinant": -3,
        }
        reordered_and_scaled = {
            "a": -4, "b": 2, "c": 0,
            "d": 3, "e": 3, "f": 9,
            "determinant": -18,
        }
        self.assertEqual(
            self._signature("linear_system_2x2", first),
            self._signature("linear_system_2x2", reordered_and_scaled),
        )

    def test_determinant_transpose_invariance_and_unsupported_topics(self):
        self.assertEqual(
            self._signature("matrix_determinant_2x2", {"a": 1, "b": 2, "c": 3, "d": 4}),
            self._signature("matrix_determinant_2x2", {"a": 1, "b": 3, "c": 2, "d": 4}),
        )
        self.assertIsNone(semantic_task_signature({
            "topic": "matrix_inverse_2x2",
            "generation_parameters": {"a": 1, "b": 0, "c": 0, "d": 1, "determinant": 1},
        }))

    def test_boundary_tags_identify_positive_parameter_edges(self):
        self.assertEqual(
            set(boundary_case_tags({
                "topic": "arithmetic",
                "generation_parameters": {"a": 0, "operator": "*", "b": 50},
            })),
            {"sampler_operand_extreme_50", "zero_operand", "zero_result"},
        )
        tags = set(boundary_case_tags({
            "topic": "matrix_inverse_2x2",
            "generation_parameters": {"a": 1, "b": 0, "c": 0, "d": 1, "determinant": 1},
        }))
        self.assertIn("zero_matrix_entry", tags)
        self.assertIn("unit_determinant_magnitude_1", tags)

    def test_malformed_rows_fail_closed(self):
        self.assertIsNone(semantic_task_signature(None))
        self.assertIsNone(semantic_task_signature({
            "topic": "linear_equations",
            "generation_parameters": {"coefficient": 0, "constant": 1, "rhs": 2},
        }))
        self.assertEqual(boundary_case_tags({
            "topic": "linear_equations",
            "generation_parameters": {"coefficient": 0, "constant": 1, "rhs": 2},
        }), ())

    def test_polynomial_and_integral_signature_branches(self):
        integral = {
            "degree": 1,
            "coefficients": "[[0, 1], [1, 2]]",
            "lower": "0",
            "upper": "1",
        }
        self.assertEqual(
            self._signature("polynomial_definite_integral", integral),
            self._signature("polynomial_definite_integral", dict(integral)),
        )
        # Bounds are ordered: swapping lower/upper changes the signature.
        self.assertNotEqual(
            self._signature("polynomial_definite_integral", integral),
            self._signature(
                "polynomial_definite_integral",
                dict(integral, lower="1", upper="0"),
            ),
        )
        # Equal bounds and schema mismatches fail closed.
        self.assertIsNone(semantic_task_signature({
            "topic": "polynomial_definite_integral",
            "generation_parameters": dict(integral, lower="2", upper="2"),
        }))
        self.assertIsNone(semantic_task_signature({
            "topic": "polynomial_definite_integral",
            "generation_parameters": {"coefficients": integral["coefficients"]},
        }))
        # Non-canonical JSON payload (spacing) and non-text payloads fail closed.
        self.assertIsNone(semantic_task_signature({
            "topic": "polynomial_derivative",
            "generation_parameters": {"degree": 1, "coefficients": "[[0,1]]"},
        }))
        self.assertIsNone(semantic_task_signature({
            "topic": "polynomial_derivative",
            "generation_parameters": {"degree": 1, "coefficients": [[0, 1]]},
        }))
        # Constant-only polynomial: derivative is identically empty -> no signature.
        self.assertIsNone(semantic_task_signature({
            "topic": "polynomial_derivative",
            "generation_parameters": {"degree": 0, "coefficients": "[[0, 5]]"},
        }))
        # Non-text bound fails closed.
        self.assertIsNone(semantic_task_signature({
            "topic": "polynomial_definite_integral",
            "generation_parameters": dict(integral, lower=0),
        }))

    def test_signature_rejects_disallowed_operands_and_types(self):
        self.assertIsNone(semantic_task_signature({
            "topic": "arithmetic",
            "generation_parameters": {"a": "7", "operator": "+", "b": 1},
        }))
        self.assertIsNone(semantic_task_signature({
            "topic": "arithmetic",
            "generation_parameters": {"a": 1, "operator": "/", "b": 1},
        }))
        self.assertIsNone(semantic_task_signature({
            "topic": "rational_arithmetic",
            "generation_parameters": {"a": "1/2", "operator": "/", "b": "0"},
        }))
        self.assertIsNone(semantic_task_signature({
            "topic": "rational_arithmetic",
            "generation_parameters": {"a": "1/2", "operator": "%", "b": "1/3"},
        }))
        self.assertIsNone(semantic_task_signature({
            "topic": "matrix_determinant_2x2",
            "generation_parameters": {"a": 1, "b": 2, "c": 3},
        }))
        self.assertIsNone(semantic_task_signature({
            "topic": "linear_system_2x2",
            "generation_parameters": {"a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1},
        }))
        self.assertIsNone(semantic_task_signature({"topic": 42, "generation_parameters": {}}))
        self.assertIsNone(semantic_task_signature({"topic": "arithmetic"}))
        self.assertEqual(boundary_case_tags(None), ())
        self.assertEqual(boundary_case_tags({"topic": "arithmetic"}), ())

    def test_boundary_tag_branches_across_topics(self):
        def tags(topic, parameters):
            return set(boundary_case_tags({
                "topic": topic, "generation_parameters": parameters,
            }))

        # arithmetic: unit operand with zero result
        self.assertTrue(
            {"unit_operand", "zero_result"}
            <= tags("arithmetic", {"a": 1, "operator": "+", "b": -1})
        )
        # rational: unit divisor, integer and unit operands, max reduced numerator
        self.assertTrue(
            {"unit_divisor", "integer_rational_operand", "unit_value_operand",
             "maximum_reduced_numerator_12"}
            <= tags("rational_arithmetic", {"a": "12/5", "operator": "/", "b": "1"})
        )
        self.assertIn(
            "maximum_reduced_denominator_12",
            tags("rational_arithmetic", {"a": "5/12", "operator": "+", "b": "2"}),
        )
        # linear: coefficient 9, constant 20, solution 12 in one row
        self.assertTrue(
            {"maximum_linear_coefficient_9", "maximum_constant_magnitude_20",
             "maximum_solution_magnitude_12"}
            <= tags("linear_equations", {"coefficient": 9, "constant": 20, "rhs": 128})
        )
        self.assertIn(
            "unit_linear_coefficient",
            tags("linear_equations", {"coefficient": -1, "constant": 0, "rhs": 5}),
        )
        # polynomial derivative: minimum degree, zero constant, coefficient 5,
        # zero lower-order coefficient
        self.assertTrue(
            {"minimum_degree", "zero_constant_term",
             "maximum_coefficient_magnitude_5", "zero_lower_order_coefficient"}
            <= tags("polynomial_derivative",
                    {"degree": 2, "coefficients": "[[0, 0], [1, 5], [2, 3]]"})
        )
        self.assertIn(
            "maximum_degree",
            tags("polynomial_derivative", {"degree": 5, "coefficients": "[[5, 1]]"}),
        )
        # definite integral: reversed bounds, interval containing zero,
        # bound magnitude 4, fractional third bound
        self.assertTrue(
            {"reversed_integration_bounds"}
            <= tags("polynomial_definite_integral",
                    {"degree": 1, "coefficients": "[[0, 0], [1, 1]]",
                     "lower": "1", "upper": "0"})
        )
        self.assertTrue(
            {"interval_contains_zero", "maximum_bound_magnitude_4"}
            <= tags("polynomial_definite_integral",
                    {"degree": 1, "coefficients": "[[0, 0], [1, 1]]",
                     "lower": "0", "upper": "4"})
        )
        self.assertIn(
            "third_fractional_bound",
            tags("polynomial_definite_integral",
                 {"degree": 1, "coefficients": "[[0, 0], [1, 1]]",
                  "lower": "0", "upper": "1/3"}),
        )
        # matrix determinant: zero entry, maximum entry 9, singular, unit det
        self.assertTrue(
            {"zero_matrix_entry", "maximum_entry_magnitude_9", "singular_matrix"}
            <= tags("matrix_determinant_2x2", {"a": 0, "b": 9, "c": 0, "d": 9})
        )
        self.assertIn(
            "unit_determinant_magnitude_1",
            tags("matrix_determinant_2x2", {"a": 1, "b": 0, "c": 0, "d": 1}),
        )
        # matrix inverse uses edge magnitude 6
        self.assertIn(
            "maximum_entry_magnitude_6",
            tags("matrix_inverse_2x2", {"a": 6, "b": 1, "c": 1, "d": 1}),
        )
        # linear system: zero coefficient, maximum coefficient 5,
        # near-singular unit determinant, solution magnitude 5
        self.assertTrue(
            {"zero_system_coefficient", "unit_determinant_near_singular"}
            <= tags("linear_system_2x2",
                    {"a": 0, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1})
        )
        self.assertIn(
            "maximum_system_coefficient_5",
            tags("linear_system_2x2",
                 {"a": 5, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1}),
        )
        self.assertIn(
            "maximum_solution_magnitude_5",
            tags("linear_system_2x2",
                 {"a": 1, "b": 0, "c": 5, "d": 0, "e": 1, "f": 0}),
        )


if __name__ == "__main__":
    unittest.main()
