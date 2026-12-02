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


if __name__ == "__main__":
    unittest.main()
