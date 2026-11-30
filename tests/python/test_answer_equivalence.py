"""Tests for bounded exact rational and polynomial answer equivalence."""
import unittest

from ultron_core.answer_equivalence import compare_answer_equivalence
from tools.math_generators.university.evaluation_suite import score_university_predictions


class BoundedAnswerEquivalenceTests(unittest.TestCase):
    def test_rational_answers_compare_as_exact_fractions(self):
        result = compare_answer_equivalence("1/2", "0.5", "rational")
        self.assertEqual(result.status, "equivalent")
        self.assertEqual(result.method, "exact_rational_value")
        self.assertEqual(compare_answer_equivalence("2", "3", "integer").status, "not_equivalent")

    def test_polynomial_equivalence_combines_terms_and_expands_products(self):
        result = compare_answer_equivalence("x+x", "2*x", "expression")
        self.assertEqual(result.status, "equivalent")
        self.assertEqual(result.method, "exact_polynomial_normalization")
        self.assertEqual(
            compare_answer_equivalence("(x+1)^2", "x^2+2*x+1", "polynomial").status,
            "equivalent",
        )
        self.assertEqual(
            compare_answer_equivalence("x*y+y*x", "2*x*y", "expression").status,
            "equivalent",
        )

    def test_polynomial_equations_are_normalized_up_to_nonzero_scalar(self):
        result = compare_answer_equivalence("x=2", "2=x", "equation")
        self.assertEqual(result.status, "equivalent")
        self.assertEqual(
            compare_answer_equivalence("x=2", "x=3", "equation").status,
            "not_equivalent",
        )

    def test_unsupported_forms_are_unverifiable_not_guessed_wrong(self):
        result = compare_answer_equivalence("1/x", "x^-1", "expression")
        self.assertEqual(result.status, "unverifiable")
        self.assertIn(
            result.reason_code,
            {"unsupported_polynomial", "polynomial_resource_limit", "parser_rejected"},
        )
        self.assertEqual(
            compare_answer_equivalence("a proof", "another proof", "proof").reason_code,
            "unsupported_answer_type",
        )

    def test_source_rational_and_polynomial_limits_are_enforced(self):
        self.assertEqual(
            compare_answer_equivalence("x", "x" * 257, "expression").reason_code,
            "source_length_limit",
        )
        self.assertEqual(
            compare_answer_equivalence("1", "9" * 100, "rational").reason_code,
            "rational_resource_limit",
        )
        self.assertEqual(
            compare_answer_equivalence("x", ("9" * 100) + "*x", "expression").reason_code,
            "polynomial_resource_limit",
        )
        self.assertEqual(
            compare_answer_equivalence("x", "x^9+0", "expression").reason_code,
            "polynomial_resource_limit",
        )

    def test_bounded_scorer_reports_equivalent_and_unverifiable_outputs(self):
        examples = (
            {
                "id": "poly",
                "catalog_topic": "algebra",
                "problem": {"answer": "2*x", "answer_type": "expression"},
            },
            {
                "id": "rational",
                "catalog_topic": "arithmetic",
                "problem": {"answer": "1/2", "answer_type": "rational"},
            },
            {
                "id": "unsupported",
                "catalog_topic": "algebra",
                "problem": {"answer": "1/x", "answer_type": "expression"},
            },
        )
        predictions = {"poly": "x+x", "rational": "0.5", "unsupported": "x^-1"}
        exact = score_university_predictions(examples, predictions)
        self.assertEqual(exact["incorrect_answer"], 3)
        self.assertEqual(exact["correct"], 0)

        bounded = score_university_predictions(
            examples, predictions, equivalence_mode="bounded"
        )
        self.assertEqual(bounded["exact_correct"], 0)
        self.assertEqual(bounded["equivalent_correct"], 2)
        self.assertEqual(bounded["correct"], 2)
        self.assertEqual(bounded["unverifiable_output"], 1)
        self.assertEqual(bounded["accuracy_all"], 2 / 3)
        self.assertEqual(bounded["equivalence_methods"]["exact_polynomial_normalization"], 1)
        self.assertEqual(bounded["equivalence_methods"]["exact_rational_value"], 1)
        self.assertFalse(bounded["model_invoked"])
        self.assertFalse(bounded["training_performed"])

    def test_invalid_scoring_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "equivalence_mode"):
            score_university_predictions(
                (
                    {
                        "id": "one",
                        "catalog_topic": "algebra",
                        "problem": {"answer": "1", "answer_type": "integer"},
                    },
                ),
                {"one": "1"},
                equivalence_mode="unbounded",
            )


if __name__ == "__main__":
    unittest.main()
