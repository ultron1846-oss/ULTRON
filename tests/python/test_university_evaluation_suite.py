"""Regression tests for the bounded university evaluation suite."""
import unittest

from tools.math_generators.university.evaluation_suite import (
    build_independently_validated_university_suite,
    independently_validated_university_topics,
    score_university_predictions,
    university_catalog_topics,
    verify_independently_validated_university_suite,
)
from tools.math_generators.university.generators import TOPICS


REVISION = "a" * 40


class UniversityEvaluationSuiteTests(unittest.TestCase):
    def test_suite_covers_all_independently_validated_university_topics(self):
        validated = independently_validated_university_topics()
        self.assertEqual(len(validated), 67)
        self.assertTrue(set(validated).issubset(set(university_catalog_topics())))
        self.assertTrue(set(item["generator_topic"] for item in (
            build_independently_validated_university_suite(
                seed=20261130, benchmark_revision=REVISION, difficulty=2
            )["examples"]
        )).issubset(set(TOPICS)))

        first = build_independently_validated_university_suite(
            seed=20261130,
            benchmark_revision=REVISION,
            examples_per_topic=1,
            difficulty=2,
        )
        second = build_independently_validated_university_suite(
            seed=20261130,
            benchmark_revision=REVISION,
            examples_per_topic=1,
            difficulty=2,
        )
        manifest = first["manifest"]
        self.assertEqual(manifest["topics"], list(validated))
        self.assertEqual(manifest["example_count"], 67)
        self.assertEqual(manifest["manifest_sha256"], second["manifest"]["manifest_sha256"])
        self.assertEqual(first["examples"], second["examples"])
        self.assertTrue(manifest["independent_validation_evidence_bound"])
        self.assertTrue(manifest["generator_verification_passed"])
        self.assertTrue(manifest["evaluation_only"])
        self.assertFalse(manifest["model_evaluated"])
        self.assertFalse(manifest["training_performed"])
        self.assertFalse(manifest["corpus_written"])
        self.assertNotIn("answer", manifest["example_records"][0])
        self.assertNotIn("problem", manifest["example_records"][0])

        verified = verify_independently_validated_university_suite(
            first, benchmark_revision=REVISION
        )
        self.assertTrue(verified["valid"])
        self.assertEqual(verified["example_count"], 67)

    def test_catalog_aliases_have_distinct_evaluation_ids(self):
        suite = build_independently_validated_university_suite(
            seed=7400,
            benchmark_revision=REVISION,
            topics=("Bayes_theorem", "conditional_probability"),
        )
        examples = suite["examples"]
        self.assertEqual(len({item["id"] for item in examples}), 2)
        self.assertEqual(
            examples[0]["problem"]["id"],
            examples[1]["problem"]["id"],
        )
        self.assertEqual(
            {item["catalog_topic"] for item in examples},
            {"Bayes_theorem", "conditional_probability"},
        )
        self.assertTrue(
            verify_independently_validated_university_suite(
                suite, benchmark_revision=REVISION
            )["valid"]
        )

    def test_exact_canonical_predictions_are_scored_without_model_invocation(self):
        suite = build_independently_validated_university_suite(
            seed=7100,
            benchmark_revision=REVISION,
            examples_per_topic=1,
            difficulty=1,
        )
        examples = suite["examples"]
        predictions = {item["id"]: item["problem"]["answer"] for item in examples}
        report = score_university_predictions(examples, predictions)
        self.assertEqual(report["total"], 67)
        self.assertEqual(report["exact_correct"], 67)
        self.assertEqual(report["exact_accuracy_all"], 1.0)
        self.assertEqual(report["coverage"], 1.0)
        self.assertEqual(report["scoring_method"], "canonical_exact_string_match")
        self.assertTrue(report["predictions_are_caller_supplied"])
        self.assertFalse(report["model_invoked"])
        self.assertFalse(report["model_evaluated"])
        self.assertFalse(report["training_performed"])

    def test_error_classes_and_unknown_prediction_ids_are_handled(self):
        topics = independently_validated_university_topics()[:4]
        suite = build_independently_validated_university_suite(
            seed=7200,
            benchmark_revision=REVISION,
            examples_per_topic=1,
            difficulty=1,
            topics=topics,
        )
        examples = suite["examples"]
        predictions = {
            examples[0]["id"]: None,
            examples[1]["id"]: 17,
            examples[2]["id"]: "wrong answer",
            examples[3]["id"]: examples[3]["problem"]["answer"],
        }
        report = score_university_predictions(examples, predictions)
        self.assertEqual(report["abstentions"], 1)
        self.assertEqual(report["malformed_output"], 1)
        self.assertEqual(report["incorrect_answer"], 1)
        self.assertEqual(report["exact_correct"], 1)
        self.assertEqual(report["coverage"], 0.75)
        self.assertEqual(report["valid_answer_rate"], 0.5)

        with self.assertRaisesRegex(ValueError, "prediction IDs"):
            score_university_predictions(examples, {"unknown-id": "x"})

    def test_unvalidated_topics_and_unbounded_requests_are_rejected(self):
        unvalidated = next(
            topic for topic in university_catalog_topics()
            if topic not in set(independently_validated_university_topics())
        )
        with self.assertRaisesRegex(ValueError, "independent-validation evidence"):
            build_independently_validated_university_suite(
                seed=1, benchmark_revision=REVISION, topics=(unvalidated,)
            )
        for kwargs in (
            {"seed": True},
            {"seed": 1, "examples_per_topic": 0},
            {"seed": 1, "examples_per_topic": 11},
            {"seed": 1, "difficulty": True},
            {"seed": 1, "benchmark_revision": "main"},
            {"seed": 1, "benchmark_revision": REVISION, "topics": ()},
        ):
            if "benchmark_revision" not in kwargs:
                kwargs["benchmark_revision"] = REVISION
            with self.subTest(kwargs=kwargs), self.assertRaises((TypeError, ValueError)):
                build_independently_validated_university_suite(**kwargs)

    def test_suite_verification_rejects_tampered_problem_and_revision(self):
        suite = build_independently_validated_university_suite(
            seed=7300,
            benchmark_revision=REVISION,
            examples_per_topic=1,
            difficulty=1,
            topics=independently_validated_university_topics()[:3],
        )
        examples = list(suite["examples"])
        examples[0] = dict(examples[0])
        examples[0]["problem"] = dict(examples[0]["problem"])
        examples[0]["problem"]["answer"] = "tampered"
        tampered = {**suite, "examples": tuple(examples)}
        self.assertFalse(
            verify_independently_validated_university_suite(
                tampered, benchmark_revision=REVISION
            )["valid"]
        )
        self.assertFalse(
            verify_independently_validated_university_suite(
                suite, benchmark_revision="b" * 40
            )["valid"]
        )


if __name__ == "__main__":
    unittest.main()
