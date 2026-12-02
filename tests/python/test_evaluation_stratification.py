import unittest
from dataclasses import replace

from ultron_core.data_generation import generate_examples
from ultron_core.evaluation_stratification import (
    _word_bucket,
    evaluate_stratified_predictions,
)


class StratifiedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.examples = tuple(generate_examples(61201, 6, topics=("arithmetic", "linear_equations")))
        self.predictions = {item.example_id: item.exact_answer for item in self.examples}
        self.labels = {
            item.example_id: ("surface_transfer" if item.index % 2 else "compositional_transfer")
            for item in self.examples
        }
        self.manifest_hash = "b" * 64

    def test_report_is_manifest_bound_and_stratifies_caller_labels(self):
        report = evaluate_stratified_predictions(
            self.examples,
            self.predictions,
            benchmark_manifest_sha256=self.manifest_hash,
            transfer_categories=self.labels,
            label_provenance="independent fixture curator v1",
        )
        self.assertEqual(report["benchmark_manifest_sha256"], self.manifest_hash)
        self.assertEqual(report["overall"]["exact_correct"], len(self.examples))
        self.assertEqual(set(report["per_transfer_category"]), {
            "compositional_transfer", "surface_transfer"
        })
        self.assertEqual(
            sum(group["total_examples"] for group in report["per_transfer_category"].values()),
            len(self.examples),
        )
        self.assertEqual(
            sum(group["total_examples"] for group in report["per_sequence_length_bucket"].values()),
            len(self.examples),
        )
        self.assertTrue(report["transfer_label_independent_review_required"])
        self.assertFalse(report["model_invoked"])
        self.assertFalse(report["training_performed"])

    def test_rejects_missing_extra_and_empty_transfer_labels(self):
        with self.assertRaisesRegex(ValueError, "every frozen example"):
            evaluate_stratified_predictions(
                self.examples, self.predictions,
                benchmark_manifest_sha256=self.manifest_hash,
                transfer_categories={},
                label_provenance="fixture",
            )
        extra = dict(self.labels)
        extra["not-in-suite"] = "transfer"
        with self.assertRaisesRegex(ValueError, "exactly once"):
            evaluate_stratified_predictions(
                self.examples, self.predictions,
                benchmark_manifest_sha256=self.manifest_hash,
                transfer_categories=extra,
                label_provenance="fixture",
            )
        empty = dict(self.labels)
        empty[self.examples[0].example_id] = "  "
        with self.assertRaisesRegex(ValueError, "non-empty"):
            evaluate_stratified_predictions(
                self.examples, self.predictions,
                benchmark_manifest_sha256=self.manifest_hash,
                transfer_categories=empty,
                label_provenance="fixture",
            )

    def test_rejects_unbound_manifest_and_missing_label_provenance(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            evaluate_stratified_predictions(
                self.examples, self.predictions,
                benchmark_manifest_sha256="mutable",
                transfer_categories=self.labels,
                label_provenance="fixture",
            )
        with self.assertRaisesRegex(ValueError, "provenance"):
            evaluate_stratified_predictions(
                self.examples, self.predictions,
                benchmark_manifest_sha256=self.manifest_hash,
                transfer_categories=self.labels,
                label_provenance=" ",
            )

    def test_word_bucket_boundaries_are_explicit_and_stable(self):
        item = self.examples[0]
        self.assertEqual(_word_bucket(replace(item, input_text=" ".join(["w"] * 32))), "short_0_32_words")
        self.assertEqual(_word_bucket(replace(item, input_text=" ".join(["w"] * 33))), "medium_33_128_words")
        self.assertEqual(_word_bucket(replace(item, input_text=" ".join(["w"] * 128))), "medium_33_128_words")
        self.assertEqual(_word_bucket(replace(item, input_text=" ".join(["w"] * 129))), "long_129_plus_words")


if __name__ == "__main__":
    unittest.main()
