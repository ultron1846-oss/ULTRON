import unittest

from ultron_core.data_generation import generate_examples
from ultron_core.evaluation_stratification import evaluate_stratified_predictions
from ultron_core.evaluation_stratified_regression import compare_stratified_evaluation_reports


class StratifiedRegressionComparisonTests(unittest.TestCase):
    def setUp(self):
        self.examples = tuple(generate_examples(61601, 8, topics=("arithmetic", "linear_equations")))
        self.predictions = {item.example_id: item.exact_answer for item in self.examples}
        self.labels = {
            item.example_id: item.topic for item in self.examples
        }
        self.manifest = "f" * 64

    def report(self, predictions=None, labels=None, manifest=None):
        return evaluate_stratified_predictions(
            self.examples,
            self.predictions if predictions is None else predictions,
            benchmark_manifest_sha256=self.manifest if manifest is None else manifest,
            transfer_categories=self.labels if labels is None else labels,
            label_provenance="reviewed transfer labels fixture",
        )

    def test_identical_reports_have_no_regression(self):
        reference = self.report()
        candidate = self.report()
        result = compare_stratified_evaluation_reports(reference, candidate)
        self.assertFalse(result["regression_detected"])
        self.assertEqual(result["overall"]["metric_deltas"]["exact_accuracy_all"], 0.0)
        self.assertFalse(result["training_performed"])

    def test_flags_overall_category_and_sequence_bucket_regression(self):
        reference = self.report()
        candidate_predictions = dict(self.predictions)
        arithmetic_example = next(item for item in self.examples if item.topic == "arithmetic")
        candidate_predictions[arithmetic_example.example_id] = "999999"
        candidate = self.report(predictions=candidate_predictions)
        result = compare_stratified_evaluation_reports(reference, candidate)
        self.assertTrue(result["regression_detected"])
        self.assertTrue(result["per_transfer_category"]["arithmetic"]["regression_detected"])
        self.assertTrue(result["per_sequence_length_bucket"]["short_0_32_words"]["regression_detected"])
        self.assertTrue(any(row["scope"] == "overall" and row["regression_detected"]
                            for row in result["regression_scopes"]))

    def test_rejects_different_benchmark_or_transfer_label_digest(self):
        reference = self.report()
        with self.assertRaisesRegex(ValueError, "different benchmark"):
            compare_stratified_evaluation_reports(reference, self.report(manifest="1" * 64))
        changed_labels = dict(self.labels)
        changed_labels[self.examples[0].example_id] = "different_label"
        with self.assertRaisesRegex(ValueError, "different transfer-label"):
            compare_stratified_evaluation_reports(reference, self.report(labels=changed_labels))

    def test_rejects_invalid_report_contract(self):
        reference = self.report()
        malformed = dict(reference, report_kind="unsupported")
        with self.assertRaisesRegex(ValueError, "supported stratified"):
            compare_stratified_evaluation_reports(reference, malformed)


if __name__ == "__main__":
    unittest.main()
