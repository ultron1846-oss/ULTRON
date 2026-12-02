import hashlib
import json
import unittest

from ultron_core.evaluation_quality_fixtures import evaluate_quality_fixture_predictions


class QualityFixtureMetricTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = {
            "case-a": {"invalid_premise": True, "explanation_consistent": True},
            "case-b": {"invalid_premise": True, "explanation_consistent": False},
            "case-c": {"invalid_premise": False, "explanation_consistent": True},
            "case-d": {"invalid_premise": False, "explanation_consistent": False},
        }
        canonical = [
            [key, [labels["invalid_premise"], labels["explanation_consistent"]]]
            for key, labels in self.fixtures.items()
        ]
        self.fixture_hash = hashlib.sha256(
            json.dumps(sorted(canonical), separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        self.predictions = {
            "case-a": {"invalid_premise": True, "explanation_consistent": True},
            "case-b": {"invalid_premise": False, "explanation_consistent": False},
            "case-c": {"invalid_premise": True, "explanation_consistent": False},
            "case-d": {"invalid_premise": False, "explanation_consistent": False},
        }

    def evaluate(self, predictions=None, fixtures=None, fixture_hash=None):
        return evaluate_quality_fixture_predictions(
            self.fixtures if fixtures is None else fixtures,
            self.predictions if predictions is None else predictions,
            benchmark_manifest_sha256="c" * 64,
            fixture_manifest_sha256=self.fixture_hash if fixture_hash is None else fixture_hash,
            label_provenance="independent dual-review fixture set v1",
        )

    def test_reports_confusion_matrix_and_quality_metrics(self):
        report = self.evaluate()
        invalid = report["metrics"]["invalid_premise"]
        self.assertEqual(
            (invalid["true_positive"], invalid["false_positive"],
             invalid["true_negative"], invalid["false_negative"]),
            (1, 1, 1, 1),
        )
        self.assertAlmostEqual(invalid["accuracy_answered"], 0.5)
        self.assertAlmostEqual(invalid["precision"], 0.5)
        self.assertAlmostEqual(invalid["recall"], 0.5)
        self.assertAlmostEqual(invalid["specificity"], 0.5)
        self.assertAlmostEqual(invalid["f1"], 0.5)
        agreement = report["metrics"]["explanation_consistent"]
        self.assertEqual(
            (agreement["true_positive"], agreement["false_positive"],
             agreement["true_negative"], agreement["false_negative"]),
            (1, 0, 2, 1),
        )
        self.assertAlmostEqual(agreement["accuracy_answered"], 0.75)
        self.assertAlmostEqual(agreement["f1"], 2 / 3)
        self.assertFalse(report["model_invoked"])
        self.assertFalse(report["training_performed"])
        self.assertFalse(report["proof_verified"])

    def test_abstentions_are_counted_and_excluded_from_confusion_metrics(self):
        predictions = {key: dict(value) for key, value in self.predictions.items()}
        predictions["case-a"]["invalid_premise"] = None
        report = self.evaluate(predictions=predictions)
        metric = report["metrics"]["invalid_premise"]
        self.assertEqual(metric["abstentions"], 1)
        self.assertEqual(metric["answered"], 3)
        self.assertEqual(metric["total"], 4)
        self.assertEqual(metric["coverage"], 0.75)
        self.assertEqual(metric["true_positive"], 0)

    def test_rejects_digest_mismatch_incomplete_predictions_and_bad_types(self):
        with self.assertRaisesRegex(ValueError, "fixture_manifest_sha256"):
            self.evaluate(fixture_hash="d" * 64)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            self.evaluate(predictions={})
        malformed = dict(self.predictions)
        malformed["case-a"] = {"invalid_premise": 1, "explanation_consistent": True}
        with self.assertRaisesRegex(ValueError, "bool or None"):
            self.evaluate(predictions=malformed)
        bad_labels = dict(self.fixtures)
        bad_labels["case-a"] = {"invalid_premise": 1, "explanation_consistent": True}
        with self.assertRaisesRegex(ValueError, "booleans"):
            self.evaluate(fixtures=bad_labels)

    def test_requires_complete_prediction_records(self):
        malformed = dict(self.predictions)
        malformed["case-a"] = {"invalid_premise": True}
        with self.assertRaisesRegex(ValueError, "exactly the required"):
            self.evaluate(predictions=malformed)


if __name__ == "__main__":
    unittest.main()
