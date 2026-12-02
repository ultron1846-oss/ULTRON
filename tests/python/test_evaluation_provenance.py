import unittest

from ultron_core.evaluation_provenance import bind_evaluation_report_provenance


class EvaluationProvenanceBindingTests(unittest.TestCase):
    def setUp(self):
        self.report = {
            "schema_version": 5,
            "scoring_version": "ultron_exact_answer_scoring_v5",
            "benchmark_manifest_sha256": "a" * 64,
            "model_evaluated": True,
            "training_performed": False,
            "exact_accuracy_all": 0.5,
        }
        self.provenance = {
            "checkpoint_sha256": "b" * 64,
            "model_config_sha256": "c" * 64,
            "tokenizer_sha256": "d" * 64,
            "task_serialization_sha256": "e" * 64,
            "inference_settings": {
                "temperature": 0.0,
                "sampling": False,
                "max_new_tokens": 128,
                "seed": 42,
            },
            "runtime": {
                "python_version": "3.11.0",
                "framework": "pytorch",
                "framework_version": "2.x",
                "device": "cpu",
            },
            "tools_enabled": False,
        }

    def test_binds_all_artifact_digests_and_execution_metadata(self):
        binding = bind_evaluation_report_provenance(self.report, self.provenance)
        self.assertEqual(binding["benchmark_manifest_sha256"], "a" * 64)
        self.assertEqual(binding["checkpoint_sha256"], "b" * 64)
        self.assertEqual(binding["runtime"], self.provenance["runtime"])
        self.assertTrue(binding["model_evaluated"])
        self.assertFalse(binding["tools_enabled"])
        self.assertFalse(binding["training_performed"])
        self.assertFalse(binding["checkpoint_artifact_bytes_verified"])
        self.assertEqual(len(binding["evaluation_report_sha256"]), 64)
        self.assertEqual(len(binding["inference_settings_sha256"]), 64)
        self.assertEqual(len(binding["runtime_sha256"]), 64)

    def test_report_digest_changes_when_scored_metrics_change(self):
        first = bind_evaluation_report_provenance(self.report, self.provenance)
        changed = dict(self.report, exact_accuracy_all=0.75)
        second = bind_evaluation_report_provenance(changed, self.provenance)
        self.assertNotEqual(first["evaluation_report_sha256"], second["evaluation_report_sha256"])

    def test_rejects_unexecuted_or_tool_assisted_report(self):
        report = dict(self.report, model_evaluated=False)
        with self.assertRaisesRegex(ValueError, "model-evaluated"):
            bind_evaluation_report_provenance(report, self.provenance)
        metadata = dict(self.provenance, tools_enabled=True)
        with self.assertRaisesRegex(ValueError, "tools_enabled=False"):
            bind_evaluation_report_provenance(self.report, metadata)

    def test_rejects_bad_hashes_schema_and_noncanonical_settings(self):
        metadata = dict(self.provenance, checkpoint_sha256="bad")
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            bind_evaluation_report_provenance(self.report, metadata)
        metadata = dict(self.provenance)
        metadata["inference_settings"] = {"temperature": float("nan")}
        with self.assertRaisesRegex(ValueError, "canonical JSON"):
            bind_evaluation_report_provenance(self.report, metadata)
        with self.assertRaisesRegex(ValueError, "required schema"):
            bind_evaluation_report_provenance(self.report, dict(self.provenance, unexpected=True))


if __name__ == "__main__":
    unittest.main()
