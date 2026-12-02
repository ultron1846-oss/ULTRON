import hashlib
import json
import time
import unittest
from ultron_core.data_generation import generate_examples, validate_example_text
from ultron_core.evaluation import evaluate_confidence_calibration, evaluate_predictions

# A rational-text input whose direct Fraction conversion does not terminate
# in reasonable time; every untrusted-answer path must fail closed on it.
UNBOUNDED_EXPONENT_ANSWER = "1e999999999"

class ExactAnswerEvaluationTests(unittest.TestCase):
    def test_reports_exact_accuracy_coverage_and_abstentions(self):
        examples = generate_examples(88, 30, topics=("arithmetic",))
        predictions = {item.example_id: item.exact_answer for item in examples}
        predictions[examples[0].example_id] = "0" if examples[0].exact_answer != "0" else "1"
        predictions[examples[1].example_id] = None
        predictions[examples[2].example_id] = "not a rational"
        report = evaluate_predictions(examples, predictions)
        self.assertEqual(report["total_examples"], 30)
        self.assertEqual(report["attempted"], 29)
        self.assertEqual(report["answered"], 28)
        self.assertEqual(report["abstentions"], 1)
        self.assertEqual(report["invalid_predictions"], 1)
        self.assertEqual(report["incorrect_valid_predictions"], 1)
        self.assertEqual(report["correct"], 27)
        self.assertAlmostEqual(report["coverage"], 29 / 30)
        self.assertAlmostEqual(report["valid_answer_rate"], 28 / 30)
        self.assertAlmostEqual(report["exact_accuracy_all"], 27 / 30)
        self.assertAlmostEqual(report["exact_accuracy_answered"], 27 / 28)
        self.assertFalse(report["proof_verified"])
        self.assertFalse(report["model_evaluated"])
        self.assertFalse(report["training_performed"])
        self.assertEqual(report["schema_version"], 5)
        self.assertEqual(report["error_class_counts"], {
            "abstention": 1, "correct_answer": 27, "incorrect_answer": 1,
            "malformed_output": 1,
        })


    def test_invalid_predictions_are_not_abstentions(self):
        examples = generate_examples(93, 30)
        predictions = {item.example_id: item.exact_answer for item in examples}
        predictions[examples[0].example_id] = "invalid answer"
        predictions[examples[1].example_id] = None
        report = evaluate_predictions(examples, predictions)
        self.assertEqual(report["attempted"], 29)
        self.assertEqual(report["answered"], 28)
        self.assertEqual(report["invalid_predictions"], 1)
        self.assertEqual(report["abstentions"], 1)
        self.assertAlmostEqual(report["coverage"], 29 / 30)
        self.assertAlmostEqual(report["valid_answer_rate"], 28 / 30)


    def test_scores_exact_linear_system_answer_pairs(self):
        examples = generate_examples(724, 20, topics=("linear_system_2x2",))
        predictions = {item.example_id: item.exact_answer for item in examples}
        first = examples[0]
        predictions[first.example_id] = "x=999, y=-999"
        report = evaluate_predictions(examples, predictions)
        self.assertEqual(report["answered"], 20)
        self.assertEqual(report["correct"], 19)
        self.assertEqual(report["incorrect_valid_predictions"], 1)
        self.assertAlmostEqual(report["per_topic"]["linear_system_2x2"]["exact_accuracy_all"], 19 / 20)

    def test_scores_exact_polynomial_definite_integral_predictions(self):
        examples = generate_examples(39, 25, topics=("polynomial_definite_integral",))
        predictions = {item.example_id: item.exact_answer for item in examples}
        report = evaluate_predictions(examples, predictions)
        self.assertEqual(report["correct"], 25)
        self.assertEqual(report["exact_accuracy_all"], 1.0)
        self.assertEqual(report["per_topic"]["polynomial_definite_integral"]["exact_accuracy_all"], 1.0)


    def test_non_string_prediction_is_counted_as_invalid(self):
        examples = generate_examples(94, 5)
        predictions = {item.example_id: item.exact_answer for item in examples}
        predictions[examples[0].example_id] = 123
        report = evaluate_predictions(examples, predictions)
        self.assertEqual(report["attempted"], 5)
        self.assertEqual(report["answered"], 4)
        self.assertEqual(report["invalid_predictions"], 1)
        self.assertEqual(report["abstentions"], 0)

    def test_polynomial_answers_are_scored_by_exact_symbolic_equivalence(self):
        examples = generate_examples(29, 100, topics=("polynomial_derivative",))
        predictions = {item.example_id: item.exact_answer for item in examples}
        item = next(item for item in examples if " + " in item.exact_answer or " - " in item.exact_answer)
        target = item.exact_answer
        equivalent = target.replace(" ", "")
        self.assertNotEqual(equivalent, target)
        predictions[item.example_id] = equivalent
        report = evaluate_predictions(examples, predictions)
        self.assertEqual(report["correct"], 100)
        self.assertEqual(report["error_class_counts"]["correct_answer"], 100)

    def test_evaluator_scores_exact_matrix_inverse_predictions(self):
        examples = generate_examples(725, 30, topics=("matrix_inverse_2x2",))
        predictions = {item.example_id: item.exact_answer for item in examples}
        report = evaluate_predictions(examples, predictions)
        self.assertEqual(report["correct"], 30)
        self.assertEqual(report["error_class_counts"]["correct_answer"], 30)
        predictions[examples[0].example_id] = "not a matrix"
        report = evaluate_predictions(examples, predictions)
        self.assertEqual(report["invalid_predictions"], 1)
        self.assertEqual(report["correct"], 29)

    def test_scores_exact_polynomial_derivative_predictions(self):
        examples = generate_examples(29, 25, topics=("polynomial_derivative",))
        predictions = {item.example_id: item.exact_answer for item in examples}
        report = evaluate_predictions(examples, predictions)
        self.assertEqual(report["correct"], 25)
        self.assertEqual(report["exact_accuracy_all"], 1.0)
        self.assertEqual(report["per_topic"]["polynomial_derivative"]["exact_accuracy_all"], 1.0)


    def test_rejects_prediction_ids_outside_evaluation_set(self):
        examples = generate_examples(4, 5)
        with self.assertRaisesRegex(ValueError, "IDs not present"):
            evaluate_predictions(examples, {"unknown-id": "1"})

    def test_rejects_duplicate_reference_ids(self):
        examples = generate_examples(4, 5)
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            evaluate_predictions((examples[0], examples[0]), {})

    def test_unbounded_exponent_prediction_is_invalid_not_a_hang(self):
        # Regression: caller answers used to reach Fraction() unguarded,
        # where "1e999999999" exhausts the process instead of returning.
        examples = generate_examples(11, 3, topics=("arithmetic",))
        started = time.monotonic()
        report = evaluate_predictions(
            examples,
            {examples[0].example_id: UNBOUNDED_EXPONENT_ANSWER},
            benchmark_manifest_sha256="b" * 64,
        )
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertEqual(report["invalid_predictions"], 1)
        self.assertEqual(report["answered"], 0)
        self.assertEqual(
            report["detailed_error_class_counts"].get("malformed_output"), 1
        )

    def test_validate_example_text_rejects_unbounded_exponent_answers(self):
        examples = generate_examples(11, 1, topics=("arithmetic",))
        item = examples[0]
        started = time.monotonic()
        self.assertFalse(
            validate_example_text(item.input_text, UNBOUNDED_EXPONENT_ANSWER, item.topic)
        )
        self.assertLess(time.monotonic() - started, 5.0)
        # Legitimately small scientific answers still validate.
        self.assertTrue(validate_example_text("1 + 1", "2", "arithmetic"))

    def test_validate_example_text_bounds_prompt_length(self):
        # Prompts feed regexes whose numeric runs reach Fraction/int
        # conversions; generated prompts are <= 64 chars, so a 4096-char
        # budget rejects oversized input without touching valid examples.
        examples = generate_examples(11, 1, topics=("arithmetic",))
        item = examples[0]
        started = time.monotonic()
        self.assertFalse(validate_example_text("1" * 5000 + " + 1", "2", "arithmetic"))
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertTrue(validate_example_text(item.input_text, item.exact_answer, item.topic))

    def test_wilson_interval_rejects_impossible_counts(self):
        from ultron_core.evaluation import _wilson_interval

        self.assertIsNone(_wilson_interval(0, 0))
        interval = _wilson_interval(1, 2)
        self.assertLessEqual(interval["lower"], interval["upper"])
        with self.assertRaises(ValueError):
            _wilson_interval(5, 3)
        with self.assertRaises(ValueError):
            _wilson_interval(True, 3)
        with self.assertRaises(ValueError):
            _wilson_interval(-1, 3)

    def test_domain_zero_denominator_keeps_its_error_class(self):
        # The bounded parser must not reclassify "1/0" as malformed output.
        examples = generate_examples(11, 1, topics=("arithmetic",))
        report = evaluate_predictions(examples, {examples[0].example_id: "1/0"})
        self.assertEqual(
            report["detailed_error_class_counts"].get("domain_invalid_output"), 1
        )
        self.assertEqual(report["invalid_predictions"], 1)

class ConfidenceCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.examples = generate_examples(20261201, 5, topics=("arithmetic",))
        self.manifest_hash = "a" * 64

    def test_brier_ece_coverage_and_overconfidence_are_reported(self):
        predictions = {}
        for index, item in enumerate(self.examples):
            if index < 2:
                predictions[item.example_id] = {
                    "prediction": item.exact_answer, "confidence": 0.8
                }
            elif index < 4:
                predictions[item.example_id] = {
                    "prediction": "not-an-answer", "confidence": 0.95
                }
            else:
                predictions[item.example_id] = {
                    "prediction": None, "confidence": None
                }
        report = evaluate_confidence_calibration(
            self.examples, predictions,
            benchmark_manifest_sha256=self.manifest_hash, bins=10,
        )
        self.assertEqual(report["total_examples"], 5)
        self.assertEqual(report["answered"], 4)
        self.assertEqual(report["abstentions"], 1)
        self.assertAlmostEqual(report["answer_coverage"], 0.8)
        self.assertEqual(report["exact_correct"], 2)
        self.assertAlmostEqual(report["exact_accuracy_answered"], 0.5)
        self.assertAlmostEqual(report["brier_score"], 0.47125)
        self.assertAlmostEqual(report["expected_calibration_error"], 0.575)
        self.assertEqual(report["overconfident_errors"], 2)
        self.assertFalse(report["model_invoked"])
        self.assertFalse(report["training_performed"])

    def test_all_abstentions_have_no_calibration_score(self):
        predictions = {
            item.example_id: {"prediction": None, "confidence": None}
            for item in self.examples
        }
        report = evaluate_confidence_calibration(
            self.examples, predictions,
            benchmark_manifest_sha256=self.manifest_hash,
        )
        self.assertEqual(report["answered"], 0)
        self.assertEqual(report["abstentions"], 5)
        self.assertIsNone(report["brier_score"])
        self.assertIsNone(report["expected_calibration_error"])
        self.assertIsNone(report["exact_accuracy_answered"])

    def test_rejects_missing_extra_and_unfrozen_prediction_ids(self):
        with self.assertRaisesRegex(ValueError, "every example ID"):
            evaluate_confidence_calibration(
                self.examples, {},
                benchmark_manifest_sha256=self.manifest_hash,
            )
        predictions = {
            item.example_id: {"prediction": item.exact_answer, "confidence": 1.0}
            for item in self.examples
        }
        predictions["not-in-suite"] = {"prediction": "1", "confidence": 0.5}
        with self.assertRaisesRegex(ValueError, "not present"):
            evaluate_confidence_calibration(
                self.examples, predictions,
                benchmark_manifest_sha256=self.manifest_hash,
            )
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            evaluate_confidence_calibration(
                self.examples,
                {item.example_id: {"prediction": item.exact_answer, "confidence": 1.0}
                 for item in self.examples},
                benchmark_manifest_sha256="mutable-branch",
            )

    def test_rejects_invalid_confidence_and_malformed_records(self):
        for invalid in (True, float("nan"), float("inf"), -0.01, 1.01, "0.8"):
            predictions = {
                item.example_id: {"prediction": item.exact_answer, "confidence": 0.5}
                for item in self.examples
            }
            predictions[self.examples[0].example_id]["confidence"] = invalid
            with self.subTest(confidence=invalid):
                with self.assertRaisesRegex(ValueError, "confidence"):
                    evaluate_confidence_calibration(
                        self.examples, predictions,
                        benchmark_manifest_sha256=self.manifest_hash,
                    )
        predictions = {
            item.example_id: {"prediction": item.exact_answer, "confidence": 0.5}
            for item in self.examples
        }
        predictions[self.examples[0].example_id] = {
            "prediction": self.examples[0].exact_answer,
        }
        with self.assertRaisesRegex(ValueError, "exactly prediction and confidence"):
            evaluate_confidence_calibration(
                self.examples, predictions,
                benchmark_manifest_sha256=self.manifest_hash,
            )
        predictions[self.examples[0].example_id] = {
            "prediction": None, "confidence": 0.5,
        }
        with self.assertRaisesRegex(ValueError, "abstention confidence"):
            evaluate_confidence_calibration(
                self.examples, predictions,
                benchmark_manifest_sha256=self.manifest_hash,
            )


    def test_stratified_calibration_reports_frozen_categories_and_character_buckets(self):
        from ultron_core.evaluation import evaluate_stratified_confidence_calibration

        examples = generate_examples(2026, 12, topics=("arithmetic",))
        predictions = {
            item.example_id: {"prediction": item.exact_answer, "confidence": 0.8}
            for item in examples
        }
        categories = {
            item.example_id: ("transfer_seen" if index < 6 else "transfer_unseen")
            for index, item in enumerate(examples)
        }
        category_digest = hashlib.sha256(
            json.dumps(categories, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        report = evaluate_stratified_confidence_calibration(
            examples,
            predictions,
            benchmark_manifest_sha256="a" * 64,
            transfer_categories=categories,
            transfer_categories_sha256=category_digest,
            character_length_edges=(sorted(len(item.input_text) for item in examples)[len(examples) // 2],),
            bins=5,
        )
        self.assertEqual(report["total_examples"], 12)
        self.assertEqual(report["benchmark_manifest_sha256"], "a" * 64)
        self.assertEqual(report["transfer_categories_sha256"], category_digest)
        self.assertEqual(set(report["by_transfer_category"]), {"transfer_seen", "transfer_unseen"})
        self.assertEqual(sum(x["total_examples"] for x in report["by_transfer_category"].values()), 12)
        self.assertEqual(sum(x["total_examples"] for x in report["by_input_character_length"].values()), 12)
        self.assertGreaterEqual(len(report["by_input_character_length"]), 2)
        self.assertEqual(report["length_measure"], "unicode_character_count_not_token_count")
        self.assertFalse(report["model_invoked"])
        self.assertFalse(report["training_performed"])
        for stratum in list(report["by_transfer_category"].values()) + list(report["by_input_character_length"].values()):
            self.assertEqual(stratum["benchmark_manifest_sha256"], "a" * 64)
            self.assertEqual(stratum["calibration_sample_count"], stratum["answered"])

    def test_stratified_calibration_rejects_category_mapping_not_bound_to_all_ids(self):
        from ultron_core.evaluation import evaluate_stratified_confidence_calibration

        examples = generate_examples(2027, 4, topics=("arithmetic",))
        predictions = {
            item.example_id: {"prediction": item.exact_answer, "confidence": 1.0}
            for item in examples
        }
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            evaluate_stratified_confidence_calibration(
                examples,
                predictions,
                benchmark_manifest_sha256="b" * 64,
                transfer_categories={examples[0].example_id: "category"},
                transfer_categories_sha256="c" * 64,
            )



    def test_reasoning_quality_fixture_metrics_are_deterministic_and_digest_bound(self):
        from ultron_core.evaluation import evaluate_reasoning_quality_fixtures

        ids = ["r1", "r2", "r3", "r4", "r5"]
        records = {
            "r1": {"invalid_premise_expected": True, "invalid_premise_detected": True, "explanation_final_answer_agrees": True, "independently_reviewed": True},
            "r2": {"invalid_premise_expected": False, "invalid_premise_detected": False, "explanation_final_answer_agrees": True, "independently_reviewed": True},
            "r3": {"invalid_premise_expected": False, "invalid_premise_detected": True, "explanation_final_answer_agrees": False, "independently_reviewed": True},
            "r4": {"invalid_premise_expected": True, "invalid_premise_detected": False, "explanation_final_answer_agrees": False, "independently_reviewed": True},
            "r5": {"invalid_premise_expected": True, "invalid_premise_detected": None, "explanation_final_answer_agrees": None, "independently_reviewed": True},
        }
        digest = hashlib.sha256(
            json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        report = evaluate_reasoning_quality_fixtures(
            ids,
            records,
            benchmark_manifest_sha256="d" * 64,
            fixture_records_sha256=digest,
        )
        detection = report["invalid_premise_detection"]
        self.assertEqual(detection["true_positive"], 1)
        self.assertEqual(detection["true_negative"], 1)
        self.assertEqual(detection["false_positive"], 1)
        self.assertEqual(detection["false_negative"], 1)
        self.assertEqual(detection["abstentions"], 1)
        self.assertAlmostEqual(detection["coverage"], 4 / 5)
        self.assertAlmostEqual(detection["precision"], 0.5)
        self.assertAlmostEqual(detection["recall"], 0.5)
        self.assertAlmostEqual(detection["f1"], 0.5)
        self.assertAlmostEqual(report["explanation_final_answer_agreement"]["agreement_rate"], 0.5)
        self.assertEqual(report["fixture_records_sha256"], digest)
        self.assertFalse(report["model_invoked"])
        self.assertFalse(report["training_performed"])

    def test_reasoning_quality_fixture_evaluator_rejects_unreviewed_records(self):
        from ultron_core.evaluation import evaluate_reasoning_quality_fixtures

        records = {
            "r1": {
                "invalid_premise_expected": False,
                "invalid_premise_detected": False,
                "explanation_final_answer_agrees": True,
                "independently_reviewed": False,
            }
        }
        digest = hashlib.sha256(
            json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        with self.assertRaisesRegex(ValueError, "independently reviewed"):
            evaluate_reasoning_quality_fixtures(
                ["r1"],
                records,
                benchmark_manifest_sha256="e" * 64,
                fixture_records_sha256=digest,
            )



    def test_provenance_binding_hashes_report_and_frozen_metadata(self):
        from ultron_core.evaluation import bind_evaluation_report_provenance

        report = {
            "schema_version": 5,
            "benchmark_manifest_sha256": "f" * 64,
            "model_evaluated": True,
            "exact_accuracy_all": 0.75,
            "training_performed": False,
        }
        digests = {
            "checkpoint_sha256": "1" * 64,
            "model_config_sha256": "2" * 64,
            "tokenizer_sha256": "3" * 64,
            "task_serialization_sha256": "4" * 64,
            "inference_settings_sha256": "5" * 64,
        }
        first = bind_evaluation_report_provenance(
            report,
            **digests,
            runtime="pinned-python",
            device="cpu",
            tools_enabled=False,
        )
        second = bind_evaluation_report_provenance(
            report,
            **digests,
            runtime="pinned-python",
            device="cpu",
            tools_enabled=False,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["benchmark_manifest_sha256"], "f" * 64)
        self.assertEqual(first["checkpoint_sha256"], "1" * 64)
        self.assertEqual(len(first["evaluation_report_sha256"]), 64)
        self.assertFalse(first["provenance_binding_invoked_model"])
        self.assertFalse(first["training_performed"])

    def test_provenance_binding_rejects_tool_enabled_model_only_report(self):
        from ultron_core.evaluation import bind_evaluation_report_provenance

        report = {
            "schema_version": 5,
            "benchmark_manifest_sha256": "f" * 64,
            "model_evaluated": True,
            "training_performed": False,
        }
        digests = {name: "a" * 64 for name in (
            "checkpoint_sha256",
            "model_config_sha256",
            "tokenizer_sha256",
            "task_serialization_sha256",
            "inference_settings_sha256",
        )}
        with self.assertRaisesRegex(ValueError, "tools_enabled=False"):
            bind_evaluation_report_provenance(
                report,
                **digests,
                runtime="pinned-python",
                device="cpu",
                tools_enabled=True,
            )



    def test_paired_checkpoint_comparison_flags_same_manifest_category_regression(self):
        from ultron_core.evaluation import (
            bind_evaluation_report_provenance,
            compare_paired_checkpoint_reports,
            evaluate_predictions_by_transfer_category,
        )

        examples = generate_examples(440, 20, topics=("arithmetic",))
        ids = [item.example_id for item in examples]
        categories = {
            item.example_id: ("transfer_seen" if index < 10 else "transfer_unseen")
            for index, item in enumerate(examples)
        }
        category_digest = hashlib.sha256(
            json.dumps(categories, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        reference_predictions = {item.example_id: item.exact_answer for item in examples}
        candidate_predictions = dict(reference_predictions)
        for item in examples[:2]:
            candidate_predictions[item.example_id] = "not a rational"

        reference_report = evaluate_predictions(
            examples, reference_predictions, benchmark_manifest_sha256="f" * 64
        )
        candidate_report = evaluate_predictions(
            examples, candidate_predictions, benchmark_manifest_sha256="f" * 64
        )
        reference_report["model_evaluated"] = True
        candidate_report["model_evaluated"] = True
        reference_transfer = evaluate_predictions_by_transfer_category(
            examples, reference_predictions, categories,
            benchmark_manifest_sha256="f" * 64,
            transfer_categories_sha256=category_digest,
        )
        candidate_transfer = evaluate_predictions_by_transfer_category(
            examples, candidate_predictions, categories,
            benchmark_manifest_sha256="f" * 64,
            transfer_categories_sha256=category_digest,
        )

        def provenance(report, checkpoint):
            return bind_evaluation_report_provenance(
                report,
                checkpoint_sha256=checkpoint * 64,
                model_config_sha256="a" * 64,
                tokenizer_sha256="b" * 64,
                task_serialization_sha256="c" * 64,
                inference_settings_sha256="d" * 64,
                runtime="test-fixture",
                device="cpu",
                tools_enabled=False,
            )

        result = compare_paired_checkpoint_reports(
            reference_report,
            candidate_report,
            provenance(reference_report, "1"),
            provenance(candidate_report, "2"),
            reference_transfer,
            candidate_transfer,
            minimum_regression=0.02,
        )
        self.assertTrue(result["regression_detected"])
        self.assertNotEqual(result["reference_checkpoint_sha256"], result["candidate_checkpoint_sha256"])
        self.assertLess(
            result["per_transfer_category_deltas"]["transfer_seen"]["exact_accuracy_all"],
            0,
        )
        self.assertEqual(result["benchmark_manifest_sha256"], "f" * 64)
        self.assertFalse(result["comparison_invoked_model"])
        self.assertFalse(result["training_performed"])

        zero_delta = compare_paired_checkpoint_reports(
            reference_report,
            reference_report,
            provenance(reference_report, "1"),
            provenance(reference_report, "2"),
            reference_transfer,
            reference_transfer,
            minimum_regression=0.0,
        )
        self.assertFalse(zero_delta["regression_detected"])

    def test_paired_checkpoint_comparison_rejects_unbound_reports(self):
        from ultron_core.evaluation import compare_paired_checkpoint_reports

        with self.assertRaisesRegex(ValueError, "schema version must be 5"):
            compare_paired_checkpoint_reports(
                {},
                {},
                {},
                {},
                {},
                {},
            )

    def test_paired_comparison_rejects_cross_family_provenance_envelope(self):
        # The two bind_evaluation_report_provenance families are intentionally
        # different envelopes (evaluation.py digest-kwargs vs
        # evaluation_provenance.py metadata-mapping). Feeding one family's
        # envelope to the other validator must fail clearly, never pass.
        from ultron_core.evaluation import (
            bind_evaluation_report_provenance,
            compare_paired_checkpoint_reports,
            evaluate_predictions_by_transfer_category,
        )
        from ultron_core.evaluation_provenance import (
            bind_evaluation_report_provenance as bind_metadata_envelope,
        )

        examples = generate_examples(442, 20, topics=("arithmetic",))
        ids = [item.example_id for item in examples]
        categories = {
            item.example_id: ("transfer_seen" if index < 10 else "transfer_unseen")
            for index, item in enumerate(examples)
        }
        category_digest = hashlib.sha256(
            json.dumps(categories, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        predictions = {item.example_id: item.exact_answer for item in examples}
        report = evaluate_predictions(
            examples, predictions, benchmark_manifest_sha256="f" * 64
        )
        report["model_evaluated"] = True
        transfer = evaluate_predictions_by_transfer_category(
            examples, predictions, categories,
            benchmark_manifest_sha256="f" * 64,
            transfer_categories_sha256=category_digest,
        )

        family_a = bind_evaluation_report_provenance(
            report,
            checkpoint_sha256="1" * 64,
            model_config_sha256="a" * 64,
            tokenizer_sha256="b" * 64,
            task_serialization_sha256="c" * 64,
            inference_settings_sha256="d" * 64,
            runtime="test-fixture",
            device="cpu",
            tools_enabled=False,
        )
        family_b = bind_metadata_envelope(report, {
            "checkpoint_sha256": "1" * 64,
            "model_config_sha256": "a" * 64,
            "tokenizer_sha256": "b" * 64,
            "task_serialization_sha256": "c" * 64,
            "inference_settings": {"temperature": 1.0},
            "runtime": {"python_version": "3.11.0"},
            "tools_enabled": False,
        })
        # Distinct envelope shapes: this is the mismatch the validator must catch.
        self.assertIn("binding_kind", family_b)
        self.assertNotIn("binding_kind", family_a)
        with self.assertRaisesRegex(ValueError, "runtime|inconsistent"):
            compare_paired_checkpoint_reports(
                report,
                report,
                family_b,
                family_a,
                transfer,
                transfer,
                minimum_regression=0.0,
            )



    def test_final_evaluation_policy_requires_reviewed_reporting_only_split(self):
        from ultron_core.evaluation import validate_final_evaluation_usage_policy

        manifest = {
            "manifest_sha256": "9" * 64,
            "split_name": "final_evaluation",
            "semantic_duplicate_reviewed": True,
            "transfer_labels_reviewed": True,
            "leakage_audit_passed": True,
            "independent_review_count": 1,
        }
        usage = {
            "purpose": "final_evaluation_reporting",
            "reporting_only": True,
            "used_for_training": False,
            "used_for_model_selection": False,
            "used_for_checkpoint_selection": False,
            "used_for_prompt_tuning": False,
            "used_for_threshold_tuning": False,
            "used_for_calibration_fitting": False,
        }
        result = validate_final_evaluation_usage_policy(manifest, usage)
        self.assertTrue(result["policy_check_passed"])
        self.assertEqual(result["manifest_sha256"], "9" * 64)
        self.assertFalse(result["model_invoked"])
        self.assertFalse(result["training_performed"])

    def test_final_evaluation_policy_rejects_tuning_use(self):
        from ultron_core.evaluation import validate_final_evaluation_usage_policy

        manifest = {
            "manifest_sha256": "8" * 64,
            "split_name": "final_evaluation",
            "semantic_duplicate_reviewed": True,
            "transfer_labels_reviewed": True,
            "leakage_audit_passed": True,
            "independent_review_count": 1,
        }
        usage = {
            "purpose": "final_evaluation_reporting",
            "reporting_only": True,
            "used_for_training": False,
            "used_for_model_selection": True,
            "used_for_checkpoint_selection": False,
            "used_for_prompt_tuning": False,
            "used_for_threshold_tuning": False,
            "used_for_calibration_fitting": False,
        }
        with self.assertRaisesRegex(ValueError, "used_for_model_selection=False"):
            validate_final_evaluation_usage_policy(manifest, usage)


if __name__ == "__main__":
    unittest.main()
