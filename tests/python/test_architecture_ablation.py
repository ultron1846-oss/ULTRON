"""Regression tests for Phase 4 non-training architecture ablations."""
import unittest
from unittest.mock import patch

import torch

from ultron_core import NeuroSparseConfig, NeuroSparseModel
from ultron_core.architecture_ablation import (
    _prime_synthetic_memory,
    _state_digest,
    run_architecture_ablation,
)


def small_config():
    return NeuroSparseConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=1,
        num_experts=4,
        top_k=2,
        expert_multiplier=2,
        max_refinements=2,
        fast_memory_slots=8,
        num_attention_heads=4,
        max_sequence_length=32,
    )


class ArchitectureAblationSwitchTests(unittest.TestCase):
    def test_default_forward_preserves_existing_feature_behavior(self):
        torch.manual_seed(84)
        model = NeuroSparseModel(small_config()).eval()
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.inference_mode():
            default = model(ids)
            explicit = model(ids, use_memory=True, use_refinement=True)
        torch.testing.assert_close(default["logits"], explicit["logits"], rtol=0, atol=0)
        torch.testing.assert_close(default["prediction_error"], explicit["prediction_error"], rtol=0, atol=0)
        self.assertEqual(default["refinement_steps"].item(), explicit["refinement_steps"].item())

    def test_empty_memory_is_exact_no_op_when_memory_path_is_enabled(self):
        torch.manual_seed(85)
        model = NeuroSparseModel(small_config()).eval()
        ids = torch.tensor([[1, 4, 7, 2]], dtype=torch.long)
        with torch.inference_mode():
            enabled = model(ids, use_memory=True, use_refinement=False)
            bypassed = model(ids, use_memory=False, use_refinement=False)
        torch.testing.assert_close(enabled["logits"], bypassed["logits"], rtol=0, atol=0)

    def test_synthetic_prefilled_memory_changes_output_without_state_mutation(self):
        torch.manual_seed(86)
        model = NeuroSparseModel(small_config()).eval()
        _prime_synthetic_memory(model, seed=87)
        before = _state_digest(model)
        ids = torch.tensor([[1, 3, 5, 7]], dtype=torch.long)
        with torch.inference_mode():
            enabled = model(ids, use_memory=True, use_refinement=False)
            bypassed = model(ids, use_memory=False, use_refinement=False)
        delta = float((enabled["logits"] - bypassed["logits"]).abs().max().item())
        self.assertGreater(delta, 0.0)
        self.assertEqual(_state_digest(model), before)

    def test_refinement_bypass_returns_identity_path_and_zero_auxiliary_metrics(self):
        torch.manual_seed(88)
        model = NeuroSparseModel(small_config()).eval()
        ids = torch.tensor([[2, 4, 6, 8]], dtype=torch.long)
        before = _state_digest(model)
        with torch.inference_mode():
            refined = model(ids, use_memory=False, use_refinement=True)
            bypassed = model(ids, use_memory=False, use_refinement=False)
        self.assertEqual(float(bypassed["prediction_error"].item()), 0.0)
        self.assertEqual(float(bypassed["refinement_steps"].item()), 0.0)
        self.assertTrue(torch.isfinite(bypassed["logits"]).all())
        self.assertGreater(
            float((refined["logits"] - bypassed["logits"]).abs().max().item()),
            0.0,
        )
        self.assertEqual(_state_digest(model), before)

    def test_invalid_switch_types_and_disabled_memory_writes_fail_closed(self):
        model = NeuroSparseModel(small_config()).eval()
        ids = torch.tensor([[1, 2]], dtype=torch.long)
        with self.assertRaisesRegex(TypeError, "must be booleans"):
            model(ids, use_memory=1)
        with self.assertRaisesRegex(TypeError, "must be booleans"):
            model(ids, use_refinement=None)
        with self.assertRaisesRegex(ValueError, "requires use_memory"):
            model(ids, write_memory=True, use_memory=False)


class ArchitectureAblationHarnessTests(unittest.TestCase):
    def test_smoke_report_contains_four_variants_and_no_training_claims(self):
        report = run_architecture_ablation(
            config=small_config(),
            device="cpu",
            batch=1,
            sequence=4,
            warmup=0,
            iterations=3,
            seed=91,
            num_threads=1,
            max_parameters=100_000,
        )
        self.assertEqual(report["report_type"], "ultron_architecture_component_ablation")
        self.assertEqual(
            set(report["variants"]),
            {"full", "no_memory", "no_refinement", "neither"},
        )
        self.assertEqual(report["synthetic_memory_state"]["memory_write_calls"], 0)
        self.assertTrue(report["synthetic_memory_state"]["primed_directly_without_model_write_path"])
        self.assertTrue(report["integrity"]["model_parameters_and_buffers_unchanged"])
        self.assertFalse(report["training_performed"])
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertFalse(report["quality_evaluated"])
        self.assertTrue(report["empty_memory_control"]["is_exact_no_op"])
        for result in report["variants"].values():
            self.assertEqual(len(result["samples_seconds"]), 3)
            self.assertGreater(result["median_seconds"], 0.0)

    def test_parameter_cap_rejects_foundation_before_allocating_model(self):
        config = NeuroSparseConfig.foundation()
        with patch("ultron_core.architecture_ablation.NeuroSparseModel") as constructor:
            with self.assertRaisesRegex(ValueError, "exceeding the configured max_parameters cap"):
                run_architecture_ablation(
                    config=config,
                    max_parameters=1,
                    warmup=0,
                    iterations=3,
                )
            constructor.assert_not_called()

    def test_invalid_device_and_timing_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "device"):
            run_architecture_ablation(
                config=small_config(), device="tpu", warmup=0, iterations=3,
            )
        with self.assertRaisesRegex(ValueError, "num_threads"):
            run_architecture_ablation(
                config=small_config(), num_threads=True, warmup=0, iterations=3,
            )
        with self.assertRaisesRegex(ValueError, "iterations"):
            run_architecture_ablation(
                config=small_config(), warmup=0, iterations=2,
            )
        with self.assertRaisesRegex(ValueError, "max_sequence_length"):
            run_architecture_ablation(
                config=small_config(), sequence=33, warmup=0, iterations=3,
            )
        with self.assertRaisesRegex(ValueError, "max_parameters"):
            run_architecture_ablation(
                config=small_config(), max_parameters=0, warmup=0, iterations=3,
            )


if __name__ == "__main__":
    unittest.main()
