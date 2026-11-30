"""Exact synthetic interrupted-vs-uninterrupted training recovery tests.

These tests update only a one-parameter test module. They never instantiate
NeuroSparseModel or ULTRON foundation weights. The optimizer steps are confined
to the isolated synthetic fixture.
"""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Dataset

from ultron_core.checkpoint import load_checkpoint, save_checkpoint
from ultron_core.config import NeuroSparseConfig
from ultron_core.resumable_sampler import ResumableRandomSampler
from ultron_core.resource_monitor import RuntimeMemoryMonitor
from ultron_core.training import (
    TrainingSettings,
    run_training_steps,
    seed_training_rng,
)

_DATASET_SHA256 = "a" * 64
_SEED = 1846


def _checkpoint_config() -> NeuroSparseConfig:
    # Metadata-only config for the checkpoint format. The synthetic test model
    # intentionally has no ULTRON model config and contains exactly one scalar.
    return NeuroSparseConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=1,
        num_experts=4,
        top_k=2,
        expert_multiplier=2,
        max_refinements=1,
        fast_memory_slots=4,
        num_attention_heads=4,
        max_sequence_length=8,
        dropout=0.0,
    )


class _SyntheticRecoveryModel(torch.nn.Module):
    """One-scalar CPU-only test model with deterministic seeded stochasticity."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.reset_count = 0

    def reset_memory(self):
        self.reset_count += 1

    def forward(self, input_ids, write_memory=False, attention_mask=None):
        values = input_ids.to(dtype=torch.float32)
        # Consume both global RNG streams so checkpoint restore is exercised.
        jitter = torch.rand((), device=values.device) + random.random()
        signal = self.weight * (values * 0.03 + jitter * 0.01)
        logits = torch.stack(
            (
                signal * 0.0,
                signal * 0.2,
                signal * 0.7,
                signal * 1.1,
            ),
            dim=-1,
        )
        auxiliary = logits.sum() * 0.0
        return {
            "logits": logits,
            "load_balance_loss": auxiliary,
            "prediction_error": auxiliary,
        }


class _SyntheticDataset(Dataset):
    split_name = "train"
    dataset_manifest_sha256 = _DATASET_SHA256

    def __len__(self):
        return 4

    def __getitem__(self, index):
        # Different records are distinguishable, but all remain tiny fixtures.
        return {"input_ids": torch.tensor([1, 2 + (index % 2), 3], dtype=torch.long)}


def _make_loader():
    dataset = _SyntheticDataset()
    sampler = ResumableRandomSampler(
        dataset,
        seed=_SEED,
        dataset_manifest_sha256=_DATASET_SHA256,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=0,
        drop_last=False,
        # Keep DataLoader iterator seeding separate from the Python/Torch RNG
        # streams checkpointed by the controller; this fixture uses no workers.
        generator=torch.Generator(device="cpu").manual_seed(90210),
    )
    loader.split_name = "train"
    loader.dataset_manifest_sha256 = _DATASET_SHA256
    return loader, sampler


def _preflight_report():
    return {
        "status": "PREFLIGHT_ONLY",
        "validated": True,
        "training_authorized": False,
        "optimizer_steps": 0,
        "remote_execution_enabled": False,
        "parameter_count": 1,
        "trainable_parameter_count": 1,
        "total_parameter_count": 1,
        "batch_size": 1,
        "split_counts": {"train": 4, "validation": 1, "test": 1},
        "sequence_length": 3,
        "gradient_accumulation_steps": 1,
        "memory_budget_bytes": 8 * 1024**3,
        "budget_covers_persistent_state": True,
        "dataset_manifest_sha256": _DATASET_SHA256,
    }


def _settings(max_steps):
    return TrainingSettings(
        max_steps=max_steps,
        gradient_accumulation_steps=1,
        gradient_clip_norm=1.0,
        max_seconds=60,
        seed=_SEED,
        deterministic=True,
        precision="fp32",
    )


def _run(model, optimizer, scheduler, loader, sampler, *, max_steps,
         checkpoint_callback=None, resume_metadata=None):
    # The production controller intentionally requires >=60M trainable
    # parameters. Lowering the floor only inside this test allows the exact same
    # controller path to be exercised with this isolated one-parameter fixture.
    with patch("ultron_core.training.MIN_FOUNDATION_TRAINABLE_PARAMETERS", 1):
        return run_training_steps(
            model,
            loader,
            optimizer,
            _preflight_report(),
            settings=_settings(max_steps),
            training_authorized=True,
            scheduler=scheduler,
            checkpoint_callback=checkpoint_callback,
            resume_metadata=resume_metadata,
            sampler=sampler,
        )


def _assert_nested_equal(test_case, left, right, path="root"):
    if isinstance(left, torch.Tensor):
        test_case.assertIsInstance(right, torch.Tensor, path)
        test_case.assertTrue(torch.equal(left, right), path)
    elif isinstance(left, dict):
        test_case.assertIsInstance(right, dict, path)
        test_case.assertEqual(set(left), set(right), path)
        for key in left:
            _assert_nested_equal(test_case, left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (tuple, list)):
        test_case.assertIsInstance(right, type(left), path)
        test_case.assertEqual(len(left), len(right), path)
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            _assert_nested_equal(test_case, left_item, right_item, f"{path}[{index}]")
    else:
        test_case.assertEqual(left, right, path)


class SyntheticTrainingRecoveryEquivalenceTests(unittest.TestCase):
    def tearDown(self):
        seed_training_rng(0, deterministic=False)

    @staticmethod
    def _new_training_stack():
        model = _SyntheticRecoveryModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.02)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=1, gamma=0.8
        )
        loader, sampler = _make_loader()
        return model, optimizer, scheduler, loader, sampler

    def test_interrupted_resume_matches_uninterrupted_cpu_run_exactly(self):
        # Baseline: four optimizer steps without interruption.
        baseline_model, baseline_optimizer, baseline_scheduler, baseline_loader, baseline_sampler = (
            self._new_training_stack()
        )
        baseline_result = _run(
            baseline_model,
            baseline_optimizer,
            baseline_scheduler,
            baseline_loader,
            baseline_sampler,
            max_steps=4,
        )
        baseline_rng = (random.random(), torch.rand(4))

        # Interrupted run: checkpoint after exactly two committed optimizer steps.
        split_model, split_optimizer, split_scheduler, split_loader, split_sampler = (
            self._new_training_stack()
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "synthetic-resume.pt"

            def save_at_boundary(step, metrics):
                if step == 2:
                    save_checkpoint(
                        checkpoint_path,
                        split_model,
                        _checkpoint_config(),
                        optimizer=split_optimizer,
                        scheduler=split_scheduler,
                        step=step,
                        data_state=metrics["data_state"],
                        dataset_manifest_sha256=_DATASET_SHA256,
                        training_settings=metrics["training_settings"],
                    )

            interrupted_result = _run(
                split_model,
                split_optimizer,
                split_scheduler,
                split_loader,
                split_sampler,
                max_steps=2,
                checkpoint_callback=save_at_boundary,
            )
            self.assertEqual(interrupted_result["global_step"], 2)
            self.assertTrue(checkpoint_path.is_file())
            self.assertTrue(Path(str(checkpoint_path) + ".sha256").is_file())
            self.assertTrue(Path(str(checkpoint_path) + ".metadata.json").is_file())

            # Recreate every runtime object, then restore model, optimizer,
            # scheduler, RNG and the exact train-sampler cursor from the bundle.
            resumed_model, resumed_optimizer, resumed_scheduler, resumed_loader, resumed_sampler = (
                self._new_training_stack()
            )
            metadata = load_checkpoint(
                checkpoint_path,
                resumed_model,
                optimizer=resumed_optimizer,
                scheduler=resumed_scheduler,
                restore_rng=True,
                expected_dataset_manifest_sha256=_DATASET_SHA256,
            )
            self.assertTrue(metadata["rng_restored"])
            self.assertTrue(metadata["optimizer_restored"])
            self.assertTrue(metadata["scheduler_restored"])
            self.assertTrue(metadata["dataset_hash_verified"])
            self.assertEqual(metadata["data_state"]["next_batch_index"], 2)
            self.assertEqual(metadata["data_state"]["sampler_state"]["next_index"], 2)

            resumed_result = _run(
                resumed_model,
                resumed_optimizer,
                resumed_scheduler,
                resumed_loader,
                resumed_sampler,
                max_steps=2,
                resume_metadata=metadata,
            )
            resumed_rng = (random.random(), torch.rand(4))

        self.assertEqual(baseline_result["global_step"], 4)
        self.assertEqual(resumed_result["global_step"], 4)
        self.assertEqual(
            {key: value for key, value in baseline_result["data_state"].items() if key != "training_settings"},
            {key: value for key, value in resumed_result["data_state"].items() if key != "training_settings"},
        )
        _assert_nested_equal(self, baseline_model.state_dict(), resumed_model.state_dict())
        _assert_nested_equal(
            self, baseline_optimizer.state_dict(), resumed_optimizer.state_dict()
        )
        _assert_nested_equal(
            self, baseline_scheduler.state_dict(), resumed_scheduler.state_dict()
        )
        self.assertEqual(baseline_rng[0], resumed_rng[0])
        self.assertTrue(torch.equal(baseline_rng[1], resumed_rng[1]))

    def test_equal_token_count_gradient_accumulation_matches_combined_batch(self):
        torch.manual_seed(8128)
        full_batch_model = torch.nn.Linear(3, 4)
        accumulated_model = torch.nn.Linear(3, 4)
        accumulated_model.load_state_dict(full_batch_model.state_dict())

        features = torch.tensor(
            [[1.0, 0.0, 2.0], [0.0, 1.0, 1.0],
             [2.0, 1.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        )
        targets = torch.tensor([1, 2, 3, 0], dtype=torch.long)

        torch.nn.functional.cross_entropy(
            full_batch_model(features), targets, reduction="mean"
        ).backward()

        # Two equal-sized microbatches: averaging their means is equivalent to
        # the combined-batch mean. Unequal valid-token counts are documented as
        # a different weighting contract and are not asserted equivalent.
        for start in (0, 2):
            loss = torch.nn.functional.cross_entropy(
                accumulated_model(features[start:start + 2]),
                targets[start:start + 2],
                reduction="mean",
            )
            (loss / 2).backward()

        for full_parameter, accumulated_parameter in zip(
            full_batch_model.parameters(), accumulated_model.parameters()
        ):
            torch.testing.assert_close(
                full_parameter.grad,
                accumulated_parameter.grad,
                rtol=1e-6,
                atol=1e-7,
            )

    def test_invalid_authorization_values_are_rejected_before_batch_access(self):
        class _MustNotIterate:
            def __iter__(self):
                raise AssertionError("unauthorized call consumed the batch source")

        for authorization in (False, None, 0, 1, "true", object()):
            with self.subTest(authorization=repr(authorization)):
                with self.assertRaises(PermissionError):
                    run_training_steps(
                        None,
                        _MustNotIterate(),
                        None,
                        None,
                        settings=None,
                        training_authorized=authorization,
                    )


    def test_monitor_failure_and_synthetic_oom_fail_closed_without_optimizer_step(self):
        for failure_kind in ("monitor", "oom"):
            with self.subTest(failure_kind=failure_kind):
                model = _SyntheticRecoveryModel().eval()
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
                loader, sampler = _make_loader()
                steps = {"count": 0}
                original_step = optimizer.step

                def counted_step(*args, **kwargs):
                    steps["count"] += 1
                    return original_step(*args, **kwargs)

                optimizer.step = counted_step
                monitor = None
                if failure_kind == "monitor":
                    def fail_sample(device):
                        raise RuntimeError("synthetic monitor unavailable")
                    monitor = RuntimeMemoryMonitor(
                        _preflight_report()["memory_budget_bytes"],
                        usage_provider=fail_sample,
                    )
                else:
                    class _SyntheticOOMModel(_SyntheticRecoveryModel):
                        def forward(self, input_ids, write_memory=False, attention_mask=None):
                            raise torch.cuda.OutOfMemoryError("synthetic OOM fixture")
                    model = _SyntheticOOMModel().eval()
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
                    original_step = optimizer.step
                    optimizer.step = counted_step

                before_parameter = model.weight.detach().clone()
                with patch("ultron_core.training.MIN_FOUNDATION_TRAINABLE_PARAMETERS", 1):
                    if failure_kind == "monitor":
                        with self.assertRaisesRegex(RuntimeError, "synthetic monitor unavailable"):
                            run_training_steps(
                                model, loader, optimizer, _preflight_report(),
                                settings=_settings(1), training_authorized=True,
                                sampler=sampler, memory_monitor=monitor,
                            )
                    else:
                        with self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "synthetic OOM"):
                            run_training_steps(
                                model, loader, optimizer, _preflight_report(),
                                settings=_settings(1), training_authorized=True,
                                sampler=sampler,
                            )

                self.assertEqual(steps["count"], 0)
                self.assertTrue(torch.equal(model.weight.detach(), before_parameter))
                self.assertFalse(model.training)
                self.assertIsNone(model.weight.grad)




if __name__ == "__main__":
    unittest.main()
