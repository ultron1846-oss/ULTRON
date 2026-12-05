"""Tests for the training loop: schedule, clipping, guard, checkpointing, learning."""

import tempfile
import unittest
from pathlib import Path

import torch

from ultron_core.data_pipeline import TokenWindows, pack_tokens
from ultron_core.lm import LMConfig, UltronLM
from ultron_core.pretrain import (
    TrainConfig,
    TrainError,
    TrainHistory,
    TrainRecord,
    Trainer,
    check_finite_model,
    loss_improvement,
    windows_from_tokens,
)


def make_windows(seed=0, tokens=512, context=8):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 32, (tokens,), generator=generator).tolist()
    return TokenWindows(pack_tokens(ids, context))


def make_model(seed=0):
    return UltronLM(
        LMConfig(vocab_size=32, hidden_size=32, num_layers=2, num_heads=4,
                 num_kv_heads=2, context=8),
        seed=seed,
    )


class ConfigTest(unittest.TestCase):
    def test_bad_values_are_rejected(self):
        for overrides in (
            dict(steps=0), dict(batch_size=0), dict(learning_rate=0.0),
            dict(warmup_steps=5, steps=4), dict(min_lr_ratio=1.0),
            dict(grad_clip=0.0), dict(log_every=0), dict(eval_batches=0),
            dict(spike_factor=1.0), dict(threads=-1), dict(muon_learning_rate=0.0),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(TrainError):
                    TrainConfig(**overrides)


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        self.trainer = Trainer(
            make_model(),
            TrainConfig(steps=100, warmup_steps=10, learning_rate=1e-2),
            make_windows(),
        )

    def test_warmup_rises_then_the_cosine_falls(self):
        start = self.trainer.learning_rates(0)[1]
        peak = self.trainer.learning_rates(10)[1]
        middle = self.trainer.learning_rates(55)[1]
        end = self.trainer.learning_rates(100)[1]
        self.assertLess(start, peak)
        self.assertLess(middle, peak)
        self.assertLessEqual(end, middle)
        self.assertAlmostEqual(peak, 1e-2, places=8)

    def test_floor_is_respected(self):
        trainer = Trainer(make_model(), TrainConfig(steps=50, warmup_steps=0,
                                                   learning_rate=1e-2, min_lr_ratio=0.2),
                          make_windows())
        self.assertAlmostEqual(trainer.learning_rates(50)[1], 2e-3, places=8)

    def test_both_optimisers_share_the_schedule(self):
        trainer = Trainer(make_model(), TrainConfig(steps=10, warmup_steps=2,
                                                    learning_rate=1e-3,
                                                    muon_learning_rate=1e-2),
                          make_windows())
        trainer._apply_schedule(6)
        muon_lr = trainer.muon.param_groups[0]["lr"]
        adamw_lr = trainer.adamw.param_groups[0]["lr"]
        self.assertAlmostEqual(muon_lr / adamw_lr, 10.0, places=6)


class TrainingTest(unittest.TestCase):
    def test_loss_falls_on_a_fixed_batch(self):
        windows = make_windows(seed=1, tokens=256, context=8)
        trainer = Trainer(make_model(), TrainConfig(steps=80, batch_size=4,
                                                    learning_rate=1e-2, warmup_steps=5,
                                                    log_every=10), windows)
        history = trainer.run()
        self.assertGreater(loss_improvement(history), 0.3)

    def test_training_is_deterministic_for_a_seed(self):
        config = TrainConfig(steps=8, batch_size=2, learning_rate=1e-3, warmup_steps=1,
                             log_every=1, seed=5)
        first = Trainer(make_model(seed=5), config, make_windows()).run()
        second = Trainer(make_model(seed=5), config, make_windows()).run()
        self.assertAlmostEqual(first.records[-1].loss, second.records[-1].loss, places=6)

    def test_history_records_steps_learning_rates_and_tokens(self):
        trainer = Trainer(make_model(), TrainConfig(steps=6, batch_size=2, log_every=2,
                                                    warmup_steps=0), make_windows())
        history = trainer.run()
        self.assertEqual([record.step for record in history.records], [2, 4, 6])
        self.assertTrue(all(record.tokens > 0 for record in history.records))
        self.assertTrue(all(record.grad_norm > 0 for record in history.records))
        self.assertGreater(history.summary()["tokens"], 0.0)

    def test_evaluation_uses_the_validation_windows(self):
        train = make_windows(seed=0)
        validation = make_windows(seed=99)
        trainer = Trainer(make_model(), TrainConfig(steps=4, batch_size=2, log_every=1,
                                                    eval_every=2, eval_batches=2,
                                                    warmup_steps=1),
                          train, validation)
        history = trainer.run()
        self.assertEqual([step for step, _ in history.evaluations], [2, 4])
        held_out = trainer.evaluate()
        on_train = Trainer(trainer.model, trainer.config, train).evaluate()
        self.assertNotAlmostEqual(held_out, on_train, places=6)

    def test_empty_training_windows_are_refused(self):
        with self.assertRaises(TrainError):
            Trainer(make_model(), TrainConfig(), TokenWindows(torch.zeros(0, 9, dtype=torch.long)))

    def test_clipping_engages_when_the_limit_is_tiny(self):
        trainer = Trainer(make_model(), TrainConfig(steps=3, batch_size=2, grad_clip=1e-4,
                                                    log_every=1, warmup_steps=0),
                          make_windows())
        trainer.run()
        self.assertGreater(trainer.clipper.clip_count, 0)

    def test_no_clipping_events_at_a_loose_limit(self):
        trainer = Trainer(make_model(), TrainConfig(steps=3, batch_size=2, grad_clip=1e6,
                                                    log_every=1, warmup_steps=0),
                          make_windows())
        trainer.run()
        self.assertEqual(trainer.clipper.clip_count, 0)


class GuardTest(unittest.TestCase):
    def test_skipped_steps_do_not_move_the_weights(self):
        trainer = Trainer(make_model(), TrainConfig(steps=2, batch_size=2, skip_spikes=True,
                                                    spike_factor=1.01, log_every=1),
                          make_windows())

        class AlwaysSpike:
            def observe(self, loss):
                return True

        trainer.guard = AlwaysSpike()
        before = [parameter.detach().clone() for parameter in trainer.model.parameters()]
        trainer.run()
        after = list(trainer.model.parameters())
        self.assertEqual(trainer.history.skipped_steps, 2)
        self.assertEqual(trainer.step_count, 2)
        for original, current in zip(before, after):
            self.assertTrue(torch.equal(original, current.detach()))


class CheckpointTest(unittest.TestCase):
    def test_round_trip_restores_weights_optimisers_and_step(self):
        windows = make_windows()
        trainer = Trainer(make_model(), TrainConfig(steps=4, batch_size=2, log_every=2,
                                                    warmup_steps=0), windows)
        trainer.run()
        with tempfile.TemporaryDirectory() as directory:
            path = trainer.save(Path(directory) / "checkpoint.pt")
            restored = Trainer.load(path, windows)
        self.assertEqual(restored.step_count, trainer.step_count)
        self.assertAlmostEqual(restored.evaluate(), trainer.evaluate(), places=6)
        self.assertEqual(len(restored.history.records), len(trainer.history.records))
        for left, right in zip(trainer.model.parameters(), restored.model.parameters()):
            self.assertTrue(torch.equal(left.detach(), right.detach()))
        self.assertEqual(len(restored.adamw.state_dict()["state"]),
                         len(trainer.adamw.state_dict()["state"]))

    def test_a_resumed_run_continues_the_schedule(self):
        windows = make_windows()
        trainer = Trainer(make_model(), TrainConfig(steps=10, batch_size=2, log_every=5,
                                                    warmup_steps=2), windows)
        trainer.run()
        with tempfile.TemporaryDirectory() as directory:
            path = trainer.save(Path(directory) / "checkpoint.pt")
            restored = Trainer.load(path, windows)
        resumed = restored.run()
        self.assertEqual(resumed.records[-1].step, 10)
        self.assertLess(resumed.records[-1].learning_rate, 3e-3)

    def test_bad_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"format": 42}, path)
            with self.assertRaises(TrainError):
                Trainer.load(path, make_windows())


class HelperTest(unittest.TestCase):
    def test_non_finite_parameters_are_caught(self):
        model = make_model()
        check_finite_model(model)
        with torch.no_grad():
            model.embed.weight[0, 0] = float("nan")
        with self.assertRaises(TrainError):
            check_finite_model(model)

    def test_improvement_is_a_fraction(self):
        history = TrainHistory()
        history.add(TrainRecord(step=1, loss=4.0, learning_rate=1e-3, grad_norm=1.0,
                                tokens=10, elapsed=1.0))
        history.add(TrainRecord(step=2, loss=3.0, learning_rate=1e-3, grad_norm=1.0,
                                tokens=10, elapsed=1.0))
        self.assertAlmostEqual(loss_improvement(history), 0.25)
        self.assertGreaterEqual(history.tokens_per_second, 0.0)
        with self.assertRaises(TrainError):
            loss_improvement(TrainHistory())

    def test_windows_from_tokens_reports_pipeline_errors(self):
        self.assertEqual(len(windows_from_tokens(list(range(100)), 8)), 11)
        with self.assertRaises(TrainError):
            windows_from_tokens([1, 2], 8)

    def test_parameter_report_counts_tensors(self):
        trainer = Trainer(make_model(), TrainConfig(), make_windows())
        report = trainer.parameter_report()
        self.assertGreater(report["muon_tensors"], 0)
        self.assertGreater(report["adamw_tensors"], 0)
        self.assertEqual(report["muon_tensors"] + report["adamw_tensors"],
                         float(len(list(make_model().parameters()))))


if __name__ == "__main__":
    unittest.main()
