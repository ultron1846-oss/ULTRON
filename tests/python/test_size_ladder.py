"""The ladder's numbers have to be measured, and its arithmetic has to be checkable."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultron_core.size_ladder import (  # noqa: E402
    RUNGS,
    Rung,
    RungError,
    build_model,
    ceiling,
    measure_inference,
    measure_step,
    parameters,
    rung_from_preset,
    state_bytes,
)


class RungTests(unittest.TestCase):
    def test_rungs_are_ordered_by_size(self):
        sizes = [parameters(rung) for rung in RUNGS]
        self.assertEqual(sizes, sorted(sizes))
        self.assertGreater(sizes[-1], 10 * sizes[0])

    def test_a_shape_that_cannot_be_split_into_heads_is_refused(self):
        with self.assertRaises(RungError):
            Rung("bad", hidden_size=10, num_layers=1, num_heads=4).config(320, 48)

    def test_each_rung_builds_a_model_of_its_stated_size(self):
        model = build_model(RUNGS[0], vocab_size=320, context=16)
        self.assertEqual(sum(p.numel() for p in model.parameters()), parameters(RUNGS[0]))


class MeasurementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = build_model(RUNGS[0], vocab_size=64, context=16)

    def test_a_step_takes_positive_time_and_reports_a_float(self):
        seconds = measure_step(self.model, batch_size=2, context=16, steps=4)
        self.assertGreater(seconds, 0.0)

    def test_inference_is_positive_and_finite(self):
        rate = measure_inference(self.model, context=16, steps=4)
        self.assertGreater(rate, 0.0)

    def test_a_step_needs_enough_steps_to_warm_up(self):
        with self.assertRaises(RungError):
            measure_step(self.model, batch_size=2, context=16, steps=2)

    def test_state_bytes_counts_weights_gradients_and_optimiser(self):
        state = state_bytes(self.model)
        self.assertGreater(state["training_total"], state["weights"])
        self.assertEqual(state["training_total"], state["weights"] + 3 * state["gradients"])


class PresetTests(unittest.TestCase):
    def test_a_nested_preset_is_read_rather_than_handed_to_the_config(self):
        preset = Path(__file__).resolve().parents[2] / "config" / "sixty-million.json"
        rung = rung_from_preset(preset)
        self.assertEqual(rung.hidden_size, 768)
        self.assertEqual(parameters(rung, 1024, 512), 63_718_400)

    def test_a_file_that_is_not_a_preset_is_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nope.json"
            path.write_text('{"model": {"hidden_size": 8}}', encoding="utf-8")
            with self.assertRaises(RungError):
                rung_from_preset(path)


class CeilingTests(unittest.TestCase):
    ROWS = [
        {"name": "small", "parameters": 1000, "step_seconds": 0.1, "bytes_training_total": 10},
        {"name": "middle", "parameters": 2000, "step_seconds": 0.5, "bytes_training_total": 100},
        {"name": "large", "parameters": 3000, "step_seconds": 5.0, "bytes_training_total": 1000},
    ]

    def test_time_binds_when_memory_would_allow_more(self):
        limits = ceiling(self.ROWS, seconds=1.0, bytes_available=100_000)
        self.assertEqual(limits["memory_ceiling_parameters"], 3000)
        self.assertEqual(limits["time_ceiling_parameters"], 2000)
        self.assertEqual(limits["binding_limit"], "time")
        self.assertEqual(limits["unaffordable"], ["large"])

    def test_memory_binds_when_every_rung_is_fast_enough(self):
        limits = ceiling(self.ROWS, seconds=10.0, bytes_available=500)
        self.assertEqual(limits["memory_ceiling_parameters"], 2000)
        self.assertEqual(limits["binding_limit"], "memory")

    def test_a_budget_must_be_positive(self):
        with self.assertRaises(RungError):
            ceiling(self.ROWS, seconds=0, bytes_available=10)


if __name__ == "__main__":
    unittest.main()
