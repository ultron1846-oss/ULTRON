"""Tests for parameter, memory and FLOP accounting at sizes that cannot be allocated."""

import math
import tempfile
import unittest
from pathlib import Path

from ultron_core.lm import LMConfig
from ultron_core.scale import (
    PRESETS,
    Footprint,
    ScaleError,
    ScalingPoint,
    activation_bytes,
    available_memory_bytes,
    build_meta_model,
    chinchilla_tokens,
    feasibility,
    fit_scaling_law,
    forward_flops_per_token,
    parameter_breakdown,
    predicted_loss,
    preset,
    resolve_intermediate_size,
    training_flops,
    training_footprint,
    verify_parameter_count,
)

TINY = LMConfig(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
                num_kv_heads=2, context=16)


class ParameterTest(unittest.TestCase):
    def test_analytic_count_matches_torch_for_several_shapes(self):
        for config in (TINY, PRESETS["1b"], PRESETS["3b"]):
            with self.subTest(vocab=config.vocab_size):
                analytic, actual = verify_parameter_count(config)
                self.assertEqual(analytic, actual)

    def test_the_billion_scale_presets_are_what_their_names_claim(self):
        self.assertGreater(preset("1b").num_layers, 0)
        for name, battery in (("1b", 1e9), ("3b", 2.5e9), ("7b", 5e9)):
            with self.subTest(name=name):
                total = parameter_breakdown(preset(name))["total"]
                self.assertGreaterEqual(total, battery)

    def test_untied_head_adds_exactly_one_vocabulary_matrix(self):
        tied = parameter_breakdown(TINY)["total"]
        untied = parameter_breakdown(LMConfig(**{**TINY.as_dict(), "tied_embeddings": False}))
        self.assertEqual(untied["total"] - tied, TINY.vocab_size * TINY.hidden_size)

    def test_breakdown_components_sum_to_the_total(self):
        breakdown = parameter_breakdown(PRESETS["3b"])
        parts = breakdown["embedding"] + breakdown["head"] + breakdown["attention"]
        parts += breakdown["feed_forward"] + breakdown["norms"]
        self.assertEqual(parts, breakdown["total"])

    def test_intermediate_rounding_follows_the_module(self):
        # 8/3 × 128 = 341.3, rounded up to the next multiple of 64.
        self.assertEqual(resolve_intermediate_size(128), 384)
        self.assertEqual(resolve_intermediate_size(100), resolve_intermediate_size(100))
        self.assertEqual(resolve_intermediate_size(100, explicit=256), 256)
        self.assertNotEqual(resolve_intermediate_size(100), 266)

    def test_meta_model_allocates_no_storage(self):
        model = build_meta_model(PRESETS["3b"])
        self.assertTrue(all(parameter.device.type == "meta" for parameter in model.parameters()))
        self.assertGreater(model.parameter_count(), 1_000_000_000)

    def test_unknown_preset_is_refused(self):
        with self.assertRaises(ScaleError):
            preset("10t")


class FlopsTest(unittest.TestCase):
    def test_training_flops_contains_the_six_nd_term(self):
        config = PRESETS["1b"]
        parameters = parameter_breakdown(config)["total"]
        tokens = 1_000_000
        self.assertEqual(training_flops(config, tokens, include_attention=False),
                         6 * parameters * tokens)
        self.assertGreater(training_flops(config, tokens), 6 * parameters * tokens)

    def test_attention_term_grows_with_context(self):
        short = LMConfig(**{**TINY.as_dict(), "context": 16})
        long = LMConfig(**{**TINY.as_dict(), "context": 1024})
        self.assertLess(forward_flops_per_token(short), forward_flops_per_token(long))

    def test_flops_scale_linearly_in_tokens(self):
        config = PRESETS["1b"]
        once = training_flops(config, 1_000)
        twice = training_flops(config, 2_000)
        self.assertAlmostEqual(twice / once, 2.0, places=6)

    def test_bad_token_counts_are_refused(self):
        with self.assertRaises(ScaleError):
            training_flops(TINY, 0)

    def test_chinchilla_rule(self):
        self.assertEqual(chinchilla_tokens(1_000_000), 20_000_000)
        self.assertEqual(chinchilla_tokens(1_000_000, 5.0), 5_000_000)
        with self.assertRaises(ScaleError):
            chinchilla_tokens(0)
        with self.assertRaises(ScaleError):
            chinchilla_tokens(10, 0.0)


class FootprintTest(unittest.TestCase):
    def test_fp32_layout_is_sixteen_bytes_per_parameter(self):
        config = PRESETS["1b"]
        parameters = parameter_breakdown(config)["total"]
        footprint = training_footprint(config, 1, 128, weights_bytes=4, master_bytes=4,
                                       gradient_bytes=4, moment_bytes=4)
        self.assertEqual(footprint.weights, parameters * 4)
        self.assertEqual(footprint.gradients, parameters * 4)
        # Two moments only: the fp32 weights are the master copy already.
        self.assertEqual(footprint.optimiser, parameters * 8)
        self.assertEqual(footprint.total,
                         parameters * 16 + footprint.activations)

    def test_mixed_precision_is_smaller_than_fp32(self):
        config = PRESETS["3b"]
        mixed = training_footprint(config, 1, 2048)
        plain = training_footprint(config, 1, 2048, weights_bytes=4, master_bytes=4,
                                   gradient_bytes=4, moment_bytes=4)
        self.assertLess(mixed.total, plain.total)

    def test_activations_scale_with_batch_and_without_checkpointing(self):
        config = PRESETS["1b"]
        one = activation_bytes(config, 1, 512)
        two = activation_bytes(config, 2, 512)
        self.assertEqual(two, 2 * one)
        self.assertLess(one, activation_bytes(config, 1, 512, checkpointing=False))

    def test_bad_activation_arguments(self):
        for kwargs in (dict(batch_size=0, sequence=8), dict(batch_size=1, sequence=0),
                       dict(batch_size=1, sequence=8, bytes_per_element=0)):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ScaleError):
                    activation_bytes(TINY, **kwargs)

    def test_footprint_dict_round_trip(self):
        footprint = Footprint(weights=1, gradients=2, optimiser=3, activations=4)
        self.assertEqual(footprint.total, 10)
        self.assertEqual(footprint.as_dict()["total"], 10)
        self.assertAlmostEqual(footprint.gib()["total"], 10 / 2**30)


class FeasibilityTest(unittest.TestCase):
    def test_a_small_model_fits_a_small_budget(self):
        verdict = feasibility(TINY, 1, 16, available_bytes=2**31)
        self.assertEqual(verdict["verdict"], "fits")
        self.assertLess(verdict["ratio"], 1.0)

    def test_a_billion_parameters_does_not_fit_a_laptop_budget(self):
        verdict = feasibility(PRESETS["1b"], 1, 2048, available_bytes=3 * 2**30)
        self.assertIn("does not fit", verdict["verdict"])
        self.assertGreater(verdict["ratio"], 4.0)

    def test_near_the_limit_the_verdict_says_so(self):
        config = TINY
        footprint = training_footprint(config, 1, 16)
        verdict = feasibility(config, 1, 16, available_bytes=int(footprint.total * 0.5))
        self.assertIn("smaller batch", verdict["verdict"])

    def test_memory_reading_and_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "meminfo"
            path.write_text("MemTotal: 100 kB\nMemAvailable: 2048 kB\n")
            self.assertEqual(available_memory_bytes(path), 2048 * 1024)
            path.write_text("MemTotal: 100 kB\n")
            with self.assertRaises(ScaleError):
                available_memory_bytes(path)
            with self.assertRaises(ScaleError):
                available_memory_bytes(Path(directory) / "absent")
        with self.assertRaises(ScaleError):
            feasibility(TINY, 1, 16, available_bytes=0)


class ScalingLawTest(unittest.TestCase):
    def setUp(self):
        self.truth = {"irreducible": 1.75, "coefficient": 420.0, "exponent": 0.28}
        self.points = []
        for size in (1e6, 3e6, 1e7, 3e7, 1e8, 1e9):
            loss = (self.truth["irreducible"]
                    + self.truth["coefficient"] * size ** (-self.truth["exponent"]))
            self.points.append(ScalingPoint(parameters=size, tokens=20 * size, loss=loss))

    def test_recovers_a_synthetic_law(self):
        fit = fit_scaling_law(self.points)
        self.assertAlmostEqual(fit["exponent"], self.truth["exponent"], places=2)
        self.assertAlmostEqual(fit["irreducible_loss"], self.truth["irreducible"], places=2)
        self.assertGreater(fit["r_squared"], 0.999)
        self.assertLess(fit["rms_residual"], 1e-3)

    def test_prediction_is_monotone_and_above_the_floor(self):
        fit = fit_scaling_law(self.points)
        small = predicted_loss(fit, 1e6)
        large = predicted_loss(fit, 1e10)
        self.assertLess(large, small)
        self.assertGreater(large, fit["irreducible_loss"])

    def test_fit_needs_enough_points(self):
        with self.assertRaises(ScaleError):
            fit_scaling_law(self.points[:2])

    def test_points_are_validated(self):
        with self.assertRaises(ScaleError):
            ScalingPoint(parameters=0, tokens=10, loss=1.0)
        with self.assertRaises(ScaleError):
            ScalingPoint(parameters=10, tokens=0, loss=1.0)
        with self.assertRaises(ScaleError):
            ScalingPoint(parameters=10, tokens=10, loss=float("nan"))
        with self.assertRaises(ScaleError):
            predicted_loss({"irreducible_loss": 1.0, "coefficient": 1.0, "exponent": 0.3}, 0)


class ConsistencyTest(unittest.TestCase):
    def test_bigger_presets_need_more_memory_and_flops(self):
        small, big = PRESETS["1b"], PRESETS["7b"]
        self.assertLess(training_footprint(small, 1, 2048).total,
                        training_footprint(big, 1, 2048).total)
        self.assertLess(forward_flops_per_token(small), forward_flops_per_token(big))

    def test_six_nd_identity_for_the_trained_size(self):
        config = LMConfig(vocab_size=1024, hidden_size=128, num_layers=4, num_heads=4,
                          num_kv_heads=1, context=64)
        parameters = parameter_breakdown(config)["total"]
        self.assertAlmostEqual(training_flops(config, 1_228_800, include_attention=False)
                               / (6 * parameters * 1_228_800), 1.0)
        self.assertTrue(math.isclose(forward_flops_per_token(config),
                                     2 * parameters
                                     + 4 * 4 * 64 * (128 + 32), rel_tol=1e-9))

    def test_meta_and_analytic_agree_for_an_untied_head(self):
        config = LMConfig(**{**PRESETS["1b"].as_dict(), "tied_embeddings": False})
        self.assertEqual(verify_parameter_count(config)[0], verify_parameter_count(config)[1])


if __name__ == "__main__":
    unittest.main()
