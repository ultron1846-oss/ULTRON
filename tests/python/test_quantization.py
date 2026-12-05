"""Tests for weight-only quantisation: bytes saved, error paid."""

import unittest

import torch
from torch import nn

from ultron_core.quantization import (
    QuantizationError,
    QuantizedLinear,
    QuantizedTensor,
    clip_outliers,
    compression_factor,
    dequantize,
    kv_cache_quantization_bytes,
    quantization_error,
    quantize,
    quantized_bits_per_weight,
    symmetric_scale,
)


class ArgumentTest(unittest.TestCase):
    def test_unsupported_bit_widths(self):
        weight = torch.randn(4, 8)
        for bits in (0, 1, 7, 12, 16):
            with self.subTest(bits=bits):
                with self.assertRaises(QuantizationError):
                    quantize(weight, bits)
                with self.assertRaises(QuantizationError):
                    quantized_bits_per_weight(bits)

    def test_empty_tensor_is_refused(self):
        with self.assertRaises(QuantizationError):
            quantize(torch.zeros(0, 4))

    def test_group_size_must_divide_the_last_dimension(self):
        with self.assertRaises(QuantizationError):
            quantize(torch.randn(4, 10), 4, group_size=3)
        with self.assertRaises(QuantizationError):
            quantize(torch.randn(4, 8), 4, group_size=0)

    def test_symmetric_scale_is_max_over_qmax(self):
        weight = torch.tensor([[1.0, -4.0], [2.0, 0.5]])
        scale = symmetric_scale(weight, dim=-1)
        self.assertTrue(torch.allclose(scale.flatten(), torch.tensor([4.0, 2.0])))
        with self.assertRaises(QuantizationError):
            symmetric_scale(torch.zeros(0, 2), dim=-1)


class ErrorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.weight = torch.randn(64, 128)

    def test_int8_error_is_under_two_percent(self):
        report = quantization_error(self.weight, quantize(self.weight, 8))
        self.assertLess(report.relative_frobenius, 0.02)
        self.assertGreater(report.signal_to_noise_db, 30)

    def test_error_is_bounded_by_half_a_scale(self):
        packed = quantize(self.weight, 8)
        residual = (self.weight - dequantize(packed)).abs()
        bound = packed.scales / 2 + 1e-6
        self.assertTrue(bool((residual <= bound).all()))

    def test_smaller_groups_are_more_accurate(self):
        errors = [
            quantization_error(self.weight, quantize(self.weight, 4, group_size=group)).relative_frobenius
            for group in (32, 128)
        ]
        per_tensor = quantization_error(
            self.weight, quantize(self.weight, 4, per_channel=False)
        ).relative_frobenius
        self.assertLess(errors[0], errors[1])
        self.assertLess(errors[1], per_tensor)

    def test_per_channel_beats_per_tensor(self):
        channel = quantization_error(self.weight, quantize(self.weight, 4)).relative_frobenius
        single = quantization_error(
            self.weight, quantize(self.weight, 4, per_channel=False)
        ).relative_frobenius
        # One scale for the whole tensor stretches to the loudest channel; 128
        # scales are individually tighter, which is worth ~30% error here.
        self.assertLess(channel, single * 0.85)

    def test_lower_bits_cost_more_error(self):
        eight = quantization_error(self.weight, quantize(self.weight, 8)).relative_frobenius
        four = quantization_error(self.weight, quantize(self.weight, 4)).relative_frobenius
        two = quantization_error(self.weight, quantize(self.weight, 2)).relative_frobenius
        self.assertLess(eight, four)
        self.assertLess(four, two)

    def test_error_report_fields(self):
        report = quantization_error(self.weight, quantize(self.weight, 8))
        payload = report.as_dict()
        self.assertEqual(set(payload), {"max_abs", "mean_abs", "relative_frobenius",
                                        "signal_to_noise_db", "bits"})
        self.assertGreater(report.max_abs, report.mean_abs)


class ShapeTest(unittest.TestCase):
    def test_three_dimensional_tensors_roundtrip(self):
        weight = torch.randn(2, 4, 64)
        packed = quantize(weight, 4, group_size=32)
        self.assertEqual(packed.original_shape, (2, 4, 64))
        self.assertEqual(tuple(dequantize(packed).shape), (2, 4, 64))

    def test_original_shape_can_be_supplied(self):
        packed = QuantizedTensor(
            codes=torch.zeros(2, 8, dtype=torch.int8), scales=torch.ones(2, 1), bits=8,
            shape=(2, 8),
        )
        self.assertEqual(packed.original_shape, (2, 8))
        self.assertTrue(torch.equal(packed.dequantize(), torch.zeros(2, 8)))

    def test_dequantize_matches_manual_multiplication(self):
        weight = torch.randn(4, 8)
        packed = quantize(weight, 8)
        manual = packed.codes.float() * packed.scales
        self.assertTrue(torch.equal(dequantize(packed), manual))

    def test_quantisation_is_deterministic(self):
        weight = torch.randn(8, 16)
        first = quantize(weight, 4, group_size=8)
        second = quantize(weight, 4, group_size=8)
        self.assertTrue(torch.equal(first.codes, second.codes))
        self.assertTrue(torch.equal(first.scales, second.scales))


class SizeTest(unittest.TestCase):
    def test_int8_halves_the_weights(self):
        weight = torch.randn(64, 128)
        packed = quantize(weight, 8)
        code_bytes = weight.numel()
        scale_bytes = weight.shape[0] * 4  # one fp32 scale per row
        self.assertEqual(packed.nbytes(), code_bytes + scale_bytes)

    def test_four_bit_with_groups_of_128_is_about_4_25_bits(self):
        self.assertAlmostEqual(quantized_bits_per_weight(4, 128), 4.25)
        self.assertAlmostEqual(quantized_bits_per_weight(4), 4.0)
        self.assertAlmostEqual(compression_factor(4, 128), 16 / 4.25, places=6)
        self.assertGreater(compression_factor(4, 128), 3.7)
        with self.assertRaises(QuantizationError):
            compression_factor(4, 0)
        with self.assertRaises(QuantizationError):
            compression_factor(4, 128, reference_bits=0)

    def test_kv_cache_quantisation_halves_and_quarters(self):
        full = 2 * 2 * 8 * 128 * 1024 * 2
        eight = kv_cache_quantization_bytes(2, 8, 128, 1024, bits=8)
        four = kv_cache_quantization_bytes(2, 8, 128, 1024, bits=4)
        self.assertAlmostEqual(eight / full, 0.5, delta=0.01)
        self.assertAlmostEqual(four / full, 0.25, delta=0.01)
        with self.assertRaises(QuantizationError):
            kv_cache_quantization_bytes(0, 8, 128, 1024)


class OutlierTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.weight = torch.randn(32, 128)
        self.weight[0, 0] = 100.0

    def test_robust_clipping_actually_clips(self):
        clipped = clip_outliers(self.weight, z=4.0)
        self.assertLess(float(clipped[0].abs().max()), 10.0)
        with self.assertRaises(QuantizationError):
            clip_outliers(self.weight, z=0.0)

    def test_clipping_lowers_the_error_for_the_rest_of_the_channel(self):
        def error_ignoring_outlier(weight):
            residual = (weight - dequantize(quantize(weight, 4, group_size=128))).abs()[0]
            residual[0] = 0
            return float(residual.mean())

        raw = error_ignoring_outlier(self.weight)
        clipped = error_ignoring_outlier(clip_outliers(self.weight, z=4.0))
        self.assertLess(clipped, raw / 3)

    def test_clipping_leaves_a_clean_channel_alone(self):
        clean = torch.randn(8, 64)
        clipped = clip_outliers(clean, z=6.0)
        self.assertLess(float((clean - clipped).abs().max()), 3.0)


class LayerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.layer = QuantizedLinear(128, 64, bits=8)
        self.input = torch.randn(8, 128)

    def test_forward_uses_the_dequantised_weight(self):
        expected = nn.functional.linear(self.input, self.layer.dequantized_weight())
        self.assertTrue(torch.allclose(self.layer(self.input), expected, atol=1e-6))

    def test_output_stays_close_to_the_float_layer(self):
        reference = nn.functional.linear(self.input, self.layer.weight.detach())
        relative = float((self.layer(self.input) - reference).norm() / reference.norm())
        self.assertLess(relative, 0.05)

    def test_packed_weights_are_smaller_than_bf16(self):
        self.assertLess(self.layer.nbytes(), self.layer.reference_nbytes())
        self.assertLess(self.layer.nbytes(), self.layer.reference_nbytes() * 0.6)

    def test_grouped_layer_roundtrip(self):
        layer = QuantizedLinear(128, 32, bits=4, group_size=64)
        weight = layer.dequantized_weight()
        self.assertEqual(tuple(weight.shape), (32, 128))
        self.assertEqual(tuple(layer(torch.randn(2, 128)).shape), (2, 32))
        self.assertLess(layer.nbytes(), layer.reference_nbytes() / 2)

    def test_requantise_after_changing_the_weight(self):
        layer = QuantizedLinear(32, 16, bits=8)
        before = layer.dequantized_weight().clone()
        layer.quantize_(torch.zeros(16, 32))
        self.assertTrue(torch.allclose(layer.dequantized_weight(), torch.zeros(16, 32)))
        self.assertFalse(torch.allclose(before, layer.dequantized_weight()))

    def test_invalid_sizes(self):
        with self.assertRaises(QuantizationError):
            QuantizedLinear(0, 4)
        with self.assertRaises(QuantizationError):
            QuantizedLinear(4, -1)


if __name__ == "__main__":
    unittest.main()
