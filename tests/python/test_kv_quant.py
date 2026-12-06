"""An int8 KV cache has to be smaller, and has to stay a cache.

Two ways this could go wrong and both are tested here: a cache that stores fewer bits but
returns the wrong values (attention silently degrades), and a cache whose "memory saving" is
bookkeeping - the int8 buffer plus full-precision scales that add up to what it replaced.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultron_core.attention import KVCache  # noqa: E402
from ultron_core.kv_quant import QuantizedKVCache, QuantizedKVCacheError, quantize  # noqa: E402


class QuantizeTests(unittest.TestCase):
    def test_round_trip_error_is_bounded_by_the_step(self):
        values = torch.tensor([[[[0.5, -0.25, 1.0, -2.0]]]])
        restored, error = quantize(values)
        self.assertLessEqual(float((values - restored).abs().max()), error + 1e-6)

    def test_the_step_is_the_range_over_the_quantisation_levels(self):
        values = torch.tensor([[[[2.0, -2.0]]]])
        restored, error = quantize(values, levels=127)
        self.assertAlmostEqual(error, 2.0 / 127, places=6)
        self.assertTrue(torch.allclose(restored, values, atol=error + 1e-6))

    def test_an_all_zero_row_does_not_divide_by_zero(self):
        restored, error = quantize(torch.zeros(1, 1, 1, 4))
        self.assertEqual(float(restored.abs().max()), 0.0)
        self.assertEqual(error, 0.0)


class CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.cache = QuantizedKVCache(batch_size=1, num_kv_heads=2, max_sequence_length=8,
                                      head_dim=4)

    def test_append_returns_every_valid_position(self):
        keys, values = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)
        out_keys, out_values = self.cache.append(keys, values)
        self.assertEqual(out_keys.shape, (1, 2, 3, 4))
        self.assertEqual(out_values.shape, (1, 2, 3, 4))
        self.assertEqual(self.cache.length, 3)

    def test_the_cache_is_about_three_times_smaller_than_float32(self):
        # At the model's head dimension of eight: 1 byte of int8 plus a half-precision
        # scale is 1.25 bytes a value against 4, so the ratio is 3.2 and not the 4 the
        # "int8" name suggests. At head_dim 4 the scales alone eat the saving, which is
        # why the scale is half precision and why this is measured rather than assumed.
        cache = QuantizedKVCache(batch_size=1, num_kv_heads=2, max_sequence_length=8,
                                 head_dim=8)
        keys = torch.randn(1, 2, 8, 8)
        cache.append(keys, keys)
        float_cache = KVCache(batch_size=1, num_kv_heads=2, max_sequence_length=8, head_dim=8)
        float_cache.append(keys, keys)
        self.assertGreater(cache.compression_ratio, 3.0)
        self.assertEqual(cache.nbytes(), 2 * (1 * 2 * 8 * 8) + 2 * (1 * 2 * 8 * 2))

    def test_reuse_of_positions_is_exact_after_the_first_write(self):
        keys = torch.randn(1, 2, 2, 4)
        self.cache.append(keys, keys)
        first_keys, _ = self.cache.append(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4))
        second_keys, _ = self.cache.append(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4))
        # The first two positions are quantised once and read back identically afterwards.
        self.assertTrue(torch.equal(first_keys[:, :, :2], second_keys[:, :, :2]))

    def test_overflow_is_refused(self):
        self.cache.append(torch.randn(1, 2, 8, 4), torch.randn(1, 2, 8, 4))
        with self.assertRaises(QuantizedKVCacheError):
            self.cache.append(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4))

    def test_a_bad_scale_bits_setting_is_refused(self):
        with self.assertRaises(QuantizedKVCacheError):
            QuantizedKVCache(batch_size=1, num_kv_heads=1, max_sequence_length=4, head_dim=2,
                             levels=0)

    def test_reset_clears_the_length(self):
        self.cache.append(torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
        self.cache.reset()
        self.assertEqual(self.cache.length, 0)


if __name__ == "__main__":
    unittest.main()
