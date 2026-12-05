"""Tests for sliding-window attention with sinks."""

import unittest

import torch

from ultron_core.long_context import (
    LongContextError,
    SlidingWindowCache,
    WindowConfig,
    evict_window,
    explain_window,
    full_cache_bytes,
    influence_spread,
    layers_for_context,
    memory_reduction,
    receptive_field,
    sink_positions,
    windowed_attention_mask,
    windowed_cache_bytes,
)


def config(**overrides) -> WindowConfig:
    base = dict(window=16, sinks=2, num_layers=4, num_kv_heads=2, head_dim=8)
    base.update(overrides)
    return WindowConfig(**base)


class ConfigTest(unittest.TestCase):
    def test_rejects_impossible_geometry(self):
        for overrides in ({"window": 0}, {"num_layers": 0}, {"sinks": -1}, {"sinks": 17}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(LongContextError):
                    config(**overrides)

    def test_cache_tokens_include_the_sinks(self):
        self.assertEqual(config().cache_tokens, 18)

    def test_sink_positions(self):
        self.assertEqual(sink_positions(config(sinks=3)), [0, 1, 2])
        self.assertEqual(sink_positions(config(sinks=0)), [])


class MaskTest(unittest.TestCase):
    def test_window_and_sinks(self):
        mask = windowed_attention_mask(6, window=3, sinks=1)
        # Row 4 sees the sink, and the last three positions including itself.
        self.assertTrue(mask[4, 0])
        self.assertTrue(mask[4, 2] and mask[4, 3] and mask[4, 4])
        self.assertFalse(mask[4, 1])
        self.assertFalse(mask[4, 5])

    def test_mask_is_causal(self):
        mask = windowed_attention_mask(8, window=4, sinks=2)
        for row in range(8):
            for column in range(8):
                if column > row:
                    self.assertFalse(mask[row, column])

    def test_first_window_is_dense(self):
        mask = windowed_attention_mask(4, window=4, sinks=0)
        self.assertTrue(torch.equal(mask, torch.tril(torch.ones(4, 4, dtype=torch.bool))))

    def test_validation(self):
        with self.assertRaises(LongContextError):
            windowed_attention_mask(0, 3)
        with self.assertRaises(LongContextError):
            windowed_attention_mask(5, 0)
        with self.assertRaises(LongContextError):
            windowed_attention_mask(5, 3, sinks=4)
        with self.assertRaises(LongContextError):
            windowed_attention_mask(5, 3, sinks=-1)


class ReceptiveFieldTest(unittest.TestCase):
    def test_closed_form_matches_matrix_propagation(self):
        for layers in (1, 2, 3):
            for window in (2, 3, 5):
                with self.subTest(layers=layers, window=window):
                    spread = influence_spread(layers, window, 20)
                    self.assertEqual(max(spread), receptive_field(layers, window))

    def test_first_layer_reaches_exactly_the_window(self):
        self.assertEqual(influence_spread(1, 3, 10), [1, 2, 3, 3, 3, 3, 3, 3, 3, 3])

    def test_layers_needed_for_a_context(self):
        self.assertEqual(layers_for_context(1, 4096), 1)
        self.assertEqual(layers_for_context(4096, 4096), 1)
        self.assertEqual(layers_for_context(8192, 4096), 3)
        self.assertEqual(layers_for_context(131072, 4096), 33)

    def test_receptive_field_validation(self):
        with self.assertRaises(LongContextError):
            receptive_field(0, 4)
        with self.assertRaises(LongContextError):
            receptive_field(2, 0)
        with self.assertRaises(LongContextError):
            layers_for_context(0, 4)
        with self.assertRaises(LongContextError):
            layers_for_context(100, 1)


class SizeTest(unittest.TestCase):
    def test_windowed_cache_does_not_grow_past_the_window(self):
        cfg = config()
        short = windowed_cache_bytes(cfg, 10)
        long = windowed_cache_bytes(cfg, 1_000_000)
        self.assertLess(short, long)
        self.assertEqual(long, windowed_cache_bytes(cfg))

    def test_full_cache_grows_linearly(self):
        cfg = config()
        self.assertEqual(full_cache_bytes(cfg, 200), 4 * full_cache_bytes(cfg, 50))

    def test_a_4096_window_is_32x_smaller_at_128k(self):
        cfg = WindowConfig(window=4096, sinks=4, num_layers=32, num_kv_heads=8, head_dim=128)
        self.assertAlmostEqual(memory_reduction(cfg, 131072), 131072 / 4100, places=4)
        self.assertGreater(memory_reduction(cfg, 131072), 30)

    def test_size_validation(self):
        cfg = config()
        with self.assertRaises(LongContextError):
            windowed_cache_bytes(cfg, -1)
        with self.assertRaises(LongContextError):
            full_cache_bytes(cfg, 0)
        with self.assertRaises(LongContextError):
            memory_reduction(cfg, 0)


class EvictionTest(unittest.TestCase):
    def setUp(self):
        self.keys = torch.arange(10.0).reshape(1, 1, 10, 1).repeat(1, 1, 1, 2)
        self.values = self.keys * 10

    def test_keeps_sinks_and_recent_window(self):
        keys, values = evict_window(self.keys, self.values, window=4, sinks=2)
        self.assertEqual(tuple(keys.shape), (1, 1, 6, 2))
        self.assertEqual(keys[0, 0, :, 0].tolist(), [0.0, 1.0, 6.0, 7.0, 8.0, 9.0])
        self.assertTrue(torch.equal(values, keys * 10))

    def test_short_sequences_are_untouched(self):
        keys, _ = evict_window(self.keys[..., :5, :], self.values[..., :5, :], window=4, sinks=2)
        self.assertEqual(tuple(keys.shape), (1, 1, 5, 2))

    def test_no_sinks_is_a_pure_window(self):
        keys, _ = evict_window(self.keys, self.values, window=3, sinks=0)
        self.assertEqual(keys[0, 0, :, 0].tolist(), [7.0, 8.0, 9.0])

    def test_validation(self):
        with self.assertRaises(LongContextError):
            evict_window(self.keys, self.values, window=0)
        with self.assertRaises(LongContextError):
            evict_window(self.keys, self.values, window=3, sinks=-1)
        with self.assertRaises(LongContextError):
            evict_window(self.keys, self.keys[..., :4, :], window=3)
        with self.assertRaises(LongContextError):
            evict_window(self.values[0], self.values[0], window=3)


class CacheTest(unittest.TestCase):
    def make_cache(self, window=4, sinks=2):
        cfg = WindowConfig(window=window, sinks=sinks, num_layers=1, num_kv_heads=1, head_dim=2)
        return SlidingWindowCache(cfg, batch_size=1)

    def step(self, cache, start, count):
        keys = torch.arange(float(start), float(start + count)).reshape(1, 1, count, 1).repeat(1, 1, 1, 2)
        return cache.append(keys, keys * 10)

    def test_sinks_stay_pinned_while_the_window_rolls(self):
        cache = self.make_cache()
        self.step(cache, 0, 8)
        keys, _ = self.step(cache, 8, 8)
        self.assertEqual(keys[0, 0, :, 0].tolist(), [0.0, 1.0, 12.0, 13.0, 14.0, 15.0])
        self.assertEqual(cache.held_tokens, 6)
        self.assertEqual(cache.total_tokens, 14)

    def test_held_tokens_never_exceed_the_configuration(self):
        cache = self.make_cache(window=4, sinks=2)
        for start in range(0, 40, 4):
            self.step(cache, start, 4)
            self.assertLessEqual(cache.held_tokens, 6)

    def test_bytes_are_constant_after_the_window_fills(self):
        cache = self.make_cache(window=4, sinks=2)
        self.step(cache, 0, 40)
        first = cache.nbytes()
        self.step(cache, 40, 40)
        self.assertEqual(cache.nbytes(), first)

    def test_view_and_reset(self):
        cache = self.make_cache()
        keys, values = self.step(cache, 0, 5)
        self.assertTrue(torch.equal(values, keys * 10))
        cache.reset()
        self.assertEqual(cache.held_tokens, 0)
        self.assertEqual(cache.total_tokens, 0)

    def test_empty_cache_view(self):
        cache = self.make_cache()
        keys, values = cache.view()
        self.assertEqual(tuple(keys.shape), (1, 1, 0, 2))
        self.assertEqual(tuple(values.shape), (1, 1, 0, 2))

    def test_validation(self):
        cache = self.make_cache()
        with self.assertRaises(LongContextError):
            cache.append(torch.zeros(1, 1, 3), torch.zeros(1, 1, 3))
        with self.assertRaises(LongContextError):
            SlidingWindowCache(config(), batch_size=0)

    def test_zero_sinks_means_no_pinned_block(self):
        cache = self.make_cache(window=4, sinks=0)
        keys, _ = self.step(cache, 0, 40)
        self.assertEqual(cache.held_tokens, 4)
        self.assertEqual(keys[0, 0, :, 0].tolist(), [36.0, 37.0, 38.0, 39.0])


class SummaryTest(unittest.TestCase):
    def test_explain_window_numbers(self):
        summary = explain_window(window=4096, sinks=4, layers=32)
        self.assertEqual(summary["cache_tokens"], 4100)
        self.assertEqual(summary["receptive_field"], 1 + 32 * 4095)
        self.assertGreater(summary["reduction_at_128k"], 30)
        self.assertEqual(summary["layers_for_128k"], 33)


if __name__ == "__main__":
    unittest.main()
