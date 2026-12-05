"""Tests for multi-head latent attention: cache size, equality, absorption."""

import unittest

import torch

from ultron_core.latent_attention import (
    LatentAttention,
    LatentAttentionError,
    LatentCache,
    LatentConfig,
    absorbed_output,
    absorbed_scores,
    compression_ratio,
    explicit_space_flops,
    latent_space_flops,
    mha_cache_bytes,
    mla_cache_bytes,
)


def config(**overrides) -> LatentConfig:
    base = dict(
        hidden_size=32, num_heads=4, head_dim=8, rope_head_dim=4,
        kv_lora_rank=16, max_sequence_length=64,
    )
    base.update(overrides)
    return LatentConfig(**base)


class ConfigTest(unittest.TestCase):
    def test_rejects_impossible_geometry(self):
        for overrides in (
            {"hidden_size": 0}, {"num_heads": 0}, {"head_dim": 0},
            {"kv_lora_rank": 0}, {"rope_head_dim": 5}, {"rope_head_dim": -2},
            {"q_lora_rank": 0},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(LatentAttentionError):
                    config(**overrides)

    def test_cache_width_is_the_latent_plus_the_rotary_key(self):
        cfg = config()
        self.assertEqual(cfg.per_token_cache_values, 16 + 4)
        self.assertEqual(cfg.mha_per_token_values, 2 * 4 * (8 + 4))


class CacheSizeTest(unittest.TestCase):
    def test_byte_formulas(self):
        self.assertEqual(mla_cache_bytes(2, 512, 64, 100, dtype_bytes=2), 576 * 2 * 100 * 2)
        self.assertEqual(mha_cache_bytes(2, 8, 128, 100, dtype_bytes=2), 2 * 8 * 128 * 2 * 100 * 2)
        with self.assertRaises(LatentAttentionError):
            mla_cache_bytes(0, 512, 64, 100)
        with self.assertRaises(LatentAttentionError):
            mha_cache_bytes(2, 0, 128, 100)

    def test_deepseek_v2_geometry_is_an_order_of_magnitude_smaller(self):
        # 128 heads, 128 content dims, 64 rotary dims, 512 latent.
        ratio = compression_ratio(128, 128, 512, 64)
        self.assertAlmostEqual(ratio, 2 * 128 * 192 / 576, places=6)
        self.assertGreater(ratio, 80)

    def test_latent_beats_even_aggressive_gqa(self):
        # GQA with 8 KV heads caches 2 * 8 * 192 = 3072 values per token, against
        # 576 for the latent: a 5.3x cut on top of GQA's own 16x cut.
        gqa_values = 2 * 8 * (128 + 64)
        self.assertAlmostEqual(compression_ratio(128, 128, 512, 64), 2 * 128 * 192 / 576, places=6)
        self.assertAlmostEqual(gqa_values / 576, 5.3333, places=4)

    def test_rejects_bad_geometry(self):
        with self.assertRaises(LatentAttentionError):
            compression_ratio(0, 128, 512)
        with self.assertRaises(LatentAttentionError):
            compression_ratio(128, 0, 512)


class ForwardTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = config()
        self.model = LatentAttention(self.cfg)
        self.hidden = torch.randn(2, 5, 32)

    def test_matches_the_eager_reference(self):
        fast = self.model(self.hidden)
        slow = self.model.reference(self.hidden)
        self.assertEqual(tuple(fast.shape), (2, 5, 32))
        self.assertLess(float((fast - slow).abs().max()), 1e-5)

    def test_cached_decode_matches_a_single_forward(self):
        full = self.model(self.hidden)
        cache = LatentCache(self.cfg, batch_size=2)
        steps = [self.model(self.hidden[:, index:index + 1], cache=cache) for index in range(5)]
        self.assertLess(float((torch.cat(steps, dim=1) - full).abs().max()), 1e-5)

    def test_cached_reference_agrees_with_the_fast_path(self):
        fast_cache = LatentCache(self.cfg, batch_size=2)
        slow_cache = LatentCache(self.cfg, batch_size=2)
        for index in range(3):
            chunk = self.hidden[:, index:index + 1]
            fast = self.model(chunk, cache=fast_cache)
            slow = self.model.reference(chunk, cache=slow_cache)
            self.assertLess(float((fast - slow).abs().max()), 1e-5)

    def test_causality_holds(self):
        changed = self.hidden.clone()
        changed[:, -1] += 100.0
        base = self.model(self.hidden)
        other = self.model(changed)
        self.assertLess(float((base[:, :-1] - other[:, :-1]).abs().max()), 1e-5)
        self.assertGreater(float((base[:, -1] - other[:, -1]).abs().max()), 1e-3)

    def test_explicit_positions_match_the_default_prefill(self):
        positions = torch.arange(5)
        default = self.model(self.hidden)
        explicit = self.model(self.hidden, positions=positions)
        self.assertLess(float((default - explicit).abs().max()), 1e-6)

    def test_forward_is_deterministic(self):
        a = self.model(self.hidden)
        b = self.model(self.hidden)
        self.assertTrue(torch.equal(a, b))

    def test_gradients_reach_every_projection(self):
        hidden = self.hidden.clone().requires_grad_(True)
        self.model(hidden).square().mean().backward()
        for name, parameter in self.model.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(parameter.grad)
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
        self.assertIsNotNone(hidden.grad)

    def test_parameter_count_matches_the_formula(self):
        cfg = self.cfg
        expected = (
            cfg.hidden_size * cfg.num_heads * (cfg.head_dim + cfg.rope_head_dim)
            + cfg.hidden_size * (cfg.kv_lora_rank + cfg.rope_head_dim)
            + 2 * cfg.kv_lora_rank * cfg.num_heads * cfg.head_dim
            + cfg.num_heads * cfg.head_dim * cfg.hidden_size
        )
        self.assertEqual(self.model.parameter_count(), expected)

    def test_rotary_free_configuration_still_works(self):
        flat = LatentAttention(config(rope_head_dim=0))
        self.assertIsNone(flat.rotary)
        hidden = torch.randn(2, 4, 32)
        out = flat(hidden)
        self.assertEqual(tuple(out.shape), (2, 4, 32))
        self.assertFalse(torch.allclose(out, hidden))
        self.assertLess(float((out - flat.reference(hidden)).abs().max()), 1e-5)


class CacheTest(unittest.TestCase):
    def test_cache_width_and_bytes(self):
        cfg = config()
        cache = LatentCache(cfg, batch_size=2)
        self.assertEqual(cache.width, cfg.kv_lora_rank + cfg.rope_head_dim)
        model = LatentAttention(cfg)
        model(torch.randn(2, 3, 32), cache=cache)
        self.assertEqual(cache.length, 3)
        self.assertEqual(cache.nbytes(), 2 * 3 * cache.width * 4)

    def test_cache_overflow_is_loud(self):
        cfg = config()
        # The cache is the smaller limit, so the rotary table is not the thing
        # that fails first.
        cache = LatentCache(cfg, batch_size=1, max_sequence_length=3)
        model = LatentAttention(cfg)
        model(torch.randn(1, 3, 32), cache=cache)
        with self.assertRaises(LatentAttentionError):
            model(torch.randn(1, 1, 32), cache=cache)

    def test_cache_reset(self):
        cfg = config()
        cache = LatentCache(cfg)
        LatentAttention(cfg)(torch.randn(1, 3, 32), cache=cache)
        cache.reset()
        self.assertEqual(cache.length, 0)
        self.assertEqual(cache.nbytes(), 0)

    def test_bad_batch_size(self):
        with self.assertRaises(LatentAttentionError):
            LatentCache(config(), batch_size=0)


class AbsorptionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.cfg = config()
        self.model = LatentAttention(self.cfg)
        self.hidden = torch.randn(2, 6, 32)
        with torch.no_grad():
            self.q_nope, self.q_rope, self.latent, self.rope_key = self.model.project(self.hidden)
            self.keys, self.values = self.model.keys_and_values(self.latent)

    def test_absorbed_scores_equal_the_explicit_scores(self):
        explicit = (
            torch.einsum("bthd,bshd->bhts", self.q_nope, self.keys)
            + torch.einsum("bthr,bsr->bhts", self.q_rope, self.rope_key)
        ) * self.model.scale
        absorbed = absorbed_scores(
            self.q_nope, self.q_rope, self.latent, self.rope_key,
            self.model.k_up.weight, self.model.scale,
        )
        self.assertLess(float((absorbed - explicit).abs().max()), 1e-5)

    def test_absorbed_output_equals_projecting_every_token(self):
        weights = torch.softmax(
            torch.einsum("bthd,bshd->bhts", self.q_nope, self.keys), dim=-1
        )
        explicit = torch.einsum("bhts,bshd->bthd", weights, self.values).reshape(2, 6, 32)
        absorbed = absorbed_output(weights, self.latent, self.model.v_up.weight)
        self.assertLess(float((absorbed - explicit).abs().max()), 1e-5)

    def test_absorbed_weights_shape_is_checked(self):
        with self.assertRaises(LatentAttentionError):
            absorbed_scores(
                self.q_nope, self.q_rope, self.latent, self.rope_key,
                torch.zeros(3, 5), self.model.scale,
            )

    def test_latent_space_is_cheaper_than_explicit_for_long_context(self):
        absorbed = latent_space_flops(4096, 128, 128, 512, 64)
        explicit = explicit_space_flops(4096, 128, 128, 512, 64)
        self.assertLess(absorbed, explicit / 10)
        # At one token the absorbed form still pays the fixed absorption matmul,
        # so it is slightly more expensive; from two tokens on it wins.
        self.assertGreaterEqual(latent_space_flops(1, 128, 128, 512, 64),
                                explicit_space_flops(1, 128, 128, 512, 64))
        self.assertLess(latent_space_flops(2, 128, 128, 512, 64),
                        explicit_space_flops(2, 128, 128, 512, 64))
        with self.assertRaises(LatentAttentionError):
            latent_space_flops(0, 128, 128, 512, 64)
        with self.assertRaises(LatentAttentionError):
            explicit_space_flops(-1, 128, 128, 512, 64)


class ReferenceTest(unittest.TestCase):
    def test_reference_shapes_and_positions(self):
        cfg = config()
        model = LatentAttention(cfg)
        hidden = torch.randn(1, 4, 32)
        out = model.reference(hidden)
        self.assertEqual(tuple(out.shape), (1, 4, 32))
        self.assertFalse(torch.allclose(out, torch.zeros_like(out)))

    def test_reference_is_not_identity_when_rope_is_disabled(self):
        model = LatentAttention(config(rope_head_dim=0))
        hidden = torch.randn(1, 3, 32)
        out = model(hidden)
        self.assertFalse(torch.allclose(out, hidden))
        self.assertEqual(tuple(out.shape), (1, 3, 32))


if __name__ == "__main__":
    unittest.main()
