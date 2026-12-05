"""Tests for the modern attention stack.

The claims this module makes are cheap to state and expensive to keep true, so
each one is tested directly:

* rotary positions depend only on relative distance, and preserve vector norms;
* grouped-query attention reproduces multi-head attention exactly when the heads
  are not shared, and reproduces a repeated-KV reference when they are;
* the fused kernel is the one actually called, not a hand-written softmax;
* a cached decode step produces the same output as recomputing the prefix;
* the GQA cache is smaller than the MHA cache by the group factor.
"""

import pathlib
import sys
import unittest

import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.attention import (  # noqa: E402
    AttentionError,
    GroupedQueryAttention,
    KVCache,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    cache_reduction,
    kv_cache_bytes,
    parameter_count,
    scaled_attention_is_fused,
)


def manual_attention(attention: GroupedQueryAttention, hidden: torch.Tensor,
                     causal: bool = True) -> torch.Tensor:
    """A reference that repeats the KV heads and does the softmax by hand."""
    batch, length, _ = hidden.shape
    head_dim = attention.head_dim
    query = attention.q_proj(hidden).view(batch, length, attention.num_heads, head_dim).transpose(1, 2)
    key = attention.k_proj(hidden).view(batch, length, attention.num_kv_heads, head_dim).transpose(1, 2)
    value = attention.v_proj(hidden).view(batch, length, attention.num_kv_heads, head_dim).transpose(1, 2)
    query = attention.rotary(attention.q_norm(query))
    key = attention.rotary(attention.k_norm(key))
    if attention.num_kv_heads != attention.num_heads:
        group = attention.num_heads // attention.num_kv_heads
        key = key.repeat_interleave(group, dim=1)
        value = value.repeat_interleave(group, dim=1)
    scores = query @ key.transpose(-2, -1) / (head_dim ** 0.5)
    if causal:
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    attended = (weights @ value).transpose(1, 2).reshape(batch, length, -1)
    return attention.o_proj(attended)


class RotaryTest(unittest.TestCase):
    def test_norm_is_preserved(self):
        rotary = RotaryEmbedding(head_dim=16, max_sequence_length=32)
        x = torch.randn(2, 3, 5, 16)
        self.assertTrue(torch.allclose(rotary(x).norm(dim=-1), x.norm(dim=-1), atol=1e-5))

    def test_score_depends_only_on_relative_position(self):
        rotary = RotaryEmbedding(head_dim=16, max_sequence_length=64)
        torch.manual_seed(0)
        query = torch.randn(1, 1, 1, 16)
        key = torch.randn(1, 1, 1, 16)
        near = (rotary(query, torch.tensor([3])) * rotary(key, torch.tensor([7]))).sum()
        far = (rotary(query, torch.tensor([30])) * rotary(key, torch.tensor([34]))).sum()
        self.assertAlmostEqual(near.item(), far.item(), places=5)

    def test_different_distances_give_different_scores(self):
        rotary = RotaryEmbedding(head_dim=16, max_sequence_length=64)
        torch.manual_seed(1)
        query = torch.randn(1, 1, 1, 16)
        key = torch.randn(1, 1, 1, 16)
        near = (rotary(query, torch.tensor([0])) * rotary(key, torch.tensor([1]))).sum()
        far = (rotary(query, torch.tensor([0])) * rotary(key, torch.tensor([2]))).sum()
        self.assertNotAlmostEqual(near.item(), far.item(), places=4)

    def test_position_zero_is_the_identity(self):
        rotary = RotaryEmbedding(head_dim=8, max_sequence_length=8)
        x = torch.randn(1, 1, 1, 8)
        self.assertTrue(torch.allclose(rotary(x, torch.tensor([0])), x, atol=1e-6))

    def test_sequence_longer_than_the_table_is_refused(self):
        rotary = RotaryEmbedding(head_dim=8, max_sequence_length=4)
        with self.assertRaises(AttentionError):
            rotary(torch.randn(1, 1, 9, 8))

    def test_odd_head_dim_is_refused(self):
        with self.assertRaises(AttentionError):
            RotaryEmbedding(head_dim=7)

    def test_tables_are_buffers_not_parameters(self):
        rotary = RotaryEmbedding(head_dim=8, max_sequence_length=4)
        self.assertEqual(len(list(rotary.parameters())), 0)
        self.assertIn("cos_table", dict(rotary.named_buffers()))


class RMSNormTest(unittest.TestCase):
    def test_output_has_unit_root_mean_square(self):
        norm = RMSNorm(32)
        output = norm(torch.randn(4, 32) * 7)
        rms = output.pow(2).mean(dim=-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones(4), atol=1e-5))

    def test_weight_scales_the_output(self):
        norm = RMSNorm(8)
        x = torch.randn(2, 8)
        scaled = norm(x) * 2
        norm.weight.data.mul_(2)
        self.assertTrue(torch.allclose(norm(x), scaled, atol=1e-6))

    def test_bf16_input_survives(self):
        norm = RMSNorm(16)
        x = torch.randn(2, 16, dtype=torch.bfloat16)
        output = norm(x)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output).all())

    def test_zero_vector_is_not_a_disaster(self):
        norm = RMSNorm(4)
        output = norm(torch.zeros(1, 4))
        self.assertTrue(torch.isfinite(output).all())


class GroupedQueryAttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.hidden = torch.randn(2, 6, 64)

    def test_output_shape(self):
        attention = GroupedQueryAttention(64, 4)
        self.assertEqual(attention(self.hidden).shape, (2, 6, 64))

    def test_gqa_matches_manual_reference(self):
        attention = GroupedQueryAttention(64, 4, num_kv_heads=1)
        self.assertTrue(torch.allclose(attention(self.hidden), manual_attention(attention, self.hidden),
                                       atol=1e-5))

    def test_full_heads_match_manual_reference(self):
        attention = GroupedQueryAttention(64, 4, num_kv_heads=4)
        self.assertTrue(torch.allclose(attention(self.hidden), manual_attention(attention, self.hidden),
                                       atol=1e-5))

    def test_future_tokens_do_not_change_the_past(self):
        attention = GroupedQueryAttention(64, 4, num_kv_heads=2)
        attention.eval()
        first = attention(self.hidden)
        altered = self.hidden.clone()
        altered[:, -1] = torch.randn(2, 64)
        second = attention(altered)
        self.assertTrue(torch.allclose(first[:, :-1], second[:, :-1], atol=1e-5))
        self.assertFalse(torch.allclose(first[:, -1], second[:, -1], atol=1e-4))

    def test_gqa_has_fewer_parameters_than_mha(self):
        gqa = GroupedQueryAttention(64, 4, num_kv_heads=1)
        mha = GroupedQueryAttention(64, 4, num_kv_heads=4)
        self.assertLess(parameter_count(gqa), parameter_count(mha))

    def test_cached_decode_matches_full_forward(self):
        attention = GroupedQueryAttention(64, 4, num_kv_heads=2)
        attention.eval()
        full = attention(self.hidden)
        cache = attention.new_cache(batch_size=2, max_sequence_length=6)
        prefix = attention(self.hidden[:, :3], cache=cache)
        pieces = [prefix]
        for position in range(3, 6):
            step = attention(self.hidden[:, position:position + 1], cache=cache,
                             positions=torch.tensor([position]))
            pieces.append(step)
        stitched = torch.cat(pieces, dim=1)
        self.assertTrue(torch.allclose(stitched, full, atol=1e-4))

    def test_cache_overflow_is_refused(self):
        attention = GroupedQueryAttention(64, 4, num_kv_heads=2)
        cache = attention.new_cache(batch_size=2, max_sequence_length=4)
        with self.assertRaises(AttentionError):
            attention(self.hidden, cache=cache)

    def test_mismatched_cache_is_refused(self):
        attention = GroupedQueryAttention(64, 4, num_kv_heads=2)
        other = GroupedQueryAttention(64, 4, num_kv_heads=4)
        cache = other.new_cache(batch_size=2, max_sequence_length=8)
        with self.assertRaises(AttentionError):
            attention(self.hidden, cache=cache)

    def test_bad_head_counts_are_refused(self):
        with self.assertRaises(AttentionError):
            GroupedQueryAttention(64, 3)
        with self.assertRaises(AttentionError):
            GroupedQueryAttention(64, 4, num_kv_heads=3)
        with self.assertRaises(AttentionError):
            GroupedQueryAttention(60, 4)

    def test_dropout_range_is_checked(self):
        with self.assertRaises(AttentionError):
            GroupedQueryAttention(64, 4, dropout=1.0)


class FusedKernelTest(unittest.TestCase):
    def test_the_fused_path_is_the_one_called(self):
        original = F.scaled_dot_product_attention
        calls = {"count": 0, "gqa": []}

        def counting(*args, **kwargs):
            calls["count"] += 1
            calls["gqa"].append(kwargs.get("enable_gqa", False))
            return original(*args, **kwargs)

        F.scaled_dot_product_attention = counting
        try:
            attention = GroupedQueryAttention(64, 4, num_kv_heads=1)
            attention(torch.randn(1, 8, 64))
        finally:
            F.scaled_dot_product_attention = original
        self.assertEqual(calls["count"], 1)
        self.assertEqual(calls["gqa"], [True])

    def test_installed_torch_has_gqa_support(self):
        self.assertTrue(scaled_attention_is_fused())


class CacheMemoryTest(unittest.TestCase):
    def test_gqa_cache_is_four_times_smaller(self):
        self.assertEqual(cache_reduction(32, 8), 4.0)
        mha = kv_cache_bytes(layers=32, kv_heads=32, head_dim=128, sequence=4096)
        gqa = kv_cache_bytes(layers=32, kv_heads=8, head_dim=128, sequence=4096)
        self.assertEqual(mha // gqa, 4)

    def test_llama_70b_sized_cache_matches_the_published_arithmetic(self):
        # 80 layers, 8 KV heads, head_dim 128, 8192 tokens, fp16: 2.7 GB decimal,
        # which vendors quote as GB and systems quote as 2.5 GiB. Both are right.
        size = kv_cache_bytes(80, 8, 128, 8192, dtype_bytes=2)
        self.assertEqual(round(size / 1e9, 1), 2.7)
        self.assertEqual(round(size / 1024 ** 3, 1), 2.5)

    def test_cache_tracks_its_length(self):
        cache = KVCache(batch_size=1, num_kv_heads=2, max_sequence_length=8, head_dim=4)
        keys = torch.randn(1, 2, 3, 4)
        values = torch.randn(1, 2, 3, 4)
        full_keys, full_values = cache.append(keys, values)
        self.assertEqual(cache.length, 3)
        self.assertEqual(tuple(full_keys.shape), (1, 2, 3, 4))
        self.assertEqual(cache.nbytes(), 2 * 1 * 2 * 3 * 4 * full_keys.element_size())

    def test_per_token_cost_matches_the_formula(self):
        attention = GroupedQueryAttention(64, 4, num_kv_heads=1)
        self.assertEqual(attention.cache_bytes_per_token(dtype_bytes=2), 2 * 1 * 16 * 2)


class SwiGLUTest(unittest.TestCase):
    def test_width_follows_the_eight_thirds_rule(self):
        self.assertEqual(SwiGLU(64).intermediate_size, 192)
        self.assertEqual(SwiGLU(1536).intermediate_size % 64, 0)

    def test_output_shape(self):
        self.assertEqual(SwiGLU(32)(torch.randn(2, 5, 32)).shape, (2, 5, 32))

    def test_gating_multiplies_the_two_paths(self):
        layer = SwiGLU(8, intermediate_size=16)
        with torch.no_grad():
            layer.gate_proj.weight.zero_()
        output = layer(torch.randn(3, 8))
        self.assertTrue(torch.allclose(output, torch.zeros(3, 8)))

    def test_parameters_are_three_matrices_without_bias(self):
        layer = SwiGLU(8, intermediate_size=16)
        self.assertEqual(len(list(layer.parameters())), 3)
        self.assertTrue(all(parameter.ndim == 2 for parameter in layer.parameters()))


if __name__ == "__main__":
    unittest.main()
