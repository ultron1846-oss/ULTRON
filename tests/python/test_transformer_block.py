"""Tests for the assembled decoder block.

The block is wiring, and wiring fails quietly, so the tests recompute the same
computation by hand from the block's own submodules and compare: if the residual
order or a norm is misplaced, that comparison fails even though the shapes are
right.
"""

import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.transformer_block import (  # noqa: E402
    BlockConfig,
    BlockConfigError,
    TransformerBlock,
    TransformerStack,
    estimate_activation_bytes,
    estimate_forward_flops,
    naive_score_bytes,
    validate_config,
)

SMALL = BlockConfig(hidden_size=64, num_heads=4, num_kv_heads=1)


def manual_block(block: TransformerBlock, hidden: torch.Tensor) -> torch.Tensor:
    """The block recomputed step by step from its own submodules."""
    attended = block.attention(block.attention_norm(hidden))
    if not isinstance(block.attention_post_norm, torch.nn.Identity):
        attended = block.attention_post_norm(attended)
    hidden = hidden + attended
    fed = block.feed_forward(block.feed_forward_norm(hidden))
    if not isinstance(block.feed_forward_post_norm, torch.nn.Identity):
        fed = block.feed_forward_post_norm(fed)
    return hidden + fed


class BlockTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.hidden = torch.randn(2, 6, 64)

    def test_output_shape(self):
        self.assertEqual(TransformerBlock(SMALL)(self.hidden).shape, (2, 6, 64))

    def test_matches_the_hand_assembly(self):
        block = TransformerBlock(SMALL)
        self.assertTrue(torch.allclose(block(self.hidden), manual_block(block, self.hidden),
                                       atol=1e-6))

    def test_post_norm_variant_also_matches_the_hand_assembly(self):
        block = TransformerBlock(BlockConfig(hidden_size=64, num_heads=4, num_kv_heads=1,
                                             norm_style="pre_post"))
        self.assertTrue(torch.allclose(block(self.hidden), manual_block(block, self.hidden),
                                       atol=1e-6))

    def test_norm_placements_differ(self):
        pre = TransformerBlock(SMALL)
        post = TransformerBlock(BlockConfig(hidden_size=64, num_heads=4, num_kv_heads=1,
                                            norm_style="pre_post"))
        post.load_state_dict(pre.state_dict(), strict=False)
        self.assertFalse(torch.allclose(pre(self.hidden), post(self.hidden), atol=1e-3))

    def test_causality_holds_through_the_block(self):
        block = TransformerBlock(SMALL)
        block.eval()
        first = block(self.hidden)
        altered = self.hidden.clone()
        altered[:, -1] = torch.randn(2, 64)
        second = block(altered)
        self.assertTrue(torch.allclose(first[:, :-1], second[:, :-1], atol=1e-5))

    def test_gradients_reach_every_parameter(self):
        block = TransformerBlock(SMALL)
        block(self.hidden).pow(2).mean().backward()
        missing = [name for name, parameter in block.named_parameters()
                   if parameter.grad is None or not torch.isfinite(parameter.grad).all()]
        self.assertEqual(missing, [])

    def test_activation_checkpointing_keeps_gradients(self):
        block = TransformerBlock(SMALL)
        block.set_activation_checkpointing(True)
        block(self.hidden).sum().backward()
        self.assertTrue(all(parameter.grad is not None for parameter in block.parameters()))

    def test_residual_scale_is_finite(self):
        block = TransformerBlock(SMALL)
        scale = block.residual_scale(self.hidden)
        self.assertGreater(scale, 0)
        self.assertLess(scale, 100)

    def test_wrong_input_width_is_refused(self):
        with self.assertRaises(BlockConfigError):
            TransformerBlock(SMALL)(torch.randn(1, 3, 32))


class StackTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.hidden = torch.randn(1, 5, 64)
        self.stack = TransformerStack(SMALL, num_layers=3)
        self.stack.eval()

    def test_output_shape(self):
        self.assertEqual(self.stack(self.hidden).shape, (1, 5, 64))

    def test_layer_count_must_be_positive(self):
        with self.assertRaises(BlockConfigError):
            TransformerStack(SMALL, 0)

    def test_cache_count_must_match_layers(self):
        caches = self.stack.new_caches(1, 8)
        with self.assertRaises(BlockConfigError):
            self.stack(self.hidden, caches=caches[:-1])

    def test_cached_decode_matches_full_forward(self):
        full = self.stack(self.hidden)
        caches = self.stack.new_caches(1, 5)
        pieces = [self.stack(self.hidden[:, :2], caches=caches)]
        for position in range(2, 5):
            pieces.append(self.stack(self.hidden[:, position:position + 1], caches=caches,
                                     positions=torch.tensor([position])))
        stitched = torch.cat(pieces, dim=1)
        self.assertTrue(torch.allclose(stitched, full, atol=1e-4))

    def test_reset_caches(self):
        caches = self.stack.new_caches(1, 5)
        self.stack(self.hidden, caches=caches)
        self.assertEqual(caches[0].length, 5)
        self.stack.reset_caches(caches)
        self.assertTrue(all(cache.length == 0 for cache in caches))

    def test_cache_cost_scales_with_layers(self):
        one = TransformerStack(SMALL, 1).cache_bytes_per_token()
        three = self.stack.cache_bytes_per_token()
        self.assertEqual(three, 3 * one)

    def test_forward_is_deterministic_in_eval(self):
        self.assertTrue(torch.equal(self.stack(self.hidden), self.stack(self.hidden)))


class AccountingTest(unittest.TestCase):
    def test_flops_are_linear_in_tokens(self):
        single = estimate_forward_flops(1, SMALL, 2)
        many = estimate_forward_flops(100, SMALL, 2)
        self.assertEqual(many, 100 * single)

    def test_flops_scale_with_layers(self):
        self.assertEqual(estimate_forward_flops(10, SMALL, 4),
                         2 * estimate_forward_flops(10, SMALL, 2))

    def test_zero_tokens_refused(self):
        with self.assertRaises(BlockConfigError):
            estimate_forward_flops(0, SMALL, 1)

    def test_score_matrix_dominates_at_long_context(self):
        # The whole point of the fused kernel: 1024 tokens makes the naive score
        # tensor larger than every other activation in the block.
        scores = naive_score_bytes(1, 1024, SMALL, 1)
        activations = estimate_activation_bytes(1, 1024, SMALL, 1)
        self.assertGreater(scores, activations)

    def test_activation_memory_is_linear_in_tokens(self):
        one = estimate_activation_bytes(1, 10, SMALL, 1)
        ten = estimate_activation_bytes(1, 100, SMALL, 1)
        self.assertEqual(ten, 10 * one)

    def test_short_context_keeps_scores_small(self):
        self.assertLess(naive_score_bytes(1, 8, SMALL, 1),
                        estimate_activation_bytes(1, 8, SMALL, 1))


class ConfigTest(unittest.TestCase):
    def test_valid_config_passes(self):
        validate_config(SMALL)

    def test_bad_values_are_refused(self):
        bad = [
            dict(hidden_size=0),
            dict(num_heads=0),
            dict(hidden_size=64, num_heads=5),
            dict(num_heads=4, num_kv_heads=3),
            dict(intermediate_size=-4),
            dict(dropout=1.0),
            dict(max_sequence_length=0),
            dict(rope_base=1.0),
            dict(norm_style="post"),
        ]
        for overrides in bad:
            with self.subTest(**overrides):
                with self.assertRaises(BlockConfigError):
                    BlockConfig(**overrides)

    def test_config_is_frozen(self):
        with self.assertRaises(Exception):
            SMALL.hidden_size = 128


if __name__ == "__main__":
    unittest.main()
