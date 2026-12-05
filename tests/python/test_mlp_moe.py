"""Tests for the fine-grained mixture-of-experts feed-forward."""

import math
import unittest

import torch
from torch import nn

from ultron_core.mlp_moe import (
    Expert,
    FineGrainedMoE,
    MoEConfig,
    MoEConfigError,
    Router,
    dense_flops_per_token,
    load_imbalance,
    moe_flops_per_token,
    router_z_loss,
)


def small_config(**overrides) -> MoEConfig:
    base = dict(hidden_size=16, intermediate_size=32, num_experts=4, top_k=2)
    base.update(overrides)
    return MoEConfig(**base)


def pair_counter(module: nn.Module) -> dict[str, int]:
    """Sum the batch dimension of every input seen by ``module``'s children."""
    seen = {"pairs": 0, "calls": 0}

    def hook(_module, inputs, _output):
        seen["pairs"] += int(inputs[0].shape[0])
        seen["calls"] += 1

    for child in module.children():
        child.register_forward_hook(hook)
    return seen


class ConfigTest(unittest.TestCase):
    def test_validate_rejects_impossible_shapes(self):
        cases = [
            dict(hidden_size=0, intermediate_size=8, num_experts=2),
            dict(hidden_size=8, intermediate_size=8, num_experts=2, top_k=3),
            dict(hidden_size=8, intermediate_size=8, num_experts=2, top_k=0),
            dict(hidden_size=8, intermediate_size=8, num_experts=2, score_function="relu"),
            dict(hidden_size=8, intermediate_size=8, num_experts=2, capacity_factor=0.0),
            dict(hidden_size=8, intermediate_size=8, num_experts=2, z_loss_coef=-1.0),
            dict(hidden_size=8, intermediate_size=8, num_experts=2, router_bias_rate=2.0),
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(MoEConfigError):
                    MoEConfig(**case)

    def test_frozen_config_replace_revalidates(self):
        cfg = small_config()
        bigger = cfg.replace(top_k=3)
        self.assertEqual(bigger.top_k, 3)
        self.assertEqual(cfg.top_k, 2)
        with self.assertRaises(MoEConfigError):
            cfg.replace(top_k=9)

    def test_expert_parameter_formula(self):
        cfg = small_config()
        self.assertEqual(cfg.routed_parameters_per_expert, 3 * 16 * 32)


class RouterTest(unittest.TestCase):
    def test_selection_uses_bias_but_weights_do_not(self):
        torch.manual_seed(0)
        router = Router(8, 4)
        tokens = torch.randn(12, 8)
        with torch.no_grad():
            router.expert_bias.copy_(torch.tensor([8.0, 0.0, 0.0, 0.0]))
            indices, weights, _ = router.route(tokens, top_k=2)
        self.assertTrue((indices[:, 0] == 0).all())
        expected = router.probs(router.scores(tokens))[:, 0]
        first = indices[:, 0]
        self.assertTrue(torch.allclose(weights[first == 0][:, 0], expected[first == 0], atol=1e-6))

    def test_bias_is_a_buffer_not_a_parameter(self):
        model = FineGrainedMoE(small_config())
        self.assertNotIn("router.expert_bias", dict(model.named_parameters()))
        self.assertIn("router.expert_bias", dict(model.named_buffers()))
        _, stats = model(torch.randn(4, 16))
        stats.z_loss.backward()
        self.assertIsNotNone(model.router.gate.weight.grad)
        self.assertIsNone(model.router.expert_bias.grad)

    def test_topk_weights_sum_to_one_when_normalised(self):
        model = FineGrainedMoE(small_config(norm_topk_prob=True))
        _, weights, _ = model.route(torch.randn(9, 16))
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(9), atol=1e-6))

    def test_unnormalised_weights_keep_raw_probabilities(self):
        model = FineGrainedMoE(small_config(norm_topk_prob=False))
        tokens = torch.randn(6, 16)
        indices, weights, _ = model.route(tokens)
        probs = model.router.probs(model.router.scores(tokens))
        self.assertTrue(torch.allclose(weights, probs.gather(1, indices), atol=1e-6))
        self.assertFalse(torch.allclose(weights.sum(-1), torch.ones(6), atol=1e-4))

    def test_top_k_one_is_argmax_of_the_biased_scores(self):
        torch.manual_seed(8)
        model = FineGrainedMoE(small_config(top_k=1))
        tokens = torch.randn(13, 16)
        indices, weights, _ = model.route(tokens)
        scores = model.router.scores(tokens)
        self.assertTrue(torch.equal(indices.squeeze(-1), scores.argmax(-1)))
        self.assertTrue(torch.allclose(weights, torch.ones_like(weights), atol=1e-6))

    def test_entropy_is_maximal_for_a_flat_router(self):
        model = FineGrainedMoE(small_config())
        with torch.no_grad():
            model.router.gate.weight.zero_()
        _, stats = model(torch.randn(5, 16))
        self.assertAlmostEqual(float(stats.entropy), math.log(4), places=6)

    def test_entropy_falls_when_the_router_becomes_confident(self):
        model = FineGrainedMoE(small_config())
        with torch.no_grad():
            model.router.gate.weight.mul_(25.0)
        _, stats = model(torch.randn(64, 16))
        self.assertLess(float(stats.entropy), math.log(4))


class DispatchTest(unittest.TestCase):
    def test_sparse_forward_matches_dense_reference(self):
        torch.manual_seed(1)
        model = FineGrainedMoE(small_config())
        tokens = torch.randn(23, 16)
        sparse, _ = model(tokens)
        dense = model.forward_dense(tokens)
        self.assertTrue(torch.allclose(sparse, dense, atol=1e-6))

    def test_sparse_forward_matches_dense_without_weight_norm(self):
        torch.manual_seed(2)
        model = FineGrainedMoE(small_config(norm_topk_prob=False))
        tokens = torch.randn(17, 16)
        sparse, _ = model(tokens)
        dense = model.forward_dense(tokens)
        self.assertTrue(torch.allclose(sparse, dense, atol=1e-6))

    def test_only_top_k_experts_run_per_token(self):
        torch.manual_seed(3)
        model = FineGrainedMoE(small_config(num_experts=8, top_k=2))
        tokens = torch.randn(40, 16)
        routed = pair_counter(model.experts)
        model(tokens)
        # 40 tokens x 2 slots, never 40 x 8.
        self.assertEqual(routed["pairs"], 80)
        self.assertLess(routed["pairs"], tokens.shape[0] * model.config.num_experts)
        # At most one call per expert even when every expert is hit.
        self.assertLessEqual(routed["calls"], 8)

    def test_dense_reference_is_num_experts_over_top_k_times_heavier(self):
        torch.manual_seed(4)
        model = FineGrainedMoE(small_config(num_experts=8, top_k=2))
        tokens = torch.randn(20, 16)
        counter = pair_counter(model.experts)
        model(tokens)
        sparse_pairs = counter["pairs"]
        counter["pairs"] = 0
        model.forward_dense(tokens)
        dense_pairs = counter["pairs"]
        self.assertEqual(sparse_pairs, 40)
        self.assertEqual(dense_pairs, 20 * 8)
        self.assertAlmostEqual(dense_pairs / sparse_pairs, 4.0)

    def test_dispatch_sorts_once_instead_of_masking_per_expert(self):
        calls = {"n": 0}
        real_argsort = torch.argsort

        def counting_argsort(*args, **kwargs):
            calls["n"] += 1
            return real_argsort(*args, **kwargs)

        torch.argsort = counting_argsort
        try:
            model = FineGrainedMoE(small_config(num_experts=8))
            model(torch.randn(32, 16))
        finally:
            torch.argsort = real_argsort
        self.assertEqual(calls["n"], 1)

    def test_leading_dimensions_are_flattened_and_restored(self):
        model = FineGrainedMoE(small_config())
        hidden = torch.randn(2, 3, 16)
        out, stats = model(hidden)
        self.assertEqual(tuple(out.shape), tuple(hidden.shape))
        self.assertEqual(stats.tokens, 6)
        self.assertEqual(stats.pairs, 12)

    def test_shared_experts_see_every_token(self):
        model = FineGrainedMoE(small_config(num_shared_experts=2))
        tokens = torch.randn(37, 16)
        seen = pair_counter(model.shared_experts)
        model(tokens)
        self.assertEqual(seen["pairs"], 2 * 37)

    def test_shared_experts_carry_the_common_signal(self):
        model = FineGrainedMoE(small_config(num_shared_experts=1))
        tokens = torch.randn(11, 16)
        shared = model.shared_experts[0](tokens)
        self.assertFalse(torch.allclose(shared, torch.zeros_like(shared)))
        out, _ = model(tokens)
        self.assertEqual(tuple(out.shape), tuple(tokens.shape))

    def test_hidden_size_mismatch_is_loud(self):
        model = FineGrainedMoE(small_config())
        with self.assertRaises(MoEConfigError):
            model(torch.randn(4, 15))

    def test_forward_is_deterministic(self):
        torch.manual_seed(10)
        model = FineGrainedMoE(small_config()).eval()
        tokens = torch.randn(12, 16)
        a, _ = model(tokens)
        b, _ = model(tokens)
        self.assertTrue(torch.equal(a, b))


class CapacityTest(unittest.TestCase):
    def test_capacity_drops_tokens_and_reports_the_fraction(self):
        torch.manual_seed(5)
        cfg = small_config(num_shared_experts=0, capacity_factor=0.5)
        model = FineGrainedMoE(cfg)
        tokens = torch.randn(64, 16)
        _, stats = model(tokens)
        capacity = model.capacity(stats.tokens)
        self.assertEqual(capacity, math.ceil(0.5 * 64 * 2 / 4))
        kept = stats.counts.clamp(max=capacity).sum().item()
        self.assertAlmostEqual(stats.dropped, 1.0 - kept / stats.pairs)
        self.assertGreater(stats.dropped, 0.0)
        self.assertLess(stats.dropped, 1.0)

    def test_capacity_scaling_matches_the_drop_fraction(self):
        torch.manual_seed(6)
        cfg = small_config(num_shared_experts=0, capacity_factor=0.75, scale_dropped_tokens=False)
        plain = FineGrainedMoE(cfg)
        scaled = FineGrainedMoE(cfg.replace(scale_dropped_tokens=True))
        scaled.load_state_dict(plain.state_dict())
        tokens = torch.randn(48, 16)
        a, stats = plain(tokens)
        b, _ = scaled(tokens)
        self.assertGreater(stats.dropped, 0.0)
        live = a.abs().sum(-1) > 0
        ratio = b[live] / a[live]
        expected = 1.0 / (1.0 - stats.dropped)
        self.assertTrue(torch.allclose(ratio, torch.full_like(ratio, expected), atol=1e-4))

    def test_no_capacity_keeps_every_pair(self):
        model = FineGrainedMoE(small_config(capacity_factor=None))
        self.assertIsNone(model.capacity(1000))
        _, stats = model(torch.randn(30, 16))
        self.assertEqual(stats.dropped, 0.0)
        self.assertEqual(int(stats.counts.sum()), stats.pairs)


class BalanceTest(unittest.TestCase):
    def test_bias_update_reduces_load_imbalance(self):
        torch.manual_seed(7)
        model = FineGrainedMoE(
            small_config(hidden_size=8, intermediate_size=8, num_experts=8, top_k=2)
        )
        with torch.no_grad():
            model.router.gate.weight.mul_(0.1)
            model.router.gate.weight[0] += 3.0  # expert 0 is strongly favoured
        tokens = torch.randn(256, 8)
        _, _, before = model.route(tokens)
        # One sign step moves the bias by 0.001, so the 3.0-logit handicap needs a
        # few thousand steps to be cancelled - the rule is intentionally slow.
        for _ in range(4000):
            _, _, stats = model.route(tokens)
            model.update_router_bias(stats.counts)
        _, _, after = model.route(tokens)
        self.assertLess(float(load_imbalance(after.counts)), float(load_imbalance(before.counts)) / 3)
        self.assertLess(float(load_imbalance(after.counts)), 0.1)
        self.assertLess(float(model.router.expert_bias[0]), -3.0)

    def test_bias_update_needs_no_gradient_and_can_be_reset(self):
        model = FineGrainedMoE(small_config(router_bias_rate=0.1))
        bias = model.update_router_bias(torch.tensor([10.0, 2.0, 1.0, 1.0]))
        # target = mean(load) = 3.5, so only the overloaded expert is pushed down.
        self.assertTrue(
            torch.allclose(bias, torch.tensor([-0.1, 0.1, 0.1, 0.1])), f"got {bias}"
        )
        model.reset_router_bias()
        self.assertEqual(int(torch.count_nonzero(model.router.expert_bias)), 0)

    def test_load_imbalance_extremes(self):
        self.assertEqual(float(load_imbalance(torch.tensor([5.0]))), 0.0)
        self.assertEqual(float(load_imbalance(torch.tensor([4.0, 4.0, 4.0, 4.0]))), 0.0)
        self.assertGreater(float(load_imbalance(torch.tensor([16.0, 0.0, 0.0, 0.0]))), 1.5)


class LossTest(unittest.TestCase):
    def test_z_loss_matches_the_formula_in_the_paper(self):
        router = Router(8, 5)
        tokens = torch.randn(7, 8)
        scores = router.scores(tokens)
        manual = torch.logsumexp(scores, dim=-1).pow(2).mean()
        self.assertTrue(torch.allclose(router_z_loss(scores), manual, atol=1e-6))

        model = FineGrainedMoE(small_config(z_loss_coef=0.01))
        batch = torch.randn(7, 16)
        _, stats = model(batch)
        expected = 0.01 * router_z_loss(model.router.scores(batch))
        self.assertTrue(torch.allclose(stats.z_loss, expected, atol=1e-6))

    def test_z_loss_gradient_pulls_logits_towards_zero(self):
        router = Router(4, 3)
        tokens = torch.randn(5, 4)
        torch.manual_seed(11)
        with torch.no_grad():
            router.gate.weight.mul_(20.0)
        router.zero_grad(set_to_none=True)
        router_z_loss(router.scores(tokens)).backward()
        before = router.gate.weight.detach().clone()
        with torch.no_grad():
            router.gate.weight -= 0.01 * router.gate.weight.grad
        self.assertLess(router.gate.weight.abs().sum(), before.abs().sum())


class AccountingTest(unittest.TestCase):
    def test_parameter_and_flop_accounting(self):
        cfg = small_config()
        model = FineGrainedMoE(cfg)
        per_expert = 3 * cfg.hidden_size * cfg.intermediate_size
        self.assertEqual(model.routed_parameters(), 4 * per_expert)
        self.assertEqual(
            model.active_parameters(), 2 * per_expert + per_expert + cfg.hidden_size * 4
        )
        self.assertEqual(model.total_parameters(), 5 * per_expert + cfg.hidden_size * 4)
        self.assertAlmostEqual(model.sparsity(), 0.5)
        self.assertEqual(model.flops_per_token(), moe_flops_per_token(cfg))
        self.assertGreater(dense_flops_per_token(cfg), moe_flops_per_token(cfg))

    def test_flops_formula_matches_the_definition(self):
        cfg = MoEConfig(
            hidden_size=8, intermediate_size=4, num_experts=6, top_k=2, num_shared_experts=1
        )
        self.assertEqual(moe_flops_per_token(cfg), 2 * 2 * 3 * 8 * 4 + 2 * 3 * 8 * 4 + 2 * 8 * 6)
        self.assertEqual(dense_flops_per_token(cfg), 6 * 2 * 3 * 8 * 4 + 2 * 3 * 8 * 4 + 2 * 8 * 6)

    def test_expert_is_a_swiglu_with_the_requested_width(self):
        expert = Expert(16, 24)
        self.assertEqual(expert.intermediate_size, 24)
        out = expert(torch.randn(3, 16))
        self.assertEqual(tuple(out.shape), (3, 16))
        self.assertEqual(sum(p.numel() for p in expert.parameters()), 3 * 16 * 24)


class DtypeTest(unittest.TestCase):
    def test_gradients_reach_every_used_expert_and_the_input(self):
        torch.manual_seed(9)
        model = FineGrainedMoE(small_config())
        tokens = torch.randn(64, 16, requires_grad=True)
        out, stats = model(tokens)
        (out.square().mean() + stats.z_loss).backward()
        self.assertIsNotNone(tokens.grad)
        self.assertGreater(float(tokens.grad.abs().sum()), 0)
        touched = sum(
            1
            for expert in model.experts
            if expert.down_proj.weight.grad is not None
            and float(expert.down_proj.weight.grad.abs().sum()) > 0
        )
        self.assertEqual(touched, model.config.num_experts)

    def test_routing_happens_in_float32_for_bfloat16_inputs(self):
        model = FineGrainedMoE(small_config()).to(torch.bfloat16)
        tokens = torch.randn(5, 16, dtype=torch.bfloat16)
        indices, _, _ = model.route(tokens)
        self.assertEqual(indices.dtype, torch.int64)
        self.assertEqual(model.router.gate.weight.dtype, torch.float32)
        self.assertEqual(model.router.expert_bias.dtype, torch.float32)
        out, _ = model(tokens)
        self.assertEqual(out.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
