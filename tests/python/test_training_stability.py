"""Tests for the training stabilisers: QK-norm, z-loss, init, clipping, spikes."""

import math
import unittest

import torch
from torch import nn

from ultron_core.attention import RMSNorm
from ultron_core.training_stability import (
    EMAWeights,
    GradientClipper,
    LossSpikeGuard,
    QKNorm,
    StabilityError,
    activation_scale,
    assert_finite_grads,
    broadcast_schedule,
    clip_scale_for_norm,
    constant_schedule,
    cosine_between,
    gradient_noise_scale,
    init_linear,
    init_transformer,
    inverse_sqrt_schedule,
    lm_z_loss,
    logit_softcap,
    nonfinite_grad_names,
    parameter_norm_report,
    residual_std,
    softmax_saturation,
    warmup_cosine,
    wsd_schedule,
)


class ResidualBlock(nn.Module):
    """``x + proj(x)``: the smallest module that shows residual-stream growth."""

    def __init__(self, width: int):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(x)


class TinyDecoder(nn.Module):
    def __init__(self, width: int, vocab: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.norm = RMSNorm(width)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.down_proj = nn.Linear(2 * width, width, bias=False)
        self.up_proj = nn.Linear(width, 2 * width, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        return x + self.o_proj(x) + self.down_proj(self.up_proj(self.norm(x)))


class QKNormTest(unittest.TestCase):
    def test_every_head_has_unit_rms(self):
        torch.manual_seed(0)
        q = torch.randn(2, 4, 5, 8) * 1000.0
        out = QKNorm(8)(q)
        rms = out.detach().pow(2).mean(dim=-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-4))

    def test_attention_logits_are_bounded_by_head_dim(self):
        torch.manual_seed(1)
        dim = 16
        q = torch.randn(3, 6, dim) * 1e3
        k = torch.randn(3, 6, dim) * 1e3
        raw = (q @ k.transpose(-1, -2)).abs().max().item()
        norm = QKNorm(dim)
        bounded = (norm(q) @ norm(k).transpose(-1, -2)).abs().max().item()
        self.assertGreater(raw, 1e6)
        # ||q|| = ||k|| = sqrt(dim) after normalisation, so |q.k| <= head_dim.
        self.assertLessEqual(bounded, dim + 1e-3)

    def test_gain_scales_the_output_and_takes_gradients(self):
        norm = QKNorm(4)
        with torch.no_grad():
            norm.weight.fill_(2.0)
        x = torch.randn(2, 3, 4, requires_grad=True)
        out = norm(x)
        out.sum().backward()
        rms = out.detach().pow(2).mean(-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.full_like(rms, 2.0), atol=1e-4))
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.abs().sum()), 0)
        self.assertIsNotNone(norm.weight.grad)

    def test_wrong_head_dim_is_loud(self):
        with self.assertRaises(StabilityError):
            QKNorm(8)(torch.randn(2, 7))
        with self.assertRaises(StabilityError):
            QKNorm(0)

    def test_forward_both_returns_two_normalised_tensors(self):
        qk = QKNorm(4)
        q, k = qk.forward_both(torch.randn(2, 3, 4) * 10, torch.randn(2, 3, 4))
        self.assertEqual(tuple(q.shape), (2, 3, 4))
        self.assertEqual(tuple(k.shape), (2, 3, 4))


class SoftcapAndZLossTest(unittest.TestCase):
    def test_softcap_bounds_and_is_monotone(self):
        x = torch.tensor([-1e4, -2.0, 0.0, 2.0, 1e4])
        capped = logit_softcap(x, 3.0)
        self.assertLessEqual(capped.abs().max().item(), 3.0)
        self.assertTrue(torch.all(capped[1:] > capped[:-1]))
        self.assertTrue(torch.allclose(logit_softcap(torch.zeros(1), 3.0), torch.zeros(1)))
        with self.assertRaises(StabilityError):
            logit_softcap(x, 0.0)

    def test_z_loss_matches_the_formula(self):
        logits = torch.randn(4, 11)
        manual = torch.logsumexp(logits, dim=-1).pow(2).mean()
        self.assertTrue(torch.allclose(lm_z_loss(logits, coef=1.0), manual, atol=1e-6))
        self.assertTrue(
            torch.allclose(lm_z_loss(logits, coef=2.0), 2.0 * lm_z_loss(logits, coef=1.0), atol=1e-6)
        )
        zeros = torch.zeros(3, 10)
        self.assertAlmostEqual(float(lm_z_loss(zeros)), 1e-4 * math.log(10) ** 2, places=6)

    def test_z_loss_gradient_is_two_log_partition_times_softmax(self):
        torch.manual_seed(12)
        logits = torch.randn(3, 7, requires_grad=True)
        lm_z_loss(logits, coef=1.0).backward()
        partition = torch.logsumexp(logits.detach(), dim=-1, keepdim=True)
        expected = 2.0 * partition * torch.softmax(logits.detach(), dim=-1) / logits.numel() * 7
        self.assertTrue(torch.allclose(logits.grad, expected, atol=1e-6))
        self.assertTrue((logits.grad > 0).all())

    def test_z_loss_rejects_negative_coefficient(self):
        with self.assertRaises(StabilityError):
            lm_z_loss(torch.zeros(2, 3), coef=-1.0)


class InitialisationTest(unittest.TestCase):
    def test_init_linear_has_the_requested_std_and_zero_bias(self):
        torch.manual_seed(2)
        linear = nn.Linear(512, 512)
        init_linear(linear, std=0.02)
        self.assertAlmostEqual(float(linear.weight.detach().std()), 0.02, delta=0.001)
        self.assertEqual(int(torch.count_nonzero(linear.bias)), 0)
        with self.assertRaises(StabilityError):
            init_linear(linear, std=0.0)

    def test_init_transformer_census_and_scaling(self):
        torch.manual_seed(3)
        model = TinyDecoder(width=8, vocab=16)
        census = init_transformer(model, depth=4)
        self.assertEqual(
            census, {"linear": 3, "residual_scaled": 2, "norm": 1, "embedding": 1}
        )
        expected = 0.02 / math.sqrt(2 * 4)
        self.assertAlmostEqual(float(model.o_proj.weight.std()), expected, delta=0.2 * expected)
        self.assertAlmostEqual(float(model.down_proj.weight.std()), expected, delta=0.2 * expected)
        # up_proj feeds the MLP, it does not write the residual stream: unscaled.
        self.assertAlmostEqual(float(model.up_proj.weight.std()), 0.02, delta=0.003)
        self.assertTrue(torch.allclose(model.norm.weight, torch.ones(8)))
        self.assertGreater(int(torch.count_nonzero(model.embed.weight)), 0)

    def test_init_transformer_rejects_impossible_depth(self):
        with self.assertRaises(StabilityError):
            init_transformer(TinyDecoder(8, 4), depth=0)

    def test_residual_stream_growth_is_the_predicted_product(self):
        width = 256
        torch.manual_seed(4)
        plain = nn.Sequential(*[ResidualBlock(width) for _ in range(32)])
        for block in plain:
            init_linear(block.proj, std=0.02)
        torch.manual_seed(5)
        scaled = nn.Sequential(*[ResidualBlock(width) for _ in range(32)])
        for block in scaled:
            init_linear(block.proj, std=0.02, gain=1.0 / math.sqrt(2 * 32))
        tokens = torch.randn(8192, width)
        plain_std = residual_std(plain, tokens)
        scaled_std = residual_std(scaled, tokens)
        predicted = (1.0 + 0.02 ** 2 * width) ** 16
        self.assertAlmostEqual(plain_std, predicted, delta=0.1 * predicted)
        self.assertLess(scaled_std, 1.2)
        self.assertGreater(plain_std, 3 * scaled_std)

    def test_default_torch_init_is_worse_than_scaled_init(self):
        width = 256
        torch.manual_seed(6)
        model = nn.Sequential(*[ResidualBlock(width) for _ in range(32)])
        baseline = residual_std(model, torch.randn(4096, width))
        torch.manual_seed(6)
        tuned = nn.Sequential(*[ResidualBlock(width) for _ in range(32)])
        for block in tuned:
            init_linear(block.proj, std=0.02, gain=1.0 / math.sqrt(2 * 32))
        self.assertGreater(baseline, 20 * residual_std(tuned, torch.randn(4096, width)))


class GradientClipperTest(unittest.TestCase):
    def test_uses_the_documented_coefficient(self):
        a = nn.Parameter(torch.zeros(3, 4))
        b = nn.Parameter(torch.zeros(2, 2))
        a.grad = torch.full_like(a, 3.0)  # norm 3*sqrt(12)
        b.grad = torch.ones_like(b)  # norm 2
        clipper = GradientClipper(max_norm=1.0, history_size=2)
        report = clipper.clip([a, b])
        total = math.sqrt(9 * 12 + 4)
        self.assertAlmostEqual(report.total_norm, total, places=5)
        self.assertAlmostEqual(report.coefficient, 1 / total, places=6)
        self.assertTrue(report.clipped)
        self.assertAlmostEqual(report.post_clip_norm, 1.0, places=5)
        after = torch.cat([a.grad.reshape(-1), b.grad.reshape(-1)]).norm()
        self.assertAlmostEqual(float(after), 1.0, places=5)
        self.assertEqual(len(clipper.history), 1)
        self.assertAlmostEqual(clipper.history[0], total, places=5)
        self.assertEqual(clipper.clip_count, 1)

    def test_leaves_small_gradients_alone(self):
        a = nn.Parameter(torch.zeros(2))
        a.grad = torch.full_like(a, 0.1)
        report = GradientClipper(max_norm=10.0).clip([a])
        self.assertEqual(report.coefficient, 1.0)
        self.assertFalse(report.clipped)
        self.assertTrue(torch.allclose(a.grad, torch.full_like(a, 0.1)))
        self.assertEqual(GradientClipper(max_norm=10.0).clip_count, 0)

    def test_skips_parameters_without_grads(self):
        a = nn.Parameter(torch.zeros(2))
        b = nn.Parameter(torch.zeros(2))
        a.grad = torch.ones_like(a)
        report = GradientClipper(max_norm=10.0).clip([a, b])
        self.assertAlmostEqual(report.total_norm, math.sqrt(2), places=6)

    def test_scale_helper_and_validation(self):
        self.assertAlmostEqual(clip_scale_for_norm(5.0, 1.0), 0.2)
        self.assertEqual(clip_scale_for_norm(0.5, 1.0), 1.0)
        self.assertEqual(clip_scale_for_norm(0.0, 1.0), 1.0)
        with self.assertRaises(StabilityError):
            clip_scale_for_norm(1.0, 0.0)

    def test_nonfinite_gradients_are_found_by_name(self):
        model = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 2))
        model(torch.randn(4, 3)).sum().backward()
        self.assertEqual(nonfinite_grad_names(model), [])
        assert_finite_grads(model)
        model[1].weight.grad[0, 0] = float("nan")
        self.assertEqual(nonfinite_grad_names(model), ["1.weight"])
        with self.assertRaises(StabilityError):
            assert_finite_grads(model)


class LossSpikeGuardTest(unittest.TestCase):
    def test_arms_only_after_the_minimum_history(self):
        guard = LossSpikeGuard(window=10, factor=1.5, min_history=3)
        self.assertFalse(guard.observe(100.0))
        self.assertFalse(guard.observe(2.0))
        self.assertFalse(guard.observe(2.0))
        # Now the median is 2.0, so a 5x spike has to be caught.
        self.assertTrue(guard.observe(10.0))
        self.assertEqual(guard.skipped, 1)

    def test_does_not_condemn_a_recovering_run(self):
        guard = LossSpikeGuard(window=20, factor=1.2, min_history=5)
        for _ in range(5):
            guard.observe(1.0)
        self.assertTrue(guard.observe(3.0))
        self.assertFalse(guard.observe(1.0))
        self.assertEqual(guard.state.consecutive, 0)

    def test_caps_consecutive_skips(self):
        guard = LossSpikeGuard(window=10, factor=1.2, min_history=2, max_consecutive=2)
        guard.observe(1.0)
        guard.observe(1.0)
        self.assertTrue(guard.observe(5.0))
        self.assertTrue(guard.observe(5.0))
        # The third consecutive spike has to be taken: the guard must not stall.
        self.assertFalse(guard.observe(5.0))

    def test_skips_non_finite_losses_and_can_reset(self):
        guard = LossSpikeGuard()
        self.assertTrue(guard.observe(float("nan")))
        self.assertTrue(guard.observe(float("inf")))
        self.assertEqual(guard.skipped, 2)
        guard.reset()
        self.assertEqual(guard.skipped, 0)
        self.assertEqual(guard.state.observed, 0)

    def test_validates_configuration(self):
        with self.assertRaises(StabilityError):
            LossSpikeGuard(window=0)
        with self.assertRaises(StabilityError):
            LossSpikeGuard(factor=1.0)
        with self.assertRaises(StabilityError):
            LossSpikeGuard(min_history=0)


class EMAWeightsTest(unittest.TestCase):
    def test_matches_the_recursion(self):
        model = nn.Linear(2, 2, bias=False)
        ema = EMAWeights(model, decay=0.9)
        with torch.no_grad():
            model.weight.fill_(1.0)
        expected = ema.shadow["weight"].clone()
        for value in (2.0, 3.0, 4.0):
            with torch.no_grad():
                model.weight.fill_(value)
            expected = expected * 0.9 + value * 0.1
            ema.update(model)
        self.assertTrue(torch.allclose(ema.shadow["weight"], expected, atol=1e-6))
        self.assertEqual(ema.updates, 3)

    def test_swap_installs_and_restores_weights(self):
        model = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.fill_(5.0)
        ema = EMAWeights(model, decay=0.5)
        with torch.no_grad():
            model.weight.fill_(0.0)
        ema.update(model)  # shadow = 2.5
        before = model.weight.detach().clone()
        with ema.swapped_into(model) as evaluated:
            self.assertTrue(torch.allclose(evaluated.weight, torch.full((2, 2), 2.5), atol=1e-6))
        self.assertTrue(torch.allclose(model.weight, before))

    def test_copy_to_sets_the_averaged_weights(self):
        model = nn.Linear(2, 2, bias=False)
        ema = EMAWeights(model, decay=0.0 + 1e-6)
        with torch.no_grad():
            model.weight.fill_(3.0)
        ema.update(model)
        with torch.no_grad():
            model.weight.fill_(0.0)
        ema.copy_to(model)
        self.assertTrue(torch.allclose(model.weight, torch.full((2, 2), 3.0), atol=1e-3))

    def test_rejects_bad_decay(self):
        with self.assertRaises(StabilityError):
            EMAWeights(nn.Linear(2, 2), decay=1.0)


class ScheduleTest(unittest.TestCase):
    def test_warmup_cosine_shape(self):
        peak, warmup, total = 1.0, 10, 110
        self.assertEqual(warmup_cosine(0, warmup, total), 0.0)
        self.assertAlmostEqual(warmup_cosine(warmup, warmup, total), peak)
        self.assertAlmostEqual(warmup_cosine(total, warmup, total), 0.1)
        values = [warmup_cosine(s, warmup, total) for s in range(warmup, total + 1)]
        for a, b in zip(values, values[1:]):
            self.assertLessEqual(b, a + 1e-12)

    def test_warmup_cosine_argument_checks(self):
        with self.assertRaises(StabilityError):
            warmup_cosine(1, 10, 5)
        with self.assertRaises(StabilityError):
            warmup_cosine(1, 0, 0)
        with self.assertRaises(StabilityError):
            warmup_cosine(1, 1, 10, min_ratio=2.0)

    def test_wsd_holds_then_decays(self):
        peak, warmup, stable, total = 2.0, 5, 20, 100
        self.assertEqual(wsd_schedule(0, warmup, stable, total, peak), 0.0)
        self.assertAlmostEqual(wsd_schedule(warmup, warmup, stable, total, peak), peak)
        self.assertAlmostEqual(wsd_schedule(total // 2, warmup, stable, total, peak), peak)
        self.assertAlmostEqual(wsd_schedule(total, warmup, stable, total, peak), 0.0)
        mid = wsd_schedule(total - 1, warmup, stable, total, peak)
        self.assertGreater(mid, 0.0)
        self.assertLess(mid, peak)

    def test_wsd_decay_shapes_are_ordered(self):
        args = dict(warmup_steps=1, stable_steps=10, total_steps=100, peak=1.0)
        linear = wsd_schedule(93, shape="linear", **args)
        cosine = wsd_schedule(93, shape="cosine", **args)
        exponential = wsd_schedule(93, shape="exponential", **args)
        # progress = (93 - 90) / (100 - 90) = 0.3
        self.assertAlmostEqual(linear, 0.7)
        self.assertAlmostEqual(cosine, 0.5 * (1 + math.cos(0.3 * math.pi)))
        self.assertLess(exponential, linear)
        self.assertLess(linear, cosine)
        with self.assertRaises(StabilityError):
            wsd_schedule(1, shape="bogus", **args)

    def test_wsd_without_a_stable_phase_decays_immediately(self):
        value = wsd_schedule(50, warmup_steps=10, stable_steps=0, total_steps=100, shape="linear")
        # progress = (50 - 10) / (100 - 10)
        self.assertAlmostEqual(value, 1.0 - 40 / 90, places=3)

    def test_inverse_sqrt_halves_every_four_x(self):
        warmup = 100
        self.assertAlmostEqual(inverse_sqrt_schedule(warmup, warmup), 1.0)
        self.assertAlmostEqual(inverse_sqrt_schedule(4 * warmup, warmup), 0.5, places=6)
        self.assertAlmostEqual(inverse_sqrt_schedule(10 ** 6, warmup, min_ratio=0.2), 0.2)
        with self.assertRaises(StabilityError):
            inverse_sqrt_schedule(10, 0)

    def test_constant_schedule_warmup_then_flat(self):
        self.assertEqual(constant_schedule(0, 10), 0.0)
        self.assertAlmostEqual(constant_schedule(5, 10), 0.5)
        self.assertAlmostEqual(constant_schedule(500, 10), 1.0)

    def test_broadcast_schedule_rules(self):
        self.assertIsNone(broadcast_schedule(None, 5))
        self.assertEqual(broadcast_schedule([0.5], 3), [0.5, 0.5, 0.5])
        self.assertEqual(broadcast_schedule([0.1, 0.2, 0.3], 3), [0.1, 0.2, 0.3])
        with self.assertRaises(StabilityError):
            broadcast_schedule([0.1, 0.2], 3)
        with self.assertRaises(StabilityError):
            broadcast_schedule([], 3)


class DiagnosticsTest(unittest.TestCase):
    def test_softmax_saturation_extremes(self):
        flat = torch.zeros(4, 8)
        self.assertAlmostEqual(softmax_saturation(flat), 1 / 8, places=6)
        sharp = torch.zeros(4, 8)
        sharp[:, 0] = 50.0
        self.assertGreater(softmax_saturation(sharp), 0.99)

    def test_parameter_and_activation_scales(self):
        model = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            model.weight.fill_(3.0)
        report = parameter_norm_report(model)
        self.assertAlmostEqual(report["weight"], 3.0 * math.sqrt(8), places=5)
        x = torch.full((2, 2), 2.0)
        self.assertAlmostEqual(activation_scale(x), 2.0, places=6)

    def test_cosine_and_normalisation_ignore_scale(self):
        a = torch.tensor([1.0, 2.0, 3.0])
        self.assertAlmostEqual(cosine_between(a, a * 10), 1.0, places=6)
        self.assertAlmostEqual(cosine_between(a, -a), -1.0, places=6)
        self.assertLess(cosine_between(a, torch.tensor([1.0, 0.0, 0.0])), 1.0)
        with self.assertRaises(StabilityError):
            cosine_between(a, torch.tensor([1.0, 2.0]))

    def test_gradient_noise_scale_separates_spread_from_spiky(self):
        spread = torch.ones(100)
        spiky = torch.zeros(100)
        spiky[0] = 10.0
        # ||g||^2 / ||g||_1 equals the value itself for a one-hot gradient.
        self.assertAlmostEqual(gradient_noise_scale(spiky), 10.0, places=6)
        self.assertAlmostEqual(gradient_noise_scale(spread), 1.0, places=6)
        self.assertEqual(gradient_noise_scale(torch.zeros(4)), 0.0)


if __name__ == "__main__":
    unittest.main()
