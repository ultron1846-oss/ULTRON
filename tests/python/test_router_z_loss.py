"""Router z-loss: the value, the plumbing, and the gradient it produces.

`load_balance_loss` and `router_z_loss` are different instruments and are kept
separate on purpose. The balance loss pushes probability mass toward uniform
routing; the z-loss pushes the router *logits* toward zero magnitude, which keeps
the softmax numerics stable in low precision and stops a few tokens from
dominating the expert budget. Folding one into the other would make a run's
reported numbers impossible to attribute.
"""

from __future__ import annotations

import math
import unittest

import torch

from ultron_core.routing import load_balance_loss, router_z_loss


class ValueTests(unittest.TestCase):
    def test_uniform_logits_cost_log_experts_squared(self):
        logits = torch.zeros(3, 4)
        expected = math.log(4) ** 2
        self.assertAlmostEqual(float(router_z_loss(logits)), expected, places=5)

    def test_a_confident_router_costs_more(self):
        sharp = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
        self.assertGreater(float(router_z_loss(sharp)), float(router_z_loss(torch.zeros(1, 4))))

    def test_matches_a_manual_computation(self):
        logits = torch.randn(6, 4, generator=torch.Generator().manual_seed(17))
        manual = torch.logsumexp(logits, dim=-1).pow(2).mean()
        self.assertAlmostEqual(float(router_z_loss(logits)), float(manual), places=6)

    def test_a_uniform_offset_raises_the_value(self):
        """The logits themselves are squared, so shifting them up is not free."""
        base = torch.randn(8, 4, generator=torch.Generator().manual_seed(7))
        self.assertLess(
            float(router_z_loss(base)), float(router_z_loss(base + 5.0))
        )

    def test_scaling_up_increases_the_value(self):
        base = torch.randn(8, 4, generator=torch.Generator().manual_seed(3))
        self.assertLess(float(router_z_loss(base)), float(router_z_loss(base * 2.0)))

    def test_value_is_a_non_negative_scalar_of_the_right_dtype(self):
        logits = torch.randn(5, 3, generator=torch.Generator().manual_seed(11))
        value = router_z_loss(logits)
        self.assertEqual(value.dim(), 0)
        self.assertGreaterEqual(float(value), 0.0)
        self.assertEqual(value.dtype, torch.float32)

    def test_valid_mask_restricts_the_average_to_live_tokens(self):
        logits = torch.zeros(2, 4)
        logits[1] = torch.tensor([50.0, -50.0, 0.0, 0.0])  # padding would poison it
        mask = torch.tensor([True, False])
        masked = float(router_z_loss(logits, valid_mask=mask))
        self.assertAlmostEqual(masked, math.log(4) ** 2, places=5)

    def test_a_fully_masked_batch_is_refused(self):
        with self.assertRaises(ValueError):
            router_z_loss(torch.zeros(2, 4), valid_mask=torch.zeros(2, dtype=torch.bool))

    def test_malformed_input_is_refused(self):
        with self.assertRaises(ValueError):
            router_z_loss(torch.zeros(4))
        with self.assertRaises(TypeError):
            router_z_loss(torch.zeros(2, 4), valid_mask=torch.ones(3, layout=torch.strided))


class SeparationTests(unittest.TestCase):
    def test_balance_loss_and_z_loss_are_not_the_same_number(self):
        logits = torch.tensor([[10.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]])
        indices = torch.tensor([[0, 1], [0, 1]])
        self.assertNotAlmostEqual(
            float(router_z_loss(logits)),
            float(load_balance_loss(logits, indices)),
            places=3,
        )


class GradientTests(unittest.TestCase):
    def test_z_loss_reaches_the_router_logits(self):
        logits = torch.tensor([[2.0, -1.0, 0.5]], requires_grad=True)
        router_z_loss(logits).backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
