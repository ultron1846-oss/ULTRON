"""Sampling must be a policy you can state, replay, and measure.

The interesting properties are not "it feels random": they are that greedy stays
greedy, that a seed replays exactly, that truncation never empties the
distribution, and that the empirical draw frequency matches the declared
probabilities.
"""

from __future__ import annotations

import math
import unittest

import torch

from ultron_core.sampling import (
    Sampler,
    SamplingParams,
    apply_top_k,
    apply_top_p,
    entropy,
    probabilities,
)

LOGITS = torch.tensor([3.0, 1.0, 0.5, -2.0, 0.0])


class SamplingParamsTests(unittest.TestCase):
    def test_defaults_are_greedy_and_deterministic(self):
        params = SamplingParams()
        self.assertTrue(params.greedy)
        self.assertEqual(params.describe()["mode"], "greedy")

    def test_non_greedy_policy_is_described_as_sampling(self):
        params = SamplingParams(temperature=0.7, top_k=10, top_p=0.9, seed=3)
        described = params.describe()
        self.assertEqual(described["mode"], "sample")
        self.assertEqual(described["seed"], 3)

    def test_invalid_values_are_rejected(self):
        for kwargs in (
            {"temperature": -1.0},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"top_p": 1.5},
            {"top_p": -0.1},
            {"top_k": -1},
            {"seed": -2},
            {"temperature": True},
            {"top_k": 2.5},
            {"top_p": "high"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    SamplingParams(**kwargs)


class DistributionTests(unittest.TestCase):
    def test_greedy_distribution_is_a_point_mass_on_the_argmax(self):
        probs = probabilities(LOGITS, SamplingParams())
        self.assertEqual(int(torch.argmax(probs)), 0)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)
        self.assertEqual(entropy(probs), 0.0)

    def test_temperature_controls_spread(self):
        cold = entropy(probabilities(LOGITS, SamplingParams(temperature=0.5)))
        warm = entropy(probabilities(LOGITS, SamplingParams(temperature=2.0)))
        self.assertLess(cold, warm)
        self.assertLess(warm, math.log(LOGITS.numel()))

    def test_top_k_restricts_support(self):
        probs = probabilities(LOGITS, SamplingParams(temperature=1.0, top_k=2))
        support = set(torch.nonzero(probs > 0).flatten().tolist())
        self.assertEqual(support, {0, 1})
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)

    def test_top_k_larger_than_vocabulary_is_a_no_op(self):
        self.assertTrue(torch.equal(apply_top_k(LOGITS, 99), LOGITS))
        self.assertTrue(torch.equal(apply_top_k(LOGITS, 0), LOGITS))

    def test_top_p_keeps_the_nucleus_and_never_empties_it(self):
        kept = apply_top_p(LOGITS, 0.5)
        survivors = torch.nonzero(torch.isfinite(kept)).flatten().tolist()
        self.assertEqual(survivors, [0])
        # A threshold of zero still keeps the best token: no empty distribution.
        self.assertEqual(int(torch.nonzero(torch.isfinite(apply_top_p(LOGITS, 0.0))).numel()), 1)
        # 1.0 disables truncation.
        self.assertTrue(torch.equal(apply_top_p(LOGITS, 1.0), LOGITS))

    def test_top_p_keeps_running_mass_to_the_threshold(self):
        logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
        kept = apply_top_p(logits, 0.8)
        survivors = torch.nonzero(torch.isfinite(kept)).flatten().tolist()
        # 0.5 + 0.3 = 0.8 reaches the threshold; the 0.15 token is dropped.
        self.assertEqual(survivors, [0, 1])

    def test_entropy_rejects_invalid_vectors(self):
        with self.assertRaises(ValueError):
            entropy(torch.tensor([0.5, 0.2]))
        with self.assertRaises(ValueError):
            entropy(torch.tensor([1.5, -0.5]))
        with self.assertRaises(ValueError):
            entropy(torch.tensor([[1.0]]))

    def test_logits_are_validated(self):
        with self.assertRaises(TypeError):
            probabilities([1.0, 2.0], SamplingParams())
        with self.assertRaises(ValueError):
            probabilities(torch.empty(0), SamplingParams())
        with self.assertRaises(ValueError):
            probabilities(torch.tensor([1.0, float("nan")]), SamplingParams())


class SamplerTests(unittest.TestCase):
    def test_greedy_sampler_is_argmax_and_counts_draws(self):
        sampler = Sampler(SamplingParams())
        draws = [sampler.next_token(LOGITS) for _ in range(5)]
        self.assertEqual(draws, [0] * 5)
        self.assertEqual(sampler.draws, 5)
        self.assertTrue(sampler.describe()["reproducible"])

    def test_seeded_sampler_replays_exactly(self):
        params = SamplingParams(temperature=1.0, seed=1234)
        first, second = Sampler(params), Sampler(params)
        self.assertEqual(
            [first.next_token(LOGITS) for _ in range(30)],
            [second.next_token(LOGITS) for _ in range(30)],
        )

    def test_different_seeds_diverge(self):
        first = Sampler(SamplingParams(temperature=1.0, seed=1))
        second = Sampler(SamplingParams(temperature=1.0, seed=2))
        self.assertNotEqual(
            [first.next_token(LOGITS) for _ in range(40)],
            [second.next_token(LOGITS) for _ in range(40)],
        )

    def test_unseeded_sampler_does_not_claim_reproducibility(self):
        sampler = Sampler(SamplingParams(temperature=1.0))
        self.assertFalse(sampler.describe()["reproducible"])

    def test_empirical_frequency_matches_declared_probabilities(self):
        params = SamplingParams(temperature=1.0, seed=7)
        expected = probabilities(LOGITS, params)
        sampler = Sampler(params)
        draws = 4000
        counts = torch.zeros_like(expected)
        for _ in range(draws):
            counts[sampler.next_token(LOGITS)] += 1
        observed = counts / draws
        torch.testing.assert_close(observed, expected, rtol=0.15, atol=0.02)

    def test_top_k_one_is_greedy(self):
        params = SamplingParams(temperature=2.0, top_k=1, seed=5)
        tokens = {Sampler(params).next_token(LOGITS) for _ in range(20)}
        self.assertEqual(tokens, {0})

    def test_sampler_rejects_a_foreign_policy_object(self):
        with self.assertRaises(TypeError):
            Sampler({"temperature": 0.5})
        with self.assertRaises(ValueError):
            Sampler(SamplingParams()).next_token(torch.tensor([1.0, -float("inf")]))

    def test_batched_row_logits_are_accepted(self):
        sampler = Sampler(SamplingParams())
        self.assertEqual(sampler.next_token(LOGITS.unsqueeze(0)), 0)


if __name__ == "__main__":
    unittest.main()
