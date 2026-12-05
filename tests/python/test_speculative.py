"""Tests for speculative decoding: exactness, call counts, and the arithmetic."""

import math
import unittest
from collections import Counter

import torch

from ultron_core.speculative import (
    RoundRecord,
    SpeculativeConfig,
    SpeculativeDecoder,
    SpeculativeError,
    Trace,
    acceptance_rate,
    average_log_ratio,
    distribution_entropy,
    draft_from,
    expected_speedup,
    expected_tokens_per_round,
    greedy_baseline_calls,
    residual_distribution,
    speculative_sample,
    table_target,
    theoretical_acceptance_from_entropy,
    tree_attention_mask,
    verify_prefix,
)


def table(seed: int, size: int = 6) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(size, size, generator=generator)


class ConfigTest(unittest.TestCase):
    def test_rejects_impossible_values(self):
        for kwargs in ({"draft_tokens": 0}, {"temperature": 0.0}, {"max_rounds": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(SpeculativeError):
                    SpeculativeConfig(**kwargs)

    def test_defaults_are_greedy_with_four_drafts(self):
        config = SpeculativeConfig()
        self.assertEqual(config.draft_tokens, 4)
        self.assertTrue(config.greedy)


class AcceptanceTest(unittest.TestCase):
    def test_identical_distributions_accept_always(self):
        probs = torch.tensor([0.1, 0.2, 0.7])
        self.assertAlmostEqual(acceptance_rate(probs, probs), 1.0, places=6)

    def test_disjoint_distributions_accept_never(self):
        draft = torch.tensor([1.0, 0.0])
        target = torch.tensor([0.0, 1.0])
        self.assertAlmostEqual(acceptance_rate(draft, target), 0.0, places=6)

    def test_acceptance_is_one_minus_total_variation(self):
        draft = torch.tensor([0.5, 0.3, 0.2])
        target = torch.tensor([0.2, 0.3, 0.5])
        tvd = 0.5 * (draft - target).abs().sum()
        self.assertAlmostEqual(acceptance_rate(draft, target), 1.0 - float(tvd), places=6)

    def test_rejects_malformed_distributions(self):
        with self.assertRaises(SpeculativeError):
            acceptance_rate(torch.tensor([-0.5, 1.5]), torch.tensor([0.5, 0.5]))
        with self.assertRaises(SpeculativeError):
            acceptance_rate(torch.tensor([0.0, 0.0]), torch.tensor([0.5, 0.5]))
        with self.assertRaises(SpeculativeError):
            acceptance_rate(torch.tensor([1.0]), torch.tensor([0.5, 0.5]))

    def test_normalises_unnormalised_input(self):
        self.assertAlmostEqual(
            acceptance_rate(torch.tensor([2.0, 2.0]), torch.tensor([1.0, 1.0])), 1.0, places=6
        )


class ArithmeticTest(unittest.TestCase):
    def test_tokens_per_round_extremes(self):
        self.assertAlmostEqual(expected_tokens_per_round(0.0, 4), 1.0)
        self.assertAlmostEqual(expected_tokens_per_round(1.0, 4), 5.0)
        self.assertAlmostEqual(expected_tokens_per_round(0.8, 4), 3.3616, places=4)
        self.assertAlmostEqual(expected_tokens_per_round(0.5, 1), 1.5, places=6)

    def test_tokens_per_round_is_monotone_in_alpha(self):
        values = [expected_tokens_per_round(a / 10, 4) for a in range(11)]
        for low, high in zip(values, values[1:]):
            self.assertLess(low, high)

    def test_speedup_accounts_for_the_draft_cost(self):
        # Perfect acceptance, zero-cost draft: the full k+1 advantage.
        self.assertAlmostEqual(expected_speedup(1.0, 4, 0.0), 5.0)
        # Perfect acceptance, a draft as expensive as the target: no win at all.
        self.assertAlmostEqual(expected_speedup(1.0, 4, 1.0), 1.0)
        self.assertAlmostEqual(expected_speedup(0.8, 4, 0.1), 3.3616 / 1.4, places=4)
        self.assertAlmostEqual(expected_speedup(0.0, 4, 0.0), 1.0)

    def test_arithmetic_argument_checks(self):
        with self.assertRaises(SpeculativeError):
            expected_tokens_per_round(0.5, 0)
        with self.assertRaises(SpeculativeError):
            expected_tokens_per_round(1.5, 2)
        with self.assertRaises(SpeculativeError):
            expected_speedup(0.5, 2, -0.1)
        with self.assertRaises(SpeculativeError):
            greedy_baseline_calls(-1)

    def test_baseline_calls_is_one_per_token(self):
        self.assertEqual(greedy_baseline_calls(37), 37)
        self.assertEqual(greedy_baseline_calls(0), 0)


class ResidualTest(unittest.TestCase):
    def test_residual_is_the_normalised_positive_part(self):
        target = torch.tensor([0.7, 0.2, 0.1])
        draft = torch.tensor([0.1, 0.3, 0.6])
        expected = torch.tensor([0.6, 0.0, 0.0])
        expected = expected / expected.sum()
        self.assertTrue(torch.allclose(residual_distribution(target, draft), expected, atol=1e-6))

    def test_residual_falls_back_to_target_when_draft_dominates(self):
        target = torch.tensor([0.5, 0.5])
        draft = torch.tensor([0.6, 0.6])
        self.assertTrue(torch.allclose(residual_distribution(target, draft), target, atol=1e-6))

    def test_residual_rows_sum_to_one(self):
        target = torch.rand(4, 5)
        draft = torch.rand(4, 5)
        residual = residual_distribution(target, draft)
        self.assertTrue(torch.allclose(residual.sum(-1), torch.ones(4), atol=1e-6))


class SamplingTest(unittest.TestCase):
    def test_sampling_reproduces_the_target_distribution(self):
        target = torch.tensor([0.2, 0.8])
        draft = torch.tensor([0.6, 0.4])
        generator = torch.Generator().manual_seed(1)
        counts = Counter(speculative_sample(draft, target, generator)[0] for _ in range(20000))
        self.assertAlmostEqual(counts[0] / 20000, 0.2, delta=0.02)

    def test_identical_distributions_never_reject(self):
        probs = torch.tensor([0.25, 0.25, 0.5])
        generator = torch.Generator().manual_seed(2)
        accepted = [speculative_sample(probs, probs, generator)[1] for _ in range(200)]
        self.assertTrue(all(accepted))

    def test_rejection_probability_matches_the_ratio(self):
        target = torch.tensor([0.5, 0.5])
        draft = torch.tensor([0.9, 0.1])
        generator = torch.Generator().manual_seed(3)
        accepted = sum(speculative_sample(draft, target, generator)[1] for _ in range(4000))
        # Acceptance per token is min(1, p/q): 0.5556 for token 0, 1.0 for token 1,
        # weighted by the draft's own proposal probabilities 0.9 and 0.1.
        self.assertAlmostEqual(accepted / 4000, 0.9 * (0.5 / 0.9) + 0.1, delta=0.03)


class VerifyTest(unittest.TestCase):
    def test_counts_the_matching_prefix(self):
        logits = torch.tensor([[0.0, 5.0], [5.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
        self.assertEqual(verify_prefix([1, 0, 1], logits), 2)
        self.assertEqual(verify_prefix([0, 0, 1], logits), 0)
        self.assertEqual(verify_prefix([1, 0, 0], logits), 3)

    def test_requires_the_bonus_row(self):
        with self.assertRaises(SpeculativeError):
            verify_prefix([1, 0], torch.zeros(2, 3))


class TreeMaskTest(unittest.TestCase):
    def test_siblings_are_isolated_and_ancestors_visible(self):
        mask = tree_attention_mask([-1, 0, -1], prefix_length=2)
        self.assertEqual(tuple(mask.shape), (5, 5))
        # Both roots see the whole prompt and themselves.
        self.assertTrue(mask[2, :2].all())
        self.assertTrue(mask[2, 2])
        self.assertFalse(mask[2, 4])
        # The child sees the prompt, its parent and itself, never the sibling.
        self.assertTrue(mask[3, :2].all())
        self.assertTrue(mask[3, 2])
        self.assertTrue(mask[3, 3])
        self.assertFalse(mask[3, 4])

    def test_prefix_positions_only_see_the_prefix(self):
        mask = tree_attention_mask([-1, -1], prefix_length=3)
        self.assertTrue(mask[:3, :3].all())
        self.assertFalse(mask[:3, 3:].any())

    def test_handles_a_cycle_without_hanging(self):
        mask = tree_attention_mask([1, 0], prefix_length=1)
        self.assertEqual(tuple(mask.shape), (3, 3))
        self.assertTrue(mask[1, 1] and mask[1, 2])
        self.assertTrue(mask[2, 1] and mask[2, 2])


class DecoderTest(unittest.TestCase):
    def test_greedy_speculation_reproduces_sequential_decoding(self):
        weights = table(0)
        decoder = SpeculativeDecoder(
            table_target(weights), draft_from(weights, temperature=1.0),
            SpeculativeConfig(draft_tokens=4, greedy=True),
        )
        speculative = decoder.generate([1, 2, 3], 12)
        sequential = decoder.sequential_generate([1, 2, 3], 12)
        self.assertEqual(speculative, sequential)

    def test_an_exact_draft_accepts_every_token(self):
        weights = table(1)
        decoder = SpeculativeDecoder(
            table_target(weights), draft_from(weights), SpeculativeConfig(draft_tokens=4)
        )
        decoder.generate([0, 1], 8)
        self.assertAlmostEqual(decoder.stats.acceptance_rate, 1.0, places=6)
        self.assertAlmostEqual(decoder.stats.tokens_per_target_call, 5.0, places=6)

    def test_speculation_uses_fewer_target_forwards_than_tokens(self):
        weights = table(2)
        decoder = SpeculativeDecoder(
            table_target(weights), draft_from(weights), SpeculativeConfig(draft_tokens=4)
        )
        tokens = decoder.generate([0], 12)
        self.assertLessEqual(decoder.stats.target_calls, math.ceil(len(tokens) / 4))
        decoder.reset_stats()
        decoder.sequential_generate([0], 12)
        self.assertEqual(decoder.stats.target_calls, 12)

    def test_a_bad_draft_still_produces_the_target_tokens(self):
        weights = table(3)
        decoder = SpeculativeDecoder(
            table_target(weights), draft_from(weights, temperature=0.05),
            SpeculativeConfig(draft_tokens=3, greedy=True),
        )
        speculative = decoder.generate([2, 2], 9)
        sequential = decoder.sequential_generate([2, 2], 9)
        self.assertEqual(speculative, sequential)

    def test_sampled_mode_matches_the_target_distribution(self):
        weights = table(4)
        decoder = SpeculativeDecoder(
            table_target(weights), draft_from(weights), SpeculativeConfig(draft_tokens=3, greedy=False)
        )
        tokens = decoder.generate([0, 1], 10)
        self.assertEqual(len(tokens), 10)
        # An exact draft accepts everything, so the round reports a full draft.
        self.assertAlmostEqual(decoder.stats.acceptance_rate, 1.0, places=6)

    def test_max_new_tokens_and_round_limits(self):
        weights = table(5)
        decoder = SpeculativeDecoder(table_target(weights), draft_from(weights))
        self.assertEqual(len(decoder.generate([0], 0)), 0)
        with self.assertRaises(SpeculativeError):
            decoder.generate([0], -1)

        limited = SpeculativeDecoder(
            table_target(weights), draft_from(weights), SpeculativeConfig(draft_tokens=4, max_rounds=1)
        )
        self.assertEqual(len(limited.generate([0], 100)), 5)

    def test_stats_report_is_consistent(self):
        weights = table(6)
        decoder = SpeculativeDecoder(table_target(weights), draft_from(weights))
        decoder.generate([1], 6)
        stats = decoder.stats.as_dict()
        self.assertEqual(stats["rounds"] * 4, stats["draft_tokens"])
        self.assertAlmostEqual(stats["accepted"] / stats["draft_tokens"], stats["acceptance_rate"])
        self.assertGreater(stats["tokens_per_target_call"], 1.0)


class FixtureModelTest(unittest.TestCase):
    def test_table_target_predicts_from_the_last_token(self):
        weights = table(7)
        logits = table_target(weights)(torch.tensor([0, 3, 5]))
        self.assertEqual(tuple(logits.shape), (3, 6))
        # No shift: position i depends on token i, so nothing after it leaks in.
        self.assertTrue(torch.allclose(logits[-1], weights[5]))
        self.assertTrue(torch.allclose(logits[0], weights[0]))

    def test_draft_temperature_changes_the_distribution(self):
        weights = table(8)
        ids = torch.tensor([1, 2])
        sharp = torch.softmax(draft_from(weights, temperature=0.5)(ids)[-1], dim=-1)
        soft = torch.softmax(draft_from(weights, temperature=2.0)(ids)[-1], dim=-1)
        self.assertGreater(float(sharp.max()), float(soft.max()))
        with self.assertRaises(SpeculativeError):
            draft_from(weights, temperature=0.0)


class DiagnosticsTest(unittest.TestCase):
    def test_average_log_ratio_sign(self):
        target = torch.tensor([0.2, 0.8])
        draft = torch.tensor([0.6, 0.4])
        self.assertLess(average_log_ratio(draft, target), 0.0)
        self.assertGreater(average_log_ratio(target, draft), 0.0)
        self.assertAlmostEqual(average_log_ratio(target, target), 0.0, places=5)

    def test_entropy_extremes(self):
        uniform = torch.full((2, 4), 0.25)
        self.assertAlmostEqual(distribution_entropy(uniform), math.log(4), places=6)
        point = torch.tensor([1.0, 0.0, 0.0])
        self.assertAlmostEqual(distribution_entropy(point), 0.0, places=5)

    def test_entropy_bound_is_sane(self):
        self.assertAlmostEqual(theoretical_acceptance_from_entropy(1.0, 1.0), 1.0)
        bound = theoretical_acceptance_from_entropy(0.1, 2.0)
        self.assertGreaterEqual(bound, 0.0)
        self.assertLess(bound, 1.0)
        with self.assertRaises(SpeculativeError):
            theoretical_acceptance_from_entropy(-1.0, 1.0)


class TraceTest(unittest.TestCase):
    def test_aggregates_rounds(self):
        trace = Trace()
        trace.add(emitted=3, accepted=2, drafted=4)
        trace.add(emitted=1, accepted=0, drafted=4)
        self.assertEqual(trace.tokens, 4)
        self.assertEqual(trace.target_calls, 2)
        self.assertAlmostEqual(trace.acceptance_rate, 0.25)
        self.assertAlmostEqual(trace.tokens_per_call, 2.0)
        self.assertEqual(RoundRecord(emitted=5).efficiency, 5.0)

    def test_empty_trace_reports_zero(self):
        trace = Trace()
        self.assertEqual(trace.tokens, 0)
        self.assertEqual(trace.acceptance_rate, 0.0)
        self.assertEqual(trace.tokens_per_call, 0.0)


if __name__ == "__main__":
    unittest.main()
