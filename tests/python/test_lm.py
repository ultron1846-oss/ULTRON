"""Tests for the assembled language model: wiring, causality, caching, generation."""

import math
import unittest

import torch
import torch.nn.functional as F

from ultron_core.lm import (
    LMConfig,
    LMError,
    UltronLM,
    bits_per_token,
    perplexity,
    token_accuracy,
)


def small_config(**overrides):
    values = dict(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
                  num_kv_heads=2, context=16)
    values.update(overrides)
    return LMConfig(**values)


class ConfigTest(unittest.TestCase):
    def test_rejects_impossible_shapes(self):
        for overrides in (
            dict(vocab_size=0),
            dict(hidden_size=0),
            dict(num_layers=0),
            dict(hidden_size=30, num_heads=4),
            dict(num_heads=4, num_kv_heads=3),
            dict(context=1),
            dict(init_std=0.0),
            dict(z_loss_coef=-1.0),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(LMError):
                    small_config(**overrides)

    def test_as_dict_round_trips(self):
        config = small_config()
        self.assertEqual(LMConfig(**config.as_dict()), config)


class WiringTest(unittest.TestCase):
    def setUp(self):
        self.model = UltronLM(small_config(), seed=0)

    def test_parameter_count_matches_the_formula(self):
        config = self.model.config
        hidden = config.hidden_size
        head_dim = hidden // config.num_heads
        intermediate = self.model.stack.blocks[0].feed_forward.intermediate_size
        block = (
            2 * hidden * hidden                          # q and o projections
            + 2 * hidden * config.num_kv_heads * head_dim  # k and v projections
            + 3 * hidden * intermediate                  # swiglu
            + 2 * hidden                                 # block norms
            + 2 * head_dim                               # qk norms
        )
        expected = (
            config.vocab_size * hidden                   # embedding (the head is tied)
            + config.num_layers * block
            + hidden                                     # final norm
        )
        self.assertEqual(self.model.parameter_count(), expected)

    def test_tied_head_is_not_counted_twice(self):
        tied = self.model.parameter_count()
        untied = UltronLM(small_config(tied_embeddings=False), seed=0).parameter_count()
        self.assertEqual(untied - tied, self.model.config.vocab_size * self.model.config.hidden_size)

    def test_report_covers_every_bucket(self):
        report = self.model.parameter_report()
        self.assertEqual(report["head"], 0)
        self.assertEqual(report["unique"], report["embedding"] + report["stack"])

    def test_logits_shape_and_loss_against_manual_cross_entropy(self):
        tokens = torch.randint(0, 64, (2, 8))
        logits, loss = self.model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 8, 64))
        manual = F.cross_entropy(logits.reshape(-1, 64), tokens.reshape(-1))
        self.assertAlmostEqual(float(loss), float(manual), places=5)

    def test_z_loss_is_added_when_configured(self):
        plain = UltronLM(small_config(), seed=0)
        with_z = UltronLM(small_config(z_loss_coef=1e-3), seed=0)
        tokens = torch.randint(0, 64, (2, 8))
        _, plain_loss = plain(tokens, tokens)
        _, z_loss = with_z(tokens, tokens)
        self.assertGreater(float(z_loss), float(plain_loss))

    def test_ignore_index_is_honoured(self):
        tokens = torch.randint(0, 64, (1, 6))
        targets = tokens.clone()
        targets[:, 3:] = -100
        _, loss = self.model(tokens, targets)
        _, partial = self.model(tokens[:, :3], tokens[:, :3])
        self.assertAlmostEqual(float(loss), float(partial), places=4)

    def test_tied_embedding_gradient_arrives_from_both_paths(self):
        model = UltronLM(small_config(), seed=0)
        tokens = torch.randint(0, 64, (1, 4))
        _, loss = model(tokens, tokens)
        loss.backward()
        gradient = model.embed.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_state_dict_round_trip_preserves_the_loss(self):
        tokens = torch.randint(0, 64, (2, 8))
        before = self.model.loss(tokens, tokens)
        clone = UltronLM(small_config())
        clone.load_state_dict(self.model.state_dict())
        self.assertAlmostEqual(clone.loss(tokens, tokens), before, places=6)

    def test_bad_inputs_are_loud(self):
        with self.assertRaises(LMError):
            self.model(torch.zeros(4, dtype=torch.long))
        with self.assertRaises(LMError):
            self.model(torch.zeros(1, 17, dtype=torch.long))
        with self.assertRaises(LMError):
            self.model(torch.full((1, 4), 999))
        with self.assertRaises(LMError):
            self.model(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 5, dtype=torch.long))


class CausalityTest(unittest.TestCase):
    def setUp(self):
        self.model = UltronLM(small_config(context=16), seed=1)

    def test_future_tokens_do_not_change_past_logits(self):
        tokens = torch.randint(0, 64, (2, 12))
        altered = tokens.clone()
        altered[:, 6:] = (altered[:, 6:] + 7) % 64
        first, _ = self.model(tokens)
        second, _ = self.model(altered)
        self.assertEqual(float((first[:, :6] - second[:, :6]).abs().max()), 0.0)
        self.assertGreater(float((first[:, 6:] - second[:, 6:]).abs().max()), 0.0)

    def test_chunked_prefill_matches_a_single_pass(self):
        tokens = torch.randint(0, 64, (2, 12))
        full, _ = self.model(tokens)
        caches = self.model.stack.new_caches(2, self.model.config.context)
        self.model(tokens[:, :5], caches=caches, positions=torch.arange(5))
        tail, _ = self.model(tokens[:, 5:], caches=caches, positions=torch.arange(5, 12))
        self.assertLess(float((full[:, 5:] - tail).abs().max()), 1e-5)

    def test_token_by_token_decode_matches_a_single_pass(self):
        tokens = torch.randint(0, 64, (1, 10))
        full, _ = self.model(tokens)
        caches = self.model.stack.new_caches(1, self.model.config.context)
        steps = []
        for position in range(10):
            logits, _ = self.model(tokens[:, position:position + 1], caches=caches,
                                   positions=torch.tensor([position]))
            steps.append(logits)
        self.assertLess(float((full - torch.cat(steps, dim=1)).abs().max()), 1e-5)


class GenerationTest(unittest.TestCase):
    def setUp(self):
        self.model = UltronLM(small_config(context=24), seed=2)

    def test_greedy_generation_is_deterministic_and_bounded(self):
        first = self.model.generate([1, 2, 3], max_new_tokens=6)
        second = self.model.generate([1, 2, 3], max_new_tokens=6)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)

    def test_generation_stops_at_end_of_text(self):
        model = UltronLM(small_config(context=24), seed=2)
        forced = int(model.generate([5], max_new_tokens=1)[0])
        produced = model.generate([5], max_new_tokens=8, eos_token_id=forced)
        self.assertEqual(produced, [forced])

    def test_sampling_follows_the_generator(self):
        first = self.model.generate([1, 2], max_new_tokens=5, temperature=1.0,
                                    generator=torch.Generator().manual_seed(7))
        second = self.model.generate([1, 2], max_new_tokens=5, temperature=1.0,
                                     generator=torch.Generator().manual_seed(7))
        self.assertEqual(first, second)

    def test_top_k_stays_inside_the_vocabulary(self):
        produced = self.model.generate([1], max_new_tokens=4, temperature=1.0, top_k=3,
                                       generator=torch.Generator().manual_seed(0))
        self.assertTrue(all(0 <= token < 64 for token in produced))

    def test_limits_are_enforced(self):
        with self.assertRaises(LMError):
            self.model.generate([], max_new_tokens=1)
        with self.assertRaises(LMError):
            self.model.generate([1], max_new_tokens=-1)
        with self.assertRaises(LMError):
            self.model.generate([1] * 20, max_new_tokens=10)

    def test_zero_new_tokens_generates_nothing(self):
        self.assertEqual(self.model.generate([1, 2], max_new_tokens=0), [])


class BatchGenerationTest(unittest.TestCase):
    def setUp(self):
        self.model = UltronLM(small_config(context=24), seed=2)

    def test_a_batch_matches_generating_each_prompt_alone(self):
        prompts = [[1, 2, 3], [4], [5, 6, 7, 8], [9, 10]]
        batched = self.model.generate_batch(prompts, max_new_tokens=5)
        alone = [self.model.generate(prompt, max_new_tokens=5) for prompt in prompts]
        self.assertEqual(batched, alone)

    def test_the_order_of_the_results_follows_the_prompts(self):
        prompts = [[3, 1, 4], [1], [5, 9], [2, 6, 5]]
        batched = self.model.generate_batch(prompts, max_new_tokens=3)
        self.assertEqual(len(batched), len(prompts))
        for produced, prompt in zip(batched, prompts):
            self.assertEqual(produced, self.model.generate(prompt, max_new_tokens=3))

    def test_each_row_stops_at_its_own_end_tag(self):
        first = int(self.model.generate([5], max_new_tokens=1)[0])
        forced = self.model.generate_batch([[5], [5, 6]], max_new_tokens=6,
                                           eos_token_id=first)
        self.assertEqual(forced[0], [first])

    def test_a_batch_refuses_what_a_single_prompt_refuses(self):
        with self.assertRaises(LMError):
            self.model.generate_batch([], max_new_tokens=2)
        with self.assertRaises(LMError):
            self.model.generate_batch([[]], max_new_tokens=2)
        with self.assertRaises(LMError):
            self.model.generate_batch([[1]], max_new_tokens=-1)
        with self.assertRaises(LMError):
            self.model.generate_batch([[1] * 20], max_new_tokens=10)

    def test_zero_new_tokens_produces_empty_rows(self):
        self.assertEqual(self.model.generate_batch([[1], [2, 3]], max_new_tokens=0),
                         [[], []])

    def test_batch_with_prefix_caches_matches_generating_each_prompt_alone(self):
        prefix = [1, 2, 3]
        caches = self.model.prefill(prefix)
        prompts = [[1, 2, 3, 4, 5], [1, 2, 3, 6], [1, 2, 3, 7, 8, 9]]
        batched = self.model.generate_batch(prompts, max_new_tokens=4,
                                            prefix_caches=caches)
        alone = [self.model.generate(prompt[len(prefix):], max_new_tokens=4,
                                     prefix_caches=caches)
                 for prompt in prompts]
        self.assertEqual(batched, alone)

    def test_batch_with_prefix_caches_uses_independent_cache_copies(self):
        prefix = [5, 6]
        caches = self.model.prefill(prefix)
        first = self.model.generate_batch([prefix + [7], prefix + [8]],
                                           max_new_tokens=3,
                                           prefix_caches=caches)
        second = self.model.generate_batch([prefix + [7], prefix + [8]],
                                            max_new_tokens=3,
                                            prefix_caches=caches)
        self.assertEqual(first, second)

    def test_batch_rejects_empty_prefix_caches(self):
        with self.assertRaises(LMError):
            self.model.generate_batch([[1]], max_new_tokens=1,
                                       prefix_caches=[])

    def test_batch_rejects_wrong_shape_prefix_caches(self):
        wrong_config = small_config(hidden_size=16)
        wrong_model = UltronLM(wrong_config, seed=2)
        wrong_caches = wrong_model.prefill([1, 2])
        with self.assertRaises(LMError):
            self.model.generate_batch([[1, 2, 3]], max_new_tokens=1,
                                       prefix_caches=wrong_caches)

    def test_batch_rejects_prompt_shorter_than_prefix(self):
        caches = self.model.prefill([1, 2, 3])
        with self.assertRaises(LMError):
            self.model.generate_batch([[1, 2]], max_new_tokens=1,
                                       prefix_caches=caches)

    def test_batch_rejects_prompt_exactly_equal_to_prefix(self):
        caches = self.model.prefill([1, 2, 3])
        with self.assertRaises(LMError):
            self.model.generate_batch([[1, 2, 3]], max_new_tokens=1,
                                       prefix_caches=caches)


class BatchSamplingTest(unittest.TestCase):
    def setUp(self):
        self.model = UltronLM(small_config(context=24), seed=3)

    def test_one_draw_per_row_and_each_row_is_its_own_sample(self):
        rows = self.model.sample_batch([1, 2, 3], 6, temperature=1.0, max_new_tokens=5,
                                       generator=torch.Generator().manual_seed(0))
        self.assertEqual(len(rows), 6)
        self.assertGreater(len({tuple(row) for row in rows}), 1)

    def test_the_same_seed_draws_the_same_batch(self):
        first = self.model.sample_batch([1, 2], 4, temperature=1.0, max_new_tokens=5,
                                        generator=torch.Generator().manual_seed(5))
        second = self.model.sample_batch([1, 2], 4, temperature=1.0, max_new_tokens=5,
                                         generator=torch.Generator().manual_seed(5))
        self.assertEqual(first, second)

    def test_a_batch_of_samples_refuses_what_sampling_refuses(self):
        with self.assertRaises(LMError):
            self.model.sample_batch([1], 0, max_new_tokens=3)
        with self.assertRaises(LMError):
            self.model.sample_batch([1], 3, temperature=0.0, max_new_tokens=3)
        with self.assertRaises(LMError):
            self.model.sample_batch([], 2, max_new_tokens=3)
        with self.assertRaises(LMError):
            self.model.sample_batch([1], 2, max_new_tokens=-1)

    def test_samples_stop_at_the_requested_budget(self):
        # The first version had no bound and decoded to the context limit: nine times the
        # requested compute on the benchmark, with continuations nobody asked for.
        rows = self.model.sample_batch([1, 2], 3, temperature=1.0, max_new_tokens=4,
                                       generator=torch.Generator().manual_seed(1))
        self.assertTrue(all(len(row) <= 4 for row in rows))

    def test_a_budget_that_overflows_the_context_is_refused(self):
        with self.assertRaises(LMError):
            self.model.sample_batch([1] * 20, 2, max_new_tokens=10)

    def test_the_greedy_control_row_is_the_greedy_decode(self):
        # Generation 13's optimisation: the control rides in row 0 of the same batch. If
        # it drifted from the greedy path it would be a different baseline, not a control.
        control_and_samples = self.model.sample_batch(
            [1, 2, 3], 4, temperature=1.0, max_new_tokens=5,
            generator=torch.Generator().manual_seed(4), include_greedy=True)
        self.assertEqual(control_and_samples[0], self.model.generate([1, 2, 3],
                                                                    max_new_tokens=5))

    def test_adding_the_control_row_does_not_change_the_samples(self):
        # The whole point is that the samples are bit-identical, so a benchmark can swap
        # one pass for two without the numbers moving.
        plain = self.model.sample_batch([1, 2], 4, temperature=1.0, max_new_tokens=5,
                                        generator=torch.Generator().manual_seed(9))
        with_control = self.model.sample_batch([1, 2], 4, temperature=1.0,
                                               max_new_tokens=5,
                                               generator=torch.Generator().manual_seed(9),
                                               include_greedy=True)
        self.assertEqual(with_control[1:], plain)


class MetricTest(unittest.TestCase):
    def test_loss_conversions(self):
        self.assertAlmostEqual(bits_per_token(math.log(2)), 1.0)
        self.assertAlmostEqual(perplexity(math.log(10)), 10.0)
        with self.assertRaises(LMError):
            bits_per_token(float("nan"))
        with self.assertRaises(LMError):
            perplexity(float("inf"))

    def test_token_accuracy_ignores_masked_positions(self):
        logits = torch.zeros(1, 3, 5)
        logits[0, 0, 2] = 10
        logits[0, 1, 1] = 10
        targets = torch.tensor([[2, 4, -100]])
        self.assertAlmostEqual(token_accuracy(logits, targets), 0.5)
        with self.assertRaises(LMError):
            token_accuracy(torch.zeros(3), targets)
        with self.assertRaises(LMError):
            token_accuracy(torch.zeros(1, 3, 5), torch.zeros(1, 4, dtype=torch.long))
        self.assertEqual(token_accuracy(torch.zeros(1, 1, 5), torch.full((1, 1), -100)), 0.0)

    def test_cache_accounting_scales_with_layers(self):
        model = UltronLM(small_config())
        per_token = model.cache_bytes_per_token(2)
        self.assertEqual(per_token, 2 * 2 * model.config.num_kv_heads
                         * (model.config.hidden_size // model.config.num_heads) * 2)


class GenerateWithThinkingTest(unittest.TestCase):
    """Generation 1: hybrid visible <thinking> blocks + hidden thinking budget."""

    def setUp(self):
        self.model = UltronLM(small_config(context=48), seed=2)

    def test_returns_full_dict(self):
        result = self.model.generate_with_thinking("What is 2 + 2?", max_new_tokens=8)
        self.assertIn("thinking", result)
        self.assertIn("answer", result)
        self.assertIn("thinking_tokens", result)
        self.assertIn("answer_tokens", result)
        self.assertIn("raw_tokens", result)
        self.assertIn("raw_text", result)
        self.assertIn("phases", result)
        self.assertIn("thinking_visible", result)
        self.assertIn("thinking_budget", result)
        self.assertEqual(result["raw_tokens"], result["thinking_tokens"] + result["answer_tokens"])
        self.assertEqual(result["raw_text"], result["thinking"] + result["answer"])

    def test_thinking_visible_true(self):
        result = self.model.generate_with_thinking(
            "What is 3 * 5?", max_new_tokens=8, thinking_visible=True
        )
        self.assertTrue(result["thinking_visible"])
        self.assertIsInstance(result["thinking"], str)
        self.assertGreater(len(result["thinking"]), 0)

    def test_thinking_visible_false(self):
        result = self.model.generate_with_thinking(
            "What is 3 * 5?", max_new_tokens=8, thinking_visible=False
        )
        self.assertFalse(result["thinking_visible"])
        self.assertEqual(result["thinking"], "")
        self.assertGreater(len(result["answer"]), 0)
        self.assertGreater(result["thinking_tokens"], 0)

    def test_thinking_budget_limits_thinking_tokens(self):
        result = self.model.generate_with_thinking(
            "What is 7 + 8?", max_new_tokens=16, thinking_budget=4
        )
        self.assertLessEqual(result["thinking_tokens"], 4)

    def test_thinking_budget_default(self):
        result = self.model.generate_with_thinking("What is 1 + 1?", max_new_tokens=16)
        self.assertEqual(result["thinking_budget"], min(32, 16))

    def test_all_four_protocol_phases_present(self):
        result = self.model.generate_with_thinking("What is 2 + 2?", max_new_tokens=8)
        phase_names = {p["name"] for p in result["phases"]}
        self.assertEqual(phase_names, {"decomposition", "hypotheses", "red_team", "synthesis"})

    def test_generate_still_works(self):
        produced = self.model.generate([1, 2, 3], max_new_tokens=6)
        self.assertEqual(len(produced), 6)

    def test_generate_batch_still_works(self):
        produced = self.model.generate_batch([[1, 2], [3, 4]], max_new_tokens=4)
        self.assertEqual(len(produced), 2)

    def test_empty_prompt_raises(self):
        with self.assertRaises(LMError):
            self.model.generate_with_thinking("", max_new_tokens=4)

    def test_zero_max_new_tokens_raises(self):
        with self.assertRaises(LMError):
            self.model.generate_with_thinking("What is 1 + 1?", max_new_tokens=0)

    def test_context_overflow_raises(self):
        with self.assertRaises(LMError):
            self.model.generate_with_thinking("What is 1 + 1?", max_new_tokens=100)


if __name__ == "__main__":
    unittest.main()
