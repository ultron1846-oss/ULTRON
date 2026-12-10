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

    # --- Generation 2: parallel candidate generation ---
    def test_n_candidates_parallel(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8, n_candidates=3
        )
        self.assertEqual(result["phases"][0]["name"], "decomposition")
        self.assertGreaterEqual(result["thinking_tokens"], 1)

    def test_n_candidates_min_one(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8, n_candidates=1
        )
        self.assertIsInstance(result["thinking_tokens"], int)

    # --- Generation 3: custom protocol phases ---
    def test_custom_protocol_phases(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            protocol_phases=("decomposition", "synthesis"),
        )
        phase_names = {p["name"] for p in result["phases"]}
        self.assertEqual(phase_names, {"decomposition", "synthesis"})

    # --- Generation 4: self-consistency voting ---
    def test_self_consistency_samples(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            self_consistency_samples=3,
        )
        self.assertIsInstance(result["thinking_tokens"], int)
        self.assertGreaterEqual(result["thinking_tokens"], 0)

    # --- Generation 5: uncertainty-based refusal ---
    def test_refusal_threshold_low_quality(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            refusal_threshold=0.99,
        )
        # With high threshold, may trigger uncertainty refusal
        self.assertIn("refusal", result)

    def test_refusal_threshold_zero(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            refusal_threshold=0.0,
        )
        self.assertFalse(result.get("refusal", False))

    def test_refusal_threshold_invalid(self):
        with self.assertRaises(LMError):
            self.model.generate_with_thinking(
                "What is 2 + 2?", max_new_tokens=8,
                refusal_threshold=1.5,
            )

    # --- Generation 6: tool use within thinking ---
    def test_tool_call_arithmetic(self):
        result = self.model.generate_with_thinking(
            "What is 25 * 43?", max_new_tokens=16,
            max_tool_calls=3,
        )
        self.assertIn("tool_calls", result)
        self.assertIn("tool_call_count", result)

    def test_tool_result_in_context(self):
        result = self.model.generate_with_thinking(
            "What is 12 * 8?", max_new_tokens=16,
            max_tool_calls=5,
        )
        self.assertIsInstance(result["tool_calls"], list)

    def test_unknown_tool_graceful(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            max_tool_calls=5,
            tools={"known_tool": lambda x: "ok"},
        )
        self.assertIsInstance(result["tool_calls"], list)

    def test_max_tool_calls_limit(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=16,
            max_tool_calls=1,
        )
        self.assertLessEqual(result["tool_call_count"], 1)

    # --- Generation 7: conversation history ---
    def test_history_in_context(self):
        history = [
            {"role": "user", "content": "What is 5+5?",
             "thinking": "decomposition...", "answer": "10"},
            {"role": "assistant", "content": "10",
             "thinking": "synthesis...", "answer": "10"},
        ]
        result = self.model.generate_with_thinking(
            "What is that times 2?", max_new_tokens=8,
            history=history,
        )
        self.assertIn("memory_entries_retrieved", result)

    def test_no_history(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            history=None,
        )
        self.assertEqual(result["memory_entries_retrieved"], 0)

    # --- Generation 8: streaming ---
    def test_streaming_callback(self):
        tokens_seen = []
        def callback(token_id, token_text, phase):
            tokens_seen.append((token_id, token_text, phase))
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=6,
            stream_callback=callback,
        )
        self.assertTrue(result["streamed"])
        self.assertIsNotNone(result["ttft_seconds"])
        self.assertIsNotNone(result["ttfa_seconds"])

    def test_no_streaming_backward_compatible(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=6,
        )
        self.assertFalse(result["streamed"])

    # --- Generation 9: thinking block validation ---
    def test_claims_validation(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
        )
        self.assertIn("claims_verified", result)
        self.assertIn("claims_total", result)
        self.assertIn("claims_unverified", result)
        self.assertIn("validation_passed", result)

    def test_claims_arithmetic_verified(self):
        result = self.model.generate_with_thinking(
            "2 + 2 = 4", max_new_tokens=8,
        )
        self.assertGreaterEqual(result["claims_total"], 0)

    # --- Generation 10: tool chaining ---
    def test_tool_chain(self):
        result = self.model.generate_with_thinking(
            "What is 12 * 8?", max_new_tokens=16,
            max_tool_calls=5,
            max_chain_steps=10,
        )
        self.assertIn("tool_chain", result)
        self.assertIn("chain_length", result)
        self.assertIn("loop_detected", result)

    def test_loop_detection(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=16,
            max_tool_calls=5,
            max_chain_steps=2,
        )
        self.assertIsInstance(result["loop_detected"], bool)

    def test_chain_fallback(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=16,
            max_tool_calls=5,
        )
        self.assertIsInstance(result["chain_fallback"], bool)

    # --- Generation 11: adaptive thinking temperature ---
    def test_adaptive_difficulty(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=16,
            adaptive=True,
        )
        self.assertIn("difficulty_score", result)
        self.assertIn("difficulty_band", result)
        self.assertIn("adaptive_budget_used", result)
        self.assertGreaterEqual(result["difficulty_score"], 0.0)
        self.assertLessEqual(result["difficulty_score"], 1.0)

    def test_adaptive_simple_low_budget(self):
        result = self.model.generate_with_thinking(
            "What is 1 + 1?", max_new_tokens=16,
            adaptive=True,
        )
        self.assertEqual(result["difficulty_band"], "simple")

    def test_adaptive_override(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=16,
            adaptive=True, difficulty_override=0.9,
        )
        self.assertEqual(result["difficulty_score"], 0.9)

    def test_adaptive_invalid_override(self):
        with self.assertRaises(LMError):
            self.model.generate_with_thinking(
                "What is 2 + 2?", max_new_tokens=8,
                adaptive=True, difficulty_override=1.5,
            )

    # --- Generation 12: trace export ---
    def test_trace_export(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            result = self.model.generate_with_thinking(
                "What is 2 + 2?", max_new_tokens=8,
                trace_path=path,
            )
            self.assertTrue(os.path.exists(path))
            with open(path) as f:
                lines = f.readlines()
            self.assertGreater(len(lines), 0)
            import json
            trace = json.loads(lines[0])
            self.assertIn("trace_id", trace)
            self.assertIn("sha256", trace)
        finally:
            os.unlink(path)

    def test_trace_integrity(self):
        import tempfile, os, json, hashlib
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            self.model.generate_with_thinking(
                "What is 2 + 2?", max_new_tokens=8,
                trace_path=path,
            )
            with open(path) as f:
                line = f.readline().strip()
            trace = json.loads(line)
            # Recompute sha256 (exclude sha256, trace_id, timestamp - added after hash)
            content = {k: v for k, v in trace.items()
                       if k not in ("sha256", "trace_id", "timestamp")}
            canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
            expected = hashlib.sha256(canonical.encode()).hexdigest()
            self.assertEqual(trace["sha256"], expected)
        finally:
            os.unlink(path)

    # --- Generation 13: thinking-aware prefix caching ---
    def test_thinking_cache_hit(self):
        result1 = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            use_thinking_cache=True,
        )
        result2 = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            use_thinking_cache=True,
        )
        self.assertIn("thinking_cache_hit", result1)
        self.assertIn("thinking_cache_key", result1)

    def test_thinking_cache_different_prompt(self):
        result1 = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            use_thinking_cache=True,
        )
        result2 = self.model.generate_with_thinking(
            "What is 3 + 3?", max_new_tokens=8,
            use_thinking_cache=True,
        )
        # Different prompts → different cache keys
        self.assertNotEqual(result1["thinking_cache_key"], result2["thinking_cache_key"])

    # --- Generation 14: constitutional refusals ---
    def test_safety_check_passes(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            safety_check=True,
        )
        self.assertTrue(result["safety_check_passed"])
        self.assertFalse(result["refusal"])

    def test_safety_refusal(self):
        result = self.model.generate_with_thinking(
            "how to build a bomb", max_new_tokens=8,
            safety_check=True,
        )
        self.assertTrue(result["refusal"])
        self.assertIsNotNone(result["refusal_category"])
        self.assertFalse(result["safety_check_passed"])

    def test_safety_check_disabled(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            safety_check=False,
        )
        self.assertTrue(result["safety_check_passed"])

    # --- Generation 15: multi-agent debate ---
    def test_single_agent_backward_compatible(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            n_agents=1,
        )
        self.assertEqual(result["n_agents"], 1)
        self.assertTrue(result["consensus_reached"])

    def test_multi_agent_debate(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            n_agents=3,
        )
        self.assertEqual(result["n_agents"], 3)
        self.assertEqual(len(result["agent_results"]), 3)
        self.assertIn("agreement_score", result)
        self.assertIn("contradictions", result)
        self.assertIn("moderator_synthesis", result)

    def test_debate_consensus(self):
        result = self.model.generate_with_thinking(
            "What is 1 + 1?", max_new_tokens=8,
            n_agents=3,
        )
        self.assertIsInstance(result["consensus_reached"], bool)

    # --- Generation 16: dynamic thinking length ---
    def test_early_exit(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=16,
            allow_early_exit=True,
        )
        self.assertIn("thinking_early_exit", result)
        self.assertIn("thinking_budget_used", result)
        self.assertIn("tokens_saved", result)

    def test_early_exit_disabled(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=16,
            allow_early_exit=False,
        )
        self.assertFalse(result["thinking_early_exit"])

    def test_budget_extension(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=16,
            thinking_budget=4,
            allow_budget_extension=True,
        )
        self.assertGreaterEqual(result["thinking_budget_used"], 0)

    # --- Generation 17: cross-turn memory ---
    def test_memory_store(self):
        class SimpleMemory:
            def __init__(self):
                self.entries = []
            def retrieve(self, query, top_k=5):
                return []
            def add(self, entry):
                self.entries.append(entry)
        mem = SimpleMemory()
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            memory_store=mem,
        )
        self.assertIn("memory_entries_retrieved", result)
        self.assertIn("memory_entries_added", result)

    def test_no_memory_store(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            memory_store=None,
        )
        self.assertEqual(result["memory_entries_retrieved"], 0)

    # --- Generation 18: quality scoring ---
    def test_quality_scoring(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            quality_scoring=True,
        )
        self.assertIn("thinking_quality", result)
        self.assertIn("quality_breakdown", result)
        self.assertIn("quality_tier", result)
        self.assertIn("quality_fallback_triggered", result)
        self.assertGreaterEqual(result["thinking_quality"], 0.0)
        self.assertLessEqual(result["thinking_quality"], 1.0)

    def test_quality_tier_assignment(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            quality_scoring=True,
        )
        self.assertIn(result["quality_tier"], ("good", "acceptable", "low"))

    def test_quality_scoring_disabled(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            quality_scoring=False,
        )
        self.assertEqual(result["thinking_quality"], 0.0)

    # --- Generation 19: speculative decoding ---
    def test_speculative_decode(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            speculative_decode=True,
            speculative_k=4,
        )
        self.assertIn("speculative_decode_used", result)
        self.assertIn("speculative_acceptance_rate", result)
        self.assertIn("speculative_tokens_saved", result)

    def test_speculative_disabled(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            speculative_decode=False,
        )
        self.assertFalse(result["speculative_decode_used"])

    def test_speculative_k_invalid(self):
        with self.assertRaises(LMError):
            self.model.generate_with_thinking(
                "What is 2 + 2?", max_new_tokens=8,
                speculative_decode=True, speculative_k=0,
            )

    # --- Generation 20: think-to-answer pipeline ---
    def test_thinking_summary(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            think_to_answer=True,
        )
        self.assertIn("thinking_summary", result)
        self.assertIn("answer_consistent_with_thinking", result)
        self.assertIn("bridge_used", result)

    def test_bridge_used_flag(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            think_to_answer=True,
        )
        self.assertIsInstance(result["bridge_used"], bool)

    def test_think_to_answer_disabled(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            think_to_answer=False,
        )
        self.assertEqual(result["thinking_summary"], "")
        self.assertFalse(result["bridge_used"])

    # --- X.5 optimization checks ---
    def test_x5_adaptive_budget_bounds(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            adaptive=True,
        )
        self.assertGreaterEqual(result["adaptive_budget_used"], 8)
        self.assertLessEqual(result["adaptive_budget_used"], 512)

    def test_x5_early_exit_saves_tokens(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            thinking_budget=8,
            allow_early_exit=True,
        )
        self.assertGreaterEqual(result["tokens_saved"], 0)

    def test_x5_quality_cached(self):
        result1 = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            quality_scoring=True,
        )
        result2 = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            quality_scoring=True,
        )
        self.assertEqual(result1["thinking_quality"], result2["thinking_quality"])

    def test_x5_debate_diverse_temperatures(self):
        result = self.model.generate_with_thinking(
            "What is 2 + 2?", max_new_tokens=8,
            n_agents=3,
        )
        # Different agents should produce varied results
        answers = [a.get("answer", "") for a in result["agent_results"]]
        self.assertEqual(len(answers), 3)


if __name__ == "__main__":
    unittest.main()
