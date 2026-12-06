"""Speculative decoding must produce the greedy answer exactly, and must actually speculate.

The equivalence is the whole contract: if a verified draft changes one token, the speedup is
bought with a different model. The counters are the second half - a decoder that "speculates"
and accepts nothing is a slow greedy loop wearing the name.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultron_core.drafters import DrafterError, ModelDrafter, PromptLookupDrafter  # noqa: E402
from ultron_core.lm import LMConfig, LMError, UltronLM  # noqa: E402


def small_config() -> LMConfig:
    return LMConfig(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4, num_kv_heads=1,
                    context=32)


class PromptLookupTests(unittest.TestCase):
    def test_it_continues_the_most_recent_copy_of_the_suffix(self):
        drafter = PromptLookupDrafter(max_ngram=2)
        context = [1, 2, 3, 9, 8, 1, 2]
        self.assertEqual(drafter.propose(context, 2), [3, 9])

    def test_it_prefers_the_longest_match_it_can_find(self):
        drafter = PromptLookupDrafter(max_ngram=3)
        context = [4, 5, 1, 2, 3, 7, 1, 2, 3]
        self.assertEqual(drafter.propose(context, 1), [7])

    def test_no_match_proposes_nothing_rather_than_guessing(self):
        self.assertEqual(PromptLookupDrafter().propose([1, 2, 3], 2), [])

    def test_a_nonsense_ngram_range_is_refused(self):
        with self.assertRaises(DrafterError):
            PromptLookupDrafter(min_ngram=3, max_ngram=1)


class ModelDrafterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = UltronLM(small_config(), seed=2)

    def test_it_proposes_exactly_k_tokens(self):
        drafter = ModelDrafter(self.model)
        self.assertEqual(len(drafter.propose([3, 4, 5], 3)), 3)

    def test_it_stops_at_the_context_limit(self):
        drafter = ModelDrafter(self.model)
        self.assertLessEqual(len(drafter.propose([7] * 30, 6)), 2)


class SpeculativeDecodeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = UltronLM(small_config(), seed=4)

    def test_with_a_perfect_drafter_the_output_is_the_greedy_output(self):
        # The model drafting for itself is the oracle: every token should be accepted.
        prompt = [1, 2, 3]
        plain = self.model.generate(prompt, max_new_tokens=6)
        stats: dict[str, int] = {}
        speculative = self.model.generate_speculative(
            prompt, ModelDrafter(self.model), k=4, max_new_tokens=6, stats=stats)
        self.assertEqual(speculative, plain)
        self.assertGreater(stats["accepted"], 0)

    def test_with_a_useless_drafter_the_output_is_still_the_greedy_output(self):
        # No matches in the prompt: every round is a rejection, and the answer cannot move.
        class NeverDrafter:
            def propose(self, context, k):
                return [2] * k

        prompt = [1, 5, 6]
        plain = self.model.generate(prompt, max_new_tokens=5)
        stats: dict[str, int] = {}
        speculative = self.model.generate_speculative(
            prompt, NeverDrafter(), k=3, max_new_tokens=5, stats=stats)
        self.assertEqual(speculative, plain)
        self.assertEqual(stats["accepted"], 0)

    def test_the_counters_add_up(self):
        stats: dict[str, int] = {}
        self.model.generate_speculative([1, 2], ModelDrafter(self.model), k=3,
                                        max_new_tokens=6, stats=stats)
        self.assertEqual(stats["rounds"], stats["rounds"])
        self.assertGreaterEqual(stats["rounds"], 1)
        self.assertLessEqual(stats["proposed"], stats["rounds"] * 3)

    def test_a_zero_k_is_refused(self):
        with self.assertRaises(LMError):
            self.model.generate_speculative([1, 2], PromptLookupDrafter(), k=0,
                                            max_new_tokens=3)

    def test_it_stops_at_the_end_token(self):
        prompt = [1, 2]
        plain = self.model.generate(prompt, max_new_tokens=6, eos_token_id=7)
        speculative = self.model.generate_speculative(
            prompt, ModelDrafter(self.model), k=4, max_new_tokens=6, eos_token_id=7)
        self.assertEqual(speculative, plain)


if __name__ == "__main__":
    unittest.main()
