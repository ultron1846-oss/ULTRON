"""A cached prefix must be indistinguishable from a prefix that was never cached.

If reuse changes a single logit, every latency claim built on it is a claim about a
different model. So the tests compare outputs, not times, and they check the thing that
makes reuse dangerous: a cache that the first caller quietly consumed.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultron_core.lm import LMConfig, LMError, UltronLM  # noqa: E402


def small_config(context: int = 24) -> LMConfig:
    return LMConfig(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4, num_kv_heads=1,
                    context=context)


class PrefixCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = UltronLM(small_config(), seed=5)
        self.prefix = [3, 4, 5, 6, 7]

    def test_prefill_holds_the_prefix_it_was_given(self):
        caches = self.model.prefill(self.prefix)
        self.assertEqual(caches[0].length, len(self.prefix))

    def test_a_cached_prefix_gives_the_same_greedy_answer_as_a_plain_prompt(self):
        question = [11, 12]
        plain = self.model.generate(self.prefix + question, max_new_tokens=4)
        caches = self.model.prefill(self.prefix)
        cached = self.model.generate(question, max_new_tokens=4, prefix_caches=caches)
        self.assertEqual(cached, plain)

    def test_the_prefix_cache_survives_being_used(self):
        # The reuse that matters: one prefill, many questions. A consumed cache would make
        # the second answer silently different.
        caches = self.model.prefill(self.prefix)
        first = self.model.generate([11, 12], max_new_tokens=4, prefix_caches=caches)
        second = self.model.generate([11, 12], max_new_tokens=4, prefix_caches=caches)
        self.assertEqual(first, second)
        self.assertEqual(caches[0].length, len(self.prefix))

    def test_the_context_budget_counts_the_prefix(self):
        caches = self.model.prefill(self.prefix * 2)  # 10 positions of 24
        with self.assertRaises(LMError):
            self.model.generate([1] * 10, max_new_tokens=6, prefix_caches=caches)

    def test_an_empty_prefix_is_refused(self):
        with self.assertRaises(LMError):
            self.model.prefill([])

    def test_copies_are_independent(self):
        caches = self.model.prefill(self.prefix)
        copy = self.model.copy_caches(caches)
        self.model.generate([11, 12], max_new_tokens=3, prefix_caches=copy)
        self.assertEqual(caches[0].length, len(self.prefix))

    def test_a_prefix_from_another_model_shape_is_refused(self):
        other = UltronLM(LMConfig(vocab_size=64, hidden_size=64, num_layers=2, num_heads=4,
                                  num_kv_heads=1, context=24), seed=1)
        caches = other.prefill(self.prefix)
        with self.assertRaises(LMError):
            self.model.generate([11], max_new_tokens=2, prefix_caches=caches)

    def test_quantized_prefill_copy_preserves_scales_and_survives_reuse(self):
        caches = self.model.prefill(self.prefix, quantized_cache=True)
        self.assertTrue(hasattr(caches[0], "key_scales"))
        self.assertEqual(caches[0].length, len(self.prefix))
        float_caches = self.model.prefill(self.prefix, quantized_cache=False)
        self.assertLess(
            sum(c.nbytes() for c in caches),
            sum(c.nbytes() for c in float_caches),
        )
        # Reusing a quantized prefix must leave both its length and scales untouched
        # and agree with a single quantized pass over prefix + question.
        scales_before = [c.key_scales[:, :, :c.length].clone() for c in caches]
        first = self.model.generate([11, 12], max_new_tokens=4, prefix_caches=caches)
        second = self.model.generate([11, 12], max_new_tokens=4, prefix_caches=caches)
        self.assertEqual(first, second)
        self.assertEqual(caches[0].length, len(self.prefix))
        for cache, saved in zip(caches, scales_before):
            self.assertTrue(cache.key_scales[:, :, :cache.length].equal(saved))

        plain_q = self.model.generate(self.prefix + [11, 12], max_new_tokens=4,
                                      quantized_cache=True)
        self.assertEqual(first, plain_q)

    def test_quantized_flag_rejects_float_prefix_caches(self):
        float_caches = self.model.prefill(self.prefix)
        with self.assertRaises(LMError):
            self.model.generate([11], max_new_tokens=2, prefix_caches=float_caches,
                                quantized_cache=True)


if __name__ == "__main__":
    unittest.main()
