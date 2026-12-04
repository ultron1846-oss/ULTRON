"""Agreement between samples is evidence, and the tests hold it to that.

A voting layer earns its place only if it refuses to decide when the samples
disagree, keeps the samples it threw away, and never upgrades "four completions
said 12" into "12 is correct". Each of those is asserted here with a stub engine,
so the tests cost milliseconds and do not depend on a trained checkpoint.
"""

from __future__ import annotations

import unittest

from ultron_core.sampling import SamplingParams
from ultron_core.self_consistency import (
    DEFAULT_SAMPLES,
    extract_answer,
    normalise_answer,
    self_consistency,
    vote,
)

POLICY = SamplingParams(temperature=0.8, top_p=0.95, seed=5)


class StubEngine:
    """Return canned completions in order, recording the policies it was given."""

    def __init__(self, texts, finish_reason="max_new_tokens"):
        self.texts = list(texts)
        self.finish_reason = finish_reason
        self.calls: list[dict] = []

    def generate(self, prompt, *, max_new_tokens=64, cancel_event=None, sampling=None):
        index = len(self.calls)
        self.calls.append({
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "sampling": sampling,
        })
        text = self.texts[index] if index < len(self.texts) else ""
        return {
            "text": text,
            "token_ids": [],
            "finish_reason": self.finish_reason,
            "generated_token_count": len(text.split()),
        }


class AnswerExtractionTests(unittest.TestCase):
    def test_explicit_answer_line_wins(self):
        self.assertEqual(extract_answer("step: 2 + 2\nanswer: 4"), "4")
        self.assertEqual(extract_answer("ANSWER: 12"), "12")

    def test_last_number_of_the_last_line_is_the_fallback(self):
        self.assertEqual(extract_answer("3 * 4 = 12"), "12")
        self.assertEqual(extract_answer("first 7\nso 8 + 5 = 13"), "13")

    def test_negative_and_decorated_numbers_survive(self):
        self.assertEqual(extract_answer("answer: (12)"), "12")
        self.assertEqual(extract_answer("the total is -3."), "-3")

    def test_no_number_means_no_answer(self):
        self.assertIsNone(extract_answer("I cannot solve that"))
        self.assertIsNone(extract_answer(""))
        self.assertIsNone(extract_answer(None))

    def test_normalisation_unifies_equivalent_numbers(self):
        self.assertEqual(normalise_answer("1,200"), normalise_answer("1200"))
        self.assertEqual(normalise_answer("1200.0"), normalise_answer("1200"))
        self.assertEqual(normalise_answer(" x = 5 "), normalise_answer("5"))
        self.assertEqual(normalise_answer("0.5"), normalise_answer("1/2"))
        self.assertNotEqual(normalise_answer("0.5"), normalise_answer("0.6"))

    def test_normalisation_rejects_foreign_types(self):
        with self.assertRaises(TypeError):
            normalise_answer(5)


class VoteTests(unittest.TestCase):
    def test_majority_wins_and_reports_its_share(self):
        result = vote(["4", "4", "5"])
        self.assertEqual(result["winner"], "4")
        self.assertTrue(result["decided"])
        self.assertAlmostEqual(result["agreement"], 2 / 3)
        self.assertEqual(result["counts"], {"4": 2, "5": 1})

    def test_equivalent_numbers_agree_with_each_other(self):
        result = vote(["1,200", "1200.0", "1200"])
        self.assertTrue(result["decided"])
        self.assertEqual(result["counts"], {"1,200": 3})

    def test_a_tie_is_never_broken(self):
        result = vote(["4", "5"])
        self.assertIsNone(result["winner"])
        self.assertFalse(result["decided"])
        self.assertIn("tie", result["reason"])

    def test_silence_is_reported_rather_than_guessed(self):
        result = vote([None, None, ""])
        self.assertIsNone(result["winner"])
        self.assertEqual(result["coverage"], 0.0)
        self.assertIn("no usable answer", result["reason"])

    def test_abstentions_are_counted_in_coverage(self):
        result = vote(["4", "4", None, None])
        self.assertEqual(result["usable"], 2)
        self.assertEqual(result["coverage"], 0.5)
        self.assertAlmostEqual(result["agreement"], 1.0)

    def test_threshold_can_refuse_a_weak_majority(self):
        result = vote(["4", "4", "5", "6"], min_agreement=0.75)
        self.assertFalse(result["decided"])
        self.assertIn("threshold", result["reason"])

    def test_arguments_are_validated(self):
        with self.assertRaises(TypeError):
            vote("44")
        with self.assertRaises(ValueError):
            vote(["4"], min_agreement=0)
        with self.assertRaises(TypeError):
            vote(["4"], min_agreement="high")


class SelfConsistencyTests(unittest.TestCase):
    def test_agreement_produces_an_answer_and_keeps_every_sample(self):
        engine = StubEngine([
            "2 + 2 = 4\nanswer: 4",
            "answer: 4",
            "answer: 4",
            "answer: 5",
            "answer: 4",
        ])
        result = self_consistency(engine, "2+2=", samples=5, sampling=POLICY)
        self.assertTrue(result["decided"])
        self.assertEqual(result["answer"], "4")
        self.assertAlmostEqual(result["vote"]["agreement"], 0.8)
        self.assertEqual(len(result["samples"]), 5)
        self.assertEqual(result["samples_generated"], 5)
        self.assertEqual(result["samples_requested"], DEFAULT_SAMPLES)
        self.assertFalse(result["verified"])
        self.assertIn("self-consistency", result["verification"])

    def test_each_sample_gets_its_own_reproducible_seed(self):
        engine = StubEngine(["answer: 1"] * 3)
        self_consistency(engine, "1+0=", samples=3, sampling=POLICY)
        seeds = [call["sampling"].seed for call in engine.calls]
        self.assertEqual(seeds, [5, 6, 7])
        self.assertTrue(all(call["sampling"].temperature == POLICY.temperature for call in engine.calls))

    def test_looped_samples_are_excluded_and_counted(self):
        looping = "step: 1 step: 1 step: 1 step: 1 step: 1"
        engine = StubEngine([looping, "answer: 9", "answer: 9"])
        result = self_consistency(engine, "9+0=", samples=3, sampling=POLICY)
        self.assertEqual(result["excluded_looped"], 1)
        self.assertEqual(result["answer"], "9")
        self.assertEqual(result["vote"]["counts"], {"9": 2})
        self.assertTrue(result["samples"][0]["looped"])

    def test_disagreement_returns_no_answer(self):
        engine = StubEngine(["answer: 4", "answer: 5"])
        result = self_consistency(engine, "2+2=", samples=2, sampling=POLICY)
        self.assertFalse(result["decided"])
        self.assertIsNone(result["answer"])

    def test_greedy_policy_is_refused_for_multiple_samples(self):
        engine = StubEngine(["answer: 4"] * 3)
        with self.assertRaisesRegex(ValueError, "greedy"):
            self_consistency(engine, "2+2=", samples=3, sampling=SamplingParams())
        self.assertEqual(engine.calls, [])

    def test_a_single_sample_still_works_with_greedy(self):
        engine = StubEngine(["answer: 4"])
        result = self_consistency(
            engine, "2+2=", samples=1, sampling=SamplingParams()
        )
        self.assertTrue(result["decided"])
        self.assertEqual(result["answer"], "4")

    def test_cancellation_stops_sampling_and_is_reported(self):
        engine = StubEngine(["answer: 4", "answer: 4", "answer: 4"],
                            finish_reason="cancelled")
        result = self_consistency(engine, "2+2=", samples=4, sampling=POLICY)
        self.assertTrue(result["cancelled"])
        self.assertEqual(result["samples_generated"], 1)

    def test_arguments_are_validated(self):
        engine = StubEngine([])
        with self.assertRaises(TypeError):
            self_consistency(object(), "2+2=")
        with self.assertRaises(ValueError):
            self_consistency(engine, "  ", sampling=POLICY)
        with self.assertRaises(ValueError):
            self_consistency(engine, "2+2=", samples=0, sampling=POLICY)
        with self.assertRaises(ValueError):
            self_consistency(engine, "2+2=", samples=1000, sampling=POLICY)
        with self.assertRaises(TypeError):
            self_consistency(engine, "2+2=", samples=True, sampling=POLICY)
        with self.assertRaises(TypeError):
            self_consistency(engine, "2+2=", samples=2, sampling={"temperature": 1.0})

    def test_unseeded_policy_is_allowed_but_not_reproducible(self):
        engine = StubEngine(["answer: 4", "answer: 4"])
        result = self_consistency(
            engine, "2+2=", samples=2, sampling=SamplingParams(temperature=1.0)
        )
        self.assertFalse(result["policy"]["seed"] is not None)
        self.assertEqual(result["samples_generated"], 2)

    def test_no_sample_claims_that_training_happened(self):
        engine = StubEngine(["answer: 4", "answer: 4"])
        result = self_consistency(engine, "2+2=", samples=2, sampling=POLICY)
        self.assertFalse(result["training_performed"])
        self.assertFalse(result["trained_model_capability_verified"])


if __name__ == "__main__":
    unittest.main()
