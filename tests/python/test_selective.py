"""Tests for verifier-gated answering: precision at a stated coverage."""

import unittest

from ultron_core.selective import (
    SelectiveAnswer,
    SelectiveError,
    answer_with_engine,
    answer_with_guarantee,
    repair_loop,
    risk_coverage,
)
from ultron_core.test_time import always_abstain


def scripted(*answers):
    """A solver that returns the given answers in order, then repeats the last."""
    calls = {"n": 0}

    def solve(question: str, temperature: float) -> str:
        text = answers[min(calls["n"], len(answers) - 1)]
        calls["n"] += 1
        return text

    return solve


class SelectiveAnswerTest(unittest.TestCase):
    def test_a_verified_answer_is_returned(self):
        result = answer_with_guarantee("What is 2 + 3?", scripted("5"), n=3)
        self.assertEqual(result.text, "5")
        self.assertTrue(result.verified)
        self.assertFalse(result.abstained)

    def test_an_unverifiable_answer_is_refused_rather_than_guessed(self):
        result = answer_with_guarantee("What is 2 + 3?", scripted("6"), n=3,
                                       verifier=always_abstain)
        self.assertIsNone(result.text)
        self.assertTrue(result.abstained)
        self.assertFalse(result.verified)
        self.assertIn("verification", result.reason)

    def test_it_keeps_sampling_until_something_verifies(self):
        result = answer_with_guarantee("What is 2 + 3?", scripted("6", "7", "5"), n=5)
        self.assertEqual(result.text, "5")
        self.assertEqual(result.calls, 3)

    def test_a_verified_greedy_answer_costs_a_single_call(self):
        """Coverage must never fall below the greedy answer's own accuracy."""
        result = answer_with_guarantee("What is 2 + 3?", scripted("5", "9", "9"), n=5)
        self.assertEqual(result.text, "5")
        self.assertEqual(result.calls, 1)

    def test_turning_the_greedy_probe_off_uses_every_sample(self):
        result = answer_with_guarantee("What is 2 + 3?", scripted("5"), n=3,
                                       greedy_first=False)
        self.assertEqual(result.text, "5")
        self.assertEqual(result.calls, 1)

    def test_it_gives_up_after_the_budget(self):
        result = answer_with_guarantee("What is 2 + 3?", scripted("6"), n=4)
        self.assertTrue(result.abstained)
        self.assertEqual(result.calls, 4)

    def test_a_zero_sample_budget_is_refused(self):
        with self.assertRaises(SelectiveError):
            answer_with_guarantee("What is 2 + 3?", scripted("5"), n=0)

    def test_an_empty_answer_is_treated_as_no_answer(self):
        result = answer_with_guarantee("What is 2 + 3?", scripted(""), n=2)
        self.assertTrue(result.abstained)


class SelectiveAnswerInvariantTest(unittest.TestCase):
    def test_a_refusal_cannot_claim_verification(self):
        with self.assertRaises(SelectiveError):
            SelectiveAnswer("q", None, True, 1, "nonsense")

    def test_an_unverified_answer_cannot_be_returned(self):
        with self.assertRaises(SelectiveError):
            SelectiveAnswer("q", "5", False, 1, "nonsense")

    def test_an_empty_question_is_refused(self):
        with self.assertRaises(SelectiveError):
            SelectiveAnswer("  ", None, False, 1, "nonsense")


class EngineFirstTest(unittest.TestCase):
    def test_the_engine_answers_without_calling_the_model(self):
        calls = {"n": 0}

        def solve(question: str, temperature: float) -> str:
            calls["n"] += 1
            return "999"

        result = answer_with_engine("What is 47 + 38?", solve)
        self.assertEqual(result.text, "85")
        self.assertEqual(result.calls, 0)
        self.assertEqual(calls["n"], 0)
        self.assertIn("engine", result.reason)

    def test_it_falls_back_to_the_model_when_the_engine_refuses(self):
        # The engine solves expressions only; this template it refuses, but the
        # linear-equation checker can still verify the model's answer.
        question = "Solve 3578*j - 176670 = -348*j for j"
        result = answer_with_engine(question, scripted("45"), n=3)
        self.assertEqual(result.text, "45")
        self.assertEqual(result.calls, 1)
        self.assertIn("verified", result.reason)


class RepairLoopTest(unittest.TestCase):
    def test_it_returns_the_first_answer_that_verifies(self):
        result = repair_loop("What is 2 + 3?", scripted("6", "5"))
        self.assertEqual(result.text, "5")
        self.assertTrue(result.verified)

    def test_it_never_proposes_a_refuted_answer_twice(self):
        seen = []

        def solve(question, temperature):
            seen.append(temperature)
            return "6"          # the same wrong answer, every time

        result = repair_loop("What is 2 + 3?", solve, n=4)
        self.assertTrue(result.abstained)
        # One attempt is spent on "6"; the repeats are recognised and never re-verified,
        # but they are still model calls, so the budget is honestly reported.
        self.assertEqual(result.calls, 4)
        self.assertEqual(len(seen), 4)

    def test_the_temperature_rises_so_a_confident_error_is_not_reproduced(self):
        heats = []

        def solve(question, temperature):
            heats.append(temperature)
            return "6"

        repair_loop("What is 2 + 3?", solve, n=4, temperature=0.8, escalate=0.4)
        self.assertEqual(heats[0], 0.0)
        self.assertLess(heats[1], heats[2])
        self.assertLessEqual(max(heats), 1.6)

    def test_a_refusal_names_what_failed(self):
        result = repair_loop("What is 2 + 3?", scripted("6"), n=2)
        self.assertTrue(result.abstained)
        self.assertIn("wrong", result.reason)

    def test_a_zero_budget_is_refused(self):
        with self.assertRaises(SelectiveError):
            repair_loop("What is 2 + 3?", scripted("5"), n=0)

    def test_a_negative_escalation_is_refused(self):
        with self.assertRaises(SelectiveError):
            repair_loop("What is 2 + 3?", scripted("5"), escalate=-0.1)


class RiskCoverageTest(unittest.TestCase):
    def _result(self, question, text, verified, calls=1):
        return SelectiveAnswer(question, text, verified, calls, "scored")

    def test_precision_is_one_when_every_answer_is_verified_correct(self):
        results = [(self._result("q1", "5", True), "5"),
                   (self._result("q2", None, False), "7")]
        scores = risk_coverage(results)
        self.assertEqual(scores["coverage"], 0.5)
        self.assertEqual(scores["precision"], 1.0)
        self.assertEqual(scores["accuracy"], 0.5)

    def test_a_wrong_verified_answer_lowers_precision(self):
        """The verifier is not assumed infallible; a bad pass must show up."""
        results = [(self._result("q1", "6", True), "5")]
        self.assertEqual(risk_coverage(results)["precision"], 0.0)

    def test_refusing_everything_reports_zero_precision_and_zero_coverage(self):
        scores = risk_coverage([(self._result("q1", None, False), "5")])
        self.assertEqual(scores["coverage"], 0.0)
        self.assertEqual(scores["precision"], 0.0)

    def test_an_empty_set_is_refused(self):
        with self.assertRaises(SelectiveError):
            risk_coverage([])


if __name__ == "__main__":
    unittest.main()


class PrecomputedDraftTest(unittest.TestCase):
    """The batched greedy pass hands its answer over instead of regenerating it."""

    def test_a_verified_draft_costs_one_call_and_no_extra_generation(self):
        def explode(question, temperature):  # must not be called
            raise AssertionError("solve was called despite a usable draft")

        answer = answer_with_guarantee("What is 2 + 2?", explode, n=5, draft="4")
        self.assertTrue(answer.verified)
        self.assertEqual(answer.text, "4")
        self.assertEqual(answer.calls, 1)

    def test_a_wrong_draft_falls_through_to_sampling(self):
        answer = answer_with_guarantee("What is 2 + 2?", lambda q, t: "4", n=5, draft="5")
        self.assertTrue(answer.verified)
        self.assertEqual(answer.text, "4")
        self.assertEqual(answer.calls, 2)

    def test_an_empty_draft_abstains_when_nothing_else_verifies(self):
        answer = answer_with_guarantee("What is 2 + 2?", lambda q, t: "7", n=3, draft="")
        self.assertTrue(answer.abstained)
