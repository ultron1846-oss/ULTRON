"""Tests for best-of-N, critic-refine and ensemble selection."""

import json
import tempfile
import unittest
from pathlib import Path

from ultron_core.test_time import (
    BudgetError,
    CallBudget,
    Candidate,
    Outcome,
    TestTimeError,
    Verdict,
    always_abstain,
    arithmetic_verifier,
    best_of_n,
    critic_refine,
    ensemble,
    majority,
    summarise,
)

QUESTION = "What is 17 + 26?"
RIGHT = "43"
WRONG = "41"


def scripted(answers):
    """A solver that returns the given answers in order and counts its calls."""
    calls = []

    def solve(question, temperature):
        calls.append((question, temperature))
        return answers[min(len(calls) - 1, len(answers) - 1)]

    return solve, calls


class VerdictTest(unittest.TestCase):
    def test_an_unchecked_verdict_cannot_claim_correctness(self):
        with self.assertRaises(TestTimeError):
            Verdict(checked=False, correct=True, reason="nope")

    def test_scores(self):
        self.assertEqual(Verdict(True, True, "ok").score, 1.0)
        self.assertEqual(Verdict(True, False, "no").score, 0.0)
        self.assertEqual(Verdict(False, None, "?").score, 0.0)
        self.assertTrue(Verdict(False, None, "?").abstained)


class ArithmeticVerifierTest(unittest.TestCase):
    def test_verified_refuted_and_abstained(self):
        self.assertTrue(arithmetic_verifier(QUESTION, RIGHT).correct)
        self.assertFalse(arithmetic_verifier(QUESTION, WRONG).correct)
        abstained = arithmetic_verifier(QUESTION, "forty-three")
        self.assertIsNone(abstained.correct)
        self.assertTrue(abstained.abstained)

    def test_an_empty_answer_abstains_rather_than_passing(self):
        self.assertTrue(arithmetic_verifier(QUESTION, "   ").abstained)

    def test_policy_abstention_never_passes(self):
        self.assertTrue(always_abstain(QUESTION, RIGHT).abstained)

    def test_non_strings_are_refused(self):
        with self.assertRaises(TestTimeError):
            arithmetic_verifier(QUESTION, None)  # type: ignore[arg-type]


class BudgetTest(unittest.TestCase):
    def test_spending_and_remaining(self):
        budget = CallBudget(limit=3)
        budget.spend()
        self.assertEqual(budget.used, 1)
        self.assertEqual(budget.remaining, 2)
        budget.spend(2)
        self.assertEqual(budget.remaining, 0)

    def test_overdrawing_raises(self):
        budget = CallBudget(limit=1)
        budget.spend()
        with self.assertRaises(BudgetError):
            budget.spend()

    def test_invalid_budgets(self):
        for kwargs in (dict(limit=0), dict(limit=-1), dict(limit=2, used=3), dict(limit=2, used=-1)):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TestTimeError):
                    CallBudget(**kwargs)
        budget = CallBudget(limit=2)
        with self.assertRaises(TestTimeError):
            budget.spend(0)


class MajorityTest(unittest.TestCase):
    def verdict(self):
        return Verdict(True, False, "no")

    def test_the_most_common_answer_wins(self):
        candidates = [Candidate("41", self.verdict()), Candidate("43", self.verdict()),
                      Candidate("41", self.verdict())]
        self.assertEqual(majority(candidates), "41")

    def test_ties_go_to_the_earliest_candidate(self):
        candidates = [Candidate("43", self.verdict()), Candidate("41", self.verdict())]
        self.assertEqual(majority(candidates), "43")

    def test_normalisation_merges_typographic_variants(self):
        candidates = [Candidate("43", self.verdict()), Candidate("43.", self.verdict()),
                      Candidate("41", self.verdict())]
        self.assertEqual(majority(candidates), "43")

    def test_no_candidates_is_an_error(self):
        with self.assertRaises(TestTimeError):
            majority([])


class BestOfNTest(unittest.TestCase):
    def test_early_exit_stops_at_the_first_verified_answer(self):
        solve, calls = scripted([RIGHT, WRONG, WRONG])
        outcome = best_of_n(QUESTION, solve, n=4)
        self.assertEqual(outcome.answer, RIGHT)
        self.assertEqual(len(calls), 1)
        self.assertEqual(outcome.calls, 1)
        self.assertTrue(outcome.verified)

    def test_without_early_exit_every_sample_is_taken_and_verified_wins(self):
        solve, calls = scripted([WRONG, WRONG, RIGHT, WRONG])
        outcome = best_of_n(QUESTION, solve, n=4, early_exit=False)
        self.assertEqual(len(calls), 4)
        self.assertEqual(outcome.answer, RIGHT, "a verified answer beats a plurality")

    def test_when_nothing_verifies_the_majority_is_returned(self):
        solve, _ = scripted(["40", "42", "42"])
        outcome = best_of_n(QUESTION, solve, n=3, early_exit=False)
        self.assertEqual(outcome.answer, "42")
        self.assertFalse(outcome.verified)

    def test_the_ceiling_is_measured_against_the_reference_not_the_verifier(self):
        """`oracle_pass` used to return the verifier's own verdict - a ceiling that could
        never disagree with selection. It now needs the reference answer."""
        solve, _ = scripted([WRONG, WRONG, RIGHT])
        outcome = best_of_n(QUESTION, solve, n=3, early_exit=False)
        self.assertTrue(outcome.matched(RIGHT))
        self.assertFalse(outcome.matched("999"))
        self.assertEqual(outcome.summary()["candidates"], 3.0)

    def test_a_budget_stops_the_search(self):
        solve, calls = scripted(["40"])
        budget = CallBudget(limit=2)
        outcome = best_of_n(QUESTION, solve, n=5, early_exit=False, budget=budget)
        self.assertEqual(len(calls), 2)
        self.assertEqual(budget.remaining, 0)
        self.assertEqual(outcome.calls, 2)

    def test_arguments_are_validated(self):
        solve, _ = scripted([RIGHT])
        with self.assertRaises(TestTimeError):
            best_of_n(QUESTION, solve, n=0)
        with self.assertRaises(TestTimeError):
            best_of_n(QUESTION, solve, temperature=9.0)
        with self.assertRaises(TestTimeError):
            best_of_n(QUESTION, None)  # type: ignore[arg-type]

    def test_the_temperature_reaches_the_solver(self):
        seen = []

        def solve(question, temperature):
            seen.append(temperature)
            return WRONG

        best_of_n(QUESTION, solve, n=2, temperature=0.7, early_exit=False)
        self.assertEqual(seen, [0.7, 0.7])


class CriticRefineTest(unittest.TestCase):
    def test_a_verified_first_draft_skips_the_critic_entirely(self):
        critiques = []

        def critique(question, draft, verdict):
            critiques.append(verdict)
            return "looks fine"

        outcome = critic_refine(QUESTION, scripted([RIGHT])[0], critique,
                                lambda q, d, c: d, rounds=3)
        self.assertEqual(outcome.answer, RIGHT)
        self.assertEqual(critiques, [])
        self.assertEqual(outcome.calls, 1)

    def test_the_critic_sees_the_refutation_and_the_refiner_fixes_the_draft(self):
        seen = []

        def critique(question, draft, verdict):
            seen.append(verdict)
            return f"the tool recomputed this and disagrees: {draft} is wrong"

        def refine(question, draft, review):
            return RIGHT if "disagrees" in review else draft

        outcome = critic_refine(QUESTION, scripted([WRONG])[0], critique, refine, rounds=2)
        self.assertEqual(outcome.answer, RIGHT)
        self.assertTrue(outcome.verified)
        self.assertEqual(len(seen), 1)
        self.assertFalse(seen[0].correct)
        self.assertEqual([candidate.source for candidate in outcome.candidates],
                         ["draft", "refine_1"])

    def test_zero_rounds_is_a_single_draft(self):
        outcome = critic_refine(QUESTION, scripted([WRONG])[0], lambda q, d, v: "x",
                                lambda q, d, c: RIGHT, rounds=0)
        self.assertEqual(outcome.answer, WRONG)
        self.assertEqual(outcome.calls, 1)

    def test_arguments_are_validated(self):
        solve = scripted([RIGHT])[0]
        with self.assertRaises(TestTimeError):
            critic_refine(QUESTION, solve, "not callable", lambda q, d, c: d)  # type: ignore[arg-type]
        with self.assertRaises(TestTimeError):
            critic_refine(QUESTION, solve, lambda q, d, v: "x", lambda q, d, c: d, rounds=-1)


class EnsembleTest(unittest.TestCase):
    def test_the_first_verified_solver_wins(self):
        solvers = {
            "weak": lambda question, temperature: WRONG,
            "strong": lambda question, temperature: RIGHT,
            "unused": lambda question, temperature: "0",
        }
        outcome = ensemble(QUESTION, solvers)
        self.assertEqual(outcome.answer, RIGHT)
        self.assertEqual([candidate.source for candidate in outcome.candidates],
                         ["weak", "strong"])
        self.assertEqual(outcome.calls, 2)

    def test_order_is_honoured(self):
        solvers = {"a": lambda q, t: RIGHT, "b": lambda q, t: RIGHT}
        outcome = ensemble(QUESTION, solvers, order=["b", "a"])
        self.assertEqual(outcome.candidates[0].source, "b")
        self.assertEqual(outcome.calls, 1)

    def test_nothing_verified_falls_back_to_the_majority(self):
        solvers = {"a": lambda q, t: "40", "b": lambda q, t: "40", "c": lambda q, t: "41"}
        outcome = ensemble(QUESTION, solvers)
        self.assertEqual(outcome.answer, "40")
        self.assertFalse(outcome.verified)

    def test_bad_configurations_are_refused(self):
        with self.assertRaises(TestTimeError):
            ensemble(QUESTION, {})
        with self.assertRaises(TestTimeError):
            ensemble(QUESTION, {"a": lambda q, t: RIGHT}, order=["missing"])


class SummaryTest(unittest.TestCase):
    def test_rates_and_calls(self):
        outcomes = [
            Outcome(answer=RIGHT, calls=1, candidates=[Candidate(RIGHT, Verdict(True, True, "ok"))]),
            Outcome(answer=WRONG, calls=3, candidates=[Candidate(WRONG, Verdict(True, False, "no"))]),
        ]
        summary = summarise(outcomes)
        self.assertAlmostEqual(summary["verified_rate"], 0.5)
        self.assertAlmostEqual(summary["mean_calls"], 2.0)
        self.assertEqual(summary["max_calls"], 3.0)
        with self.assertRaises(TestTimeError):
            summarise([])


class HeldOutLoaderTest(unittest.TestCase):
    """The evaluation must be able to score exactly the examples never trained on."""

    def _loader(self):
        try:
            from tools.test_time_eval import held_out_sets
        except ImportError as exc:  # torch is an optional dependency here
            self.skipTest(f"evaluation tool unavailable: {exc}")
        return held_out_sets

    def test_it_returns_the_recorded_prompts_and_answers(self):
        held_out_sets = self._loader()
        payload = {"held_out_by_task": {
            "single": [{"prompt": "What is 2 + 3?", "answer": "5"}],
            "triple": [{"prompt": "What is 1 + 1 + 1?", "answer": "3"},
                       {"prompt": "What is 4 + 4 + 4?", "answer": "12"}]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "metrics.json")
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(held_out_sets(path), {
                "single": [("What is 2 + 3?", "5")],
                "triple": [("What is 1 + 1 + 1?", "3"), ("What is 4 + 4 + 4?", "12")]})

    def test_a_metrics_file_naming_an_unknown_task_is_refused(self):
        held_out_sets = self._loader()
        payload = {"held_out_by_task": {
            "quadratic": [{"prompt": "What is 2 + 3?", "answer": "5"}]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "metrics.json")
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(SystemExit) as raised:
                held_out_sets(path)
            self.assertIn("quadratic", str(raised.exception))

    def test_a_metrics_file_without_the_key_is_refused(self):
        held_out_sets = self._loader()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "metrics.json")
            path.write_text(json.dumps({"held_out_examples": 25}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                held_out_sets(path)

    def test_an_empty_recorded_set_is_refused(self):
        held_out_sets = self._loader()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "metrics.json")
            path.write_text(json.dumps({"held_out_by_task": {"single": []}}),
                            encoding="utf-8")
            with self.assertRaises(SystemExit):
                held_out_sets(path)


if __name__ == "__main__":
    unittest.main()


class SolveManyTest(unittest.TestCase):
    """The batched path must select exactly like the sample-by-sample path."""

    def test_a_batch_of_samples_is_verified_and_the_first_correct_one_wins(self):
        def many(question, n, temperature):
            self.assertEqual((n, temperature), (3, 0.5))
            return ["3", "4", "5"]

        outcome = best_of_n("What is 2 + 2?", lambda q, t: "0", n=3, temperature=0.5,
                            solve_many=many)
        self.assertEqual(outcome.answer, "4")
        self.assertEqual(outcome.calls, 3)
        self.assertEqual(len(outcome.candidates), 3)

    def test_a_batch_with_nothing_correct_falls_back_the_same_way(self):
        outcome = best_of_n("What is 2 + 2?", lambda q, t: "0", n=3, temperature=0.5,
                            solve_many=lambda q, n, t: ["7", "7", "8"])
        self.assertEqual(outcome.answer, "7")  # the plurality, as without batches

    def test_a_batch_never_draws_more_than_the_budget(self):
        drawn = []

        def many(question, n, temperature):
            drawn.append(n)
            return ["1"] * n

        budget = CallBudget(limit=2)
        outcome = best_of_n("What is 2 + 2?", lambda q, t: "0", n=5, temperature=0.5,
                            budget=budget, solve_many=many)
        self.assertEqual(drawn, [2])
        self.assertEqual(outcome.calls, 2)
