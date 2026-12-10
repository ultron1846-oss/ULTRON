"""Tests for the 16-topic Mathematics word-problem router, verifier, and STEM taxonomy."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.math_word_problems import (  # noqa: E402
    MATH16_BENCHMARK_SUITE,
    MATH_TOPICS,
    SCIENCE_TOPICS,
    STEM_TOPICS,
    TECH_TOPICS,
    MathWordProblemEngine,
    classify_topic,
    evaluate_math16_suite,
    extract_boxed_answer,
    solve_math_deterministic,
)


class TaxonomyTests(unittest.TestCase):
    def test_all_56_requested_stem_topics_present(self) -> None:
        self.assertEqual(len(MATH_TOPICS), 16)
        self.assertEqual(len(SCIENCE_TOPICS), 20)
        self.assertEqual(len(TECH_TOPICS), 20)
        self.assertEqual(len(STEM_TOPICS), 56)

    def test_benchmark_suite_covers_all_16_math_topics_with_3_problems_each(self) -> None:
        counts: dict[str, int] = {}
        for item in MATH16_BENCHMARK_SUITE:
            counts[item.topic] = counts.get(item.topic, 0) + 1
        self.assertEqual(set(counts.keys()), set(MATH_TOPICS))
        for topic, n in counts.items():
            self.assertEqual(n, 3, f"{topic} should have 3 benchmark word problems")


class SolverAndEngineTests(unittest.TestCase):
    def test_extract_boxed_answer_handles_nested_latex_braces(self) -> None:
        text = r"Therefore the probability is \boxed{\frac{3}{4}} after simplifying."
        self.assertEqual(extract_boxed_answer(text), r"\frac{3}{4}")
        self.assertEqual(extract_boxed_answer("Step 1...\nFinal answer: 42"), "42")

    def test_all_48_math16_word_problems_solve_and_verify_exactly(self) -> None:
        engine = MathWordProblemEngine(backend=None)
        report = evaluate_math16_suite(engine)
        failures = [r for r in report["rows"] if not r["correct"]]
        self.assertEqual(
            failures,
            [],
            "Failed word problems:\n" + "\n".join(str(f) for f in failures[:10]),
        )
        self.assertEqual(report["total"], 48)
        self.assertEqual(report["correct"], 48)
        self.assertEqual(report["verified_count"], 48)
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["topics_covered"], 16)

    def test_unknown_open_ended_question_refuses_honestly_without_weights(self) -> None:
        engine = MathWordProblemEngine(backend=None)
        res = engine.answer("Explain intuitively why the halting problem is undecidable.")
        self.assertFalse(res.solved)
        self.assertEqual(res.status, "needs_weights")
        self.assertEqual(res.domain, "technology")

    def test_pretrained_backend_fallback_extracts_boxed_answer(self) -> None:
        class FakeBackend:
            name = "fake-qwen2.5-math"

            def generate_text(self, prompt: str, *, max_new_tokens: int = 256) -> str:
                return r"By Stokes theorem the circulation is \boxed{12}."

        engine = MathWordProblemEngine(backend=FakeBackend())
        res = engine.answer("Prove using Stokes theorem what the circulation around the curve is.")
        self.assertTrue(res.solved)
        self.assertEqual(res.answer, "12")
        self.assertEqual(res.model_used, "fake-qwen2.5-math")
        self.assertFalse(res.verified)  # free-form LLM proof is honestly flagged unverified

    def test_topic_classifier_routes_science_and_tech(self) -> None:
        sci = classify_topic("Calculate the kinetic energy of a 4 kg block moving at 5 m/s in mechanics.")
        self.assertEqual(sci.domain, "science")
        self.assertEqual(sci.topic, "classical_mechanics")

        tech = classify_topic("How does TCP congestion control work over computer networks?")
        self.assertEqual(tech.domain, "technology")
        self.assertEqual(tech.topic, "computer_networks")

    def test_deterministic_solver_fails_closed_on_division_by_zero(self) -> None:
        sol = solve_math_deterministic("A train travels 100 km in 0 hours. What is its average speed?")
        self.assertFalse(sol.solved)


class AskUltronCliTests(unittest.TestCase):
    def test_cli_eval_writes_metrics_json(self) -> None:
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import ask_ultron  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            rc = ask_ultron.main(["--eval", "--out", str(out)])
            self.assertEqual(rc, 0)
            metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["math16"]["accuracy"], 1.0)
            self.assertEqual(metrics["math16"]["topics_covered"], 16)
            self.assertEqual(metrics["loader_roundtrip"]["all_passed"], 1)


if __name__ == "__main__":
    unittest.main()
