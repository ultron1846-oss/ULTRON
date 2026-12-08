"""Every grade-12 answer is recomputed here by a different route than the generator's.

A corpus that teaches a wrong answer is worse than no corpus, and the way to catch that is
not to trust the formula twice. The tests parse the prompt text and recompute with `math`,
so a mistake in `answer_for` and a mistake in the topic would have to coincide.
"""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tools import grade12_bench  # noqa: E402
from ultron_core.bpe import train_bpe  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM  # noqa: E402
from ultron_core.grade12_math import (  # noqa: E402
    COPYABLE_TOPICS,
    TOPICS,
    GradeError,
    answer_for,
    capacity,
    context_report,
    examples,
    split,
    transfer_summary,
)
from ultron_core.sft import ChatFormat, InstructionExample  # noqa: E402

NUMBER = r"-?\d+"


def independent(prompt: str) -> int:
    """Recompute the answer from the prompt alone, with `math` rather than the generator."""
    if prompt.startswith("roots of x^2 - "):
        b = int(re.search(r"x\^2 - (\d+)x", prompt).group(1))
        return b
    if prompt.startswith("log"):
        base = int(re.match(r"log(\d+) of", prompt).group(1))
        n = int(re.search(NUMBER, prompt.split("of")[1]).group(0))
        return int(round(math.log(n, base)))
    if prompt.startswith("f=x^2*"):
        a = int(re.search(r"x\^2\*(\d+)", prompt).group(1))
        b = int(re.search(r"x\*(\d+)", prompt).group(1))
        d = int(re.search(r"f'\((\d+)\)", prompt).group(1))
        return 2 * a * d + b
    if prompt.startswith("sum ") and " step " in prompt:
        n, a, s = (int(x) for x in re.findall(NUMBER, prompt))
        return sum(a + i * s for i in range(n))
    if prompt.startswith("sum ") and " ratio " in prompt:
        n, a, r = (int(x) for x in re.findall(NUMBER, prompt))
        return int(a * (1 - r ** n) / (1 - r))
    if prompt.startswith("C("):
        n = int(re.search(NUMBER, prompt).group(0))
        return math.comb(n, 2)
    if prompt.startswith("det "):
        a, b, c, d = (int(x) for x in re.findall(NUMBER, prompt))
        return a * d - b * c
    if prompt.startswith("dot "):
        a, b, c, d = (int(x) for x in re.findall(NUMBER, prompt))
        return a * c + b * d
    if prompt.startswith("|"):
        a, b = (int(x) for x in re.findall(NUMBER, prompt))
        return int(math.isqrt(a * a + b * b))
    if prompt.startswith("slope through "):
        a, b, c, d = (int(x) for x in re.findall(NUMBER, prompt))
        return (d - b) // (c - a)
    raise AssertionError(f"no independent check for {prompt!r}")


class AnswerTests(unittest.TestCase):
    def test_every_topic_answer_matches_an_independent_computation(self):
        for name in TOPICS:
            for example in examples(name, 40, seed=5):
                self.assertEqual(example.answer, str(independent(example.prompt)),
                                 f"{name}: {example.prompt}")

    def test_answers_are_plain_integers(self):
        for name in TOPICS:
            for example in examples(name, 10, seed=2):
                self.assertRegex(example.answer, r"^-?\d+$", name)

    def test_the_corpus_has_ten_topics(self):
        self.assertEqual(len(TOPICS), 10)
        self.assertIn("derivative", TOPICS)
        self.assertIn("modulus", TOPICS)


class CorpusTests(unittest.TestCase):
    def test_examples_are_distinct(self):
        for name in TOPICS:
            prompts = [example.prompt for example in examples(name, 60, seed=7)]
            self.assertEqual(len(prompts), len(set(prompts)), name)

    def test_the_same_seed_generates_the_same_corpus(self):
        self.assertEqual(examples("det", 20, seed=3), examples("det", 20, seed=3))

    def test_a_held_out_split_is_disjoint(self):
        for name in TOPICS:
            count = min(120, capacity(name))
            train, held = split(name, count=count, held_out=max(2, count // 4), seed=1)
            self.assertTrue(train and held)
            self.assertEqual(len(train) + len(held), count)
            self.assertFalse({e.prompt for e in train} & {e.prompt for e in held}, name)

    def test_an_unknown_topic_is_refused(self):
        with self.assertRaises(GradeError):
            examples("topology", 5)

    def test_a_split_that_holds_out_everything_is_refused(self):
        with self.assertRaises(GradeError):
            split("det", count=10, held_out=10)

    def test_answer_for_refuses_an_unknown_topic(self):
        with self.assertRaises(GradeError):
            answer_for("topology", (1, 2))


class TransferAnalysisTests(unittest.TestCase):
    def test_copyable_topics_is_quadratic_sum_subset_of_topics(self):
        self.assertEqual(COPYABLE_TOPICS, frozenset({"quadratic-sum"}))
        self.assertTrue(COPYABLE_TOPICS <= set(TOPICS))

    def test_context_report_detects_items_exceeding_window(self):
        chat = ChatFormat()
        items = [
            InstructionExample(prompt="det 1 2 3 4?", answer="-2"),
            InstructionExample(prompt="roots of x^2 - 17x + 65: sum?", answer="17"),
        ]
        corpus = " ".join(e.prompt + " " + e.answer for e in items)
        tok = train_bpe(corpus, vocab_size=280, specials=chat.specials())
        wide = context_report(items, tok, context=64, format=chat)
        self.assertEqual(wide["examples"], 2)
        self.assertEqual(wide["over_context"], 0)
        self.assertTrue(wide["fits_all"])
        self.assertGreater(wide["max_total_tokens"], wide["max_prompt_tokens"])
        self.assertGreater(wide["mean_prompt_tokens"], 0.0)

        tight_ctx = wide["max_total_tokens"] - 1
        tight = context_report(items, tok, context=tight_ctx, format=chat)
        self.assertGreaterEqual(tight["over_context"], 1)
        self.assertFalse(tight["fits_all"])

    def test_context_report_rejects_empty_or_tiny_context(self):
        chat = ChatFormat()
        tok = train_bpe("1 + 1 = 2", vocab_size=270, specials=chat.specials())
        with self.assertRaises(GradeError):
            context_report([], tok, context=48, format=chat)
        with self.assertRaises(GradeError):
            context_report([InstructionExample("a?", "1")], tok, context=1, format=chat)

    def test_transfer_summary_separates_copyable_and_computed_topics(self):
        before = {name: 0.0 for name in TOPICS}
        after = {name: 0.0 for name in TOPICS}
        after["quadratic-sum"] = 0.9
        after["derivative"] = 0.45
        baseline = {name: 0.0 for name in TOPICS}
        baseline["quadratic-sum"] = 0.95
        baseline["derivative"] = 0.15

        summary = transfer_summary(before, after, baseline=baseline)
        self.assertAlmostEqual(summary["mean_before"], 0.0)
        self.assertAlmostEqual(summary["mean_after"], 0.135)
        self.assertAlmostEqual(summary["copyable_mean_after"], 0.9)
        self.assertAlmostEqual(summary["computed_mean_after"], 0.45 / 9)
        self.assertAlmostEqual(summary["deltas"]["derivative"], 0.45)
        self.assertAlmostEqual(summary["vs_baseline"]["quadratic-sum"], -0.05)
        self.assertAlmostEqual(summary["vs_baseline"]["derivative"], 0.30)

    def test_transfer_summary_rejects_mismatched_or_empty_topics(self):
        with self.assertRaises(GradeError):
            transfer_summary({}, {})
        with self.assertRaises(GradeError):
            transfer_summary({"det": 0.0}, {"dot": 0.0})
        with self.assertRaises(GradeError):
            transfer_summary({"det": 0.0}, {"det": 0.1}, baseline={"dot": 0.0})


class Grade12BenchTests(unittest.TestCase):
    def test_checkpoint_run_records_context_and_arithmetic_retention(self):
        chat = ChatFormat()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            out = Path(tmp) / "out"
            ckpt.mkdir()
            tok = train_bpe("What is 1 + 2? 3 What is 4 + 5? 9 ", vocab_size=270,
                            specials=chat.specials())
            tok.save(ckpt / "tokenizer.json")
            cfg = LMConfig(vocab_size=tok.vocab_size, context=48, hidden_size=16,
                           num_layers=1, num_heads=2, num_kv_heads=1)
            model = UltronLM(cfg, seed=0)
            torch.save({"model": model.state_dict(), "lm_config": cfg.as_dict()},
                       ckpt / "checkpoint.pt")
            (ckpt / "metrics.json").write_text(json.dumps({
                "held_out_by_task": {
                    "single": [
                        {"prompt": "What is 1 + 2?", "answer": "3"},
                        {"prompt": "What is 4 + 5?", "answer": "9"},
                    ]
                }
            }), encoding="utf-8")

            rc = grade12_bench.main([
                "--per-topic", "6", "--held-out", "2", "--steps", "2",
                "--batch-size", "2", "--checkpoint", str(ckpt),
                "--out", str(out), "--threads", "1",
            ])
            self.assertEqual(rc, 0)
            metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["checkpoint"], str(ckpt))
            self.assertIn("context_report", metrics)
            self.assertTrue(metrics["context_report"]["fits_all"])
            self.assertIn("computed_mean_after", metrics)
            self.assertIn("copyable_mean_after", metrics)
            self.assertIn("arithmetic", metrics)
            self.assertEqual(metrics["arithmetic"]["before"]["examples"], 2)
            self.assertEqual(metrics["arithmetic"]["after"]["examples"], 2)


class ScratchpadTests(unittest.TestCase):
    def test_the_worked_line_scores_the_same_answer_it_explains(self):
        from ultron_core.arithmetic_tasks import final_integer
        from ultron_core.grade12_math import examples

        for name in TOPICS:
            plain = {e.prompt: e.answer for e in examples(name, 8, seed=3)}
            for example in examples(name, 8, seed=3, scratch=True):
                self.assertIn("=", example.answer, name)
                self.assertEqual(str(final_integer(example.answer)), plain[example.prompt], name)

    def test_the_working_line_is_ascii_and_short(self):
        from ultron_core.grade12_math import examples

        for name in TOPICS:
            for example in examples(name, 6, seed=9, scratch=True):
                self.assertTrue(example.answer.isascii(), name)
                self.assertLess(len(example.answer), 80, name)


if __name__ == "__main__":
    unittest.main()
