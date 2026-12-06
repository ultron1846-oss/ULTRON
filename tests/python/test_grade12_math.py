"""Every grade-12 answer is recomputed here by a different route than the generator's.

A corpus that teaches a wrong answer is worse than no corpus, and the way to catch that is
not to trust the formula twice. The tests parse the prompt text and recompute with `math`,
so a mistake in `answer_for` and a mistake in the topic would have to coincide.
"""

from __future__ import annotations

import math
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ultron_core.grade12_math import (  # noqa: E402
    TOPICS,
    GradeError,
    capacity,
    answer_for,
    examples,
    split,
)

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


if __name__ == "__main__":
    unittest.main()
