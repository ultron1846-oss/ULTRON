"""The capacity trial has to mean the same thing every time it is run."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from grade12_bench import shape_for  # noqa: E402
from ultron_core.grade12_math import TOPICS, capacity, split  # noqa: E402
from ultron_core.size_ladder import parameters, Rung  # noqa: E402


class ShapeTests(unittest.TestCase):
    def test_no_rung_means_the_flags_are_used_verbatim(self):
        self.assertEqual(shape_for(None, 96, 3, 4), (96, 3, 4))

    def test_a_rung_resolves_to_its_ladder_shape(self):
        self.assertEqual(shape_for("796k", 128, 4, 4), (128, 4, 4))
        self.assertEqual(shape_for("5.7M", 128, 4, 4), (256, 8, 4))

    def test_a_rung_and_an_explicit_shape_cannot_both_win(self):
        with self.assertRaises(SystemExit):
            shape_for("5.7M", 192, 6, 4)

    def test_an_unknown_rung_is_refused(self):
        with self.assertRaises(SystemExit):
            shape_for("900M", 128, 4, 4)

    def test_the_resolved_shape_is_the_size_the_rung_claims(self):
        hidden, layers, heads = shape_for("5.7M", 128, 4, 4)
        rung = Rung("check", hidden_size=hidden, num_layers=layers, num_heads=heads)
        self.assertEqual(parameters(rung, 320, 48), 5_723_392)


class CorpusTests(unittest.TestCase):
    def test_every_topic_can_fill_a_held_out_split(self):
        for name in TOPICS:
            count = min(60, capacity(name))
            train, held = split(name, count=count, held_out=max(2, count // 5))
            self.assertTrue(train and held, name)

    def test_the_small_topics_are_the_ones_that_report_a_capacity(self):
        small = {name for name in TOPICS if capacity(name) < 200}
        self.assertIn("log", small)
        self.assertIn("comb2", small)


if __name__ == "__main__":
    unittest.main()
