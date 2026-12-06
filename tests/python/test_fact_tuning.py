"""The replay mixer, on inputs small enough to reason about by hand."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from fact_tuning import interleave  # noqa: E402


class InterleaveTests(unittest.TestCase):
    primary = ["a", "b", "c", "d"]
    replay = ["r1", "r2"]

    def test_a_zero_fraction_returns_the_primary_list_unchanged(self):
        self.assertEqual(interleave(self.primary, self.replay, 0.0), self.primary)

    def test_an_empty_replay_pool_is_not_a_crash(self):
        self.assertEqual(interleave(self.primary, [], 0.5), self.primary)

    def test_a_quarter_of_the_slots_are_replay_and_order_is_kept(self):
        mixed = interleave(self.primary, self.replay, 0.25)
        self.assertEqual([item for item in mixed if item in self.primary], self.primary)
        self.assertEqual(len(mixed), len(self.primary) + 1)
        self.assertEqual(mixed.index("r1"), len(self.primary))

    def test_the_replay_pool_cycles_rather_than_repeating_its_first_item(self):
        mixed = interleave(["a", "b", "c", "d", "e", "f", "g", "h"], self.replay, 0.5)
        self.assertIn("r1", mixed)
        self.assertIn("r2", mixed)


if __name__ == "__main__":
    unittest.main()
