"""Tests for repetition ("stuck in its own logic") detection.

The value of this module is that it reports a *number* for looping instead of an
impression. So it has to be specific: flag real degeneration, and stay quiet on
legitimate output such as long numbers, repeated digits inside an answer, and
short repeated punctuation.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.decoding import (  # noqa: E402
    find_line_loop,
    find_loop,
    loop_report,
    looks_truncated,
)


class CharacterLoopTests(unittest.TestCase):
    def test_repeated_phrase_is_detected(self) -> None:
        found = find_loop("step: 2+2=4 " * 6)
        self.assertTrue(found["looped"])
        self.assertEqual(found["repeats"] >= 4, True)
        self.assertIsNotNone(found["unit"])

    def test_digit_runs_need_a_strict_threshold(self) -> None:
        self.assertFalse(find_loop("9" * 12)["looped"], "twelve digits could be a number")
        self.assertTrue(find_loop("9" * 16)["looped"])

    def test_large_legitimate_number_is_not_a_loop(self) -> None:
        self.assertFalse(find_loop("answer: 1000000000")["looped"])
        self.assertFalse(find_loop("answer: 10000000")["looped"])

    def test_ordinary_numbers_are_not_loops(self) -> None:
        self.assertFalse(find_loop("answer: 1000000")["looped"])
        self.assertFalse(find_loop("answer: 123456789")["looped"])

    def test_normal_answer_is_not_a_loop(self) -> None:
        for text in ("5/24", "answer: 56/45", "step: 180-130=50\nanswer: 50"):
            self.assertFalse(find_loop(text)["looped"], text)

    def test_empty_and_non_string_inputs_are_safe(self) -> None:
        self.assertFalse(find_loop("")["looped"])
        self.assertFalse(find_loop(None)["looped"])

    def test_offset_points_at_the_loop(self) -> None:
        found = find_loop("abc" + "xy" * 6)
        self.assertTrue(found["looped"])
        self.assertGreaterEqual(found["offset"], 0)


class LineLoopTests(unittest.TestCase):
    def test_repeated_line_is_detected(self) -> None:
        text = "step: add\n" * 4
        self.assertTrue(find_line_loop(text)["looped"])

    def test_two_repeats_are_not_enough(self) -> None:
        self.assertFalse(find_line_loop("step: add\nstep: add\n")["looped"])

    def test_distinct_lines_are_fine(self) -> None:
        text = "step: convert\nstep: multiply\nanswer: 14.63\n"
        self.assertFalse(find_line_loop(text)["looped"])

    def test_blank_lines_do_not_count(self) -> None:
        self.assertFalse(find_line_loop("\n\n\n\n")["looped"])


class BatchReportTests(unittest.TestCase):
    def test_rate_is_computed_over_all_predictions(self) -> None:
        report = loop_report(["5/24", "step: x " * 6, "answer: 7", None])
        self.assertEqual(report["predictions"], 4)
        self.assertEqual(report["looped"], 1)
        self.assertAlmostEqual(report["loop_rate"], 0.25)

    def test_clean_batch_reports_zero(self) -> None:
        report = loop_report(["5/24", "answer: 7"])
        self.assertEqual(report["looped"], 0)
        self.assertEqual(report["loop_rate"], 0.0)

    def test_empty_batch_has_no_rate(self) -> None:
        report = loop_report([])
        self.assertIsNone(report["loop_rate"])


class TruncationTests(unittest.TestCase):
    def test_trace_without_answer_line_is_truncated(self) -> None:
        self.assertTrue(looks_truncated("step: convert 19%\nstep: multiply"))
        self.assertFalse(looks_truncated("step: convert\nanswer: 14.63"))
        self.assertTrue(looks_truncated(""))
        self.assertTrue(looks_truncated(None))


if __name__ == "__main__":
    unittest.main()
