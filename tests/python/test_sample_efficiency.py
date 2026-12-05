"""Contract tests for tools/sample_efficiency.py.

The claim this tool makes is a comparison between two training runs, so the properties
that keep the comparison fair are what the tests pin:

  * the data subsets are nested - the 10% draw is contained in the 100% one, not an
    independent sample that could be easier by luck;
  * the working is scored as working: a transcript missing one of its required
    arithmetic facts does not count, even when the final number is right;
  * the two styles ask the same question, so only the taught answer differs.

They use tiny inputs; the numbers are in docs/GENERATIONS.md, not here.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sample_efficiency import STYLES, subset, working_facts  # noqa: E402
from ultron_core.arithmetic_tasks import examples  # noqa: E402
from ultron_core.sft import ChatFormat  # noqa: E402


class SubsetTest(unittest.TestCase):
    def test_the_small_draw_is_contained_in_the_large_one(self):
        items = examples("two-step")
        small, large = subset(items, 0.05, 0), subset(items, 1.0, 0)
        self.assertEqual(len(small), 500)
        self.assertEqual(len(large), 10_000)
        prompts = {item.prompt for item in large}
        self.assertTrue(all(item.prompt in prompts for item in small))
        # Contained, and the same items in the same corpus order - not a reordering.
        self.assertEqual(small, [item for item in large if item.prompt in
                                 {draw.prompt for draw in small}])

    def test_a_fraction_outside_the_unit_interval_is_refused(self):
        with self.assertRaises(SystemExit):
            subset(examples("two-step")[:10], 0.0, 0)
        with self.assertRaises(SystemExit):
            subset(examples("two-step")[:10], 1.5, 0)

    def test_a_tiny_fraction_still_yields_one_example(self):
        self.assertEqual(len(subset(examples("two-step")[:10], 0.01, 0)), 1)


class WorkingTest(unittest.TestCase):
    def test_every_required_fact_is_extracted(self):
        text = "8+9=17; 2+0=2; 17*2=34; 34"
        self.assertGreaterEqual(working_facts(text),
                                {(8, "+", 9, 17), (2, "+", 0, 2), (17, "*", 2, 34)})

    def test_a_missing_step_is_not_credited(self):
        correct = "8+9=17; 2+0=2; 17*2=34; 34"
        missing = "8+9=17; 2+0=2; 34"
        required = working_facts(correct)
        self.assertFalse(working_facts(missing) >= required)

    def test_a_wrong_intermediate_value_is_not_credited(self):
        text = "8+9=16; 2+0=2; 16*2=32; 32"
        required = {(8, "+", 9, 17), (2, "+", 0, 2), (17, "*", 2, 34)}
        self.assertFalse(working_facts(text) >= required)


class StyleTest(unittest.TestCase):
    def test_both_styles_name_a_task_that_exists(self):
        for style, task in STYLES.items():
            self.assertTrue(examples(task), style)

    def test_the_two_styles_ask_the_same_question(self):
        chat = ChatFormat()
        direct = examples(STYLES["direct"])
        scratch = examples(STYLES["scratchpad"])
        self.assertEqual([item.prompt for item in direct[:5]],
                         [item.prompt for item in scratch[:5]])
        self.assertNotEqual(chat.answer_text(direct[0]), chat.answer_text(scratch[0]))


if __name__ == "__main__":
    unittest.main()
