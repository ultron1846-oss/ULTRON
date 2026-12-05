"""Tests for the arithmetic task definitions every measurement draws on."""

import random
import unittest

from ultron_core.answer_checking import identify_and_check
from ultron_core.arithmetic_tasks import (
    TASKS,
    ArithmeticTask,
    TaskError,
    addition_prompt,
    examples,
    split,
)


class TaskDefinitionTest(unittest.TestCase):
    def test_the_known_tasks_have_the_expected_sizes(self):
        self.assertEqual(len(TASKS["single"]), 100)
        self.assertEqual(len(TASKS["double"]), 10_000)
        self.assertEqual(len(TASKS["no-carry"]), 5_500)
        self.assertEqual(len(TASKS["triple"]), 1_000)

    def test_prompts_are_unique_so_no_question_appears_twice(self):
        for name in TASKS:
            items = examples(name)
            self.assertEqual(len({item.prompt for item in items}), len(items), name)

    def test_a_prompt_reads_the_way_a_person_would_ask_it(self):
        self.assertEqual(addition_prompt((2, 3)), "What is 2 + 3?")
        self.assertEqual(addition_prompt((7, 8, 9)), "What is 7 + 8 + 9?")

    def test_the_no_carry_task_really_does_not_carry(self):
        for left, right in TASKS["no-carry"].operands:
            self.assertLess(left % 10 + right % 10, 10, (left, right))

    def test_every_label_survives_the_exact_checker(self):
        """The dataset's answers are recomputed independently, not trusted."""
        generator = random.Random(0)
        for name in TASKS:
            items = examples(name)
            for item in generator.sample(items, min(150, len(items))):
                verdict = identify_and_check(item.prompt, item.answer)
                self.assertTrue(verdict["checked"], item)
                self.assertTrue(verdict["verified"], item)

    def test_an_unknown_task_is_refused_and_says_what_exists(self):
        with self.assertRaises(TaskError) as raised:
            examples("quadratic")
        self.assertIn("quadratic", str(raised.exception))
        self.assertIn("double", str(raised.exception))

    def test_a_task_with_no_operands_is_refused(self):
        with self.assertRaises(TaskError):
            ArithmeticTask("empty", (), "nothing")

    def test_a_single_value_operand_is_refused(self):
        with self.assertRaises(TaskError):
            ArithmeticTask("lonely", ((1,),), "one value is not a sum")


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.items = examples("single")

    def test_the_halves_are_disjoint_and_together_are_the_whole_set(self):
        train, validation = split(self.items, held_out=25, seed=0)
        self.assertEqual(len(train) + len(validation), len(self.items))
        self.assertFalse({item.prompt for item in train} & {item.prompt for item in validation})
        self.assertEqual({item.prompt for item in train} | {item.prompt for item in validation},
                         {item.prompt for item in self.items})

    def test_the_same_seed_gives_the_same_split(self):
        first = split(self.items, held_out=25, seed=7)
        second = split(self.items, held_out=25, seed=7)
        self.assertEqual([item.prompt for item in first[0]], [item.prompt for item in second[0]])

    def test_a_different_seed_holds_out_different_questions(self):
        first = split(self.items, held_out=25, seed=7)[1]
        second = split(self.items, held_out=25, seed=8)[1]
        self.assertNotEqual({item.prompt for item in first}, {item.prompt for item in second})

    def test_the_held_out_size_is_exact(self):
        self.assertEqual(len(split(self.items, held_out=10, seed=0)[1]), 10)

    def test_holding_out_everything_is_refused(self):
        with self.assertRaises(TaskError):
            split(self.items, held_out=len(self.items), seed=0)

    def test_a_negative_hold_out_is_refused(self):
        with self.assertRaises(TaskError):
            split(self.items, held_out=-1, seed=0)

    def test_it_accepts_any_iterable_not_only_a_list(self):
        train, validation = split(iter(self.items), held_out=5, seed=0)
        self.assertEqual(len(train) + len(validation), len(self.items))


if __name__ == "__main__":
    unittest.main()
