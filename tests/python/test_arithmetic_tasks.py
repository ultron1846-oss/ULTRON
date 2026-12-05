"""Tests for the arithmetic task definitions every measurement draws on."""

import random
import re
import unittest

from ultron_core.answer_checking import identify_and_check
from ultron_core.arithmetic_tasks import (
    TASKS,
    final_integer,
    ArithmeticTask,
    TaskError,
    addition_prompt,
    carry_working,
    examples,
    split,
    split_tasks,
    union_examples,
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

    def test_the_carry_task_really_carries(self):
        for left, right in TASKS["carry"].operands:
            self.assertGreaterEqual(left % 10 + right % 10, 10, (left, right))

    def test_the_carry_and_carry_scratch_tasks_ask_the_same_question(self):
        plain = examples("carry")
        working = examples("carry-scratch")
        self.assertEqual([item.prompt for item in plain], [item.prompt for item in working])
        self.assertNotEqual(plain[0].answer, working[0].answer)

    def test_the_working_shows_the_carry_the_tens_column_needs(self):
        self.assertEqual(carry_working(47, 85), "7+5=12 c1; 4+8+1=13; 132")
        self.assertEqual(carry_working(11, 19), "1+9=10 c1; 1+1+1=3; 30")

    def test_every_carry_transcript_recomputes_to_its_answer(self):
        for left, right in TASKS["carry"].operands[:200]:
            units, tens, total = carry_working(left, right).split("; ")
            self.assertEqual(total, str(left + right))
            self.assertEqual(int(units.split("=")[-1].split(" ")[0]), left % 10 + right % 10)
            self.assertEqual(int(tens.split("=")[-1]),
                             left // 10 + right // 10 + (left % 10 + right % 10) // 10)

    def test_working_above_two_digits_is_refused(self):
        with self.assertRaises(TaskError):
            carry_working(347, 285)

    def test_the_no_carry_task_really_does_not_carry(self):
        for left, right in TASKS["no-carry"].operands:
            self.assertLess(left % 10 + right % 10, 10, (left, right))

    def test_every_plain_sum_label_survives_the_exact_checker(self):
        """The dataset's answers are recomputed independently, not trusted."""
        generator = random.Random(0)
        for name, task in TASKS.items():
            if task.prompt_style != "sum" or task.answer_style != "value":
                continue
            items = examples(name)
            for item in generator.sample(items, min(150, len(items))):
                verdict = identify_and_check(item.prompt, item.answer)
                self.assertTrue(verdict["checked"], item)
                self.assertTrue(verdict["verified"], item)

    def test_two_step_labels_are_the_product_of_their_two_sums(self):
        pattern = re.compile(r"\((\d+) \+ (\d+)\) \* \((\d+) \+ (\d+)\)")
        generator = random.Random(0)
        for name in ("two-step", "two-step-scratch"):
            items = examples(name)
            for item in generator.sample(items, min(200, len(items))):
                left, right, third, fourth = map(int, pattern.search(item.prompt).groups())
                expected = (left + right) * (third + fourth)
                self.assertEqual(final_integer(item.answer), str(expected), item)

    def test_scratchpad_working_shows_both_sums_before_the_answer(self):
        task = TASKS["two-step-scratch"]
        for operands in random.Random(1).sample(task.operands, 100):
            left, right, third, fourth = operands
            answer = task.answer(operands)
            self.assertIn(f"{left}+{right}={left + right}", answer)
            self.assertIn(f"{third}+{fourth}={third + fourth}", answer)
            self.assertTrue(answer.endswith(str((left + right) * (third + fourth))))

    def test_the_two_styles_ask_the_same_question(self):
        direct, shown = TASKS["two-step"], TASKS["two-step-scratch"]
        self.assertEqual(direct.prompts(), shown.prompts())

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


class FinalIntegerTest(unittest.TestCase):
    def test_it_returns_the_last_number_of_a_worked_answer(self):
        self.assertEqual(final_integer("8+9=17; 2+0=2; 17*2=34; 34"), "34")

    def test_text_without_a_number_is_empty(self):
        self.assertEqual(final_integer("no numbers here"), "")

    def test_a_negative_result_is_returned_with_its_sign(self):
        self.assertEqual(final_integer("5-7=-2"), "-2")


class UnionTest(unittest.TestCase):
    def test_the_union_deduplicates_the_task_overlap(self):
        names = ["single", "no-carry", "double", "triple"]
        sizes = sum(len(examples(name)) for name in names)
        union = union_examples(names)
        self.assertLess(len(union), sizes)
        self.assertEqual(len(union), 11_000)
        self.assertEqual(len({item.prompt for item in union}), len(union))

    def test_a_single_digit_sum_appears_once_even_though_two_tasks_contain_it(self):
        union = union_examples(["single", "double"])
        self.assertEqual([item.prompt for item in union].count("What is 2 + 3?"), 1)

    def test_no_tasks_is_refused(self):
        with self.assertRaises(TaskError):
            union_examples([])


class MultiTaskSplitTest(unittest.TestCase):
    def setUp(self):
        self.names = ["single", "no-carry", "double", "triple"]
        self.train, self.validation = split_tasks(self.names, held_out_per_task=50, seed=0)
        self.train_prompts = {item.prompt for item in self.train}

    def test_no_held_question_reaches_the_training_set(self):
        for name, items in self.validation.items():
            for item in items:
                self.assertNotIn(item.prompt, self.train_prompts, (name, item.prompt))

    def test_a_question_held_out_for_one_task_vanishes_from_the_others(self):
        """A small sum is also a large task's question; leaking it would fake the score."""
        held_for_single = {item.prompt for item in self.validation["single"]}
        self.assertTrue(held_for_single)
        self.assertFalse(held_for_single & self.train_prompts)

    def test_every_validation_question_belongs_to_its_own_task(self):
        for name, items in self.validation.items():
            task_prompts = {item.prompt for item in examples(name)}
            for item in items:
                self.assertIn(item.prompt, task_prompts, name)

    def test_each_task_contributes_at_least_the_requested_questions(self):
        for name in self.names:
            self.assertGreaterEqual(len(self.validation[name]), 50, name)

    def test_the_split_is_deterministic(self):
        again = split_tasks(self.names, held_out_per_task=50, seed=0)
        self.assertEqual([item.prompt for item in again[0]],
                         [item.prompt for item in self.train])

    def test_a_different_seed_withholds_different_questions(self):
        other = split_tasks(self.names, held_out_per_task=50, seed=1)[1]
        self.assertNotEqual({item.prompt for item in other["double"]},
                            {item.prompt for item in self.validation["double"]})

    def test_no_tasks_is_refused(self):
        with self.assertRaises(TaskError):
            split_tasks([], held_out_per_task=1, seed=0)

    def test_a_single_task_still_splits_cleanly(self):
        """The guard must test the training set, not the task's whole question list."""
        train, validation = split_tasks(["single"], held_out_per_task=60, seed=0)
        self.assertEqual(len(validation["single"]), 60)
        self.assertEqual(len(train), 40)
        self.assertFalse({item.prompt for item in train}
                         & {item.prompt for item in validation["single"]})

    def test_holding_out_more_than_a_task_has_is_refused(self):
        with self.assertRaises(TaskError):
            split_tasks(["triple"], held_out_per_task=len(examples("triple")), seed=0)

    def test_a_negative_hold_out_is_refused(self):
        with self.assertRaises(TaskError):
            split_tasks(["single"], held_out_per_task=-1, seed=0)


if __name__ == "__main__":
    unittest.main()
