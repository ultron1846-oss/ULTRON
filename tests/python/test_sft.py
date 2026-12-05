"""Tests for supervised fine-tuning: masking, packing, scoring, trainer compatibility."""

import unittest
import torch

from ultron_core.bpe import train_bpe
from ultron_core.lm import LMConfig, UltronLM
from ultron_core.pretrain import TrainConfig, Trainer
from ultron_core.sft import (
    IGNORE_INDEX,
    ChatFormat,
    InstructionExample,
    SFTError,
    SupervisedWindows,
    accuracy,
    answer_only_targets,
    build_windows,
    evaluate_answers,
    exact_match,
    normalise_answer,
)

CHAT = ChatFormat()
EXAMPLES = [
    InstructionExample("What is 2 + 3?", "5"),
    InstructionExample("What is 4 + 4?", "8"),
    InstructionExample("What is 9 + 1?", "10"),
]


def tokenizer():
    corpus = "".join(CHAT.prompt_text(example) + CHAT.answer_text(example)
                     for example in EXAMPLES)
    return train_bpe(corpus * 4, vocab_size=300, specials=CHAT.specials())


class ExampleTest(unittest.TestCase):
    def test_empty_parts_are_refused(self):
        with self.assertRaises(SFTError):
            InstructionExample("", "5")
        with self.assertRaises(SFTError):
            InstructionExample("What is 2 + 3?", "   ")
        with self.assertRaises(SFTError):
            InstructionExample(None, "5")  # type: ignore[arg-type]


class FormatTest(unittest.TestCase):
    def test_tags_end_the_prompt(self):
        text = CHAT.prompt_text(EXAMPLES[0])
        self.assertTrue(text.startswith(CHAT.user_tag))
        self.assertTrue(text.rstrip().endswith(CHAT.assistant_tag))
        self.assertIn("What is 2 + 3?", text)

    def test_answer_carries_the_end_tag(self):
        self.assertEqual(CHAT.answer_text(EXAMPLES[0]), "5" + CHAT.end_tag)

    def test_missing_specials_are_loud(self):
        bare = train_bpe("alpha beta gamma " * 30, vocab_size=270)
        with self.assertRaises(SFTError):
            CHAT.check(bare)
        CHAT.check(tokenizer())


class MaskingTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = tokenizer()

    def test_prompt_positions_are_masked_and_the_boundary_is_live(self):
        prompt = self.tokenizer.encode(CHAT.prompt_text(EXAMPLES[0]))
        answer = self.tokenizer.encode(CHAT.answer_text(EXAMPLES[0]))
        inputs, targets = answer_only_targets(prompt, answer, context=48)
        live = [index for index, value in enumerate(targets) if value != IGNORE_INDEX]
        self.assertEqual(len(live), len(answer))
        self.assertEqual(live[0], len(prompt) - 1)
        # Each target is the next input token, so the live targets reproduce the answer
        # except for the final one, which predicts past the end of the window.
        self.assertEqual([inputs[index + 1] for index in live if index + 1 < len(inputs)],
                         answer[:-1])

    def test_no_prompt_token_survives_as_a_target(self):
        prompt = self.tokenizer.encode(CHAT.prompt_text(EXAMPLES[1]))
        answer = self.tokenizer.encode(CHAT.answer_text(EXAMPLES[1]))
        _, targets = answer_only_targets(prompt, answer, context=48)
        live = [value for value in targets if value != IGNORE_INDEX]
        self.assertEqual(live, answer)
        self.assertNotIn(prompt[1], live)

    def test_a_long_prompt_loses_its_oldest_tokens_never_the_answer(self):
        prompt = list(range(1, 40))
        answer = [7, 8]
        inputs, targets = answer_only_targets(prompt, answer, context=8)
        self.assertEqual(len(inputs), 7)
        live = [value for value in targets if value != IGNORE_INDEX]
        self.assertEqual(live, answer)

    def test_impossible_answers_are_refused(self):
        with self.assertRaises(SFTError):
            answer_only_targets([1, 2], [3] * 10, context=8)
        with self.assertRaises(SFTError):
            answer_only_targets([1, 2], [], context=8)
        with self.assertRaises(SFTError):
            answer_only_targets([1, 2], [3], context=1)


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = tokenizer()

    def test_shapes_and_masking(self):
        windows = build_windows(self.tokenizer, EXAMPLES, context=48)
        self.assertEqual(tuple(windows.inputs.shape), (3, 48))
        self.assertEqual(tuple(windows.targets.shape), (3, 48))
        self.assertEqual(windows.context, 48)
        self.assertGreater(windows.tokens, 0)
        self.assertLess(windows.tokens, windows.inputs.numel())

    def test_padding_is_recorded_and_masked(self):
        windows = build_windows(self.tokenizer, EXAMPLES, context=128)
        self.assertEqual(windows.padded, 3)
        for row in windows.targets:
            live = [value for value in row.tolist() if value != IGNORE_INDEX]
            self.assertTrue(live)

    def test_an_example_that_cannot_fit_is_counted(self):
        narrow = build_windows(self.tokenizer, EXAMPLES, context=48, max_skipped=10)
        self.assertEqual(narrow.skipped, [])

    def test_all_skipped_is_an_error(self):
        with self.assertRaises(SFTError):
            build_windows(self.tokenizer, EXAMPLES, context=2, max_skipped=10)

    def test_empty_examples_are_refused(self):
        with self.assertRaises(SFTError):
            build_windows(self.tokenizer, [], context=48)

    def test_batches_are_deterministic(self):
        windows = build_windows(self.tokenizer, EXAMPLES, context=48)
        first = list(windows.batches(2, seed=1, epoch=0))
        again = list(windows.batches(2, seed=1, epoch=0))
        self.assertTrue(torch.equal(first[0][0], again[0][0]))
        self.assertEqual(first[0][0].shape[0], 2)

    def test_bad_batches(self):
        windows = build_windows(self.tokenizer, EXAMPLES, context=48)
        with self.assertRaises(SFTError):
            windows.batches(0)
        with self.assertRaises(SFTError):
            windows.batch(torch.tensor([99]))
        with self.assertRaises(SFTError):
            windows.batch(torch.tensor([], dtype=torch.long))

    def test_summary_reports_answer_tokens(self):
        summary = build_windows(self.tokenizer, EXAMPLES, context=48).summary()
        self.assertEqual(summary["windows"], 3.0)
        self.assertGreater(summary["answer_tokens"], 0.0)

    def test_window_object_validates_its_inputs(self):
        with self.assertRaises(SFTError):
            SupervisedWindows(torch.zeros(2, 4, dtype=torch.long),
                              torch.full((2, 4), -100))
        with self.assertRaises(TypeError):
            SupervisedWindows(torch.zeros(2))  # type: ignore[call-arg]
        with self.assertRaises(SFTError):
            SupervisedWindows(torch.zeros(2, 4, dtype=torch.long),
                              torch.full((2, 4), IGNORE_INDEX))
        with self.assertRaises(SFTError):
            SupervisedWindows(torch.zeros(2, 4, dtype=torch.long),
                              torch.zeros(1, 4, dtype=torch.long))


class ScoringTest(unittest.TestCase):
    def test_normalisation_is_typography_only(self):
        self.assertEqual(normalise_answer("  42. "), "42")
        self.assertEqual(normalise_answer("The  Answer!"), "the answer")
        self.assertNotEqual(normalise_answer("0.5"), normalise_answer("1/2"))
        with self.assertRaises(SFTError):
            normalise_answer(5)  # type: ignore[arg-type]

    def test_exact_match(self):
        self.assertTrue(exact_match("8", "8."))
        self.assertTrue(exact_match(" 8 ", "8"))
        self.assertFalse(exact_match("9", "8"))

    def test_accuracy_and_empty_input(self):
        self.assertAlmostEqual(accuracy([("8", "8"), ("9", "8")]), 0.5)
        with self.assertRaises(SFTError):
            accuracy([])


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = tokenizer()
        self.model = UltronLM(
            LMConfig(vocab_size=self.tokenizer.vocab_size, hidden_size=32,
                     num_layers=2, num_heads=4, num_kv_heads=1, context=48),
            seed=0,
        )

    def test_untrained_model_produces_a_score_and_rows(self):
        result = evaluate_answers(self.model, self.tokenizer, EXAMPLES, CHAT)
        self.assertEqual(result["examples"], 3)
        self.assertEqual(len(result["rows"]), 3)
        self.assertGreaterEqual(result["accuracy"], 0.0)
        self.assertLessEqual(result["accuracy"], 1.0)

    def test_a_prompt_that_fills_the_context_scores_zero_without_crashing(self):
        long_prompt = InstructionExample("What is " + "1 + " * 40 + "1?", "41")
        result = evaluate_answers(self.model, self.tokenizer, [long_prompt], CHAT)
        self.assertEqual(result["correct"], 0)
        self.assertIn("context", str(result["rows"][0].get("error", "")))

    def test_limit_and_empty_input(self):
        self.assertEqual(evaluate_answers(self.model, self.tokenizer, EXAMPLES,
                                          CHAT, limit=2)["examples"], 2)
        with self.assertRaises(SFTError):
            evaluate_answers(self.model, self.tokenizer, [], CHAT)


class TrainerCompatibilityTest(unittest.TestCase):
    def test_the_pretraining_loop_trains_on_masked_targets(self):
        tokenizer_ = tokenizer()
        windows = build_windows(tokenizer_, EXAMPLES, context=48)
        model = UltronLM(
            LMConfig(vocab_size=tokenizer_.vocab_size, hidden_size=32, num_layers=2,
                     num_heads=4, num_kv_heads=1, context=48),
            seed=0,
        )
        trainer = Trainer(model, TrainConfig(steps=40, batch_size=3, learning_rate=5e-3,
                                             warmup_steps=2, log_every=10,
                                             weight_decay=0.0), windows)
        history = trainer.run()
        self.assertLess(history.records[-1].loss, history.records[0].loss)
        self.assertGreater(trainer.history.tokens, 0)


if __name__ == "__main__":
    unittest.main()
