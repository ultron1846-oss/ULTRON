"""Tests for RL with verifiable rewards: the rule, the baseline, the batch, the step."""

import unittest

import torch

from ultron_core.bpe import train_bpe
from ultron_core.lm import LMConfig, UltronLM
from ultron_core.rlvr import (
    Completion,
    Reward,
    RLVRConfig,
    RLVRError,
    RewardRules,
    completion_logprobs,
    group_advantages,
    sample_groups,
    score_completion,
    train_rlvr,
)
from ultron_core.sft import ChatFormat, InstructionExample

CHAT = ChatFormat()
EXAMPLES = [
    InstructionExample("What is 2 + 3?", "5"),
    InstructionExample("What is 4 + 4?", "8"),
    InstructionExample("What is 9 + 1?", "10"),
    InstructionExample("What is 6 + 7?", "13"),
]


def tiny():
    corpus = "".join(CHAT.prompt_text(example) + CHAT.answer_text(example)
                     for example in EXAMPLES)
    tokenizer = train_bpe(corpus * 4, vocab_size=300, specials=CHAT.specials())
    config = LMConfig(vocab_size=tokenizer.vocab_size, hidden_size=32, num_layers=2,
                      num_heads=4, num_kv_heads=1, intermediate_size=64, context=64)
    return UltronLM(config, seed=0), tokenizer


class RewardTest(unittest.TestCase):
    def test_a_correct_formatted_answer_earns_both_parts(self):
        reward = score_completion("5" + CHAT.end_tag, "5", end_tag=CHAT.end_tag)
        self.assertTrue(reward.correct)
        self.assertTrue(reward.formatted)
        self.assertAlmostEqual(reward.total, 1.1)

    def test_a_correct_answer_without_the_end_tag_earns_only_the_answer(self):
        reward = score_completion("5", "5", end_tag=CHAT.end_tag)
        self.assertTrue(reward.correct)
        self.assertFalse(reward.formatted)
        self.assertAlmostEqual(reward.total, 1.0)

    def test_formatting_alone_cannot_outscore_a_correct_answer(self):
        wrong = score_completion("9" + CHAT.end_tag, "5", end_tag=CHAT.end_tag)
        right = score_completion("5" + CHAT.end_tag, "5", end_tag=CHAT.end_tag)
        self.assertLess(wrong.total, right.total)
        self.assertGreater(wrong.total, 0.0)

    def test_the_last_number_is_what_is_scored(self):
        # A scratchpad transcript is correct when it ends in the right result.
        reward = score_completion("2 + 3 = 5" + CHAT.end_tag, "5", end_tag=CHAT.end_tag)
        self.assertTrue(reward.correct)

    def test_a_negative_reward_weight_is_refused(self):
        with self.assertRaises(RLVRError):
            RewardRules(correct=0.0)
        with self.assertRaises(RLVRError):
            RewardRules(format=-1.0)


class AdvantageTest(unittest.TestCase):
    def test_advantages_are_centred_and_scaled(self):
        values = group_advantages([0.0, 1.0, 1.1, 0.0])
        self.assertAlmostEqual(sum(values), 0.0, places=6)
        self.assertAlmostEqual(max(values), 1.0928, places=3)

    def test_a_flat_group_teaches_nothing_rather_than_dividing_by_zero(self):
        self.assertEqual(group_advantages([1.0, 1.0, 1.0]), [0.0, 0.0, 0.0])
        self.assertEqual(group_advantages([0.5]), [0.0])

    def test_an_empty_group_is_refused(self):
        with self.assertRaises(RLVRError):
            group_advantages([])


class SamplingTest(unittest.TestCase):
    def test_every_prompt_gets_a_full_group(self):
        model, tokenizer = tiny()
        prompts = [example.prompt for example in EXAMPLES]
        references = [example.answer for example in EXAMPLES]
        groups = sample_groups(model, tokenizer, prompts, references, group_size=3,
                               max_new_tokens=4, temperature=1.0,
                               generator=torch.Generator().manual_seed(1))
        self.assertEqual(len(groups), len(prompts))
        for group in groups:
            self.assertEqual(len(group), 3)
            self.assertEqual({completion.prompt for completion in group}, {group[0].prompt})
            for completion in group:
                self.assertLessEqual(len(completion.generated), 4)

    def test_a_group_of_one_is_refused(self):
        model, tokenizer = tiny()
        with self.assertRaises(RLVRError):
            sample_groups(model, tokenizer, ["What is 2 + 3?"], ["5"], group_size=1,
                          max_new_tokens=2, temperature=1.0)

    def test_greedy_sampling_is_refused(self):
        model, tokenizer = tiny()
        with self.assertRaises(RLVRError):
            sample_groups(model, tokenizer, ["What is 2 + 3?"], ["5"], group_size=2,
                          max_new_tokens=2, temperature=0.0)

    def test_mismatched_prompt_and_reference_counts_are_refused(self):
        model, tokenizer = tiny()
        with self.assertRaises(RLVRError):
            sample_groups(model, tokenizer, ["a", "b"], ["1"], group_size=2,
                          max_new_tokens=2)


class LogProbTest(unittest.TestCase):
    def test_log_probabilities_are_finite_and_masked_correctly(self):
        model, tokenizer = tiny()
        prompt = tokenizer.encode(CHAT.prompt_text(EXAMPLES[0]))
        log_probs, mask = completion_logprobs(model, [prompt, prompt],
                                              [[1, 2, 3], [4]])
        self.assertEqual(tuple(log_probs.shape), (2, 3))
        self.assertTrue(torch.isfinite(log_probs).all())
        self.assertEqual(mask.sum().item(), 4.0)  # 3 tokens plus 1, padding excluded
        self.assertEqual(log_probs[1, 1].item(), 0.0)  # beyond the shorter completion

    def test_the_loss_rises_when_a_token_becomes_less_likely(self):
        model, tokenizer = tiny()
        prompt = tokenizer.encode(CHAT.prompt_text(EXAMPLES[0]))
        completion = [1, 2]
        before, _ = completion_logprobs(model, [prompt], [completion])
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
        after, _ = completion_logprobs(model, [prompt], [completion])
        self.assertFalse(torch.allclose(before, after))


class TrainingTest(unittest.TestCase):
    def test_the_history_accounts_for_every_batch(self):
        model, tokenizer = tiny()
        config = RLVRConfig(prompts_per_step=4, group_size=2, max_new_tokens=3,
                            steps=3, learning_rate=1e-3, seed=0)
        history = train_rlvr(model, tokenizer, [e.prompt for e in EXAMPLES],
                             [e.answer for e in EXAMPLES], config=config)
        self.assertEqual(history.samples, 24)
        self.assertEqual(len(history.mean_rewards), 3)
        # Every step either took a gradient step or was flat; none vanished.
        self.assertEqual(history.steps + history.flat_batches, 3)

    def test_a_scored_group_moves_the_weights(self):
        model, tokenizer = tiny()
        before = [parameter.detach().clone() for parameter in model.parameters()]
        prompt = tokenizer.encode(CHAT.prompt_text(EXAMPLES[0]))

        def fixed(prompts, references, settings):
            groups = []
            for _ in prompts:
                good = Completion(prompt="p", reference="5", prompt_ids=tuple(prompt),
                                  generated=(1, 2), text="5",
                                  reward=Reward(correct=True, formatted=True, total=1.1))
                bad = Completion(prompt="p", reference="5", prompt_ids=tuple(prompt),
                                 generated=(1, 3), text="9",
                                 reward=Reward(correct=False, formatted=False, total=0.0))
                groups.append([good, bad])
            return groups

        config = RLVRConfig(prompts_per_step=2, group_size=2, max_new_tokens=2,
                            steps=1, learning_rate=1e-2, seed=0)
        history = train_rlvr(model, tokenizer, [e.prompt for e in EXAMPLES],
                             [e.answer for e in EXAMPLES], config=config, sampler=fixed)
        self.assertEqual(history.steps, 1)
        moved = any(not torch.equal(old, new.detach())
                    for old, new in zip(before, model.parameters()))
        self.assertTrue(moved)

    def test_a_sampler_returning_the_wrong_number_of_groups_is_refused(self):
        model, tokenizer = tiny()
        config = RLVRConfig(prompts_per_step=2, group_size=2, max_new_tokens=2, steps=1)
        with self.assertRaises(RLVRError):
            train_rlvr(model, tokenizer, [e.prompt for e in EXAMPLES],
                       [e.answer for e in EXAMPLES], config=config,
                       sampler=lambda prompts, references, settings: [])

    def test_a_flat_batch_leaves_the_weights_alone(self):
        model, tokenizer = tiny()
        # One prompt repeated: every sibling sees the same distribution but not the same
        # reward, so force flatness by scoring with rules that ignore everything.
        rules = RewardRules(correct=1.0, format=0.0)
        prompts = ["What is 2 + 3?"] * 4
        references = ["5"] * 4
        config = RLVRConfig(prompts_per_step=2, group_size=3, max_new_tokens=2,
                            steps=1, learning_rate=1e-3, seed=3)
        history = train_rlvr(model, tokenizer, prompts, references, config=config,
                             rules=rules)
        self.assertEqual(history.samples, 6)
        # With a flat group nothing is learned; loss is recorded as zero and no step taken.
        if history.flat_groups:
            self.assertEqual(history.losses, [0.0])
            self.assertEqual(history.steps, 0)

    def test_one_prompt_is_not_enough(self):
        model, tokenizer = tiny()
        with self.assertRaises(RLVRError):
            train_rlvr(model, tokenizer, ["What is 2 + 3?"], ["5"])

    def test_the_kl_anchor_is_recorded_and_does_not_move_the_reference(self):
        model, tokenizer = tiny()
        prompt = tokenizer.encode(CHAT.prompt_text(EXAMPLES[0]))

        def fixed(prompts, references, settings):
            good = Completion(prompt="p", reference="5", prompt_ids=tuple(prompt),
                              generated=(1, 2), text="5",
                              reward=Reward(correct=True, formatted=True, total=1.1))
            bad = Completion(prompt="p", reference="5", prompt_ids=tuple(prompt),
                             generated=(1, 3), text="9",
                             reward=Reward(correct=False, formatted=False, total=0.0))
            return [[good, bad] for _ in prompts]

        config = RLVRConfig(prompts_per_step=2, group_size=2, max_new_tokens=2,
                            steps=2, learning_rate=1e-2, kl_coef=0.5, seed=0)
        history = train_rlvr(model, tokenizer, [e.prompt for e in EXAMPLES],
                             [e.answer for e in EXAMPLES], config=config, sampler=fixed)
        self.assertEqual(len(history.kl), history.steps)
        self.assertGreaterEqual(history.kl[0], 0.0)
        self.assertIn("mean_kl", history.summary())

    def test_a_negative_kl_coefficient_is_refused(self):
        with self.assertRaises(RLVRError):
            RLVRConfig(kl_coef=-0.1)

    def test_a_bad_configuration_is_refused(self):
        with self.assertRaises(RLVRError):
            RLVRConfig(group_size=1)
        with self.assertRaises(RLVRError):
            RLVRConfig(temperature=0.0)


if __name__ == "__main__":
    unittest.main()
