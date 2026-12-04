"""Incremental decoding must be the *same* model, only cheaper.

The tests here assert the property that makes a key/value cache legitimate:
the logits after a cached step equal the logits the uncached model would have
produced for that position, to floating-point reassociation error. A cache that
changed the answer would be a different model wearing the same name.
"""

from __future__ import annotations

import unittest

import torch

from ultron_core.config import NeuroSparseConfig
from ultron_core.inference import ULTRONInferenceEngine
from ultron_core.math_tokenizer import MathTokenizer
from ultron_core.model import NeuroSparseModel
from ultron_core.sampling import SamplingParams

# float32 sums are reassociated when a step attends to a cached prefix, so exact
# equality is not the standard; 1e-4 is far below any logit that changes a token.
TOLERANCE = 1e-4


def tiny_model(vocab_size: int = 128, layers: int = 2) -> NeuroSparseModel:
    torch.manual_seed(0)
    config = NeuroSparseConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        num_layers=layers,
        num_experts=4,
        top_k=2,
        expert_multiplier=2,
        max_sequence_length=16,
        num_attention_heads=4,
        fast_memory_slots=8,
        dropout=0.0,
    )
    return NeuroSparseModel(config).eval()


def tokens(seed: int = 3, length: int = 7, vocab: int = 128) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, vocab, (1, length), generator=generator)


class KeyValueCacheParityTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.ids = tokens()

    def full_logits(self, ids: torch.Tensor) -> torch.Tensor:
        self.model.reset_memory()
        with torch.inference_mode():
            return self.model(ids)["logits"]

    def test_prefix_matches_full_forward(self):
        full = self.full_logits(self.ids)
        self.model.reset_memory()
        with torch.inference_mode():
            prefix = self.model(self.ids[:, :4], use_cache=True)
        self.assertIn("present_key_values", prefix)
        torch.testing.assert_close(prefix["logits"], full[:, :4], rtol=0, atol=TOLERANCE)

    def test_incremental_steps_match_full_forward(self):
        full = self.full_logits(self.ids)
        self.model.reset_memory()
        with torch.inference_mode():
            present = self.model(self.ids[:, :4], use_cache=True)["present_key_values"]
        steps = []
        for position in range(4, self.ids.shape[1]):
            with torch.inference_mode():
                output = self.model(
                    self.ids[:, position:position + 1],
                    past_key_values=present,
                    use_cache=True,
                )
            present = output["present_key_values"]
            steps.append(output["logits"][0, -1])
        torch.testing.assert_close(
            torch.stack(steps), full[0, 4:], rtol=0, atol=TOLERANCE
        )

    def test_chunk_continuation_matches_full_forward(self):
        """A multi-token chunk after a prefix must see the prefix but not itself."""
        full = self.full_logits(self.ids)
        self.model.reset_memory()
        with torch.inference_mode():
            prefix = self.model(self.ids[:, :4], use_cache=True)
            chunk = self.model(
                self.ids[:, 4:], past_key_values=prefix["present_key_values"], use_cache=True
            )
        torch.testing.assert_close(chunk["logits"], full[:, 4:], rtol=0, atol=TOLERANCE)

    def test_cache_grows_by_the_number_of_new_positions(self):
        self.model.reset_memory()
        with torch.inference_mode():
            output = self.model(self.ids[:, :5], use_cache=True)
        key, value = output["present_key_values"][0]
        self.assertEqual(key.shape[2], 5)
        self.assertEqual(value.shape, key.shape)
        self.assertEqual(len(output["present_key_values"]), len(self.model.blocks))
        with torch.inference_mode():
            step = self.model(self.ids[:, 5:6], past_key_values=output["present_key_values"], use_cache=True)
        self.assertEqual(step["present_key_values"][0][0].shape[2], 6)

    def test_cache_is_absent_unless_requested(self):
        self.model.reset_memory()
        with torch.inference_mode():
            output = self.model(self.ids[:, :3])
        self.assertNotIn("present_key_values", output)
        self.assertIn("logits", output)

    def test_teacher_forced_cached_scoring_matches_a_single_pass(self):
        """Scoring a completion token by token must give the same loss as scoring it at once."""
        ids = self.ids
        full = self.full_logits(ids)
        self.model.reset_memory()
        with torch.inference_mode():
            present = self.model(ids[:, :2], use_cache=True)["present_key_values"]
            stepwise = []
            for position in range(2, ids.shape[1]):
                output = self.model(ids[:, position:position + 1], past_key_values=present, use_cache=True)
                present = output["present_key_values"]
                stepwise.append(output["logits"][0, -1])
        collected = torch.stack(stepwise)
        chosen = full[0, 2:]
        # Every per-position distribution matches, not just its argmax.
        torch.testing.assert_close(collected, chosen, rtol=0, atol=TOLERANCE)


class KeyValueCacheValidationTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.ids = tokens()

    def present(self, length: int = 4):
        self.model.reset_memory()
        with torch.inference_mode():
            return self.model(self.ids[:, :length], use_cache=True)["present_key_values"]

    def test_one_pair_per_block_is_required(self):
        present = self.present()
        with self.assertRaisesRegex(ValueError, "one .key, value. pair per block"):
            self.model(self.ids[:, 4:5], past_key_values=present[:-1], use_cache=True)

    def test_mismatched_head_count_is_rejected(self):
        present = self.present()
        key, value = present[0]
        broken = [(key[:, :1], value[:, :1])] + present[1:]
        with self.assertRaisesRegex(ValueError, "past_key_value must have shape"):
            self.model(self.ids[:, 4:5], past_key_values=broken, use_cache=True)

    def test_mismatched_batch_is_rejected(self):
        present = self.present()
        key, value = present[0]
        broken = [(key[:0], value[:0])] + present[1:]
        with self.assertRaisesRegex(ValueError, "past_key_value must have shape"):
            self.model(self.ids[:, 4:5], past_key_values=broken, use_cache=True)

    def test_cache_beyond_maximum_sequence_length_is_rejected(self):
        long_ids = tokens(length=15)
        self.model.reset_memory()
        with torch.inference_mode():
            present = self.model(long_ids, use_cache=True)["present_key_values"]
        with self.assertRaisesRegex(ValueError, "exceeds max_sequence_length"):
            self.model(tokens(seed=9, length=2), past_key_values=present, use_cache=True)

    def test_padded_batch_with_a_cache_is_rejected(self):
        self.model.reset_memory()
        with torch.inference_mode():
            present = self.model(self.ids[:, :4], use_cache=True)["present_key_values"]
        mask = torch.ones((1, 1), dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "unpadded"):
            self.model(
                self.ids[:, 4:5], attention_mask=mask,
                past_key_values=present, use_cache=True,
            )

    def test_activation_checkpointing_cannot_return_a_cache(self):
        self.model.train()
        self.model.set_activation_checkpointing(True)
        with self.assertRaisesRegex(ValueError, "key/value cache"):
            self.model(self.ids, use_cache=True)

    def test_use_cache_must_be_boolean(self):
        with self.assertRaises(TypeError):
            self.model(self.ids, use_cache="yes")

    def test_non_tensor_cache_is_rejected(self):
        with self.assertRaises(TypeError):
            self.model(self.ids[:, 4:5], past_key_values="not a cache", use_cache=True)


class CachedInferenceEngineTests(unittest.TestCase):
    """The engine must not change its answer by becoming faster."""

    def setUp(self):
        tokenizer = MathTokenizer()
        self.tokenizer = tokenizer
        torch.manual_seed(0)
        config = NeuroSparseConfig(
            vocab_size=len(tokenizer.vocabulary),
            hidden_size=32,
            num_layers=2,
            num_experts=4,
            top_k=2,
            expert_multiplier=2,
            max_sequence_length=64,
            num_attention_heads=4,
            fast_memory_slots=8,
            dropout=0.0,
        )
        self.model = NeuroSparseModel(config).eval()

    def uncached_engine(self) -> ULTRONInferenceEngine:
        inner = self.model

        class NoCache(torch.nn.Module):
            """Same weights, but its forward takes no cache arguments."""

            def __init__(self):
                super().__init__()
                self.config = inner.config
                self.anchor = inner.embedding.weight

            def reset_memory(self):
                inner.reset_memory()

            def forward(self, input_ids):
                return inner(input_ids)

        return ULTRONInferenceEngine(NoCache(), self.tokenizer)

    def test_cached_and_uncached_generation_agree(self):
        cached = ULTRONInferenceEngine(self.model, self.tokenizer).generate(
            "2+2=", max_new_tokens=6
        )
        uncached = self.uncached_engine().generate("2+2=", max_new_tokens=6)
        self.assertTrue(cached["decoding"]["cached"])
        self.assertFalse(uncached["decoding"]["cached"])
        self.assertEqual(cached["token_ids"], uncached["token_ids"])
        self.assertEqual(cached["finish_reason"], uncached["finish_reason"])

    def test_engine_reports_its_sampling_policy(self):
        result = ULTRONInferenceEngine(self.model, self.tokenizer).generate(
            "2+2=", max_new_tokens=2,
            sampling=SamplingParams(temperature=0.9, top_k=5, seed=11),
        )
        self.assertEqual(result["sampling"]["policy"]["mode"], "sample")
        self.assertEqual(result["sampling"]["policy"]["seed"], 11)
        self.assertTrue(result["sampling"]["reproducible"])

    def test_same_seed_replays_the_same_completion(self):
        engine = ULTRONInferenceEngine(self.model, self.tokenizer)
        policy = SamplingParams(temperature=1.5, seed=4)
        first = engine.generate("3*3=", max_new_tokens=5, sampling=policy)
        second = engine.generate("3*3=", max_new_tokens=5, sampling=policy)
        self.assertEqual(first["token_ids"], second["token_ids"])

    def test_engine_rejects_a_non_policy(self):
        engine = ULTRONInferenceEngine(self.model, self.tokenizer)
        with self.assertRaises(TypeError):
            engine.generate("2+2=", sampling={"temperature": 1.0})


if __name__ == "__main__":
    unittest.main()
