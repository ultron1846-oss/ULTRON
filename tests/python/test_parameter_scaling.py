"""Tests that the model's size is a configuration, not a constant."""

import unittest
from dataclasses import fields

from ultron_core.config_schema import MODEL_KEYS, ModelSettings, load_config
from ultron_core.lm import LMConfig, UltronLM, estimate_parameters, suggest_head_count
from ultron_core.pretrain import TrainConfig, Trainer
from ultron_core.sft import ChatFormat, InstructionExample, build_windows

ROOT_PRESETS = ("runtime", "pilot", "sixty-million", "flagship")


def preset(name: str) -> ModelSettings:
    return load_config(f"config/{name}.json").model


class EstimatorMatchesRealityTest(unittest.TestCase):
    def test_the_estimate_is_exact_at_every_size_that_fits_in_memory(self):
        shapes = [(128, 4, 4, 1, 48), (256, 6, 8, 2, 128), (320, 2, 4, 1, 48)]
        for hidden, layers, heads, kv, context in shapes:
            config = LMConfig(vocab_size=1024, hidden_size=hidden, num_layers=layers,
                              num_heads=heads, num_kv_heads=kv, context=context)
            real = UltronLM(config, seed=0).parameter_report()["unique"]
            self.assertEqual(estimate_parameters(config)["unique"], real,
                             (hidden, layers, heads, kv))

    def test_a_wider_mlp_shows_up_in_the_estimate(self):
        narrow = LMConfig(vocab_size=1024, hidden_size=256, intermediate_size=512)
        wide = LMConfig(vocab_size=1024, hidden_size=256, intermediate_size=4096)
        per_block_gain = 3 * 256 * (4096 - 512)
        self.assertEqual(estimate_parameters(wide)["unique"] - estimate_parameters(narrow)["unique"],
                         per_block_gain * narrow.num_layers)


class ScalingLawTest(unittest.TestCase):
    def _params(self, layers: int, hidden: int = 128) -> int:
        config = LMConfig(vocab_size=1024, hidden_size=hidden, num_layers=layers,
                          num_heads=suggest_head_count(hidden),
                          num_kv_heads=max(1, suggest_head_count(hidden) // 4),
                          context=64)
        return estimate_parameters(config)["unique"]

    def test_each_extra_layer_costs_the_same(self):
        one = self._params(2) - self._params(1)
        two = self._params(5) - self._params(4)
        self.assertEqual(one, two)

    def test_quadrupling_the_width_roughly_quadruples_the_stack(self):
        small = self._params(4, hidden=256) - 1024 * 256          # minus the embedding
        large = self._params(4, hidden=512) - 1024 * 512
        self.assertAlmostEqual(large / small, 4.0, delta=0.25)

    def test_the_embedding_dominates_a_large_vocabulary(self):
        small_vocab = LMConfig(vocab_size=1024, hidden_size=256, num_layers=1)
        large_vocab = LMConfig(vocab_size=128_000, hidden_size=256, num_layers=1)
        self.assertGreater(estimate_parameters(large_vocab)["embedding"],
                           50 * estimate_parameters(small_vocab)["embedding"])


class HeadGeometryTest(unittest.TestCase):
    def test_the_suggested_count_always_divides_the_width(self):
        for width in range(64, 2049, 64):
            heads = suggest_head_count(width)
            self.assertEqual(width % heads, 0, width)
            self.assertGreaterEqual(heads, 1)

    def test_head_width_stays_near_sixty_four(self):
        for width in (256, 512, 768, 1024, 2560):
            self.assertEqual(width // suggest_head_count(width), 64, width)

    def test_a_zero_width_is_refused(self):
        with self.assertRaises(Exception):
            suggest_head_count(0)


class ShippedPresetTest(unittest.TestCase):
    def test_every_preset_loads_and_estimates_without_building_it(self):
        for name in ROOT_PRESETS:
            size = estimate_parameters(preset(name).lm_config())["unique"]
            self.assertGreater(size, 0, name)

    def test_the_pilot_is_about_twenty_four_million(self):
        size = estimate_parameters(preset("pilot").lm_config())["unique"]
        self.assertAlmostEqual(size / 24_126_976, 1.0, delta=0.05)

    def test_the_sixty_million_class_preset_is_in_range(self):
        size = estimate_parameters(preset("sixty-million").lm_config())["unique"]
        self.assertGreater(size, 55_000_000)
        self.assertLess(size, 70_000_000)

    def test_the_flagship_is_about_two_point_seven_billion(self):
        size = estimate_parameters(preset("flagship").lm_config())["unique"]
        self.assertAlmostEqual(size / 2_700_000_000, 1.0, delta=0.03)

    def test_the_schema_key_lists_match_their_dataclasses(self):
        self.assertEqual(tuple(field.name for field in fields(ModelSettings)), MODEL_KEYS)


class LargerModelTrainsTest(unittest.TestCase):
    def test_a_four_million_parameter_model_takes_a_training_step(self):
        """The point of expansion is training it, not just counting it."""
        chat = ChatFormat()
        examples = [InstructionExample(f"What is {index} + 1?", str(index + 1))
                    for index in range(16)]
        corpus = "".join(chat.prompt_text(e) + chat.answer_text(e) for e in examples)
        from ultron_core.bpe import train_bpe

        tokenizer = train_bpe(corpus, vocab_size=320, specials=chat.specials())
        windows = build_windows(tokenizer, examples, 32, chat)
        config = LMConfig(vocab_size=tokenizer.vocab_size, hidden_size=256,
                          num_layers=6, num_heads=4, num_kv_heads=1, context=32)
        model = UltronLM(config, seed=0)
        self.assertGreater(model.parameter_count(), 4_000_000)
        trainer = Trainer(model, TrainConfig(steps=1, batch_size=2, learning_rate=1e-3,
                                             warmup_steps=1, log_every=1, threads=2,
                                             seed=0), windows)
        history = trainer.run()
        self.assertGreater(history.tokens, 0)
        import math

        self.assertTrue(math.isfinite(history.last_loss))


if __name__ == "__main__":
    unittest.main()
