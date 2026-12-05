"""Tests for the validated configuration that describes a model and its training."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from ultron_core.config_schema import (
    MODEL_KEYS,
    SCHEMA_VERSION,
    TRAINING_KEYS,
    ConfigError,
    ModelSettings,
    TrainingRunConfig,
    RunSettings,
    default_config,
    from_dict,
    load_config,
)

ROOT = Path(__file__).resolve().parents[2]


def payload(**overrides):
    """A valid payload with individual fields replaced, for rejection tests."""
    base = default_config().as_dict()
    for dotted, value in overrides.items():
        section, _, field = dotted.partition("__")
        if field:
            base[section][field] = value
        else:
            base[section] = value
    return base


class ShippedConfigTest(unittest.TestCase):
    def test_the_committed_file_matches_the_code_defaults(self):
        """A file that drifts from the dataclass defaults is a trap for the next reader."""
        configuration = load_config(ROOT / "config" / "runtime.json")
        self.assertEqual(configuration.as_dict(), default_config().as_dict())

    def test_describe_is_flat_and_complete(self):
        described = default_config().describe()
        expected = 1 + len(MODEL_KEYS) + len(TRAINING_KEYS)
        self.assertEqual(len(described), expected)
        self.assertEqual(described["model.hidden_size"], 128)
        self.assertEqual(described["schema_version"], SCHEMA_VERSION)

    def test_round_trip_through_dict(self):
        original = default_config()
        self.assertEqual(from_dict(original.as_dict()), original)

    def test_missing_file_and_bad_json_are_loud(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "absent.json"
            with self.assertRaises(ConfigError):
                load_config(missing)
            broken = Path(directory) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(broken)


class StructureTest(unittest.TestCase):
    def test_unknown_and_missing_keys_are_refused(self):
        bad = payload()
        bad["extra"] = 1
        with self.assertRaises(ConfigError):
            from_dict(bad)
        bad = payload()
        del bad["model"]
        with self.assertRaises(ConfigError):
            from_dict(bad)
        bad = payload()
        bad["model"]["mystery"] = 3
        with self.assertRaises(ConfigError):
            from_dict(bad)

    def test_the_wrong_schema_version_is_refused(self):
        with self.assertRaises(ConfigError):
            from_dict(payload(schema_version=SCHEMA_VERSION + 1))
        with self.assertRaises(ConfigError):
            from_dict(payload(schema_version=SCHEMA_VERSION - 1))
        with self.assertRaises(ConfigError):
            from_dict(payload(schema_version=True))

    def test_a_non_object_payload_is_refused(self):
        for value in ([], "config", 3, None):
            with self.subTest(value=value):
                with self.assertRaises(ConfigError):
                    from_dict(value)  # type: ignore[arg-type]

    def test_booleans_are_not_integers(self):
        for field in ("vocab_size", "context", "hidden_size", "num_layers"):
            with self.subTest(field=field):
                with self.assertRaises(ConfigError):
                    from_dict(payload(**{f"model__{field}": True}))


class ModelRangeTest(unittest.TestCase):
    def test_shape_values_outside_their_ranges_are_refused(self):
        cases = {
            "vocab_size": [0, 256, 500_000],
            "context": [0, 1, 1_000_000],
            "hidden_size": [0, 7, 100_000],
            "num_layers": [0, 300],
            "num_heads": [0, 300],
            "num_kv_heads": [0, 300],
        }
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ConfigError):
                        from_dict(payload(**{f"model__{field}": value}))

    def test_heads_must_divide_the_width(self):
        with self.assertRaises(ConfigError):
            ModelSettings(hidden_size=128, num_heads=3)
        with self.assertRaises(ConfigError):
            ModelSettings(hidden_size=128, num_heads=8, num_kv_heads=3)

    def test_a_valid_gqa_shape_is_accepted(self):
        settings = ModelSettings(hidden_size=192, num_heads=6, num_kv_heads=1)
        self.assertEqual(settings.num_kv_heads, 1)


class TrainingRangeTest(unittest.TestCase):
    def test_out_of_range_values_are_refused_with_the_field_named(self):
        cases = {
            "steps": [0, -5],
            "batch_size": [0, -1],
            "learning_rate": [0.0, -0.1, 1.5],
            "warmup_steps": [-1],
            "weight_decay": [-0.1, 1.0, 2.0],
            "grad_clip": [0.0, -1.0],
            "eval_fraction": [0.0, 1.0, 2.0],
            "eval_batches": [0, -2],
            "seed": [-1, 2**31],
            "threads": [-1, 5000],
        }
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ConfigError) as raised:
                        from_dict(payload(**{f"training__{field}": value}))
                    self.assertIn(field, str(raised.exception))

    def test_warmup_cannot_exceed_the_run(self):
        with self.assertRaises(ConfigError) as raised:
            from_dict(payload(training__steps=10, training__warmup_steps=11))
        self.assertIn("warmup_steps (11)", str(raised.exception))
        self.assertIn("steps (10)", str(raised.exception))

    def test_non_finite_numbers_are_refused(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ConfigError):
                    from_dict(payload(training__learning_rate=value))

    def test_wrong_types_are_refused(self):
        with self.assertRaises(ConfigError):
            from_dict(payload(training__learning_rate="fast"))
        with self.assertRaises(ConfigError):
            from_dict(payload(training__steps=12.5))


class ConversionTest(unittest.TestCase):
    def test_model_settings_become_an_lm_config(self):
        settings = ModelSettings(vocab_size=512, context=32, hidden_size=64,
                                 num_layers=2, num_heads=4, num_kv_heads=2)
        config = settings.lm_config()
        self.assertEqual(config.vocab_size, 512)
        self.assertEqual(config.hidden_size, 64)
        self.assertEqual(config.num_kv_heads, 2)
        self.assertEqual(config.context, 32)

    def test_training_settings_become_a_train_config(self):
        settings = RunSettings(steps=50, batch_size=4, learning_rate=1e-3,
                                    warmup_steps=5, weight_decay=0.0, grad_clip=2.0,
                                    seed=9, threads=1)
        config = settings.train_config()
        self.assertEqual(config.steps, 50)
        self.assertEqual(config.learning_rate, 1e-3)
        self.assertEqual(config.grad_clip, 2.0)
        self.assertEqual(config.seed, 9)

    def test_settings_are_frozen(self):
        settings = default_config()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            settings.training.steps = 5  # type: ignore[misc]

    def test_a_configuration_rejects_a_foreign_schema_version(self):
        with self.assertRaises(ConfigError):
            TrainingRunConfig(model=ModelSettings(), training=RunSettings(), schema_version=7)


class ToolDefaultsTest(unittest.TestCase):
    """The training tool must take its defaults from the file, not from literals."""

    def setUp(self):
        from tools import train_ultron

        self.tool = train_ultron

    def test_defaults_come_from_the_shipped_file(self):
        defaults, configuration = self.tool._config_defaults(str(ROOT / "config" / "runtime.json"))
        self.assertEqual(defaults["hidden"], configuration.model.hidden_size)
        self.assertEqual(defaults["steps"], configuration.training.steps)
        self.assertEqual(defaults["kv_heads"], configuration.model.num_kv_heads)

    def test_every_default_names_a_real_argument(self):
        defaults, _ = self.tool._config_defaults(str(ROOT / "config" / "runtime.json"))
        self.assertTrue({"vocab", "context", "hidden", "layers", "heads", "kv_heads",
                         "steps", "batch_size", "lr", "warmup", "eval_fraction",
                         "eval_batches", "threads", "seed"}.issubset(defaults))

    def test_a_missing_default_file_falls_back_to_the_code_defaults(self):
        defaults, configuration = self.tool._config_defaults("/nonexistent/runtime.json")
        self.assertEqual(configuration.as_dict(), default_config().as_dict())
        self.assertEqual(defaults["hidden"], 128)

    def test_an_unreadable_file_named_by_the_caller_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            broken = Path(directory) / "broken.json"
            broken.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            with self.assertRaises(ConfigError):
                self.tool._config_defaults(str(broken))


if __name__ == "__main__":
    unittest.main()
