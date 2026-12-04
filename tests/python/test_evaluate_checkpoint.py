"""Contract tests for tools/evaluate_checkpoint.py.

The harness is the bridge between "we saved a brain" and "here is a number", so
these tests pin the properties that keep the number honest:

  * a contaminated evaluation (eval seed == training seed) is refused, not warned
  * the report states it performed no training and gave the model no tools
  * a dry run is labelled as a wiring check, never as a quality measurement
  * a real checkpoint round-trips: save -> read config -> load -> evaluate

They use a deliberately tiny config so the suite stays fast; correctness of the
wiring is what is under test, not model quality.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_checkpoint as harness  # noqa: E402


def tiny_config():
    from ultron_core.config import NeuroSparseConfig

    return NeuroSparseConfig(hidden_size=32, num_layers=1, num_experts=2,
                             top_k=2, expert_multiplier=1, num_attention_heads=4)


class SeedGuardTests(unittest.TestCase):
    def test_training_data_seed_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            harness.guard_seeds(7, 7, None)
        self.assertIn("contaminated", str(caught.exception))

    def test_checkpoint_seed_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            harness.guard_seeds(0, 7, 0)

    def test_disjoint_seeds_are_accepted(self) -> None:
        harness.guard_seeds(harness.DEFAULT_EVAL_SEED, harness.NOTEBOOK_DATA_SEED, 0)

    def test_default_eval_seed_differs_from_notebook_seed(self) -> None:
        self.assertNotEqual(harness.DEFAULT_EVAL_SEED, harness.NOTEBOOK_DATA_SEED)


def run_quiet(argv):
    """Run the CLI with stderr captured; these tests exercise error paths."""
    with contextlib.redirect_stderr(io.StringIO()) as captured:
        code = harness.main(argv)
    return code, captured.getvalue()


class ArgumentTests(unittest.TestCase):
    def test_parser_defaults(self) -> None:
        args = harness.build_parser().parse_args([])
        self.assertIsNone(args.checkpoint)
        self.assertEqual(args.suite, "arithmetic")
        self.assertEqual(args.seed, harness.DEFAULT_EVAL_SEED)
        self.assertFalse(args.dry_run)

    def test_unknown_suite_exits_2(self) -> None:
        code, err = run_quiet(["--dry-run", "--suite", "astrology"])
        self.assertEqual(code, 2)
        self.assertIn("unknown suite", err)

    def test_sample_bounds_are_enforced(self) -> None:
        self.assertEqual(run_quiet(["--dry-run", "--samples", "0"])[0], 2)
        self.assertEqual(
            run_quiet(["--dry-run", "--samples", str(harness.MAX_SAMPLES + 1)])[0], 2
        )

    def test_token_bounds_are_enforced(self) -> None:
        self.assertEqual(run_quiet(["--dry-run", "--max-new-tokens", "0"])[0], 2)

    def test_missing_checkpoint_exits_2(self) -> None:
        code, err = run_quiet(["/nonexistent/latest.pt"])
        self.assertEqual(code, 2)
        self.assertIn("checkpoint not found", err)

    def test_checkpoint_or_dry_run_is_required(self) -> None:
        self.assertEqual(run_quiet([])[0], 2)

    def test_contaminated_seed_exits_2(self) -> None:
        code, err = run_quiet(["--dry-run", "--seed", str(harness.NOTEBOOK_DATA_SEED)])
        self.assertEqual(code, 2)
        self.assertIn("contaminated", err)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = tiny_config()
        cls.model = harness.build_model(cls.config)

    def test_tiny_model_produces_a_bounded_score(self) -> None:
        report = harness.evaluate(self.model, ("arithmetic",), 2, harness.DEFAULT_EVAL_SEED, 2)
        summary = harness.summarize(
            report, suite="arithmetic", seed=harness.DEFAULT_EVAL_SEED,
            training_data_seed=harness.NOTEBOOK_DATA_SEED, topics=("arithmetic",),
            checkpoint=None, step=None, dry_run=False, max_new_tokens=2,
        )
        overall = summary["overall"]
        self.assertGreater(overall["total"], 0)
        self.assertGreaterEqual(overall["accuracy"], 0.0)
        self.assertLessEqual(overall["accuracy"], 1.0)
        self.assertIn("ci95", overall)
        self.assertIn("arithmetic", summary["per_topic"])

    def test_report_states_no_training_and_no_tools(self) -> None:
        report = harness.evaluate(self.model, ("arithmetic",), 1, harness.DEFAULT_EVAL_SEED, 1)
        summary = harness.summarize(
            report, suite="arithmetic", seed=harness.DEFAULT_EVAL_SEED,
            training_data_seed=harness.NOTEBOOK_DATA_SEED, topics=("arithmetic",),
            checkpoint=None, step=None, dry_run=False, max_new_tokens=1,
        )
        self.assertFalse(summary["training_performed"])
        self.assertFalse(summary["tools_available_to_model"])
        self.assertEqual(summary["evaluation_mode"], "model_only")
        self.assertTrue(summary["seeds_are_disjoint"])

    def test_dry_run_is_labelled_a_wiring_check(self) -> None:
        summary = harness.summarize(
            {"correct": 0, "sample_counts": {"total": 2}, "per_topic": {}},
            suite="arithmetic", seed=harness.DEFAULT_EVAL_SEED,
            training_data_seed=harness.NOTEBOOK_DATA_SEED, topics=("arithmetic",),
            checkpoint=None, step=None, dry_run=True, max_new_tokens=2,
        )
        self.assertTrue(summary["dry_run"])
        self.assertIn("NOT a quality measurement", summary["dry_run_means"])
        self.assertIn("DRY RUN", harness._format(summary))

    def test_human_output_never_implies_training(self) -> None:
        summary = harness.summarize(
            {"correct": 1, "sample_counts": {"total": 2},
             "per_topic": {"arithmetic": {"total": 2, "exact_correct": 1}}},
            suite="arithmetic", seed=harness.DEFAULT_EVAL_SEED,
            training_data_seed=harness.NOTEBOOK_DATA_SEED, topics=("arithmetic",),
            checkpoint=None, step=None, dry_run=False, max_new_tokens=2,
        )
        text = harness._format(summary)
        self.assertIn("no training was performed", text)
        self.assertIn("95% CI", text)

    def test_summary_is_json_serialisable(self) -> None:
        summary = harness.summarize(
            {"correct": 1, "sample_counts": {"total": 2}, "per_topic": {}},
            suite="arithmetic", seed=harness.DEFAULT_EVAL_SEED,
            training_data_seed=harness.NOTEBOOK_DATA_SEED, topics=("arithmetic",),
            checkpoint=None, step=None, dry_run=False, max_new_tokens=2,
        )
        self.assertIsInstance(json.dumps(summary), str)


class CheckpointRoundTripTests(unittest.TestCase):
    def test_saved_checkpoint_config_is_read_back_and_loaded(self) -> None:
        from ultron_core.checkpoint import save_checkpoint

        config = tiny_config()
        model = harness.build_model(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            save_checkpoint(path, model, config, step=0)

            read_back = harness.read_checkpoint_config(path)
            self.assertEqual(read_back.to_dict(), config.to_dict())

            loaded, loaded_config, metadata = harness.load_trained_model(path)
            self.assertEqual(loaded_config.to_dict(), config.to_dict())
            self.assertEqual(metadata.get("step"), 0)
            self.assertEqual(sum(p.numel() for p in loaded.parameters()),
                             sum(p.numel() for p in model.parameters()))

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            harness.read_checkpoint_config(Path("/nonexistent/latest.pt"))


class SuiteSelectionTests(unittest.TestCase):
    def test_all_covers_every_allowlisted_topic(self) -> None:
        from ultron_core.data_generation import SUPPORTED_TOPICS

        self.assertEqual(harness.topics_for("all"), tuple(SUPPORTED_TOPICS))

    def test_single_topic_selection(self) -> None:
        self.assertEqual(harness.topics_for("arithmetic"), ("arithmetic",))

    def test_unlisted_topic_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            harness.topics_for("topology")


class ReasoningStyleEvaluationTests(unittest.TestCase):
    """A step-by-step trace must be scored on its final answer line only."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = tiny_config()
        cls.model = harness.build_model(cls.config)

    def _summary(self, report, style):
        return harness.summarize(
            report, suite="arithmetic", seed=harness.DEFAULT_EVAL_SEED,
            training_data_seed=harness.NOTEBOOK_DATA_SEED, topics=("arithmetic",),
            checkpoint=None, step=None, dry_run=False, max_new_tokens=8, style=style,
        )

    def test_reasoning_style_is_a_choice(self) -> None:
        args = harness.build_parser().parse_args(["--style", "reasoning"])
        self.assertEqual(args.style, "reasoning")

    def test_token_budget_allows_a_trace(self) -> None:
        self.assertGreaterEqual(harness.MAX_NEW_TOKENS, 128,
                                "a multi-step trace needs more than the old 64-token cap")

    def test_reasoning_run_reports_mode_and_loops(self) -> None:
        report = harness.evaluate(self.model, ("arithmetic",), 1,
                                  harness.DEFAULT_EVAL_SEED, 2, style="reasoning")
        self.assertEqual(report["evaluation_mode"], "model_only_reasoning")
        self.assertIn("loop_report", report)
        summary = self._summary(report, "reasoning")
        self.assertEqual(summary["style"], "reasoning")
        self.assertIsNotNone(summary["loop_report"])

    def test_human_output_reports_loops(self) -> None:
        summary = harness.summarize(
            {"correct": 0, "sample_counts": {"total": 2}, "per_topic": {},
             "loop_report": {"predictions": 2, "looped": 1, "loop_rate": 0.5, "examples": []}},
            suite="arithmetic", seed=harness.DEFAULT_EVAL_SEED,
            training_data_seed=harness.NOTEBOOK_DATA_SEED, topics=("arithmetic",),
            checkpoint=None, step=None, dry_run=False, max_new_tokens=8, style="reasoning",
        )
        self.assertIn("repetition loops: 1/2", harness._format(summary))


if __name__ == "__main__":
    unittest.main()
