"""Tests for the benchmark registry: extraction, structure, contamination, reproduction."""

import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from ultron_core.registry import (
    Benchmark,
    Registry,
    RegistryError,
    contamination,
    extract,
)


def record(**overrides) -> Benchmark:
    values = dict(name="unit", value=1.0, unit="", command="tools/benchmarks.py",
                  key="a", out="/tmp/out", revision="abc1234")
    values.update(overrides)
    return Benchmark(**values)


class ExtractTest(unittest.TestCase):
    def test_a_dotted_key_walks_dicts_and_lists(self):
        payload = {"conditions": {"20": {"coverage": 0.967}}, "rows": [{"ratio": 11.2}]}
        self.assertAlmostEqual(extract(payload, "conditions.20.coverage"), 0.967)
        self.assertAlmostEqual(extract(payload, "rows.0.ratio"), 11.2)

    def test_a_missing_field_or_index_is_named_in_the_error(self):
        with self.assertRaises(RegistryError):
            extract({"a": {}}, "a.b")
        with self.assertRaises(RegistryError):
            extract({"rows": []}, "rows.3")
        with self.assertRaises(RegistryError):
            extract({"a": "text"}, "a.b")

    def test_a_non_numeric_value_is_refused(self):
        with self.assertRaises(RegistryError):
            extract({"a": "not a number"}, "a")


class RecordTest(unittest.TestCase):
    def test_an_empty_name_or_non_finite_value_is_refused(self):
        with self.assertRaises(RegistryError):
            record(name="  ")
        with self.assertRaises(RegistryError):
            record(value=float("nan"))

    def test_duplicates_are_refused(self):
        registry = Registry()
        registry.add(record(name="one"))
        with self.assertRaises(RegistryError):
            registry.add(record(name="one"))

    def test_tolerance_is_what_decides_a_match(self):
        self.assertTrue(record(value=10.0, tolerance=1.0).matches(10.5))
        self.assertFalse(record(value=10.0, tolerance=1.0).matches(12.0))

    def test_a_round_trip_preserves_every_field(self):
        registry = Registry()
        registry.add(record(name="round", checkpoint="/tmp/x", notes="why"))
        with tempfile.TemporaryDirectory() as directory:
            path = registry.save(Path(directory) / "r.json")
            again = Registry.load(path)
            self.assertEqual(again.get("round"), registry.get("round"))


class VerifyTest(unittest.TestCase):
    def test_a_missing_script_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = Registry()
            registry.add(record(name="ghost", command="tools/no_such_tool.py"))
            problems = registry.verify(repository=Path(directory))
            self.assertTrue(any("missing" in problem and "ghost" in problem
                                for problem in problems))

    def test_a_stale_revision_and_a_missing_checkpoint_are_warnings(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = Registry()
            registry.add(record(name="old", revision="0000000",
                                checkpoint=str(Path(directory) / "absent")))
            problems = registry.verify(repository=Path("."), revision="abc1234")
            self.assertTrue(all(problem.startswith("warn:") for problem in problems))

    def test_a_checkpoint_without_held_out_sets_cannot_be_cleared(self):
        payload = {"task": "no holds barred"}
        with tempfile.TemporaryDirectory() as directory:
            metrics = Path(directory) / "metrics.json"
            metrics.write_text(json.dumps(payload), encoding="utf-8")
            problems = contamination(metrics)
            self.assertTrue(any("cannot be ruled out" in problem for problem in problems))

    def test_a_contaminated_checkpoint_is_reported(self):
        payload = {"held_out_by_task": {"single": [{"prompt": "What is 99 + 99?", "answer": "198"}]}}
        with tempfile.TemporaryDirectory() as directory:
            metrics = Path(directory) / "metrics.json"
            metrics.write_text(json.dumps(payload), encoding="utf-8")
            problems = contamination(metrics)
            self.assertTrue(any("not in the task's example set" in problem
                                for problem in problems))


class ReproduceTest(unittest.TestCase):
    def test_a_reproduction_runs_the_command_and_compares_the_value(self):
        script = textwrap.dedent("""\
            import json, pathlib, sys
            out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(json.dumps({"score": 0.5}))
            """)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "producer.py").write_text(script, encoding="utf-8")
            registry = Registry()
            registry.add(record(name="fake", value=0.5, command="producer.py --out {out}",
                                key="score", out=str(root / "results")))
            message = registry.reproduce("fake", repository=root, timeout=60)
            self.assertIn("matches", message)
            registry.benchmarks[0] = record(name="fake", value=0.9,
                                            command="producer.py --out {out}", key="score",
                                            out=str(root / "results"))
            self.assertIn("DIFFERS", registry.reproduce("fake", repository=root, timeout=60))

    def test_a_command_that_fails_is_reported_as_a_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "boom.py").write_text("raise SystemExit(3)\n", encoding="utf-8")
            registry = Registry()
            registry.add(record(name="boom", command="boom.py", key="score",
                                out=str(root / "results")))
            self.assertIn("FAILED", registry.reproduce("boom", repository=root, timeout=60))

    def test_a_missing_key_reports_failed_instead_of_raising(self):
        script = textwrap.dedent("""\
            import json, pathlib, sys
            out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(json.dumps({"other": 1.0}))
            """)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "partial.py").write_text(script, encoding="utf-8")
            registry = Registry()
            registry.add(record(name="missing", command="partial.py --out {out}",
                                key="arms.draft-model.accepted_per_round",
                                out=str(root / "results")))
            message = registry.reproduce("missing", repository=root, timeout=60)
            self.assertIn("FAILED", message)
            self.assertIn("draft-model", message)

    def test_cli_reproduce_exits_nonzero_on_diff_or_failure(self):
        import contextlib
        import io
        import sys
        tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import benchmarks as cli

        script = textwrap.dedent("""\
            import json, pathlib, sys
            out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(json.dumps({"score": 0.25}))
            """)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "p.py").write_text(script, encoding="utf-8")
            reg_path = root / "registry.json"
            reg = Registry()
            reg.add(record(name="ok", value=0.25, command="p.py --out {out}",
                           key="score", out=str(root / "o1")))
            reg.add(record(name="drift", value=0.9, command="p.py --out {out}",
                           key="score", out=str(root / "o2")))
            reg.save(reg_path)

            old_root, old_reg = cli.ROOT, cli.REGISTRY
            try:
                cli.ROOT, cli.REGISTRY = root, reg_path
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(["reproduce", "ok"]), 0)
                    self.assertEqual(cli.main(["reproduce", "drift"]), 1)
            finally:
                cli.ROOT, cli.REGISTRY = old_root, old_reg


if __name__ == "__main__":
    unittest.main()
