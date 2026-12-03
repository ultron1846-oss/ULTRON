"""Tests for the curriculum readiness audit tool."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.curriculum_readiness import (
    GENERATOR_MODULES,
    build_report,
    load_registry,
    main,
    render_markdown,
    resolve_generators,
)


class RegistryTests(unittest.TestCase):
    def test_registry_loads_and_covers_every_band(self) -> None:
        entries = load_registry()
        self.assertGreaterEqual(len(entries), 200)
        bands = {entry["grade_band"] for entry in entries}
        self.assertIn("Core", bands)
        self.assertIn("University", bands)
        for required in ("G1-2", "G3-4", "G5-6"):
            self.assertIn(required, bands)

    def test_malformed_registry_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.json"
            path.write_text(json.dumps({"topics": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_registry(path)
            path.write_text(json.dumps({"nope": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_registry(path)


class GeneratorResolutionTests(unittest.TestCase):
    def test_every_declared_module_imports_and_exposes_generators(self) -> None:
        generators, failures = resolve_generators()
        self.assertEqual(failures, [], f"generator modules failed to import: {failures}")
        self.assertGreater(len(generators), 100)
        for name, _bands in GENERATOR_MODULES:
            module_generators = {
                topic for topic, _factory in generators.items()
            }
            self.assertTrue(module_generators, name)


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = build_report(samples=2, bands=("G1-2", "G3-4"))

    def test_filtered_report_is_usable(self) -> None:
        summary = self.report["summary"]
        self.assertEqual(summary["topics_in_scope"], 10)
        self.assertEqual(summary["usable"], 10)
        self.assertEqual(summary["broken_generators"], 0)

    def test_rows_carry_the_audit_fields(self) -> None:
        for row in self.report["topics"]:
            for field in ("topic", "grade_band", "generator", "usable",
                          "trainable_today", "verifier_named", "with_steps", "errors"):
                self.assertIn(field, row)
            self.assertTrue(row["usable"], row["topic"])
            self.assertTrue(row["verifier_named"], row["topic"])
            self.assertFalse(row["trainable_today"], row["topic"])

    def test_samples_are_individually_verified(self) -> None:
        row = next(item for item in self.report["topics"] if item["topic"] == "addition")
        self.assertEqual(row["samples_ok"], 2)
        self.assertEqual(row["errors"], [])

    def test_unknown_band_filter_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_report(samples=1, bands=("NOT-A-BAND",))

    def test_zero_samples_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_report(samples=0)


class CoreBandTests(unittest.TestCase):
    def test_core_band_counts_are_the_pipeline_whitelist(self) -> None:
        report = build_report(samples=1, bands=("Core",))
        summary = report["summary"]
        self.assertEqual(summary["topics_in_scope"], 8)
        self.assertEqual(summary["trainable_today"], 8)
        self.assertEqual(summary["usable"], 8)

    def test_untrusted_topic_is_not_trainable(self) -> None:
        report = build_report(samples=1, bands=("G1-2",))
        self.assertTrue(all(row["trainable_today"] is False for row in report["topics"]))


class FullReportTests(unittest.TestCase):
    def test_full_report_is_deterministic_and_consistent(self) -> None:
        first = build_report(samples=1)
        second = build_report(samples=1)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        summary = first["summary"]
        self.assertLessEqual(summary["usable"], summary["topics_in_scope"])
        self.assertEqual(
            summary["usable"] + summary["catalogue_only"] + summary["broken_generators"],
            summary["topics_in_scope"],
        )
        self.assertLess(summary["usable"], summary["topics_in_scope"] * 0.7)
        self.assertGreater(summary["usable"], 100)
        self.assertEqual(summary["trainable_today"], 8)

    def test_markdown_contains_the_headline_numbers(self) -> None:
        report = build_report(samples=1)
        markdown = render_markdown(report)
        self.assertIn("# Curriculum readiness", markdown)
        self.assertIn("trainable by the pipeline today", markdown)
        self.assertIn("| band | topics | usable |", markdown)


class CommandLineTests(unittest.TestCase):
    def test_json_output_defaults_to_stdout_summary(self) -> None:
        self.assertEqual(main(["--samples", "1", "--bands", "G1-2"]), 0)

    def test_json_out_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.json"
            self.assertEqual(
                main(["--samples", "1", "--bands", "G1-2", "--json-out", str(target)]), 0
            )
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(payload["summary"]["topics_in_scope"], 4)

    def test_strict_mode_passes_when_nothing_is_broken(self) -> None:
        self.assertEqual(main(["--samples", "1", "--bands", "G1-2", "--strict"]), 0)


if __name__ == "__main__":
    unittest.main()
