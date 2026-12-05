"""Tests for the repository sweep.

The sweep is the watchdog that runs every ten minutes, so its detectors are
tested the way a linter is: a synthetic file is planted with one known smell and
the tool must find exactly that one, and a clean file must produce nothing.
"""

import pathlib
import sys
import tempfile
import textwrap
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
for candidate in (str(ROOT), str(ROOT / "tools")):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import repo_sweep  # noqa: E402


def sweep_source(source: str, name: str = "sample.py") -> list:
    """Sweep one file written into a throwaway tree."""
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        (root / name).write_text(textwrap.dedent(source))
        report = repo_sweep.sweep(root)
    return report["findings"]


class DetectorTest(unittest.TestCase):
    def test_clean_file_has_no_findings(self):
        findings = sweep_source(
            '''
            """A clean module."""

            def add(first, second):
                return first + second
            '''
        )
        self.assertEqual(findings, [])

    def test_bare_except_is_an_error(self):
        findings = sweep_source(
            '''
            def read(path):
                try:
                    return open(path).read()
                except:
                    return None
            '''
        )
        kinds = {finding["kind"] for finding in findings}
        self.assertIn("bare-except", kinds)
        self.assertEqual(
            [f["severity"] for f in findings if f["kind"] == "bare-except"], ["error"]
        )

    def test_mutable_default_is_an_error(self):
        findings = sweep_source(
            '''
            def collect(item, bucket=[]):
                bucket.append(item)
                return bucket
            '''
        )
        self.assertEqual(
            [f["severity"] for f in findings if f["kind"] == "mutable-default"], ["error"]
        )

    def test_silent_except_is_flagged(self):
        findings = sweep_source(
            '''
            def load(path):
                try:
                    return open(path).read()
                except OSError:
                    return None
            '''
        )
        self.assertIn("silent-except", {f["kind"] for f in findings})

    def test_long_function_is_flagged(self):
        body = "\n".join(f"    value += {index}" for index in range(70))
        findings = sweep_source(f"def grind():\n    value = 0\n{body}\n    return value\n")
        self.assertIn("function-too-long", {f["kind"] for f in findings})

    def test_deep_nesting_is_flagged(self):
        findings = sweep_source(
            '''
            def deep(a, b, c, d, e):
                if a:
                    if b:
                        if c:
                            if d:
                                if e:
                                    return 1
                return 0
            '''
        )
        self.assertIn("deep-nesting", {f["kind"] for f in findings})

    def test_elif_chain_is_not_deep_nesting(self):
        branches = "".join(
            f"    {'if' if index == 0 else 'elif'} value == {index}:\n        return {index}\n"
            for index in range(12)
        )
        findings = sweep_source(f"def dispatch(value):\n{branches}    return -1\n")
        self.assertNotIn("deep-nesting", {f["kind"] for f in findings})

    def test_wildcard_import_in_library_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "ultron_core").mkdir()
            (root / "ultron_core" / "mod.py").write_text("from os.path import *\n")
            report = repo_sweep.sweep(root)
        flagged = [f for f in report["findings"] if f["kind"] == "wildcard-import"]
        self.assertEqual([f["severity"] for f in flagged], ["error"])

    def test_todo_in_a_string_is_not_debt(self):
        findings = sweep_source(
            '''
            MESSAGE = "TODO: this is data, not a comment"


            def note():
                return MESSAGE
            '''
        )
        self.assertNotIn("debt-marker", {f["kind"] for f in findings})

    def test_todo_in_a_comment_is_debt(self):
        findings = sweep_source(
            '''
            def note():
                # TODO: replace this stub
                return 1
            '''
        )
        self.assertIn("debt-marker", {f["kind"] for f in findings})

    def test_unused_parameter_is_flagged(self):
        findings = sweep_source(
            '''
            def render(count, unused_margin):
                return "x" * count
            '''
        )
        self.assertIn("unused-parameter", {f["kind"] for f in findings})

    def test_duplicate_functions_are_found(self):
        findings = sweep_source(
            '''
            def first(alpha):
                total = 0
                for item in alpha:
                    if item > 0:
                        total += item
                    else:
                        total -= item
                return total


            def second(beta):
                result = 0
                for entry in beta:
                    if entry > 0:
                        result += entry
                    else:
                        result -= entry
                return result
            '''
        )
        self.assertIn("duplicate-function", {f["kind"] for f in findings})

    def test_print_outside_a_main_guard_is_flagged_in_library(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "ultron_core").mkdir()
            (root / "ultron_core" / "noisy.py").write_text(
                "def shout():\n    print('hello')\n"
            )
            report = repo_sweep.sweep(root)
        self.assertIn("print-in-library", {f["kind"] for f in report["findings"]})

    def test_print_inside_a_main_guard_is_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "ultron_core").mkdir()
            (root / "ultron_core" / "cli.py").write_text(
                "def main():\n    print('hello')\n\n\nif __name__ == '__main__':\n    main()\n"
            )
            report = repo_sweep.sweep(root)
        self.assertNotIn("print-in-library", {f["kind"] for f in report["findings"]})

    def test_unparseable_file_is_reported_not_raised(self):
        findings = sweep_source("def broken(:\n")
        self.assertEqual([f["kind"] for f in findings], ["unparseable"])


class ReportTest(unittest.TestCase):
    def test_check_mode_fails_only_on_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "clean.py").write_text("def add(a, b):\n    return a + b\n")
            self.assertEqual(repo_sweep.main(["--check", "--root", str(root)]), 0)
            (root / "bad.py").write_text("def f(x=[]):\n    return x\n")
            self.assertEqual(repo_sweep.main(["--check", "--root", str(root)]), 1)

    def test_json_report_has_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "sample.py").write_text("def f(x=[]):\n    return x\n")
            report_path = root / "report.json"
            repo_sweep.main(["--root", str(root), "--json", str(report_path)])
            import json

            report = json.loads(report_path.read_text())
        self.assertEqual(report["files"], 1)
        self.assertIn("by_severity", report)
        self.assertIn("by_kind", report)

    def test_render_mentions_the_counts(self):
        report = {"files": 2, "lines": 20, "findings": [], "by_severity": {},
                  "by_kind": {}}
        text = repo_sweep.render(report)
        self.assertIn("scanned 2 files", text)
        self.assertIn("clean", text)


class RealRepositoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = repo_sweep.sweep(ROOT)

    def test_this_repository_has_no_bare_excepts(self):
        report = self.report
        bare = [finding for finding in report["findings"] if finding["kind"] == "bare-except"]
        self.assertEqual([f"{f['path']}:{f['line']}" for f in bare], [])

    def test_this_repository_has_no_mutable_defaults(self):
        report = self.report
        mutable = [
            finding for finding in report["findings"]
            if finding["kind"] == "mutable-default"
        ]
        self.assertEqual([f"{f['path']}:{f['line']}" for f in mutable], [])

    def test_sweep_is_deterministic(self):
        first = self.report
        second = repo_sweep.sweep(ROOT)
        self.assertEqual(first["by_kind"], second["by_kind"])


if __name__ == "__main__":
    unittest.main()
