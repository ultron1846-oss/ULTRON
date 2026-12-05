"""Tests for the preflight gate that keeps math-engine.js in step with its source."""

import pathlib
import tempfile
import unittest
from unittest import mock

from tools import preflight


def fake_runner(build_code=0, diff_code=0, build_output=""):
    """A stand-in for preflight._run that records commands and returns fixed codes."""
    calls = []

    def run(command, *, cwd=preflight.ROOT, timeout=600):
        calls.append(list(command))
        if "build:math" in command:
            return build_code, build_output, 0.01
        return diff_code, "", 0.01

    return run, calls


class GateTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = pathlib.Path(self.directory.name)
        (self.root / "node_modules" / ".bin").mkdir(parents=True)
        (self.root / "node_modules" / ".bin" / "tsc").write_text("#!/bin/sh\n")

    def test_a_current_engine_passes(self):
        run, calls = fake_runner()
        with mock.patch.object(preflight, "_run", run), \
                mock.patch.object(preflight, "ROOT", self.root), \
                mock.patch("shutil.which", return_value="/usr/bin/npm"):
            ok, message = preflight.check_math_engine()
        self.assertTrue(ok)
        self.assertIn("matches", message)
        self.assertTrue(any("build:math" in command for command in calls))

    def test_a_stale_engine_fails_with_an_actionable_message(self):
        run, _ = fake_runner(diff_code=1)
        with mock.patch.object(preflight, "_run", run), \
                mock.patch.object(preflight, "ROOT", self.root), \
                mock.patch("shutil.which", return_value="/usr/bin/npm"):
            ok, message = preflight.check_math_engine()
        self.assertFalse(ok)
        self.assertIn("stale", message)

    def test_a_compile_error_fails_and_names_it(self):
        run, _ = fake_runner(build_code=2, build_output="error TS1005: expected ';'")
        with mock.patch.object(preflight, "_run", run), \
                mock.patch.object(preflight, "ROOT", self.root), \
                mock.patch("shutil.which", return_value="/usr/bin/npm"):
            ok, message = preflight.check_math_engine()
        self.assertFalse(ok)
        self.assertIn("tsc failed", message)
        self.assertIn("TS1005", message)

    def test_without_node_the_check_is_skipped_not_failed(self):
        run, calls = fake_runner()
        with mock.patch.object(preflight, "_run", run), \
                mock.patch.object(preflight, "ROOT", self.root), \
                mock.patch("shutil.which", return_value=None):
            ok, message = preflight.check_math_engine()
        self.assertTrue(ok)
        self.assertIn("skipped", message)
        self.assertEqual(calls, [])

    def test_without_typescript_the_check_is_skipped(self):
        (self.root / "node_modules" / ".bin" / "tsc").unlink()
        run, calls = fake_runner()
        with mock.patch.object(preflight, "_run", run), \
                mock.patch.object(preflight, "ROOT", self.root), \
                mock.patch("shutil.which", return_value="/usr/bin/npm"):
            ok, message = preflight.check_math_engine()
        self.assertTrue(ok)
        self.assertEqual(calls, [])

    def test_the_gate_is_registered(self):
        self.assertIn("engine", [name for name, _ in preflight.CHECKS])


if __name__ == "__main__":
    unittest.main()
