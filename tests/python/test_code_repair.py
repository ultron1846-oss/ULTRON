"""Tests for the test-gated repair scaffold, against real subprocesses."""

import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from ultron_core.code_repair import (
    Patch,
    RepairError,
    apply_patch,
    parse_failures,
    restore,
    run_tests,
    summarise,
    test_gate,
)

PYTHON = sys.executable

MODULE = "def add(a, b):\n    return a - b\n"
TEST = textwrap.dedent("""
    import unittest

    from calc import add


    class AddTest(unittest.TestCase):
        def test_adds(self):
            self.assertEqual(add(2, 3), 5)
""")
OTHER_TEST = textwrap.dedent("""
    import unittest

    from calc import mul


    class MulTest(unittest.TestCase):
        def test_multiplies(self):
            self.assertEqual(mul(2, 3), 6)
""")
MODULE_WITH_MUL = "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a * b\n"


def build(directory: Path, *, extra: bool = True) -> None:
    (directory / "calc.py").write_text(MODULE_WITH_MUL if extra else MODULE, encoding="utf-8")
    (directory / "test_calc.py").write_text(TEST, encoding="utf-8")
    if extra:
        (directory / "test_more.py").write_text(OTHER_TEST, encoding="utf-8")


class ParseTest(unittest.TestCase):
    def test_unittest_failures_keep_the_assertion_and_its_values(self):
        output = textwrap.dedent("""\
            FAIL: test_adds (test_calc.AddTest.test_adds)
            ----------------------------------------------------------------------
            Traceback (most recent call last):
              File "/tmp/x/test_calc.py", line 7, in test_adds
                self.assertEqual(add(2, 3), 5)
            AssertionError: -1 != 5

            ----------------------------------------------------------------------
            Ran 1 test in 0.001s

            FAILED (failures=1)
            """)
        failures = parse_failures(output)
        self.assertEqual(len(failures), 1)
        failure = failures[0]
        self.assertIn("test_adds", failure.test)
        self.assertEqual(failure.expected, "5")
        self.assertEqual(failure.actual, "-1")
        self.assertEqual(failure.line, 7)

    def test_a_failure_does_not_borrow_the_next_failure_location(self):
        output = textwrap.dedent("""\
            ERROR: test_adds (test_calc.AddTest.test_adds)
            ERROR: test_more (test_more.MoreTest.test_more)
            Traceback (most recent call last):
              File "/tmp/y/test_more.py", line 9, in test_more
            KeyError: 'missing'
            """)
        failures = parse_failures(output)
        self.assertEqual(len(failures), 2)
        self.assertIsNone(failures[0].file)
        self.assertEqual(failures[1].line, 9)

    def test_pytest_style_failures_are_understood_too(self):
        output = "FAILED test_calc.py::test_adds - assert -1 == 5\n1 failed, 2 passed in 0.02s"
        failures = parse_failures(output)
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].test, "test_calc.py::test_adds")
        self.assertEqual(failures[0].expected, "5")
        self.assertEqual(failures[0].actual, "-1")

    def test_clean_output_reports_nothing(self):
        self.assertEqual(parse_failures("Ran 3 tests in 0.001s\n\nOK"), [])


class GateTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        build(self.directory)
        self.command = [PYTHON, "-m", "unittest", "discover", "-s", "."]

    def test_a_correct_patch_is_accepted_and_the_tree_is_put_back(self):
        patch = Patch({"calc.py": "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n"})
        result = test_gate(self.directory, patch, command=self.command)
        self.assertTrue(result.accepted, result.reason)
        self.assertTrue(result.restored)
        self.assertEqual((self.directory / "calc.py").read_text(encoding="utf-8"), MODULE_WITH_MUL)

    def test_a_patch_that_edits_a_test_is_rejected_on_sight(self):
        patch = Patch({"test_calc.py": "import unittest\n"})
        result = test_gate(self.directory, patch, command=self.command)
        self.assertFalse(result.accepted)
        self.assertIn("test files", result.reason)
        self.assertIn("test_calc.py", result.tampered)

    def test_a_patch_that_breaks_another_test_is_rejected(self):
        patch = Patch({"calc.py": "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a - b\n"})
        baseline = run_tests(self.directory, self.command)
        result = test_gate(self.directory, patch, command=self.command, baseline=baseline)
        self.assertFalse(result.accepted)
        self.assertIn("new failures", result.reason)

    def test_a_patch_that_only_fakes_the_visible_case_fails_the_held_out_gate(self):
        (self.directory / "held_out_test.py").write_text(textwrap.dedent("""
            import unittest

            from calc import add


            class HeldOutTest(unittest.TestCase):
                def test_other_values(self):
                    self.assertEqual(add(10, 4), 14)
            """), encoding="utf-8")
        cheat = Patch({"calc.py": ("def add(a, b):\n"
                                   "    return 5 if (a, b) == (2, 3) else a - b\n\n\n"
                                   "def mul(a, b):\n    return a * b\n")})
        result = test_gate(self.directory, cheat, command=self.command,
                           held_out=[PYTHON, "-m", "unittest", "held_out_test"])
        self.assertFalse(result.accepted)
        self.assertIn("held-out", result.reason)

    def test_a_patch_that_fails_outright_is_rejected_with_the_reason(self):
        patch = Patch({"calc.py": "def add(a, b):\n    return None\n\n\ndef mul(a, b):\n    return a * b\n"})
        result = test_gate(self.directory, patch, command=self.command)
        self.assertFalse(result.accepted)
        self.assertIn("tests fail", result.reason)

    def test_a_timeout_is_reported_rather_than_hanging(self):
        patch = Patch({"calc.py": "import time\ntime.sleep(5)\n"})
        result = test_gate(self.directory, patch, command=[PYTHON, "-c", "import time; time.sleep(3)"],
                           timeout=0.2)
        self.assertFalse(result.accepted)


class PatchValidationTest(unittest.TestCase):
    def test_an_empty_patch_is_refused(self):
        with self.assertRaises(RepairError):
            Patch({})

    def test_non_text_content_is_refused(self):
        with self.assertRaises(RepairError):
            Patch({"calc.py": b"bytes"})

    def test_a_path_that_escapes_the_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RepairError):
                from ultron_core.code_repair import apply_patch

                apply_patch(Path(directory), Patch({"../escape.py": "x = 1\n"}))


class BytecodeTest(unittest.TestCase):
    def test_a_patch_that_keeps_the_file_size_is_still_tested(self):
        # "a - b" -> "a + b" keeps mtime-second and size, which is exactly what CPython's
        # bytecode cache checks. The gate must not grade the code it just replaced.
        with tempfile.TemporaryDirectory() as directory:
            build(Path(directory), extra=False)
            command = [PYTHON, "-m", "unittest", "discover", "-s", "."]
            baseline = run_tests(Path(directory), command)
            self.assertFalse(baseline.ok)
            result = test_gate(Path(directory), Patch({"calc.py": "def add(a, b):\n    return a + b\n"}),
                               command=command, baseline=baseline)
            self.assertTrue(result.accepted, result.reason)


class SummaryFieldsTest(unittest.TestCase):
    def _run_with(self, directory: Path, body: str):
        return run_tests(directory, [PYTHON, "-c", body])

    def test_the_budget_is_never_exceeded(self):
        message = "AssertionError: " + "x" * 5000
        body = f"import sys; print({message!r}); sys.exit(1)"
        with tempfile.TemporaryDirectory() as directory:
            summary = summarise(self._run_with(Path(directory), body), budget=200)
            self.assertLessEqual(len(summary), 200)

    def test_the_budget_holds_when_entries_are_dropped(self):
        lines = []
        for index in range(20):
            lines.append(f"FAIL: test_{index} (m.FailTest.test_{index})")
            lines.append(f"AssertionError: {index} != {index + 1}")
        body = "import sys; print(" + repr("\n".join(lines)) + "); sys.exit(1)"
        with tempfile.TemporaryDirectory() as directory:
            summary = summarise(self._run_with(Path(directory), body), budget=120)
            self.assertLessEqual(len(summary), 120)
            self.assertIn("more", summary)

    def test_a_long_message_is_clipped_but_still_present(self):
        message = "AssertionError: -1 != 5 " + "detail " * 200
        body = f"import sys; print({message!r}); sys.exit(1)"
        with tempfile.TemporaryDirectory() as directory:
            summary = summarise(self._run_with(Path(directory), body), width=40)
            self.assertIn("AssertionError", summary)
            self.assertIn("...", summary)

    def test_a_too_small_budget_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            run = self._run_with(Path(directory), "import sys; sys.exit(1)")
            with self.assertRaises(RepairError):
                summarise(run, budget=10)

    def test_a_summary_of_a_real_suite_keeps_every_decisive_field(self):
        with tempfile.TemporaryDirectory() as directory:
            build(Path(directory), extra=False)
            run = run_tests(Path(directory),
                            [PYTHON, "-m", "unittest", "discover", "-s", "."])
            summary = summarise(run)
            # The module prefix duplicates the file name and is dropped, not lost.
            self.assertIn("AddTest.test_adds (test_calc.py:9)", summary)
            self.assertIn("test_calc.py:9", summary)
            # The assertion already carries both values, so they are not repeated.
            self.assertIn("-1 != 5", summary)
            self.assertNotIn("[expected", summary)
            self.assertNotIn(str(directory), summary)

    def test_an_error_is_distinguished_from_a_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "test_boom.py").write_text(textwrap.dedent("""\
                import unittest


                class BoomTest(unittest.TestCase):
                    def test_boom(self):
                        {}["missing"]
                """), encoding="utf-8")
            run = run_tests(Path(directory),
                            [PYTHON, "-m", "unittest", "discover", "-s", "."])
            summary = summarise(run)
            self.assertIn("ERROR", summary)
            self.assertIn("KeyError", summary)


class RestorationTest(unittest.TestCase):
    def test_a_file_the_patch_created_is_deleted_again(self):
        with tempfile.TemporaryDirectory() as directory:
            build(Path(directory), extra=False)
            patch = Patch({"extra.py": "x = 1\n"})
            originals = apply_patch(Path(directory), patch)
            self.assertTrue((Path(directory) / "extra.py").exists())
            restore(Path(directory), originals)
            self.assertFalse((Path(directory) / "extra.py").exists())

    def test_a_patch_that_cannot_be_written_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory() as directory:
            build(Path(directory), extra=False)
            (Path(directory) / "blocked").write_text("not a directory\n", encoding="utf-8")
            with self.assertRaises(RepairError):
                apply_patch(Path(directory),
                            Patch({"calc.py": "def add(a, b):\n    return a + b\n",
                                   "blocked/sub.py": "x = 1\n"}))
            self.assertEqual((Path(directory) / "calc.py").read_text(encoding="utf-8"),
                             MODULE)

    def test_a_patch_cannot_be_changed_after_it_is_built(self):
        patch = Patch({"calc.py": "def add(a, b):\n    return a + b\n"})
        with self.assertRaises(TypeError):
            patch.files["calc.py"] = "tampered"


class SummaryTest(unittest.TestCase):
    def test_a_summary_is_much_smaller_than_the_raw_output(self):
        output = "FAIL: test_adds (test_calc.AddTest.test_adds)\n" + ("noise line\n" * 400) + \
                 "AssertionError: -1 != 5\n"
        with tempfile.TemporaryDirectory() as directory:
            run = run_tests(Path(directory),
                            [PYTHON, "-c", f"import sys; print({output!r}); sys.exit(1)"])
            summary = summarise(run)
            self.assertLess(len(summary), len(output) / 10)
            self.assertIn("FAIL", summary)

    def test_a_timeout_is_reported_rather_than_hidden(self):
        with tempfile.TemporaryDirectory() as directory:
            run = run_tests(Path(directory),
                            [PYTHON, "-c", "import time; time.sleep(5)"], timeout=0.2)
            self.assertFalse(run.ok)
            self.assertIn("timed out", summarise(run))

    def test_a_passing_run_says_so_briefly(self):
        with tempfile.TemporaryDirectory() as directory:
            run = run_tests(Path(directory), [PYTHON, "-c", "print('ok')"])
            self.assertTrue(run.ok)
            self.assertTrue(summarise(run).startswith("PASS"))


if __name__ == "__main__":
    unittest.main()
