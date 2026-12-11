"""Tests for the sandboxed code execution agent tool.

These tests verify that code_exec runs safe Python, rejects dangerous
constructs, enforces timeouts, and captures output correctly.
"""

from __future__ import annotations

import unittest

from ultron_core.code_executor import (
    CODE_EXEC_TOOL,
    CodeExecutorError,
    run_code_exec,
)


class CodeExecutorTests(unittest.TestCase):
    """Happy-path and safety tests for run_code_exec."""

    def test_basic_arithmetic(self):
        result = run_code_exec(
            {"code": "x = 2 + 3 * 4\nresult = x", "result_variable": "result"}
        )
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["result"], "14")
        self.assertFalse(result["truncated"])

    def test_print_output_captured(self):
        result = run_code_exec({"code": 'print("hello")\nprint(42)'})
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("hello", result["stdout"])
        self.assertIn("42", result["stdout"])

    def test_list_comprehension(self):
        result = run_code_exec(
            {"code": "squares = [i * i for i in range(5)]\nresult = sum(squares)", "result_variable": "result"}
        )
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["result"], "30")

    def test_no_result_variable(self):
        result = run_code_exec({"code": "x = 1 + 1"})
        self.assertEqual(result["exit_code"], 0)
        self.assertIsNone(result["result"])

    def test_stderr_captured(self):
        # Raise an exception to produce stderr output without using imports.
        result = run_code_exec({"code": 'raise RuntimeError("boom")'})
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("boom", result["stderr"])

    def test_tool_spec_has_name_and_schema(self):
        self.assertEqual(CODE_EXEC_TOOL["name"], "code_exec")
        self.assertIn("input_schema", CODE_EXEC_TOOL)
        self.assertIn("code", CODE_EXEC_TOOL["input_schema"]["properties"])


class CodeExecutorSafetyTests(unittest.TestCase):
    """Tests that dangerous code is rejected before execution."""

    def test_import_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "import os"})

    def test_import_from_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "from os import path"})

    def test_dunder_attribute_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "x = {}.__class__"})

    def test_dunder_globals_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "x = (lambda: 0).__globals__"})

    def test_open_call_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "open('/etc/passwd')"})

    def test_exec_call_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "exec('1+1')"})

    def test_eval_call_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "eval('1+1')"})

    def test_breakpoint_call_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "breakpoint()"})

    def test_empty_code_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": ""})

    def test_non_string_code_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": 123})

    def test_syntax_error_rejected(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "def foo(:"})

    def test_timeout_enforced(self):
        with self.assertRaises(CodeExecutorError):
            run_code_exec({"code": "import time; time.sleep(10)", "timeout_seconds": 1})


class CodeExecutorEdgeCaseTests(unittest.TestCase):
    """Edge-case behaviour."""

    def test_timeout_clamped_to_max(self):
        # A very large timeout should be clamped, not crash.
        result = run_code_exec(
            {"code": "x = 1", "timeout_seconds": 9999}
        )
        self.assertEqual(result["exit_code"], 0)

    def test_result_variable_not_defined(self):
        # Referencing an undefined variable should produce an error result,
        # not crash the executor.
        result = run_code_exec(
            {"code": "result = undefined_variable", "result_variable": "result"}
        )
        self.assertNotEqual(result["exit_code"], 0)
        self.assertTrue(result["stderr"])
        self.assertIsNone(result["result"])


if __name__ == "__main__":
    unittest.main()
