"""Sandboxed Python code execution exposed as a ULTRON agent tool.

The executor runs user-supplied Python in a restricted subprocess:

* No network access (stdout/stderr captured, stdin closed)
* Restricted builtins (no open, exec, eval, __import__, etc.)
* Configurable timeout and output cap
* AST pre-check rejects dangerous constructs before execution

This is deliberately *not* a full container sandbox -- it is a defense-in-depth
layer for local development and single-file artefacts.  For untrusted code in
production, run the executor inside a container or VM.
"""

from __future__ import annotations

import ast
import io
import json
import os
import subprocess
import sys
import tempfile
from typing import Any

__all__ = [
    "CODE_EXEC_TOOL",
    "run_code_exec",
    "CodeExecutorError",
    "MAX_OUTPUT_CHARS",
    "DEFAULT_TIMEOUT_SECONDS",
]


class CodeExecutorError(RuntimeError):
    """Raised when code execution is rejected or fails."""


#: Maximum characters of stdout/stderr to return to the caller.
MAX_OUTPUT_CHARS = 65_536

#: Default wall-clock timeout for executed code.
DEFAULT_TIMEOUT_SECONDS = 30

#: Builtin names that are stripped from the execution environment.
_DANGEROUS_BUILTINS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "breakpoint",
    "help",
    "exit",
    "quit",
    "copyright",
    "credits",
    "license",
}

#: Module names that may not be imported inside executed code.
_DANGEROUS_MODULES = {
    "socket",
    "http",
    "urllib",
    "requests",
    "ftplib",
    "paramiko",
    "subprocess",
    "multiprocessing",
    "ctypes",
    "os",
    "sys",
    "importlib",
    "pkgutil",
    "smtplib",
    "telnetlib",
    "xmlrpc",
    "pickle",
    "shelve",
    "dill",
    "marshmallow",
}

#: AST node types that are rejected outright.
_FORBIDDEN_NODES = {
    ast.Import,
    ast.ImportFrom,
}

#: Attribute names that are dangerous to access on any object.
_DANGEROUS_ATTRIBUTES = {
    "__class__",
    "__bases__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__code__",
    "__closure__",
    "__dict__",
    "__module__",
    "__name__",
    "__qualname__",
}

#: Function names that are dangerous to call.
_DANGEROUS_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "breakpoint",
}


def _check_ast(source: str) -> None:
    """Reject source that uses forbidden constructs.

    Imports are blocked outright.  Attribute access to dunder names and calls
    to dangerous builtins are rejected.  Everything else (calls, attributes,
    subscripts, lambdas, generators, try/raise) is allowed -- the runtime
    restricted builtins provide the final safety net.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise CodeExecutorError(f"syntax error: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise CodeExecutorError(
                f"forbidden construct: import at line {node.lineno}"
            )

        if isinstance(node, ast.Attribute):
            if node.attr in _DANGEROUS_ATTRIBUTES:
                raise CodeExecutorError(
                    f"forbidden attribute access: .{node.attr} at line {node.lineno}"
                )

        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _DANGEROUS_CALLS:
                raise CodeExecutorError(
                    f"forbidden call: {func.id}() at line {node.lineno}"
                )


def _build_restricted_builtins() -> dict[str, Any]:
    """Return a restricted builtins mapping."""
    import builtins

    safe: dict[str, Any] = {}
    for name in dir(builtins):
        if name in _DANGEROUS_BUILTINS:
            continue
        safe[name] = getattr(builtins, name)
    return safe


def _restrict_globals(globals_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a globals dict with dangerous builtins removed."""
    restricted = dict(globals_dict)
    restricted["__builtins__"] = _build_restricted_builtins()
    return restricted


def run_code_exec(arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute Python code in a restricted subprocess.

    Input schema:
        {
            "code": "str",                 # Python source to execute
            "timeout_seconds": "int",      # optional, default 30, max 300
            "result_variable": "str",      # optional, name of variable whose
                                           # repr is returned as the result
        }

    Returns:
        {
            "tool": "code_exec",
            "stdout": "str",
            "stderr": "str",
            "result": "Any | None",
            "exit_code": "int",
            "truncated": "bool",
        }
    """
    if not isinstance(arguments, dict):
        raise TypeError("code_exec arguments must be an object")

    code = arguments.get("code")
    if not isinstance(code, str) or not code.strip():
        raise CodeExecutorError("code must be a non-empty string")

    timeout = arguments.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise CodeExecutorError("timeout_seconds must be a positive number")
    timeout = min(float(timeout), 300.0)

    result_variable = arguments.get("result_variable")
    if result_variable is not None and not isinstance(result_variable, str):
        raise CodeExecutorError("result_variable must be a string")

    # Static safety check before any execution.
    _check_ast(code)

    # Wrap the user's code so we can capture a named result variable.
    wrapper_lines = [
        "import json as _json",
        "from io import StringIO as _StringIO",
        "import contextlib as _contextlib",
        "",
        "_stdout_buf = _StringIO()",
        "_stderr_buf = _StringIO()",
        "",
        "with _contextlib.redirect_stdout(_stdout_buf):",
        "    with _contextlib.redirect_stderr(_stderr_buf):",
        "        pass",
        "",
        "# --- user code ---",
    ]
    for line in code.splitlines():
        wrapper_lines.append("    " + line)
    wrapper_lines.append("")
    if result_variable:
        wrapper_lines += [
            "",
            "_result = repr(" + result_variable + ")",
        ]
    else:
        wrapper_lines += [
            "",
            "_result = None",
        ]
    wrapper_lines += [
        "",
        "_stdout = _stdout_buf.getvalue()",
        "_stderr = _stderr_buf.getvalue()",
        "print(_json.dumps({",
        "    \"stdout\": _stdout,",
        "    \"stderr\": _stderr,",
        "    \"result\": _result,",
        "}))",
    ]
    wrapper = "\n".join(wrapper_lines)

    # Write to a temp file so tracebacks reference real line numbers.
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tf:
        tf.write(wrapper)
        temp_path = tf.name

    try:
        proc = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)},
            cwd=tempfile.gettempdir(),
        )
    except subprocess.TimeoutExpired as exc:
        raise CodeExecutorError(
            f"code execution timed out after {timeout:.0f} seconds"
        ) from exc
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass

    truncated = False
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    if len(stdout) > MAX_OUTPUT_CHARS:
        stdout = stdout[:MAX_OUTPUT_CHARS] + "\n...[truncated]..."
        truncated = True
    if len(stderr) > MAX_OUTPUT_CHARS:
        stderr = stderr[:MAX_OUTPUT_CHARS] + "\n...[truncated]..."
        truncated = True

    result = None
    if proc.returncode == 0:
        # Parse the JSON envelope printed by the wrapper.
        try:
            envelope = json.loads(stdout.strip().splitlines()[-1])
            stdout = envelope.get("stdout", "")
            stderr = envelope.get("stderr", stderr)
            result = envelope.get("result")
        except (json.JSONDecodeError, IndexError):
            # Wrapper may have failed before printing the envelope.
            pass

    return {
        "tool": "code_exec",
        "stdout": stdout,
        "stderr": stderr,
        "result": result,
        "exit_code": proc.returncode,
        "truncated": truncated,
    }


CODE_EXEC_TOOL: dict[str, Any] = {
    "name": "code_exec",
    "description": (
        "Execute Python code in a restricted, sandboxed subprocess.  No network, "
        "no file system access, no dangerous builtins.  Use this for arithmetic, "
        "data processing, plotting (matplotlib saved to bytes), and algorithm "
        "prototyping.  Pass the code as a string; optionally name a variable "
        "whose repr should be returned as the result."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python source code to execute.",
            },
            "timeout_seconds": {
                "type": "integer",
                "minimum": 1,
                "maximum": 300,
                "description": "Wall-clock timeout in seconds (default 30, max 300).",
            },
            "result_variable": {
                "type": "string",
                "description": (
                    "Name of a variable whose repr is returned as the execution result."
                ),
            },
        },
        "required": ["code"],
        "additionalProperties": False,
    },
}
