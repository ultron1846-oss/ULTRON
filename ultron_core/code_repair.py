"""A test-gated repair scaffold: propose a patch, run the tests, accept or reject.

Coding agents converge on the same substrate: execution is the verifier, and the loop is
generate → run → read failure → repair. Three properties make that substrate trustworthy,
and each is easy to get wrong:

* **The gate is mechanical.** A patch is accepted only because a command exited zero, never
  because the proposal claims it works.
* **Tests are out of bounds.** A patch that edits, deletes or weakens a test is rejected on
  sight - the commonest way a repair loop cheats.
* **Held-out cases decide.** Passing the visible tests is necessary, not sufficient, so a
  separate set the proposer never saw is run before anything is accepted.

The failure text is also summarised rather than dumped. Real test output is thousands of
lines of framework traceback around one decisive assertion; a proposer that has to read all
of it learns less than one handed the assertion, the expected value, the actual value and
the file:line.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

__all__ = [
    "GateResult",
    "Patch",
    "RepairError",
    "TestFailure",
    "TestRun",
    "apply_patch",
    "restore",
    "parse_failures",
    "run_tests",
    "summarise",
    "test_gate",
]


class RepairError(ValueError):
    """A patch or a command that cannot be carried out."""


@dataclass(frozen=True)
class TestFailure:
    """One failing test, reduced to what a reader needs to act."""

    test: str
    message: str
    file: str | None = None
    line: int | None = None
    expected: str | None = None
    actual: str | None = None
    kind: str = "failure"  # "failure" for a wrong value, "error" for a raised exception

    def key(self) -> str:
        """Identity for comparing runs: the test that failed, not the whole traceback."""
        return self.test


@dataclass(frozen=True)
class TestRun:
    """The outcome of one test command."""

    command: tuple[str, ...]
    returncode: int
    output: str
    seconds: float
    failures: tuple[TestFailure, ...] = ()
    passed: int = 0
    failed: int = 0
    directory: str | None = None  # so a summary can show paths relative to the tree

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def failing_tests(self) -> set[str]:
        return {failure.key() for failure in self.failures}


@dataclass(frozen=True)
class Patch:
    """A proposed change: whole-file contents, so applying it is deterministic."""

    files: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.files:
            raise RepairError("a patch must change at least one file")
        for name, content in self.files.items():
            if not isinstance(name, str) or not name.strip():
                raise RepairError("patch file names must be non-empty strings")
            if not isinstance(content, str):
                raise RepairError(f"content for {name!r} must be text")
        object.__setattr__(self, "files", MappingProxyType(dict(self.files)))

    def paths(self) -> tuple[str, ...]:
        return tuple(sorted(self.files))


@dataclass
class GateResult:
    """Whether a patch was accepted, why, and the run that decided it."""

    accepted: bool
    reason: str
    run: TestRun | None = None
    held_out: TestRun | None = None
    tampered: tuple[str, ...] = ()
    restored: bool = True
    notes: list[str] = field(default_factory=list)


_PYTEST_FAILED = re.compile(r"^(?:FAILED|ERROR)\s+(\S+?)(?:\s+-\s+(.*))?$", re.MULTILINE)
_PYTEST_ASSERT = re.compile(r"assert\s+(.+?)\s*(==|!=)\s*(.+)")
_UNITTEST_FAILED = re.compile(r"^(?:FAIL|ERROR):\s+(\S+)\s+\(([^)]+)\)", re.MULTILINE)
_LOCATION = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')
_ASSERTION = re.compile(r"(-?\d[\d./]*)\s*(!=|==)\s*(-?\d[\d./]*)")


def parse_failures(output: str) -> list[TestFailure]:
    """Pull failing tests out of unittest or pytest output, keeping decisive detail."""
    if not isinstance(output, str):
        raise RepairError("output must be a string")
    failures: list[TestFailure] = []

    headers = list(_UNITTEST_FAILED.finditer(output))
    for index, match in enumerate(headers):
        test, qualified = match.group(1), match.group(2)
        kind = "error" if match.group(0).startswith("ERROR") else "failure"
        # Bound the search to this failure's own block, otherwise a failure with no
        # traceback of its own picks up the file:line of the next one.
        end = headers[index + 1].start() if index + 1 < len(headers) else len(output)
        block = output[match.end():end]
        location = _LOCATION.search(block)
        message = _message_after(block, 0)
        expected, actual = _expected_actual(message)
        failures.append(TestFailure(
            test=f"{qualified}.{test}" if not qualified.endswith(test) else qualified,
            message=message, file=location.group(1) if location else None,
            line=int(location.group(2)) if location else None,
            expected=expected, actual=actual, kind=kind))

    if not failures:
        for match in _PYTEST_FAILED.finditer(output):
            test = match.group(1)
            kind = "error" if match.group(0).startswith("ERROR") else "failure"
            detail = (match.group(2) or "").strip()
            assertion = _PYTEST_ASSERT.search(detail)
            expected = actual = None
            if assertion:
                # pytest renders "assert actual == expected" for both operators.
                left, _operator, right = assertion.groups()
                actual, expected = left.strip(), right.strip()
            failures.append(TestFailure(test=test, message=detail or "failed",
                                        expected=expected, actual=actual, kind=kind))
    return failures


def _message_after(output: str, start: int) -> str:
    """The first exception line after a failure header, not the whole traceback."""
    tail = output[start:]
    for line in tail.splitlines():
        stripped = line.strip()
        if stripped.startswith(("AssertionError", "ValueError", "TypeError", "KeyError",
                                "AttributeError", "NameError", "IndexError")):
            return stripped
    return "failed"


def _expected_actual(message: str) -> tuple[str | None, str | None]:
    """Read ``actual != expected`` as unittest writes it; pytest writes ``==``."""
    match = _ASSERTION.search(message)
    if not match:
        return None, None
    left, _operator, right = match.groups()
    # Both formats put the observed value first: unittest writes "actual != expected",
    # pytest writes "assert actual == expected".
    return right, left


def _counts(output: str, returncode: int) -> tuple[int, int]:
    ran = re.search(r"^Ran (\d+) tests?", output, re.MULTILINE)
    if ran:
        total = int(ran.group(1))
        failures = re.search(r"failures=(\d+)", output)
        errors = re.search(r"errors=(\d+)", output)
        bad = (int(failures.group(1)) if failures else 0) + (int(errors.group(1)) if errors else 0)
        return total - bad, bad
    passed = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    good = int(passed.group(1)) if passed else 0
    bad = int(failed.group(1)) if failed else (0 if returncode == 0 else 1)
    return good, bad


def run_tests(directory: Path, command: Sequence[str], *, timeout: float = 120.0) -> TestRun:
    """Run a test command in a directory and parse what it said."""
    if not command:
        raise RepairError("a test command is required")
    if timeout <= 0:
        raise RepairError("timeout must be positive")
    started = time.monotonic()
    # Bytecode caching is keyed on mtime and size. A patch that keeps a file's size -
    # "a - b" to "a + b" - can therefore be invisible to the interpreter, and the gate
    # would test the code it just replaced. Never write bytecode from a graded run.
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        completed = subprocess.run(list(command), cwd=Path(directory), capture_output=True,
                                   text=True, timeout=timeout, env=environment)
    except subprocess.TimeoutExpired:
        return TestRun(tuple(command), 124, f"timed out after {timeout}s",
                       time.monotonic() - started)
    output = (completed.stdout + completed.stderr).strip()
    passed, failed = _counts(output, completed.returncode)
    return TestRun(tuple(command), completed.returncode, output,
                   time.monotonic() - started,
                   tuple(parse_failures(output)), passed, failed, str(Path(directory)))


def summarise(run: TestRun, *, limit: int = 6, budget: int = 800,
              width: int = 120) -> str:
    """A compact report: failing tests and their decisive fields, size-bounded.

    A traceback is thousands of lines wrapped around one assertion. The decisive fields
    are the test's identity, where it lives, what it expected, what it got and the one
    line saying why. Everything else is dropped, each field is clipped, and the whole
    report stops at ``budget`` characters so one pathological failure (a 10,000-element
    list in a message) cannot make the summary as large as the output it replaces.
    """
    if limit < 1:
        raise RepairError("limit must be at least 1")
    if budget < 80:
        raise RepairError("budget must be at least 80 characters")
    if width < 20:
        raise RepairError("width must be at least 20 characters")
    if run.ok:
        return f"PASS: {run.passed} tests in {run.seconds:.2f}s"

    header = f"FAIL: {run.failed} failing, {run.passed} passing in {run.seconds:.2f}s"
    lines = [header]
    used = len(header)
    shown = 0
    # Room for the "and N more" line is reserved up front; the budget is a hard ceiling,
    # so the note that some failures were dropped cannot itself break it.
    reserve = 24 if len(run.failures) > limit else 0
    for failure in run.failures[:limit]:
        entry = _render_failure(failure, run.directory, width)
        if used + len(entry) + reserve > budget:
            break
        lines.append(entry)
        used += len(entry) + 1
        shown += 1
    if shown == 0 and run.failures:
        # The budget cannot fit even one entry: say what was lost rather than nothing.
        lines.append(_clip(_render_failure(run.failures[0], run.directory, width), budget // 2))
        shown = 1
    if not run.failures and run.output:
        lines.append(_clip("- " + run.output.strip().splitlines()[0], width))
    remaining = len(run.failures) - shown
    if remaining > 0:
        lines.append(f"- ... and {remaining} more")
    return "\n".join(lines)


def _render_failure(failure: TestFailure, directory: str | None, width: int) -> str:
    """One failure on one line, plus the values only when the message lacks them."""
    where = ""
    if failure.file:
        path = failure.file
        if directory:
            try:
                relative = os.path.relpath(path, directory)
            except ValueError:  # different drives on Windows
                relative = path
            if not relative.startswith(".."):
                path = relative
        where = f" ({path}:{failure.line})" if failure.line else f" ({path})"
    marker = "ERROR" if failure.kind == "error" else "-"
    message = _clip(failure.message, width)
    line = f"{marker} {_short_name(failure)}{where}: {message}"
    if (failure.expected is not None and failure.actual is not None
            and not (failure.expected in message and failure.actual in message)):
        line += f" [expected {failure.expected}, got {failure.actual}]"
    return line


def _short_name(failure: TestFailure) -> str:
    """``test_calc.BrokenTest.test_add`` becomes ``BrokenTest.test_add`` beside its file."""
    name = failure.test
    if failure.file and "::" not in name:
        stem = Path(failure.file).stem
        if name.startswith(stem + "."):
            return name[len(stem) + 1:]
    return name


def _clip(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width - 3] + "..."


def _looks_like_a_test(path: str) -> bool:
    name = Path(path).name
    return (name.startswith("test_") or name.endswith("_test.py")
            or "/tests/" in f"/{path}" or name == "conftest.py")


def apply_patch(directory: Path, patch: Patch) -> dict[str, str | None]:
    """Write the patch and return the original contents, so it can be undone.

    An entry of ``None`` means the file did not exist before, so undoing the patch must
    delete it. Every path is checked before anything is written, and a write that fails
    half-way is undone, so the tree is never left holding a partial patch.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise RepairError(f"{directory} is not a directory")
    root = directory.resolve()
    targets: dict[str, Path] = {}
    for relative in patch.files:
        try:
            target = (directory / relative).resolve()
        except OSError as error:
            # A path whose parent is a regular file cannot be resolved at all.
            raise RepairError(f"patch path {relative!r} is not usable: {error}") from error
        if root not in target.parents and target != root:
            raise RepairError(f"patch path {relative!r} escapes the working directory")
        targets[relative] = target

    _clear_bytecode(directory)
    originals: dict[str, str | None] = {}
    touched: dict[str, str | None] = {}
    try:
        for relative, content in patch.files.items():
            target = targets[relative]
            original = target.read_text(encoding="utf-8") if target.is_file() else None
            touched[relative] = original
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            originals[relative] = original
    except OSError as error:
        # Undo whatever was written, including a half-written file.
        restore(directory, touched)
        raise RepairError(f"patch could not be applied: {error}") from error
    _clear_bytecode(directory)
    return originals


def _clear_bytecode(directory: Path) -> None:
    """Drop cached bytecode so a patched module is re-read, not served from cache."""
    for cache in Path(directory).rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def restore(directory: Path, originals: Mapping[str, str | None]) -> None:
    """Undo a patch; ``None`` means the file did not exist, so delete it.

    Restoration is attempted for every file even if one of them fails, and any failure is
    raised as a ``RepairError``: a tree that could not be put back must not look repaired.
    """
    root = Path(directory)
    problems: list[str] = []
    for relative, content in originals.items():
        target = root / relative
        try:
            if content is None:
                target.unlink(missing_ok=True)
            else:
                target.write_text(content, encoding="utf-8")
        except OSError as error:
            problems.append(f"{relative}: {error}")
    _clear_bytecode(root)
    if problems:
        raise RepairError("could not restore: " + "; ".join(problems))


def test_gate(
    directory: Path,
    patch: Patch,
    *,
    command: Sequence[str],
    held_out: Sequence[str] | None = None,
    baseline: TestRun | None = None,
    timeout: float = 120.0,
) -> GateResult:
    """Accept a patch only if the tests say so, and put the tree back either way."""
    tampered = tuple(path for path in patch.paths() if _looks_like_a_test(path))
    if tampered:
        return GateResult(False, f"patch modifies test files: {', '.join(tampered)}",
                          tampered=tampered)

    directory = Path(directory)
    originals = apply_patch(directory, patch)
    result: GateResult
    try:
        result = _decide(directory, command, held_out, baseline, timeout)
    finally:
        try:
            restore(directory, originals)
            restored = True
        except (OSError, RepairError):
            # The tree could not be put back. That is a failure of the scaffold, so it
            # must be reported as one rather than hidden behind a good test result.
            restored = False
    result.restored = restored
    return result


def _decide(
    directory: Path,
    command: Sequence[str],
    held_out: Sequence[str] | None,
    baseline: TestRun | None,
    timeout: float,
) -> GateResult:
    """The gating rules, separated so restoration is guaranteed around all of them."""
    run = run_tests(directory, command, timeout=timeout)
    if baseline is not None:
        # With a baseline, failures that were already there are tolerated: a repository
        # with known red tests must still be repairable. Only *new* failures reject.
        regressions = run.failing_tests() - baseline.failing_tests()
        if regressions:
            return GateResult(False, "new failures: " + ", ".join(sorted(regressions)),
                              run=run, notes=sorted(regressions))
    elif not run.ok:
        return GateResult(False, f"tests fail after the patch: {summarise(run, limit=2)}",
                          run=run)
    if held_out:
        extra = run_tests(directory, held_out, timeout=timeout)
        if not extra.ok:
            return GateResult(False, "held-out tests fail: " + summarise(extra, limit=2),
                              run=run, held_out=extra)
        return GateResult(True, "visible and held-out tests pass", run=run, held_out=extra)
    return GateResult(True, "visible tests pass", run=run)
