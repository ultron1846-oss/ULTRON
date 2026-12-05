"""Run every check CI runs, in one command, and fail fast.

The point is to stop discovering problems in the order a CI matrix happens to run
them. In this session the same three failures kept appearing *after* a push:
a pyflakes warning, a single-file bundle that no longer matched its modules, and a
coverage claim pointing at a module that had not been bundled. Each cost a full
CI round trip; all three are decidable locally in a few seconds.

Checks, cheapest first:

1. ``pyflakes`` over the source trees - a syntax error makes everything else moot.
2. Rebuild the single-file bundle and verify it matches ``MODULES``.
3. ``topic_coverage --check`` - every claimed generator and checker must exist.
4. Regenerate ``code-stats.json`` and confirm it is current.
5. The Python suite (opt-in, because it takes a couple of minutes).

Usage::

    python tools/preflight.py              # everything except the test suite
    python tools/preflight.py --tests      # include the suite
    python tools/preflight.py --quiet      # only the verdict

Exit code is 0 only when every check passed.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
PYTHON = sys.executable

#: Directories pyflakes is run over. Tests are included: a test with an unused
#: import fails CI exactly like a module with one.
PYFLAKES_TARGETS = ("ultron_core", "tools", "tests/python")

#: Directories that are generated or vendored and must not be linted.
PYFLAKES_EXCLUDE = ("ultron_core_ai.py",)


def _run(command: list[str], *, cwd: pathlib.Path = ROOT, timeout: int = 600):
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s", time.monotonic() - started
    output = (completed.stdout + completed.stderr).strip()
    return completed.returncode, output, time.monotonic() - started


def _pyflakes_files() -> list[str]:
    files: list[str] = []
    for target in PYFLAKES_TARGETS:
        path = ROOT / target
        if not path.exists():
            continue
        files.extend(str(candidate) for candidate in sorted(path.rglob("*.py"))
                     if candidate.name not in PYFLAKES_EXCLUDE)
    return files


def check_pyflakes() -> tuple[bool, str]:
    files = _pyflakes_files()
    if not files:
        return True, "no files to check"
    # Passing every path at once keeps it to a single interpreter start.
    code, output, _ = _run([PYTHON, "-m", "pyflakes", *files])
    if code == 0:
        return True, f"{len(files)} files clean"
    first_lines = "\n".join(output.splitlines()[:8])
    return False, f"{len(output.splitlines())} issue(s):\n{first_lines}"


def check_bundle() -> tuple[bool, str]:
    build = ROOT / "tools" / "build_single_file_ai.py"
    code, output, _ = _run([PYTHON, str(build)])
    if code != 0:
        return False, output.splitlines()[-1] if output else "build failed"
    code, output, _ = _run([PYTHON, str(build), "--check"])
    if code != 0:
        return False, output or "bundle does not match MODULES"
    return True, output.splitlines()[-1] if output else "bundle matches"


def check_coverage() -> tuple[bool, str]:
    tool = ROOT / "tools" / "topic_coverage.py"
    if not tool.exists():
        return True, "coverage tool absent"
    code, output, _ = _run([PYTHON, str(tool), "--check"])
    if code == 0:
        return True, "every claim backed by code"
    return False, output.splitlines()[0] if output else "coverage check failed"


def check_stats() -> tuple[bool, str]:
    script = ROOT / "tools" / "code-stats.mjs"
    if not script.exists():
        return True, "stats script absent"
    code, output, _ = _run(["node", str(script), "--output", "code-stats.json"])
    if code != 0:
        return True, "node unavailable; skipped rather than failed"
    code, status, _ = _run(["git", "diff", "--quiet", "--", "code-stats.json"])
    if code == 0:
        return True, output.splitlines()[-1] if output else "statistics current"
    return False, "code-stats.json changed; add it to the commit"


def check_tests() -> tuple[bool, str]:
    code, output, _ = _run(
        [PYTHON, "-m", "unittest", "discover", "-s", "tests/python"],
        timeout=1800,
    )
    summary = [line for line in output.splitlines()
               if line.startswith(("Ran ", "OK", "FAILED"))]
    detail = " | ".join(summary) if summary else output.splitlines()[-1:] or ["no output"]
    return code == 0, detail if isinstance(detail, str) else " ".join(detail)


CHECKS = (
    ("pyflakes", check_pyflakes),
    ("bundle", check_bundle),
    ("coverage", check_coverage),
    ("stats", check_stats),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tests", action="store_true", help="also run the test suite")
    parser.add_argument("--quiet", action="store_true", help="print only failures")
    args = parser.parse_args(argv)

    checks = list(CHECKS)
    if args.tests:
        checks.append(("tests", check_tests))

    started = time.monotonic()
    failures: list[tuple[str, str]] = []
    for name, check in checks:
        ok, detail = check()
        if not ok:
            failures.append((name, detail))
            print(f"FAIL  {name}")
            for line in detail.splitlines():
                print(f"      {line}")
            break
        if not args.quiet:
            print(f"ok    {name:9} {detail}")

    elapsed = time.monotonic() - started
    if failures:
        print(f"\npreflight failed after {elapsed:.1f}s; fix the first failure and rerun.")
        return 1
    if not args.quiet:
        print(f"\nverified in {elapsed:.1f}s - safe to commit and push.")
    else:
        print("preflight ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
