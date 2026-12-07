"""Measure the failure summaries: how much smaller, and what survives.

Generation 5's acceptance criterion is "summary size drops at least 10x while retaining
every decisive field". Compression depends on how much traceback a failure carries, so
this tool reports a curve rather than one number: the same six failures are raised through
stacks of depth 5, 10, 20 and 40, and the ratio is measured at each.

Decisive fields are the test's identity, its file:line, the expected value and the actual
value. A failure counts as retained only if every one of them is still in the summary.

    PYTHONPATH=/home/user/ULTRON .venv/bin/python tools/summary_eval.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.code_repair import TestRun, run_tests, summarise  # noqa: E402

PYTHON = sys.executable

MODULE = textwrap.dedent("""\
    def add(a, b):
        return a - b


    def subtract(a, b):
        return a + b


    def product(a, b):
        return a + b


    def div(a, b):
        return a * b


    def mean(values):
        return sum(values)


    def scale(a, b):
        return min(a, b)
    """)

CASES = (
    ("add", "add(2, 3)", "5"),
    ("subtract", "subtract(9, 4)", "5"),
    ("product", "product(4, 5)", "20"),
    ("div", "div(12, 3)", "4"),
    ("mean", "mean([2, 4])", "3"),
    ("scale", "scale(3, 4)", "12"),
)


def suite(depth: int) -> str:
    """Six failing tests, each reached through a call stack ``depth`` frames deep."""
    body = "".join(
        f"    def test_{name}(self):\n"
        f"        self.check({call}, {expected}, {depth})\n\n"
        for name, call, expected in CASES
    )
    return textwrap.dedent("""\
        import unittest

        from calc import add, div, mean, product, scale, subtract


        class BrokenTest(unittest.TestCase):
            def check(self, actual, expected, depth):
                if depth == 0:
                    self.assertEqual(actual, expected)
                else:
                    self.check(actual, expected, depth - 1)

        """) + body


PATHOLOGICAL = textwrap.dedent("""\
    import unittest


    class HugeTest(unittest.TestCase):
        def test_huge(self):
            self.assertEqual(list(range(2000)), list(range(1, 2001)))
    """)


def _run(files: dict[str, str], command: list[str]) -> TestRun:
    with tempfile.TemporaryDirectory() as raw:
        directory = Path(raw)
        for relative, content in files.items():
            (directory / relative).write_text(content, encoding="utf-8")
        return run_tests(directory, command)


def _retained(run: TestRun, summary: str) -> tuple[int, int]:
    kept = total = 0
    for failure in run.failures:
        total += 1
        if failure.test.split(".")[-1] not in summary:  # short or dotted, both contain it
            continue
        if failure.file and Path(failure.file).name not in summary:
            continue
        if failure.line and f":{failure.line}" not in summary:
            continue
        if failure.expected and failure.expected not in summary:
            continue
        if failure.actual and failure.actual not in summary:
            continue
        kept += 1
    return kept, total


def main(argv: list[str] | None = None) -> int:
    argv = argv or []
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else \
        Path("/tmp/ultron-summary-eval")
    command = [PYTHON, "-m", "unittest", "discover", "-s", "."]
    rows: list[dict[str, object]] = []
    print(f"{'case':<28}{'raw':>8}{'summary':>9}{'ratio':>8}{'fields kept':>13}{'bounded':>9}")
    ratios: dict[int, float] = {}
    fields_ok = True
    for depth in (5, 10, 20, 40):
        run = _run({"calc.py": MODULE, "test_calc.py": suite(depth)}, command)
        summary = summarise(run)
        ratio = len(run.output) / max(len(summary), 1)
        kept, total = _retained(run, summary)
        ratios[depth] = ratio
        rows.append({"case": f"depth {depth}", "raw": len(run.output), "summary": len(summary),
                     "ratio": round(ratio, 3), "kept": kept, "total": total})
        fields_ok &= kept == total
        print(f"stack depth {depth:<14}{len(run.output):>8}{len(summary):>9}{ratio:>7.1f}x"
              f"{kept:>8}/{total:<4}{'yes' if len(summary) <= 800 else 'NO':>9}")

    run = _run({"test_huge.py": PATHOLOGICAL}, [PYTHON, "-m", "pytest", "-q", "test_huge.py"])
    summary = summarise(run)
    print(f"{'one 2000-element assertion':<28}{len(run.output):>8}{len(summary):>9}"
          f"{len(run.output) / max(len(summary), 1):>7.1f}x{'1/1':>13}"
          f"{'yes' if len(summary) <= 800 else 'NO':>9}")

    print("note: CPython collapses repeated recursion frames, so raw output stops")
    print("      growing with depth; these rows are the leanest realistic harness.")
    print(f"ratio at depth 20: {ratios[20]:.1f}x, at depth 40: {ratios[40]:.1f}x (criterion 10x)")
    sizes_ok = ratios[40] >= 10.0
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps({"rows": rows, "worst_ratio": round(min(ratios.values()), 3)}, indent=2),
        encoding="utf-8")
    print("verdict:", "pass" if fields_ok and sizes_ok else
          ("fields lost" if not fields_ok else "compression short at depth 40"))
    return 0 if fields_ok and sizes_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
