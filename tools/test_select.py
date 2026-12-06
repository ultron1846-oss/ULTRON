"""Run the tests a change can break, and refuse to guess when it cannot tell.

An iteration that runs all 3,500 tests takes about three minutes; an iteration that runs the
tests its change reaches takes seconds. The gate before a commit still runs everything - this
is for the twenty edits in between, which is where an agent session spends its time.

    python3 tools/test_select.py                      # what would run, from git
    python3 tools/test_select.py --run                # run it
    python3 tools/test_select.py --changed ultron_core/sft.py --run
    python3 tools/test_select.py --run --full-on-doubt   # fall back when selection is broad

Selection is only as good as the import graph, so anything the graph cannot speak for - a
data file, a brand-new module, a file outside the indexed packages - runs the whole suite
with the reason printed. `--max-ratio` adds a second guard: when the selection is most of the
suite anyway, the saved seconds do not pay for the risk of missing one, so run it all.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.agent_index import AgentIndex, Selection, affected_tests, build_index  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def changed_files(root: Path, base: str) -> list[str]:
    """Every path this branch touched: committed, uncommitted, and untracked."""
    outputs: list[str] = []
    for command in (["git", "diff", "--name-only", base],
                    ["git", "diff", "--name-only", "--cached", base],
                    ["git", "ls-files", "--others", "--exclude-standard"]):
        result = subprocess.run(command, cwd=root, capture_output=True, text=True)
        if result.returncode == 0:
            outputs.extend(line for line in result.stdout.splitlines() if line.strip())
    return sorted(set(outputs))


def suite_modules(index: AgentIndex) -> list[str]:
    return sorted(name for name in index.modules if index.modules[name].is_test)


def decide(index: AgentIndex, changed: list[str], max_ratio: float,
           full_on_doubt: bool) -> Selection:
    """The selection, widened to the whole suite when it is most of it, or when told to."""
    selection = affected_tests(index, changed)
    if selection.full_suite:
        return Selection(suite_modules(index), True, selection.explanation)
    total = len(suite_modules(index))
    ratio = len(selection.tests) / total if total else 1.0
    if ratio > max_ratio:
        return Selection(suite_modules(index), True,
                         f"{len(selection.tests)} of {total} test modules ({ratio:.0%}) reach "
                         f"the change, above the {max_ratio:.0%} ratio: the saving does not "
                         "pay for the risk")
    return selection


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--changed", nargs="*", default=None,
                        help="paths to treat as changed (default: ask git)")
    parser.add_argument("--base", default="origin/main", help="git ref to diff against")
    parser.add_argument("--run", action="store_true", help="run the selection, not just list it")
    parser.add_argument("--max-ratio", type=float, default=0.5,
                        help="run everything when the selection is above this fraction")
    parser.add_argument("--full-on-doubt", action="store_true",
                        help="run everything, ignoring selection (the gate's behaviour)")
    parser.add_argument("--roots", nargs="*", default=["ultron_core", "tools", "tests"])
    args = parser.parse_args(argv)

    started = time.monotonic()
    index = build_index(ROOT, packages=tuple(args.roots))
    changed = args.changed if args.changed is not None else changed_files(ROOT, args.base)
    if args.full_on_doubt:
        selection = Selection(suite_modules(index), True, "--full-on-doubt")
    elif not changed:
        print("no changed files against "
              f"{args.base}; nothing to select. Pass --changed or --full-on-doubt.")
        return 2
    else:
        selection = decide(index, changed, args.max_ratio, args.full_on_doubt)
    indexed = time.monotonic() - started

    print(f"{len(changed)} changed file(s), {len(index)} modules indexed in {indexed:.2f}s")
    print(f"{'whole suite' if selection.full_suite else 'selection'}: {selection.explanation}")
    for name in selection.tests:
        print(f"  {name.replace('.', '/')}.py")
    if not selection.tests:
        print("  (nothing imports the change; an empty selection is a claim, not a pass)")
        return 0
    if not args.run:
        print(f"\nwould run {len(selection.tests)} module(s); --run to execute")
        return 0

    command = [sys.executable, "-m", "unittest", *selection.tests]
    run_started = time.monotonic()
    code = subprocess.run(command, cwd=ROOT).returncode
    print(f"\nran {len(selection.tests)} module(s) in {time.monotonic() - run_started:.1f}s "
          f"({'ok' if code == 0 else 'failed'})")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
