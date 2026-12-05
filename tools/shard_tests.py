"""Split the Python suite into deterministic, size-balanced shards.

The suite is 3,224 tests that take about three minutes on two cores. That is fine to
run once and painful to run forty times a day, so CI runs it in parallel. Parallelism
needs a split, and a split has three requirements that are easy to get wrong:

* **Complete** - every test file must appear in exactly one shard. A file that appears
  in none silently stops being tested, which is the worst outcome available.
* **Deterministic** - the same shard count must always produce the same split, or a red
  run cannot be reproduced from the job name.
* **Balanced** - round-robin over alphabetically sorted names puts four slow files in
  one shard and the run takes as long as before. Sizes stand in for runtimes: files are
  sorted largest first and each goes to the currently lightest shard (the standard
  longest-processing-time heuristic).

Sharding by *file* means shards share no state at all: unittest runs each module in its
own loader, and every module here is independent.

    python tools/shard_tests.py --shards 2 --shard 0 --run
    python tools/shard_tests.py --shards 2 --list
"""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

__all__ = [
    "ShardError",
    "TEST_DIRECTORY",
    "discover",
    "plan",
    "module_name",
    "run",
]

ROOT = Path(__file__).resolve().parent.parent
TEST_DIRECTORY = ROOT / "tests" / "python"


class ShardError(ValueError):
    """A shard request that cannot be honoured."""


def discover(directory: Path = TEST_DIRECTORY) -> list[Path]:
    """Every ``test_*.py`` module in the suite, sorted by name."""
    if not directory.is_dir():
        raise ShardError(f"no test directory at {directory}")
    files = sorted(path for path in directory.glob("test_*.py") if path.is_file())
    if not files:
        raise ShardError(f"no test files under {directory}")
    return files


def plan(files: list[Path], shards: int) -> list[list[Path]]:
    """Assign files to shards, largest first, always to the lightest shard."""
    if shards < 1:
        raise ShardError("shards must be at least 1")
    if not files:
        raise ShardError("no files to shard")
    if shards > len(files):
        raise ShardError(f"{shards} shards for {len(files)} files would leave shards empty")
    heavy = sorted(files, key=lambda path: (-path.stat().st_size, path.name))
    buckets: list[list[Path]] = [[] for _ in range(shards)]
    loads = [0] * shards
    for path in heavy:
        lightest = min(range(shards), key=lambda index: (loads[index], index))
        buckets[lightest].append(path)
        loads[lightest] += path.stat().st_size
    return [sorted(bucket, key=lambda path: path.name) for bucket in buckets]


def module_name(path: Path, directory: Path = TEST_DIRECTORY) -> str:
    """The bare module name unittest's discover would use, e.g. ``test_lm``.

    Bare, not dotted, and deliberately so: several test modules import a sibling
    directly (``from test_dataset_split_manifest import fixture``), which only resolves
    when the suite directory is on ``sys.path`` - exactly the situation ``unittest
    discover`` creates. Importing them as ``tests.python.test_x`` instead gives a module
    whose sibling imports fail.
    """
    if path.suffix != ".py":
        raise ShardError(f"{path} is not a Python module")
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError as error:
        raise ShardError(f"{path} is outside {directory}") from error
    return path.stem


def run(files: list[Path], *, verbosity: int = 2, stream=None,
        directory: Path = TEST_DIRECTORY) -> int:
    """Execute one shard and return unittest's exit code."""
    if not files:
        raise ShardError("refusing to run an empty shard: it would pass without testing")
    # Same import environment as ``unittest discover -s tests/python``: the suite
    # directory first, so sibling imports inside test modules resolve.
    suite_directory = str(directory.resolve())
    for entry in (suite_directory, str(ROOT)):
        while entry in sys.path:
            sys.path.remove(entry)
    sys.path.insert(0, suite_directory)
    sys.path.insert(1, str(ROOT))
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for path in files:
        suite.addTests(loader.loadTestsFromName(module_name(path, directory)))
    runner = unittest.TextTestRunner(verbosity=verbosity, stream=stream)
    return 0 if runner.run(suite).wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--directory", default=str(TEST_DIRECTORY))
    parser.add_argument("--list", action="store_true", help="print this shard's files")
    parser.add_argument("--run", action="store_true", help="execute this shard")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)

    directory = Path(args.directory)
    try:
        buckets = plan(discover(directory), args.shards)
    except ShardError as error:
        print(f"shard_tests: {error}", file=sys.stderr)
        return 2
    if not 0 <= args.shard < args.shards:
        print(f"shard_tests: --shard must be in [0, {args.shards - 1}]", file=sys.stderr)
        return 2
    chosen = buckets[args.shard]
    if args.list or not args.run:
        for path in chosen:
            print(path.name)
        return 0
    print(f"shard {args.shard}/{args.shards}: {len(chosen)} files", file=sys.stderr)
    return run(chosen, verbosity=1 if args.quiet else 2, directory=directory)


if __name__ == "__main__":
    raise SystemExit(main())
