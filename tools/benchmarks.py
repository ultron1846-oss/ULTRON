"""Check the registry of published numbers: structure, contamination, reproduction.

    python3 tools/benchmarks.py verify            # structural checks, fast enough for CI
    python3 tools/benchmarks.py list              # what is recorded, and where
    python3 tools/benchmarks.py reproduce NAME    # run it again and compare

``verify`` never runs a benchmark; ``reproduce`` runs exactly one and reports whether the
fresh value matches the recorded one.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.audit import verify_frozen_ledger  # noqa: E402
from ultron_core.registry import Registry, RegistryError, summarise_problems  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "benchmarks" / "registry.json"


def head_revision() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("verify", "list", "reproduce"))
    parser.add_argument("name", nargs="?", help="benchmark to reproduce")
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)

    try:
        registry = Registry.load(REGISTRY)
    except (OSError, RegistryError) as error:
        print(f"cannot read {REGISTRY}: {error}")
        return 1

    if args.action == "list":
        for benchmark in registry.benchmarks:
            print(f"{benchmark.name:<34}{benchmark.value:>10g} {benchmark.unit:<6} "
                  f"@ {benchmark.revision}  {benchmark.command}")
        return 0

    if args.action == "reproduce":
        if not args.name:
            print("reproduce needs a benchmark name")
            return 2
        message = registry.reproduce(args.name, repository=ROOT, timeout=args.timeout)
        print(message)
        return 0 if message.startswith(f"{args.name}: matches ") else 1

    problems = registry.verify(repository=ROOT, revision=head_revision())
    frozen_ledger = REGISTRY.parent / "ledger.frozen.json"
    if frozen_ledger.is_file():
        problems.extend(verify_frozen_ledger(frozen_ledger, REGISTRY, allow_extra=True))
    print(summarise_problems(problems))
    return 0 if not any(not problem.startswith("warn:") for problem in problems) else 1


if __name__ == "__main__":
    raise SystemExit(main())
