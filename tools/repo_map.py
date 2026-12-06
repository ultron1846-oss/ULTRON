"""Print the shape of this repository in about a thousand tokens.

An agent that has to grep and read whole files to learn where something lives spends its
context on discovery. This prints the ranked table of contents instead: modules ordered by
how much the rest of the repository depends on them, with their signatures and no bodies.

    python3 tools/repo_map.py                       # 1,000-token map
    python3 tools/repo_map.py --tokens 400          # tighter
    python3 tools/repo_map.py --focus calibrat      # promote the modules you are working on

The ranking is PageRank over the import graph, and the budget is characters/4. Both are
the cheap standard-library version of aider's repo map; the tags there are richer because
tree-sitter sees references, while an ``ast`` pass sees imports and top-level definitions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.agent_index import build_index, repo_map  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", type=int, default=1_000)
    parser.add_argument("--focus", nargs="*", default=[],
                        help="terms that promote a module in the ranking")
    parser.add_argument("--packages", nargs="*", default=["ultron_core", "tools"])
    parser.add_argument("--include-tests", action="store_true")
    args = parser.parse_args(argv)

    index = build_index(ROOT)
    text = repo_map(index, budget_tokens=args.tokens, focus=args.focus,
                    packages=args.packages, include_tests=args.include_tests)
    print(text)
    print(f"\n{len(text)} characters, about {len(text) // 4} tokens, "
          f"of {len(index)} indexed modules", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
