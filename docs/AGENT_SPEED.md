# Making the agent loop faster, measured

A coding session on this repository is dominated by two costs: asking the test suite whether
a change is good, and finding out which file the change belongs in. The first is 3,530 tests
in about three minutes; the second is grep and whole-file reads. Both are avoidable with
information the repository already contains - its imports and its definitions - and neither
needs a new dependency.

Two tools came out of that, both standard library:

| Tool | Job | Measured |
|---|---|---|
| `tools/test_select.py` | Run the tests a change can reach, or the whole suite with the reason | 10 modules in **7.2 s** against 3,555 tests in **180 s** for a change to `ultron_core/sft.py` (25×) |
| `tools/repo_map.py` | Print the repository's shape in a token budget | **962 tokens** covering the highest-ranked modules, from 408 indexed modules |

## Where the ideas come from

Reverse-graph test selection is what `vitest-affected` does for Vitest and what `ast-graph`
does for a set of agents: build a dependency graph, seed it from the changed files, walk it,
and run the tests that can observe the change. Aider's repo map is the other half: rank
files over a dependency graph, then render the most important signatures inside a token
budget. This repository's version uses `ast` instead of tree-sitter, and the import graph
instead of a full reference graph, because Python imports are already an honest dependency
statement and the index has to stay dependency-free.

## The claim that matters

Speed is worthless if the selection misses the test that would have failed. So the selector
is measured by planting bugs, not by timing:

| Planted bug | Selected | Result |
|---|---|---|
| confidence 1.0 falls out of the last reliability bin (`ultron_core/calibration.py`) | 1 module | **caught** in 0.1 s |
| `exact_match` inverted (`ultron_core/sft.py`) | 10 modules | **caught** in 7.2 s |
| a public name missing from `__all__` (`ultron_core/agent_index.py`) | 2 modules | **caught** in 2.0 s |

Three out of three is a demonstration that the graph is wired the way it claims, not a proof.
The proof is the fallback rule below: when the graph cannot speak for a change, the selector
says so and runs everything.

**The third row is the interesting one, because the selector failed it first.** The export
test discovers modules with `pkgutil.iter_modules`, so it imports nothing statically and no
import edge reaches it - the first run of the full gate went red on a test the selector had
not chosen. The rule now marks a test global when its source walks the tree (`pkgutil`,
`iter_modules`, `walk_packages`, `rglob(`, `glob.glob`, `os.walk`) and always includes those.
That is a heuristic about source text, and it is why the pre-commit gate still runs
everything rather than trusting the selection.

There is a second lesson in the same episode: the function this rule added,
`scans_repository`, was public and missing from `__all__`, and the export test caught it -
which is the test that had just been taught to run.

## When it refuses to select

Under-selection is the failure mode that turns a red gate green, so the selector widens to
the whole suite whenever it cannot reason about the change:

* **Any non-Python file** - a document, a dataset, a workflow - because imports say nothing
  about it. `docs/GENERATIONS.md` selects the full suite.
* **A file outside the indexed packages**, or a new module the index has not seen.
* **A selection above `--max-ratio`** (default 50%): when the selection is most of the suite,
  the saved time does not pay for the risk, so it runs all of it and says why.

`--full-on-doubt` runs everything regardless. The pre-commit gate is unchanged and always
runs the full suite; this is for the twenty edits in between.

## The map

`tools/repo_map.py` ranks modules by PageRank over the import graph - a module many others
import is worth naming - and prints signatures only, skipping private definitions because
the public surface is what an agent needs first. `--focus calibration` promotes the modules a
session is actually working on, which is the cheap version of aider's personalised ranking.

At the default budget the map is about a thousand tokens against roughly a hundred thousand
tokens of source: it is a table of contents, not a substitute for reading the file.

## Honest limits

* The graph is imports, not calls. A test that reaches a module through `getattr`, a plugin
  registry or a subprocess is invisible to it - which is why the fallbacks exist and why the
  gate at commit time is still full.
* The index rebuilds in about 1.9 s per invocation. Caching it by mtime would remove that,
  and it is not done because a stale cache is the same failure as a missed test.
* PageRank over imports ranks a utility module above the module under active development;
  that is the right prior for discovery and the wrong one for editing, which is what
  `--focus` corrects.
