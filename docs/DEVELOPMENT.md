# The fast loop: checking before pushing

CI takes about seven minutes. Four kinds of failure kept being discovered *there*
rather than locally: a pyflakes warning, a single-file bundle that no longer
matched `MODULES`, a coverage claim pointing at a module that had not been
bundled, and stale `code-stats.json`. All four are decidable in seconds.

## One command

```bash
python tools/preflight.py             # pyflakes → bundle → coverage → engine → stats (~8s)
python tools/preflight.py --tests     # ... and the full suite                      (~190s)
python tools/preflight.py --failfast  # ... stopping at the first failing test
```

Checks run cheapest first and stop at the first failure, because a syntax error
makes everything after it noise. Exit code is non-zero if anything failed.

What each check protects:

| check | protects against |
|---|---|
| `pyflakes` | unused imports and undefined names, which are CI gates here |
| `bundle` | regenerating `ultron_core_ai.py` and proving it matches `MODULES` |
| `coverage` | a curriculum topic claiming a generator or checker that does not exist |
| `engine` | editing `src/math-engine.ts` without rebuilding the committed `math-engine.js`, so the site serves stale JavaScript |
| `stats` | forgetting to regenerate `code-stats.json` after adding files |

The `engine` check rebuilds with `tsc` and diffs the result. It is skipped, not failed,
when TypeScript is not installed (`npm ci` sets it up; CI does this too).

## Running half the suite while iterating

The suite is ~3,279 tests and about three minutes serially. Two shards, run at the same
time on this two-core machine, finish in **103 s instead of 176 s**:

```bash
python tools/shard_tests.py --shards 2 --shard 0 --run &
python tools/shard_tests.py --shards 2 --shard 1 --run &
wait
```

Shards are deterministic and balanced by file size (largest first onto the lightest
shard), and they cover every test file exactly once - `--list` prints the split.
CI still runs the suite as a single job: renaming that job to add a matrix would change
the name of a status check, and this repository's branch protection is not readable from
the API this agent has, so the change could not be verified before landing.

## Where the model and training settings live

`config/runtime.json` describes the model shape and the training run, and
`ultron_core/config_schema.py` validates it: unknown keys, out-of-range values and
impossible shapes (heads that do not divide the width) are refused with the field named.
`tools/train_ultron.py` reads the file for its defaults and still accepts every flag, so
the file is the description and a flag is the experiment. One test
(`tests/python/test_config_schema.py::ShippedConfigTest`) fails if the committed JSON
drifts from the dataclass defaults, so the file cannot quietly rot.

## Rebasing over a squash merge

Squash merges rewrite the branch commit, so every push after one conflicts. The
recovery is always the same eight steps, and doing it by hand is how the order
gets scrambled:

```bash
python tools/resync_pr.py --dry-run    # print the plan, touch nothing
python tools/resync_pr.py              # do it
```

It tags the current commit as `resync-backup/<sha>` before touching anything,
refuses to run on `main`, refuses a dirty tree unless told otherwise, verifies the
patch applied cleanly, regenerates the bundle and statistics, and runs the full
preflight *before* the force-push. If any step fails you keep the backup tag.

## Adding a science topic

The mathematics libraries under `tools/math_generators/` follow a convention:
`TOPIC`, `build_*_fields(seed)`, `verify_*`. The science ones under
`tools/science_generators/` follow the same shape with a stricter rule — the
verifier must use a *different* route than the generator:

- stoichiometry: generation takes `min(moles / coefficient)`; verification tests
  the limiting condition by inequality against every reactant;
- mechanics: generation evaluates `s = ut + at²/2`; verification checks
  `s = (u+v)t/2` and `v² − u² = 2as`.

A generator that can emit something its own verifier rejects is not a verified
generator, so `generate()` raises instead of returning it.

Then register it:

```json
{"topic": "stoichiometry", "has_generator": true,
 "independent_validation_status": "independently_validated",
 "verification": "extent checked by inequality against every reactant"}
```

`tools/topic_coverage.py` reads both libraries, so a topic with a science
generator is counted the same way as one with a math generator — and the
curriculum entry must name it, or the claim check fails.

## Adding a core module

1. Write it under `ultron_core/` with an oracle that shares no code with the
   implementation.
2. Add the name to `MODULES` in `tools/build_single_file_ai.py` and rebuild.
3. Name it in `TOPIC_MODULES` in `ultron_core/curriculum.py`.
4. `python tools/preflight.py --tests`.

Step 2 is where collisions surface: the bundle flattens every module into one
namespace, so two public names must not collide. That has forced several
renames (`entropy` → `shannon_entropy`, `evaluate` → `evaluate_polynomial`,
`DimensionError` → `ShapeError`), and each one was a genuine ambiguity rather
than an inconvenience.

## The ten-minute sweep

`tools/repo_sweep.py` is a structural linter with no opinions about style: it
finds the shapes that predict maintenance cost — functions over 60 lines, nesting
deeper than four levels, more than six parameters, duplicated function bodies,
`except: pass`, mutable defaults, wildcard imports, `print()` in library code —
and sorts them into **error** (blocks CI) and **warning** (reported, not blocking).

It runs on every pull request, and `.github/workflows/repo-sweep.yml` runs it
every ten minutes on `main`. GitHub's scheduler is best-effort, so treat the
interval as "at least every ten minutes under normal load" rather than a
guarantee.

```bash
python tools/repo_sweep.py --check        # non-zero if any error-severity finding
python tools/repo_sweep.py --top 40       # worst warnings first
python tools/repo_sweep.py --json r.json  # full machine-readable report
```

There is deliberately no autofix. A tool that rewrites code it does not
understand hides spaghetti instead of removing it.
