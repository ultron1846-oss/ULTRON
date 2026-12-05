# The fast loop: checking before pushing

CI takes about seven minutes. Four kinds of failure kept being discovered *there*
rather than locally: a pyflakes warning, a single-file bundle that no longer
matched `MODULES`, a coverage claim pointing at a module that had not been
bundled, and stale `code-stats.json`. All four are decidable in seconds.

## One command

```bash
python tools/preflight.py            # pyflakes → bundle → coverage → stats  (~7s)
python tools/preflight.py --tests    # ... and the 2,200-test suite       (~150s)
```

Checks run cheapest first and stop at the first failure, because a syntax error
makes everything after it noise. Exit code is non-zero if anything failed.

What each check protects:

| check | protects against |
|---|---|
| `pyflakes` | unused imports and undefined names, which are CI gates here |
| `bundle` | regenerating `ultron_core_ai.py` and proving it matches `MODULES` |
| `coverage` | a curriculum topic claiming a generator or checker that does not exist |
| `stats` | forgetting to regenerate `code-stats.json` after adding files |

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
