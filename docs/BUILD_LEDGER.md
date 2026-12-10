# ULTRON Build Ledger

## Current Phase
**Phase 0.1 — CI Closeout on main** (BLOCKING — must be green before Phase 1)

## Branch
- Working branch: `arena/97bfe80c-ultron` (from `83cc33e` of main)
- Target: main

## Phase 0.1 — CI Closeout

### Status: IN PROGRESS

### Known failures at 83cc33e:
| # | Issue | Status |
|---|-------|--------|
| A | `python tools/build_single_file_ai.py --check` fails (torch missing locally, but passes with torch installed) | Need to verify on CI |
| B | `python -m pyflakes ultron_core tools tests/python` — passes locally | ✅ Passes |
| C | `code-stats.json` committed snapshot does not match generated counts | Need to commit regenerated |
| D | `ultron_core/thinking/__init__.py:36` wildcard import — already uses explicit imports | ✅ Fixed |
| E | Level 1 Math Tooling — need to verify | Pending |

### Completed steps:
- Installed torch, pyflakes locally
- `python tools/build_single_file_ai.py --check` → exit 0 (96 bundled modules match)
- `python -m pyflakes ultron_core tools tests/python` → exit 0 (no issues)
- `npm run code:stats` → regenerated code-stats.json (303,469 lines across 468 files)
- `ultron_core/thinking/__init__.py` — no wildcard import found (explicit imports only)

### Pending:
- Commit regenerated `ultron_core_ai.py`, `code-stats.json`, and all modified tracked files
- Commit untracked files needed by CI (thinking package, ultron_think, web_browser, agent_loop, etc.)
- Push to main
- Wait for all workflows: Tests, Python AI Core Tests, Security and dependency audit, ULTRON Code Statistics, Repo sweep, ULTRON Level 1 Math Tooling, Pages deploy
- All must be success before creating build/uni-science-math55 branch

### Next step:
Commit all changes and push to main. Then monitor CI.

## Later Phases (not started)
- Phase 1: Maths baseline
- Phase 2: University maths (static, offline)
- Phase 3: Science (static, offline first)
- Phase 4: Model agent (Groq, user key)
- Phase 5: Math 55 prover (backend)
- Phase 6: Eval plan only (no training)

## Deviations / Notes
- The repo was at a single commit (83cc33e) with many uncommitted changes and untracked files when this session began. Phase 0.1 work involves committing all necessary files so CI can validate them.
- Torch installed locally via `pip install torch --break-system-packages` (PyPI, not CPU wheel index, due to SSL issues with download.pytorch.org)
