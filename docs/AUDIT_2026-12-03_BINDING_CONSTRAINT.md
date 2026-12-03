# ULTRON binding-constraint audit and plan — 2026-12-03

Read-only audit executed **2026-12-03T15:28–15:47Z** (host clock UTC, `TZ` unset) against
`arena/b17246ea-ultron` @ `054af97`, working tree clean before and after every command. Nothing was
trained, generated, published, pushed or merged to produce this document. It is a **plan**, not a
record of work performed.

Measurement IDs (`M1`–`M38`) are referenced throughout; every claim below traces to one of them.

## Measured state

| ID | metric | value/status | how measured (command or source) |
|---|---|---|---|
| M1 | Repository/shell access | **present** — path, branch, log, `gh` all worked | `pwd`, `git rev-parse --show-toplevel`, `git log --oneline -6` |
| M2 | Repo shape | 381 tracked files: 222 `.py`, 86 `.md`, 32 `.js`, 16 `.json`, 9 `.yml`, 2 `.ipynb` | `git ls-files \| sed 's/.*\.//' \| sort \| uniq -c` |
| M3 | Git history | 146 commits on branch; newest `054af97`, `aba1c59`, `8a5c69a`, `c643c81` | `git log --oneline`; `git rev-list --count HEAD` |
| M4 | `docs/HISTORY.md` | 1,193 lines; header states it is historical, not current status | `wc -l`; `head -12` |
| M5 | JavaScript tests | **135 passed / 0 failed**, exit 0, tree unchanged (build byte-identical) | `npm test` |
| M6 | Python tests | **1,053 tests, OK**, exit 0 (137.9 s) | `.venv/bin/python -m unittest discover -s tests/python` |
| M7 | Environment | CPython 3.11.2, torch 2.15.0+cu132 | `.venv/bin/python -c "import sys,torch"` |
| M8 | Code stats | **46,686 source lines / 259 files**, verified | `npm run code:stats:check` (read-only variant) |
| M9 | Registry topics | **271** | `len(json.load(...)['topics'])` |
| M10 | Registry entries with generator `source` | **8** of 271 | same, `sum('source' in x)` |
| M11 | Curriculum readiness | trainable **8**, generators **119**, usable **119**, usable_with_steps **111**, catalogue_only **152**, broken **0**, scope **271**, exit 0 | `python3 tools/curriculum_readiness.py --samples 3` |
| M12 | Trainability rule | literal 8-tuple allowlist; generation rejects any other topic | `ultron_core/data_generation.py:23`, `:472` |
| M13 | "trainable" semantics | membership in `SUPPORTED_TOPICS`, not generator quality | `tools/curriculum_readiness.py:146`, `:174` |
| M14 | Params — formula | **61,826,048 trainable** (hidden 512, layers 3, heads 8, experts 8, top_k 2, mult 4, vocab 240) | `count_parameters(NeuroSparseConfig.foundation())` |
| M15 | Params — instantiated | **63,400,451 total / 61,826,048 trainable**, 254 MB fp32 | CPU-built `NeuroSparseModel`, no forward pass |
| M16 | "63M" hypothesis | true **only as total**; trainable 61.8M; floor 60,000,000 | M14/M15; `ultron_core/config.py:7`; `ultron_core/model.py:180` |
| M17 | Site's own figures | site already states "61,826,048 trainable / 63,400,451 total" | `app.js:206`; pinned by `tests/python/test_compression_report.py:132` |
| M18 | Trained checkpoint | **measured and absent** — 0 weight files tracked, no `checkpoints/` | `git ls-files \| grep -icE '\.(pt\|pth\|safetensors\|onnx\|ckpt\|h5)$'` |
| M19 | Evaluation code | **present** — `evaluate_predictions`, `run_model_only_evaluation`, frozen-manifest protocol | `ultron_core/evaluation.py:220`; `ultron_core/model_only_evaluation.py:16` |
| M20 | Checkpoint→accuracy harness | **measured and absent** — 0 tools reference the evaluators; `tools/evaluate_checkpoint.py` missing | `grep -rln ... tools/` (empty) |
| M21 | Model accuracy | **not measured** — no checkpoint, no recorded run; loss ≠ accuracy | consequence of M18/M20 |
| M22 | Accuracy figures in docs | **measured and absent** | `grep -rn "exact-match\|accuracy:" docs/*.md` |
| M23 | Notebook | 5 cells; one 21,251-char autopilot cell | `json.load(notebook)`, per-cell print |
| M24 | Notebook writes | Drive `MyDrive/ULTRON/{checkpoints,code}`; replays `train.py` via `runpy` | notebook cell 1 |
| M25 | Notebook publishes weights | **yes, default True**: `PUBLISH_TO_GITHUB = True`, tag `brain-latest`, token from env/Colab secrets | notebook email cell settings; `tools/publish_checkpoint_to_github.py:124` |
| M26 | Releases | **0** — nothing published | `gh release list`; `gh api .../releases` → 0 |
| M27 | Open PRs | **0** | `gh pr list --state open` |
| M28 | CI workflows observed | 7: Python AI Core, Tests, frontend, Level 1, code stats, security audit, phase1 benchmarks | `gh run list`; `.github/workflows/` |
| M29 | Required-check set | **not measured** — `403 Resource not accessible by integration` | `gh api .../branches/main/protection` |
| M30 | Site ships no weights | **measured and passing** — 0 weight files; no `.pt` fetch in `app.js` | `git ls-files`; `grep -rn "latest\.pt\|weights" app.js index.html` |
| M31 | Site status text | "MODEL UNTRAINED / TRAINING DISABLED", "The neural model is not trained" | `app.js:164`, `:187` |
| M32 | Site "seven narrow topics" | **stale** — allowlist has **8** | `app.js:206`; `docs/HISTORY.md:58`; `len(SUPPORTED_TOPICS)` → 8 |
| M33 | Training corpus | **not measured** — owner's Drive invisible; notebook generates 5,000 rows on first run | notebook cell 1 (`DATASET_ROWS = 5000`) |
| M34 | Dataset size | 39.8 bytes/row → ≈194 KB at 5,000 rows | 20-row `generate_examples`, held in memory |
| M35 | Checkpoint size | ≈**752 MB** (254 MB weights + 2×247 MB Adam state) | arithmetic from M15 + `checkpoint.py:217` |
| M36 | Session minutes | **not measured**; cap `MAX_SECONDS = 3600`, `STEPS_THIS_RUN = 1000` | notebook cell 1 |
| M37 | Secrets in tracked files | **measured and absent** — 0 matches for `ghp_/github_pat_/sk-/AKIA/PRIVATE KEY`; token read from env/`userdata`, never printed | `git ls-files \| xargs grep -lEn ...` |
| M38 | Artifacts left | only `/tmp/audit_*` outside the repo; tree clean | `git status --porcelain` |

**Verdicts on the incoming hypotheses:** "two systems" **confirmed**; "~63M params" **confirmed only as
total** (M15/M16); "owner-run Colab autopilot" **confirmed in the notebook** but **no run recorded**
(M18/M26); "250–270 topics, far fewer accepted" **confirmed** (271 vs 8); "site ships no weights and is
honest" **half-confirmed** — no weights true (M30), status text stale on topic count (M32), "not trained"
unverifiable (M31); "no evaluation harness run" **confirmed with a correction** — harness code exists
(M19), the checkpoint→accuracy path does not (M20).

## The one binding constraint

**There is no measurement of whether the brain works, and the code makes it unmeasurable today** (M18,
M20, M21). Behind that sits the best-supported structural ceiling: a literal 8-topic allowlist
(`data_generation.py:23`, `:472`) rejects **111** topics that already have working generators (M11). The
evidence cannot yet distinguish "model too small" (61.8M trainable, M14) from "curriculum too narrow" (8
topics) from "training has barely run" (no run recorded) — so the immediate planning constraint is the
**missing measurement**, not a proven product bottleneck.

## Scoreboard

| metric | today | target | command |
|---|---|---|---|
| Exact-match accuracy, arithmetic | **not measured** | ≥1 topic with a number, then owner-agreed threshold | **PROPOSED**: `python3 tools/evaluate_checkpoint.py checkpoints/latest.pt --suite arithmetic` |
| Accuracy, other 7 allowlisted topics | **not measured** | per-topic number | PROPOSED, `--suite all` |
| Accuracy across 119 generator topics | **not measured** | requires D1 | PROPOSED, blocked on D1 |
| Steps to an accuracy target | **not measured** | **BLOCKED** — D2 | needs D2 |
| Test count / result | **1,053 Python OK**, **135 JS pass** | no regression | `unittest discover`; `npm test` |
| Required checks green | 7 observed passing (M28); required set **not measured** (M29) | all green per PR head | `gh pr checks <n>` |
| Unsupported public claims | **1** ("seven" vs 8, M32); "not trained" unverifiable (M31) | 0 stale claims | `grep -n "seven narrow" app.js` |
| Weights published | **0 releases** (M26), publishing default-on (M25) | owner-decided; if kept, release must carry a real accuracy figure | `gh release list` |
| Curriculum coverage | **8/271 = 3.0%** | **BLOCKED** (owner sets number) | `python3 tools/curriculum_readiness.py --samples 3` |
| Dataset size/session | ≈194 KB (M34) | any — not the cost driver | 20-row `generate_examples` |
| Checkpoint GB/session | ≈752 MB (M35) | **BLOCKED** — storage budget | arithmetic from M15 + `checkpoint.py:217` |
| Minutes/session | **not measured**; cap 60 min (M36) | **BLOCKED** — session length | notebook `MAX_SECONDS` |

## Plan: next 2 weeks

Seven small PRs, each merged before the next. None is opened by this document.

### PR-1 — Correct the stale public claim about topic coverage (S)

- **Why next:** `app.js:206` says "seven narrow exact-synthetic topics"; the allowlist has 8 (M32). A live
  truthfulness defect in a project whose main public asset is honest status, and the cheapest fully
  verifiable fix.
- **Files:** `app.js`; `tests/python/test_frontend_status_claims.py` (**NEW**).
- **Proves:** the site's topic count is derived from and tested against `SUPPORTED_TOPICS`. **Unknown:** nothing about quality.
- **Acceptance:** `python3 -c "from ultron_core.data_generation import SUPPORTED_TOPICS as T;print(len(T))"` → `8`; new test asserts the spelled-out word matches `len(SUPPORTED_TOPICS)`; `npm test` ≥135 pass; `unittest discover` ≥1,053 OK.
- **Risk:** another test pins the string — measured: only `61,826,048` is pinned (`test_compression_report.py:132`); no test pins "seven".

### PR-2 — `tools/evaluate_checkpoint.py`: the missing checkpoint→accuracy path (M)

- **Why next:** the largest evidenced uncertainty (M20/M21). All parts exist — `run_model_only_evaluation`
  (`model_only_evaluation.py:16`), `evaluate_predictions` (`evaluation.py:220`), `load_checkpoint`
  (`checkpoint.py:445`) — nothing joins them.
- **Files:** `tools/evaluate_checkpoint.py` (**NEW**), `tests/python/test_evaluate_checkpoint.py` (**NEW**),
  `docs/EVALUATION_OF_RECORD.md` (**NEW**).
- **Shape:** load checkpoint → held-out examples from `generate_examples` with a seed disjoint from training
  → greedy decode → per-topic exact-match + Wilson interval (`evaluation.py:59`) → JSON + summary;
  `--dry-run` uses a randomly-initialised model so CI needs no checkpoint.
- **Proves:** the harness works and is deterministic on a fixed seed. **Unknown:** real accuracy (needs PR-3).
- **Acceptance:** `python3 tools/evaluate_checkpoint.py --dry-run --suite arithmetic --samples 20` exits 0
  and prints accuracy with an interval; known-answer fixture scores 100%, wrong fixture 0%; suite stays
  importable without torch where guarded.
- **Risk:** training/eval overlap inflating the number → the tool must refuse when the eval seed equals
  `DATA_SEED` and print both; unit test asserts the refusal.

### PR-3 — Make the notebook report accuracy, not just loss (M)

- **Why next:** closes the loop (M21 → measured). Depends on PR-2.
- **Files:** `notebooks/ULTRON_TRAINING_COLAB.ipynb`, `tests/python/test_training_notebook_contract.py`.
- **Proves:** every session writes per-topic accuracy into `brain-info.json` and the release body.
- **Acceptance:** contract tests assert `evaluate_checkpoint(` is called after the save **inside
  `try/except`** (an eval failure must never mask a good save); `--dry-run` path exercised in CI.
- **Risk:** adds minutes to a 60-minute session → bounded default (50 prompts) and printed elapsed time.

### PR-4 — Measure how much of the 111-topic gap is mechanical (S)

- **Why next:** quantify before touching the validator (M11/M12/M13). Either justifies PR-5 or kills it.
- **Files:** `tools/curriculum_readiness.py` (add `--probe-validator`), `tests/python/test_curriculum_readiness.py`.
- **Proves:** per topic, whether generated text survives the existing validator when the allowlist is
  bypassed — separating "validator is the wall" from "generator text is the wall".
- **Acceptance:** `--samples 3 --probe-validator` exits 0 with per-topic pass rates; known-good 100%,
  malformed 0%. The report must state that pass rate is **not** evidence of learnability.

### PR-5 — Registry-driven validators replacing the 8-topic allowlist (**BLOCKED — D1**) (L)

- **Why next:** the structural ceiling (M12). Do not start before D1.
- **Files:** `ultron_core/data_generation.py`, `tools/math_generators/registry.json`,
  `tests/python/test_data_generation.py`.
- **Proves:** trainable topics rise from 8 toward 119. **Unknown:** whether that improves accuracy.
- **Acceptance:** `curriculum_readiness.py` reports `trainable_today` ≥ 40; all generation tests pass.
- **Risk:** **admitting wrong answers into training data** — the worst failure mode here. Mitigation: every
  validator independently re-derives the answer (the existing `validate_example_text` pattern) plus an
  adversarial test per family.

### PR-6 — Record one real session's cost and speed (S)

- **Why next:** every cost row is `not measured` (M35/M36).
- **Files:** notebook cell 1 (`brain-info.json` gains `steps`, `loss_first`, `loss_last`,
  `elapsed_seconds`, `checkpoint_bytes`, `device`), `tests/python/test_training_notebook_contract.py`.
- **Proves:** steps/minute and MB/session become real numbers. **Unknown:** whether they are acceptable.

### PR-7 — Stop the site asserting what it cannot know (S)

- **Why next:** `app.js:164` claims "The neural model is not trained" while the owner trains in Colab
  (M23–M25) and nothing verifies it (M31/M33).
- **Files:** `app.js`, `tests/python/test_frontend_status_claims.py` (from PR-1).
- **Proves:** the wording becomes a claim about **this repository** ("no trained checkpoint is published
  here") instead of a global claim about the model.

If only three are justified: **PR-2, PR-1, PR-3** — measurement, honesty, then the loop that surfaces the number.

## Plan: next 2 months

- **Theme A — Establish the number.** Gate: PR-2 merged and one real checkpoint evaluated. Ends when
  `brain-info.json` and the release body both carry per-topic exact-match with an interval.
- **Theme B — Widen the curriculum honestly.** Gate: PR-4 probed the 111-topic gap and D1 is answered.
  Data-pipeline work, not training-step work. Deliberately after A: without a measurement, "we can train 40
  topics" cannot be distinguished from "we can train 40 topics badly".
- **Theme C — Compare step budgets only after B.** Gate: B shows valid data is not the limit and D2 is
  answered. Fixed seeds, narrow topic set, intervals not point estimates; owner-run sessions only.
- **Theme D — Serving, only if A produces something worth serving.** Gate: an accuracy figure the owner
  will publish. Any architecture, tokenizer or engine-numeric change needs a separate explicit decision.

## Decisions needed

**D1 — How should the validator grow beyond 8 topics? (BLOCKED, blocks PR-5).** Should a topic become
trainable because its generator has a registered independent validator, or only after rows pass a verified
manifest? **B1** registry-driven validators (fastest to 119; risk: weak validator teaches errors) · **B2**
verified manifest (slower, hard to poison) · **B3** curated ~20 topics (least risk, least reach).
*Recommend B1 with B2's re-derivation requirement inside each validator.*

**D2 — What accuracy target counts as "working"? (BLOCKED, blocks steps-to-target).** Arithmetic only or
several topics — and at what exact-match level and sample size? *Recommend "any number at all" now,
revisited after the first real evaluation, so no threshold is invented.*

**D3 — Keep default-on public checkpoint publishing? (BLOCKED).** Should a release require an accuracy
figure in its body? *Recommend requiring the number, since PR-3 makes it free.*

## Stop doing

- **Publishing or implying capability from loss** — the exact trap already in the docs (M21/M22).
- **Speculative bulk topic registration** — 271 registered, 152 catalogue-only, validator rejects them (M11).
- **Architecture/tokenizer/numeric changes now** — the model already clears the 60M floor (M14/M16).
- **"Train longer" as a plan** — no session record (M18/M36) and 111 topics blocked by one line (M12).
- **Dashboards, refactors, docs-first PRs** — 46,686 lines (M8) with zero measured accuracy.
- **The static site asserting model state** — one stale claim already (M32).

## Risk register

| risk | likelihood | blast radius | earliest signal | mitigation |
|---|---|---|---|---|
| A new validator admits wrong answers (PR-5) | medium (estimate) | **severe** | probe spikes to 100% | independent re-derivation per validator; mutation tests |
| Eval samples overlap training data | medium (estimate) | high | eval seed equals `DATA_SEED` | hard refusal (PR-2) |
| Owner never runs a session | unknown | high | no accuracy key in `brain-info.json` | `--dry-run` keeps harness exercised in CI |
| Public "not trained" becomes false (M31) | medium (estimate) | medium | text unchanged after a real session | PR-7 reframes the claim |
| 752 MB/session publishing cost (M35) | unknown | low–medium | asset drift, upload errors | rolling tag replaces assets |
| Required checks unauditable (M29) | certain | low | non-required checks accepted | read `gh pr checks` per PR |
| Environment drift (torch absent on re-seed) | high (observed twice) | low | local import error while CI green | treat CI as authority |

## Self-check

- **No-evidence claims:** the owner's runs, Drive contents, corpus existence (M33), session minutes/GB
  (M36), required checks (M29), all real accuracy (M21).
- **Most consequential assumption:** that a checkpoint exists to evaluate at all. Themes A–D depend on it.
- **Single invalidating item:** **PR-2** — if checkpoints cannot be loaded into a fresh model or decoding is
  degenerate at every length, everything downstream rests on nothing.
- **Cheapest disproving experiment:** load any saved checkpoint, run `run_model_only_evaluation` on 20
  arithmetic prompts, check whether the output is even parseable. If it is garbage regardless of training,
  the constraint is decoding/tokenisation and PR-5 would be wasted.
- **Proposed but not run:** `tools/evaluate_checkpoint.py ...` (absent, M20); every `PROPOSED` scoreboard row;
  `gh api .../branches/main/protection` (403).
- **Compliance:** tree clean before and after (M38); no training or optimizer step (only CPU model
  *construction* for counting, no forward pass); no corpus written; no pretrained weights, external APIs or
  remote compute; no architecture/tokenizer/numeric changes; no pushes or PRs; no secret values reproduced (M37).
- **Least sure of:** whether the 8-topic allowlist is a deliberate product decision or accretion.
  `data_generation.py:23` carries no explanatory comment and `docs/HISTORY.md:58` shows topics added
  incrementally — which looks like accretion. That determines whether D1 is an architecture question or
  mostly mechanical work, and PR-5 should not start until D1 is answered.
