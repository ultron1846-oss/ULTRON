# Current readiness decision — Phase 14 (2026-12-01)

**NOT READY for training or trained-model release.** Phase 14 readiness report is merged in [PR #248](https://github.com/ultron1846-oss/ULTRON/pull/248) as `8fc7fb9442056f4b309a458a15eed52f21a9b384`. Owner acceptance, runtime verification, security/license decisions, and trained-checkpoint evaluation remain outstanding.

**Phase 8 mainline integration:** PR #239 was merged into its Phase 7 branch, not main. PR #249 integrates its split-bound checkpoint/training contract and evaluation v2/v5 improvements into main. Integration review restored the Phase 7 pre-update OOM sampler rewind and its regression test after detecting that the stale branch had dropped them. Exact-head CI/review for PR #249 is pending. Do not mark these changes mainline-complete until PR #249 merges.

No ULTRON training, optimizer step, model evaluation, production-corpus generation/download, remote training, external AI API, Supabase mutation, provider runtime launch, or model-weight publication occurred. Phase 17 final acceptance is deferred; Phase 18 is undefined.

## Latest status — bounded answer equivalence (2026-11-30)

PR #237 adds opt-in exact rational and bounded polynomial-equivalence scoring for supported answer types. Exact string scoring remains the default. Unsupported expressions are reported as unverifiable; no model is invoked and no training occurs. Full symbolic equivalence and independent proof-checker acceptance remain incomplete. See [bounded answer-equivalence documentation](PHASE7_ANSWER_EQUIVALENCE.md).

## Latest status — grade-band prerequisite graph (2026-11-30)

PR #236 adds a curated, acyclic prerequisite map for all **45 generator topics** currently listed in the Grade 1–4, Grade 5–8, and Grade 8–12 registries. Namespaced catalog IDs disambiguate repeated topic names. This is a starting sequence, not an official course order or mastery claim; non-generator school topics remain unmapped. See [grade-band prerequisite documentation](GRADE_BAND_PREREQUISITES.md).

## Latest status — Phase 7 university evaluation suite (2026-11-30)

PR #235 adds a bounded, deterministic, evaluation-only suite for the **67 university generator topics** with committed independent-validation evidence. The suite binds registry/evidence hashes, verifies deterministic generation, and scores caller-supplied canonical answer strings only. It does not invoke a model, write a corpus, train, or mark topics benchmarked/mastered. See [Phase 7 suite documentation](PHASE7_UNIVERSITY_EVALUATION_SUITE.md).

Phase 6 full-size architecture resource profiling is complete (run 46341089733; measurements and checkpoint integrity are recorded in the Phase 6 report). The target iPad/runtime and final training gate remain unverified.

## Latest status — Phase 6 full-size profile (2026-11-30)

The 63,400,451-parameter foundation architecture was instantiated and profiled successfully on a GitHub-hosted CPU without training. Exact-head workflow [46341089733](https://github.com/ultron1846-oss/ULTRON/actions/runs/46341089733) passed, and the JSON artifact was inspected. Peak process RSS was 878.2 MB in the six inference/backward cases and 1,077.6 MB during checkpoint loading; estimated FP32 weights + gradients + AdamW moments total 995,514,380 bytes (optimizer state was not allocated). Checkpoint round-trip preserved the parameter fingerprint. See [the completed profile report](PHASE6_FOUNDATION_PROFILE_REPORT_2026-11-29.md).

**Status distinction:** full-size architecture instantiation/resource profiling is now complete. Training, optimizer updates, production-corpus acceptance, trained-model evaluation, target-device/iPad profiling, free-tier capacity/persistence, and owner security/license acceptance remain unverified or gated. The profile does not establish training readiness or mathematical capability.

# ULTRON pre-training readiness plan

**Status:** phased readiness checklist; not a training authorization.
**Model size:** minimum **60,000,000 trainable parameters** (at least 60 million). The earlier 3–5M target is retired.
**Budget:** $0 planned compute; free-tier capacity and limits must be verified at time of use.
**Workflow:** website-first, iPad-compatible; no actual training until the final gate is approved.

## Phase 1 — Project specification

- [ ] Define first-release mathematical capabilities and unsupported scope.
- [ ] Distinguish deterministic math operations, learned outputs, conjectures, and verified proofs.
- [ ] Preserve from-scratch constraints: no pretrained weights/models, external AI APIs, or externally generated training corpus.
- [ ] Document initial curriculum and evaluation tasks.
- [x] Establish ≥60M minimum and add a 63,400,451-total / 61,826,048-trainable candidate configuration.
- [x] Add exact parameter-count formula and small-model cross-check.
- [x] Add theoretical FP32/optimizer memory estimate.
- [ ] Final architecture review and tokenizer-vocabulary compatibility audit.

**Exit criteria:** reviewed capability/curriculum specification, architecture, exact parameter count, resource estimate, and bounded scope.

## Phase 2 — Website completion and acceptance

Automated frontend hardening and the disabled Training Control readiness page are merged, but manual iPad acceptance is **not recorded**.

- [x] Add Training Control page with generic public status only; no job, checkpoint mutation, or pairing control is exposed.
- [x] Add automated regression coverage for navigation state, fallback/error contract, and honest untrained status (browser/device rendering remains a separate manual check).
- [x] Add math-engine tests for supported/unsupported Math Agent inputs, arithmetic edge cases, equation grammar, malformed input, unsafe symbols, and no-fabrication behavior.
- [x] Add automated Memory Vault coverage for save/retry, record display/list, export/import, duplicate handling, merge-by-ID and IndexedDB persistence simulation. Real Safari persistence remains part of manual acceptance.
- [x] Verify account-free frontend contract: no login/sign-up/owner route; private backend records are not exposed.
- [x] Verify the 2–10 GB workload slider persists as a browser-local preference and does not allocate physical RAM.
- [x] Add automated responsive checks for viewport metadata, mobile breakpoint, safe-area inset, and 44 px touch-target minimum.
- [ ] Complete manual iPad Safari acceptance using docs/IPAD_FRONTEND_ACCEPTANCE.md (owner device test required).
- [x] Define strict versioned runtime-config schema and browser JSON export with non-authorizing flags; JavaScript and Python validation plus the preflight adapter are merged in PR #182.
- [ ] Connect exported configuration to an approved runtime and enforce live RAM/VRAM limits; no website-to-runtime connection or runtime allocation exists yet.
- [x] Add automated responsive/keyboard/storage contract checks for narrow layout, narrow landscape, touch target, focus, navigation, IndexedDB and backup/restore.
- [ ] Test Safari portrait/landscape, touch, keyboard, IndexedDB, and backup/restore on an actual iPad.
- [ ] Record device/browser/date/pass-fail; do not mark untested as passed.

## Phase 3 — Security audit

The authenticated-role TRUNCATE privilege on six owner-linked tables was revoked and verified. See [Phase 3 audit](SECURITY_AUDIT_PHASE3.md).

- [x] Inspect public table RLS and role grants.
- [x] Review deployed Edge Function auth/owner checks and retired device-control endpoint.
- [x] Revoke and verify TRUNCATE on six owner-linked tables.
- [x] Re-run security advisor after live policy/endpoint review (2026-11-26); three retired-table INFO findings and the leaked-password WARN remain.
- [ ] Owner: enable Supabase Auth leaked-password protection and re-run advisors after the dashboard change.
- [x] Recheck deployed public table grants, owner policies, TRUNCATE privileges, SECURITY DEFINER function grants and deployed Edge Function contracts (2026-11-26).
- [ ] Final deployed-policy/endpoint review after the owner changes leaked-password protection.

## Phase 4 — Architecture and model sizing

- [x] Add proposed foundation config with 63,400,451 total and 61,826,048 trainable parameters.
- [x] Add separate exact total/trainable parameter formulas and tests.
- [x] Freeze detached memory key/value/gate projections and verify actual trainable count.
- [x] Document FP32 weights plus trainable gradient/AdamW memory estimate and limitations.
- [x] Bind foundation vocabulary to canonical tokenizer size (240) and reserved-token IDs.
- [x] Harden canonical tokenizer API: immutable vocabulary/token-ID mapping, read-only tokenizer binding, strict boolean BOS/EOS/decode flags, and regression tests. The v1 ID order and checkpoint compatibility are unchanged; see [the 2026-11-29 representation report](PHASE5_TOKENIZER_REPRESENTATION_REPORT_2026-11-29.md).
- [x] Record exact-head 16-fixture numeric representation and trie/reference performance measurements: v1 355 tokens; fixed two-digit candidate 282 tokens (20.56% fewer; hypothetical v2 vocabulary 340); trie/reference medians 0.119/0.900 ms (7.55×) on the hosted CPU fixture. Exact code/test head passed Node #1046, Python AI Core #997 (840 tests), Level 1 #514 (5,000 randomized cases), Security/dependency #148, and Phase 1 benchmark #13. See the [representation report](PHASE5_TOKENIZER_REPRESENTATION_REPORT_2026-11-29.md). Do not adopt v2 without bounded encoding, migration policy, and held-out math benchmark.
- [x] Freeze and validate canonical task serialization schema v1 for problem, derivation, answer, and scoped verifier receipt in [PR #174](https://github.com/ultron1846-oss/ULTRON/pull/174). Code/test revision `e5f1f86a7852e2422a89828774728d27d66fc6a9` passed Node, Python AI Core, and Level 1 Math Tooling CI; see [TASK_SERIALIZATION.md](TASK_SERIALIZATION.md).
- [x] Add independent runtime switches and a deterministic four-way, inference-only ablation for memory/refinement; verify empty-memory no-op, synthetic-memory sensitivity, and parameter/buffer immutability. Exact-head PR #228 merged as `f161f82c2a7cf2d1cc8a77400bb72b8bda260ce3`; Node, Python AI Core (829 tests + ablation + CPU smoke), Level 1 (5,000 randomized cases), and Security/dependency workflows passed. See [Phase 4 ablation report](PHASE4_ARCHITECTURE_ABLATION.md).
- [x] Make a provisional architecture decision: retain both components as experimental in the candidate config; keep memory writes disabled by default. Removing refinement without replacement breaks the 60M trainable-parameter floor. Learned quality benefit remains unverified.
- [x] Add a guarded, no-training full foundation profiler that independently enumerates actual module parameters, measures inference/backward/checkpoint behavior, records saved-tensor and process RSS observations, and estimates optimizer memory without allocating optimizer state. See [the Phase 6 profile report](PHASE6_FOUNDATION_PROFILE_REPORT_2026-11-29.md).
- [x] Complete exact-head full-size CI profile and record measurements (successful profile run 46341089733; see Phase 6 report); target iPad/owner hardware remains an untested owner action.

**Exit criteria:** architecture reviewed, count independently reproduced, vocabulary/task format frozen.

## Phase 5 — Data generation and dataset integrity

- [x] Audit generator scope: eight exact-synthetic topics (arithmetic, rationals, linear equations, polynomial derivative/integral, 2x2 determinant/system/inverse); no broad university curriculum claim.
- [x] Add deterministic prompt-group split and duplicate prompt collapse.
- [x] Split by normalized prompt hash so duplicate prompts cannot cross train/validation/test.
- [x] Strengthen row schema, content-derived example ID, and manifest/checksum validation.
- [x] Add deterministic row-by-row replay to the core JSONL schema-v1 writer and verifier; migrate integrity fixtures/Phase 1 benchmark to actual ULTRON-generated examples and reject rehashed provenance tampering. PR #229 merged as `3cde3001032a89cd678be41b3a7665d83826c4e6`; exact tested head `8b34e5e138b8ba4a279eb932e1d1092ccb76e928` passed Node #1028, Python AI Core #979 (831 tests + non-training ablation + CPU smoke), Level 1 #496 (5,000 randomized cases), and Security/dependency #130. Replay proves deterministic reconstruction, not cryptographic author identity or cross-runtime byte identity.
- [x] Merge bounded semantic JSONL verification in PR #192; preserve exact-answer, identity, duplicate, topic-count, and digest checks with bounded line reads.
- [x] Merge PR #193 disk-backed prompt-group indexing and filtered split-row loading; exact-head Node, Python AI Core, and Level 1 checks passed. Post-merge Node, Python, Level 1, Pages build, deploy, and report checks passed on main. This reduces split/preflight metadata memory.
- [x] Merge PR #194 lazy disk-backed verified dataset loader; exact-head Node, Python AI Core, and Level 1 checks passed. It uses a temporary verified snapshot and SQLite byte-offset index; records are decoded on demand and row hashes checked. Temporary disk usage can approach the existing 1 GiB dataset cap.
- [x] Merge PR #195 indexed disk preflight and curriculum audit; exact-head Node (`45994243531`), Python AI Core (`45994243605`), and Level 1 (`45994243669`) checks passed. Preflight streams token checks from the same verified snapshot as its loaders, closes temporary storage explicitly, and does not materialize selected rows/MathExample objects. Registry/curriculum audit and tokenizer contract tests are included.
- [x] Add deterministic corpus-level topic/difficulty balance, duplicate prompt/ID, validation, and split leakage/membership report.
- [x] Add independent mathematical invariant checks for all 20 existing extended university generator templates in PR #197 (2,000 deterministic seed/difficulty cases); broader catalog generation remains incomplete.
- [x] Add bounded polynomial derivative generation with an independent exact polynomial parser/validator.
- [x] Add exact definite polynomial-integral generation and independent rational antiderivative evaluation.
- [x] Add exact 2x2 matrix inverse generation with an independent determinant-based rational validator (generator v0.5.0).
- [x] Expand further topics only with independent exact validators. PR #230 added the bounded Chinese remainder theorem family with independent modular-inverse verification, 500 deterministic seeds, sampled exhaustive uniqueness, boundary and tamper tests. Merged as `a04953845d042523245a8670063d1a49c59ec83f`; exact tested head `c495621c0df013355c2aaf43de20fa12593a559c` passed Node #1034, Python AI Core #985 (834 tests + non-training ablation + CPU smoke), Level 1 #502 (5,000 randomized cases), and Security/dependency #136. Registry: `generator_available_not_mastered`, not benchmarked, not mastered.
- [x] Merge PR #231: bounded `permutations_and_combinations` generator for exact `nPr`/`nCr` selections, independent multiplicative-recurrence verifier, factorial cross-checks, direct small-case enumeration, 500 seeded samples, boundary and tamper tests. Merged as `a82efcaf0183c374a184433ca408f3d039ef8a8d`; exact tested head `483c7c073b8ff1daa795cb685c0c93893e6ef364` passed Node #1041, Python AI Core #992 (837 tests + non-training ablation + CPU smoke), Level 1 #509 (5,000 randomized cases), and Security/dependency #143. Registry state is `generator_available_not_mastered`; no benchmark/mastery claim.
- [x] Merge PR #201: deterministic Euclidean algorithm generator for the existing catalog topic; independent 500-seed gcd/Bézout/quotient-trace tests and registry synchronization passed exact-head CI. The 60/197 count was the historical baseline; the later Phase 2 curriculum integration expanded the university catalogue to 218 topics, with 71 generator-available and 147 catalogued without generators in the current audited candidate. Generator availability is not mastery.
- [x] For the core JSONL schema-v1 dataset, enforce deterministic ULTRON generator replay on write and verification: every accepted row must exactly match the seed/count/ordered-topic replay, including row order and provenance fields. This does not authenticate author identity or replace the separate validators used by university/grade-band exercise generators.



**Current generator coverage after PR #231:** University **73/218** generator-available (**145** not implemented); combined registry **126/271** generator-available, **75 independently validated**. Benchmarked topics: **0**; mastered topics: **0**. This is registry evidence only, not learned-model coverage.
**Exit criteria:** code-level generator replay and split-integrity controls are implemented; actual zero-invalid production-corpus acceptance still requires an existing owner-supplied corpus and a read-only audit. Generator expansion remains gated on independent exact validators.

## Phase 6 — Training-loop implementation (not execution)

- [x] Add no-allocation preflight for trainable parameter floor, tokenizer, splits, and workload bounds.
- [x] Preflight memory estimate distinguishes all weights from gradients/optimizer state for trainable parameters.
- [x] Implement bounded orchestration with explicit authorization, complete preflight contract, accumulation, clipping, finite checks, cancellation, and step/time caps.
- [x] Include gradient accumulation, clipping, finite loss/gradient checks, cancellation, and step/time caps.
- [x] Add Python/Torch/CUDA RNG seeding and dedicated deterministic DataLoader generator.
- [x] Require preflight memory budget to cover persistent state and enforce batch/sequence/accumulation limits.
- [x] Preserve checkpoint-restored RNG on resume; require checkpoint/preflight dataset hash match.
- [x] Check expected dataset hash inside checkpoint loader before mutating model/optimizer/scheduler/RNG state.
- [x] Require the loader's dataset_hash_verified flag at trainer resume; fail closed if a checkpoint data cursor is loaded without an expected manifest hash.
- [ ] Restore sampler/data-loader cursor and verify exact reproducibility across a clean runtime restart.
- [x] Add sampled process RSS + CUDA allocator-reserved budget enforcement at controller boundaries (merged PR #180; cannot interrupt an individual tensor operation; measurement sources and limitations documented in docs/RESOURCE_MONITORING.md).
- [x] Add opt-in path-scoped disk free-space reserve monitoring; check before training, before optimizer updates, and after checkpoint callbacks; stop before the next update on reserve breach; fail closed on probe errors. It cannot reserve filesystem blocks or interrupt an in-progress write. PR #238 exact-head checks passed before its latest docs-only refresh.
- [x] Add model-level reset for mutable memory and reject multi-example training writes; trainer must reset between independent examples.
- [x] Reset mutable memory before and after each independent batch; memory writing defaults off.
- [ ] Implement and test validation-set isolation and real-model trainer execution.
- [ ] Keep remote dispatch disabled; require explicit owner authorization for any run.
- [x] Add preflight report that performs no optimizer steps and never authorizes training.

**Exit criteria:** unit tests and dry-run pass; no training performed.

## Phase 7 — Evaluation and benchmark protocol

- [x] Add exact answer scoring for rational arithmetic, polynomial derivatives/integrals, 2x2 determinants, and 2x2 linear systems, including coverage/abstention and per-topic metrics.
- [x] Add a bounded deterministic university evaluation fixture suite for 67 independently validated generator topics (PR #235); this is not a model benchmark or mastery claim.
- [ ] Keep validation and final test sets separate from training data.
- [x] Report exact correctness, coverage, abstention, invalid output, and topic-level metrics for all eight generated topics.
- [x] Add model-only inference with command tools unavailable to the model and separate model-only/tool-assisted metric reports.
- [x] Add core concept/prerequisite taxonomy for all eight generator topics, concept-balanced sampling, and a validated held-out concept-transfer split protocol (see `docs/CONCEPT_TRANSFER_EVALUATION.md`).
- [x] Complete issue #135 engineering acceptance: model-only/tool-disabled evaluation, separate metrics, target leakage regression tests, concept-aware sampling, and full university prerequisite mapping. No training is authorized by this completion.
- [x] Add an initial curated prerequisite graph for Foundations and Linear Algebra (26/197 topics) with DAG validation and topological ordering.
- [x] Extend the graph to Calculus and Real analysis (31 additional topics; 57/197 total).
- [x] Extend the graph to Complex analysis, Abstract algebra, and Number theory (32 additional topics; 89/197 total).
- [x] Extend the graph to Topology, Discrete mathematics, Probability, and Statistics (44 additional topics; 133/197 total).
- [x] Extend the graph to Differential equations, Optimization, and Numerical mathematics (34 additional topics; 167/197 total).
- [x] Complete the prerequisite graph for all 197 university curriculum topics across 17 fields, with exact coverage and DAG validation.
- [x] Extend prerequisite mapping to all 45 generator topics currently listed in the grade-band registries; non-generator curriculum topics remain unmapped.
- [ ] Curate a frozen concept-transfer benchmark with semantic near-duplicate review and independent answer verification.
- [x] Separate attempted-answer coverage from valid-answer rate so invalid outputs are not counted as abstentions.
- [x] Count malformed non-string predictions as invalid outputs rather than aborting evaluation.
- [x] Benchmark parameter report separates total, trainable, fixed, and structural expert-active estimates.
- [x] Add exact semantic equivalence for the supported polynomial derivative grammar and rational/fraction equality for rational/integral answers; schema-v3 error classes.
- [ ] Complete general symbolic equivalence and independent proof-checker acceptance; bounded exact rational/polynomial equivalence and richer scoring error classes are implemented in PR #237.
- [ ] Benchmark baseline and foundation configs only on an approved runtime.
- [ ] Record actual latency, peak memory, profiler FLOPs where supported, and hardware/software metadata.
- [ ] Do not infer mathematical capability from random-token smoke tests.

## Phase 8 — Checkpoint and recovery

- [x] Save model, optimizer, scheduler state, global step, config, RNG state, and optional data cursor metadata.
- [x] Bind checkpoint data cursor to a validated dataset manifest SHA-256 (format v4).
- [x] Reject data-cursor and nested sampler manifest hashes that disagree with the checkpoint's top-level dataset hash before restoring runtime state (merged PR #178; final PR and all six post-merge checks passed on `main` at `6415d2322c1bae8879943399066ab4506be51d0b`).
- [x] Validate model state before restore and roll back model/optimizer/scheduler/RNG on restore failure.
- [x] Expose optimizer/scheduler state-presence and restoration flags; reject resume unless optimizer state and any checkpointed scheduler state were actually restored (merged PR #176; all final PR and post-merge checks passed).
- [x] Test corrupted current checkpoint fallback to last verified backup.
- [x] Test RNG replay and data cursor restoration.
- [x] Carry global step, epoch, next-batch cursor, seed, accumulation, and dataset hash through trainer checkpoint callbacks; require explicit next-batch cursor on resume.
- [x] Rewind cursor for uncommitted accumulation groups that are discarded.
- [x] Add dataset-bound deterministic resumable random sampler with seed/epoch/sample cursor and permutation-tail tests.
- [x] Integrate sampler restore/save into the bounded trainer; require the attached DataLoader sampler, `num_workers=0`, `drop_last=False`, matching preflight batch/train sizes, aligned sample/batch cursors, and rewind to the last committed optimizer step.
- [x] Construct read-only train/validation/test split DataLoaders in the owner notebook; train uses ResumableRandomSampler, `num_workers=0`, `drop_last=False`, and sequence truncation is disabled (PR #186).
- [x] Add non-authorizing verified-dataset readiness report with exact MathExample validation, canonical tokenization and runtime sequence-limit checks, parameter/memory formulas, and one-snapshot loader construction (PR #187).
- [x] Define and test a pure resumable data-cursor contract for dataset/sampler hashes, sizes, saved batch size, seeds, epochs, accumulation, and batch/sample alignment (PR #188 merged as `7adf369549206eec139bc3fdb1a390631113e662`).
- [x] Wire the verified loader/sampler cursor into the bounded trainer checkpoint callback and restore the sampler before iterator creation; metadata persistence and resume gates are covered by PRs #186, #190, and existing controller tests.
- [x] Add mock-only fresh-object model/optimizer/scheduler checkpoint restoration with sampler cursor rehydration; seed and assert synthetic optimizer momentum state plus scheduler state without an optimizer step (PR #191 updated; CI rerunning).
- [ ] Owner: verify a clean-process/remote-runtime resume with `num_workers=0` and a transferred checkpoint bundle.
- [ ] Prove numerical resumed-vs-uninterrupted training equivalence within tolerance only after separate authorization for a tiny mock/approved optimizer-step test; this remains distinct from sampler-sequence equivalence.
- [x] Document checkpoint storage, backup, and integrity limitations (current portability batch; CI pending).

## Phase 9 — Free runtime and operations

- [x] Review official Colab, Lightning AI, Hugging Face Spaces, and ZeroGPU constraints with current sources.
- [x] Add website Training Control page for generic public status and readiness blockers; no owner-specific job history or execution action.
- [x] Document the single-runtime, checkpoint-resumable strategy and current no-phone constraint.
- [x] Record that free Hugging Face ZeroGPU quota is short/shared and not a dependable long training host.
- [ ] Owner: verify actual Colab access, hardware, quotas, idle timeout, and persistence from a clean iPad session.
- [ ] Owner: test notebook setup without phone verification or payment activation.
- [x] Add automated checkpoint bundle copy/restore integrity coverage (PR #191 updated; CI rerunning).
- [ ] Owner: validate actual checkpoint transfer and resume across separate free-cloud sessions.
- [ ] Keep website status read-only and never expose secrets.
- [ ] Confirm zero-cost compute/storage/time limits before any run.

## Final training gate — blocked

Training is **not approved**. It requires Phases 1–9 review, outstanding iPad acceptance and Supabase Auth setting, clean validation, resource-budget confirmation, and separate explicit authorization. A >60M parameter count alone is not readiness.

## Next engineering handoff

1. PR #191 merged as `ac10b09cb281547e47a2ec82ecd84ae9543a011a` after exact-head Node, Python AI Core, and Level 1 checks passed. Fresh-object restore covers model weights, synthetic optimizer momentum, scheduler state, and sampler cursor without an optimizer step.
2. Current code batch: bounded semantic JSONL ingestion and split-row loading (PR #192). Exact answer verification, content-derived IDs, duplicate ID/index checks, topic counts, and SHA-256 remain authoritative; raw full-file byte/string copies are removed and each input line is bounded. Synthetic regression tests cover limits, malformed/duplicate content, mutation between passes, and split compatibility; exact-head CI is pending.
3. The split builder still retains parsed row objects and split-ID metadata in memory (hard cap 100,000 rows). This reduces duplicate memory copies but is not constant-memory DataLoader streaming; a future index/streaming row-selection design must preserve split integrity.
4. Owner: test clean-process checkpoint transfer/restore in a separate free-cloud session with `num_workers=0`, and record device/quota/persistence limitations. This is owner acceptance, not a training run.
5. Owner: complete iPad Safari acceptance, enable leaked-password protection in Supabase Auth, and validate the free-cloud runtime/session workflow.
6. Curate and independently verify a frozen transfer benchmark with semantic near-duplicate review; extend equivalence beyond bounded rational/polynomial forms and add independent proof-checker acceptance.
7. Keep real-weight training, optimizer steps on ULTRON weights, and remote execution disabled until separate explicit authorization.

## Owner notebook setup scaffold — 2026-11-27

The preflight notebook checks repository presence, validates the browser-exported schema-v1 runtime config, and calculates foundation parameter counts without allocating model weights. It is not full dataset preflight or a training notebook. Dataset loading/split verification, sampler/DataLoader construction, checkpoint callback persistence, and clean-runtime resume remain open.

## Manifest-bound split preflight — PR #185 (2026-11-27)

The owner notebook verifies an existing JSONL dataset and sidecar, creates only deterministic split-ID metadata, and validates the result against exact dataset digest and prompt-group hash assignment. It does not generate rows, download data, instantiate model/optimizer/DataLoader, restore checkpoints, or train. Sampler/DataLoader integration and cursor persistence remain open.


## Verified split DataLoader scaffold — PR #186 (2026-11-27)

Added a read-only tokenized dataset view and DataLoader builder for verified existing corpus splits. Train uses ResumableRandomSampler bound to the full dataset SHA-256; validation/test are sequential. Notebook only constructs loaders and reports initial cursor state, without iterating or training. Checkpoint callback wiring and actual trainer execution remain open.



## Verified dataset readiness report — PR #187 (2026-11-27)

The preflight package validates the existing dataset and split manifest, adapts selected rows into the semantic MathExample contract, checks exact topic answers, verifies canonical tokenization and sequence limits, estimates model persistent-state memory from formula-based parameter counts, and constructs all three loaders from one verified split snapshot. The report is non-authorizing and marks data/activation/workspace/allocator memory as incomplete. It does not instantiate a model or optimizer, consume batches, restore checkpoints, or train.

The split seed and resumable sampler seed are independent; the sampler seed is stored in the initial data cursor and must match TrainingSettings.seed later. Combined loader construction avoids independently rebuilding the verified dataset three times. It still relies on the existing in-memory JSONL parser and does not establish streaming-scale dataset access.

## Checkpoint metadata compatibility batch — PR #189 merged (2026-11-27)

PR #189 merged as `582533c7267babf3035f1d4126e96fde4429592e`; exact-head Node, Python AI Core, and Level 1 checks passed (runs `45973714005`, `45973713970`, and `45973713967`). It validates new-format resumable cursor metadata at checkpoint boundaries, adds a checkpoint-digest-bound JSON sidecar, and provides a metadata-only compatibility inspector. The inspector hashes checkpoint bytes and reads the sidecar; it does not call `torch.load`, deserialize checkpoint tensors, or load weights. This remains a non-authorizing report. Actual checkpoint restore and valid training are still gated.


## Resume cursor and checkpoint gate regression batch — PR #190 merged as `ab8e08ff9e482fca52cdc801e376212d42a8eb80`

The verified preflight already constructs train/validation/test DataLoaders from one verified split snapshot; train uses `ResumableRandomSampler`, while evaluation loaders are sequential. The existing bounded controller requires that sampler to be the DataLoader's sampler, uses `num_workers=0`, validates the cursor before batch iteration, and supplies committed cursor metadata to the caller-provided checkpoint callback after a completed step. The new regression file tests sampler sequence equivalence across an interrupted/resumed cursor, rejects dataset/seed mismatch, and verifies a wrong expected dataset SHA-256 is rejected before model/optimizer/scheduler state restoration. Tests are synthetic and do not run ULTRON training or optimizer steps.


## Checkpoint portability, interrupted-save recovery, and streaming scan — PR #191 open; latest-head CI pending

The current four-phase batch adds (1) a fresh-object checkpoint restore regression that rehydrates model, optimizer, scheduler, and sampler cursor without an optimizer step; (2) integrity inspection and restore after copying the checkpoint, SHA-256 manifest, and metadata sidecar to a different directory; (3) fault injection at the checkpoint-manifest commit boundary to verify recovery from the previous integrity-checked backup; and (4) a bounded JSONL structural scanner that hashes and parses one line at a time under explicit byte/row/line limits. The scanner reports only structural checks and intentionally does not verify exact math answers, content-derived IDs, duplicate IDs, or prompt-split leakage. Full dataset semantic verification remains authoritative. No corpus is generated/downloaded, no ULTRON weights are trained, and no remote job is dispatched.


### Checkpoint storage and backup limits

A checkpoint generation currently consists of three files: the serialized checkpoint (`.pt`), its SHA-256 integrity manifest (`.pt.sha256`), and the metadata-only compatibility sidecar (`.pt.metadata.json`). The save path retains at most one previous verified generation using matching `.bak` files for these components; it is not an unlimited backup history. The checkpoint and its temporary replacement are written in the same directory, then replaced individually. The checkpoint, checksum manifest, and metadata sidecar are **not one atomic multi-file transaction**. If a save is interrupted after the checkpoint replacement but before the matching checksum manifest is replaced, the current pair will fail integrity verification and load will fall back to the previous verified backup when one exists. A first-ever save has no previous generation to fall back to. If neither current nor backup checkpoint/checksum pair verifies, restore fails closed.

For transfer between sessions, copy the current checkpoint, `.sha256`, and `.metadata.json` together and preserve their basename; include the corresponding `.bak` files only when backup recovery is also required. The metadata sidecar is advisory and is not a substitute for the payload integrity check performed by `load_checkpoint`. Storage capacity must accommodate at least the current checkpoint plus one prior checkpoint generation and temporary-write/transfer overhead. Actual free-tier disk quotas, upload limits, and cross-session persistence are owner/runtime-specific and remain unverified.

- [x] Merge PR #196 read-only indexed dataset benchmark as `faa4b8ea31415598355afa36414092482b1a8e00`; exact-head CI and post-merge Node, Python AI Core, Level 1, and Pages build/deploy passed. The synthetic fixture is not a production memory benchmark; owner-supplied production dataset measurements remain pending.


## Phase 8 — training/evaluation separation and evaluation infrastructure

**Implementation candidate:** PR #239 on `phase8/evaluation-separation-benchmark-2026-11-30`, reconciled with the latest Phase 7 recovery/safety head by a two-parent merge commit. Exact-head CI passed on implementation head `e45ddcbeb7ff4079af628d2f92287743e91cb49b` (six required checks; Python AI Core ran 890 tests, and Level 1 passed 5,000 randomized cases). This is an engineering framework only; no learned-model evaluation or training was performed.

- [x] Enforce disjoint train/validation/test IDs and normalized prompt groups in the dataset split manifest.
- [x] Make a split-manifest output path create-once and digest-bound; changed split content requires a new versioned path.
- [x] Freeze train/validation/evaluation metadata with a commit-hash revision, SHA-256 fingerprint, and no raw prompts/reference answers.
- [x] Detect cross-split duplicate generator ingredients and reused generator seeds.
- [x] Reject validation/test/evaluation-tagged loaders in the verified training path; require the exact indexed verified dataset/store and dataset-bound resumable sampler with matching digests.
- [x] Store dataset and split-manifest digests in the resumable cursor and checkpoint payload/metadata sidecar; split mismatch is rejected before restore mutates model/optimizer/RNG state.
- [x] Add deterministic always-abstain, constant-zero, and seeded-random answer baselines that do not inspect references, with fixture-scored reports.
- [x] Add same-frozen-manifest regression deltas by overall/topic/difficulty; reject cross-manifest comparisons.
- [x] Add topic- and difficulty-level exact/accepted-answer metrics, sample/exclusion/unsupported counts, and 95% Wilson score intervals.
- [x] Explicitly report partial-credit, calibration, reasoning-trace, and proof-checking metrics as unsupported/not scored.
- [x] Complete exact-head CI for PR #239 (six required checks passed on `e45ddcbeb7ff4079af628d2f92287743e91cb49b`; Python core ran 890 tests plus non-training ablation and CPU forward/backward smoke).
- [ ] Obtain independent review for PR #239 before accepting or merging the phase.
- [ ] Curate an owner-reviewed frozen benchmark and complete semantic near-duplicate review across splits.
- [ ] Independently verify curator labels and reference answers for the final held-out benchmark.
- [ ] Evaluate a compatible trained checkpoint only after separate training authorization; report baseline comparisons and environment/checkpoint/manifest hashes.

**Important limitations:** the synthetic tests exercise framework integrity, not learned capability. Exact prompt normalization and generator seed/ingredient hashes do not discover all semantic paraphrases. The random baseline is an intentionally naive sanity comparator, not a calibrated chance model. Partial credit, formal proof checking, confidence calibration, and reasoning-trace scoring are not implemented.

See [PHASE8_EVALUATION_SEPARATION.md](PHASE8_EVALUATION_SEPARATION.md) and [FROZEN_EVALUATION_PROTOCOL.md](FROZEN_EVALUATION_PROTOCOL.md).

## Prompt 3 — training recovery and evaluation audit (2026-11-27)

Implementation is submitted in [PR #204](https://github.com/ultron1846-oss/ULTRON/pull/204); exact-head CI passed, and review/merge is pending. Detailed findings are in [TRAINING_RECOVERY_EVALUATION_AUDIT_2026-11-27.md](TRAINING_RECOVERY_EVALUATION_AUDIT_2026-11-27.md), with the frozen benchmark contract in [FROZEN_EVALUATION_PROTOCOL.md](FROZEN_EVALUATION_PROTOCOL.md).

### Work area 5 — recovery
- Added a clean-process test that verifies Python and Torch CPU RNG continuation, model-state fingerprint, dataset-bound sampler cursor, and remaining permutation tail using a small initialized model and synthetic dataset. It creates no optimizer and performs no optimizer step.
- Added failed RNG-restore rollback coverage for model, optimizer, scheduler, Python RNG and Torch RNG.
- Extended interrupted-manifest-write recovery coverage to assert temporary checkpoint/manifest files are cleaned up.
- Existing source/tests cover checkpoint bundle transfer, SHA-256 verification, one-generation backup fallback, data-cursor and sampler hash binding, cursor rollback after cancellation/incomplete accumulation, and controller cleanup in a `finally` block.
- CUDA RNG replay and actual cross-cloud/iPad transfer remain unverified. Multi-file checkpoint replacement is not one atomic transaction; only one verified backup generation is retained.

### Work area 6 — evaluation
- Added a bounded deterministic in-memory suite for all eight supported exact generator topics, capped at 100 examples per topic; no corpus is written and no model is invoked.
- Added an immutable-fingerprint-style train/validation/final-evaluation manifest binding IDs, normalized prompt hashes, generation ingredients, reference-answer hashes, concept registry, category labels and benchmark revision.
- The final evaluation split is checked against both train and validation. IDs, normalized prompts and generation ingredients must remain disjoint.
- Added opt-in absolute/relative tolerance for scalar numeric topics. Exact correctness and tolerance-accepted answers are reported separately.
- Added detailed answer-level classes for abstention, malformed output, domain-invalid output, mathematically incorrect answer, exact correct answer and tolerance-accepted answer.
- The independent reference path revalidates generated answers, but this is not proof-kernel verification. It does not score derivations or identify the actual cause of a reasoning failure.

**Readiness gate:** PR #204 exact-head CI passed: Python AI Core run `46015892965` (696 tests and CPU smoke), Node Tests run `46015892752`, and Level 1 Math Tooling run `46015892856` (5/5). PR review/merge remains pending. They do not establish model performance. An owner-curated final benchmark, semantic near-duplicate review, CUDA RNG test, real runtime checkpoint transfer, and a valid trained checkpoint remain unavailable. No ULTRON training or optimizer step was performed.


## Prompt 6 — integrated full-system readiness (2026-11-28)

The combined validation candidate is [PR #207](https://github.com/ultron1846-oss/ULTRON/pull/207), based on main commit `2ba3340dbc841699ad98e651c86f2e227be8cac0`. Implementation/test revision `bfb48af944c9dfba8e387d9c39f9a1b39a31145f` passed Node Tests (127), Python AI Core (722), Level 1 Math Tooling (5 tests plus 5,000 randomized cases), and the security/dependency audit (npm audit 0 vulnerabilities; pip-audit no known vulnerabilities in declared dependency groups). Exact run IDs and the detailed classification matrix are in [FULL_SYSTEM_READINESS_2026-11-28.md](FULL_SYSTEM_READINESS_2026-11-28.md).

**Readiness status:** automated fixture/software integration is verified; foundation-scale execution, production dataset/curriculum coverage, trained-model evaluation, actual iPad Safari, live runtime/resource enforcement, free-tier quota/persistence and owner security/license settings are not accepted. The configured foundation is 63,400,451 total / 61,826,048 trainable parameters, but no full-size model instantiation, training or hardware memory profile has been run. 60/197 university topics have generators; 137 remain without generators.

**Training gate remains blocked.** No optimizer step on ULTRON weights, production data generation/download, calibration-data generation, Supabase mutation, deployment, external AI API call or remote job was performed. Controller step-count tests use a meta-device mock model and a mock optimizer that only increments a counter; CI smoke is forward/backward only.

**Historical next-task note:** the Green's theorem task described at this point was subsequently implemented in Phase 2 PR #209. See the dated Phase 2 addenda below for current scope and validation.


## Phase 2 — curriculum and Green's theorem expansion (2026-11-28)

The former 197-topic university curriculum has been revised to 199 topics by splitting the combined Green/Stokes/divergence umbrella into three separate theorem entries. The exact-rational Green generator is bounded to sparse polynomial vector fields of total degree at most 5 on non-degenerate axis-aligned rational rectangles. It independently checks the oriented rectangle-boundary integral against the double integral of dQ/dx − dP/dy. Clockwise traversal reverses both signs. **Stokes' theorem and the divergence theorem remain catalogued but unimplemented.**

The new coverage model distinguishes catalogue presence, generator availability, independent exercise validation, measured trained-model benchmarking and mastery. The current stacked candidate counts are 255 catalogue entries overall, 115 with generators, 64 independently validated exercise topics, zero trained-model benchmarks and zero mastered topics. University coverage is 62/202 generator-available and 140/202 not implemented. These are registry evidence states, not trained-model capability. The historical 60/197 statement above is the pre-Phase-2 baseline, not the current curriculum state. See docs/MATH_CURRICULUM_AUDIT_2026-11-28.md and tools/math_generators/validation_manifest.json for scope and evidence.

This is still an engineering/catalogue statement, not a model-capability claim. No ULTRON training, optimizer step, production corpus generation/download, external AI API, remote job, or deployment was performed.


## Phase 2 follow-up — bounded first-order ODE scope (2026-11-28)

The 199-topic post-Green university curriculum is now expanded to 202 by splitting the broad first_order_ODEs row into four scoped families. homogeneous_constant_coefficient_first_order_ODEs is available for y'=k y with y(0)=y0. separable_first_order_ODEs is available only for the bounded rational power-law family y'=c*x^m*y^n, with an independent exact derivative/initial-value validator. linear_first_order_variable_coefficient_ODEs and exact_first_order_ODEs remain catalogued but unimplemented. The validator checks the exact solution y(t)=y0 exp(k t), the differential identity, the initial condition, and the complete generated problem object.

Current combined coverage candidate: 255 catalogue entries, 115 generator-available, 64 independently validated exercise topics, zero trained-checkpoint benchmarks and zero mastered topics. University coverage: 62/202 generator-available, 140/202 not implemented. The university prerequisite map contains 202 topics and 378 edges.

This is a scope and exercise-verification improvement, not trained-model capability evidence. No ULTRON weights were trained or updated; no production corpus or remote job was created.


The separable ODE family is restricted to c≠0, rational initial data with y0>0, integer m=0..3 and n=0..2 under difficulty-specific bounds; n=2 is valid only where the reciprocal solution denominator is nonzero. This is not general separable-equation support. No ULTRON training or optimizer step was performed.


## Latest mathematics curriculum scope handoff — 2026-11-28

**Candidate branch:** `phase2/curriculum-scope-expansion-batch-8-2026-11-28` (proposed PR #213, based on PR #212 head `dc0ee7763b2a7c6e7f01e9e310a25da8975fb573`).

This batch tightens implementation claims before further expansion. General catalogue rows remain unimplemented where existing templates cover only specific subfamilies. It scopes the quadratic Taylor template, affine-polynomial rectangular double integrals, diagonal linear rectangular substitutions, constant-vector-field segment integrals, flat rectangular surface integrals, and divergence of diagonal linear vector fields. It splits the former complex-number/topology and complex Taylor/Laurent compound labels. Newly added independent families cover exact rational complex arithmetic and homogeneous variable-coefficient linear first-order ODEs restricted to `y' + a*x^m*y = 0`, `m ∈ {1,2}`.

Current candidate counts: **211 university topics**, **64 generator-available**, **147 catalogued but not implemented**; **264 combined entries**, **117 generator-available**, **66 independently validated**; **397 prerequisite edges**; **0 compatible trained-checkpoint benchmarks** and **0 mastered topics**. Exact-head CI passed on PR #213 head `3ad04c01bfe48bd0debf46017e9351d017c6ae4a`: Node run 46140324038, Python AI Core run 46140323910, Level 1 Math Tooling run 46140323952 (5,000 randomized cases), and Security/dependency run 46140323947. The Python workflow performed only a CPU forward/backward smoke, with no optimizer step.

No model training, optimizer step, production corpus generation/download, external AI API, remote training job, Pages deployment, Supabase mutation, or model-weight publication was performed. Continue with the remaining dependency-aware topic batches and a per-topic difficulty audit; do not infer broad capability from narrow templates.


Batch 8 exact-head CI is recorded in README.md and docs/MATH_CURRICULUM_AUDIT_2026-11-28.md. The PR remains a stacked review candidate; it has not been merged.


## Multifield curriculum batch 9 — 2026-11-28

Standalone candidate branch (now integrated by PR #217): `phase2/curriculum-multifield-batch-9-2026-11-28`, originally stacked on PR #213 head `efcadcacd459f7a2049d2247ac1dfbf91dcf187f`.

Five bounded families cover polynomial segment line integrals, quadratic rectangular double integrals, affine transport PDEs, exact binomial distributions, and finite simple-graph handshaking. Each has a dedicated independent validator and a 500-seed regression test. Topic status remains subfamily-specific; broad solver claims are not made.

Standalone batch 9 metadata: **216 university topics / 69 generated / 147 incomplete**, **269 combined entries / 122 generated / 71 independently validated**, **216 prerequisite nodes / 409 edges**, **0 benchmarked**, **0 mastered**. Batch 9 standalone exact-head CI passed all four workflows. No training, optimizer step, corpus generation/download, remote job, deployment, external AI API, Supabase mutation, or weight publication was performed.


## Phase 2 — bounded vector-calculus theorem follow-up

**Standalone branch (now integrated by PR #217):** `phase2/vector-calculus-theorem-families-2026-11-28`, based on PR #213 head `efcadcacd459f7a2049d2247ac1dfbf91dcf187f`.

The batch adds `stokes_theorem_horizontal_rectangles` for affine ((P,Q,0)) fields on horizontal rectangles, and `divergence_theorem_axis_aligned_boxes` for diagonal linear fields on rectangular boxes. Both validators independently reconstruct the boundary/face integral and compare it with the curl/divergence integral. Broad Stokes and divergence theorem support remains unimplemented.

Standalone follow-up coverage: **213 university topics**, **66 generator-available**, **147 not implemented**, **213 prerequisite nodes and 401 edges**; **266 combined entries**, **119 generator-available**, **68 independently validated**. Its original exact-head CI passed all four workflows; the merged combined parent head has a new validation cycle.


## Phase 2 cumulative integration candidate — 2026-11-28

**Candidate branch:** `phase2/integrated-math-curriculum-2026-11-28`. This branch consolidates the multifield batch and bounded vector-calculus follow-up on top of the curriculum scope audit. It is an integration candidate, not a merge to `main`.

- University curriculum: **218 topics**, **71 generator-available**, **147 catalogued without a generator** (32.6% generator availability).
- Combined registry: **271 scope-qualified entries**, **124 generator-available**, **73 independently validated**.
- Prerequisite graph: **218 nodes / 413 directed edges**; all curriculum topics mapped, and graph acyclicity, edge validity, and duplicate checks are required by the audit.
- Trained-checkpoint benchmarks: **0**. Mastered topics: **0**.
- Broad parent topics remain incomplete where only a bounded subfamily exists. Each bounded family has its own scope-specific topic identifier.
- The integrated PR's exact-head CI is the final validation gate; prior individual batch checks passed, but that does not substitute for combined integration checks.

No model training, optimizer step on ULTRON weights, production corpus generation/download, remote training, external AI API, Pages deployment, Supabase mutation, or weight publication was performed.


## Phase 2 cumulative integration — 2026-11-28

**Current candidate:** `full-system-readiness-batch-7-2026-11-28`, PR #207 head. This is the stacked feature candidate; it is not merged to `main`.

Integration chain (all child merges were performed only into the next feature branch):
- PR #217 integrated multifield and vector-calculus sibling changes into PR #213 as `5156bbdb8af6eeeac93c1a3c885b67d3107a05fc`.
- PR #213 merged into PR #212 as `e413970e88d7721b22cd0a953a8c2b79d070f3e5`.
- PR #212 merged into PR #210 as `0b523cbc41c8bb12cce7d41f1bba09a21fbacb6f`.
- PR #210 merged into PR #209 as `032e77e28882fe4cd64c260fdad0b63b09f59e97`.
- PR #209 merged into PR #208 as `2c513cc74883d62d827662180318e4c8280cdcff`.
- PR #208 merged into PR #207 as `96360599628d84ca5796a5ddcd569bde4757ef61`.

Coverage on the integrated tree:
- University curriculum: **218 topics**, **71 generator-available**, **147 catalogued without a generator** (32.6%).
- Combined registry: **271 entries**, **124 generator-available**, **73 independently validated**.
- Prerequisite map: **218 nodes / 413 directed edges**.
- Compatible trained-checkpoint benchmarks: **0**. Mastered topics: **0**.

PR #208 exact-head validation passed: Tests `46144035743`; Python AI Core `46144035740`; Level 1 Math Tooling `46144035753` (5,000 randomized cases); Security/dependency `46144035729`; Phase 1 benchmark `46144035783`. Python AI Core ran 772 tests and a CPU forward/backward smoke only, with no optimizer step.

PR #207 is the current parent integration candidate. Its fresh exact-head workflows must pass before its readiness candidate can be accepted. The PR is not being merged to `main` in this task because doing so would trigger/authorize the separately gated Pages deployment.

No model training, optimizer step, production corpus generation/download, remote training, external AI API, Pages deployment, Supabase mutation, or weight publication was performed.


## Phase 2 — integrated candidate validation — 2026-11-28

**Integrated branch:** `full-system-readiness-batch-7-2026-11-28` (PR #207, still open against `main`). The Phase 2 implementation is merged into this candidate through PRs #217 → #213 → #212 → #210 → #209 → #208.

**Coverage evidence:**
- University catalogue: **218 topics**, **71 generator-available**, **147 catalogued without generators** (32.6% generator availability).
- Combined registry: **271 scope-qualified entries**, **124 generator-available**, **73 independently validated**.
- Prerequisite graph: **218 nodes / 413 directed edges**.
- Compatible trained-checkpoint benchmarks: **0**. Mastered topics: **0**.

**PR #207 exact code-head validation** at `5e7db5bb9b59e4a441a1c4def80bd53fa08ad83a`: Node Tests `46144329310` passed; Python AI Core `46144329307` passed (772 tests; CPU forward/backward smoke only, no optimizer step); Level 1 Math Tooling `46144329301` passed (5,000 randomized cases); Security/dependency audit `46144329312` passed.

PR #208's exact integrated head also passed its five workflows, including the Phase 1 benchmark: Tests `46144035743`, Python `46144035740`, Level 1 `46144035753`, Security/dependency `46144035729`, and benchmark `46144035783`.

This documentation refresh changes README/report/audit/readiness text only; it does not alter runtime or generator code. GitHub Actions will rerun on the documentation-updated PR head. `main` remains untouched, and PR #207 is intentionally left open because merging it would trigger the separate Pages deployment gate.

No ULTRON training, optimizer step, production corpus generation/download, remote training, external AI API, deployment, Supabase mutation, or model-weight publication was performed.


## Conflict-resolution integration update — 2026-11-28

PR #207 was reconciled onto current `main` `0d62a59433398d254f947ef9a9f8a5cb48b08ff3` as commit `3b4cccd18f434ccb58b5f016e22c5101fc9427bc`, followed by a README-only handoff update. The tree merge preserved Phase 3 dataset work and combined six overlapping files rather than replacing current-main versions. Node, Level 1 Math Tooling and Security/dependency workflows passed on the conflict-resolved code commit; Python AI Core was still running. The final required check is the merge gate. No production corpus generation, training, optimizer step, or remote compute was started.
