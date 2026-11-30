# Phase 8 — training/evaluation separation and evaluation infrastructure

**Branch:** `phase8/evaluation-separation-benchmark-2026-11-30`  
**Base:** Phase 7 safety/recovery branch `phase7/training-engine-safety-recovery-2026-11-30`  
**Status:** implementation candidate; no training or model evaluation.

## Changes

- Verified training loaders carry explicit split labels and matching dataset/split SHA-256 values.
- Training rejects loaders tagged `validation`, `test`, or `evaluation`; split-bound preflight requires a tagged `train` loader with matching hashes.
- Resumable cursor and checkpoint payload/JSON sidecar bind the dataset and split-manifest hashes. A caller must supply both expected hashes when restoring a split-bound checkpoint; mismatches fail before mutable training state is restored.
- Dataset split manifests are create-once at a path. Identical recreation is idempotent; changed split content requires a new versioned filename.
- Frozen evaluation manifest v2 requires a full immutable commit hash, detects ID/prompt/ingredient/seed reuse across train/validation/evaluation, and persists only hashes/metadata rather than raw question/answer text.
- Evaluation report schema v5 records scoring version and optional frozen-manifest hash, adds topic/difficulty metrics, Wilson intervals, and explicit sample/exclusion/unsupported counts. `compare_evaluation_reports` performs same-manifest regression comparisons.
- Baseline construction now returns both answer-independent prediction maps and fixture-scored reports for always-abstain, constant-zero, and seeded-random outputs.
- Deterministic always-abstain, constant-zero, and seeded-random baselines are generated without reading prompts or references.

## Validation evidence intended for CI

Focused regression coverage:
- validation/test/evaluation loader rejection, rejection of a real verified test loader without sampler advancement, acceptance of a real verified train loader with its own bound sampler, and split-hash mismatch;
- immutable split-manifest path behavior;
- checkpoint split-hash round-trip and mismatch rejection before state mutation;
- frozen evaluation manifest revision, seed leakage, persistence, and tamper tests;
- deterministic, reference-independent baseline predictions and baseline reports;
- same-frozen-manifest regression comparison and mismatch rejection;
- topic/difficulty metrics and confidence-interval output.

Exact-head evidence on implementation commit `300abd9b979012f47da5e32063ac81cd343efec2`: all six required PR checks passed. A further checkpoint-structure regression was then added on head `123d23dc5af25ddcd8a8a0a946003b6d70298793`; its exact-head validation is pending. Python AI Core ran 889 regression tests, deterministic architecture ablation, and CPU forward/backward smoke. Level 1 ran 5,000 randomized cases. No optimizer step or training occurred. The subsequent README/readiness-only update starts a fresh CI cycle for the new PR head.

## Limitations and owner actions

- Exact normalized prompt, generation ingredient, and generator seed checks do not detect every semantic paraphrase. An owner or independent curator must review semantic near-duplicates.
- Curator-supplied categories and reference answers still need independent review for the final frozen benchmark.
- The random baseline is an intentionally weak sanity comparator, not a calibrated chance model.
- Partial credit, reasoning-trace scoring, calibration, and formal proof checking are not implemented.
- No valid trained checkpoint is available. No model performance is measured.
- No real ULTRON training, optimizer update, production-scale corpus generation/download, external model/API, or remote job was started.

## Next task

Obtain independent review for Phase 7 PR #238 and this Phase 8 PR; exact-head CI for both recorded implementation heads has passed. Then complete owner-curated semantic near-duplicate/reference review. Keep the pre-training gate closed until the remaining iPad, security, runtime, and benchmark acceptance items are resolved.
