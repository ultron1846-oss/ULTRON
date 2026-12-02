# ULTRON owner notebook setup

**Artifact:** [notebooks/ULTRON_OWNER_PREFLIGHT.ipynb](../notebooks/ULTRON_OWNER_PREFLIGHT.ipynb)  
**Scope:** runtime config, formula-based capacity, manifest-bound split verification, tokenization limits, and non-authorizing dataset preflight only.

## What it does

1. Checks the repository contains `ultron_core/`.
2. Validates the website-exported schema-v1 runtime config and non-authorizing flags.
3. Calculates foundation parameter counts by formula without allocating weights.
4. Verifies an existing ULTRON JSONL dataset and sidecar manifest.
5. Writes deterministic, prompt-disjoint split-ID metadata bound to the exact dataset SHA-256.
6. Adapts verified records to MathExample, checks canonical tokenization and sequence limits, and produces a readiness report with model parameter and persistent-state memory estimates.
7. Constructs train/validation/test DataLoaders from one verified split snapshot; the train sampler state is included in the initial data cursor.

The split operation writes metadata only. It does not create, edit, or download dataset rows. It rejects changed dataset bytes, tampered split metadata, duplicate JSON keys, mismatched membership, empty splits, and prompt-group leakage.

## iPad/browser workflow

1. Export `ultron-runtime-config.json` from the website Settings.
2. Upload the repository checkout, config, and an already-existing dataset plus its `.manifest.json` sidecar to the notebook runtime.
3. Run the notebook in order and enter the runtime-local paths when prompted.
4. Choose a path for the split-ID metadata JSON.

This is a manual file handoff. The static website is not connected to the notebook runtime. Provider access, free-tier quota, session persistence, and iPad compatibility have not been verified.

## Deliberate exclusions

The notebook does not generate/download examples, edit dataset rows, instantiate the model, allocate weights, create an optimizer, load or save a checkpoint, consume batches, perform optimizer steps, train, or dispatch remote jobs. The split file is metadata, not training data.

PR #186 added a read-only tokenized dataset view and DataLoader contract. PR #187 adds `build_verified_training_preflight`, which validates exact MathExample semantics and tokenizes every selected prompt/answer before constructing all three loaders from the same verified split snapshot. The train loader uses ResumableRandomSampler bound to the full-dataset SHA-256; validation/test loaders are sequential. All loaders use `num_workers=0` and `drop_last=False`. No sequence is silently truncated. The readiness report returns formula-based model parameter/memory estimates and clearly marks unmeasured dataset/activation/allocator costs.

The split seed is independent from sampler seed. The default sampler seed is 0 and is part of `initial_data_state`; it must match `TrainingSettings.seed` if a separately authorized trainer run is configured.

## Trainer wiring status (completed after this document's original draft)

The preflight cursor is connected to the bounded trainer. `ultron_core/training.py` accepts `initial_data_state` plus a `ResumableRandomSampler`, validates resume `data_state` (it must include `epoch` and `next_batch_index`), requires `initial_data_state` to equal the checkpoint's resume cursor on resume, and restores sampler state before DataLoader iterator creation (see `docs/TRAINING.md`).

Checkpoint metadata round-tripping is covered by regression tests:

- `tests/python/test_checkpoint_cursor_contract.py` — a complete cursor is accepted as detached metadata; dataset-hash, batch/sample, and sampler-cursor mismatches are rejected; legacy metadata without `batch_size` is preserved.
- `tests/python/test_synthetic_training_recovery_equivalence.py` — interrupted resume matches an uninterrupted synthetic CPU run exactly, and equal-token-count gradient accumulation matches the combined batch.
- `tests/python/test_clean_process_checkpoint_replay.py` — fresh-process replay verifies checkpoint model state, RNG continuation, and the exact sampler tail.

These tests use synthetic fixtures and do not run a ULTRON optimizer step. Actual authorized-run checkpoint restoration, real batch consumption, optimizer steps, and full-scale clean-runtime equivalence remain separately gated.
