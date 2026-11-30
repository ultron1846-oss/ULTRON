# Phase 6 — full foundation model resource profile

**Date:** 2026-11-29  
**Branch:** `phase6/foundation-profile-no-training-2026-11-29`  
**Status:** profiler and CI workflow implemented; exact-head full-size profile pending.  
**Scope:** 63.4M-parameter CPU instantiation, inference, backward-only validation, and checkpoint save/load. No optimizer or training.

## Independent parameter-count check

The foundation factory reports:

| Count | Formula |
|---|---:|
| Total parameters | 63,400,451 |
| Trainable parameters | 61,826,048 |
| Frozen parameters | 1,574,403 |
| Required trainable floor | 60,000,000 |

The profiler independently enumerates parameters from the instantiated `NeuroSparseModel(NeuroSparseConfig.foundation())` and requires exact agreement with the formula. Existing meta-device tests enumerate the same module graph without allocating real weights; this new workflow additionally allocates the actual FP32 CPU parameters.

## Profile protocol

The bounded GitHub-hosted CPU workflow runs six deterministic synthetic-token cases:

- Batch sizes: 1 and 2.
- Sequence lengths: 8, 16, and 32.
- One inference warmup and three timed inference iterations per case.
- One forward/backward validation per case; it checks finite loss/gradients and required core gradients.
- Autograd saved-tensor byte accounting as an activation-storage proxy.
- Process RSS/high-water observations before and after initialization, inference, and backward.
- A separate full-size checkpoint save/load case, with parameter fingerprint equality before and after restore.

The script is guarded by `--allow-full-size` and a 65,000,000 total-parameter cap. It does not instantiate the model in ordinary unit tests. The workflow uploads a JSON artifact containing the actual environment and measurements.

## Memory accounting

The report separates measured FP32 parameter bytes from arithmetic estimates:

- Weights: total parameter count × 4 bytes.
- Gradients: trainable parameter count × 4 bytes.
- AdamW moments: trainable parameter count × 8 bytes.
- Optimizer-state tensors are estimated only; no optimizer is created or allocated.

RSS is a process high-water measurement, not per-module allocation. Autograd saved-tensor bytes are not a complete peak activation-memory measurement. The profile is a GitHub-hosted CPU result, not an iPad/device or free-cloud training-capacity guarantee.

## Safety boundary

- Random initialization and synthetic token IDs only.
- No dataset or checkpoint is imported.
- No optimizer is created; optimizer steps = 0.
- Backward is used only to validate gradients.
- Checkpoint round-trip restores the same fingerprint; it does not train or update weights.
- No remote training job, production data generation/download, or model-weight publication.
- No mathematical capability or trained-model quality claim.

Exact-head measurements and CI run IDs will be added after the workflow completes.
