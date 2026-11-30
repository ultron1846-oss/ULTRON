# Phase 6 — full foundation model resource profile

**Date:** 2026-11-29  
**Branch:** `phase6/foundation-profile-no-training-2026-11-29`  
**Status:** full-size profiler and exact-head CI completed successfully; measurements reviewed from the uploaded artifact.  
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


## Final exact-head profile results — 2026-11-30

**Workflow:** [full foundation profile run 46341089733](https://github.com/ultron1846-oss/ULTRON/actions/runs/46341089733)  
**Profile artifact:** `ultron-foundation-no-training-profile` (artifact ID `15343465344`; JSON schema v1)  
**Exact head:** `3c9a1320087fc3dff72cdc76b48753392abd1290`  
**Conclusion:** success. All seven exact-head check runs succeeded, including the full-size profile and artifact upload.

Measured model:
- Total parameters: **63,400,451**; trainable: **61,826,048**; frozen: **1,574,403**.
- Actual module enumeration exactly matched the config formulas.
- Six inference/backward cases completed: batch sizes 1 and 2; sequence lengths 8, 16, and 32.
- Median inference latency ranged from **28.3 ms** (batch 1, sequence 8) to **71.0 ms** (batch 2, sequence 32) on this GitHub-hosted CPU runner. These are short-run CI timings, not target-device benchmarks.
- Peak process RSS after backward ranged from **845.6 MB to 878.2 MB** across the six cases. The separate checkpoint load case reached a process high-water RSS of **1,077.6 MB**. RSS is process-wide/high-water and not a device-specific memory guarantee.
- FP32 parameter storage was **253,601,804 bytes**. Arithmetic estimate for weights + trainable gradients + two AdamW moments was **995,514,380 bytes**; optimizer state was estimated only, not allocated.
- Checkpoint: **257,608,979 bytes**; save **0.650 s**; load **0.682 s**; parameter fingerprint matched before/after load; restored step was 0; no optimizer state was present.
- In some short sparse-routing cases, gradients were absent for experts not selected by top-k. All 154 trainable parameter tensors received gradients in the batch-1/sequence-16, batch-1/sequence-32, and batch-2/sequence-16/32 cases. The profile verifies selected-path backward validity, not guaranteed gradient coverage for every sparse expert on every input.
- Artifact safety fields confirm random initialization, synthetic token IDs only, no dataset, no optimizer, zero optimizer steps, no parameter updates, and no training.

The workflow took approximately **19 minutes** from start to completion. It used a GitHub-hosted CPU with Python 3.11.18, PyTorch 2.15.0+cpu, four logical CPUs, and one Torch CPU thread.

This closes the full-size *architecture resource-profile* implementation milestone only. It does not establish trained mathematics capability, production dataset acceptance, iPad/browser training feasibility, free-cloud training availability, or training readiness.