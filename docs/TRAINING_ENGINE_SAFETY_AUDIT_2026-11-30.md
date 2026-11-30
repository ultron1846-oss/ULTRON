# Phase 7 Prompt 7 — training engine safety audit

**Audit date:** 2026-11-30  
**Repository baseline:** `main` at `1ac8c6f69cf2011fd2d6e77b2c5c8694adaade87`  
**Implementation branch:** `phase7/training-engine-safety-recovery-2026-11-30`  
**Scope:** static entry-point review, controller/checkpoint/resource inspection, and synthetic-only numerical/recovery regression tests.

## 1. Training entry-point trace

| Surface | Observed behavior | Safety boundary |
|---|---|---|
| Website `app.js` / Training Control | Displays generic status/readiness only. It contains no `startTraining()` route or `optimizer.step()` implementation. | Static frontend cannot launch training. Existing frontend regression asserts this contract. |
| Browser runtime-config export | Exports schema-v1 workload preferences with `training_authorized: false` and `remote_execution_enabled: false`. JavaScript/Python validators reject attempts to change either flag to true. | Config is a data handoff, not an authorization token or runtime dispatch. |
| Owner preflight notebook | Validates config/dataset/split and builds a non-authorizing readiness report. It does not instantiate the model/optimizer, iterate loaders, restore a checkpoint, or call the controller. | Preflight is read-only and reports zero optimizer steps. |
| Level 1 training-data source | Its dataset/loader requires an explicit construction flag for authorized data preparation, but it does not own an optimizer or call the controller. | Dataset construction is not training; its held-out benchmark is not selected as training data. |
| `ultron_core.training.run_training_steps` | The repository's bounded optimizer controller requires `training_authorized is True`, a validated non-authorizing local preflight, the 60M trainable floor, exact model/optimizer parameter coverage, bounded batch/sequence/step/time/accumulation settings, and safe cancellation/resource checks. | This is the only direct optimizer-step implementation found in the current code search. No repository caller starts it. The caller must provide explicit authorization; the runtime config cannot do so. |

The authorization argument is a deliberate in-process guard, not an identity or cryptographic authorization system. A future runtime integration must provide a separately reviewed owner authorization mechanism and must not infer authorization from a website preference or preflight report.

## 2. Controller safeguards reviewed

The controller validates:
- literal boolean authorization (`training_authorized is True`);
- successful `PREFLIGHT_ONLY` report with training unauthorized, zero optimizer steps and remote execution disabled;
- the 60,000,000 trainable-parameter minimum and actual model total/trainable counts;
- exact optimizer parameter identity coverage with no missing, unrelated or duplicate parameters;
- preflight batch size, sequence length, accumulation count, verified dataset hash and train-split size;
- resume optimizer/scheduler/RNG restoration flags, precision/deterministic settings and sampler/data cursor;
- checkpointable sampler binding to the actual DataLoader, `num_workers=0`, `drop_last=False`, batch-size and cursor alignment;
- positive memory budget covering estimated persistent state and runtime monitor budget agreement;
- finite loss and global gradient norm before an optimizer step;
- cancellation and best-effort wall-clock limit checks at controller boundaries;
- model memory reset before/after each independent batch and in final cleanup;
- zeroing gradients and restoring prior train/eval and activation-checkpointing state on exit.

An incomplete gradient-accumulation group is discarded and the sampler is rewound to the last committed optimizer step. A `MemoryError` or CUDA OOM before an optimizer update also rewinds a resumable sampler to the last committed cursor and then propagates after cleanup. An OOM during `optimizer.step()` or `scheduler.step()` is ambiguous; the controller deliberately does not rewind the sampler in memory, and recovery must use the last verified checkpoint. A completed optimizer step is accounted and checkpointed even when the subsequent sampled memory check exceeds budget.

## 3. Optimizer/numerical contract

See [OPTIMIZER_CONTRACT.md](OPTIMIZER_CONTRACT.md) for exact settings and limitations.

Current implementation uses AdamW (`lr=3e-4`, `weight_decay=0.01` by default), caller-provided scheduler stepping after each completed optimizer update, FP32 default, opt-in BF16 autocast, FP32 loss calculation, gradient accumulation and global-norm clipping. No warm-up schedule is prescribed by the repository. FP16 and GradScaler are disabled/not implemented.

The new synthetic regression test exercises a full controller/checkpoint round trip with a one-parameter CPU-only test module, AdamW, StepLR, Python/Torch RNG, the resumable sampler and a temporary checkpoint bundle. It compares interrupted/resumed state to an uninterrupted four-step fixture run. A separate equal-token-count test compares accumulated FP32 gradients with a combined-batch reference. Neither test instantiates `NeuroSparseModel` or updates ULTRON weights.

## 4. Checkpoint and recovery review

Existing code/tests cover:
- versioned model/optimizer/scheduler/RNG/data-state serialization;
- dataset-hash, tokenizer/config and model-state compatibility checks;
- data-state/sampler cursor hash, size, seed, accumulation, and batch/sample alignment;
- fresh-object and clean-process restore of model/RNG/sampler state;
- optimizer/scheduler state restoration and restore-failure rollback;
- corrupted-current checkpoint fallback to one verified backup;
- interrupted checksum-manifest replacement and temporary-file cleanup;
- metadata-only compatibility inspection without deserializing weights.

Exact mid-epoch sampler replay is conditioned on `num_workers=0` and `drop_last=False`. Cross-device bitwise determinism is not promised. The checkpoint bundle is not one atomic multi-file transaction and retains one previous verified generation only.

## 5. Resource enforcement review

The runtime memory monitor combines process RSS and CUDA allocator-reserved bytes at safe controller boundaries. The disk monitor is an opt-in, path-scoped minimum-free-space guard; it samples the configured filesystem at startup, immediately before an optimizer step, and after checkpoint callbacks. A below-reserve sample stops before the next optimizer update and records the sampled disk summary. It cannot interrupt one tensor operation/kernel, guarantee a continuous peak, account for memory held by other processes, or prevent the first AdamW moment allocation from exceeding the budget before the post-step sample. Wall-clock limits are likewise checked at batch/step boundaries. These are sampled guardrails, not hard real-time memory or preemption guarantees. The disk monitor does not reserve filesystem blocks, predict the final checkpoint size, or interrupt a write that has already started. Disk-probe errors fail closed by propagating before the next training batch/step. Synthetic tests cover native sampling, reserve boundary/violation, malformed provider values, provider exceptions, and controller stop-before-update/cursor rewind; no production training or checkpoint writes were performed.

No secret-bearing environment or credentials are included in controller result fields. The controller returns bounded operational metrics/status rather than dumping environment variables or configuration secrets.

## 6. Evidence classification

- **Source-reviewed:** controller, preflight, checkpoint, resumable sampler, precision, runtime monitor and frontend/notebook contracts.
- **Existing regression suites:** `test_training_controller.py`, checkpoint cursor/metadata/transfer/clean-process tests, resource-monitor tests, runtime-config tests, and owner-notebook static tests.
- **New synthetic evidence:** exact interrupted-vs-uninterrupted CPU fixture recovery; equal-token gradient accumulation comparison; invalid/missing authorization value rejection before batch iteration.
- **Not established:** actual foundation-model training, actual optimizer updates to ULTRON weights, target-device memory, continuous RAM/VRAM hard limits, remote runtime quotas, cross-device bitwise reproducibility, or free-cloud checkpoint persistence.

## 7. Status and remaining owner actions

This audit does not authorize training. Keep actual ULTRON model weights, production-corpus generation/download, remote training and model-weight publication disabled.

Remaining pre-training blockers include:
1. manual iPad Safari acceptance;
2. owner verification of free-runtime access, quotas, persistence and checkpoint transfer from a clean session;
3. enabling Supabase leaked-password protection and re-running the relevant security advisors;
4. curated/licensed training data and a frozen, independently reviewed benchmark;
5. approved target-runtime resource measurements;
6. final architecture, tokenizer and training-gate review;
7. separate explicit owner authorization with precise scope and limits.

**Next work package:** Prompt 8 — harden training/evaluation separation and the frozen evaluation infrastructure. In particular, ensure the training controller rejects verified validation/evaluation loaders and that immutable split/evaluation references cannot enter the normal training sampler path.
