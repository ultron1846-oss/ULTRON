# ULTRON optimizer and numerical contract

**Status:** source-reviewed, pre-training specification. This document does not authorize or report an ULTRON training run.

## Optimizer

`ultron_core.training.make_optimizer` constructs **AdamW** over the complete set of parameters whose `requires_grad` flag is true.

- Default learning rate: `3e-4`.
- Default decoupled weight decay: `0.01`.
- `fused=None` requests fused AdamW only when all trainable parameters are on one CUDA device. If the installed PyTorch build rejects the fused implementation, automatic mode falls back to ordinary AdamW.
- `fused=False` selects the portable implementation.
- `fused=True` requires a single CUDA device and does not silently fall back.
- The controller independently checks optimizer parameter identity: every trainable model parameter must appear exactly once, and frozen or unrelated parameters must not appear.

The repository does **not** define a single production learning-rate schedule or warm-up policy. The caller may supply a PyTorch scheduler. When supplied, the controller calls `scheduler.step()` after each completed optimizer step. Both optimizer and scheduler state are included in checkpoints and must be restored together.

Before selecting a schedule, freeze the intended effective batch size, token-count distribution, total optimizer-step budget, and validation-based selection rule. Do not infer a schedule from the small CI fixtures.

## Gradient accumulation and clipping

For each microbatch, the causal loss is the mean over valid next-token targets. The controller divides each microbatch loss by `gradient_accumulation_steps`, accumulates gradients, clips the global gradient norm once at the accumulation boundary, validates finite loss and norm, then performs one optimizer step.

**Equivalence condition:** averaging microbatch mean losses equals the combined-batch mean when every microbatch contributes the same number of valid target tokens. If valid-token counts differ, the current controller gives each microbatch mean equal weight; it is not identical to a single token-weighted combined-batch mean. The synthetic regression test establishes the equal-token case at FP32 with `rtol=1e-6` and `atol=1e-7` for gradients.

A final incomplete accumulation group is discarded, not stepped. The resumable sampler is rewound to the last committed optimizer-step boundary. Session loss metrics include processed microbatches, including a discarded incomplete group; they are diagnostics, not committed-step-only loss.

Clipping occurs after accumulation and before the optimizer step. Non-finite loss or global gradient norm raises before the optimizer is called. Cancellation and elapsed-time checks are made at safe controller boundaries; they cannot interrupt a tensor operation already in progress.

## Precision and loss scaling

- **FP32:** default precision. Cross-entropy logits are explicitly converted to FP32 for loss calculation.
- **BF16:** opt-in autocast on supported CPU/CUDA devices. The loss remains FP32. CUDA support is checked before execution.
- **FP16:** not supported by the current training precision contract. It remains disabled until a GradScaler contract—including scaler state checkpointing, overflow/skip-step accounting, and restore tests—is implemented.
- **GradScaler / dynamic loss scaling:** not present. BF16 is used without FP16-style gradient scaling.

Mixed precision must be re-evaluated on the target runtime. A CPU/CUDA smoke test is not evidence of iPad, mobile browser, or free-cloud compatibility.

## Disk-space guard

The optional `RuntimeDiskMonitor` samples filesystem free bytes at a configured path and enforces a minimum free-space reserve. The controller checks it before training, before an optimizer update, and after a checkpoint callback. A reserve breach prevents the next optimizer update and is reported as `stop_reason=disk_budget`; the result includes the last disk summary. A disk probe failure propagates and aborts rather than being silently ignored.

This is a sampled guard, not a filesystem reservation. It cannot guarantee that blocks remain available after the sample, predict the exact size of an atomic checkpoint replacement, or interrupt a checkpoint write already in progress. It is disabled unless explicitly supplied. It is separate from the RAM/CUDA memory monitor.

## Checkpoint state

The checkpoint format stores:
- model state and architecture/configuration metadata;
- optimizer state;
- optional scheduler state;
- Python, Torch CPU and available Torch CUDA RNG state;
- global optimizer step;
- dataset manifest SHA-256;
- sampler/data cursor, including dataset size, seed, epoch, next batch/sample index and accumulation setting;
- supported training precision and deterministic/profile settings.

Restore validates model keys/shapes/dtypes, architecture/tokenizer metadata, expected dataset hash, sampler cursor and requested optimizer/scheduler presence before the controller resumes. Restore failure rolls back model, optimizer, scheduler and RNG state.

The current bundle is three files: checkpoint payload, SHA-256 manifest and metadata-only JSON sidecar. Save replaces these components individually rather than as one atomic transaction. One previous verified generation is retained as a backup. If a current payload/manifest pair does not verify, the loader may recover from the verified backup; a first-ever interrupted save has no prior generation to recover. If neither pair verifies, restore fails closed.

## Guarantees and limits

| Area | Guarantee classification | Evidence / boundary |
|---|---|---|
| CPU synthetic interrupted/resumed run | Exact within the same pinned software/runtime and fixture | Added synthetic one-parameter AdamW + StepLR recovery regression; does not instantiate ULTRON weights |
| Sampler tail | Exact under stated constraints | Dataset hash, seed, epoch and cursor are restored; `num_workers=0`, `drop_last=False` |
| Model/optimizer/scheduler/RNG serialization | State-level exact round-trip on compatible runtime | Checkpoint serialization and restore tests |
| Cross-device/session transfer | Best-effort compatibility, not bitwise cross-hardware determinism | CPU `map_location` is supported; device kernels, runtime versions and deterministic-kernel availability may differ |
| Wall-clock limit | Best-effort | Checked at controller boundaries, not inside one kernel/tensor operation |
| RAM/VRAM budget | Sampled boundary guard | RSS and CUDA allocator-reserved samples; transient peaks and other processes may be missed |
| Checkpoint bundle transaction | Best-effort recovery | Payload, checksum and metadata are separate replacements; one verified backup generation |
| FP16 training | Unsupported | No GradScaler or scaler checkpoint state |

No numerical equivalence test in this document authorizes optimizer steps on ULTRON model weights. The new exact interrupted/resumed test deliberately uses a one-parameter synthetic module, a private temporary directory, and its own CPU AdamW/StepLR objects.
