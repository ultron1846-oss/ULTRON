# Phase 4 — architecture component ablation

**Status:** engineering ablation harness and runtime switches implemented; quality-based architecture selection remains provisional because ULTRON has no trained checkpoint.  
**Scope:** inference-only, random-initialization smoke model, synthetic token IDs, and synthetic prefilled memory state. This is not training, a mathematics benchmark, or evidence of learned benefit.

## Objective

Evaluate the experimental fast-weight/episodic memory and predictive-refinement paths independently, without changing model weights, updating memory through the model's write path, or running an optimizer.

## Implementation

`NeuroSparseModel.forward()` now accepts two keyword-only switches:

- `use_memory=True`: preserve the existing memory read path; `False` bypasses memory reads and writes.
- `use_refinement=True`: preserve the existing predictive-refinement path; `False` passes the mixed representation directly to the residual path and returns zero refinement metrics.

Both default to `True`, so existing model calls and checkpoint parameter names remain unchanged. Requesting `write_memory=True` while `use_memory=False` fails closed. The existing training setting `write_memory=False` remains the default.

The deterministic harness is `python -m ultron_core.architecture_ablation`. It reports four same-weight variants:

| Variant | Memory read | Predictive refinement |
|---|---:|---:|
| `full` | enabled | enabled |
| `no_memory` | bypassed | enabled |
| `no_refinement` | enabled | bypassed |
| `neither` | bypassed | bypassed |

It performs an empty-memory control before priming buffers. Empty memory must have exactly zero effect. The performance/sensitivity pass then directly primes memory buffers from a local deterministic random generator; it never calls the model's memory-write path. Each variant shares the same model parameters, input token IDs, and memory state. The model state SHA-256 is compared before and after inference; any change fails the run.

## Foundation parameter implications

For the current `hidden_size=512`, `num_layers=3`, `fast_memory_slots=64` foundation configuration:

| Component | Total parameters | Trainable parameters | Fixed parameters |
|---|---:|---:|---:|
| Fast-weight / episodic memory | 2,360,835 | 786,432 | 1,574,403 |
| Predictive refiner | 6,303,744 | 6,303,744 | 0 |

The memory buffers occupy approximately 3,932,376 bytes (3.75 MiB) across the three blocks at their current FP32/bool/int64 dtypes. This is mutable runtime state, separate from parameter counts.

Removing the refiner without replacing its capacity would lower the foundation trainable count from 61,826,048 to 55,522,304, below the required 60,000,000 floor. Removing only the memory module would leave 61,039,616 trainable parameters, above the floor; that would still be a versioned architecture/checkpoint change and must be separately reviewed. Removing both would leave 54,735,872 trainable parameters.

## Findings and architecture decision

1. **Memory:** an empty memory bank is an exact no-op in evaluation. The memory write path is not used by default (`TrainingSettings.write_memory=False`). A separately primed read-state can affect logits, but the harness uses synthetic values and does not show that learned memory improves mathematics. Keep the module as an experimental, checkpoint-compatible option; keep memory writes disabled by default. Use `use_memory=False` for explicit no-memory comparisons.
2. **Predictive refinement:** it is executed on ordinary forward passes by default and can be independently bypassed. The harness measures its inference overhead and output sensitivity. No trained-data result establishes a quality benefit. Retain it in the current foundation configuration because removing it would violate the trainable-parameter floor unless its capacity is replaced; continue labelling it experimental.
3. **Promotion/removal gate:** do not claim either component improves reasoning. A final quality decision needs a trained checkpoint, a frozen concept-balanced evaluation set, paired full/ablation outputs, exact-answer scoring, coverage/abstention checks, and a predeclared resource/quality threshold. That evidence does not exist yet.

**Phase 4 decision:** retain both modules in the candidate architecture as experimental components, do not claim learned benefit, and keep memory writes opt-in. This is a provisional architecture decision, not a claim that either component is useful.

## Reproduction

The Python AI Core workflow runs the following bounded smoke ablation and prints the JSON report to its job log:

```bash
python -m ultron_core.architecture_ablation \
  --device cpu --batch 2 --sequence 16 \
  --warmup 2 --iterations 8 --num-threads 1
```

The small smoke configuration is used by default. Foundation allocation is opt-in and guarded by `--max-parameters`; the CLI default cap rejects the 63M foundation model before allocation. Do not raise the cap or run a foundation-device benchmark without a suitable, owner-approved environment.

## Validation and safety boundary

Regression tests cover default compatibility, empty-memory no-op, synthetic-memory effect, refinement bypass, invalid switches, state immutability, parameter caps and report schema. CI also runs the deterministic smoke ablation.

The report explicitly records random initialization, synthetic inputs, synthetic memory priming, zero model writes, zero optimizer steps and no training. It does not score mathematics, infer GPU/free-tier capacity, or measure trained model quality. No production dataset or external data is read.
