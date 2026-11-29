# Foundation model architecture and parameter budget

**Status:** architecture proposal with reproducible parameter-count implementation. Not trained or performance-validated.
**Minimum:** 60,000,000 trainable parameters (at least 60 million).
**Selected configuration:** 63,400,451 total parameters, of which 61,826,048 are trainable.

## Proposed foundation configuration

The factory `NeuroSparseConfig.foundation()` defines:

| Setting | Value |
|---|---:|
| Vocabulary size | 240 |
| Hidden width | 512 |
| Transformer blocks | 3 |
| Attention heads | 8 |
| Experts per block | 8 |
| Top-k experts/token | 2 |
| Expert expansion multiplier | 4 |
| Predictive refinement steps (max) | 3 |
| Fast-memory slots | 64 |
| Learned position table | 2,048 positions |
| Total parameter count | **63,400,451** |
| Trainable parameter count | **61,826,048** |

The config exceeds the ≥60M trainable-parameter floor. The existing small default config remains the fast CI/CPU smoke config and is not the target model.

## Parameter accounting

`count_total_parameters(config)` computes the exact total parameter count from module shapes without allocating the full model. `count_parameters(config)` counts parameters that receive gradients. The output embedding and language-model head share one weight matrix and are counted once. Fast-memory key/value/gate projections are used only in detached memory updates, so they are frozen and excluded from the trainable count; fast-memory and episodic buffers are non-parameter state and excluded from both counts.

Both formulas are regression-tested against total and `requires_grad` parameter enumeration on a small instantiated model. The foundation config is locked to 63,400,451 total / 61,826,048 trainable and checked against the ≥60M trainable floor without instantiating the large model.

## Resource estimate (FP32, theoretical minimum)

- All model weights (including frozen projections): 253,601,804 bytes (about 241.9 MiB).
- Gradients + two AdamW moment tensors for 61,826,048 trainable parameters: 741,912,576 bytes (about 707.5 MiB).
- Combined FP32 persistent state: 995,514,380 bytes (about 949.4 MiB), before activations, temporary tensors, runtime overhead, allocator fragmentation, input batches, or checkpoint serialization.
- Full 2,048-token attention can be memory- and compute-intensive. A separately measured microbatch/sequence-length plan and gradient accumulation may be required.
- A checkpoint with optimizer state may approach or exceed 1 GiB depending on serialization and state contents.

These are arithmetic estimates, not a claim that a free provider can train this model. Runtime, device memory, sequence length, precision, and checkpoint transfer must be measured before any training authorization.

## Architecture caveats

- Sparse top-k expert selection is not proof of lower end-to-end latency or FLOPs; Python dispatch overhead and dense attention remain.
- Memory/refinement/router components are experimental; no learned quality benefit is demonstrated. The non-training four-way ablation protocol and provisional retain-as-experimental decision are documented in [Phase 4 architecture ablation](PHASE4_ARCHITECTURE_ABLATION.md).
- The model forward path exposes keyword-only `use_memory` and `use_refinement` switches for same-weight comparisons; both default to enabled for compatibility. Memory writes remain disabled by default in `TrainingSettings`.
- Removing the current refiner without replacing its 6,303,744 trainable parameters would reduce the foundation to 55,522,304 trainable parameters, below the mandatory 60,000,000 floor.
- The foundation factory now binds its vocabulary size to the canonical version-1 math tokenizer (240 tokens, including reserved IDs). Regression tests assert the exact vocabulary size, total parameter count, and trainable parameter count.
- This is a next-token sequence prototype. It does not establish university-level mathematics, theorem proving, or novel formula discovery.

## Dataset integrity milestone

The generator now has deterministic prompt-disjoint train/validation/test partitioning, duplicate prompt collapse, strict manifest/row schema validation, checksum verification, and content-derived example-ID checks. This does not establish broad mathematical coverage; only the three documented generator topics are supported.

## Required before training

1. Audit tokenizer/vocabulary compatibility and special-token IDs.
2. [x] Freeze canonical task serialization schema v1 for problem, derivation, answer, and scoped verifier receipt in [PR #174](https://github.com/ultron1846-oss/ULTRON/pull/174). Its code/test revision `e5f1f86a7852e2422a89828774728d27d66fc6a9` passed Node, Python AI Core, and Level 1 Math Tooling CI. See [Task serialization schema v1](TASK_SERIALIZATION.md).
3. Create leakage-safe deterministic train/validation/test splits and evaluate generator coverage.
4. Implement bounded training with gradient accumulation, finite-loss/gradient checks, cancellation, and explicit opt-in.
5. Validate checkpoint resume equivalence, optimizer/scheduler/RNG restoration, and interrupted-save recovery.
6. Benchmark actual resource use on the selected free runtime and document quotas.
7. Complete remaining readiness phases and obtain explicit training authorization.
