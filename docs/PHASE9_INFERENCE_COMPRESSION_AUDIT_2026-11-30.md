# Phase 9 — checkpoint-backed inference and compression audit (2026-11-30)

## Scope and baseline

Audited `main` at `1ac8c6f69cf2011fd2d6e77b2c5c8694adaade87` before changes. The repository already contained checkpoint-backed inference, deterministic greedy decoding, verified checkpoint/config/tokenizer loading, immutable versioned compression artifacts, copy-only pruning/merging/factorization, and artifact replay/restore tests.

The audit found that inference had token/context bounds but no cooperative cancellation contract and no prompt-character cap before tokenization. Phase 9 follow-up adds those controls without changing checkpoint formats or compression recipes.

## Changes in this branch

- `ultron_core/inference.py`
  - Reject prompts over 16,384 characters before tokenization.
  - Add optional event-like `cancel_event` to `generate`; check it between autoregressive forward calls.
  - Return `finish_reason="cancelled"` and truthful `model_invoked` metadata.
  - Expose request/context limits in the result and explicitly state that physical RSS/VRAM is not enforced.
- `tests/python/test_inference_pipeline.py`
  - Added prompt-bound and cancel-event contract tests.
  - Added pre-cancel and between-forward cancellation regressions.
  - Added explicit EOS termination test.
  - Existing tests already cover repeated deterministic inference, unchanged model state, malformed prompts, tokenizer/config mismatch, corrupt checkpoints, compressed artifact replay, and close/cleanup.
- `docs/INFERENCE.md`
  - Documents cooperative cancellation semantics and resource-limit caveats.

## Compression audit

Existing operations are copy-only and report their behavior: expert pruning, representative expert merging (not parameter averaging), SVD low-rank factorization, and symmetric int8 quantize/dequantize simulation. Artifact v1 records parent checkpoint identity, recipe/config, tensor-state SHA-256 and version; immutable write and corruption/version/parent mismatch tests exist. Restore replays the recipe against a compatible parent and verifies configuration/state.

**Int8 is simulated:** stored model weights remain floating point after round-trip. There is no packed-int8 storage or int8 execution backend. Logical tensor bytes and serialized artifact file bytes are reported separately; neither is RSS, device-memory usage, nor latency.

## Results and limitations

- Exact-head CI passed on `39a0577fd06a3d250b7024d258f1154cd25c0afb`, later squash-merged as `a34c5905702a722cb8c5b70dd3ee7a7bf6d80f78`.
- Node tests: run 46568828411; Python AI Core: 46568828406; Level 1 Math: 46568828438; dependency/security/frontend: 46568828443; source statistics: 46568828504; inference fixture benchmark: 46568828406 (artifact `ultron-inference-benchmark`, ID 15448119898).
- All seven checks concluded successfully. The uploaded benchmark remains a random-initialized CPU fixture; it does not provide trained-quality evidence.
- The existing Phase 6 foundation profile measured hosted CPU inference/backward smoke on random-initialized weights (see `docs/PHASE6_FOUNDATION_PROFILE_REPORT_2026-11-29.md`). It is not a trained-quality result or target-device measurement.
- No compatible trained checkpoint or frozen trained-model evaluation was available/used. Mathematical quality and compression quality preservation are **unavailable**.
- No target-device latency, long-sequence latency distribution, peak inference RSS/VRAM, or hard physical-memory cap is claimed. The new prompt/token/context caps bound logical work; they do not replace OS/container memory isolation.
- Cancellation is cooperative between forward calls. It cannot interrupt a model forward/kernel already in progress.
- No ULTRON training, optimizer step, production data generation/download, remote training, pretrained weights, external AI API, or weight publication occurred.

## Next

1. Wait for exact-head CI and inspect failures, if any.
2. Add/record a reproducible inference-only long-context benchmark with hardware/software metadata; keep trained-checkpoint quality separate.
3. Continue Phase 10 deployment and actual iPad owner acceptance, then Phase 11 SHA-pinned Actions/SBOM/license and owner-security checks.
4. Do not merge without independent review and all exact-head required checks.
