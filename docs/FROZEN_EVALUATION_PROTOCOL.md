# Frozen math evaluation protocol v2

**Scope:** deterministic evaluation fixtures, immutable leakage-checked manifests, and scoring infrastructure only. This document describes engineering evidence, not model results.

## 1. Deterministic task suite

Use `build_deterministic_math_task_suite(seed=..., examples_per_topic=...)` to build a bounded in-memory fixture suite from existing ULTRON generators. The default suite covers the eight currently supported exact generator topics. `examples_per_topic` is bounded from 1 to 100, so a single call returns no more than 800 examples.

The suite binds sorted example IDs, topic coverage, generator versions, seed, and per-topic count into a SHA-256 manifest. Each reference is independently checked by the documented exact validator. The suite writes no corpus and does not add examples to a training split.

## 2. Immutable train/validation/final-evaluation manifest

Use `build_frozen_evaluation_manifest(train_examples, validation_examples, evaluation_examples, ...)` before model-quality evaluation.

- Require non-empty, semantically checked examples in all three splits.
- Require an immutable 40- or 64-character commit SHA as `benchmark_revision`; mutable branch names are rejected.
- Reject reused example IDs, normalized prompts, exact generator ingredients, and generator stream seeds across splits. The ingredient hash binds generator version, topic, difficulty, seed, index, and generation parameters; the seed hash additionally detects a shared generator stream even when row indices differ.
- Require exactly one curator-supplied transfer category for each final evaluation example. Unseen-concept claims are checked against train plus validation.
- Fingerprint the source revision, example IDs, topic/difficulty, reference-answer hashes, generation hashes, concept annotations, categories, and concept-registry digest. Raw prompts and reference answers are not copied into the manifest.

Persist with `write_frozen_evaluation_manifest(path, manifest)` and load with `load_frozen_evaluation_manifest(path)`. The path is create-once: repeating identical bytes is idempotent; changed content is rejected and requires a new versioned path. The loader checks the canonical SHA-256. Use `verify_frozen_evaluation_manifest` with the original source examples to verify that the saved manifest corresponds to the supplied source collections.

**Limits:** hash isolation detects exact prompt and generation provenance reuse, not every semantic paraphrase. Human/independent near-duplicate review and curator label review remain mandatory. A digest binds content; it does not prove that curators were correct.

## 3. Training sampler and checkpoint isolation

The verified dataset loader tags train, validation, and test loaders separately. The training controller rejects non-train tags. When using verified preflight, both the loader and its dataset must be tagged `train`, and their dataset and split-manifest hashes must match the preflight report.

The initial/resumable data cursor stores `dataset_manifest_sha256` and `split_manifest_sha256`. Checkpoint payloads and metadata sidecars preserve both values. Use `load_checkpoint(..., expected_dataset_manifest_sha256=..., expected_split_manifest_sha256=...)`; a missing or mismatched split digest is rejected before model, optimizer, scheduler, or RNG state is restored. Legacy checkpoints without a split digest cannot resume against a split-bound preflight.

## 4. Answer-independent baselines

Use `build_deterministic_evaluation_baselines(examples, seed=..., benchmark_manifest_sha256=...)` to create:
- `always_abstain`;
- `constant_zero`;
- `seeded_random_output`, selected from a fixed small output vocabulary.

Prediction generation reads sorted example IDs only. It does not inspect prompts, reference answers, generator outputs, or model weights. The helper then scores each prediction map through the standard reference validator and returns those reports under `reports`; pass the frozen manifest's SHA-256 to bind every report to the benchmark. The random-output baseline is a deliberately naive sanity comparator, not a calibrated probability model.

## 5. Scoring report schema v5

`evaluate_predictions` returns scoring version `ultron_exact_answer_scoring_v5`, the optional frozen benchmark SHA-256, and topic- and difficulty-level counts and scores, including attempted/answered/abstained/invalid/incorrect cases, exact correctness, opt-in numeric tolerance, and per-topic/per-difficulty accuracy. It reports 95% Wilson score intervals when the denominator is non-zero and explicit total/excluded/unsupported sample counts.

Exact correctness remains distinct from tolerance-accepted correctness. Tolerances remain opt-in. The report explicitly states that no model was evaluated and training was not performed.

`compare_evaluation_reports(reference, candidate)` computes overall/topic/difficulty metric deltas and flags exact/accepted accuracy regressions. It refuses to compare reports with different benchmark hashes, scoring versions, sample totals, topic/difficulty groups, or tolerance settings. This is a reproducibility guard, not a significance test.

Current scorer limitations are explicit:
- no partial-credit or derivation scoring;
- no confidence calibration (prediction inputs provide no confidence values);
- no formal proof checker or proof acceptance score;
- no reasoning-trace scoring.

Malformed and unsupported outputs are classified separately from correct answers. The evaluator rejects invalid reference examples instead of silently excluding them; within the supported fixture set, the report therefore records zero exclusions and zero unsupported examples.

## 6. Release requirements and claim discipline

Before reporting learned-model performance:
- provide a compatible trained checkpoint and preserve its checkpoint hash;
- freeze the model/tokenizer/task contract and benchmark revision;
- verify the three-way manifest and preserve its hash with the run;
- complete semantic near-duplicate review and independent reference/category review;
- keep final evaluation data out of training, model selection, and threshold tuning;
- run model-only evaluation with tool access disabled; report tool-assisted metrics separately;
- report baselines, topic/difficulty metrics, confidence intervals, exclusions, unsupported cases, hardware, runtime, and software versions.

No valid trained checkpoint or owner-curated final benchmark is currently available. Synthetic fixtures, baselines, preflight checks, and caller-supplied answer maps do not establish model accuracy, generalization, mathematical mastery, or reasoning capability.
