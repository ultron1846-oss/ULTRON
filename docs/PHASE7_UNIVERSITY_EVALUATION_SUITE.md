# Phase 7 — University evaluation fixture suite v1

**Scope:** deterministic evaluation-fixture and exact canonical-answer scoring infrastructure. This is not a model benchmark, a training corpus, or evidence of mathematical capability.

## Coverage

The committed university registry contains **218 curriculum topics**:
- 73 have a generator;
- 67 have committed independent-validation evidence;
- 0 are marked benchmarked;
- 0 are marked mastered.

The combined project registry contains 75 independently validated entries (the 67 university topics plus 8 core topics). These status fields remain distinct: independent exercise validation does not establish model benchmark performance or mastery.

## API

Use `tools.math_generators.university.evaluation_suite`:

- `independently_validated_university_topics()` returns the sorted topic allowlist backed by the university registry and validation manifest.
- `build_independently_validated_university_suite(seed, benchmark_revision, examples_per_topic=1, difficulty=1, topics=None)` builds a deterministic in-memory suite. The default is one fixture for each of the 67 validated topics. The count is bounded to 1–10 examples per topic; difficulty is 1–5; seed range is bounded.
- `verify_independently_validated_university_suite(suite, benchmark_revision=...)` regenerates the examples and compares their canonical content and manifest fingerprint.
- `score_university_predictions(examples, predictions)` scores a caller-supplied prediction map with exact canonical answer-string matching.

Catalog topic IDs can differ from generator topic names (for example, `Bayes_theorem` maps to `probability_theory`). Each returned envelope retains both names and receives a unique evaluation ID, preventing catalog/generator alias collisions.\n\nUse a 40- or 64-character lowercase SHA revision for `benchmark_revision`; do not use a mutable branch name. The manifest binds the registry and validation-manifest digests, per-example IDs, topic/seed/difficulty, exact-answer and problem hashes, and the committed validation-evidence references. Problem hashing preserves exact Python `Fraction` values as numerator/denominator pairs in canonical JSON. Raw prompts and answers are returned only in the in-memory examples, not embedded in the manifest.

## Validation and limits

The suite calls the deterministic university generator and its verifier. Some topic-level `verify` implementations use deterministic replay; the independent mathematical checks remain the separate tests referenced by the validation manifest. Binding an evidence reference does not rerun that test at suite-build time.

Scoring is intentionally conservative:
- only exact canonical answer strings (after trimming outer whitespace) are accepted;
- symbolic equivalence, natural-language interpretation, and proof checking are not performed;
- model invocation is false; predictions must be supplied by the caller;
- no tool use, training, optimizer update, or corpus write occurs.

This PR does **not** mark any registry topic as benchmarked or mastered.

## Remaining Phase 7 work

1. Curate frozen train/validation/final-test collections and complete semantic near-duplicate review.
2. Add topic-specific independent answer parsers/equivalence checkers where canonical strings are too strict.
3. Run model-only evaluation only with an approved checkpoint and frozen benchmark; report tool-assisted results separately.
4. Record approved-runtime hardware/software, latency, peak memory and FLOPs where available.
5. Keep all trained-model capability claims blocked until those gates are satisfied.
