# Phase 15 — learning-quality evaluation infrastructure

**Status:** infrastructure implementation candidate only. No trained checkpoint is available for a capability evaluation. This phase must not report model mastery or claim learning quality from deterministic tools, generators, random-weight smoke tests, or caller-supplied fixtures.

## Phase 15 boundary

The intended model-quality dimensions include arithmetic, algebra, geometry, calculus, probability, linear algebra, university-level reasoning, proof tasks, multi-step problems, unseen values/templates/surface forms, boundary cases, long or malformed inputs, consistency, correction behavior, confidence calibration, invalid-premise handling, hallucinated theorem/formula rates, and explanation/final-answer agreement.

Until an approved trained checkpoint exists, work is limited to deterministic fixtures, verifier contracts, scoring metrics, frozen-manifest binding, report validation, and regression tests. No model is invoked by this infrastructure.

## Existing validated infrastructure

- Phase 7 fixture suites: core generator topics and independently validated university topics; caller-supplied predictions only.
- Phase 8 integration candidate: train/validation/evaluation isolation, immutable frozen manifest v2, split-bound checkpoint metadata, leakage checks, deterministic answer-independent baselines, report schema v5, per-topic/per-difficulty accuracy, coverage, abstention, invalid output, Wilson intervals, and same-manifest report comparison.
- Exact-answer scoring does not score derivations, explanations, formal proofs, or model capability. Numeric tolerance remains opt-in and topic-limited.
- Frozen manifests fingerprint examples and references but do not detect all semantic paraphrases; independent near-duplicate and category-label review remains required.

## Phase 15 chunk 1 — confidence calibration

`evaluate_confidence_calibration` accepts a frozen benchmark SHA-256 and a complete caller-supplied map of final predictions and confidence values. Confidence is defined as the predicted final answer's probability of being exactly accepted by the bound reference verifier.

The report includes:
- answer coverage and abstentions;
- exact accuracy among answered examples and a Wilson 95% interval;
- Brier score;
- fixed-width reliability bins and expected calibration error (ECE);
- count/rate of incorrect answers reported with confidence at least 0.90;
- explicit model-invoked/training-performed false flags and limitations.

Abstentions must carry `confidence=None` and are excluded from calibration, but remain in coverage. Every non-abstaining prediction must carry a finite confidence in [0, 1]. This is a metric contract only: it does not produce model confidence or invoke a model.

## Phase 15 chunk 2 — stratified evaluation

`evaluate_stratified_predictions` adds reports by caller-provided transfer category and by fixed whitespace-word-count buckets (0–32, 33–128, and 129+ words). Each subgroup uses the existing exact-answer evaluator and is bound to the same frozen benchmark SHA-256. The sorted example-ID/category mapping receives its own SHA-256 digest, and the report records label provenance plus an explicit independent-review requirement.

The length buckets are deliberately tokenizer-independent; they are not token counts and do not imply truncation coverage. Transfer labels are not inferred from prompts or answers. Tests cover label completeness/uniqueness, invalid manifest/provenance, subgroup totals, and bucket boundaries. No model is invoked.

## Phase 15 chunk 3 — independently labeled quality fixtures

`evaluate_quality_fixture_predictions` scores caller-supplied binary judgements for invalid-premise detection and explanation/final-answer consistency against a separately hashed fixture-label set. It reports confusion matrices, coverage/abstentions, accuracy with Wilson interval, precision, recall, specificity, and F1. Both benchmark and fixture-label digests are required; label provenance is recorded and independent review remains a gate.

These are fixture metrics only. The function does not detect invalid premises or inspect explanations itself, and it does not validate formal proofs. No model is invoked.

## Phase 15 chunk 4 — evaluation report provenance binding

`bind_evaluation_report_provenance` defines a strict metadata envelope for a future approved model-only evaluation. It requires a report using scoring schema v5, a frozen benchmark digest, an explicit model-evaluated flag, training false, checkpoint/config/tokenizer/task-serialization SHA-256 digests, canonical inference settings, runtime metadata, and tools disabled. It hashes the report and metadata fields to produce a reproducible binding.

This is a report-contract utility, not a checkpoint loader. It explicitly marks checkpoint artifact bytes as not verified; a future loader must verify file integrity and compatibility before evaluation. The function does not invoke ULTRON or authorize a model run.

## Phase 15 chunk 5 — paired stratified regression comparison

`compare_stratified_evaluation_reports` compares reference/candidate stratified reports only when benchmark digest, transfer-label digest, word-count definition, and bucket definitions match. It uses the existing schema-v5 report comparator for overall, per-transfer-category, and per-word-bucket deltas, and aggregates regression flags. It does not claim statistical significance or perform checkpoint selection.

Tests cover identical reports, deliberately degraded caller-supplied answers, overall/category/length-bucket regression flags, and incompatible benchmark or label bindings. No model is invoked.

## Remaining infrastructure gaps

4. Require manual/independent review of semantic near-duplicates and all curator-supplied transfer labels before any final test is used.
5. Keep the final evaluation split out of model selection, prompt tuning, threshold tuning, and calibration fitting.

## Model evaluation gate

A future model-only run requires an owner-approved trained checkpoint, verified checkpoint integrity, exact tokenizer/config compatibility, a frozen evaluation manifest, deterministic inference settings, no command-tool context, and a recorded runtime. Tool-assisted scores must be separate.

**No training, optimizer step, model evaluation, production corpus generation/download, remote execution, external AI API, or Supabase mutation is authorized by this document.** Phase 17 final acceptance testing remains deferred to the user.
