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


## Phase 15 chunk 2 — frozen calibration strata

The new evaluate_stratified_confidence_calibration function adds two reporting dimensions to the chunk 1 calibration contract:

- **Transfer category:** every evaluation ID must have exactly one non-empty caller-supplied category label. The label map must be independently reviewed and frozen. The function requires a caller-supplied SHA-256 of the canonical sorted ID-to-label JSON mapping and verifies it; store that digest alongside the benchmark manifest digest so category assignments are part of the frozen evaluation contract.
- **Input-length bucket:** deterministic Unicode character-count buckets using caller-specified, strictly increasing positive edges. This is explicitly not tokenizer token length and does not load a tokenizer.

The function first validates the complete prediction map and benchmark digest through the aggregate calibration evaluator, verifies the category-map SHA-256, then emits aggregate, per-category, and per-character-length calibration reports. Every report includes the benchmark digest, and the stratified report includes the category-map digest. Each non-empty stratum retains the same benchmark SHA-256 and reports coverage, exact accuracy, Brier score, ECE/reliability bins, and high-confidence error rate. It records model_invoked=false and training_performed=false.

Small strata can have noisy estimates. These metrics are descriptive; do not use the final evaluation split to select prompts, thresholds, calibration, or model checkpoints. The new fixture tests exercise complete category binding, digest propagation, and stratum count conservation.


## Phase 15 chunk 3 — reviewed reasoning-quality fixtures

The evaluate_reasoning_quality_fixtures helper scores only independently reviewed fixture records. Each record provides the gold invalid-premise label, a caller-supplied detector outcome (or abstention), an independently reviewed explanation/final-answer agreement label (or unrated), and an explicit review flag. The full record mapping is canonicalized and verified against a required fixture SHA-256; the report is also bound to the benchmark manifest SHA-256.

The report includes invalid-premise detection confusion counts, answered coverage, precision, recall, F1, and explanation/final-answer agreement rate. It does not inspect explanation text, run a detector, or establish mathematical correctness or proof validity. Fixture labels must be frozen and independently reviewed before any model selection; final evaluation remains separate.


## Phase 15 chunk 4 — checkpoint-to-report provenance envelope

The bind_evaluation_report_provenance helper accepts a completed schema-v5 report marked model_evaluated=true and training_performed=false, then returns a deterministic provenance envelope. It requires SHA-256 digests for the checkpoint, model configuration, tokenizer, task serialization, inference settings, and frozen benchmark; it also records runtime, device, and tools_enabled=false. It hashes the canonical JSON report.

This helper does not load or verify checkpoint bytes, inspect runtime logs, or run inference. The artifact digests and runtime/device values must be collected from the actual approved run and independently checked. The helper itself performs no model invocation or training and does not authorize evaluation.


## Phase 15 chunk 5 — paired same-manifest checkpoint regression

`evaluate_predictions_by_transfer_category` produces exact-answer reports for each independently frozen transfer category, bound to the benchmark digest and category-map digest. It requires a complete caller-supplied prediction map and records a canonical prediction-map SHA-256.

`compare_paired_checkpoint_reports` compares two completed schema-v5 reports only when the frozen benchmark, scoring contract, and sample counts match. It verifies each report against its checkpoint provenance envelope, requires distinct checkpoint digests, and compares per-topic, per-difficulty, and per-transfer-category exact/accepted accuracy. A configurable minimum regression threshold (default 2 percentage points) flags material regressions; smaller negative deltas remain visible in the detailed comparison.

This is report comparison only: no checkpoint is loaded, no inference is run, and no statistical significance is implied. The same final evaluation split must not be used for checkpoint selection or tuning. Phase 17 acceptance remains deferred to the user.


## Phase 15 chunk 6 — final-split usage policy guard

`validate_final_evaluation_usage_policy` validates declared manifest metadata for the final evaluation split: frozen manifest SHA-256, completed semantic-duplicate and transfer-label review, leakage audit, and at least one independent reviewer. It also requires a reporting-only usage record with training, model/checkpoint selection, prompt/threshold tuning, and calibration-fitting flags all false.

This is a fail-closed metadata contract, not proof of reviewer identity or external behavior. Store the immutable manifest and usage record with the report. The final split remains for reporting only; do not use it for model selection or tuning.


## Phase 15 infrastructure status — updated 2026-12-02

**Implementation scope:** chunks 1–6 are present in PRs #251–#256, rooted at Phase 8 integration PR #250. These deliver deterministic scoring/calibration contracts, category/length stratification, reviewed fixture metrics, report provenance, paired regression reporting, and a final-split usage policy guard.

**Integration status:** PRs #250–#260 merged into `main` on 2026-12-02 by repository-owner instruction, with every final-head check run showing passing; PR #261 consolidated the series with the bounded exact-rational tooling. Independent review submissions remain absent for the stack. (As of 2026-12-01 the stack was still unmerged; that earlier gate statement is superseded.)

**Not complete as a model-quality phase:** no trained checkpoint is approved, no ULTRON model evaluation has been run, and no result establishes learning quality or Math 55 capability. The final evaluation split has not been consumed. The code-level policy guard cannot prove reviewer identity or audit external tuning behavior.

Phase 17 acceptance tests remain user-deferred. Training and production corpus generation remain unauthorized.
