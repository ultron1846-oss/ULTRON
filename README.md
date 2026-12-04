# ULTRON — Mathematics Intelligence Workspace

## License and model weights

**ULTRON is open source under the [MIT License](LICENSE).** You may use, modify, and redistribute
the code and any published weights, provided the copyright notice is kept.

**Model weights are published by owner decision.** When a `GITHUB_TOKEN` secret is configured, the
training notebook publishes each checkpoint to the rolling, public GitHub release `brain-latest`
(`tools/publish_checkpoint_to_github.py`). Anyone can download those assets. Set
`PUBLISH_TO_GITHUB = False` in the notebook to opt out. This supersedes the earlier
"no weight publication" statements, which describe the state of the project at the time they
were written.

The same checkpoint can be packaged as a Hugging Face model repository
(`tools/publish_checkpoint_to_hugging_face.py`): weights as safetensors, a config that
records the exact architecture, full provenance, and a model card that states how many
training steps were actually recorded. Building the folder needs no network or
credential; uploading needs `HF_TOKEN` and is refused-with-a-warning if the repository
would be public. See [docs/HUGGING_FACE_MODEL_PUBLISH.md](docs/HUGGING_FACE_MODEL_PUBLISH.md).

The public website still ships no weights: it runs the deterministic math engine only, and its
`MODEL TRAINING DISABLED` status remains accurate.

## Current handoff — Phase 14 readiness gate (2026-12-01)

Phase 13 free-runtime feasibility documentation is merged in [PR #247](https://github.com/ultron1846-oss/ULTRON/pull/247) as `7e10fe32b11b5cb85b28024a8b20a98b56e08f3d`. All five workflow runs for exact tested head `80f948861a4b9aee61d14751a4c719b3aaf52be9` passed. Phase 12's read-only backend/owner audit is merged in [PR #246](https://github.com/ultron1846-oss/ULTRON/pull/246).

**Phase 14 readiness decision: NOT READY for training or trained-model release.** The consolidated blocker list is in [the Phase 14 readiness gate report](docs/PHASE14_READINESS_GATE_2026-12-01.md).

- Phase 12 audit and Phase 13 provider research are complete as repository deliverables; owner configuration/decommissioning and runtime acceptance are still pending.
- Colab is only a conditional interactive-notebook candidate. No runtime was launched or tested by this work.
- Actual iPad Safari acceptance, runtime resources/checkpoint restore/no-billing verification, Supabase owner decisions, secret scanning/push protection, license/SBOM review, and trained-checkpoint held-out evaluation remain incomplete.
- Phase 8 PR #239 was merged only into its phase7 base branch, not `main`; Phase 8 mainline integration subsequently landed via PR #250, which merged into `main` on 2026-12-02. See the Phase 14 report for the readiness gate.
- Post-gate verification hardening merged on 2026-12-02: [PR #261](https://github.com/ultron1846-oss/ULTRON/pull/261) (Phase 15 evaluation infrastructure), [PR #262](https://github.com/ultron1846-oss/ULTRON/pull/262)/[#263](https://github.com/ultron1846-oss/ULTRON/pull/263) (bounded untrusted rational parsing at every conversion site, torch-free lazy package boundary, provenance/Wilson guards), [PR #264](https://github.com/ultron1846-oss/ULTRON/pull/264) (parser boundary/adversarial tests, cross-family provenance test, statistics recurrence guard), [PR #265](https://github.com/ultron1846-oss/ULTRON/pull/265) (immutable commit-SHA pins for all GitHub Actions), and [PR #266](https://github.com/ultron1846-oss/ULTRON/pull/266) (owner-notebook trainer-wiring status correction). Every PR-head and post-merge check passed; the readiness decision above is unchanged.
- Phase 17 final acceptance tests are deferred by the owner. Phase 18 has no defined objective.
- No ULTRON training, optimizer step, production corpus generation/download, remote training, external AI API, Supabase mutation, or model-weight publication occurred. Training requires separate explicit authorization.

## Phase 9–11 validation record — 2026-12-01 (historical)

Phase 9 inference cancellation/resource bounds were merged in PR [#241](https://github.com/ultron1846-oss/ULTRON/pull/241) as `a34c5905702a722cb8c5b70dd3ee7a7bf6d80f78`. All seven exact-head checks passed. The benchmark artifact is `ultron-inference-benchmark` (ID `15448119898`) and uses random-initialized CPU fixture weights; it is not trained-quality or iPad performance evidence. Cancellation cannot interrupt an in-flight forward call, and logical bounds do not enforce physical RSS/VRAM.

Phase 10 system review/security-document correction was merged in PR [#242](https://github.com/ultron1846-oss/ULTRON/pull/242) as `797978e4284c4a674263cc7f881dacd07d7c583d`; all six exact-head checks passed. Owner acceptance items remain.

Phase 11 final validation was merged in PR [#244](https://github.com/ultron1846-oss/ULTRON/pull/244) as `b59225bbe8f8259497704150e6244411e0647064`. All six exact-head workflows passed on tested head `1d702adf4a0d00b53e1e6931d484ab7fbbde6559`. The detailed evidence and current readiness decision are in [the Phase 11 final validation report](docs/PHASE11_FINAL_VALIDATION_2026-12-01.md).

**Current decision: training is not approved.** Remaining owner actions include iPad Safari testing, live Supabase/provider review, project license and SBOM review, secret scanning/push protection, and trained-checkpoint held-out evaluation. No ULTRON training, optimizer step, production corpus generation/download, remote training, external AI API, Supabase mutation, or model-weight publication occurred in Phases 9–11.

## Phase 12 — backend/owner audit completed (read-only)

The Phase 12 audit report is merged in [PR #246](https://github.com/ultron1846-oss/ULTRON/pull/246). The review found retired pairing infrastructure (the active `device-control` handler returns HTTP 410), three empty RLS-protected legacy tables, current Supabase advisor findings, and a legacy owner diagnostic action pointing to a missing workflow. No live backend mutation was made. Phase 12's audit deliverable is complete; owner-only cleanup and acceptance remain tracked in [the review](docs/PHASE12_BACKEND_OWNER_REVIEW_2026-12-01.md).

## Phase 13 — free-runtime feasibility completed (research only)

The official-provider terms recheck is merged in [PR #247](https://github.com/ultron1846-oss/ULTRON/pull/247); see [the Phase 13 runtime feasibility report](docs/PHASE13_RUNTIME_FEASIBILITY_2026-12-01.md). Colab remains a conditional interactive-notebook candidate, and Hugging Face ZeroGPU is auxiliary only. No runtime was opened, connected, or launched.

Phase 14 readiness gate is active. Training remains **not authorized**; owner runtime acceptance and the other blockers in [the Phase 14 report](docs/PHASE14_READINESS_GATE_2026-12-01.md) must be resolved before any separate authorization.




The bounded training controller now also handles a pre-update `MemoryError` or CUDA out-of-memory exception by restoring a resumable sampler to its last committed cursor before re-raising. An OOM while `optimizer.step()` or `scheduler.step()` is in progress is explicitly treated as ambiguous; the sampler is not rewound, and recovery must start from the last verified checkpoint. This distinction prevents replaying a batch against potentially partially updated weights.

## Disk-space guard follow-up — Phase 7 candidate

The Phase 7 branch adds an opt-in, path-scoped `RuntimeDiskMonitor`. It samples filesystem free bytes at startup, immediately before optimizer updates, and after checkpoint callbacks; a reserve breach stops before the next optimizer update and records the disk sample summary. Exact-head PR #238 checks passed on `f542d73d57f912449b143804c4b068b899c7d1dd`. This remains sampled best-effort monitoring, not a disk reservation or a guarantee that an in-progress checkpoint write can be preempted. PR #238 was merged into `main` on 2026-11-30; no independent review is recorded for it.

## Phase 7 bounded answer equivalence — PR #237

The university evaluation scorer now has an opt-in `equivalence_mode="bounded"` in addition to its unchanged exact-string default. Bounded mode supports exact rational-value comparison and polynomial normalization through ULTRON's typed MathParser/Polynomial IR, with strict source, token, nesting, degree, term, exponent, and coefficient limits. Equation normalization is supported up to a non-zero rational scalar.

Unsupported expressions are reported as unverifiable, not guessed incorrect. The implementation uses no `eval`/`exec`, external symbolic engine, model invocation, or training. Full symbolic equivalence and independent proof-checker acceptance remain pending. See [the answer-equivalence guide](docs/PHASE7_ANSWER_EQUIVALENCE.md).

## Phase 7 grade-band prerequisite graph — PR #236

PR #236 adds a curated, acyclic prerequisite graph for **45 generator topics** across the Grade 1–4, Grade 5–8, and Grade 8–12 registries. Namespaced IDs preserve distinctions between repeated topic names; the graph is validated for exact coverage, unknown edges, self-edges, duplicates, and cycles. Use `load_grade_band_prerequisites()` and `prerequisite_closure(topic)`.

This is a starting curriculum sequence, not an official universal order or mastery result. The map covers current generator topics only; non-generator school topics remain unmapped. See [the grade-band prerequisite guide](docs/GRADE_BAND_PREREQUISITES.md).

## Phase 7 evaluation suite — 2026-11-30

PR #235 adds an evaluation-only fixture suite for **67 of 218 university curriculum topics** with committed independent-validation evidence. It uses deterministic synthetic examples, a frozen revision hash, registry/evidence fingerprints, replay verification, and caller-supplied exact canonical answer scoring. The registry still reports **0 topics benchmarked and 0 mastered**; this is not a model capability result.

See [the Phase 7 suite report](docs/PHASE7_UNIVERSITY_EVALUATION_SUITE.md). Remaining work includes owner-curated frozen splits, semantic near-duplicate review, topic-specific answer equivalence/proof checking, and approved-checkpoint model-only evaluation. Training remains disabled.

## Website Code Statistics — 2026-11-30

The read-only **Code Statistics** page is implemented in PR [#234](https://github.com/ultron1846-oss/ULTRON/pull/234). Its committed, CI-verified snapshot reports **40,875 source lines across 237 tracked source files**: **36,445 code lines**, **274 full-line comments**, and **4,156 blank lines**.

Language totals: Python **37,064**; JavaScript **3,450**; TypeScript **255**; HTML **74**; CSS **32**. Python breakdown: **32,933 code**, **245 comments**, **3,886 blank** lines. Language subtotals sum to the repository total. The tracked TypeScript compiler output `math-engine.js` is excluded. Comment/code classification uses a line-oriented heuristic, not a full parser.

The page loads the same-origin `code-stats.json` file; it does not call GitHub's API, require an account, or access account-specific data. See [docs/CODE_STATISTICS.md](docs/CODE_STATISTICS.md) for inclusion/exclusion and counting rules.

Regenerate after source changes with `npm run code:stats`; verify with `npm run code:stats:check`. `npm test` includes snapshot integrity validation.

**Status snapshot: 2026-11-29**

## Latest tokenizer follow-up — 2026-11-29

**PR:** [#232 — harden tokenizer contract and benchmark numeric representations](https://github.com/ultron1846-oss/ULTRON/pull/232)  
**Code/test head validated:** `8feec99fb61a9974b636f7fc60359f4c80351922`  
**Status:** PR #232 merged as `53bf640bcdcb83231ae93612f4fa46160cc972da`; exact code/test head `691394cfd31a18d48dd8419bf64c9cc97747cc39` passed all five workflows. The merge did not change tokenizer v1 IDs or checkpoint compatibility.

- Canonical tokenizer v1 remains 240 entries; IDs and existing checkpoint compatibility are unchanged.
- Hardened vocabulary immutability, read-only tokenizer binding, and strict boolean BOS/EOS/decode flags.
- Added 16-fixture representation experiment: 387 source characters; v1 = 355 tokens; fixed two-digit candidate = 282 tokens (**20.56% fewer**) with hypothetical 340-token v2 vocabulary. Whole-literal candidate = 225 tokens but unbounded by design; structured AST input remains unbenchmarked because no canonical parser/serializer exists.
- Hosted CPU trie/reference benchmark: median 0.119 ms / 0.900 ms (**7.55×** for 112 characters / 91 tokens; 3 warmups, 12 repetitions). This is not an iPad/target-device benchmark or learned-quality result.
- Exact code/test-head CI: Node #1046 (run `46339631294`); Python AI Core #997 (run `46339631283`, **840 tests in 113.652 s**, non-training ablation and CPU smoke); Level 1 #514 (run `46339631278`, 5,000 randomized cases); Security/dependency #148 (run `46339631279`); Phase 1 benchmark #13 (run `46339631303`, artifact `15342140182`).

See [the tokenizer representation report](docs/PHASE5_TOKENIZER_REPRESENTATION_REPORT_2026-11-29.md). No model invocation, training, optimizer step, production corpus generation/download, or remote job occurred. The changes are merged; follow-up documentation edits are recorded on main.

ULTRON is an independent mathematics-learning and reasoning project. Its deterministic tools, generators, and model architecture are development infrastructure—not evidence of a trained general-purpose mathematics model.

## Current engineering handoff — 2026-11-29: Phase 4 architecture ablation

**Phase status (updated 2026-11-29):** the Phase 3 dataset-engineering implementation in [PR #220 — Bound dataset generation, indexing and quality audits](https://github.com/ultron1846-oss/ULTRON/pull/220) was merged into `main` as `b5cfd02d5cb67deccc0d84b29427eac6d6b2086c`. The implementation and regression-test milestone is complete and integrated. Production-data acceptance remains incomplete; see the limitations below.

- Repository: `ultron1846-oss/ULTRON`
- Final PR head: `345d08ccaf89bddc565b86a7fb5187672f63c130`.
- PR merge commit: `b5cfd02d5cb67deccc0d84b29427eac6d6b2086c`.
- Exact final-head Node, Python AI Core and Level 1 workflows passed; the final PR report records 716 Python tests plus CPU forward/backward smoke and 5 Level 1 tests (including 5,000 randomized cases).
- PR #220 is closed as merged; the prior branch-candidate and review-gate notes below are historical.

### Phase 4 — architecture and model sizing

PR [#228](https://github.com/ultron1846-oss/ULTRON/pull/228) merged into `main` as `f161f82c2a7cf2d1cc8a77400bb72b8bda260ce3`; exact tested head: `0287f3ea530e9f7159a169e8044b55f56c6db994`. It adds keyword-only `use_memory` and `use_refinement` switches without changing defaults or checkpoint parameter names, a deterministic inference-only four-way ablation harness, regression tests, and a Python CI benchmark step. See [docs/PHASE4_ARCHITECTURE_ABLATION.md](docs/PHASE4_ARCHITECTURE_ABLATION.md).

**Exact-head validation (all passed):**

- [Python AI Core #46231497336](https://github.com/ultron1846-oss/ULTRON/actions/runs/46231497336): **829 tests passed in 74.753 seconds**, ablation smoke passed, and CPU forward/backward smoke passed.
- [Node Tests #46231497303](https://github.com/ultron1846-oss/ULTRON/actions/runs/46231497303): passed.
- [Level 1 Math Tooling #46231497277](https://github.com/ultron1846-oss/ULTRON/actions/runs/46231497277): passed, including 5,000 randomized cases.
- [Security and dependency audit #46231497270](https://github.com/ultron1846-oss/ULTRON/actions/runs/46231497270): passed.

**CI ablation snapshot:** GitHub-hosted CPU, Python 3.11.18, PyTorch 2.15.0+cpu; random-initialized 1,845,762-parameter smoke model, batch 2, sequence 16, 2 warmups and 8 measured iterations. Median latency: full 2.994 ms; no-memory 2.778 ms; no-refinement 2.223 ms; neither 1.979 ms. Empty memory was an exact no-op; model state was unchanged; optimizer steps were zero. These small-fixture timings are not a robust hardware comparison and do not measure mathematics quality.

**Architecture decision:** retain memory and refinement as experimental components in the candidate architecture; keep memory writes disabled by default. This is not evidence of learned benefit: the ablation used random-initialized weights and synthetic inputs/state only. Removing the refiner without replacement would violate the foundation's 60M trainable-parameter minimum. A trained-checkpoint paired evaluation remains required before a quality-based promotion/removal decision. No ULTRON training or optimizer step occurred.


### Phase 5 — data-origin integrity hardening (PR #229; merged)

PR [#229](https://github.com/ultron1846-oss/ULTRON/pull/229) merged to `main` as `3cde3001032a89cd678be41b3a7665d83826c4e6`. Exact tested head: `8b34e5e138b8ba4a279eb932e1d1092ccb76e928`.

- The core JSONL schema-v1 writer and verifier share a lazy deterministic generator iterator. The writer rejects a supplied row unless it matches the next ULTRON-generated row; the verifier reconstructs the stream from the manifest seed, row count, and ordered topic list and compares each parsed row.
- Replay compares every row field, including provenance, index and order. Recomputing the JSONL SHA-256 and editing the sidecar cannot legitimize a changed row.
- Replay keeps one expected row at a time. Dataset integrity fixtures and the Phase 1 benchmark now use rows emitted by ULTRON's own generator/writer; disk-backed stress assertions account for prompt-group de-duplication.
- Regression coverage rejects an imported/relabelled row at write time and rejects modified provenance after the JSONL digest and sidecar are recalculated. The quality-audit mutation test now edits a real generated prompt while keeping the row structurally valid.
- Exact-head CI passed all four required workflows: Node Tests #1028 (run `46236319080`), Python AI Core #979 (run `46236319090`), Level 1 Math Tooling #496 (run `46236319097`; includes 5,000 randomized cases), and Security/dependency #130 (run `46236319054`). Python AI Core passed **831 tests in 85.101 seconds**, followed by the inference-only architecture ablation and CPU forward/backward smoke.
- The temporary 12,000-row synthetic disk-backed benchmark selected 9,914 unique prompts. On that hosted runner it recorded a 9.046 s index build, 24,203 selected rows/s sequential scan, 0.0653 ms median / 0.0812 ms p95 random access, 5,156,780-byte snapshot, 5,218,304-byte SQLite index, and 33,578,246-byte Python allocation peak. Environment: Python 3.11.18, SQLite 3.46.1, GitHub-hosted Linux x86_64. These are a synthetic CI stress measurement, not production-corpus or target-device performance claims.
- The guard proves deterministic reconstructibility under the current generator implementation; it is not a cryptographic signature, does not authenticate who ran it, and does not establish cross-Python-version byte reproducibility.

No production corpus was generated/downloaded, no ULTRON weights were trained or updated, and no optimizer step or remote job was run. The stress data was temporary test-only output.


### Phase 5 — bounded Chinese remainder generator (PR #230; merged)

PR [#230](https://github.com/ultron1846-oss/ULTRON/pull/230) merged to `main` as `a04953845d042523245a8670063d1a49c59ec83f`. Its exact tested head was `c495621c0df013355c2aaf43de20fa12593a559c`.

- Added the bounded `Chinese_remainder_theorem` family: two congruences at difficulties 1–2 and three at difficulties 3–5, drawn from pairwise-coprime prime moduli no larger than 23. The generator samples a hidden least-nonnegative solution and derives residues.
- Its independent verifier checks strict types, allowed moduli, ranges, pairwise coprimality, combined modulus, and reconstructs the least nonnegative representative using the CRT modular-inverse formula. Full problem-object canonical comparison rejects tampering.
- Added 500 deterministic seed/difficulty checks, negative/extreme seed checks, sampled exhaustive uniqueness checks, malformed/tamper rejection, and synchronized curriculum, validation-manifest, university-registry, and combined-registry entries.
- Exact-head CI passed all four required workflows: Node Tests #1034 (run `46237209051`), Python AI Core #985 (run `46237209093`), Level 1 Math Tooling #502 (run `46237209021`; includes 5,000 randomized cases), and Security/dependency #136 (run `46237209071`). Python AI Core passed **834 tests in 73.111 seconds**, followed by the inference-only architecture ablation and CPU forward/backward smoke. The smoke explicitly performed no optimizer step.
- Coverage after merge: University curriculum **72/218 generator-available**, **146** catalogued without a generator; combined registry **125/271 generator-available**, **74 independently validated**. The CRT topic remains `generator_available_not_mastered`, `not_benchmarked`, and `not_mastered`. Total benchmarks and mastered topics remain **0**.
- This is a narrow synthetic exercise family, not generalized CRT or general number-theory competence. Composite moduli, non-coprime systems, inconsistent systems, and arbitrary symbolic inputs remain out of scope.

No production dataset was generated or downloaded. No ULTRON weights were trained or updated; no optimizer step or remote training job was run. See [the Phase 5 CRT design note](docs/PHASE5_CRT_GENERATOR.md).
### Phase 5 — bounded permutations and combinations (PR #231; merged)

PR [#231](https://github.com/ultron1846-oss/ULTRON/pull/231) merged to `main` as `a82efcaf0183c374a184433ca408f3d039ef8a8d`. Exact tested head: `483c7c073b8ff1daa795cb685c0c93893e6ef364`.

- Added exact ordered selections (`nPr`) and unordered selections (`nCr`) with `2 ≤ n ≤ min(20, 4d + 4)` and `0 ≤ r ≤ n`. The verifier uses multiplicative recurrences separate from the generator's factorial path.
- Added 500 deterministic seeded samples, independent factorial cross-checks, direct enumeration for small populations, empty/full selection coverage, negative/extreme seed replay, and malformed/tamper rejection. The family remains separate from the multiplication-principle `counting_principles` topic.
- Exact-head CI passed Node Tests #1041 (`46240263393`), Python AI Core #992 (`46240263485`; **837 tests in 86.083 seconds**, non-training architecture ablation and CPU forward/backward smoke), Level 1 Math Tooling #509 (`46240263420`; 5,000 randomized cases), and Security/dependency #143 (`46240263397`).
- After merge, university coverage is **73/218 generator-available** (145 not implemented); combined coverage is **126/271 generator-available**, **75 independently validated**. Benchmarks and mastered topics remain 0; the topic is `generator_available_not_mastered`, `not_benchmarked`, and `not_mastered`.
- See [the design note](docs/PHASE5_PERMUTATIONS_COMBINATIONS.md).

Phase 5 remains in progress: independent exact validators are required for each further generator family; production-corpus acceptance still needs an existing owner-supplied dataset and a read-only audit; semantic-equivalence candidates, prerequisite/concept binding, and rejected-input/adversarial review remain open. See [the generation contract](docs/DATASET_GENERATION_CONTRACT.md), [the quality protocol](docs/DATASET_QUALITY_PROTOCOL.md), and [the pre-training readiness checklist](docs/PRETRAINING_READINESS.md).

### Phase 3 quality-audit follow-up (PR #227; merged)

PR [#227](https://github.com/ultron1846-oss/ULTRON/pull/227) merged to `main` as `3312e19e3b5cb99454721ce445adb043f30d1abd`. Its exact tested head was `403432c3943c6fa35e607c77043428ef0b8fa308`.

- Added bounded exact task-equivalence candidate detection for commutative integer/rational arithmetic, scalar-normalized linear equations, derivative tasks differing only by an additive source-polynomial constant, row-reordered/row-scaled 2x2 systems, and determinant transpose invariance.
- Aggregation stays in the audit's disk-bounded SQLite database; candidate-group summaries are computed by SQL rather than materialized as corpus-sized Python lists.
- Added parameter-derived positive boundary-case counts by topic and split. Rejected/out-of-domain inputs remain a separate negative-test requirement.
- Updated the quality protocol and README to distinguish exact supported transformations from fuzzy/approximate semantic similarity and to keep prerequisite coverage explicitly unassessed.

**Exact-head CI for PR #227:**

- [Python AI Core #46230751025](https://github.com/ultron1846-oss/ULTRON/actions/runs/46230751025): **821 tests passed in 71.971 seconds**; CPU forward/backward smoke passed. The smoke did not take an optimizer step or train the model.
- [Level 1 Math Tooling #46230751067](https://github.com/ultron1846-oss/ULTRON/actions/runs/46230751067): passed, including the 5,000 randomized regression cases.
- [Node Tests #46230751126](https://github.com/ultron1846-oss/ULTRON/actions/runs/46230751126): passed.
- [Security and dependency audit #46230751050](https://github.com/ultron1846-oss/ULTRON/actions/runs/46230751050): passed, including Python dependency audits and frontend dependency/source checks.

This closes the remaining **code-level Phase 3 audit implementation** on the tested revision. It does not establish production-data readiness: no actual dataset was present in the repository, and no corpus was generated or downloaded.

### Phase 3 deliverables

- Shared immutable `DatasetResourceLimits` used across dataset semantic verification, incremental writing, split construction/validation, indexed stores/loaders, non-authorizing preflight, benchmark and quality audit. It bounds dataset bytes, rows, lines, dataset/split manifest sizes, SQLite cache, copy/fetch/index batch sizes, index bytes and combined temporary bytes.
- Streaming `write_dataset`: canonical row-by-row JSONL output, incremental SHA-256, bounded row/byte/line/sidecar checks, combined temporary JSONL-plus-sidecar disk budget, duplicate-ID and duplicate-index rejection, fsynced temporary files and fail-closed verification if the two separately atomic replacements are interrupted. It verifies each sample's content-derived ID before either output is replaced and rejects ambiguous duplicate generation-parameter keys.
- Disk-backed index budgets: SQLite page caps are set from configured index and remaining temporary disk budgets; split/index/quality builders translate quota exhaustion to clear errors.
- Read-only `ultron_core.dataset_quality` tool with deterministic report hash, manifest-bound input checks, second-pass mutation detection, per-split topic/difficulty/answer-format reports, repeated mathematical-ingredient detection, and explicit dataset-level seed metadata. Ingredient fingerprints exclude row index and the repeated dataset seed. A separate parameter-based checker reconstructs prompts, exact answers and topic difficulty for all eight schema-v1 generator topics. `ultron_core.dataset_quality_extensions` adds bounded exact-equivalence candidate rules for commutative arithmetic, scalar-normalized linear equations, derivative prompts differing by an additive constant, row-scaled/reordered 2x2 systems, and determinant transpose invariance. It also classifies observed positive boundary cases from validated generation parameters. Approximate semantic similarity, prerequisites (no concept/graph binding in schema v1), and rejected-input coverage remain explicitly limited. The auditor keeps these diagnostics in its disk-bounded SQLite report; its disposable SQLite main/temp schemas disable journaling and use separate page caps.
- Stress/regression additions for size boundaries, concurrent readers, stable order, missing/truncated files, duplicate IDs/split entries, interrupted snapshot/index/write replacement, corrupt-index recovery, file-descriptor cleanup, output-path hard-link aliases, deterministic reports, copied-dataset/sidecar/split integrity revalidation, tampered-copy rejection, and 12,000-row synthetic fixture benchmarking.
- Generation and quality contracts document schema v1, canonical serialization, seed/provenance limitations, split assignment, retention, transfer validation, duplicate classes and the production gate.

### Measured CI fixture benchmark

The latest implementation reran the benchmark on a 12,000-row synthetic fixture in [Python AI Core run #46154661483](https://github.com/ultron1846-oss/ULTRON/actions/runs/46154661483), job `141008547123`, on exact implementation + regression-test revision `17a59284459f503adc4002b70af8d538c043c14d`.

| Metric | Result |
|---|---:|
| Runner | GitHub-hosted Ubuntu 26.04.1 |
| Python / SQLite | 3.11.18 / 3.46.1 |
| Rows scanned / selected | 12,000 / 12,000 |
| Index build | 4.812796 s |
| Sequential scan | 0.500137 s |
| Sequential throughput | 23,993.42 rows/s |
| Random reads | 64 seeded samples |
| Random-read median / p95 | 0.075542 ms / 0.088531 ms |
| Snapshot / SQLite index | 4,540,482 / 6,291,456 bytes |
| Peak traced Python allocations | 33,575,004 bytes |

These are single-run synthetic-fixture CI measurements, not a production corpus benchmark, comparative speedup, or total RAM result. `tracemalloc` excludes native SQLite allocations, PyTorch tensors, process RSS, OS page cache, and device memory. Full details are in [docs/PHASE3_DATASET_BENCHMARK_REPORT_2026-11-28.md](docs/PHASE3_DATASET_BENCHMARK_REPORT_2026-11-28.md).

### Validation on the exact code revision

An earlier implementation revision `17a59284459f503adc4002b70af8d538c043c14d` passed the workflows listed below. The final PR head `345d08ccaf89bddc565b86a7fb5187672f63c130` was also revalidated before merge:

- [Node Tests #46154661494](https://github.com/ultron1846-oss/ULTRON/actions/runs/46154661494): `npm test` — passed.
- [Python AI Core #46154661483](https://github.com/ultron1846-oss/ULTRON/actions/runs/46154661483): `python -m unittest discover -s tests/python -v` — **722 tests passed in 67.686 seconds**; `python -m ultron_core.smoke --device cpu --batch 2 --sequence 8` — passed.
- [Level 1 Math Tooling #46154661437](https://github.com/ultron1846-oss/ULTRON/actions/runs/46154661437): `pytest -q` — passed, including the workflow's 5,000 randomized cases.

The added regression coverage independently reconstructs all eight supported sample topics, rejects generation-parameter/prompt/answer/difficulty tampering, accepts valid arithmetic fixture values outside the sampler's ordinary range, proves the writer rejects parameter tampering even if the row identity is recomputed, and verifies ingredient hashes ignore row identity fields. The CPU smoke performs forward/backward validation only; it does not step an optimizer or update ULTRON model weights. The 12,000-row benchmark was emitted in the Python AI Core run above.

### Original PR #220 file inventory (21 files)

- `README.md`
- `docs/DATASET_GENERATION_CONTRACT.md`
- `docs/DATASET_LOADER_BENCHMARK.md`
- `docs/DATASET_QUALITY_PROTOCOL.md`
- `docs/PHASE3_DATASET_BENCHMARK_REPORT_2026-11-28.md`
- `tests/python/test_dataset_math_validation.py`
- `tests/python/test_dataset_quality_audit.py`
- `tests/python/test_dataset_quality_extensions.py`
- `tests/python/test_dataset_resource_limits.py`
- `tests/python/test_indexed_dataset_stress.py`
- `tests/python/test_streaming_dataset_writer.py`
- `tests/python/test_streaming_semantic_dataset.py`
- `tests/python/test_verified_dataset.py`
- `tools/benchmark_verified_dataset.py`
- `ultron_core/data_generation.py`
- `ultron_core/dataset_math_validation.py`
- `ultron_core/dataset_quality.py`
- `ultron_core/dataset_quality_extensions.py`
- `ultron_core/dataset_resource_limits.py`
- `ultron_core/dataset_split_manifest.py`
- `ultron_core/indexed_verified_dataset.py`
- `ultron_core/verified_dataset.py`
- `ultron_core/verified_preflight.py`

### Remaining limitations and next task

- Split-manifest ID arrays and writer duplicate-detection sets remain bounded but O(N) Python memory. This phase does not claim constant-memory manifest parsing.
- JSONL row schema v1 has no standalone row-schema field, source-commit/runtime fingerprint, per-generator parameter-schema version or signed provenance identity. The independent parameter-based checker covers the eight current schema-v1 topics but is a separate implementation, not a formally verified proof kernel.
- Prerequisite coverage remains `not_assessed`: schema v1 has no example-to-concept annotation and no versioned binding to the curriculum prerequisite graph.
- Exact semantic-equivalence candidates are now measured for a conservative subset of supported transformations; fuzzy/approximate and cross-topic near-duplicates still require a separate defensible method and owner review. Positive boundary categories are derived from generator parameters, but rejected/out-of-domain adversarial coverage remains separate.
- No production dataset was supplied. Production RSS/native SQLite/device memory, owner-device behavior, transfer/copy acceptance and hosted free-tier quotas remain unmeasured.
- Remaining Phase 3 acceptance: run the read-only benchmark and quality audit on an already-existing, owner-supplied dataset; review any reported exact-equivalence candidate groups; create a versioned, reviewed mapping from all dataset topics to curriculum concepts/prerequisites before claiming prerequisite coverage; and separately validate rejected-input/adversarial coverage. The repository currently contains no dataset corpus files. Do not generate or download a production corpus without separate explicit authorization.

**Training boundary:** no production corpus generation/download, real ULTRON training, optimizer step, remote training job, checkpoint publishing or model-weight publishing occurred in Phase 3.

## Implemented

- **From-scratch model architecture:** The foundation configuration enforces at least 60 million trainable parameters. The configured allocation is 63,400,451 total parameters, including 61,826,048 trainable parameters. The model remains untrained.
- **Mathematics core:** Bounded parser and expression representation, exact rational and polynomial operations, rational and polynomial identity checking, algebraic-number utilities, and deterministic math tools.
- **Curriculum generators:** Core, Grades 1–4, 5–8, 8–12, and university packages. A shared `Problem` contract and verifier interface normalize source records; a code-generated combined registry tracks declared coverage.
- **Train/benchmark guards:** Shared split helpers reserve disjoint seed ranges and reject benchmark overlap by normalized prompt or generation-ingredient hash.
- **Exact checking:** Exact engine results use `EXACT_CHECKED`. Trusted-knowledge admission remains fail-closed; `FORMALLY_VERIFIED` is reserved for a future independently validated proof-kernel receipt.
- **Level 1 math tooling:** Deterministic arithmetic and linear-equation generators, exact verifier, and a separate 500-item held-out benchmark.
- **Lean integration stub:** An integration plan and abstract checker interface exist.
- **Compression toolkit:** PR #166 added non-destructive expert pruning/representative merging, SVD factorization, simulated int8 sensitivity reporting, and versioned artifacts.
- **Static website:** Account-free browser workspace with local memory and a browser-local memory preference.
- **Runtime configuration handoff:** Versioned schema-v1 JSON export for the 2–10 GiB preference, bounded workload defaults, and explicit non-authorizing flags; JavaScript and Python validate it independently, with a Python preflight adapter. This is a file handoff only, not a connected runtime.
- **Streaming dataset verification:** semantic dataset validation now reads bounded JSONL lines incrementally, enforcing explicit byte/row/line limits while preserving exact-answer checks, content-derived IDs, duplicate ID/index detection, topic counts, and SHA-256. Split-row loading also avoids full-file byte/string copies and rechecks the digest between passes.
- **Owner notebook:** validates runtime config and formula-based capacity, verifies an existing dataset/split manifest, tokenizes every selected prompt/answer against the runtime sequence limit, builds a non-authorizing readiness report, and constructs all three read-only split DataLoaders from one verified snapshot. It does not consume batches, allocate model weights, create an optimizer, or train.

## Tested

- [Python AI Core run #45811463595](https://github.com/ultron1846-oss/ULTRON/actions/runs/45811463595): success on the PR #166 merge commit, including Python regression tests and CPU forward/backward smoke.
- [Level 1 Math Tooling run #45811463693](https://github.com/ultron1846-oss/ULTRON/actions/runs/45811463693): success on the PR #166 merge commit, including the regression job with 5,000 randomized cases.
- Fixed-seed SymPy differential suite: eight exact-engine areas with 1,000 cases per area; SymPy is test-only.
- Generator registry consistency and shared Problem/verifier contract tests.
- Train/benchmark split tests for disjoint seed ranges and overlap rejection.
- Level 1 arithmetic and linear-equation exact regression tests.

These checks validate the covered implementation and workflow behavior only. They do not demonstrate learned mathematical ability or generalization.

## Not done / not claimed

- **Model training:** No training run, optimizer step, trained weights, or demonstrated grade/university-level competence.
- **Benchmark evaluation:** The 500-item Level 1 holdout is opt-in and is not training data. Generator availability and test correctness do not establish model mastery.
- **Lean proof checking:** No Lean toolchain, kernel run, proof receipt validator, or theorem-proving capability.
- **Compression quality:** No trained-checkpoint quality, speed, or memory-reduction results. Int8 is currently a floating-point quantize/dequantize simulation. Compressed deployment artifacts do not count toward the foundation parameter floor.
- **Runtime/device acceptance:** No connected training runtime. The bounded trainer samples process RSS plus CUDA allocator-reserved memory and stops at safe controller boundaries when its preflight budget is exceeded; it cannot interrupt a single tensor operation. The browser can export a validated schema-v1 config file, but that file is not consumed by a runtime yet and the website memory preference does not allocate physical RAM. Manual iPad Safari acceptance remains pending.
- **External data:** No seed dataset has been downloaded or uploaded as part of this work.

## Architecture

- `ultron_core/`: model/configuration, parser and math IR, exact math, verification, data generation, benchmark/split guards, memory, agent tools, training/checkpoint infrastructure, and compression.
- `tools/math_generators/`: curriculum generators, metadata, replay verifiers, per-band registries, and the combined registry builder.
- `tools/level1_math/`: bounded Level 1 generators, exact verifier, and opt-in held-out benchmark.
- `tests/`: Python and Node regression, differential, contract, and integration tests.
- `docs/`: architecture, mathematical engine, security, evaluation, compression, runtime constraints, historical milestones, and Lean integration documentation.
- `index.html` and frontend assets: the static browser workspace.

## Safety and trust boundaries

- No external AI APIs or pretrained weights are used for the from-scratch model plan.
- Training, optimizer steps, corpus generation, calibration-data generation, and cloud/remote training execution are not authorized.
- A deterministic generator, command result, exact-check result, or tool-assisted answer must not be presented as learned model capability.
- SymPy is restricted to tests; runtime math code must not depend on it.
- Do not modify the website, Supabase, authentication, GitHub Pages, secrets, or deployment configuration as part of core math work without separate scope and authorization.
- Do not start training without separate explicit authorization.

## Current handoff

- Repository: [ultron1846-oss/ULTRON](https://github.com/ultron1846-oss/ULTRON), default branch `main`.
- Earlier runtime-memory milestone: [PR #181 — record PR #180 runtime memory guard merge](https://github.com/ultron1846-oss/ULTRON/pull/181), squash-merged as `0baab32502a17d50de6f33e57be3e394cd91d72a`. PR #180’s runtime RSS/CUDA memory guard remains merged as `a5b3a4d39d86e12eb1255c06fb050b10a477bc39`; all six post-merge checks passed (Python `45923177570`, Node `45923177573`, Level 1 `45923177527`, Pages build/report/deploy `45923176814`).
- Checkpoint-resume safeguard (merged PR #176): checkpoint load metadata distinguishes optimizer/scheduler state present from state actually restored. The bounded trainer rejects resume unless optimizer state was restored and any saved scheduler state was restored, preventing a model-only load from being accepted as a complete training resume. Exact uninterrupted-versus-resumed numerical equivalence remains unproven and is still a separate acceptance item; no actual optimizer step or model training was performed.
- Merged checkpoint-cursor integrity guard (PR #178): `save_checkpoint` and `load_checkpoint` reject cursor and nested sampler dataset hashes that differ from the checkpoint's top-level manifest hash. Load-time checks occur before model, optimizer, scheduler, or RNG state restoration; regression tests cover checksum-valid tampering and model-state immutability. PR checks and all six post-merge checks passed. No training or optimizer step was performed.
- Merged runtime memory guard (PR #180): an injectable monitor checks before training, at batch boundaries, after backward, before/after optimizer steps, and after checkpoint callbacks. It reports sampled peak and measurement limitations; no training or optimizer step on ULTRON weights was performed.
- The requested pre-training engineering checklist A–G has been reviewed. The implemented math-engine, generator, verification, Lean-stub, Level 1, and word-problem coverage is summarized above; detailed dated milestones are archived in [docs/HISTORY.md](docs/HISTORY.md).
- Remaining owner-side acceptance includes manual iPad Safari testing. Automated responsive checks are not a substitute for testing on an actual iPad.

- Current math-engine hardening: [PR #169 — enforce polynomial operand limits](https://github.com/ultron1846-oss/ULTRON/pull/169) adds input-budget checks to polynomial addition, scaling, multiplication, and powers, with regression tests for degree, term-count, and exponent limits plus cancellation/zero-operation bypasses. The code/test revision passed Node Tests run `45824836936`, Python AI Core run `45824836974` (full Python regression suite and CPU forward/backward smoke), and Level 1 Math Tooling run `45824837375` (including 5,000 randomized cases). The final merged revision also passed post-merge Node Tests run `45825511165`, Python AI Core run `45825511264`, Level 1 Math Tooling run `45825511167`, and Pages build/deployment run `45825510334`.
- Recent validation change: [PR #168 — rational-function division differential coverage](https://github.com/ultron1846-oss/ULTRON/pull/168) adds 1,000 fixed-seed SymPy comparison cases for exact rational-function division and a regression for divisor-domain preservation. See [docs/HISTORY.md](docs/HISTORY.md) for the validation scope and recorded CI runs.
- Continue with small, independently reviewable math-engine or readiness tasks. Preserve the no-training authorization boundary.

- **Current engineering handoff (2026-11-27):** PR #192 (`9adb26790e581ab4feb419724563aa741d42c669`) and PR #193 (`53f925627891885e6363c9f512fe6c27b1c075ac`) are merged; post-merge checks passed. PR #194 — [lazy disk-backed verified dataset loaders](https://github.com/ultron1846-oss/ULTRON/pull/194) — merged as `ec55abd99e10adc1430c56de7c764f4f63476a4c`; exact-head Node, Python AI Core, Level 1, and post-merge checks passed. PR #195 — [stream indexed preflight and curriculum audit](https://github.com/ultron1846-oss/ULTRON/pull/195) — merged as `fdb8b640ea8ad4cb884aafcbe9e6961b338afc4f`; exact-head Node (`45994243531`), Python (`45994243605`), and Level 1 (`45994243669`) passed. It streams preflight token checks from the verified snapshot, explicitly closes temporary storage, audits generator/curriculum status, and adds tokenizer contract tests. PR #196 — [read-only indexed dataset benchmark](https://github.com/ultron1846-oss/ULTRON/pull/196) — is being rebased onto post-#195 main so its diff contains only benchmark additions: index build time, scan throughput, random-access latency, disk bytes, and Python allocation peak. It does not claim complete RSS/device measurement or an eager-loader speedup. The 14-stage campaign is tracked in [docs/ENGINEERING_CAMPAIGN_STATUS.md](docs/ENGINEERING_CAMPAIGN_STATUS.md). No training, optimizer step, corpus generation/download, or remote compute was performed. Owner acceptance still required: actual iPad Safari, clean-process checkpoint transfer/resume, free runtime quotas/persistence, and Supabase Auth leaked-password protection.

- Merged training-controller hardening: [PR #172 — validate actual model parameter counts](https://github.com/ultron1846-oss/ULTRON/pull/172) compares the model's enumerated trainable and total parameters with the preflight report before iterating batches. It was squash-merged as `80185f0730fa4aafd7d47f417ba96362f27096ee`. Final PR checks passed on `0d3b0e8be2d4a1cba4ad6dd07cde510bf3744a6d` (Node `45832090241`, Python `45832090388`, Level 1 `45832090161`); all six post-merge checks passed on `main` (Node `45832389890`, Python `45832390292`, Level 1 `45832390114`, Pages build/report/deploy run `45832389411`). Regression tests use exact-count meta-device parameters and reject mismatched/frozen parameters before batch consumption. No real training or optimizer step was run.

- Current optimizer hardening: [PR #173 — verify optimizer parameter coverage](https://github.com/ultron1846-oss/ULTRON/pull/173) requires optimizer parameter groups to match the model's trainable parameters exactly: no missing, unrelated, frozen, or duplicate parameters. New tests verify rejection before input batches are consumed. The first Python CI attempt exposed and fixed a test fixture that reused an optimizer from another model. The corrected final code/test revision `1a0e6868a8b9b189709c4ae804fc2245644169b0` passed Node Tests run `45834204104`, Python AI Core run `45834203997`, and Level 1 Math Tooling run `45834204069`. The final README/history revision also passed Node Tests `45834360621`, Python AI Core `45834360563`, and Level 1 Math Tooling `45834360523`. No training or optimizer step was run.

- Merged canonical task serialization: [PR #174](https://github.com/ultron1846-oss/ULTRON/pull/174) adds strict schema-v1 problem restore, content-bound verifier receipts with explicit scope, canonical JSON, and an allowlisted prompt/derivation/answer projection. The code/test revision `e5f1f86a7852e2422a89828774728d27d66fc6a9` passed Node `45837819889`, Python AI Core `45837819908`, and Level 1 `45837819890`; final PR revision `3ad08e527dac9be298313222d3dea95b80f52f19` passed Node `45838266304`, Python `45838266301`, and Level 1 `45838266463`. Merged as `d62e54e1fd663cbd7c865d26a59faddb6f908b25`; all six post-merge checks passed on `main` (Node `45838672166`, Python `45838672328`, Level 1 `45838672111`, Pages build/report/deploy `45838671242`). This is serialization/readiness work only; it does not generate a corpus or authorize training. See [docs/TASK_SERIALIZATION.md](docs/TASK_SERIALIZATION.md).

For current feature-specific requirements, use the relevant documents under [docs/](docs/).

- Foundation training-gate hardening: [PR #170 — align the foundation parameter floor](https://github.com/ultron1846-oss/ULTRON/pull/170) merged as `ea1e1851a42a2334369bcf26b8bc74037ec98191`. Preflight and the bounded training controller now use the shared inclusive 60,000,000-trainable-parameter floor; regression tests cover exact-floor acceptance and rejection below the floor before batch consumption or optimizer steps. Final PR checks passed on `8d9a0dd9d42f21ac7cb86ccac87a67ebbce4f14c`: Node Tests run `45830279539`, Python AI Core run `45830279637`, and Level 1 Math Tooling run `45830279788`. All six post-merge checks passed on `main`: Node Tests `45830648511`, Python AI Core `45830648531`, Level 1 Math Tooling `45830648456`, Pages build `45830648135`, build-status report, and Pages deployment (both jobs in run `45830648135`). No model training, optimizer steps, or corpus/dataset generation were performed.

- Earlier runtime-config milestone: [PR #182 — versioned runtime-config handoff](https://github.com/ultron1846-oss/ULTRON/pull/182), squash-merged as `87db245d7147690d986535fa6b80f60015634d5e`. Final PR CI passed on head `05775faf460ea6bba69ecb995858ddd7d63b56c8`: Node `45924574433`, Python AI Core `45924574430`, Level 1 Math Tooling `45924574420`. All six post-merge checks passed on `main`: Python AI Core `45924733525`, Level 1 Math Tooling `45924733537`, Node Tests `45924733492`, and Pages build/report/deploy run `45924733234`.


- PR #183 — documentation handoff for PR #182 — merged as `0f456b4c92c1381e19cd259d79413df74d053548`; latest-head Node, Python AI Core, and Level 1 checks passed.
- Current owner notebook (PR #187): builds a non-authorizing report from an existing verified dataset, split manifest, canonical tokenizer, model-capacity formulas, and exported runtime configuration. It checks every selected sequence against the runtime length limit and creates all three DataLoaders from one verified split snapshot. The train sampler seed is distinct from the split seed and must match `TrainingSettings.seed` later. No batches are consumed, no weights/optimizer/checkpoint are allocated or restored, and no training occurs. See [docs/OWNER_NOTEBOOK.md](docs/OWNER_NOTEBOOK.md).

- PR #184 — owner notebook preflight scaffold — merged as `041c39d2b37f68a21e45f149c3ef6412c64641bf`; latest-head Python AI Core, Level 1 Math Tooling, and Node checks passed.
- PR #185 — manifest-bound split preflight — merged as `f189de4d53c56ed7162eebe9a6256d2d899ca2e6`. Final PR checks passed: Node run `45940051111`, Python AI Core `45940051105`, Level 1 Math Tooling `45940051151`. All six post-merge main checks passed: Python `45940271270`, Level 1 `45940271193`, Node `45940271206`, and Pages build/report/deploy `45940270667`. It writes split-ID metadata only; no production dataset rows were generated or downloaded.


- Latest merged engineering change: PR #186 — verified split DataLoaders — squash-merged as `eea774a71100fc7b1aabd67e526090885be9e0d6`. Latest-head checks passed on `88ea8ad40aef051aa3101ae65a96742796042c99`: Node `45967507758`, Python AI Core `45967507636` (regression suite and CPU forward/backward smoke), and Level 1 `45967507654`. All six post-merge checks passed: Python AI Core `45967755444`, Node `45967755446`, Level 1 `45967755414`, and Pages build/report/deploy run `45967754542`. No model training, optimizer step on ULTRON weights, production corpus generation/download, checkpoint restore, batch consumption, or remote execution occurred.

- PR #187 — [verified dataset preflight report](https://github.com/ultron1846-oss/ULTRON/pull/187) — squash-merged as `d817ef9a96a874db5092900f88b8099b317a8876`. Exact PR-head checks passed: Node `45970193704`, Python AI Core `45970193657` (589 tests and CPU forward/backward smoke), Level 1 Math Tooling `45970193750` (5,000 randomized cases). All six post-merge main/Pages checks passed: Node `45970513782`, Python AI Core `45970513600`, Level 1 `45970513508`, and Pages build/report/deploy workflow `45970512991`. No batches were consumed by the preflight notebook, and no training or optimizer step on ULTRON weights, checkpoint restore, production corpus generation/download, or remote execution occurred.

- PR #188 — canonical resumable data-cursor contract — merged as `7adf369549206eec139bc3fdb1a390631113e662`. Adds pure validation binding dataset/sampler hashes, split size, batch size, epoch, batch/sample cursor alignment, seed, and accumulation settings; malformed metadata is rejected before batch access. Exact-head Node, Python AI Core, and Level 1 checks passed, as did post-merge checks. No production training run or real ULTRON weight update was performed.

- PR #189 — [checkpoint metadata-only resume compatibility](https://github.com/ultron1846-oss/ULTRON/pull/189) — merged as `582533c7267babf3035f1d4126e96fde4429592e`. Python AI Core run `45973713970`, Level 1 run `45973713967`, and Node run `45973714005` passed on the exact PR head. Added cursor validation at checkpoint boundaries, a SHA-256-bound JSON sidecar, and a metadata-only compatibility inspector that does not deserialize weights; updated the owner notebook. No training, optimizer steps, production data generation/download, or remote jobs.


- PR #190 — [resume-cursor equivalence and restore hash gate](https://github.com/ultron1846-oss/ULTRON/pull/190) — squash-merged as `ab8e08ff9e482fca52cdc801e376212d42a8eb80`. Exact-head Node `45976015317`, Python AI Core `45976015089` (regression suite and CPU forward/backward smoke), and Level 1 Math Tooling `45976015246` passed. Added mock-only sampler sequence equivalence and a dataset-hash rejection test that proves model/optimizer/scheduler state is untouched before the gate. No ULTRON training, optimizer step, corpus generation/download, or remote job.


- PR #191 — [checkpoint portability recovery and bounded JSONL scan](https://github.com/ultron1846-oss/ULTRON/pull/191) — squash-merged as `ac10b09cb281547e47a2ec82ecd84ae9543a011a`; exact-head Node, Python AI Core, and Level 1 checks passed. Adds fresh-object model/optimizer/scheduler and sampler-cursor restore; checkpoint bundle copy/restore integrity; interrupted-save recovery; and a bounded structural JSONL scan. Restore coverage includes synthetic momentum-buffer and scheduler-state assertions without an optimizer step. The scanner does not generate data or validate mathematical answers. No ULTRON training or optimizer step was performed.


## Current engineering handoff — 2026-11-27

- PR #196 merged as `faa4b8ea31415598355afa36414092482b1a8e00`: read-only indexed-dataset benchmark, deterministic scan/random-access metrics, 2,000-row synthetic integrity stress, and direct/symlink/hard-link output collision protection. Post-merge Node, Python AI Core, Level 1, and GitHub Pages build/deploy checks passed (runs 45999719213, 45999719007, 45999719034, and 45999718336).
- PR #197 merged as `be318623fc4919bee4848cdc7f7bf6ae155e65fe`: independent mathematical invariant checks across all 20 existing extended university templates, 2,000 deterministic seed/difficulty cases. This adds validator coverage; it does not add generators for the 138 catalog topics still missing implementation.
- Prompt 2 — tokenizer/model architecture audit: PR #203 is open. Its code/test revision passed Python AI Core (695 tests plus CPU forward/backward smoke), Node Tests, and Level 1 Math Tooling (5/5); review/merge remains pending. The audit preserves 63,400,451 total / 61,826,048 trainable foundation parameters.
- Prompt 3 — [PR #204: training recovery and frozen math evaluation](https://github.com/ultron1846-oss/ULTRON/pull/204) — all exact-head CI passed: Python AI Core run `46015892965` (696 tests plus CPU forward/backward smoke), Node Tests run `46015892752`, and Level 1 Math Tooling run `46015892856` (5/5). PR review/merge remains pending. It adds clean-process CPU RNG and sampler-tail replay, failed restore rollback checks, a bounded eight-topic evaluation suite, opt-in numeric tolerance/error taxonomy, and a frozen three-way evaluation manifest.
- No ULTRON training, optimizer step, full training-corpus generation/download, or remote compute was performed. Prompt 3 uses only small deterministic evaluation fixtures and synthetic checkpoint tests.


## Batch 1 engineering handoff — PR #201 merged

PR #201 was squash-merged as `15bac227ca4335a3b8cd3f43c63601830b495956`. It adds synthetic stress coverage for the indexed verified dataset path: 3,500-row filtered split streaming and boundary random access, a 2,400-row read-only benchmark exercise, snapshot-record corruption detection, corrupted/incomplete manifest rejection, idempotent cleanup, and failed-construction cleanup. It also adds an exact Euclidean-algorithm university generator with independent 500-seed Bézout/gcd/quotient-trace tests and registry synchronization. Exact-head Node, Python AI Core, and Level 1 checks passed (runs 46003076411, 46003076428, and 46003076581). Post-merge `main` checks also passed: Node `46003403936`, Python AI Core `46003403876`, Level 1 `46003404073`, and Pages build/deploy `46003403018`. PR #196's benchmark implementation and PR #197's extended-template validators were already merged. No production dataset was supplied, so no production RSS, native SQLite memory, device-memory, or throughput result is claimed. No corpus generation or training was performed.


**Dataset memory boundary:** The indexed loader bounds snapshot copying and record iteration, but it is not constant-memory: split-manifest ID arrays are parsed in Python memory up to the 100,000-row preflight cap. The benchmark's `tracemalloc` measurement excludes native SQLite allocations and process RSS/device memory. A production dataset benchmark remains owner-dependent.


## Prompt 3 handoff — training recovery and evaluation

- Working branch: `reliability/evaluation-batch-5-2026-11-27` (ahead of current `main`, no base divergence at branch creation).
- Audit report: [docs/TRAINING_RECOVERY_EVALUATION_AUDIT_2026-11-27.md](docs/TRAINING_RECOVERY_EVALUATION_AUDIT_2026-11-27.md).
- Frozen evaluation contract: [docs/FROZEN_EVALUATION_PROTOCOL.md](docs/FROZEN_EVALUATION_PROTOCOL.md).
- Checkpoint tests verify a separate Python process restores model weights, Python/Torch CPU RNG continuation and the exact remaining sampler sequence; rollback is tested after a deliberately malformed RNG state. These use a small model and synthetic data only.
- Evaluation additions include a bounded in-memory task suite across the eight currently supported topics, opt-in exact-rational tolerance scoring with separate exact/tolerance metrics, and a three-way frozen manifest that checks train/validation/evaluation ID, prompt and generation-ingredient isolation.
- Exact-head CI and review remain required. CUDA RNG replay, real free-runtime checkpoint transfer, owner-curated semantic near-duplicate review, and a valid trained checkpoint remain unavailable. Do not report model performance or begin training without separate authorization.


## Full-system readiness — 2026-11-28

**Current verdict: automated engineering validation passed; not ready for training.** The integrated candidate is [PR #207](https://github.com/ultron1846-oss/ULTRON/pull/207), based on main `2ba3340dbc841699ad98e651c86f2e227be8cac0`. Exact implementation/test revision `bfb48af944c9dfba8e387d9c39f9a1b39a31145f` passed:

- Node Tests [run 46107031153](https://github.com/ultron1846-oss/ULTRON/actions/runs/46107031153): 127 passed, 0 failed.
- Python AI Core [run 46107031165](https://github.com/ultron1846-oss/ULTRON/actions/runs/46107031165): 722 tests passed; CPU forward/backward smoke explicitly performed no optimizer step or training run.
- Level 1 Math Tooling [run 46107031224](https://github.com/ultron1846-oss/ULTRON/actions/runs/46107031224): 5 tests passed, including 5,000 randomized cases.
- Security and dependency audit [run 46107031196](https://github.com/ultron1846-oss/ULTRON/actions/runs/46107031196): passed; npm audit found 0 vulnerabilities and pip-audit found no known vulnerabilities in the declared runtime/test/seed dependency sets.

The documentation-only follow-up pass also passed on the PR handoff revision: Node [46107500105] (127/127), Python [46107500109] (722), Level 1 [46107500160] (5 tests plus 5,000 randomized cases), and security/dependency [46107500169] (npm audit 0 vulnerabilities; pip-audit no known vulnerabilities). No executable source or test changes were made between the two passes.

The target configuration is 63,400,451 total / 61,826,048 trainable parameters, but the full model has not been instantiated or profiled. The university curriculum lists 197 topics; 60 currently have generators and 137 do not. The evaluation fixtures are synthetic, there is no trained checkpoint or model-accuracy result, inference/compression tests use small initialized weights, and simulated int8 is not a packed deployment runtime.

The website/runtime contracts pass mocked and static tests. The 2–10 GiB slider and exported runtime config are preferences only; no live resource enforcement or website-to-runtime connection exists. Manual iPad Safari acceptance and provider-session/persistence checks remain owner tasks. Supabase leaked-password protection, retired tables/functions, secret-scanning settings, project license and full dependency-license inventory also require owner decisions. See [docs/FULL_SYSTEM_READINESS_2026-11-28.md](docs/FULL_SYSTEM_READINESS_2026-11-28.md) for the complete status table, limitations and owner actions.

**No training, optimizer step on ULTRON weights, production corpus generation/download, Supabase mutation, production deployment, external AI API call or remote training execution was performed. Do not start training without separate explicit authorization.**

### Code audit follow-up — 2026-11-28

A targeted review of the integrated PR #207 code found and addressed three issues/improvements:

- **Tokenizer performance:** replaced a full vocabulary scan at every input offset with a trie-based longest-match lexer. The test compares token IDs, values and source offsets against the prior reference-scanner behavior over deterministic mixed-token inputs.
- **Profiler accuracy:** training throughput metrics now count only causal next-token targets that the loss actually scores. Padding targets and positions whose predictor/target pair is masked are excluded. Added padded/unpadded and malformed-mask regression tests.
- **Security scan coverage:** added `runtime-status.js`, `preferences.js` and `word-problems.js` to the frontend static scan. A new guard checks that every local module imported by `app.js` appears in the audited-source list. This remains a focused heuristic scan, not a security certification.

**Validation on code revision `50b3e03705943a047640ca70faacce7ef4dae172`:**

- Node Tests [run 46109015334](https://github.com/ultron1846-oss/ULTRON/actions/runs/46109015334): **128 passed, 0 failed**.
- Python AI Core [run 46109015315](https://github.com/ultron1846-oss/ULTRON/actions/runs/46109015315): **725 tests passed**; CPU forward/backward smoke explicitly reports no optimizer step or training run.
- Level 1 Math Tooling [run 46109015308](https://github.com/ultron1846-oss/ULTRON/actions/runs/46109015308): **5 passed**, including the workflow's 5,000 randomized cases.
- Security/dependency audit [run 46109015366](https://github.com/ultron1846-oss/ULTRON/actions/runs/46109015366): passed; npm audit reported **0 vulnerabilities**, and pip-audit reported no known vulnerabilities in each declared dependency group.

These validations ran on GitHub-hosted Linux CI. They do not constitute target-device profiling, a trained-model evaluation, or a full independent security audit. PR #207 remains open and unmerged pending independent review. No ULTRON weight update, optimizer step, corpus generation/download, external AI API call or remote training job was run.

### Exact next engineering task

After independent review of PR #207, implement a bounded exact-rational **Green's theorem** generator tranche for the existing `Green_stokes_divergence_theorems` university catalog entry. Use polynomial vector fields over axis-aligned rational rectangles; independently verify the counter-clockwise boundary line integral against the double integral of the curl; add deterministic, tamper, orientation and resource-bound tests; update the registry and coverage audit without claiming Stokes/divergence coverage. Use fixtures only—no production corpus, training, optimizer step or remote compute.


## Phase 0 review-gate audit — 2026-11-28

**Outcome: BLOCKED — do not merge PR #207 until an independent review is recorded.**

This audit checked the live GitHub state before making this README-only handoff update.

- Repository: ultron1846-oss/ULTRON; default branch: main.
- Base main SHA at audit: 2ba3340dbc841699ad98e651c86f2e227be8cac0.
- Integration PR: [#207 — Run integrated full-system readiness validation](https://github.com/ultron1846-oss/ULTRON/pull/207).
- PR branch: full-system-readiness-batch-7-2026-11-28.
- Exact code/documentation head audited before this README update: 8a49eb5ef120f1edebdeaaaedb7dc62479f6ac86.
- PR #207 targeted main at the same base SHA, was 18 commits ahead and 0 behind, had 70 changed paths, and GitHub reported it mergeable at audit time.
- PR #207 was open and unmerged. GitHub reported **zero submitted reviews** and **zero inline review threads**. The visible conversation comments were authored by the PR author; none is an independent review. Independent review is therefore unavailable in the recorded PR state.

### Exact-head workflow evidence

All four workflows fetched for audited commit 8a49eb5ef120f1edebdeaaaedb7dc62479f6ac86 were completed with conclusion success:

| Workflow | Run ID | Result |
| --- | ---: | --- |
| Tests | [46109232702](https://github.com/ultron1846-oss/ULTRON/actions/runs/46109232702) | Success |
| Security and dependency audit | [46109232711](https://github.com/ultron1846-oss/ULTRON/actions/runs/46109232711) | Success |
| Python AI Core Tests | [46109232698](https://github.com/ultron1846-oss/ULTRON/actions/runs/46109232698) | Success |
| ULTRON Level 1 Math Tooling | [46109232715](https://github.com/ultron1846-oss/ULTRON/actions/runs/46109232715) | Success |

The connector's legacy combined-status endpoint returned no separate status entries; the four completed Actions workflow runs above are the available CI evidence. No failed workflow was present in that exact-head run listing.

### Open-PR overlap and duplicate-work warning

The live open-PR inventory contained #207, #206, #205, #204, #203 and #199. Comparing changed-path lists showed:

| Open PR | Changed paths | Paths also changed by #207 | Note |
| --- | ---: | ---: | --- |
| #206 | 32 | 32 | All changed paths overlap #207. |
| #205 | 15 | 14 | One additional path is outside #207. |
| #204 | 14 | 13 | One additional path is outside #207. |
| #203 | 17 | 16 | One additional path is outside #207; GitHub reported it non-mergeable. |
| #199 | 8 | 6 | Two additional paths are outside #207; its base is older and GitHub reported it non-mergeable. |

These are **changed-path overlaps**, not a claim that every file's patch or resulting content is identical. PR #207's description says it integrates #203–#206 and retains the newer #204 clean-process recovery test rather than #199's older duplicate recovery test. Do not merge the component PRs independently while #207 is the integration candidate. After the integration decision, reconcile or close superseded PRs deliberately; check their unique documentation/tests first.

### Phase decision and next action

- **Phase 0 remains blocked.** CI is green on the audited head, and the branch is current with main, but the independent-review requirement is not met.
- Do not self-approve, fabricate a review, resolve nonexistent threads, or merge around this gate.
- Required owner/reviewer action: arrange an independent review of PR #207, triage any findings, and rerun all required workflows if code changes.
- Immediately before any future merge, re-fetch the PR and main, verify the latest head/base SHAs, changed files, review state, unresolved threads, and exact-head checks. Merge only if every gate is then satisfied.
- Once PR #207 is reviewed and safely integrated, the next planned engineering task is the bounded exact-rational Green's theorem generator described above. Stokes' theorem and the divergence theorem must remain marked incomplete until separately implemented and validated.

This Phase 0 audit did not modify executable source or tests. It did not run model training, step an optimizer on ULTRON weights, generate or download a production corpus, deploy Pages, mutate Supabase, call an external AI API, or launch remote compute. Training remains blocked pending separate explicit authorization.


## Phase 1 repository audit — 2026-11-28

**Status: implementation submitted for CI and independent review; not merged.** Phase 1 is tracked in [PR #208 — Audit repository correctness and add bounded performance benchmarks](https://github.com/ultron1846-oss/ULTRON/pull/208), stacked on the integrated readiness candidate PR #207 rather than directly on main.

- Branch: audit/repository-quality-phase1-2026-11-28
- Base branch: full-system-readiness-batch-7-2026-11-28 at 4b9308bcbc8a96b24af4c67a0a9bb90fd63ece85
- Latest code/test head with all five workflows passing: 15a7d518fd4aeadcd4166b792282f306600e1e2e.
- Latest audit-report update before this README edit: b0a81f6bc0139f4ff6c7b48de8f65e605d6c9e2c.
- PR #208 stacks on the PR #207 integration branch; 16 changed paths, open and unmerged. Current exact head must be refreshed after this README commit.
- Audit report: docs/PHASE1_REPOSITORY_AUDIT_2026-11-28.md.

### Confirmed fixes

1. Tokenizer resource budget: added max_tokens to MathTokenizer.tokenize/encode. Tokenization stops before materializing token objects beyond the budget. Both in-memory and indexed dataset adapters enforce max_sequence_length during tokenization, and inference bounds prompt encoding while reserving generation space. Added tokenizer, dataset and inference regression coverage.
2. Indexed dataset benchmark isolation: when this process owns tracemalloc, the benchmark measures its own peak. When a caller already owns the process-global tracer, it does not reset or stop that tracer and reports the benchmark-specific peak as unavailable. Added a regression proving prior caller allocations are not misreported and tracer state remains intact.
3. Inference API contract: compressed inference now normalizes invalid device input to the same clear ValueError used by ordinary inference. Added a negative test.
4. Browser memory listing: listRecords previously read every IndexedDB record using getAll(), sorted the full store in JavaScript, and only then applied the 100/500-row UI limit. IndexedDB v2 now creates a createdAt index on all four stores and listRecords reads a reverse cursor only until the requested limit. Migration backfills legacy missing timestamps with an empty sort key. Exported/imported backups remain schema version 1. Regression tests verify v1-to-v2 migration, legacy row retention, backup-version compatibility, and that requesting 25 records from a 1,500-record store visits exactly 25 cursor entries with no getAll() call.

### Benchmark harness

Added tools/benchmark_phase1.py and .github/workflows/phase1-benchmarks.yml. The PR-targeted job measures the trie tokenizer against a reference full-vocabulary scanner, a temporary synthetic disk-backed dataset fixture, small random-initialized CPU forward latency at sequence lengths 16/32/64, separate attention/router latency, checkpoint save/load, checkpoint-backed inference at several prompt sizes, and raw/gzip frontend asset transfer-size proxies. It uploads a JSON artifact. No device-dependent performance thresholds are added.

### Validation boundary and measured results

Latest code/test head 15a7d518fd4aeadcd4166b792282f306600e1e2e passed all five workflows:

| Workflow | Run ID | Result |
| --- | ---: | --- |
| Tests | [46116772850](https://github.com/ultron1846-oss/ULTRON/actions/runs/46116772850) | 130 passed, 0 failed |
| Python AI Core | [46116772844](https://github.com/ultron1846-oss/ULTRON/actions/runs/46116772844) | 734 tests passed; CPU forward/backward only, no optimizer step |
| Level 1 Math Tooling | [46116772851](https://github.com/ultron1846-oss/ULTRON/actions/runs/46116772851) | 5 passed, including the workflow's 5,000 randomized cases |
| Security/dependency audit | [46116772867](https://github.com/ultron1846-oss/ULTRON/actions/runs/46116772867) | Passed; npm audit 0 vulnerabilities; pip-audit no known vulnerabilities in the three declared groups |
| Phase 1 performance benchmarks | [46116772901](https://github.com/ultron1846-oss/ULTRON/actions/runs/46116772901) | Passed; JSON artifact uploaded as ultron-phase1-benchmark (artifact ID 15252171168) |

Benchmark conditions: GitHub-hosted Linux CPU runner, AMD EPYC 9V74, 4 logical CPUs exposed, Python 3.11.18, PyTorch 2.15.0+cpu, Node 22.23.5, one Torch CPU thread, seed 20261128, three warmups and 12 repetitions. The model was a 42,593-parameter random-initialized smoke model, batch 2, sequence lengths 16/32/64—not the 60M+ foundation model.

Measured results:
- Tokenizer: reference scanner about 129k tokens/s; trie about 1.10M tokens/s; observed 8.50x ratio on five fixed supported expressions (91 tokens/iteration).
- 3,500-row temporary indexed dataset: 1.292s index build, 23,958 rows/s sequential scan, random-access median 0.071ms and p95 0.083ms.
- Small model forward median: 0.758ms / 0.810ms / 0.963ms for sequence lengths 16 / 32 / 64. Attention component median 0.054ms; top-k router 0.024ms.
- Tiny checkpoint: 201,747 bytes. In the first successful measurement run, median save was 318.5ms and load 6.24ms; timings vary substantially between hosted CI runs. The later successful run measured about 6.14ms median save and 5.39ms load. Inference with two generated tokens: median 1.819ms / 1.921ms / 2.021ms for nominal 8 / 24 / 48 token prompts.
- Frontend assets: 127,907 raw bytes and 40,620 deterministic gzip bytes across 13 files.

The initial benchmark attempt failed because a test expression used unsupported tokenizer command \sin; the benchmark correctly rejected it. The fixture was changed to an expression composed only of supported vocabulary tokens. The corrected benchmark run above passed. The tokenizer scope itself was not expanded.

These are CI observations, not device-independent performance guarantees. The dataset is synthetic. The RSS figure is a process high-water mark, and tracemalloc excludes native SQLite/Torch/device allocations. No CUDA or full-size model profile was performed. Frontend byte counts are transfer-size proxies, not browser page-load measurements.

No local test commands were run because this environment could not clone the repository over its network. The audit is risk-based, not a line-by-line verification of every file. Full-size 60M+ memory/CUDA profiling, production dataset results, browser load timing and real iPad acceptance remain outstanding. PR #208 has not received independent review and remains unmerged. PR #207 itself also remains open pending its own independent review.

The audit report also records the second successful benchmark artifact and the browser-memory store fix. This README update itself creates a new PR head; exact-head workflows are being rechecked. Do not merge until those checks pass on the latest head and an independent review is recorded.

No ULTRON training, optimizer steps, model weight updates, production corpus generation/download, external AI API call, Supabase mutation, Pages deployment or remote training job occurred.


## Phase 2 mathematics curriculum and Green's theorem

**Status:** bounded Green's theorem family implemented; curriculum audit and evidence-backed registry updated; exact-head CI passed. PR #209 was subsequently merged (2026-11-28) without independent review; independent review of the merged tree remains pending.

### Repository state

- Repository: ultron1846-oss/ULTRON
- Branch: phase2/green-theorem-curriculum-batch-2026-11-28
- Latest source commit validated: 8bed24b56430413db2bef4703265bedc7178417a
- PR: [#209 — bounded exact-rational Green's theorem and curriculum evidence audit](https://github.com/ultron1846-oss/ULTRON/pull/209)
- Base: audit/repository-quality-phase1-2026-11-28, head 26d0d940b8f3a62edb5a682169049a0094b6a1c1 (PR #208). PR #208 is itself stacked on PR #207. Preserve the chain; do not merge the child PR independently.

### Coverage counts

Counts are computed from the scope-qualified combined registry and the validation evidence manifest—not from catalogue presence alone.

| State | Current candidate |
| --- | ---: |
| Catalogued scope entries | 255 |
| Generator available | 114 |
| Independently validated exercise topics | 63 |
| Benchmarked on a compatible trained checkpoint | 0 |
| Mastered on a compatible trained checkpoint | 0 |

University curriculum: **202 topics**, **62 generator-available**, **140 catalogued but not implemented**. The former Green_stokes_divergence_theorems umbrella is split into greens_theorem_rectangles, stokes_theorem, and divergence_theorem. Only the bounded Green rectangle family has a generator. Stokes and divergence remain incomplete.

The prerequisite graph covers all 202 university topics and 378 edges. The combined registry has 255 unique scoped IDs; raw linear_equations labels occur in Core, G7–8, and G8–9, but scoped ID collisions are zero.

### Green's theorem contract

tools/math_generators/university/green_theorem.py supports exact rational sparse polynomial vector fields P(x,y), Q(x,y) over non-degenerate axis-aligned rectangles with rational bounds.

- Total degree at most 5; at most 8 terms in each polynomial; at most 12 combined terms (the conservative operation budget may reject some lower-term cases).
- Coefficient numerator absolute value at most 1,000; denominator at most 100.
- Rectangle-bound numerator absolute value at most 100; denominator at most 20.
- Conservative estimated exact-operation budget at most 256.
- Counter-clockwise boundary integration is evaluated separately over all four rectangle edges. The area side separately computes dQ/dx-dP/dy and integrates over the rectangle.
- All arithmetic is exact Fraction; exact equality is required. Clockwise orientation reverses both signs.
- Invalid input, unsupported expressions, duplicate monomials, zero coefficients, booleans/floats in integer fields, excessive degree/terms/budgets, malformed rationals, unsupported orientation, and degenerate/reversed rectangles are rejected.
- verify_green_problem recomputes the integrals and reconstructs the entire expected generated object; changed answer, prompt, steps, metadata, ingredients, or extra fields fail verification.

This does not support arbitrary regions, curved boundaries, non-polynomial fields, general Green-theorem automation, Stokes' theorem, or the divergence theorem.

### Exact-head CI results

All five required workflows passed on exact code/docs candidate head 8bed24b56430413db2bef4703265bedc7178417a on 2026-11-28.

| Validation | Exact command / workflow | Result |
| --- | --- | --- |
| Python AI Core | python -m unittest discover -s tests/python -v | **742 tests passed** |
| CPU model smoke | python -m ultron_core.smoke --device cpu --batch 2 --sequence 8 | Forward/backward smoke passed; **no optimizer step or training** |
| Level 1 Math Tooling | pytest -q | **5 passed**, workflow includes 5,000 randomized cases |
| Node/frontend tests | npm ci then npm test | **130 tests passed** |
| Frontend/security checks | frontend workflow | Passed |
| Python dependency audit | pip-audit -r requirements-ai.txt; pip-audit -r requirements-test.txt; pip-audit -r requirements-seed.txt | No known vulnerabilities in all three declared groups |

Workflow run IDs:
- Python AI Core: [46119241376](https://github.com/ultron1846-oss/ULTRON/actions/runs/46119241376)
- Level 1 Math: [46119241434](https://github.com/ultron1846-oss/ULTRON/actions/runs/46119241434)
- Node tests: [46119241419](https://github.com/ultron1846-oss/ULTRON/actions/runs/46119241419)
- Frontend and dependency audit: [46119241429](https://github.com/ultron1846-oss/ULTRON/actions/runs/46119241429)

The repository was validated by GitHub Actions; no local clone or local test execution was available in this session. The successful runs do not establish performance on full-size ULTRON or a trained checkpoint. No generator throughput benchmark or trained-model math benchmark was run for this Phase 2 batch.

### Files changed in PR #209

- README.md
- docs/MATH_CURRICULUM_AUDIT_2026-11-28.md
- docs/PRETRAINING_READINESS.md
- docs/UNIVERSITY_PREREQUISITES.md
- tests/python/test_grade8_12_generators.py
- tests/python/test_greens_theorem_generator.py
- tests/python/test_math_coverage_audit.py
- tests/python/test_math_foundation.py
- tests/python/test_university_math_generators.py
- tests/python/test_university_prerequisites.py
- tools/math_generators/build_registry.py
- tools/math_generators/coverage_audit.py
- tools/math_generators/grade1_4/registry.json
- tools/math_generators/grade5_8/registry.json
- tools/math_generators/grade8_12/registry.json
- tools/math_generators/registry.json
- tools/math_generators/university/curriculum.json
- tools/math_generators/university/generators.py
- tools/math_generators/university/green_theorem.py
- tools/math_generators/university/prerequisites.json
- tools/math_generators/university/registry.json
- tools/math_generators/validation_manifest.json

### Review status, remaining risks, and next task

PR #209 has no independent submitted review or inline review threads, and must remain open. PR #208 and PR #207 also remain open pending their own independent reviews and exact-head checks. No merge has been performed.

Remaining work:
- 140 university topics currently have no registered generator.
- Zero topics are benchmarked on a compatible trained model; zero are mastered.
- Broad compound curriculum entries complex_numbers_and_topology and Taylor_and_Laurent_series need syllabus-level scope review before splitting.
- Global difficulty progression is not defined consistently across topic families. Green now defines difficulty levels 1–5 by maximum polynomial total degree; other families need explicit per-level progression.
- Grade-band prerequisite dependencies remain to be mapped separately.
- homogeneous_constant_coefficient_first_order_ODEs is implemented for y'=k*y; separable_first_order_ODEs is implemented only for the bounded rational power-law family y'=c*x^m*y^n. linear_first_order_variable_coefficient_ODEs and exact_first_order_ODEs remain catalogued but unimplemented.

**Next concrete task:** implement a bounded linear_first_order_variable_coefficient_ODEs family or proceed to a bounded vector-calculus integral family, each with an independent exact validator. Keep exact ODEs, second-order systems and numerical ODE schemes as distinct workstreams.


### Phase 2 follow-up — first-order ODE scope correction

- Branch: phase2/ode-scope-and-validator-2026-11-28
- Scope: replace the broad first_order_ODEs catalog label with four bounded families. homogeneous_constant_coefficient_first_order_ODEs is implemented for y'=k y; the separable_first_order_ODEs family is now implemented only for bounded rational power-law equations y'=c*x^m*y^n. Variable-coefficient linear and exact first-order ODE families remain incomplete.
- A new independent analytic validator checks the canonical exponential solution, derivative identity, initial value, difficulty-scaled parameter bounds, and the full generated problem object.
- Current candidate counts: 255 combined catalogue entries; 115 generator-available; 64 independently validated; zero trained-model benchmarks; zero mastered topics. University: 202 total, 62 generator-available, 140 not implemented; prerequisite graph 202/378.
- PR #210 exact head b0dd2e6793ba025523dbaf432a85fb3a155926ff passed all four required workflows, including 747 Python tests and Level 1's 5,000 randomized cases. The later separable-family implementation is validated separately in the PR #212 section below.

No training, optimizer step, production corpus generation/download, external AI API call, remote training job, model-weight publication, Supabase mutation, or Pages deployment occurred.


## Phase 2 ODE scope correction — exact-head validation complete

**Authoritative PR:** [#210 — Narrow first-order ODE coverage and add independent analytic validation](https://github.com/ultron1846-oss/ULTRON/pull/210)  
**Branch:** phase2/ode-scope-and-validator-2026-11-28  
**Exact code/docs head validated before this README-only handoff commit:** d77c2148e9db43c197203c57062c2f50b5d113e3  
**Base:** PR #209 branch at f4bd0f98a05ff72a956a02f80bfdaf20bdf92476  
**State:** All required exact-head CI workflows passed. PR #210 was subsequently merged (2026-11-28) without independent review; independent review of the merged tree remains pending.

### Registry and curriculum counts

- Combined catalogue entries: 255; unique scope-qualified IDs: 255.
- Generator available: 115.
- Independently validated exercise topics: 64.
- Compatible trained-checkpoint benchmarks: 0.
- Mastered topics: 0.
- University curriculum: 202 topics; 62 generator-available; 140 catalogued but not implemented.
- Prerequisite graph: 202 mapped nodes, 378 edges; graph tests verify no cycles or dangling/missing topic references.
- Repeated raw topic label: linear_equations occurs three times across Core, G7-8 and G8-9; these are separate scope-qualified entries, not an ID collision.

### ODE capability boundary

The broad first_order_ODEs row has been replaced by four entries:
- homogeneous_constant_coefficient_first_order_ODEs — implemented for y'=k*y, y(0)=y0, with an independent analytic validator.
- separable_first_order_ODEs — implemented only for y'=c*x^m*y^n with rational c, x0 and y0; m=0..3 and n=0..2 under difficulty bounds. The n=2 branch is explicitly restricted to domains where the solution denominator is nonzero.
- linear_first_order_variable_coefficient_ODEs — catalogued, not implemented.
- exact_first_order_ODEs — catalogued, not implemented.

The homogeneous generator is routed and emitted under the same scoped topic identifier in the generator, validator, tests, curriculum and registry. The registry builder now derives the university topic count from the curriculum rather than hard-coding it, and the test derives its expected coverage description from the registry rows.

### Exact-head CI — commit d77c2148e9db43c197203c57062c2f50b5d113e3

| Workflow | Run ID | Result |
| --- | ---: | --- |
| Node tests | [46121281354](https://github.com/ultron1846-oss/ULTRON/actions/runs/46121281354) | Passed |
| Python AI Core | [46121281373](https://github.com/ultron1846-oss/ULTRON/actions/runs/46121281373) | **747 tests passed**; CPU forward/backward smoke only |
| Level 1 Math Tooling | [46121281340](https://github.com/ultron1846-oss/ULTRON/actions/runs/46121281340) | **5 passed**; workflow includes 5,000 randomized cases |
| Security and dependency audit | [46121281405](https://github.com/ultron1846-oss/ULTRON/actions/runs/46121281405) | Passed; npm audit found 0 vulnerabilities; pip-audit found no known vulnerabilities in declared groups |

The Python run printed a PyTorch warning that NumPy was unavailable, but completed successfully. The forward/backward smoke explicitly records no optimizer step or training run. A GitHub Actions cache reservation warning also appeared after the successful test and smoke steps; the job concluded successfully. All validation was performed by GitHub Actions; no local clone/test run is claimed.

### Review chain and merge gate

- PR #207: open, unmerged, no independent submitted reviews or inline review threads.
- PR #208: open, unmerged, no independent submitted reviews or inline review threads.
- PR #209: open, unmerged, no independent submitted reviews or inline review threads.
- PR #210: open, unmerged, no independent submitted reviews or inline review threads.
- PR #211: closed, unmerged, superseded by PR #210 to avoid duplicate first-order ODE topic definitions.

The dependency chain is #207 → #208 → #209 → #210 → #212. No PR has been merged. Independent review of the entire stack, all required exact-head checks, and review of the diffs against the current bases are still required before merging.

### PR #210 files changed

- README.md
- docs/MATH_CURRICULUM_AUDIT_2026-11-28.md
- docs/PRETRAINING_READINESS.md
- docs/UNIVERSITY_PREREQUISITES.md
- tests/python/test_first_order_ode_generator.py
- tests/python/test_grade8_12_generators.py
- tests/python/test_math_coverage_audit.py
- tests/python/test_university_math_generators.py
- tests/python/test_university_prerequisites.py
- tools/math_generators/build_registry.py
- tools/math_generators/registry.json
- tools/math_generators/university/curriculum.json
- tools/math_generators/university/generators.py
- tools/math_generators/university/ode_first_order.py
- tools/math_generators/university/prerequisites.json
- tools/math_generators/university/registry.json
- tools/math_generators/validation_manifest.json

### Remaining mathematical backlog

The university catalogue currently has 140 topics without generators. Stokes' theorem and divergence theorem remain incomplete. The compound labels complex_numbers_and_topology and Taylor_and_Laurent_series need review. Per-topic difficulty progressions remain non-comparable across families; Green's degree-based levels and ODE coefficient-magnitude levels are family-specific, not a common scale. Grade-band prerequisite dependencies are not yet mapped. No trained-checkpoint benchmark or mastery evidence exists.

**Next implementation:** a bounded variable-coefficient linear first-order ODE family with an independent exact validator, or a vector-calculus double-integral family; keep exact equations and higher-order ODEs separate until implemented.

No ULTRON training, optimizer step, production corpus generation/download, external AI API call, remote training job, Supabase mutation, deployment, or model-weight publication occurred.


## Phase 2 follow-up — bounded separable first-order ODE family

**Branch:** phase2/separable-first-order-ode-family-2026-11-28  
**Base:** PR #210 exact validated head b0dd2e6793ba025523dbaf432a85fb3a155926ff  
**PR:** [#212 — Add bounded exact separable first-order ODE family](https://github.com/ultron1846-oss/ULTRON/pull/212)  
**Exact validated head:** 094c0bcb51e2449bebe62875dce3f5e85bb33b9f  
**Status:** all four required exact-head GitHub Actions workflows passed; PR #212 is open and unmerged pending independent review.

The separable_first_order_ODEs entry is now implemented only for the family y'=c*x^m*y^n with rational c, x0 and y0, c nonzero, y0 positive, m<=min(3,d-1), n<=min(2,floor((d-1)/2)), and difficulty d from 1 through 5. Rational input numerators are bounded by 2d (global absolute cap 10) and denominators by d (global cap 5). The n=0, n=1 and n=2 branches return polynomial, exponential and reciprocal closed forms respectively. For n=2, the returned local solution states that it is valid only where its denominator is nonzero.

The independent validator checks exact derivative coefficient identities and initial-value substitution for the three forms, then checks canonical prompt, answer, steps, metadata and ingredients. Tests cover 500 deterministic seeds, all branches, m=0..3, difficulty bounds, metamorphic initial conditions, tampering, malformed rational pairs, booleans/floats, invalid exponents and seed/difficulty boundaries. The coverage audit moves to 115/255 generator-available and 64/255 independently validated; university coverage is 62/202 generator-available and 140/202 not implemented. Benchmarked=0 and mastered=0 remain unchanged; the prerequisite graph remains 202 nodes/378 edges.

No general separable ODE support is claimed; variable-coefficient linear and exact first-order equations remain separate unimplemented topics. No training, optimizer step, corpus generation/download, deployment, or model-weight publication occurred.

### PR #212 exact-head CI — 094c0bcb51e2449bebe62875dce3f5e85bb33b9f

| Workflow | Run ID | Result |
| --- | ---: | --- |
| Node tests | [46122281193](https://github.com/ultron1846-oss/ULTRON/actions/runs/46122281193) | Passed |
| Python AI Core | [46122281223](https://github.com/ultron1846-oss/ULTRON/actions/runs/46122281223) | **753 tests passed**; CPU forward/backward smoke only, no optimizer step |
| Level 1 Math Tooling | [46122281237](https://github.com/ultron1846-oss/ULTRON/actions/runs/46122281237) | **5 passed**, workflow includes 5,000 randomized cases |
| Security and dependency audit | [46122281197](https://github.com/ultron1846-oss/ULTRON/actions/runs/46122281197) | Passed; npm audit found 0 vulnerabilities; pip-audit found no known vulnerabilities in declared dependency groups |

The first PR #212 Python attempt exposed a stale registry-order/status assertion (not an ODE identity failure). The university registry was regenerated in the builder's exact field order and its test was corrected; the subsequent exact-head run above passed. Python AI Core emitted a non-fatal warning that NumPy was unavailable; all 753 tests and the CPU smoke completed successfully.

### PR #212 merge gate and file inventory

PR #212 is open and unmerged; it has no independent submitted review or inline review thread. It is stacked on PR #210. The parent chain #207, #208, #209 and #210 is also open/unmerged and has no independent reviews. PR #211 is closed unmerged as a duplicate competing ODE definition superseded by #210.

PR #212 changed: README.md; docs/MATH_CURRICULUM_AUDIT_2026-11-28.md; docs/PRETRAINING_READINESS.md; docs/UNIVERSITY_PREREQUISITES.md; tests/python/test_math_coverage_audit.py; tests/python/test_separable_first_order_ode.py; tests/python/test_university_math_generators.py; tools/math_generators/registry.json; tools/math_generators/university/curriculum.json; tools/math_generators/university/generators.py; tools/math_generators/university/ode_separable.py; tools/math_generators/university/registry.json; tools/math_generators/validation_manifest.json.



## Phase 2 curriculum scope expansion — 2026-11-28

**Current implementation branch:** `phase2/curriculum-scope-expansion-batch-8-2026-11-28`  
**Proposed PR:** [#213 — Split over-broad curriculum labels and add three independently checked mathematics families](https://github.com/ultron1846-oss/ULTRON/pull/213)  
**Base:** PR #212 head `dc0ee7763b2a7c6e7f01e9e310a25da8975fb573`.  
**Validated head:** `3ad04c01bfe48bd0debf46017e9351d017c6ae4a`. All required exact-head GitHub Actions workflows passed.

### Scope corrections

Broad catalogue entries remain visible but are no longer marked generator-available when the actual template supports only a narrow subfamily. This batch scopes the former Taylor, multiple-integral, change-of-variables, line-integral, surface-integral, and vector-calculus templates to explicit narrow IDs. The compound complex-number/topology and complex Taylor/Laurent entries are split. General Taylor series, multiple integrals, complex topology, complex Taylor series, Laurent series, change of variables, line integrals, surface integrals, and vector calculus remain incomplete where no general implementation exists.

### New independently checked families

- Exact rational complex arithmetic: addition, multiplication, conjugation, and squared modulus.
- Exact affine-polynomial double integrals over bounded axis-aligned rectangles, with Fubini and rectangle-additivity checks.
- Homogeneous variable-coefficient linear first-order ODEs restricted to `y' + a*x^m*y = 0`, `m ∈ {1,2}`, with an exact log-derivative and initial-value validator.

The existing degree-two Taylor template is renamed `quadratic_Taylor_polynomials`; it is not reported as general Taylor-series support. Existing narrow calculus templates now have IDs naming their supported structures.

### Current candidate coverage

- University curriculum: **211 topics**, **64 generator-available**, **147 catalogued but not implemented**.
- Combined registry: **264** scope-qualified entries, **117 generator-available**, **66 independently validated**.
- Trained-checkpoint benchmarks: **0**. Mastered topics: **0**.
- University prerequisite graph: **211 nodes**, **397 edges**; validator checks complete mapping, topological order, dangling references, duplicate edges, and cycles.

These are registry/evidence counts, not ULTRON model capability. No training, optimizer step, production corpus generation/download, external AI API, remote training job, deployment, or model-weight publication was performed. Continue with dependency-aware bounded topic families and per-topic difficulty semantics; do not convert catalogue entries into generated/validated/mastered claims without evidence.


### Exact-head validation — `3ad04c01bfe48bd0debf46017e9351d017c6ae4a`

| Workflow | Run ID | Result |
| --- | ---: | --- |
| Node Tests | [46140324038](https://github.com/ultron1846-oss/ULTRON/actions/runs/46140324038) | Passed |
| Python AI Core Tests | [46140323910](https://github.com/ultron1846-oss/ULTRON/actions/runs/46140323910) | Passed; CPU forward/backward smoke only, no optimizer step |
| ULTRON Level 1 Math Tooling | [46140323952](https://github.com/ultron1846-oss/ULTRON/actions/runs/46140323952) | Passed; workflow includes 5,000 randomized cases |
| Security and dependency audit | [46140323947](https://github.com/ultron1846-oss/ULTRON/actions/runs/46140323947) | Passed |

These runs are all attached to the exact PR #213 head above. No local test execution is claimed. No ULTRON training, optimizer update, or corpus generation was performed.


## Phase 2 multifield expansion — batch 9

**Implementation branch:** `phase2/curriculum-multifield-batch-9-2026-11-28`  
**Proposed PR:** #214, based on PR #213's reviewed source head `efcadcacd459f7a2049d2247ac1dfbf91dcf187f`. Exact-head CI is pending for this branch.

Five bounded families have been added with dedicated validators and 500-seed independent regression tests:

- Polynomial vector-field line integrals along straight segments, total degree at most two, with orientation-reversal checks.
- Quadratic-polynomial double integrals over rational rectangles, with independent Fubini-order and rectangle-additivity checks.
- Affine solutions of constant-coefficient first-order transport PDEs, checked by partial derivatives, PDE residual, and a point condition.
- Exact binomial probabilities, checked by PMF normalization, expected value, and variance.
- Finite connected simple graphs, checked by independent adjacency traversal, degree recomputation, and the handshaking identity.

Standalone batch 9 coverage before theorem integration: **216 university topics**, **69 generator-available**, **147 not implemented**; **269 combined entries**, **122 generator-available**, **71 independently validated**; **216 prerequisite nodes and 409 edges**. Benchmarked topics remain **0** and mastered topics remain **0**. These are generator/validation registry counts, not trained-model capability.


### PR #213 exact-head CI reference

PR #213 head `efcadcacd459f7a2049d2247ac1dfbf91dcf187f` passed:
- Node Tests: [46140599342](https://github.com/ultron1846-oss/ULTRON/actions/runs/46140599342)
- Python AI Core: [46140599348](https://github.com/ultron1846-oss/ULTRON/actions/runs/46140599348)
- Level 1 Math Tooling: [46140599474](https://github.com/ultron1846-oss/ULTRON/actions/runs/46140599474)
- Security/dependency audit: [46140599346](https://github.com/ultron1846-oss/ULTRON/actions/runs/46140599346)

The Python workflow used a CPU forward/backward smoke only and did not perform an optimizer step.


## Phase 2 vector-calculus theorem follow-up — 2026-11-28

**Candidate branch:** `phase2/vector-calculus-theorem-families-2026-11-28`, based on PR #213 head `efcadcacd459f7a2049d2247ac1dfbf91dcf187f`.

This batch adds:
- `stokes_theorem_horizontal_rectangles`: affine field (F=(P,Q,0)), horizontal axis-aligned rectangle, upward normal, counter-clockwise boundary. Tests independently integrate each boundary edge and compare with the curl surface integral.
- `divergence_theorem_axis_aligned_boxes`: diagonal linear field (F=(ax,by,cz)) on an axis-aligned rectangular box. Tests independently recompute six outward face fluxes and compare with the volume integral of divergence.

Broad `stokes_theorem` and `divergence_theorem` remain catalogued but unimplemented. Candidate coverage: 213 university topics; 66 generator-available; 147 unimplemented; 213 prerequisite nodes / 401 edges; 266 combined entries; 119 generator-available; 68 independently validated; zero trained-checkpoint benchmarks; zero mastered topics. Exact-head validation is pending.


## Phase 2 — integrated candidate validation — 2026-11-28

**Integrated branch:** `full-system-readiness-batch-7-2026-11-28` (PR #207, still open against `main`). The Phase 2 implementation is merged into this candidate through PRs #217 → #213 → #212 → #210 → #209 → #208.

**Coverage evidence:**
- University catalogue: **218 topics**, **71 generator-available**, **147 catalogued without generators** (32.6% generator availability).
- Combined registry: **271 scope-qualified entries**, **124 generator-available**, **73 independently validated**.
- Prerequisite graph: **218 nodes / 413 directed edges**.
- Compatible trained-checkpoint benchmarks: **0**. Mastered topics: **0**.

**PR #207 exact code-head validation** at `5e7db5bb9b59e4a441a1c4def80bd53fa08ad83a`: Node Tests `46144329310` passed; Python AI Core `46144329307` passed (772 tests; CPU forward/backward smoke only, no optimizer step); Level 1 Math Tooling `46144329301` passed (5,000 randomized cases); Security/dependency audit `46144329312` passed.

PR #208's exact integrated head also passed its five workflows, including the Phase 1 benchmark: Tests `46144035743`, Python `46144035740`, Level 1 `46144035753`, Security/dependency `46144035729`, and benchmark `46144035783`.

Historical note: the earlier PR #207 candidate was based on `2ba3340dbc841699ad98e651c86f2e227be8cac0`. The conflict-resolved head `3b4cccd18f434ccb58b5f016e22c5101fc9427bc` is based on current main `0d62a59433398d254f947ef9a9f8a5cb48b08ff3`. Its fresh Node, Level 1 Math Tooling, and Security/dependency workflows passed; Python AI Core was in progress when this handoff was written. The PR is mergeable; merge remains gated on Python AI Core. No ULTRON training, optimizer step, or production corpus generation was performed.

No ULTRON training, optimizer step, production corpus generation/download, remote training, external AI API, deployment, Supabase mutation, or model-weight publication was performed.


## Conflict-resolution handoff — 2026-11-28

PR #207 was reconciled against current `main` with a three-way comparison. All 127 PR-changed paths were carried forward; the six overlapping files were merged rather than blindly overwritten. The updated branch preserves the merged Phase 3 dataset work (#220) and checkpoint/evaluation work (#204). Merge only when all required workflows pass.

## Final merge handoff — 2026-11-28

**Integrated main revision:** `3d1c4602f3f1ca2d96e2496a9c0fddf2f46b52c9` (at time of this handoff).

### Completed merges

The full-system integration PR #207 was squash-merged as `85412fd62c7893f435f8bf14b45d649d5f92591a`. Its integrated tree contains the Phase 2 curriculum work plus the tokenizer/model architecture audit, frozen evaluation and checkpoint recovery, checkpoint-backed inference/compression, and website runtime/security work. The standalone PRs #199, #203, #205 and #206 were closed as superseded because their implementation and tests were carried into #207; they were not independently merged into `main`.

The following Dependabot maintenance PRs were then merged after their exact-head checks passed:

| PR | Change | Merge commit |
| --- | --- | --- |
| #222 | `actions/setup-node` v4 → v7 | `4f5415e7ab611448b70ed204b82eba1d0052ea28` |
| #221 | `actions/setup-python` v5 → v7 | `45f6b49d3b399cd7e5fd06ee4edfa1724785ce63` |
| #223 | `actions/upload-artifact` v4 → v7 | `b6d91a89d2ac82e4739a8977251ffad866de1497` |
| #224 | TypeScript v5.8.3 → v7.0.2; corrected the version-contract test to validate manifest/lockfile consistency | `63de9c10b7fdadcec3bca95954754a11a2c1924f` |
| #225 | `actions/checkout` v4 → v7 | `cee41f1af02fadd856a64f1ce40c54ac91476fd2` |
| #226 | Optional seed-data dependency bound: `huggingface_hub>=0.27,<3` | `3d1c4602f3f1ca2d96e2496a9c0fddf2f46b52c9` |

### Validation and current status

- Each merged maintenance PR passed its exact-head Node, Python AI Core, Level 1 Math Tooling, and Security/dependency workflows. PR #224 required two test corrections before all checks passed.
- On integrated revision `85412fd...`, post-merge Node, Python AI Core, Python dependencies, Level 1, frontend/build, and GitHub Pages deployment checks passed.
- On maintenance-integrated revision `3d1c460...`, the Pages build/deployment, build, frontend, Node, and Python dependency checks passed. Python AI Core and Level 1 Math Tooling were still running when this handoff was written; verify their final conclusions against the commit's check-runs before treating the final maintenance revision as fully green.
- At this handoff, GitHub reported **zero open pull requests**.

The historical Phase 0 review-gate and PR #207 "open/unmerged" notes above describe the pre-merge snapshot. They are superseded by the explicit merge recorded here; they are retained as historical audit evidence, not the current repository state.

### Remaining owner acceptance / limits

Automated CI and static/mock contracts do not replace manual iPad Safari acceptance, live provider/runtime integration and quota/persistence checks, Supabase owner configuration, secret-scanning/license decisions, or target-device memory/performance profiling. The website RAM slider and exported runtime config are still preferences, not physical resource enforcement. There is no trained checkpoint or model-accuracy evidence; a catalog entry or generator does not imply a mastered capability.

**Safety boundary:** no ULTRON training, optimizer step on ULTRON weights, production corpus generation/download, external AI API call, Supabase mutation, or remote training execution was performed. Do not begin training without separate explicit authorization.

### Next session

1. Confirm all check-runs on the final `main` head are green after this README update.
2. Resolve any new Dependabot PRs only after reviewing their diffs and passing exact-head CI.
3. Continue owner acceptance and remaining engineering gaps from [the full-system readiness report](docs/FULL_SYSTEM_READINESS_2026-11-28.md) and [the Phase 2 curriculum report](docs/PHASE2_MATH_CURRICULUM_COMPLETION_2026-11-28.md).
4. Preserve the no-training authorization boundary.



## Phase 6 completion and next task — 2026-11-30

PR [#233 — full foundation resource profile without training](https://github.com/ultron1846-oss/ULTRON/pull/233) ran on exact head `3c9a1320087fc3dff72cdc76b48753392abd1290`. Full-size workflow [46341089733](https://github.com/ultron1846-oss/ULTRON/actions/runs/46341089733) succeeded, all seven exact-head checks passed, and the uploaded JSON artifact was reviewed.

- Actual foundation model: **63,400,451 total / 61,826,048 trainable parameters** (formula and module enumeration match).
- Six CPU inference/backward cases completed. Median latency: **28.3–71.0 ms**; peak RSS after backward: **845.6–878.2 MB**.
- Checkpoint: **257,608,979 bytes**; save/load: **0.650/0.682 s**; parameter fingerprint preserved.
- Estimated FP32 weights + gradients + AdamW moments: **995,514,380 bytes**; optimizer state was not allocated.
- Random initialization and synthetic token IDs only; no dataset, optimizer, optimizer step, parameter update, or training. Sparse top-k means some unselected experts naturally had no gradient in certain cases.
- Hosted CPU figures are not iPad/device, free-cloud, or trained-quality measurements.

See [the detailed Phase 6 report](docs/PHASE6_FOUNDATION_PROFILE_REPORT_2026-11-29.md) and [pretraining readiness](docs/PRETRAINING_READINESS.md).

**Completed:** the read-only **Code Statistics** website view is merged in PR #234 and is CI-verified from tracked source files. The next engineering work is Phase 8 evaluation isolation and benchmark/reporting; see the current handoff below.

No ULTRON training or production data generation is authorized by this handoff.


## Current engineering handoff — Prompt 7 training-engine safety and synthetic recovery

- Repository: `ultron1846-oss/ULTRON`
- Base: `main` at `1ac8c6f69cf2011fd2d6e77b2c5c8694adaade87`.
- Branch: `phase7/training-engine-safety-recovery-2026-11-30`.
- PR: [#238 — training safety and synthetic recovery validation](https://github.com/ultron1846-oss/ULTRON/pull/238).
- Synthetic test implementation revision before the Code Statistics/doc snapshot: `b2e04f84295148a2608d0b2f23b02f7f02d86fd3`; code-stat snapshot commit: `80834a639e989b2eaed2f3a93232ec5d7d4e9549`.
- Files added/updated in PR #238: `tests/python/test_synthetic_training_recovery_equivalence.py`, `docs/OPTIMIZER_CONTRACT.md`, `docs/TRAINING_ENGINE_SAFETY_AUDIT_2026-11-30.md`, `docs/TRAINING.md`, and `code-stats.json`.
- Validation status: all seven exact-head PR #238 checks passed on `f542d73d57f912449b143804c4b068b899c7d1dd`: phase1-benchmarks, verify-statistics, Node, frontend, Python core, Level 1 tests, and Python dependencies. No independent review is recorded yet; do not merge until that gate is satisfied.
- Intended tests: exact interrupted-vs-uninterrupted four-step recovery with a synthetic one-parameter CPU model, AdamW, StepLR, restored Python/Torch RNG and sampler state; equal-token FP32 gradient-accumulation comparison; invalid authorization, synthetic OOM, and resource-monitor-failure cleanup. Existing controller/checkpoint/resource test suites remain part of CI.
- No `NeuroSparseModel` or foundation weights are instantiated by the new synthetic test. No ULTRON optimizer step, training run, production data generation/download or remote job has been started.
- Review/merge: requires independent review, all required checks on the exact latest head, and no unresolved blocking comments. The author cannot self-approve.
- Limitations: wall-time and memory budgets are boundary-sampled; no hard interruption of an in-flight operation is promised. FP16/GradScaler and a checkpoint storage quota are not implemented. Exact resumed-vs-uninterrupted evidence is limited to the pinned CPU synthetic fixture; target-runtime/device and cross-cloud persistence remain owner actions.
- Next task: reconcile Phase 8 PR #239 with the latest Phase 7 base, resolve its dirty merge state, then complete independent review and verify exact-head CI. PR #239 currently has seven green checks on `54fb88a1dada6cf0acf2dee589249a4f70a07d62`, but GitHub reports `mergeable_state=dirty` because its base branch advanced; it also has no independent review.

Training remains disabled until the separate final authorization gate is satisfied. PR state as of 2026-11-30: #238 was open with green checks and no review (it merged into `main` later that day); #239 was open with seven checks green against its advanced Phase 7 base and no review (it later merged into that phase7 base only, never `main` — see the PR #250 handoff below).


## Phase 8 evaluation isolation — integration candidate

The stale PR #249 branch (81 commits ahead, 9 behind, diverged) was closed without merging. Clean mainline integration is in PR #250, based directly on current main. The Phase 8 implementation adds split-bound checkpoint/training safeguards, immutable frozen evaluation manifests, leakage checks, reference-independent baselines, and report schema v5. This is infrastructure only: no model evaluation or training is authorized. Exact-head CI and review are required before merge.


## Source statistics refresh — Phase 8 integration candidate

The candidate tree currently counts **42,064 source lines across 239 tracked source files**: **37,531 code lines**, **283 full-line comments**, and **4,250 blank lines**. Python: **38,253 total / 34,019 code / 254 comments / 3,980 blank**. The snapshot has been updated; exact-head code-statistics CI is still required to verify it. Historical counts elsewhere in this README refer to earlier commits.


## Handoff — 2026-12-01 — Phase 8 PR #250 (superseded 2026-12-02)

This section supersedes older handoff statements above that refer to PR #239 as the next integration target or describe Phase 8 CI as pending. PR #249 was closed without merging its diverged history; clean integration is [PR #250](https://github.com/ultron1846-oss/ULTRON/pull/250), based on current main at `8fc7fb9442056f4b309a458a15eed52f21a9b384` and currently 7 commits ahead / 0 behind.

All eight exact-head checks passed at `68ba7018e8286a5cc4e1c45bc8e44b3ab6aac11d`: Node tests, Python AI Core (897 tests plus non-training smoke/benchmark), Level 1 Math Tooling (5,000 randomized cases), code statistics, frontend/security/dependency audit, Phase 1 benchmark, and full foundation resource profile. The profile confirmed 63,400,451 total / 61,826,048 trainable parameters; checkpoint size 257,609,043 bytes; tested peak RSS approximately 0.85–0.88 GB; and `training_performed: false`.

The source statistics snapshot **42,064 lines / 239 tracked source files** (37,531 code, 283 full-line comments, 4,250 blank; Python 38,253 total) is now verified by exact-head code-statistics CI.

No independent review has been submitted. PR #250 was merged into `main` on 2026-12-02 (merge commit `d414c9f`) by repository-owner instruction, without the independent-review gate; all eight of its final-head checks (Node, Python AI Core, Level 1, code statistics, frontend/security/dependency audit, Phase 1 benchmark, foundation profile, Python dependencies) show passing on GitHub. No model evaluation, training, optimizer step, production corpus generation/download, remote training, external AI API, Supabase mutation, or weight publication was performed or authorized.


## Phase 15 — evaluation infrastructure candidate

Phase 15 is limited to learning-quality evaluation infrastructure until an approved trained checkpoint exists. The candidate adds caller-supplied confidence calibration (Brier score, fixed-width ECE/reliability bins, answer coverage, Wilson interval, and high-confidence error rate) bound to a frozen benchmark digest. It invokes no model and performs no training. See [Phase 15 evaluation infrastructure](docs/PHASE15_EVALUATION_INFRASTRUCTURE.md).

This candidate has since been integrated: PR #250 and the Phase 15 PRs #251–#260 merged into `main` on 2026-12-02 with green exact-head checks, consolidated by PR #261. Independent review remains absent for the stack. Phase 17 acceptance testing remains deferred to the user. Training, optimizer steps, model evaluation, production corpus generation, remote execution, external AI APIs, and Supabase mutations remain unauthorized.


## Phase 15 chunk 2 — stratified evaluation infrastructure

Branch `phase15/stratified-evaluation-2026-12-01` adds `evaluate_stratified_predictions` in `ultron_core/evaluation_stratification.py`. It reports caller-supplied predictions by externally curated transfer category and by fixed whitespace-delimited prompt word-count buckets (0–32, 33–128, 129+). Each subgroup is evaluated against the same frozen benchmark digest; transfer-label mapping has a separate digest and provenance field. Independent label review remains required. The buckets are not tokenizer sequence lengths.

The added tests cover exact subgroup totals, missing/extra/empty transfer labels, invalid manifest/provenance, and bucket boundaries. No model invocation, training, optimizer step, production corpus generation, or remote execution occurred. This is a stacked Phase 15 infrastructure candidate; exact-head CI and independent review remain required. Phase 17 acceptance testing remains deferred.


## Phase 15 chunk 3 — independently labeled quality fixtures

The candidate adds `evaluate_quality_fixture_predictions` for fixture-scored invalid-premise detection and explanation/final-answer consistency. It reports confusion matrices, coverage and abstentions, accuracy/Wilson interval, precision, recall, specificity, and F1. The benchmark and fixture-label set have separate SHA-256 bindings, and label provenance is recorded.

The function scores caller-supplied judgements only; it does not automatically identify invalid premises, inspect explanation semantics, or validate proofs. Independent fixture-label review remains required. No model invocation or training occurred. See `docs/PHASE15_EVALUATION_INFRASTRUCTURE.md`.


## Phase 15 chunk 4 — evaluation provenance contract

Added `bind_evaluation_report_provenance` to bind a future approved model-only evaluation report to checkpoint, model-config, tokenizer, task-serialization, inference-settings, and runtime digests. It requires a frozen benchmark, report schema v5, explicit model-evaluated/training flags, and tools disabled. The report and metadata receive canonical SHA-256 digests.

This contract does **not** inspect checkpoint bytes and explicitly marks artifact integrity as unverified; the future checkpoint loader must perform that verification. It does not invoke a model or authorize evaluation/training. Exact-head CI and independent review remain required; Phase 17 acceptance remains deferred.


## Phase 15 chunk 5 — paired stratified regression

Added `compare_stratified_evaluation_reports` to compare same-manifest reference/candidate reports across overall metrics, curated transfer categories, and prompt word-count buckets. It requires identical benchmark and transfer-label digests plus matching bucket definitions, and propagates regression flags from the existing schema-v5 comparison logic.

Tests cover unchanged reports, a deterministic regression fixture, and rejection of incompatible benchmark/label bindings. This is an aggregate diagnostic only—not a significance test or permission to select/tune on final evaluation data. No model invocation or training occurred.


## Phase 15 infrastructure chunk 2 — stratified calibration

The current Phase 15 candidate adds caller-supplied frozen transfer-category and deterministic input-character-length calibration strata. Each stratum is bound to the same frozen benchmark SHA-256 and reports calibration/accuracy metrics. Category labels are independently frozen and verified against a caller-provided mapping SHA-256; length buckets are character counts, not tokenizer tokens. The implementation is infrastructure only: no model invocation, training, production corpus generation, or model-quality claim. See `docs/PHASE15_EVALUATION_INFRASTRUCTURE.md`.


## Phase 15 infrastructure chunk 3 — reviewed fixture metrics

The candidate now includes a digest-bound, fixture-only evaluator for invalid-premise detection and explanation/final-answer agreement. It accepts only independently reviewed labels and caller-supplied detector outcomes; it does not inspect explanations or invoke ULTRON. No model evaluation or training is performed.


## Phase 15 infrastructure chunk 4 — evaluation provenance

The Phase 15 candidate adds a deterministic provenance envelope that binds a completed schema-v5 evaluation report to checkpoint, config, tokenizer, task-serialization, inference-settings, benchmark, runtime, and device metadata. It validates and hashes supplied metadata only; it does not load weights or invoke ULTRON.


## Phase 15 infrastructure chunk 5 — paired regression reporting

The Phase 15 candidate adds transfer-category exact-answer reports and a provenance-checked paired checkpoint comparison on the same frozen benchmark. It reports per-topic, per-difficulty, and per-transfer-category deltas and thresholded regression flags without loading checkpoints or running inference.


## Phase 15 chunk 6 — final evaluation split guard

A final-split policy helper now requires declared independent semantic-duplicate/transfer-label review, leakage audit, a frozen manifest digest, and reporting-only use. It rejects declared training, checkpoint/model selection, prompt/threshold tuning, or calibration fitting on the final split. This is a metadata guard, not an external audit.


## Current Phase 15 handoff — six chunks (2026-12-02)

Phase 15 now has six implementation chunks stacked in PRs **#251 → #252 → #253 → #254 → #255 → #256**, with Phase 8 integration PR **#250** as the root. Chunk 6 adds the final-evaluation reporting-only/no-tuning metadata guard.

All Phase 15 stack PRs (#250–#260) were merged into `main` on 2026-12-02 by repository-owner instruction; every one of their final-head check runs shows passing on GitHub. Independent review submissions and inline review threads remain absent for the stack; the merged tree combines this six-chunk evaluation-infrastructure series (#251–#256) with the stratified-evaluation metrics series (#257–#260). PR #261 then consolidated the series (which had merged only into stacked branches) together with the bounded exact-rational parsing work; all seven of its checks passed on its exact head before it merged on 2026-12-02.

No approved trained checkpoint exists. The six chunks are evaluation infrastructure and fixture contracts—not model-quality evidence. No model evaluation, training, optimizer step, production corpus generation/download, remote execution, external AI API, Supabase mutation, or weight publication was performed or authorized. The final evaluation split is reporting-only; Phase 17 acceptance remains user-deferred.


Tracked-source snapshot at six-chunk stack integration (now historical): **43,199 lines across 239 source files** (**38,581 code**, **284 full-line comments**, **4,334 blank**). Python: **39,388 total / 35,069 code / 255 comments / 4,064 blank**. This snapshot is generated from tracked files and verified by the code-statistics workflow; older counts above are historical.


## Exact-head validation snapshot — 2026-12-01 (historical)

PR #255's corrected exact head `b395025fc9ccf548a73f695914d6cf05b4eec375` passed Python AI Core, Node, code statistics, Level 1 Math Tooling, and security/dependency checks. At the time of this snapshot PR #256 was at `08bbee67db986687eaa45d6c444d23de2090a6ef` with Node, code statistics, and frontend checks passed and Python AI Core, Level 1, and Python dependency audit still running. Superseded: the whole stack (#250–#260) merged into `main` on 2026-12-02 and every final-head check now shows passing, including #256's. Independent reviews remain absent for the entire stack.
