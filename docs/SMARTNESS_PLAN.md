# Making ULTRON Smart — Measurement-First Plan

**Status:** proposed · **Owner decision required:** Phases 4–6 only · **Author:** agent session 2026-12-02

This plan exists because "smarter" is currently unfalsifiable. We have a 63,400,451-parameter
from-scratch model that has trained on one topic, for a few hundred steps, and **no measured
accuracy number anywhere in the repository**. Every phase below is ordered so the next change can
be judged by a number, not a feeling.

---

## 0. What "smart" means here (definition of done)

**Smart = exact-answer accuracy on a frozen, held-out set of math problems, per topic.**

Not training loss. Loss is a proxy; it can fall while accuracy stalls. The scoreboard is:

```
topic                     examples   correct   exact-accuracy
arithmetic                  200          ?         ?%
rational_arithmetic         200          ?         ?%
linear_equations            200          ?         ?%
polynomial_derivative       200          ?         ?%
polynomial_definite_integral 200         ?         ?%
matrix_determinant_2x2      200          ?         ?%
linear_system_2x2           200          ?         ?%
matrix_inverse_2x2          200          ?         ?%
```

Definition of "good enough to matter":

| Level | Requirement |
|---|---|
| **L1 — usable with verification** | ≥80% exact on a topic, and 100% of emitted answers pass the deterministic verifier |
| **L2 — better than today's parser** | ≥ parser accuracy on every topic the parser supports |
| **L3 — shippable to the site** | L2 + every answer is tool-verified + public claims updated |

Anything below L1 stays out of the website. That is a product rule, not a technical one: a model
that is wrong 40% of the time makes the site worse than the deterministic engine it replaces.

---

## 1. What exists today (measured, not assumed)

| Asset | Reality |
|---|---|
| Model | `NeuroSparseConfig.foundation()` — 63,400,451 total / 61,826,048 trainable, from scratch, MathTokenizer, `max_sequence_length=2048` |
| Training-side topics | **8 topics** (`data_generation.SUPPORTED_TOPICS`): arithmetic, rational_arithmetic, linear_equations, polynomial_derivative, polynomial_definite_integral, matrix_determinant_2x2, linear_system_2x2, matrix_inverse_2x2 |
| Curriculum registry | **271 topics** across Core + G1-2 … G11-12 + University (`tools/math_generators/registry.json`) |
| Curriculum generators | **119 topics have a working, self-verifying generator** (measured: `tools/curriculum_readiness.py`); 152 topics are catalogue-only placeholders |
| Trainable today | **8** — the tools' 111 generated topics cannot enter the training pipeline (see Phase 1b) |
| Actually trained | **arithmetic only** (notebook `TOPICS = ("arithmetic",)`) |
| Sequence format | `Question: {input}\nAnswer: {target}` + BOS/EOS — **causal loss over the whole sequence; the question tokens are not masked** |
| Training control | one-pass controller, per-call `max_steps` ≤ 1000, auto-continue passes, resumable sampler, verified checkpoints |
| Inference | `InferenceEngine.generate()` (bounded greedy), `run_model_only_evaluation()` (greedy, no tools, scored by the independent exact-answer evaluator) |
| Evaluation infra | Phase 15: frozen evaluation, provenance binding, stratification, paired regression comparison |
| Measured speed | ~7 s/step, CPU, batch 1, fp32 (sandbox measurement; Colab is comparable or faster with GPU) |
| Website | deterministic parser — **zero weights**, `MODEL TRAINING DISABLED` |

**The gap:** everything needed to *measure* exists; nothing has been *run* to produce a number.

---

## 2. Phase 0 — Build the scoreboard  ⟵ start here, 1 PR

**Deliverable:** `tools/evaluate_checkpoint.py`

- Inputs: `--checkpoint checkpoints/latest.pt --per-topic 50 --seed 1234 --device cpu`
- Generates held-out examples with a **seed never used for training** (default `1234`) via
  `generate_examples`, so nothing is memorised
- Runs `run_model_only_evaluation` in bounded batches (hard caps on examples and new tokens so it
  cannot hang a CI runner)
- Writes a JSON + markdown table: per-topic accuracy, plus 5 sample `question → expected → got` rows
- Deterministic and re-runnable; no network, no writes outside the given `--out`

**Gate:** running it on the current checkpoint prints an arithmetic accuracy number. That number is
the baseline for every phase after this one.

**Why first:** without it, Phase 1's "train on 8 topics" is unverifiable and Phase 3's A/B tests are
impossible.

---

## 3. Phase 1 — Coverage

### 1a. The eight trainable topics (small change, immediate)

**Change:** `TOPICS` in the notebook covers all eight topics the pipeline accepts, with balanced
per-topic counts (`concept_balanced` sampling already exists in `ultron_core/concepts.py`).

- Generated dataset: N rows per topic (start 2,000/topic = 16,000 rows), `DATA_SEED` fixed
- Requires `FRESH_START = True` once, because dataset hash changes invalidate resume — by design
- Measure with Phase 0 after every 500 steps

**Expected:** arithmetic accuracy holds or improves, and seven topics go from 0% to their first
non-zero number.

### 1b. The curriculum bridge — 111 more topics (G1 → university)  ⚠ design decision

The repository already contains a **G1-2 → University question generator** (`tools/math_generators/`).
Measured with `tools/curriculum_readiness.py`:

```
topics in scope                       271
working, self-verifying generators    119
trainable by the pipeline today         8
catalogue-only (no generator)         152
broken generators                       0
generators missing from the registry    7
```

Generator output already carries everything training needs — and more:

```json
{"topic": "counting", "grade_band": "G1-2", "problem": "Start at 4; count forward by 3. What is term 3?",
 "steps": ["There are 2 steps after the first term.", "4+3×2=10."], "answer": "10",
 "answer_type": "integer", "verifier": "counting_replay_and_inverse_check", "seed": 1}
```

**The wall:** `data_generation.validate_example_text` hard-codes a parser per topic for the eight
core topics. A 111-topic curriculum therefore cannot pass dataset validation, and `write_dataset`
rejects any topic outside `SUPPORTED_TOPICS`. The generators verify themselves, but the *training
side* has no channel that trusts an external, named verifier.

**Bridge options (pick one, needs owner sign-off because it changes a data contract):**

| Option | Shape | Cost | Risk |
|---|---|---|---|
| **B1 — register verifiers** | Add a registry-driven validator table mapping topic → named verifier callable, so `write_dataset` accepts curriculum topics | Medium; touches core validation | Medium — core data-contract change |
| **B2 — sidecar trust** | Curriculum datasets carry a signed manifest of per-topic verifier results; the pipeline verifies the manifest, not each row | Medium | Lower per-row risk, new manifest format |
| **B3 — curated subset** | Promote only topics the core side can already verify by mapping them onto the eight validators | Low | Restricts coverage; misleading topics |

**Recommendation: B1 for elementary/middle bands first** (G1-2 … G7-8, 45 topics, simple integer and
fraction answers that are cheap to verify independently), then university topics in small batches.
Each batch ships with the Phase 0 scoreboard for those topics, so "we added 20 topics" is backed by
20 accuracy numbers.

**Free win while deciding:** every generator emits `steps`. That is chain-of-thought training data
for free, and it is what a "show me how" feature would need.

---

## 4. Phase 2 — Volume and speed

**2a. Stop wasting the clock.** Detect CUDA at runtime (`torch.cuda.is_available()`) and run on GPU
when Colab offers one, CPU otherwise; print steps/sec so the trade-off is visible. Expected 5–20×
speedup. Must fall back cleanly — the CPU path is the tested one.

**2b. Find the knee of the accuracy curve.** Run to 5k / 10k / 20k steps, evaluating at each
checkpoint. Report accuracy-vs-steps per topic. Stop scaling when the curve flattens — that is where
more data (Phase 1) beats more steps.

**2c. Data volume.** Scale to 10,000 rows/topic once 2b shows steps alone are not the limit.

**Budget note:** at ~7 s/step a 5,000-step run is ~10 hours of CPU. Every phase here must be sized
to what the owner will actually run, hence the evaluate-early design.

---

## 5. Phase 3 — Learning efficiency (each item is an A/B test)

Every item below is judged by Phase 0 numbers at equal steps and equal data. If it does not beat the
baseline, it is reverted — no exceptions.

| # | Change | Rationale | Risk |
|---|---|---|---|
| 3a | **Answer-only loss** — mask the `Question:` tokens so loss is computed on the answer | The model currently spends most of its gradient learning to predict the question it was given. For short-answer tasks this is usually the single biggest accuracy win at fixed compute | Changes the loss contract; needs tests + owner sign-off |
| 3b | **Shorter sequences** (e.g. 2048 → 512) | Attention cost is quadratic; our examples are far shorter than 2048 tokens. Faster steps = more steps per session | Config change; must match tokenizer limits |
| 3c | **Difficulty curriculum** — easy→hard ordering, using `curriculum_prerequisites.py` | Early stable gradients, better final accuracy | Sampler/ordering change |
| 3d | **LR schedule** — warmup + decay to a floor | Constant 3e-4 is a guess; decay usually adds a few accuracy points at the end | Training-settings change |

Each is a separate, small, revertible PR with a before/after table.

---

## 6. Phase 4 — Scale the model  ⚠ owner approval required

Only if Phases 1–3 plateau with accuracy still below L2. Use `architecture_ablation.py` to compare
63M against a larger width/depth **on the same data and step budget**, and only adopt a bigger model
if the accuracy-per-hour actually improves.

**Why approval is required:** architecture changes are explicitly excluded from autonomous scope.
Also, a 63M → 200M jump multiplies both training time and checkpoint size (752 MB → ~2.4 GB), which
directly affects what the owner can run on free Colab and store in Drive.

---

## 7. Phase 5 — Verification-first serving  ⚠ owner approval required

The only way this model should ever answer a user:

```
model proposes answer  →  deterministic parser/verifier checks it  →  accept, or fall back to parser
```

- Never let the model's raw string reach the page unverified
- Never route a topic the model scores below L1 on
- Requires: hosting weights somewhere other than GitHub, an inference route, rate/cost limits,
  privacy review, and rewriting the public claims (`MODEL TRAINING DISABLED` becomes false)
- Out of scope until L2 is met on at least one topic

---

## 8. Parallel track — the website's deterministic engine

Independent of model training, and it is what users touch today:

- Broader input coverage (fractions, roots, systems, inequalities)
- Step-by-step explanations
- Precise diagnostics ("this is a system of equations — unsupported here")
- Each addition is unit-tested and needs no weights, no hosting, no claim changes

This track is safe to run continuously between model phases.

---

## 9. Non-goals (unchanged constraints)

- No external LLM APIs, and no pretrained weights used as the brain
- **Weights are now published by owner decision.** The notebook copies each brain to the public rolling release `brain-latest` when a `GITHUB_TOKEN` secret exists (see `tools/publish_checkpoint_to_github.py`). This supersedes the earlier "no weight publication" rule. Anyone can download those assets, so set `PUBLISH_TO_GITHUB = False` to opt out, and keep the token fine-grained to this repository with only Contents: read and write.
- No training runs executed by the agent — the owner runs them
- No architecture or tokenizer changes without separate approval
- No claim of improvement without a Phase 0 before/after table

---

## 10. Order of work and what lands next

| Order | Item | Blocking | Approval |
|---|---|---|---|
| 1 | Phase 0 scoreboard (`tools/evaluate_checkpoint.py`) | — | no |
| 2 | Run it, record the arithmetic baseline in the README handoff | 1 | owner runs |
| 3 | Phase 1a eight-topic dataset + notebook `TOPICS` | 2 | no |
| 4 | Phase 2a GPU/CPU auto-detect + steps/sec reporting | 1 | no |
| 5 | Phase 3a answer-only loss A/B (proposal + measurements) | 2 | **yes** |
| 6 | Phase 1b curriculum bridge (B1 or B2) + per-batch scoreboard | 3 | **yes (data contract)** |
| 7 | Phase 3b–3d, then Phase 4 decision | 3–6 | 5+ yes |

**Immediate next commit:** Phase 0. Everything else waits for its number.
