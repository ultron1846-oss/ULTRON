# Reasoning, from scratch (and not getting stuck)

Owner request: *"make the AI think like Claude and Qwen 3.8 — without it being stuck in its own logic."*

This document states what is achievable under this project's rules, what was built, and what is
**not** going to happen. It is deliberately blunt, because the gap between a 61.8M-parameter model
trained on generated arithmetic and Claude is not a matter of configuration.

## What "think like Claude" actually is

| Component | In a frontier model | Available here |
|---|---|---|
| Scale | 100B+ parameters, trillions of tokens | **61,826,048 trainable**, generated math data |
| Post-training | instruction tuning, RLHF/RLAIF, preference optimisation | none, and no external model to learn from (forbidden) |
| Reasoning traces | millions of human/curated step-by-step solutions | the generators' own `steps`, bounded and verified |
| Tool use | long-running execution, retrieval | deterministic tools in the *website* only; the model itself has no tools |
| Context | 100k–1M tokens | `max_sequence_length` 2048 |

**Weights cannot be copied** (that would be a pretrained brain, which the project forbids and which
would not be ULTRON's model any more), and **no external API may act as the brain**. So "think like
Claude" can only mean: *learn to produce the reasoning traces this project can generate and verify.*

> **Owner addendum (2026-12-07):** The from-scratch rule above still governs all ULTRON-trained
> checkpoints and the frozen Gen 4–26 ledger (`benchmarks/ledger.frozen.json`). At the owner's
> explicit request, ULTRON now also includes an **optional, clearly labelled** multi-mirror loader
> for external Apache-2.0 open weights (`docs/PRETRAINED_WEIGHTS.md`, `ultron_core/pretrained.py`,
> `tools/ask_ultron.py`). Pretrained outputs are always tagged with `model_used` and
> `verified=False` unless independently checked by ULTRON's deterministic SymPy verifier, and no
> external weight files are committed to Git.

## What was built

### 1. Step-by-step targets (`tools/curriculum_bridge.py`, `style="reasoning"`)

Each training row becomes:

```
Calculate 4/9 + 4/5 and simplify.
step: Use common denominator 45: 20/45 + 36/45.
step: Simplify to 56/45.
answer: 56/45
```

- The steps are the generator's own — nothing is invented, nothing is paraphrased by a model.
- The final answer is still the verified answer; `exact_answer` never contains the trace, so
  scoring stays exact-match and cannot be softened by a good-looking derivation.
- Bounded: at most 6 steps, 200 characters per step.

This is supervised chain-of-thought in the only form this project can honestly produce. It is what
makes "show your work" learnable at all.

### 2. Strict scoring of a trace (`parse_final_answer`)

A reasoning model that rambles must not be marked correct. Only the **last non-empty line** counts,
and it must begin with `answer:`. A trace that never reaches an answer scores as *unanswered* —
never as close.

### 3. Loop detection (`ultron_core/decoding.py`)

"Stuck in its own logic" has a mechanical name: **degenerate repetition**. With greedy decoding a
small model repeats whatever it just said. The module reports it as a number:

- repeated unit (≥2 chars, ≥4 repeats) → loop
- repeated line (≥3 times) → loop
- digit runs: only at ≥16 repeated characters, because `1000000000` is a number, not a symptom

It **reports** and never rewrites a prediction, because silently trimming output would make an
evaluation look better than the model is. The evaluator prints `repetition loops: N/M predictions`.

## Why this beats "just make it smarter"

Three concrete failure modes, and what now catches each:

| Failure | Before | Now |
|---|---|---|
| Model answers without reasoning | invisible, loss-only grading | traces are the training target |
| Model rambles and still gets credit | n/a (no traces existed) | only the final `answer:` line scores |
| Model loops forever | nobody measured it | `loop_rate` per evaluation run |

## What is still missing, in order

1. **Training on these targets has not happened yet.** The bridge is merged; the notebook still
   generates core-only data. Wiring it in is the next PR, and then one Colab session produces the
   first reasoning checkpoint.
2. **A number for reasoning quality.** Exact-match on the final answer is necessary but not
   sufficient — a trace can end correctly and be nonsense. Step-level scoring needs the evaluator to
   compare intermediate lines, which needs a decision on how strict to be.
3. **Self-correction.** Claude-like revision ("check: 5/6 ≠ ... redo") needs either traces that
   contain corrections (the generators do not produce them) or reinforcement from an external
   judge (forbidden). Without one of those, "self-check" would be theatre.

## What this will never be

ULTRON at 61.8M parameters trained on a few thousand generated rows will not converse, will not
generalise to unseen problem families, and will not explain its reasoning the way a frontier model
does. What it can do is **learn the shape of a worked solution** on the topics it is trained on, and
stop looping — and both of those are now measurable instead of aspirational.

A claim of "thinks like Claude" would be false. A claim of "shows verified worked steps and does not
repeat itself, measured" is one this repository can back with commands.
