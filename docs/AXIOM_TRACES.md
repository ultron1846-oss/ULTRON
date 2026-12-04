# Axiom-labelled traces, and scoring a trace by the steps it takes

`ultron_core/axioms.py` can audit a step. Until now nothing in the repository
*produced* steps for it to audit — measured last round:

| source | steps | checkable |
|---|---|---|
| core generators (`linear_equations`) | 0 (target is just `-9`) | n/a |
| bridged generators (`resolve_generators`) | 40 | **0 / 40** (free text) |
| imported GSM8K | 743 | 707 valid — all `arithmetic_evaluation` |

So symbolic checking had no training-side source, and the evaluator could only
ask "is the final answer right" — which a model passes by guessing and by writing
a derivation that looks right and is not.

## 1. A trace is a checked object

```python
AxiomTrace(prompt="2*x + 3 = 7",
           steps=(TraceStep("2*x = 4", "equality_congruence_additive"),
                  TraceStep("x = 2",   "equality_congruence_multiplicative")),
           answer="2", topic="linear_equations", …)
```

`__post_init__` calls `verify_trace`, which:

1. replays the chain from the prompt through `check_equation_step` and requires
   that a fresh audit produces **exactly** the stored labels;
2. re-derives the answer from the prompt with `solve_linear` and requires it to
   match `answer` (and, when built from a generator example, the generator's own
   `target_text`).

A row you cannot construct, you cannot store. `trace_id` is content-addressed —
`sha256(format, prompt, steps, answer)` — so an edited row cannot keep its id.

```
$ python3 -m ultron_core.axiom_traces --generate 6 --show 2
generated 6 traces: {'linear_equations': 6}
axioms: {'equality_congruence_additive': 6, 'equality_congruence_multiplicative': 6}
prompt: -5*x + 5 = -35    [linear_equations, seed=7, index=0]
  step: -5*x = -40    [equality_congruence_additive]
  step: x = 8    [equality_congruence_multiplicative]
  answer: 8
```

## 2. Two renderings, and the one that is *not* trained

```
render_target(trace)     step: 2*x = 4          ← training text
                         step: x = 2
                         answer: 2

render_labelled(trace)   step: 2*x = 4    [equality_congruence_additive]   ← humans / docs
                         step: x = 2      [equality_congruence_multiplicative]
                         answer: 2
```

The axiom name is deliberately **absent from the training target**. A 61.8M model
can learn to write `distributivity` beside a line that is not a distribution;
that is recitation, not logic. The label exists so the *checker* and the
curriculum can use it — ordering additive-only traces before multiplicative ones,
filtering by law — not so the model can recite it.

Prefixes (`step: `, `answer:`) are the ones `tools/curriculum_bridge.py` already
trains and parses, so a trace target and a reasoning target are the same shape.

## 3. Reading back means recomputing

`read_trace_dataset` re-audits every row and **ignores the stored
`"verified": true`**. A file edited on disk is rejected on read, naming the step:

```
stored step labels disagree with a fresh audit:
  stored ['distributivity', 'equality_congruence_multiplicative']
  vs audited ['equality_congruence_additive', 'equality_congruence_multiplicative']
```

Reorder the rows and the manifest digest catches it too. Written JSONL +
`<file>.manifest.json` (count, per-topic, axiom histogram, `rows_sha256`,
`unattributed_steps`).

## 4. Scoring: right answer, wrong reasoning, two different numbers

`score_trace_text(text, expected_answer=…, prompt=…)` walks the model's own lines.

| model output | steps | valid | invalid | unattributed | answer | fully justified |
|---|---|---|---|---|---|---|
| `2*x = 4` → `x = 2` | 2 | 2 | 0 | 0 | ✓ | **✓** |
| `2*x = 5` → `x = 2` | 2 | 0 | 2 | 0 | ✓ | ✗ |
| `x = 2` (straight to the answer) | 1 | 1 | 0 | 1 | ✓ | ✗ |
| `answer: 2` only | 0 | 0 | 0 | 0 | ✓ | ✗ |
| `step: 2*x + 3 = 7` (pads with the prompt) | 1 | 0 | 0 | 0 | ✓ | ✗ |

Three rules make that table honest, and each one came from watching the scorer
give credit it had not earned:

* **Restatements are not moves.** A line identical to the previous one is counted
  as `restatement`, not `valid`. Otherwise a model could pad with the prompt.
* **"Valid" is not the same as "justified".** `2*x + 3 = 7 → x = 2` preserves the
  solution set, so `check_equation_step` says *valid* — but it isolates no law.
  It is counted as `unattributed` and does **not** earn `fully_justified`.
  Without this rule a model that skips every step would score perfectly on
  "show your work".
* **A trace that claims nothing is not vacuously justified** (`steps: 0` →
  `fully_justified: false`).

`fully_justified` therefore means: *at least one step, every step parseable, every
step licensed by a named law, and the final answer correct.*

## 5. Wired into the evaluator

`tools/evaluate_checkpoint.py --style reasoning` now also reports:

```
step validity: 6/8 steps justified (75%), 1 change the solution set
fully justified traces: 3/4 (75%) - right answer AND every step checkable
```

and in `--json-out`: a `step_validity` block with `predictions_with_steps`,
`valid/invalid/unparsed/unattributed_steps`, `axiom histogram`,
`fully_justified_rate`, plus a `reading` string stating what a valid step means.

## 6. Measured on 2,000 generated traces

```
linear_equations: 1000 traces, 1896 steps
  labels: equality_congruence_additive 948, equality_congruence_multiplicative 923,
          equivalence_preserving_rewrite 25
arithmetic:       1000 traces, 1000 steps, all arithmetic_evaluation
2000 mixed rows → 930,329 bytes, rows_sha256 450c95ec…, read back identical
```

Scoring each generated trace against itself (the same scorer the model is graded
with): **1,896/1,896 steps valid, 0 invalid, 0 unparsed**, and
**975/1000 fully justified**. The 25 that are not are prompts like
`1*x + 0 = 6` — already solved apart from how it is written, so the only honest
step is `x = 6` and it isolates *no* law. Reported, not papered over: the
manifest carries an `unattributed_steps` count.

## 7. What this does not give

- **Two topics only.** `linear_equations` and `arithmetic`. Every other topic
  raises `TraceError("no trace template …")` instead of emitting a plausible line.
- **No new logic.** This turns the existing checker into data and the existing
  score into two scores; it does not extend what can be proved.
- **No claim that training on these traces produces reasoning.** It produces a
  model that is *graded* on reasoning, and that can be caught when it imitates it.
- **Word problems stay unparsed.** Nothing here reads English.

## Commands

```bash
python3 -m ultron_core.axiom_traces --generate 2000 --topic linear_equations --out data/traces/linear.jsonl
python3 -m ultron_core.axiom_traces --audit data/traces/linear.jsonl --show 2
python3 -m ultron_core.axiom_traces --score model_output.txt --prompt "2*x + 3 = 7" --expected 2
python3 tools/evaluate_checkpoint.py checkpoints/latest.pt --suite linear_equations --style reasoning
```

Exit codes for `--score`: `0` sound, `1` a step changed the solution set (or the
answer is wrong), `2` refused / not found.
