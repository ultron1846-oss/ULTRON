# Replayable arithmetic traces

Status: implemented, tested, and **not yet trained on**. Nothing in this document
is a claim about model capability; it describes the supervision and the checker,
plus three training-run settings that are off by default.

## The defect this replaces

ULTRON's arithmetic examples were generated as question/answer pairs:

```
input:  22 + 47
target: 69
```

and later, in `Level1TrainingDataset`, as a worked solution whose "working" is a
restatement:

```
Question: Compute 19 - 18.
Working:
Result = 1.
Answer: 1
```

Neither target gives the model anything to do. A fixed-depth transformer is a
fixed-depth circuit: adding two n-digit numbers needs work proportional to n, so a
model that must emit the answer in a single step is being asked to exceed its own
depth. It can memorise a region of the input space and nothing more, and the
restatement trace is worse than the bare answer because it spends tokens without
adding steps.

The fix is not a bigger model. It is a target that spends one token per piece of
work, so each emitted token buys a fresh forward pass and the effective depth
grows with the length of the trace.

## The trace grammar

One line per column, least significant digit first, then an answer line. Both the
carry in and the carry out are named, which is what makes the trace replayable:

```
248 + 319
col 0: 8 + 9 + carry in 0 = 17, write 7 carry out 1
col 1: 4 + 1 + carry in 1 = 6, write 6 carry out 0
col 2: 2 + 3 + carry in 0 = 5, write 5 carry out 0
answer: 567
```

```
1000 - 1
col 0: 0 - 1 - borrow in 0 = -1, write 9 borrow out 1
col 1: 0 - 0 - borrow in 1 = -1, write 9 borrow out 1
col 2: 0 - 0 - borrow in 1 = -1, write 9 borrow out 1
col 3: 1 - 0 - borrow in 1 = 0, write 0 borrow out 0
answer: 999
```

```
248 * 39
partial 0: 248 * 9 = 2232
partial 1: 248 * 3 = 744
answer: 9672
```

A final carry in addition becomes its own column with no operand digits
(`999 + 1` ends with `col 3: 0 + 0 + carry in 1 = 1, write 1 carry out 0`).
Subtraction requires `a >= b`: a negative result has no elementary column trace,
and `column_arithmetic.record()` refuses to construct one.

## Replay and verify are different checks

`replay(operator, lines)` reads **only the emitted text**. For every column it
checks that

* `x + y + carry_in == total` (or `x - y - borrow_in == value`),
* `10 * carry_out + digit == total`,
* the carry entering column *i* equals the carry leaving column *i - 1*,
* the last column does not leave an unwritten carry,

then rebuilds the answer from the written digits and compares it with the stated
`answer:` line. It never sees the operands, so it cannot be satisfied by
recomputing the answer from the question and ignoring the trace. A trace that
lies about one digit, one carry, or the answer is rejected.

`verify(operator, a, b, lines)` adds the two things replay cannot know: that each
column uses the actual digits of `a` and `b`, and that the replayed total equals
`exact(operator, a, b)`.

Both raise `TraceError`. Neither runs a model.

## Token cost

Measured with the project tokenizer, 400 examples drawn at seed 11 through
`Level1TrainingDataset(target_style="column_trace")`:

| quantity | tokens |
|---|---|
| minimum | 61 |
| median | 145 |
| p90 | 257 |
| p99 | 303 |
| maximum | 304 |

Zero examples exceed 512, 1024, or the model's 2048-token window. The longest
single trace in the current operand envelope (`9999 + 99`) is 274 tokens. Trace
length grows linearly in the number of digits, which is the property that makes
the approach scale: four digits cost roughly twice what two digits cost, and no
example is truncated.

## Using it

```python
from ultron_core.level1_training import Level1TrainingDataset

dataset = Level1TrainingDataset(
    count=1000, seed=1, training_authorized=True, target_style="column_trace",
)
dataset.target_contract["target_type"]   # "column_trace"
dataset.target_contract["trace_replayed"]  # True
```

`target_style` defaults to `"generator"`, so every existing call site produces
byte-identical data. Records built directly with
`column_arithmetic.record(operator, a, b)` carry `validation_status:
"trace_replayed"` and a provenance string naming both checks, so a stored row
never claims the weaker `"semantically_checked"` status.

## Two training-run settings, both off by default

`ultron_core/schedule.py` provides `LRSchedule(warmup_steps, total_steps,
min_ratio)` — a pure `multiplier(step)`, a `make_scheduler(optimizer, schedule)`
factory returning a `LambdaLR`, and `learning_rate_at(base, schedule, step)`.
Before this, the trainer accepted a scheduler argument that nothing in the
repository ever supplied, so every run used a constant learning rate. Step 0 uses
`1 / warmup_steps` of the base rate rather than zero, because a zero-rate step
still costs a full forward and backward while updating nothing. Warmup is not
clamped to the decay floor: the floor describes where decay settles, and applying
it to warmup would flatten the first steps into a constant.

`TrainingSettings.z_loss_weight` (default `0.0`) adds
`routing.router_z_loss` — the mean squared router log-sum-exp — to the loss. It
is kept separate from `load_balance_loss`: the balance loss pushes routing mass
toward uniform, while the z-loss penalises the magnitude of the router logits,
which is what keeps softmax numerics stable and stops a few tokens from
dominating the expert budget. Reporting them as one number would make a run's
auxiliary loss impossible to attribute. The usual sparse-MoE range is 1e-3 to
1e-2.

Both defaults preserve the previous behaviour exactly: with `z_loss_weight = 0.0`
and no scheduler supplied, a run is bit-identical to the one before these
changes.

## What is still missing

* No run has been trained on these traces. The dataset and its checker are
  verified; the learning outcome is not measured.
* `data_generation.generate_examples` still emits answer-only arithmetic. Trace
  rows enter through `Level1TrainingDataset`, not through that generator, and
  `summarize_corpus` still counts `target_text == exact_answer` rows as the
  validated ones.
* No decoding-side tool forces a model to emit the grammar; `replay` can check a
  model's output but nothing yet scores a sampled trace automatically in the
  evaluation path.
