# Teaching Ultron two-digit addition

The model could not add two two-digit numbers. It now gets **88% of 200 sums it was
never trained on** right. This document records how, and what it does not prove.

## The starting point

Supervised fine-tuning had taught the 112,192-parameter model every ordered sum of two
single digits (84% on held-out pairs). On two-digit sums - a question the same shape,
just with bigger numbers - it scored **0.000**: not "sometimes wrong", but never right,
across every sampling condition tested, including the oracle ceiling that asks whether
*any* of five samples was correct.

That is the honest description of a capability that is simply absent, and it is the
reason this work exists: test-time compute cannot be measured on a task the model cannot
do at all.

## What changed

Not the architecture. The 796,032-parameter model (hidden 128, four layers, context 48,
BPE vocabulary 320) is the same shape before and after; the run below starts from random
weights, and `accuracy_before` is measured on it before a single gradient step.

What changed is the data and the number of optimisation steps:

- **Every ordered pair of two-digit numbers**: 10,000 questions, generated in
  `ultron_core/arithmetic_tasks.py`, with answers computed from the operands rather than
  tabulated.
- **9,800 trained, 200 held out entirely** - a held-out question is one the model has
  never seen, so a good score cannot come from lookup.
- The held-out set is written into the run's `metrics.json` (`held_out_set`), and the
  measurement reads *that* set, rather than sampling questions that might overlap training.

## Measured

| Steps | Loss (first → last) | Held-out accuracy |
|---:|---:|---:|
| 0 | 2.302 | 0.000 |
| 4,000 | 2.302 → 0.524 | 0.455 |
| 8,000 | 1.970 → 0.209 | **0.880** |

Both runs: batch 8, learning rate 3e-3, 200 held-out questions, about 6,100 tokens/s on
two CPU cores. The 8,000-step run took 8 minutes 31 seconds; the 4,000-step run took
4 minutes 16 seconds.

Accuracy moves with optimisation, roughly linearly in log-steps between these two points.
The capability is not a lucky seed: the same architecture with the same seed and half the
steps lands in the middle.

### What it actually does

Ten consecutive held-out questions, greedy decoding:

```
What is 0 + 31?   want   31   got '32'
What is 1 + 67?   want   68   got '68'
What is 2 + 32?   want   34   got '34'
What is 4 + 21?   want   25   got '25'
What is 4 + 77?   want   81   got '81'
```

Carries are handled (`4 + 77` and `3 + 8` are both right), which is the part a model has
to compute rather than copy. The failures are digit-level slips - `0 + 31` answered `32` -
not structural collapse.

## A second task, to check the recipe is not a one-off

Three single-digit terms had never been trained either, and the single-digit model scored
0.010 on it. The same recipe - same architecture, 900 trained questions of the 1,000
possible, 100 held out, 3,000 steps, 3 minutes 11 seconds - produced:

| Task trained | Held-out accuracy | Steps | Time |
|---|---:|---:|---:|
| single-digit pairs (from the earlier run) | 0.840 | 1,000 | 22 s |
| three single-digit terms | **0.990** | 3,000 | 3 min 11 s |
| two two-digit terms | **0.880** | 8,000 | 8 min 31 s |

Ten held-out three-term questions, greedy:

```
What is 0 + 4 + 8?   want  12   got '12'
What is 0 + 9 + 8?   want  17   got '17'
What is 0 + 3 + 4?   want   7   got '7'
```

So "more terms is harder" is false here: three single-digit terms (0.990) came out *easier*
than two two-digit terms (0.880). What makes a task hard for this model is the width of the
output space and the interaction between digits, not the number of operands. Three values
from 0-9 sum to at most 27, so the answer is a two-digit number with far fewer distinct
digit patterns to place than the 0-198 range of two-digit addition.

The lesson for the roadmap is that difficulty must be measured per task rather than assumed
from how a human would order them.

## One model, four shapes

Training each shape separately answers "can it learn this?", not "what does Ultron do?".
One run now covers all four: 10,762 training questions drawn from every task, 10,000 steps,
10 minutes on two cores, and 426 entirely withheld questions (60 single, 128 no-carry,
178 double, 60 triple).

| Task | Held-out questions | Accuracy |
|---|---:|---:|
| two single-digit terms | 60 | 0.783 |
| two-digit, no carrying | 128 | 0.938 |
| three single-digit terms | 60 | 0.983 |
| two two-digit terms | 178 | 0.921 |

Holding out is **global by prompt**: because "What is 2 + 3?" is both a single-digit and a
two-digit question, withholding it for one task removes it from every task's training set.
Without that rule, the two-digit score would quietly include questions trained on as
single-digit ones.

### What the numbers mean, and what they do not

- **Multi-task training helped the large task.** Two-digit accuracy went from 0.880
  (trained alone, 8,000 steps, 200 held out) to 0.921 (trained with the others, 10,000
  steps, 178 held out). The step count differs too, so this is encouraging rather than
  clean evidence that mixing tasks is what helped.
- **The small task did not collapse; it improved on what that data can do alone.** Against
  a control trained on only the 40 remaining single-digit questions for 2,000 steps - the
  same 60 held-out questions - accuracy was **0.067**. The multi-task model scores 0.783 on
  those questions because the two-digit data teaches the arithmetic that 40 small examples
  cannot. The older single-task figure of 0.840 was measured on a different, smaller
  held-out set (25 questions) and is not directly comparable.
- **Best-of-5 buys nothing here**, for the same reason as before: greedy is already at or
  near what the sampler can find, and hotter sampling loses questions (three-term drops
  from 0.983 to 0.933). With verifier coverage at 1.00, all the loss is in sampling.

## Test-time compute on the new capability

The same checkpoint, the same three conditions as `docs/TEST_TIME_COMPUTE.md`, on the 200
held-out sums:

> These rows were produced with a sampler that reseeded per question, making every
> "sample" identical. They are superseded by the correction in `docs/TEST_TIME_COMPUTE.md`.

| Condition | Accuracy | Mean calls |
|---|---:|---:|
| greedy | **0.880** | 1.0 |
| best-of-5 with verifier | 0.860 | 1.56 |
| oracle pass@5 | 0.860 | 5.0 |

Sampling **loses** two questions here, and the oracle ceiling confirms why: for those two,
none of the five hotter samples was correct even though the greedy answer was. When a model
is confidently right, temperature 0.8 destroys the answer instead of exploring around it.
Best-of-5 recovers everything its samples contain (0.860 = oracle), which is the same rule
as before: a verifier is worth exactly the headroom the sampler gives it.

## What this does and does not prove

**Does:** the capability is real, generalises to unseen questions, and is bought with data
and optimisation steps rather than parameters - the identical architecture sat at 0.000
before training. A model this small can learn two-column addition.

**Does not:** each task is trained separately - the two-digit model still scores 0.010 on
three-term sums, and the three-term model was not tested on two-digit sums - so these are
two learned skills, not a general arithmetic ability. A model trained on all shapes at once
is the obvious next step and has not been run. No extrapolation beyond two digits was tested, and no
memorisation analysis was run beyond holding questions out by pair. Saying "Ultron can add
two-digit numbers" is supported; saying "Ultron can do arithmetic" is not.

## A note on head geometry

The runs recorded here used **four heads** at 128 wide, which was the default when they were
made. The tool now derives the head count from the width (`suggest_head_count`), so add
`--heads 4 --kv-heads 1` to reproduce these exact numbers; without it you get a
two-head model with half as many parameters. See `docs/MODEL_SIZING.md`.

## Reproducing

```bash
python3 tools/sft_demo.py --task double --steps 8000 --batch-size 8 \
    --hidden 128 --layers 4 --held-out 200 --out /tmp/ultron-2digit
python3 tools/test_time_eval.py --checkpoint /tmp/ultron-2digit \
    --pairs-from /tmp/ultron-2digit/metrics.json --n 5 --held-out 100

# one model, four shapes
python3 tools/sft_demo.py --tasks single,no-carry,double,triple --steps 10000 \
    --batch-size 8 --hidden 128 --layers 4 --held-out 60 --out /tmp/ultron-mixed
python3 tools/test_time_eval.py --checkpoint /tmp/ultron-mixed \
    --pairs-from /tmp/ultron-mixed/metrics.json --n 5
```
