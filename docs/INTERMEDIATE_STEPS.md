# Intermediate steps: `(8 + 9) × (2 + 0)`

Until now Ultron answered in one shot. This document covers the two-step task - a product
of two sums - taught two ways, and reports what each way actually bought.

## The task

`ultron_core/arithmetic_tasks.py` gained two styles over the same 10,000 expressions
`(a + b) * (c + d)` with every value from 0 to 9:

- **direct** - answer is the result: `34`
- **scratchpad** - answer shows the working, then the result:

```
What is (8 + 9) * (2 + 0)?
8+9=17; 2+0=2; 17*2=34; 34
```

Both styles ask exactly the same question (a test asserts the prompts are identical), so
the only difference is what the model is taught to write.

Scoring changed with it. A scratchpad answer ends in its result, so `final_integer()`
extracts the last number and the evaluator scores that instead of the whole transcript.
Scoring the transcript would mark a correct computation wrong over a stray character, and
scoring only the number would hide whether the working itself was right - so both were
measured.

## Measured

796,032 parameters, 5,000 steps, 200 held-out expressions, identical split and seed.

| Style | Final answer correct | Exact transcript correct |
|---|---:|---:|
| direct | 0.985 | 0.985 (same thing) |
| scratchpad | **1.000** | **1.000** |

The scratchpad model wrote the full taught working correctly on **all 200** unseen
questions:

```
What is (0 + 1) * (6 + 7)?   ->  0+1=1; 6+7=13; 1*13=13; 13
What is (0 + 2) * (3 + 2)?   ->  0+2=2; 3+2=5; 2*5=10; 10
```

A three-question gap between 0.985 and 1.000 is not evidence that showing the working
helps. **On this task it did not measurably help**, because the direct model already solved
98.5% of held-out questions without it. The honest summary of the comparison is "no
supporting evidence, and no harm".

## The part that matters: it is a format, not an algorithm

Fifty expressions with two-digit operands - a range never seen in training - were given to
both models:

| Model | Out-of-distribution accuracy |
|---|---:|
| direct | **0.000** |
| scratchpad | **0.000** |

And the scratchpad's working shows why:

```
What is (11 + 18) * (11 + 15)?   want 754
    got  11+18=19; 11+15=16; 12*16=192; 192
```

The format is perfect and the arithmetic inside it is wrong: `11 + 18` came out as `19`.
The model learned the *shape* of the working - two sums, a product, then the answer - and
pattern-matched the numbers, without acquiring the procedure. Its single-digit competence
does not extend to two-digit operands, exactly as
`docs/ARITHMETIC_CAPABILITY.md` already documented for plain addition.

That is the useful result: **teaching a model to show its working does not teach it to do
the work.** A transcript that looks like reasoning is not evidence of reasoning, which is
precisely the failure mode this project exists to avoid.

## What would test the hypothesis properly

The scratchpad hypothesis says intermediate text helps because it turns one hard mapping
into several easy ones. Two designs would test it where the direct model is weak:

1. **Sample efficiency** - train both styles on 500 expressions instead of 10,000 and see
   whether the scratchpad reaches usable accuracy with less data. **Run in Generation 7**
   (`tools/sample_efficiency.py`, `docs/GENERATIONS.md`): at 10% of the data (980
   expressions) the scratchpad reaches 0.990 and the direct style 0.265; at 100% the direct
   style reaches 0.920. The scratchpad's advantage is real on this task, but its answers
   are 23.5 tokens against 2.2, so the comparison also spends more supervised tokens per
   example - the generation writes down exactly which part of the win that accounts for.
2. **A task with genuine intermediate state** - multi-digit addition with carry chains,
   where the carry must be remembered between columns. Not run.

Both are cheap at this model size (each run is minutes) and neither has been done, so the
claim "intermediate steps help" remains untested rather than supported.

## Reproducing

```bash
python3 tools/sft_demo.py --tasks two-step --steps 5000 --hidden 128 --layers 4 \
    --context 64 --held-out 200 --max-new-tokens 8 --out /tmp/ultron-twostep-direct
python3 tools/sft_demo.py --tasks two-step-scratch --steps 5000 --hidden 128 --layers 4 \
    --context 64 --held-out 200 --max-new-tokens 32 --score-by final \
    --out /tmp/ultron-twostep-scratch
```
