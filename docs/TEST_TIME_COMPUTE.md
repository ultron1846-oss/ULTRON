# Test-time compute: protocol, verifier, and what it actually bought

> ## Correction (2026-12-05): the best-of-N numbers below were invalid
>
> The sampler seeded its generator from `seed + len(question)`, so **every "sample" in a
> best-of-N batch was identical**. "Best-of-5" was really a single sample at temperature
> 0.8, and the oracle ceiling equalled it by construction — which is exactly the suspicious
> pattern the tables below show.
>
> The sampler now mixes a per-call counter into the seed, and both conditions are scored
> from **one shared set of draws**. Re-measured on the four-shape checkpoint, 426 withheld
> questions, N=5:
>
> | Task | Held out | Greedy | Best-of-5 | Oracle pass@5 |
> |---|---:|---:|---:|---:|
> | two-digit | 178 | 0.921 | **0.961** | 0.961 |
> | two-digit, no carry | 128 | 0.938 | **0.961** | 0.969 |
> | three-term | 60 | 0.983 | 0.983 | 0.983 |
> | single-digit | 60 | 0.783 | **0.850** | 0.917 |
>
> The qualitative conclusion survives — sampling cannot create a capability the model lacks
> — but the earlier claim that "best-of-N equals the oracle ceiling in every cell" was an
> artifact of the bug, not a finding. Where headroom exists, best-of-N now genuinely gains
> (two-digit 0.921 → 0.961); where the model is already at its ceiling it gains nothing.
>
> Two residual gaps remain **unexplained**: single-digit best-of-5 sits at 0.850 against a
> 0.917 ceiling, and no-carry at 0.961 against 0.969. Every sampled answer was checked
> (coverage 1.00) and no accepted answer was wrong, so the gap is in how a correct sample
> fails to be accepted. That is under investigation, not papered over.


This document covers the part of a frontier recipe that does not need a bigger model:
spending more compute at inference time, and checking the results against ground truth.

It implements four things and measures one of them:

| Piece | Module | Status |
|---|---|---|
| Adversarial self-correction protocol (4 phases) | `ultron_core/reasoning_protocol.py` + `config/reasoning_prompts.json` | implemented, validated, **not measured** (needs a model that can follow prose) |
| Static verifier over the exact maths engine | `ultron_core/test_time.py::arithmetic_verifier` | implemented, **measured** |
| Best-of-N with verifier selection and early exit | `ultron_core/test_time.py::best_of_n` | implemented, **measured** |
| Generator–critic–refiner | `ultron_core/test_time.py::critic_refine` | implemented and unit-tested, **not measured** end to end |
| Ensemble across named solvers | `ultron_core/test_time.py::ensemble` | implemented and unit-tested, **not measured** end to end |

## What was deliberately not built

The plan this work follows routes prompts to "Claude Fable 5.2", "GPT-6.2 Astra" and
"Gemini 4 Neon". **Those models do not exist**, this repository has no LLM client, and no
credentials or network path to any provider exist in this environment. Writing an
ensemble that names them would produce code that fails at import time and a claim that is
false.

The ensemble is therefore over **callables a caller registers** - the local model, the
exact engine, a symbolic solver. That is the honest form of the same idea, and it is what
the measurements below exercise.

## The verifier is the whole trick

`identify_and_check(question, answer)` from `ultron_core/answer_checking.py` returns three
states, and `arithmetic_verifier` maps them without softening any of them:

| Checker result | Verdict | Used as |
|---|---|---|
| recomputed and agreed | `correct=True` | selection succeeds, search stops |
| recomputed and disagreed | `correct=False` | rejected, search continues |
| no checker recognises it | `correct=None` (abstained) | **not** counted as correct |

An abstention scoring zero is deliberate. A verifier that treated "I cannot check this" as
a pass would make every number below meaningless.

## Measured: best-of-N on a fine-tuned 112,192-parameter model

Conditions on identical questions: one greedy sample; best-of-5 with the verifier and early
exit; oracle pass@5 (whether *any* of the 5 samples was correct, the ceiling a perfect
selector could reach).

**Temperature 0.8:**

| Task | Questions | Greedy | Best-of-5 | Oracle pass@5 | Mean calls |
|---|---:|---:|---:|---:|---:|
| single-digit pairs (the exact held-out set) | 25 | 0.840 | 0.840 | 0.840 | 1.64 |
| three single-digit terms | 30 | 0.033 | **0.100** | 0.100 | 4.60 |
| two-digit pairs (control) | 30 | 0.000 | 0.000 | 0.000 | 5.00 |

**Temperature 1.2:**

| Task | Questions | Greedy | Best-of-5 | Oracle pass@5 | Mean calls |
|---|---:|---:|---:|---:|---:|
| single-digit pairs (held out) | 25 | 0.840 | 0.800 | 0.800 | 1.80 |
| three single-digit terms | 30 | 0.033 | **0.133** | 0.133 | 4.47 |
| two-digit pairs (control) | 30 | 0.000 | 0.000 | 0.000 | 5.00 |

## What the numbers say

1. **Best-of-N is exactly as good as its selector, and no better.** In every cell,
   best-of-5 accuracy equals oracle pass@5 *exactly*. With a verifier that recomputes the
   answer, selection is not the hard part — the sampling distribution is.
2. **Where there is no headroom, extra compute buys nothing.** The held-out single-digit
   set sits at 0.840 under every condition because the model never samples the right answer
   for its four failures. Paying 5x compute to re-derive the same wrong answer is the
   textbook way to waste a budget.
3. **Where there is headroom, the gain is real and cheap.** On three-term sums the model is
   right 1 time in 30 but produces a correct sample within 5 tries 3 times in 30: accuracy
   triples (0.033 → 0.100 at T=0.8, → 0.133 at T=1.2), at 4.5 average calls rather than 5
   thanks to early exit.
4. **Diversity is a dial with a cost.** Raising temperature to 1.2 improves the hard task
   (0.100 → 0.133) and *degrades* the easy one (0.840 → 0.800), because hotter sampling
   destroys answers the greedy path had right. Any claim that "more sampling is better"
   without a temperature is incomplete.
5. **A capability the model lacks cannot be conjured.** The two-digit control was 0.000
   everywhere: no sample is correct, so no selector could rescue it. Test-time compute
   scales what is there; it does not create what is not. (That control has since been
   trained: `docs/ARITHMETIC_CAPABILITY.md` takes two-digit addition from 0.000 to 0.880 and
   three-term sums from 0.010 to 0.990, and test-time compute on the two-digit task *loses*
   two questions - see that document.)

## Reproducing

```bash
python3 tools/sft_demo.py --hidden 64 --layers 2 --steps 1000 --held-out 25 --out /tmp/ultron-sft
python3 tools/test_time_eval.py --checkpoint /tmp/ultron-sft \
    --pairs-from /tmp/ultron-sft/metrics.json --n 5 --temperature 0.8
```

The evaluation scores the single-digit row on **exactly the pairs the fine-tuning run
withheld** (`held_out_set` in its `metrics.json`), not on a fresh sample that might overlap
the training pairs - a leak that would flatter the result.

## Why the protocol and the loops are not measured here

`generator_critic_refine` needs a critic that can read a draft and say something useful.
A 112K-parameter model trained on 75 arithmetic pairs cannot: asked to critique, it
continues text. The loop, its budget accounting and its early exit are exercised by unit
tests with scripted critics, so the machinery is known-good; the *quality* of a learned
critic is a data and scale question, not a code one.

The same applies to the four-phase protocol. It is validated, rendered and ready to send to
a model that can follow it. Sending it to this model would produce prose that looks like a
protocol and means nothing, and reporting that as "adversarial self-correction" would be
the exact failure mode this project exists to avoid.

## The honest summary

Built: the protocol as data, the verifier, best-of-N with budgets and early exit, the
critic–refiner loop and the ensemble — 48 tests, no network, no credentials.

Measured: best-of-N recovers the entire sampling ceiling when a verifier can check the
answer (2-4x relative accuracy on the task with headroom, exactly 0 gain where there is
none).

Not measured, because it needs a model that can follow instructions: the protocol's effect,
learned critics, and multi-solver ensembles.
