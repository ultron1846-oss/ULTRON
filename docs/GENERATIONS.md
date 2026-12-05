# Twelve generations of refinement

The target is no longer line count. It is a core that gets **measurably better** every
generation, with each step traceable to a technique that frontier systems actually use.

Rules for every generation:

1. One change of idea, not a rewrite.
2. An acceptance criterion fixed **before** the change, expressed as a measured number.
3. If the measurement is disappointing, that is the result — reported, not re-rolled.
4. Nothing counts unless a test would fail without it.

Sources are recorded because the point is to borrow real practice, not invent folklore.

## The plan

| # | Generation | Idea borrowed from | Acceptance criterion |
|---|---|---|---|
| 1 | Verifier-gated answering | Verification design for test-time scaling ([survey](https://arxiv.org/pdf/2508.16665)) | 100% precision at measured coverage; coverage reported per checkpoint |
| 2 | Engine becomes a solver | Tool-use scaffolds (SWE-agent ACI) | `expected_answer()` returns the recomputed value for every registered checker; routing beats the model alone on arithmetic |
| 3 | Repair loop, not discard | Generator–verifier–reviser ([Aletheia-style loops](https://karumi.ai/research/reinforcement-learning-frontier-llms-2025-2026)) | Revision recovers ≥1 question that resampling loses, or the null result is documented |
| 4 | Code repair scaffold | SWE-agent / test-gated repair ([taxonomy](https://arxiv.org/html/2604.03515v1)) | Loop finds a passing patch on a real bug benchmark; **tamper detection catches a weakened test** |
| 5 | Structured failure summaries | Coding-agent practice: keep assertion, expected, actual, file:line; truncate the rest | Summary size drops ≥10× while retaining every decisive field |
| 6 | RL with verifiable rewards | RLVR / GRPO: rule-based reward, accuracy + format ([guide](https://karumi.ai/research/reinforcement-learning-frontier-llms-2025-2026)) | Held-out gain over the SFT baseline at equal budget, or a documented null |
| 7 | Sample efficiency | Process vs outcome supervision ([ThinkPRM](https://arxiv.org/html/2504.16828v1)) | Accuracy at 10% of the data, scratchpad vs direct |
| 8 | Carry-chain scratchpad | Intermediate state actually required | Out-of-distribution transfer, the test that failed in `INTERMEDIATE_STEPS.md` |
| 9 | Anti-forgetting replay | Continual learning practice | Sequential training keeps ≥95% of the earlier task |
| 10 | Selective abstention policy | Risk–coverage trade-off in verification surveys | Coverage rises at fixed 100% precision |
| 11 | Decoding efficiency | KV cache / batching | Tokens/s on the local stack, measured before and after |
| 12 | Benchmark registry | SWE-bench-style protocol discipline: named revisions, contamination checks | Every published number regenerable from one command |

Generations 2, 4, 5 and 12 are scaffolding-heavy and cheap on CPU. Generations 6–8 need
training runs of minutes to hours. Generation 11 is the only one where the win is speed
rather than accuracy.

## Generation 1 — verifier-gated answering

**Idea.** A system that can check its answer should never report an unverified one. Frontier
practice is to accept only verified candidates and abstain otherwise ("selective
prediction"), because precision at a stated coverage is more useful than accuracy alone.

**What was built.** `ultron_core/selective.py`: `answer_with_guarantee()` samples up to *n*
candidates, returns the first the verifier accepts, and otherwise reports **no answer**
rather than its best guess. `risk_coverage()` turns a set of results into the
precision/coverage pair that is the actual claim.

**Why it is not cheating.** The verifier is the repository's exact engine, not the model.
The claim is about the *system's* precision, and the coverage number states honestly how
often it is willing to answer at all.

### Measured

The four-shape model (`/tmp/ultron-mixed`, 796,032 parameters), five samples, temperature
0.8, every answer checked with the exact engine:

| Task | Held out | Coverage | Precision | Mean calls | Greedy accuracy |
|---|---:|---:|---:|---:|---:|
| two-digit | 178 | 0.927 | **1.000** | 1.30 | 0.921 |
| two-digit, no carry | 128 | 0.945 | **1.000** | 1.23 | 0.938 |
| three-term | 60 | 0.983 | **1.000** | 1.07 | 0.983 |
| single-digit | 60 | 0.800 | **1.000** | 1.82 | 0.783 |

**It refuses rather than guesses, and every answer it gives is correct.** Across 426
withheld questions, 393 were answered and all 393 were right.

A first version lost three questions on the three-term task (coverage 0.933 against a
greedy accuracy of 0.983): sampling at temperature 0.8 threw away answers the greedy path
had right. The gate now tries the greedy answer first and spends the budget on it, so
coverage can never fall below greedy accuracy. That fix is why the row above reads 0.983.

## Status

- **Generation 1: done.** Precision 1.000 at 0.800–0.983 coverage; 15 tests.
- Generations 2–12: not started. Each will land as its own change with its own measurement.
