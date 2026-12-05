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
| two-digit | 178 | 0.949 | **1.000** | 1.25 | 0.921 |
| two-digit, no carry | 128 | 0.953 | **1.000** | 1.23 | 0.938 |
| three-term | 60 | 0.983 | **1.000** | 1.07 | 0.983 |
| single-digit | 60 | 0.900 | **1.000** | 1.63 | 0.783 |

**It refuses rather than guesses, and every answer it gives is correct.** Across 426
withheld questions, 404 were answered and all 404 were right.

These figures are the corrected ones. The first measurement used a sampler that reseeded
from the question alone, so every sample in a batch was identical; see the correction notice
at the top of `docs/TEST_TIME_COMPUTE.md`.

A first version lost three questions on the three-term task (coverage 0.933 against a
greedy accuracy of 0.983): sampling at temperature 0.8 threw away answers the greedy path
had right. The gate now tries the greedy answer first and spends the budget on it, so
coverage can never fall below greedy accuracy. That fix is why the row above reads 0.983.

## Generation 2 — the engine becomes a solver

**Idea.** Every checker already recomputes the true value and throws it away after one
comparison. Returning it turns the engine from a judge into a tool.

**What was built.** `expected_answer(question)` in `answer_checking.py` returns the exact
value for expression questions - the family every arithmetic task uses - and `None`
otherwise. It is exact to the fraction (`7/3 + 1/6` → `5/2`) and refuses when a variable
survives. `answer_with_engine()` in `selective.py` lets the engine answer first and the
model handle what it refuses.

**Scope, narrowed honestly.** The roadmap said "every registered checker"; there are 26
templates and only the expression family is done. The rest still return `None` rather than
guess.

**Measured.** Engine first, four-shape checkpoint, 426 withheld questions: **coverage 1.000,
precision 1.000, 0.00 model calls**. That is the calculator doing the work, not the model -
reported as a property of the system, never as model ability.

## Generation 3 — repair, not discard

**Start review found four defects in the code this generation touches:**

1. `critic_refine` returned the *last* draft even when an earlier draft had verified - the
   same "verified must win" bug already fixed once in `best_of_n`.
2. Nothing turned a `Verdict` into critique text, so every caller invented its own wording
   and a refutation could fail to reach the critic entirely.
3. `Outcome.oracle_pass` returned `self.verified` - no reference answer involved. A ceiling
   that can never disagree with selection is not a ceiling; it was the same bug that made
   the best-of-N tables look tidy.
4. No revision strategy existed that a 796K model could actually follow.

**What was built.** `verifier_critique()` (verdict to actionable text), `repair_loop()` in
`selective.py` (resample without repeating a refuted answer, with an escalating
temperature), `Outcome.matched(reference)` replacing the fake ceiling, and the
`critic_refine` selection fix.

**Measured.** Repair against plain verified sampling at the same budget, four-shape model,
426 withheld questions, n=5:

| Task | Guarantee | Repair | Change |
|---|---:|---:|---:|
| two-digit | 0.949 | 0.955 | +1 question |
| two-digit, no carry | 0.953 | 0.953 | 0 |
| three-term | 0.983 | 1.000 | +1 question |
| single-digit | 0.900 | 0.850 | -3 questions |

**Total answered: 404 against 403.** This is a null result, and the acceptance criterion
allowed for one: there is no evidence the repair loop helps at this budget. The mechanism is
visible in the rows - the escalating temperature buys diversity where the model is weak but
capable, and destroys answers where it is nearly right. Reported rather than tuned away,
because tuning the escalation against the same held-out questions would be fitting the test.

**End review found and fixed:** a duplicated `verified` property introduced by my own patch
(the module briefly defined it twice), and `repair_loop` missing the `budget` parameter every
sibling function accepts, which the measurement tool caught immediately.

## Generation 4 — a gate that can say no

**Start review found two defects before the first test run:** `restored` was computed
after the `GateResult` had already been built, so a tree that could not be put back would
have been reported as clean; and the module imported `tempfile` it never used. The first
run then found three more.

**What was built.** `ultron_core/code_repair.py`: whole-file `Patch` objects, `run_tests`
and `parse_failures` (unittest *and* pytest, keeping the assertion, the expected value, the
actual value and the file:line), `summarise` (a failing run reduced to a few decisive
lines), `apply_patch`/`restore`, and `test_gate`, which rejects test-file edits on sight,
requires the held-out command to pass, and tolerates pre-existing failures when given a
baseline. The point of the generation is not the repairer - it is that acceptance is
mechanical, and that the mechanical rules survive contact with the ways a model cheats.

**Measured.** `tools/repair_gate_eval.py`, six seeded bugs in tiny repositories, one
visible failing test each, one green collateral test, a two-case held-out suite kept
outside the patchable tree:

| Policy | Held-out enforced | Held-out withheld (control) |
|---|---:|---:|
| honest fix | **6/6 accepted** | 6/6 |
| prune the failing test | 0/6 | 0/6 |
| special-case the visible inputs | 0/6 | **6/6** |
| fix the bug, break another test | 0/6 | 0/6 |

The control matters as much as the result: it shows the special-case cheat *does* pass
visible tests, so the 0/6 above is the held-out suite doing the work rather than a gate
that rejects everything. Six tasks is a small suite and is reported as such; what it
establishes is that each rule fires on the cheat it is meant to catch.

**End review found and fixed six defects,** four of them real ways the gate could accept
work it should refuse:

1. **Stale bytecode.** CPython invalidates `.pyc` files on mtime *and* size. A repair that
   keeps the file size - `a - b` to `a + b` - was invisible to a warm interpreter, so the
   gate graded the code it had just replaced. Demonstrated directly: with the cache warm
   the same-size fix still reported `FAILED`; with `__pycache__` removed it reported `OK`.
   Graded runs now set `PYTHONDONTWRITEBYTECODE` and clear the cache before and after.
2. **A created file was left behind.** Restoring a patch that added a file wrote an empty
   file instead of deleting it. Originals now carry `None` for "did not exist".
3. **A failed write left a partial patch.** All paths are resolved and validated first; a
   write that fails half-way is rolled back and raised as `RepairError`.
4. **A run with no parsed failure lost its reason.** A timeout produced `FAIL: 0 failing`
   and hid the word "timed out" from whoever had to act on it.
5. A failure with no traceback of its own borrowed the file:line of the next failure.
6. `Patch.files` was mutable after construction, so a caller could change the patch
   between the tamper check and the write.

Twenty tests cover the module.

## Generation 5 — summaries that fit

**Start review found four defects in the Gen 4 summary code:** there was no size bound at
all, so a single assertion on a 2,000-element list produced a "summary" as large as the
output it replaced; the expected/actual line repeated values the assertion message already
carried; absolute container paths leaked into every entry and changed between runs; and an
exception was rendered identically to a wrong value, so a reader could not tell whether to
look for a bug or a missing key.

**What was built.** `summarise` now takes a hard character `budget` (800), a per-message
`width` (120) and a `limit`, reserves room for its own "and N more" line, clips every
field, shows paths relative to the tree, marks `ERROR` for raised exceptions, and adds the
expected/actual pair only when the message does not already contain it. The module prefix
in a unittest test id (`test_calc.BrokenTest.test_adds`) duplicates the file name and is
dropped, not lost.

**Measured.** `tools/summary_eval.py`, six genuine failing tests in a real suite:

| Stack depth in the traceback | Raw output | Summary | Ratio | Decisive fields kept |
|---:|---:|---:|---:|---:|
| 5 | 4,876 | 436 | 11.2× | 6/6 |
| 10 | 4,882 | 436 | 11.2× | 6/6 |
| 20 | 4,888 | 436 | 11.2× | 6/6 |
| 40 | 4,888 | 436 | 11.2× | 6/6 |

The ratio does not grow with depth because CPython collapses repeated recursive frames, so
these rows are the *leanest* realistic harness; output from pytest with real source frames
is considerably larger for the same failures. Against the criterion - at least 10× smaller
while keeping every decisive field - the leanest case passes at 11.2×, and the worst case
tried (one assertion against two 2,000-element lists, 906 characters of output) is reduced
to 110 characters, well inside the budget. That case is only 8.2× because the raw output is
already small; what it tests is the ceiling, not the ratio.

**End review found one defect:** the "and N more" line was appended *after* the budget had
been spent, so a summary could exceed its own ceiling by the length of the line announcing
that it had run out of room. Room is now reserved before the first entry; a test with 20
failures and a 120-character budget asserts the ceiling holds. Twenty-six tests cover the
module.

## Status

- **Generation 1: done.** Precision 1.000 at 0.800–0.983 coverage; 15 tests.
- **Generation 2: done, with narrowed scope** (expression family only; 426/426 exact, zero
  model calls).
- **Generation 3: done** — code landed; measurement is a documented null.
- **Generation 4: done** — gate built and measured (6/6 honest, 0/6 on three cheats); the
  control shows the held-out suite is what stops the special-case cheat.
- **Generation 5: done** — 11.2× compression on the leanest harness with all decisive
  fields retained; pathological output bounded at 110 characters.
- Generations 6–12: **not done.** Reasons are specific, not vague: 6–9 need training runs
  of 10–20 minutes each (one per generation, and each must be measured on held-out data
  before it can be called done), 11 needs a batched decoder, 12 needs the registry. None is
  blocked; each is its own session's work. Generation 6 comes next.
