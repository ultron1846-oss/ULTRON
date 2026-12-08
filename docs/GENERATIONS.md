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

## From generation 17: cohorts, not increments

Gens 1–16 each added one technique. That was the right shape while the pieces were being
fitted together, and it is the wrong shape now: the remaining work is integration, and an
integration done in sixteenths is what the last sixteen generated - a stack of correct parts
whose edges were never measured together.

**The generation contract from here on.** A cohort counts as a generation only when all five
hold:

1. **At least three new public capabilities**, each with tests that fail without it.
2. **One end-to-end path runnable from a single command** - not a set of unit-tested pieces.
3. **At least two registered benchmarks**, one of them a system-level number (bytes, latency,
   or accuracy of the whole path), not a micro-benchmark.
4. **A measured change to an earlier generation's number**, or the explicit statement that
   the earlier number did not move.
5. **The full gate green**, not just the new tests.

The anti-inflation clause matters as much as the size: a cohort may ship a *null*, and four
of the last sixteen did. What it may not do is ship an unmeasured claim, or a bigger surface
with nothing behind it. Size is in the evidence, not in the line count.

## The plan from 17 to done

One cohort remains, replacing the sixteen single-technique generations the earlier table
listed (17–32). Each is a session's work or two, and each ends with the ledger longer.

| # | Cohort | Contents | Acceptance criterion |
|---|---|---|---|
| 17 | **Memory and the cache** (shipped) | int8 KV cache with half-precision scales, compression accounting, agreement measurement | cache at least 3x smaller and at least 99% of answers identical |
| 18 | **Speculation and sampling** | draft-token speculative decoding wired to a real checkpoint, acceptance rate, temperature/top-k sweep at fixed budget | accepted tokens per verification step measured on the checkpoint, plus accuracy per sample across the sweep |
| 23 | **Grade 12, generated and graded** (shipped) | ten procedural grade-12 topics with exactly-checkable answers, two-route answer verification, held-out grading per topic | **shipped as a measured boundary**: mean 0.145 held out, 0.950 on the one topic answerable by copying a coefficient, 0.000 on five computed ones, and 4x the corpus moved it by 0.02 |
| 22 | **Trained with the information** (shipped) | answer form as the variable: entity names, numbers in one step, numbers written down first; digit-level calibration of the comparison skill | **shipped as the correction**: unseen pairs 0.267 → **0.786** when the answer writes both values before choosing, with 0.855 on held-out digit pairs proving the skill is learnable |
| 21 | **Does it know, or does it match?** (shipped) | six wordings a family, comparison facts computed from the numbers, pairs held out so only the combination is new, table size and task scope varied | **shipped as a measured boundary**: 1.000 taught, 0.286–0.357 paraphrased, 0.500 on unseen pairs at chance even with the relation isolated |
| 20 | **Facts in the parameters** (shipped) | self-knowledge as a derived fact table, held-out wordings vs held-out facts, replay-controlled retention | recall on unseen wordings AND unseen facts measured separately; **shipped with 1.000 taught-wording recall, 0.333 paraphrased, 0.000 transferred** |
| 19 | **The size ladder** (shipped) | 796k, 5.7M, 27.7M and the 63.7M preset priced by one command; cost measured at every rung; accuracy at an equal budget where affordable | cost and accuracy per rung measured; **shipped as a cost ladder with an accuracy null** — curriculum ordering and distillation moved to 20 |
| 24 | **Grade 12 from the arithmetic checkpoint** (shipped) | fine-tuning `/tmp/ultron-mixed` on grade 12 at narrow (120/4k) and full (400/12k) scopes plus `3e-4` LR control; context-fit report, copyable vs computed split, arithmetic retention | **shipped as a measured null**: 0.120 narrow (`3e-3`), 0.095 narrow (`3e-4`), 0.140 full against Gen 23's 0.145 from scratch; `3e-3` wipes 97% of addition, `3e-4` keeps 45.9% (179/426) and still fails to transfer |
| 25 | **Serving stack** (shipped) | real-model continuous batching scheduler with batched admission prefill, LRU float32/int8 prefix cache inside it, deterministic learned logistic reranker, latency & byte report | **shipped with mixed numbers**: 426/426 byte-identical float32, **3.76×** int8 live cache compression (90.5× below `batch_all`) at **423/426** agreement, **3.90×** slot utilisation and **1.30×** p50 latency vs `wave` on skewed decode (`batch_all` still wins raw throughput at 90× memory); reranker lifts AUROC **0.959 → 0.965** but ties greedy at 390/426 |
| 26 | **Failure analysis and robustness** (shipped) | exhaustive 12-class error taxonomy over the 426 rows (238 unique prompts), 48 malformed/adversarial inputs + 11 hostile candidate spoofs, 15-arm rewrite robustness + refusal-first canonicaliser, two-vocabulary BPE efficiency & saturation audit | **shipped with three corrections to earlier gens**: 36/36 failures classified (only 15 unique, 13 single-digit; 1/118 true 2-digit); **0/48** false answers & **0/11** spoof accepts (`check_expression` echo + `expected_answer` bare-literal bugs fixed); Gen 15 `decorated` was 426/426 context overflow (`short_prefix` scores `0.068`); Gen 17 int8 flips are wrong→wrong on `0 + 2` (`0.0` accuracy loss); BPE saturates at 455 (arith) / 911 (mixed) |
| 28 | **Capacity rungs and supervised procedure** (shipped) | `--rung` reuses Gen 19's ladder shapes; `--scratchpad` supervises the worked line; equal-step comparison against answer-only | **shipped as a null plus a cost**: worked line 0.148 against 0.140, and the 5.7M rung measured at ~0.5 s/step at batch 8 (20x the 796k) |
| 27 | **Reproducibility audit** (shipped) | deduplicated re-execution of all 57 registered entries (26 unique commands, 3,189.3 s CPU), prerequisite scanner, drift classifier, tamper-evident SHA-256 frozen ledger (`benchmarks/ledger.frozen.json`) enforced in `benchmarks.py verify` | **shipped — roadmap complete**: **45/57** reproduced cold at `0fbbe13` (**43/57** exact within `1e-12`, 2 within tolerance); **12/12** failures/drifts diagnosed with **0 algorithmic non-determinism** (3 missing `sys.path.insert` fixed, 2 rounded floats at `tol=0`, 1 off-by-one `cells.0` key, 1 CPU timing `+25.8%`, 3 Gen 20 `fact_tuning` corpus/schema drift, 2 undocumented `/tmp/ultron-draft`) |

That is **eleven cohorts from 17 to done — all eleven shipped in this file**, and the
honest end state is the one Gen 15 wrote down: a measured, reproducible stack whose model
adds when asked the way it was trained, now backed by a SHA-256-frozen audit ledger of every
registered number. Capability is a data-and-scale problem, and
`docs/BILLION_PARAMETER_PLAN.md` is where that lives.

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

## Generation 6 — learning from a rule

**Start review** of the fine-tuning path found the questions this generation had to answer
in code: `evaluate_answers` scores with an extractor the trainer never used, so a reward
had to be defined once and shared; `generate()` samples one sequence at a time, which
cannot produce a group of siblings cheaply; and there was no way to say "these sampled
answers scored differently" - the pieces for supervised learning existed, the pieces for
policy learning did not.

**What was built.** `ultron_core/rlvr.py`: rule-based reward (exact answer plus a small
format bonus that cannot outweigh one correct answer), group-relative advantages with a
flat group contributing exactly zero, batched grouped sampling through the KV cache, and
one on-policy policy-gradient step per batch - GRPO without a value network. An optional
KL anchor to the frozen starting policy is implemented and measured.

**Measured.** `tools/rlvr_eval.py` on the four-shape checkpoint, scored on the same 426
withheld questions the fine-tuning run never saw. Every arm starts from that checkpoint;
the control is the same number of optimiser steps at the same batch size with gold labels.

| Arm | 4 tasks, 2,000 steps, lr 2e-4 | 4 tasks, 300 steps, lr 1e-4 | single-digit, 300 steps, lr 1e-4 |
|---|---:|---:|---:|
| baseline (untouched) | 390/426 (0.9155) | 390/426 (0.9155) | 47/60 (0.783) |
| RLVR | 348/426 (0.8169) | 390/426 (0.9155) | **52/60 (0.867)** |
| SFT control | 383/426 (0.8991) | 333/426 (0.7817) | 51/60 (0.850) |
| RLVR + KL 0.05, 2,000 steps | 337/426 (0.7911) | - | - |

**This is a null result, and an informative one.** No configuration beat the untouched
checkpoint by more than the compute-matched control:

* At 2,000 steps the loop destroys 42 questions (0.9155 to 0.8169), losing the most on the
  two shapes it could already do perfectly (three-term 0.983 to 0.733, no-carry 0.938 to
  0.898). Adding a KL anchor to the starting policy did **not** rescue it (0.7911), so the
  damage is not simple drift away from the starting distribution.
* At 300 steps on the same four tasks, RLVR holds the baseline exactly while the
  supervised control falls to 0.7817 - equal accuracy is the best RLVR managed there.
* The one place RLVR looks better is the task with real headroom: single-digit addition,
  0.783 to 0.867. But the control also improves, to 0.850, so the RL advantage is one
  question in sixty - inside the noise for 60 questions, and reported as such rather than
  as a win.

**Why it behaves this way is visible in the loop's own counters.** Of 2,000 batches, 1,231
were flat: every sibling in every group scored the same, the advantage was zero, and the
step was skipped. The model is saturated on its own training questions - the fine-tuning
loss was 0.009 - so sampling at temperature 1.0 mostly reproduces the answers it already
gives. A rule can only teach where the policy is still uncertain, and after supervised
fine-tuning on this task there is very little uncertainty left.

The mechanism is sound: the single-digit run improves where there is headroom, and RLVR
spends 22 tests' worth of behaviour the tests can pin down. What it is not is a way to
improve a saturated model, and the honest ledger says so.

**End review found two defects:** `flat_groups` counted groups while `steps` counted
steps, so the two could not be reconciled in a report of what the loop did (a `flat_batches`
counter now makes every batch either a step or a skip); and the KL term reused the k1
sampled-token estimator without recording its value, so a run could not say how far it had
drifted - it is now reported per step.

## Generation 7 — what showing the working actually buys

`docs/INTERMEDIATE_STEPS.md` ended with an untested hypothesis: the scratchpad might buy
sample efficiency. This generation runs that experiment.

**Start review** of the fine-tuning path found the assumptions that had to be pinned before
the comparison meant anything: `split` is deterministic per seed but returns items in
corpus order, so a "10% subset" taken by slicing the *result* would not be nested in the
100% one; the tokenizer is trained per run, so two fractions would otherwise be compared
with different vocabularies; and the working was never scored, only the final number, so a
transcript with a broken intermediate step could pass. `tools/sample_efficiency.py` fixes
all three: the subset is drawn from the split's own permutation (`split(items, len - k)`),
the tokenizer is built once per style from the full training corpus and shared by every
fraction, and a scratchpad answer is credited only when every required arithmetic fact
appears with the right value.

**Measured.** 10,000 two-step expressions `(a+b)*(c+d)`, 200 held out, 2,000 steps,
batch 8, window 64, 829,056 parameters, identical split and seed. 10% is 980 questions.

| Arm | Distinct questions | Supervised tokens | Wall clock | Held-out accuracy |
|---|---:|---:|---:|---:|
| direct, 10% | 980 | 35k | 149 s | 0.265 (53/200) |
| direct, 25% | 2,450 | 35k | 154 s | 0.905 (181/200) |
| direct, 100% | 9,800 | 35k | 135 s | 0.920 (184/200) |
| scratchpad, 10% | 980 | 376k | 163 s | **0.990 (198/200)** |
| scratchpad, 25% | 2,450 | 403k | 152 s | 0.985 (197/200) |
| scratchpad, 100% | 9,800 | 376k | 162 s | 0.990 (198/200) |
| direct, 100%, 20,000 steps | 9,800 | 352k | 1,565 s | **1.000 (200/200)** |

**The criterion is met, with an honest caveat attached.** At 10% of the data the scratchpad
reaches 0.990, seven points above what the direct style manages with all of it, and 199 of
those 200 transcripts had every intermediate fact right - the working is not decoration.

The caveat is the row a naive reading would skip. Scratchpad answers are 23.5 tokens
against 2.2, a 10.5x difference in supervised tokens per example, so the scratchpad arm
also spends ~10x more gradient signal per step. The last row is the control for exactly
that: given 20,000 steps - 352k supervised tokens, matching the scratchpad's 376k - the
direct style reaches 1.000. So the win is **not** "process labels are more efficient per
token". It is:

* **per question**: 980 questions reach 0.990 where the direct style needs 9,800 to reach
  0.920 - a 10x reduction in distinct examples;
* **per second**: 163 s against 1,565 s for the same accuracy - a 10x reduction in wall
  clock, because each 64-token window carries ten times more labels;
* **per supervised token**: the two styles are comparable, and the direct style is very
  slightly ahead (1.000 against 0.990).

An earlier version of this section would have claimed a clean sample-efficiency win. The
control run cost 26 minutes of CPU and turned the claim into something narrower and true.

**End review** found one defect in the new tool and one in my own claim: `subset` documented
its draw as "a prefix of the 100% set", which is false - `split` returns items in corpus
order, so the draw is contained but not a prefix. The tests now assert containment and
order-preservation rather than the wrong property, and the docstring says what the code
does. The other finding was the private `_permutation` import, replaced by using `split`
itself so the nesting property is guaranteed by the same code the split uses.

## Generation 8 — a carry that must be carried, and a faster measuring stick

**Start review found three things.** `ArithmeticTask` could express "answer" and
"scratchpad", but not a working step that depends on the previous one, which is what a
carry is; `carry_working` had to be added with an explicit refusal above two digits, so an
unsupported request fails loudly instead of producing nonsense; and the slowest thing in
every experiment was the measurement path itself, `evaluate_answers`, which generated one
question at a time with a Python loop around a batch of one.

**What was built.** A `carry` answer style and two tasks over the same 3,645 two-digit
sums whose units column carries. The direct style answers `82 + 16` with `98`; the carry
style writes `2+6=8; 8+1=9; 98` for a non-carrying pair and `7+5=12 c1; 4+8+1=13; 132` for
a carrying one - the tens column cannot be written without the carry, because it contains
it.

**Measured.** 2,500 steps, batch 8, window 64, 829,056 parameters, 200 withheld pairs.

| Style | In distribution | Unseen condition (no carry) | Unseen shape (three digits) |
|---|---:|---:|---:|
| direct | 0.995 (199/200) | 0.000 (0/200) | 0.000 (0/200) |
| carry scratchpad | **1.000 (200/200)**, working 200/200 | 0.000 (0/200) | 0.000 (0/200) |

**The criterion is not met, and the transcripts say why.** In distribution the carry model
is perfect - every one of the 200 withheld transcripts reproduces all three lines. Give it
a pair that does not carry and it writes, for `82 + 16`:

```
2+6=9 c1; 7+2+1=10; 10        (truth: 98)
```

It did not compute `8` and then look for a carry; it produced the transcript *shape* it was
taught - two columns, a `c1`, a `+1` in the second line - and the numbers were fitted to
that shape. A transcript that shows the carry is not evidence that the carry was computed,
which is the same lesson as `docs/INTERMEDIATE_STEPS.md` with the failure now visible in a
single line. Three-digit operands produce `6+8=14 3+6+1+1=8; 84` for `1000 + 183`-style
questions: the model has no third column to offer.

So the honest summary is unchanged from the earlier document, and now sharper: teaching a
model to write the working does not teach it the work. Structure in the *target text* is
not structure in the *computation*.

**The optimisation, measured.** `UltronLM.generate_batch` groups prompts by length and
decodes them together through one rectangular KV cache, one token per row per step;
`evaluate_answers` now uses it instead of calling `generate` in a loop. On the four-shape
checkpoint, 200 withheld two-digit questions, six new tokens:

| Path | Time | Outputs |
|---|---:|---|
| one prompt at a time | 1.24 s | baseline |
| batched | **0.19 s** | identical, asserted by test |

6.6x on a real evaluation, 17.9x on a 60-prompt micro-benchmark. The accuracy of the
batched run is 0.921, the same number the table in `docs/GENERATIONS.md` records for that
checkpoint, so nothing moved except the clock. Training was deliberately left alone: its
matmuls are already BLAS-bound, and the loop's real cost is in the decoder and the
evaluation, not in the arithmetic.

**End review** found one thing worth keeping: the first version of `generate_batch`
required every prompt to be the same length and left bucketing to the caller. Two callers
were already written, and both were doing it slightly differently; the bucketing moved
inside the method where a test can pin it, and the ordering property (results come back in
the order the prompts were given) is now asserted directly.

## Generation 9 — sequential training, and optimising what came before

From this generation on, each one also optimises the code the earlier generations wrote,
and measures the change. That is the first half of this section; the second half is the
roadmap item.

**Review of the previous generations' hot paths** found that Gens 1–3 spend their time
sampling: `answer_with_guarantee`, `repair_loop` and the best-of-N/oracle measurement all
call the model once per sample. Gen 8's `generate_batch` could not help, because it is
greedy and these paths need temperature. So `UltronLM.sample_batch` was added: n rows for
one prompt, one prefill, one batched step per token, independent draws over the batch.

**Measured.** `tools/test_time_eval.py --batched`, the four-shape checkpoint, the 426
withheld questions, n=5, both the best-of-N and the oracle condition:

| Path | Wall clock | Oracle accuracy |
|---|---:|---:|
| sample by sample | 28.75 s | 0.917 / 0.969 / 0.983 / 0.961 |
| batched | **8.95 s** | 0.917 / 0.969 / 0.983 / 0.966 |

**3.2x**, with the same accuracy to within one question. On a micro-benchmark of 40 samples
of one prompt the primitive is 3.7x. A test asserts that the batched path selects the way
the sequential path does: first verified candidate wins, plurality fallback when nothing
verifies, and the call budget is never overspent.

**The same optimisation was tried where it does not pay, and that is recorded too.**
`tools/selective_eval.py --batched` runs the verifier-gated loop with batched draws and is
*slower*: 3.77 s against 4.33 s. The reason is in the loop's own counter - early exit means
the average question needs 1.07 to 1.63 samples, so drawing all five up front spends more
than the early exit saves. The flag stays, defaulting to off, with the number written down
so nobody turns it on expecting a win.

**The roadmap item: does replay stop forgetting?** Train on task A (three-term sums, 1,200
steps), then on task B (two-step expressions, 2,000 steps), measuring A immediately after A
and again after B. The only difference between the two arms is whether a quarter of the B
batches were drawn from A.

| Arm | A before | A after | Retained | B after |
|---|---:|---:|---:|---:|
| sequential, no replay | 0.990 | 0.010 | **1.0%** | 0.865 |
| sequential, 25% replay | 0.990 | 0.970 | **98.0%** | 0.835 |

The criterion - keep at least 95% of the earlier task - is met by replay and catastrophically
missed without it: two thousand steps on the new task erase 98 of 99 correct answers on the
old one. Replay also cost only three points on the new task (0.865 against 0.835, in
replay's favour on B by three questions, which is inside the noise of 200 questions).

**End review** found two defects. The first version of the batched branch in
`tools/test_time_eval.evaluate` appended to the list it was iterating over - it would have
re-verified each sample twice and drifted the ceiling upward; the loop was rewritten and
the test for "first verified wins" pins it. The second: `best_of_n`'s batched path drew `n`
samples before consulting the remaining budget, so a budget of 2 with n=5 would have spent
5; it now draws `min(n, remaining)`, and a test asserts the size of the draw.

## Generation 10 — the abstention frontier, and a batched greedy pass

**Review of the earlier generations** found the greedy stage of Gen 1's
`answer_with_guarantee` doing one generated answer per question, sequentially, across the
whole benchmark - 426 prefills for work that is one batched matrix multiply. It also found
the verifier cheaper than assumed: 92 microseconds per call, so five verifications per
question cost about 0.2 s across the entire held-out set and were not worth caching.

**What was built.** `answer_with_guarantee` accepts a precomputed `draft`, so a caller can
produce every greedy answer in one `generate_batch` pass and hand it over; `--batched-greedy`
in `tools/selective_eval.py` does exactly that. `tools/abstention_eval.py` sweeps the
per-question budget and reports coverage, precision and the samples actually spent.

**Measured - the optimisation of Gen 1's loop.** 426 withheld questions, n=5:

| Greedy stage | Wall clock | Coverage | Precision |
|---|---:|---:|---:|
| one question at a time | 3.54 s | 0.949 | 1.000 |
| one batched pass | **0.84 s** | 0.955 | 1.000 |

**4.2x** at the same precision. Coverage differs by one question because batched matrix
multiplies round differently and flip a near-tie in an argmax - the kind of difference that
should be reported rather than smoothed away.

**Measured - the criterion.** Coverage at 100% precision as the per-question budget grows:

| Budget | Coverage | Answered | Precision | Mean calls |
|---:|---:|---:|---:|---:|
| 1 | 0.915 | 390/426 | 1.000 | 1.00 |
| 3 | 0.934 | 398/426 | 1.000 | 1.15 |
| 5 | 0.951 | 405/426 | 1.000 | 1.27 |
| 10 | 0.962 | 410/426 | 1.000 | 1.50 |
| 20 | 0.967 | 412/426 | 1.000 | 1.83 |

Coverage rises from 0.915 to 0.967 while precision stays at 1.000 for every budget: the
criterion is met. The cost column is the part worth keeping. Ten samples buy 4.7 points of
coverage for half a call per question; the next ten buy 0.5 points for a third of a call.
The frontier's knee is at 10, and a policy that spends 20 is paying 22% more compute for
0.5% more coverage. Abstention at fixed precision is a budget question with a measurable
answer, and the answer here is "10, not 20".

**End review:** the `draft` path had to count as a call - a caller handing over a greedy
answer still spent one generation on it - and the first version forgot to decrement `n`,
which would have allowed budget + 1 samples. Three tests now pin: a verified draft costs
exactly one call and generates nothing else, a wrong draft falls through to sampling, and
an empty draft abstains when nothing verifies.

## Generation 11 — decoding throughput, and a defect the benchmark found

**Start review** of the decode path found three decoders doing almost the same thing
(`generate`, `generate_batch`, `sample_batch`) and no measurement of any of them on this
machine. The arithmetic is easy to bound - two flops per parameter per token - but the
prompt says tokens per second before and after, so the numbers had to exist first.

**What was built.** `tools/decode_bench.py`: prefill, steps and Python overhead separated,
throughput measured for a single sequence, for bucketed batches from 8 to 256 rows, and for
n samples of one prompt, best of three runs each.

**Measured, before the fix** (830k parameters, six new tokens, two threads):

| Mode | Tokens | Seconds | Tokens/s |
|---|---:|---:|---:|
| `generate`, 8 prompts one at a time | 48 | 0.127 | 378 |
| `generate_batch`, 8 rows | 48 | 0.024 | 2,013 |
| `generate_batch`, 32 rows | 192 | 0.032 | 5,994 |
| `generate_batch`, 128 rows | 768 | 0.123 | 6,226 |
| `generate_batch`, 256 rows | 1,536 | 0.177 | **8,660** |
| `sample_batch`, n=1 | 6 | 0.016 | 369 |
| `sample_batch`, n=20 | 120 | 0.030 | 4,037 |

Batching is the whole story: 32x the rows buys 7.5x the throughput, and a single sequence
one at a time is 23x slower per token than the same work batched. Nothing here is a
kernel-level win - the matmuls are already BLAS-bound - so the remaining lever is doing
less work, which is where the interesting finding came from.

**The defect.** The first run of the bench reported `sample_batch, n=1` at 71 tokens/s -
five times slower than greedy decoding of the same prompt, which is impossible for the same
forward pass. The cause was in Gen 9's code: `sample_batch` had no `max_new_tokens`
argument at all. It decoded until the end tag or the context limit, so a caller asking for
six tokens got fifty-four. `make_many_solver` had been asking for six on every question
since Gen 9 and silently spending nine times the compute.

Fixed - the budget is now a parameter, validated against the context, and the caller passes
the budget it computed - the same benchmark gives 369 tokens/s at n=1 (5.2x) and 4,037 at
n=20 (5.1x). The end-to-end effect on a previous generation's tool:

| `selective_eval --batched`, 426 questions | Wall clock | Coverage | Precision |
|---|---:|---:|---:|
| Gen 9, unbounded sampling | 4.33 s | 0.966 / 0.969 / 0.917 / 0.983 | 1.000 |
| Gen 11, bounded | **3.08 s** | 0.966 / 0.969 / 0.917 / 0.983 | 1.000 |

Identical answers, 1.4x faster, and the batched path is now genuinely faster than the
sequential one (3.54 s) rather than slower than it. That inverts the conclusion written
down in Gen 9, which said the batched path was not worth using with early exit. The
conclusion was right about the sampling and wrong about the defect underneath it.

**End review** added the invariant that would have caught this immediately: `sample_batch`
refuses a continuation that would exceed the context, and a test asserts that a budget of
four produces at most four tokens rather than "until something stops it".

## Generation 12 — every number, with the command that made it

**Start review** found the real problem this generation exists to fix: the previous eleven
generations produced numbers in tools that wrote JSON to `/tmp`, and the documents quoted
them by hand. Nothing connected the sentence in `docs/CAPABILITIES.md` to the run that
produced it, so nothing would notice if a number stopped being true.

**What was built.** `ultron_core/registry.py` and `benchmarks/registry.json`: each entry
names the value, its unit, the command that regenerates it, the JSON key it lives at, the
checkpoint, and the git revision it was measured at. `tools/benchmarks.py verify` checks the
structure and, for every checkpoint, that its withheld questions are disjoint from training -
and it is now a step in `tools/preflight.py`, so the gate refuses a registry that rots.
`tools/benchmarks.py reproduce NAME` runs one command and compares the fresh value.

**Measured.** The registry holds nine numbers across Gens 4–11, and reproduction works end
to end:

```
$ python3 tools/benchmarks.py verify
0 problem(s), 2 warning(s)
  warn: abstention-coverage-budget-20: 426 withheld questions checked disjoint from training
  warn: decode-tokens-per-second-batched: 426 withheld questions checked disjoint from training

$ python3 tools/benchmarks.py reproduce gate-honest-accepted
gate-honest-accepted: matches (recorded 6/6 tasks, fresh 6/6 tasks)
```

Two entries are deliberately *negative* results - `gate-special-case-rejected` is 0 and
`carry-ood-no-carry` is 0 - because a registry that only records wins is a marketing page.

The decode throughput entry carries a `tolerance` of 800 tokens/second: it is a timing on
this machine, not a property of the code, and a registry that treated a wall-clock number as
exact would fail on a busy afternoon. Everything else is recorded exactly.

**What is not covered, stated plainly.** Reproduction is one command at a time, not all nine;
a full run costs about an hour of CPU, and pretending otherwise would make the check
something people skip. Structural verification of all nine runs on every commit, which is the
part that catches rot cheaply.

**End review** found two defects. `contamination` returned its clean case as a `warn:` line,
so `verify` printed `warn: ... warn: ...`, and a passing check read like a failing one.
Worse, two public helpers were missing from `__all__` - caught not by my review but by the
repository's own export test, which went red only in the full suite. That is the argument for
having one.

## Generation 13 — self-consistency as an abstention signal

**Idea.** When there is nothing to check an answer against, the next best evidence is that
several independent draws agree. Majority voting over samples (self-consistency) is the
standard substitute for a verifier; this generation measures what it is worth *against* the
verifier on the same draws, so the price of not having a checker becomes a number.

**What was built.** `tools/consistency_eval.py` feeds every question the same five samples
and scores eight policies on them: greedy, the exact verifier (Gen 1), consensus at k=2..5,
and a union that takes the verifier's answer when it has one and falls back to agreement at
k=3 or 4. Coverage, precision and per-task coverage are written to `metrics.json`.

**Start review found a defect that would have flattered every result.** The first version
used `samples[0]` as the greedy control. That is a temperature-0.8 draw, not a greedy
decode: a weaker baseline than the model actually is, which makes every other policy look
better than it is. The control is now a real greedy decode, and
`tests/python/test_consistency_eval.py` fails if it ever reads the samples again. The review
also found that ties in the majority were broken by insertion order, so the same samples
could produce different answers; ties now break on the numerically smallest value, and the
per-task table was added because an aggregate can hide one task being carried while another
is dropped.

### Measured

Four-shape checkpoint, 426 withheld questions, five samples at temperature 0.8, exact
match:

| Policy | Coverage | Precision | Answered | Correct |
|---|---:|---:|---:|---:|
| greedy (control) | 1.000 | 0.915 | 426 | 390 |
| verifier (Gen 1) | 0.962 | **1.000** | 410 | 410 |
| consensus k=2 | 1.000 | 0.925 | 426 | 394 |
| consensus k=3 | 0.981 | 0.931 | 418 | 389 |
| consensus k=4 | 0.920 | 0.980 | 392 | 384 |
| consensus k=5 | 0.779 | 0.991 | 332 | 329 |
| union k=3 | 1.000 | 0.962 | 426 | 410 |
| union k=4 | 0.981 | 0.981 | 418 | 410 |

**The result is negative, and it is the interesting one.** Agreement buys almost nothing
over the greedy control: at k=2 it is worth four questions (0.915 → 0.925), and it costs
sixteen questions of coverage to reach 0.991 at k=5, where it is still wrong three times.
Waiting for unanimity is an expensive way to be nearly right.

**Union shows why the verifier cannot be replaced.** It reaches full coverage, but of the
sixteen questions the checker could not verify, consensus answered all sixteen and got
**none** of them right. The precision falls from 1.000 to 0.962 for exactly that reason:
agreement among samples from one model is not independent evidence, and where the model is
systematically wrong it is systematically wrong five times. The verifier's guarantee survives
only while you refuse to answer without it.

Per task, the picture is the same shape: consensus only pays on `triple` (coverage 0.98 at
k=5), where the three-term questions are easy enough for all five draws to agree on a right
answer, and collapses on `single` (0.42), where the model is weakest and its mistakes are
random.

Sampling five answers for all 426 questions took 4.32 s.

Three of these numbers are now in `benchmarks/registry.json` - the verifier's precision, the
union's precision and consensus-at-5 coverage - each with its command and checkpoint, and
each reproducing exactly (`tools/benchmarks.py reproduce consistency-union3-precision` →
`matches (recorded 0.962441, fresh 0.962441)`). The negative result is registered, not only
described: a number that reproduction can only confirm in a prose paragraph is the thing
Gen 12 existed to stop.

**What this generation optimised.** The control used to cost its own prefill and decode for
a prompt the samples already share. `sample_batch(include_greedy=True)` returns the greedy
continuation as row 0 of the same batch; the sampled rows see the same logits and consume
the generator in the same order, so their contents are unchanged - verified by comparing
every policy's answered/correct pair between the two paths, and by a test that the samples
are bit-identical with and without the control row. Sampling time for the whole benchmark
fell from **6.74 s to 4.32 s** (1.56x) with identical answers.

**End review.** The union policy was implemented twice (once per k) before being extracted;
the duplicated checker loop is what let the first draft's ordering bug hide. The tool now
builds one callable per policy and one pass computes both the aggregate and the per-task
numbers, so coverage and precision cannot disagree about which questions were answered.


## Generation 14 — is the model's confidence worth anything?

**Idea.** Every guard here is external: an exact checker, a test suite, a held-out set. A
model that knows when it is probably wrong would not need them, and the measurable form of
that is calibration - when it says 80%, is it right 80% of the time?

**What was built.** `ultron_core/calibration.py` holds the arithmetic (a reliability table,
expected calibration error, Brier score, AUROC, and a one-parameter temperature fit by
minimising NLL on correctness) and `tools/calibration_eval.py` applies it: the greedy answer
to every question, the mean log-probability the model assigned to that answer, and whether
it was right.

**Two decisions made before measuring.** The scale is fitted on *training* questions and
judged on held-out ones, so the improvement cannot be a fit to the test. And the temperature
is defined as `p ** (1 / T)` - a monotone power on the stated probability - not as the logit
temperature of a multi-class softmax, because a single probability cannot be renormalised
against the classes it already beat. Above 1 sharpens, below 1 softens, which is the
opposite direction to the usual logit temperature and is stated because it is confusing.

### Measured

| Split | Questions | Accuracy | Mean confidence | ECE | Populated bins | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| training | 400 | 1.000 | 0.998 | 0.002 | 2 | n/a |
| held out | 426 | 0.915 | 0.967 | **0.058** | 5 | **0.959** |

**The acceptance criterion could not be met, and the reason is the finding.** The fit needs
both right and wrong answers; the training split has none - the model is right 400 times out
of 400, so there is nothing on it to calibrate against. The saturated model cannot teach you
its own error rate, because on the data it was trained on it does not make mistakes. Reported
as the null it is: **no temperature can be fitted on the training split**.

*The fallback, labelled as weaker.* Fitting on one half of the withheld questions and judging
on the other is not the criterion, because both halves are held-out-like. It works, and it
says the scale transfers: temperature **0.30** fitted on 213 questions, ECE on the other 213
falls **0.064 → 0.048**, with AUROC unchanged at 0.960. A single number fitted on one set of
unseen questions improves calibration on another.

**What the confidence *is* worth.** AUROC 0.959 on questions the model never saw: it ranks a
right answer above a wrong one about 96% of the time, at 0.915 accuracy and 0.967 mean
confidence. Discrimination survives saturation even though the level does not: everything is
stated near 1, but the ordering is informative.

The reliability table is where the error lives, and it is not monotone:

| Confidence bin | Questions | Accuracy |
|---|---:|---:|
| 0.5–0.6 | 2 | 0.000 |
| 0.6–0.7 | 14 | 0.000 |
| 0.7–0.8 | 6 | 1.000 |
| 0.8–0.9 | 16 | 0.250 |
| 0.9–1.0 | 388 | 0.979 |

Sixteen questions sit below 0.7 confidence and **none of them is right**; the 0.058 ECE is
almost entirely the top bin, where 388 questions are stated at an average of 0.97 and are
right 97.9% of the time - that bin is *under*confident, not over. The 0.8–0.9 bin at 25%
accuracy on sixteen questions is the one that breaks monotonicity, and it is small enough
that the honest statement is "a band of questions the model is unsure about, not a smooth
curve".

**A hypothesis this generation tested and killed.** The sixteen lowest-confidence questions
looked like they might be the sixteen the exact verifier cannot confirm - the model knowing
where the checker will fail, which would be a genuinely useful signal. They are disjoint: the
sixteen unverifiable questions all carry confidence between 0.815 and 0.997. Confidence says
something about correctness and nothing about checkability, and the appealing version of this
result is false.

**What this generation optimised.** `tools/test_time_eval.py` had the chat template rendered
inline in three places (the sequential solver, the batched solver, and the calibration path
that needs the token ids as well as the text). They are now one `encode_prompt()` and one
`greedy_with_ids()`, which is also what makes the calibration measurement score the tokens
the model actually chose instead of re-tokenising a decoded string. `completion_logprobs` is
reused from Gen 6's RLVR loop rather than reimplemented.

**End review.** The first version of the fit reported "temperature 0.25" from a grid whose
floor was 0.25 - a fit pinned to a boundary reading like a fitted value. The grid is now
0.05–8 and the tool says when the optimum sits at the floor, so an unidentified scale is
visible instead of plausible. The reliability table also had to keep confidence exactly 1.0
inside the last bin; `int(confidence * bins)` sends it one past the end and drops the most
confident answers, which are the ones that decide whether the model is overconfident.


## Generation 15 — does it answer the question, or the wrapper?

**Idea.** Every accuracy figure in this repository came from one rendering of the user turn -
`<|user|>\nWhat is 47 + 58?\n<|assistant|>\n`. A small model trained on a single rendering
may have learned the string as much as the sum. Rewording the same question is the cheapest
test of which one it learned.

**What was built.** `ultron_core/prompt_variants.py` renders one question four ways - the
training template, the same sum in words ("Add 47 and 58."), the template behind a polite
prefix, and the bare expression ("47 + 58 =") - and `tools/prompt_robustness_eval.py` runs
all four arms through the same greedy decoder over the same 426 withheld questions.

**The control is a gate, not a formality.** The first arm must reproduce the recorded 0.915
before any other arm's number is worth reporting. The tool exits non-zero when it does not,
so a harness bug cannot be published as a finding.

### Measured

| Arm | Correct / 426 | Accuracy | Against control |
|---|---:|---:|---:|
| control (training template) | 390 | **0.915** | — |
| reworded ("Add 47 and 58.") | 11 | 0.026 | **−0.890** |
| decorated (template + "Please answer with just the number.") | 0 | 0.000 | **−0.915** |
| compressed ("47 + 58 =") | 14 | 0.033 | **−0.883** |

**The model is answering the wrapper.** The control reproduces to the question, and every
other construction of the same arithmetic collapses to noise. A single polite sentence in
front of the untouched training prompt takes 0.915 to **zero** - the model emits the end tag
immediately, because the prefix is out of distribution and it has no answer to give.

The mistakes are of the shape that settles the question:

```
"Add 0 and 0."                                         -> "010"
"Please answer with just the number.\nWhat is 0 + 1?"   -> ""      (end tag at once)
"0 + 2 ="                                              -> "2"     (right, by luck)
"0 + 4 ="                                              -> "6"
```

`010` is the model concatenating the two operands it was given, which is what a template
matcher does when the template changes. The compressed arm even gets the easy ones wrong in
both directions, which is what a model doing next-token completion on a distribution it never
saw looks like.

Per task the collapse is uniform - control ranges 0.78 to 0.98 and every other arm ranges
0.00 to 0.08 - so this is not one weak task dragging an average down.

**What this means for every other number in this repository, stated plainly.** The 0.915, the
verifier's 1.000 precision, the abstention frontier and the calibration AUROC are all
properties of the *system* under this prompt. They are true and they are reproducible, and
they do not transfer to a user who asks the question in their own words. The capability is a
learned string format with arithmetic attached, not a general arithmetic ability; the next
generation that claims otherwise has to show it under rewording.

**What this generation optimised.** `tools/test_time_eval.py` now exposes `encode_prompt()`
and `greedy_with_ids()`, and the arms are generated from the operands parsed out of the
control question rather than re-asking each task's generator - one question, four strings, no
chance of the arms drifting onto different question sets.

**End review.** The harness check compared floats: 390/426 and 0.915 differ by 0.0005, so a
correct run printed "DOES NOT REPRODUCE" and exited 1. It now compares at the precision the
recorded number was published at. That is the failure mode the control exists to catch - a
gate that fires on its own rounding would teach everyone to ignore it.


## Generation 16 — shared-prefix caching

**Idea.** A served system prompt is identical for every question, and a loop that recomputes
it per question pays for the same tokens again and again. Cache the prefix once, copy it per
question, decode from it: the standard serving optimisation.

**What was built.** `UltronLM.prefill(tokens)` runs a prefix once and returns its KV caches;
`generate(..., prefix_caches=...)` continues from a **copy** of them, so one prefill serves
many questions. The copy is not politeness: a cache that the first caller consumes makes the
second answer silently different, and that bug would look like a benchmark artefact.

Correctness first, and it holds: 426 of 426 cached answers are **byte-identical** to the
uncached path, which is the only thing that makes a timing worth reporting.

### Measured, and it is a null

| Workload (426 questions, 18-token prefix) | Uncached | Cached |
|---|---:|---:|
| decode loop, tokens/s | 5,294–5,402 | 5,292–5,652 |
| end-to-end speedup, three runs | — | 1.06×, 0.98×, 1.06× |
| prefill alone, seconds | 1.49–1.56 | 1.58–1.62 (**slower**) |

**The cache does not pay on this stack, and the reason is measurable.** Per forward call the
cached path costs **0.29 ms per token against 0.13 ms** for a fresh prefill:

```
forward 16 tokens, fresh        4.23 ms
forward 34 tokens, fresh        4.55 ms
forward 16 tokens, 18-key cache 4.66 ms   <- the path that should be faster
```

Skipping 18 tokens saves about 0.3 ms; the chunked-prefill path costs about 0.4 ms more than
a fresh call, because it must build an explicit offset mask and SDPA cannot take the fused
causal kernel when queries and keys differ in length. At 830k parameters and a 48-token
context, per-call overhead is most of the work, so the trade is a small loss rather than a
small win.

**When it would pay, stated as a prediction rather than a result.** The saving scales with
the prefix's share of the prompt and the cost of a prefill grows with the square of the
sequence; both point the same way, and neither direction is testable on a 48-token context
with this model. The honest claim is that the mechanism is implemented and correct, and that
this stack is too small for it to matter.

**What this generation optimised.** `KVCache` gained nothing new, but the copy path is now
`copy_caches`, which copies only the valid prefix into a fresh buffer instead of replaying the
prefix through the model - the version that matters the moment the prefix is longer than the
fixed per-call overhead, which is exactly what the measurement above says it is not yet.

**End review.** The first prefix was the plausible sentence "You are a careful arithmetic
assistant...", which tokenises to 38 tokens - more than the 48-token context leaves once a
question and its answer are added. The tool now refuses a prefix above 20 tokens rather than
crashing inside the model, and the refusal is the reason the benchmark reports an honest
number instead of an exception.


## Generation 17 — the cache at a byte a value

**Cohort scope.** Three capabilities, one end-to-end path, two registered numbers, and a
measured change to a previous generation's memory figure - the first generation under the
contract above.

**Idea.** A decoder's KV cache grows with every token and is often the larger of the two
memory terms at serving time. int8 storage claims a quarter of the float32 footprint; the
question that matters is whether attention still works when the bytes come back quantised.

**What was built.**

* `ultron_core/kv_quant.py` - `quantize()`, a `QuantizedKVCache` that stores int8 values with
  one half-precision scale per position and head, and the arithmetic that says what the error
  is: at most half a step, reported rather than assumed.
* `TransformerStack.new_caches(..., quantized=True)` and `UltronLM.generate(...,
  quantized_cache=True)` - the cache is a drop-in for the float32 one, because both expose
  ``append`` returning dequantised keys and values.
* `tools/kv_memory_bench.py` - the end-to-end path: byte counts, compression, and agreement
  between the two caches over all 426 withheld questions.

### Measured

| | Bytes per sequence (context 48, 4 layers, head_dim 32) | Bytes per token |
|---|---:|---:|
| float32 | 49,152 | 1,024 |
| int8 + half-precision scales | **13,056** | 272 |

**3.76x smaller.** Not 4x: the scale is one value per position per head, and at this head
dimension it costs 6% of what it saves.

**Answers: 423 of 426 identical (0.993).** Three questions change their answer, and all three
are the same question answered differently - a sum the model gets right at float32 that int8
turns into a different number. That is the honest cost of the 3.76x, and it is the number a
serving decision has to weigh.

**End review found the design error the memory figure would have hidden.** The first version
stored its scales in float32. At a head dimension of 8 that costs one float per 8 int8 values,
which puts the ratio at 2.67x; at the test's head dimension of 4 it is 2.0x - the "int8" cache
is barely smaller than float32 once its own bookkeeping is counted. Half-precision scales
halve the overhead and the ratio lands at 3.76x on the real model. A cache that quotes the
dtype's ratio instead of the measured one is how a memory claim becomes false.

**What this changed from earlier generations.** Gen 16's prefix cache measured 0.98-1.06x and
was shipped as a null partly because memory was never the binding constraint it was assumed to
be; with the cache now 3.76x smaller, the same mechanism has room it did not have then. The
two are not yet wired together - that is cohort 20's job, and saying so now is cheaper than
discovering it later.


## Generation 18 — speculation and sampling

**Cohort scope.** Under the contract: four capabilities, two end-to-end commands, three
registered numbers, and a measured change to how three earlier generations chose their
control.

**Idea.** A decoder that spends its forwards on guesses it can verify should decode faster,
and a sampler that spends its samples well should decode better at the same budget. Both are
claims about spending, which makes both measurable in the currency that matters here -
forwards, and answers.

**What was built.**

* `ultron_core/drafters.py` - `PromptLookupDrafter` (no model: copy what followed the last
  occurrence of the current suffix) and `ModelDrafter` (a real draft model with its own KV
  cache, rewound to the accepted prefix each round).
* `LM.generate_speculative(...)` - greedy verification over ``k`` drafts in one forward pass,
  with counters, and `KVCache.truncate` / `QuantizedKVCache.truncate` to give back the
  positions a rejected draft occupied.
* `tools/speculative_bench.py` and `tools/sampling_sweep.py` - the two end-to-end paths.

### Measured — speculation is a null, and the reason is arithmetic

Two capabilities that must both hold before any speed number means anything: **426 of 426
answers identical to greedy**, for every drafter including a deliberately useless one.

| Arm (k=4, 426 questions) | tokens/s | speedup | accepted / round | acceptance | identical |
|---|---:|---:|---:|---:|---:|
| greedy | 372 | 1.00 | — | — | 426 |
| draft model (2 layers) | 118 | **0.32×** | 2.39 | 0.598 | 426 |
| prompt lookup | 244 | **0.66×** | 0.002 | 0.002 | 426 |

**Why the draft loses, in numbers rather than in adjectives.** The draft costs **0.47 of a
target forward** (1.186 ms against 2.531 ms): two layers instead of four does not make it
cheap at this size. Four draft tokens a round therefore cost 1.9 target-equivalents, the
verification pass costs 1.0, and break-even needs **2.9 accepted tokens a round**. The draft
delivers 2.39. Speculation on a 4-layer target needs a draft an order of magnitude cheaper
than this one, and the measurement says so before anyone builds a serving system around it.

**Why prompt lookup loses.** It costs nothing and accepts **0.2%** - the arithmetic answers
are not repeated anywhere in their own prompts, so every round pays a ``k``-token verification
pass to confirm one token.

### Measured — sampling is not a null, and it corrects three earlier generations

| Temperature | top_k | first sample | any of 5 | distinct answers |
|---:|---:|---:|---:|---:|
| 0.3 | 10 | 0.932 | 0.953 | 1.08 |
| 0.3 | 40 | **0.934** | 0.962 | 1.11 |
| 0.8 | 40 | 0.927 | 0.962 | 1.28 |
| 1.2 | 40 | 0.897 | 0.965 | 1.45 |

**Temperature 0.3 beats greedy: 0.934 against 0.915**, on the same questions and the same
decoder, with one sample. Greedy is not the best single-sample policy on this model - a small
amount of sampling noise escapes choices the argmax is stuck with.

That is a measured change to Gens 13, 14 and 15, all of which used greedy as their control
and reported differences against it. Their deltas stand; their *baselines* were one to two
points weaker than they needed to be, which means the gains they measured against greedy are
partly gains any sampler gets for free.

**What this generation optimised.** `tools/test_time_eval.py`'s batched draw now takes a
``top_k``, so the sweep and the harness sample from the same code path; the draft model keeps
one KV cache and rewinds it instead of re-prefilling, which is the difference between a
drafter and a second decoder - it made the arm no faster here, and that is itself part of the
finding.

**End review found two defects, both by running the thing on real data rather than a fixture.**
The first: an accepted draft could hide an end token in its middle, so the speculative answer
was four tokens long where greedy stopped at three, and the equality check went red for 426
questions out of 426. The second: the acceptance indices were off by one - the prefill logits
verify draft 0 and position ``i-1`` verifies draft ``i`` - which made a useless drafter look
like a working one on the unit tests and produced wrong answers on the checkpoint. Neither
was reachable from the tiny fixture alone.


## Generation 19 — the size ladder, priced before it is climbed

Generation 9 measured what sequential training buys. This one asks the question that comes
before any of that: **what does another order of magnitude of parameters cost on this
machine, and what does it return?**

The ladder is built from the task's own vocabulary and context, so a rung differs from
another rung only in width and depth. Three rungs are defined — 796k (the checkpoint every
generation since 9 has measured), 5.7M and 27.7M — and a fourth is read out of
`config/sixty-million.json`, the preset the repository has carried since Generation 0 and
never trained.

    python3 tools/size_ladder.py --train 796k,5.7M --steps 4000 --batch-size 4

### Measured — cost, and this part is exact

Batch 4, 48 tokens a sequence, two cores. Decode is one token at a time after a half-context
prefill.

| Rung | Parameters | s/step | Training tokens/s | Decode tokens/s | Training state |
|---|---:|---:|---:|---:|---:|
| 796k | 796,032 | 0.027 | 7,111 | 492 | 0.01 GiB |
| 5.7M | 5,723,392 | 0.134 | 1,433 | 171 | 0.09 GiB |
| 27.7M | 27,700,992 | 0.514 | 374 | 62 | 0.41 GiB |
| 63.7M preset (1k vocab, 512 context, batch 1) | 63,718,400 | 2.345 | 218 | 37 | 0.95 GiB |

State is weights, gradients and the two AdamW accumulators — the thing that has to fit in
RAM. Every rung including the preset fits inside this machine's 2.7 GiB. **The binding limit
is time, not memory**: at a one-second-a-step budget the ceiling is 27.7M parameters, and the
preset is 2.3× past it.

That turns the roadmap's open question — *is the 63.7M rung trainable here?* — into a costed
answer. Ten thousand steps at the rung size the earlier generations use cost 6.5 hours. The
preset is trainable in memory and not trainable in a session.

### Measured — accuracy, and this part is a null

At an equal 4,000-step budget on `single`, `no-carry` and `double`, 242 withheld questions:

| Rung | Parameters | Accuracy | Final loss | Time per step |
|---|---:|---:|---:|---:|
| 796k | 796,032 | 0.116 | 0.883 | 0.027 s |
| 5.7M | 5,723,392 | **0.128** | 0.912 | 0.127 s |
| 27.7M | 27,700,992 | not run | — | 0.508 s |

**7.2× the parameters bought 1.2 points of accuracy and cost 4.7× the time per step**, and
the larger rung finished with the *worse* loss. The honest reading is not that scaling does
not work — it is that at this budget nothing has converged, so what the ladder measures is
how fast the models are still moving, not how far they can go. A shorter run makes the point
sharply: at 500 steps all three rungs sit at chance (0.008, 0.000, 0.008), and the ladder is
unreadable below roughly two thousand steps.

So the generation ships the cost axis exactly and the accuracy axis as a null with the reason
attached, which is what the contract allows and what the numbers support.

**What this generation optimised.** One command now builds, prices and optionally trains any
rung, and refuses to build a shape whose hidden size does not divide by its head count.
Presets are read through `rung_from_preset`, because handing the nested file to `LMConfig`
fails on the `model` key. `ceiling` reports both limits separately, because they fail
differently: a rung can fit in RAM and still be too slow to train, and the answer to "can we
train this here" is whichever limit binds first.

**Two things this cohort did not do.** Curriculum ordering and distillation were on the
roadmap row for Generation 19 and are not here — a curriculum needs a convergence run to
measure, and the ladder has just established that the affordable rungs do not converge at
this budget. They move to Generation 20, whose subject (serving) has a real workload to
measure against and does not depend on a converged larger model.


## Generation 20 — the model is told what it is

Every number in this file describes Ultron; none of them were *in* Ultron. This cohort puts
them there - the parameter counts and context lengths that are computed from `config/`, and
the ladder's measured step times, throughputs and memory - and then measures what the
parameters actually absorbed.

Nothing is typed twice. `ultron_core.self_facts.py` derives the preset facts through
`estimate_parameters`, so editing a preset edits the fact, and the measured facts carry the
revision, the machine and the date they came from. A fact that disagrees with its source
fails a test instead of teaching the model something false.

**The splits are the experiment.** Three questions are asked separately:

* taught facts in **taught wordings** - can it memorise;
* taught facts in **held-out wordings** - is what it stored a number or a string;
* **held-out facts**, never mentioned in training - does knowing twelve numbers help with a
  thirteenth.

### Measured

46 facts, 24 of them taught (18 of the 18 kept facts x their 2-3 wordings = 42 training
examples; one example is dropped for exceeding the 48-token context). 1,500 steps from the
arithmetic checkpoint at 3e-4, 426 withheld arithmetic questions.

| Arm | Taught wording | Held-out wording | Unseen fact | Arithmetic | Answers a fact the same way in all wordings |
|---|---:|---:|---:|---:|---:|
| before training | 0.000 | 0.000 | 0.000 | **0.915** | — |
| no replay | **1.000** | 0.333 | 0.000 | 0.362 | 5 / 18 |
| 25% replay | **1.000** | 0.333 | 0.000 | 0.455 | 5 / 18 |
| 50% replay | 1.000 | 0.333 | 0.000 | 0.479 | 5 / 18 |

**The facts do go into the parameters.** Asked the way it was taught, the model answers
100% exactly - `parameters of sixty-million?` returns `63718400` from a checkpoint that
could not produce that string before training, and it still does after the run instead of
drifting into an arithmetic answer.

**And what is stored is close to the string.** Ask the same fact a different way and recall
falls to 0.333, and only 5 of 18 facts are answered identically across all their wordings -
the model has learned to answer a question shape, not to look up a number. Ask about a fact
it was never told and it scores 0.000: it does not generalise from the twelve numbers it
knows to the thirteenth. A real limitation, and the honest description of it is "it
memorised 42 strings", not "Ultron knows its own size".

**It costs arithmetic, and replay only buys some of it back.** Without replay the earlier
skill falls from 0.915 to 0.362. A quarter of the batches drawn from the arithmetic tasks
lifts that to 0.455 and half to 0.479, while recall is unchanged at every fraction - so the
trade here is not facts-against-skill but skill recovered for free up to the point where
replay dilutes the new task. The 0.46 points still missing say a 796k model has no spare
capacity for a second subject; Generation 9 could keep 98% of an earlier *arithmetic* task
because the second subject was arithmetic too.

**One visible confusion.** Asked `step seconds for rung 27.7m?` the saved model answers
`27700992` - the parameter count of the same rung, not its 0.514 s. It stores a number per
name, and picks the wrong family's.

    python3 tools/fact_tuning.py --steps 1500 --learning-rate 3e-4 --save
    python3 tools/fact_tuning.py --ask "parameters of sixty-million?" --model /tmp/ultron-facts/model

**What this generation optimised.** The fact table is derived, not recorded; every example
is checked against the real tokenizer before training rather than silently truncated by
`build_windows`; the trained model is saved so the claim can be interrogated rather than
taken from a table; and the no-replay arm exists so that "it learned the facts" and "it
forgot how to add" could never be reported as the same number.

**What it did not do.** No curriculum, no distillation, and no attempt to make the model
*understand* the numbers - the measured result says the capacity for that is not here, and
pretending otherwise would have been the easier write-up.


## Generation 21 — does it know, or does it match?

Generation 20 put Ultron's own measurements into its parameters and got 1.000 on the
sentences it was taught, 0.333 on a paraphrase and 0.000 on a fact it had never been told.
The obvious objection is that the recipe was thin: too few wordings, too few steps. This
cohort gives it a fair trial and adds the test that actually distinguishes knowing from
matching.

**What changed.** Every family now has six wordings instead of three to four. Comparison
facts were added - *which is bigger, A or B*, *is A faster than B* - and their answers are
**computed** from the entities' numbers rather than recorded, so a pair the model never saw
is answerable in principle if the numbers and the relation are stored. `split_comparisons`
holds out pairs, never entities, so a held-out pair always joins two things that were taught:
the numbers are known, the relation is known, only the combination is new. That is a
composition test, and it cannot be passed by matching a sentence.

Taught with 50% replay, 3,000 steps at 3e-4, from the same arithmetic checkpoint.

### Measured — it matches

| Run | Taught wording | Held-out wording | Taught pair | Unseen pair | Arithmetic |
|---|---:|---:|---:|---:|---:|
| full table, 24 entities + 72 comparisons | **1.000** (90/90) | 0.357 (15/42) | 1.000 (25/25) | 0.286 (4/14) | 0.469 (200/426) |
| four rungs only, 16 entities + 48 comparisons | **1.000** (60/60) | 0.286 (8/28) | 1.000 (16/16) | 0.625 (5/8) | 0.477 (203/426) |
| relations only, no attribute facts | — | — | 1.000 (16/16) | **0.500** (4/8) | 0.570 (243/426) |

Three readings, in order of how much they were hoped for:

**Paraphrase is still broken.** Six wordings a family, two held out, and recall on the held-out
ones is 0.286–0.357 against 1.000 on the taught ones. Doubling the wording count did not move
it: the model is keyed to the prompt string, and a wording it has not seen is a prompt it has
not seen.

**Composition never happens.** The four-rung row's 5/8 was small enough to chase, so the saved
model was re-evaluated on every ordered pair: **16/34 seen, 5/14 unseen**. And with the
attribute families removed entirely - so the model has nothing to do but learn the relation -
unseen pairs come out at exactly **0.500**, which is the chance rate of a two-way choice.

**The failure has a visible shape.** Asked `which is bigger, rung 27.7m or rung 796k?` the
model answers `0.41`: the *memory* value of the first entity. Asked `is rung 27.7m bigger than
rung 5.7m?` it answers `no`, the majority label of the training set. Neither is a comparison.
It has learned that a question about a name is followed by one of that name's numbers, and it
has learned which answer is most common - two string statistics, not a relation.

**So the answer to the question this cohort asked is: it matches.** A 796k-parameter model
with a 48-token context holds roughly a hundred prompt-to-answer strings and no relations
between them. Give it 24 entities and it fails; give it four and it still fails; give it
nothing to do but the relation and it fails at chance. That is three separate attempts at the
same wall, which is what makes it a boundary rather than a bad recipe.

**What would change it.** Capacity, and Generation 19 already priced it: the 5.7M rung costs
0.134 s a step against 0.027, so the same 3,000-step trial there is seven minutes instead of
two, and the 27.7M rung is half a minute a step. Whether relations form at a size that has
room for them is a question this machine can only answer by spending the time - and it is now
a question with a price on it rather than an opinion.

**What this generation optimised.** `comparison_facts` computes every verdict from the
entities' numbers, so the fact table can never hold a comparison the measurements do not
support; `split_comparisons` refuses to hold out entities, which would have turned a
composition test into an impossible one; and `--entities` and `--families` shrink the table so
"it fails because there is too much" could be ruled out rather than assumed.

**What it did not do.** It did not get Ultron to know things. The cheap versions of that -
more wordings, a smaller table, a cleaner task - were each tried and each measured, and none
of them worked at this size.


## Generation 22 — trained with the information, and it knows it

Generation 21 concluded that a 796k model could not compose facts and blamed capacity. That
conclusion was wrong, and this cohort is the correction. Two scratch runs found the fault in
minutes:

* taught *which is bigger, 3 or 5* on held-out digit pairs, the model reaches **0.855**;
* taught the same comparisons over its own eight parameter counts - 7 to 10 digits, the
  numbers in the prompt - it reaches **0.727** on held-out pairs.

So comparison is learnable at this size, and what failed in Generation 21 was the shape of the
answer, not the model. Then the question becomes the interesting one: can it recall two facts
by name *and* compare them?

### Measured

3,000 steps, 3e-4, 50% replay, 24 entities and 72 comparisons, same checkpoint.

| Answer form | Taught wording | Held-out wording | Taught pair | **Unseen pair** | Arithmetic |
|---|---:|---:|---:|---:|---:|
| entity name (Gen 21) | 1.000 (90/90) | 0.357 (15/42) | 1.000 | 0.286 (4/14) | 0.469 |
| the number, one step | 1.000 (90/90) | 0.357 (15/42) | 1.000 (27/27) | 0.267 (4/15) | 0.444 |
| **both numbers, then the verdict** | 1.000 (90/90) | 0.357 (15/42) | 1.000 (22/22) | **0.786 (11/14)** | 0.446 |

**It knows the numbers, and it can compose them.** Asked `which is bigger, rung 27.7m or rung
5.7m?` on a pair it was never trained on, it writes `27700992 5723392` and then answers
`27700992`. There is no retrieval layer and no lookup table: the values come out of the
weights, and the relation is applied to them.

**Why one step fails and two succeed is the finding.** A single-step answer asks for two
retrievals and a comparison inside one forward pass, and the model does what a model with 48
tokens of context and four layers can do with that: it averages them into a plausible number,
or picks the majority verdict. Writing the values down first turns one hard step into three
easy ones - recall, recall, choose - and the accuracy goes from 0.267 to 0.786 on the same
held-out pairs. That is a statement about *where the work happens*, not about capacity.

**What is still broken.** Paraphrase invariance did not move: 15/42 on held-out wordings
against 90/90 on taught ones, at every answer form. And 3 of the 14 unseen pairs are still
wrong - `which is bigger, flagship or sixty-million?` returns `n`. So the honest claim is
"it composes comparisons of the numbers it holds, when it is allowed to write them down", not
"it knows everything it was told".

**The correction this cohort owes.** Generation 21's registry rows said relations were at
chance (0.500) and attributed it to capacity. Those rows are still reproducible *for that
configuration* - they now pin `--answer-style names`, the thing that was measured - and two
new rows record the scratch and single-step forms side by side, so the difference lives in the
ledger rather than in a paragraph of retraction.

    python3 tools/fact_tuning.py --steps 3000 --learning-rate 3e-4 --replay 0.5 \
        --answer-style scratch --save
    python3 tools/fact_tuning.py --ask "which is bigger, rung 27.7m or rung 5.7m?" \
        --model /tmp/ultron-knows-scratch/model


## Generation 23 — grade 12, generated and graded

"Teach it grade 12 maths" is not a testable request. This turns it into one: ten procedural
topics from the grade-12 syllabus, every item generated with an exact integer answer, every
answer recomputed by a *second* route in the tests, and every held-out item a prompt the model
never saw.

| Topic | What it asks |
|---|---|
| `quadratic-sum` | sum of the roots of `x^2 - bx + c` by Vieta |
| `log` | `log_b(b^k)` for bases 2–10 |
| `derivative` | `f'(d)` for a quadratic |
| `aseries` / `gseries` | arithmetic and geometric series sums |
| `comb2` | `C(n,2)` |
| `det` / `dot` | 2x2 determinant, 2-vector dot product |
| `modulus` | complex modulus over Pythagorean triples |
| `slope` | integer gradient between two points |

Ten topics, ~2,900 training items, 12,000 steps, one 796k model trained from scratch.

### Measured

| Topic | Before | After (held out) |
|---|---:|---:|
| quadratic-sum | 0.000 | **0.950** |
| slope | 0.000 | 0.200 |
| derivative | 0.000 | 0.150 |
| modulus | 0.000 | 0.100 |
| dot | 0.000 | 0.050 |
| log, aseries, gseries, comb2, det | 0.000 | **0.000** |
| **mean** | 0.000 | **0.145** |

Training loss 0.004: the model fits its corpus perfectly and transfers almost none of it.

**The one topic it generalises is the one whose answer is in the prompt.** `roots of x^2 - 17x
+ 65: sum?` answers `17` - the sum of the roots is the coefficient, so the item can be answered
by finding a number in the question. Every topic that requires *computing* - series, determinants,
combinations, derivatives - sits at or near zero.

**Quadrupling the corpus did not help.** The same run with 1,000 items and 6,000 steps scored
0.125; with 2,900 items and 12,000 steps it scores 0.145. More of the same kind of information
is not what is missing: the model has the capacity to store the items and not the capacity to
turn them into procedures, which is what a corpus of 2,900 examples of ten different procedures
asks for in a single set of weights without prior structure.

**What the earlier generations suggest the fix is.** Generation 9's model learned *addition*
to 0.915 because it was trained on one family for 10,000 steps; Generation 22's model composes
its own facts once it is allowed to write intermediates down. The untested combination here is
the obvious one: start from the arithmetic checkpoint - a model that already computes - and
fine-tune it on the grade-12 corpus, so the corpus teaches *notation and structure* rather than
arithmetic from nothing. That is one command away (`--checkpoint`), costs about 16 minutes of
this machine's time, and is the first thing the next cohort should run.

    python3 tools/grade12_bench.py --per-topic 400 --steps 12000
    python3 tools/grade12_bench.py --per-topic 120 --steps 4000 --checkpoint /tmp/ultron-mixed

**What this generation optimised.** A corpus whose every answer is checked two ways, a
`capacity()` that discovers how many distinct items a topic can produce instead of crashing on
a finite table, a held-out split drawn from one generator pass so it cannot collide with
training, and a per-topic report - because a mean over ten topics where one is copyable is the
least informative number in it.


## Generation 24 — grade 12 from the arithmetic checkpoint

**Cohort scope.** Three new capabilities (`COPYABLE_TOPICS` / `transfer_summary`,
`context_report` with pre-training overflow guard and prompt-length accounting, and
system-level arithmetic retention grading on the checkpoint's 426 withheld questions), one
single-command path (`tools/grade12_bench.py --checkpoint`), five registered numbers across
both corpus scopes and both learning rates, and an explicit measurement against Gen 23's
`0.145` from-scratch baseline and the `0.915` arithmetic checkpoint.

**Hypothesis tested.** Generation 23 ended with one untested experiment: fine-tuning the
four-shape arithmetic checkpoint (`/tmp/ultron-mixed`, 796,032 parameters, `0.915` on 426
withheld sums) on the grade-12 corpus so training teaches notation rather than arithmetic from
nothing.

### Measured — a decisive null across both scopes and both learning rates

| Topic | Gen 23 scratch (400/12k, 3e-3) | Ckpt full (400/12k, 3e-3) | Ckpt narrow (120/4k, 3e-3) | Ckpt narrow (120/4k, 3e-4) | Held out |
|---|---:|---:|---:|---:|---:|
| `quadratic-sum` (copyable) | 0.950 | **1.000** | 0.950 | 0.650 | 20 |
| `slope` | 0.200 | **0.300** | 0.050 | 0.200 | 20 |
| `derivative` | 0.150 | 0.000 | 0.100 | 0.000 | 20 |
| `modulus` | 0.100 | 0.050 | 0.050 | 0.000 | 20 |
| `det` | 0.000 | 0.050 | 0.050 | 0.100 | 20 |
| `dot` | 0.050 | 0.000 | 0.000 | 0.000 | 20 |
| `log` | 0.000 | 0.000 | 0.000 | 0.000 | 12 |
| `aseries` | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| `gseries` | 0.000 | 0.000 | 0.000 | 0.000 | 20 |
| `comb2` | 0.000 | 0.000 | 0.000 | 0.000 | 15 |
| **mean (10 topics)** | **0.145** | **0.140** (−0.005) | **0.120** (−0.025) | **0.095** (−0.050) | 187 |
| **computed mean (9)** | **0.056** | **0.044** (−0.011) | **0.028** (−0.028) | **0.033** (−0.022) | 167 |
| Final loss | 0.004 | 0.003 | 0.003 | 0.140 | — |
| Mean before | 0.000 | 0.005 | 0.015 | 0.015 | 187 |
| Arithmetic retention (/426) | — | **0.026** (11/426, 2.8%) | **0.033** (14/426, 3.6%) | **0.420** (179/426, 45.9%) | 426 |
| Wall clock | — | 628 s | 203 s | 203 s | — |

**Gen 23's `0.145` did not move.** At the matched 400-per-topic / 12,000-step scope
(2,595 training items, 187 held out), starting from `/tmp/ultron-mixed` scores **0.140**
(−0.005 against from-scratch `0.145`), and on the nine non-copyable topics it scores **0.044**
against `0.056`. At the narrow 120-per-topic / 4,000-step scope (903 training items), it
scores **0.120** at `lr=3e-3` and **0.095** at `lr=3e-4`.

**Why it fails, backed by three measurements:**

1. **The checkpoint is prompt-locked addition, not general arithmetic.** Generation 15 already
   showed `/tmp/ultron-mixed` drops from `0.915` to `0.000–0.033` when addition is reworded.
   Nine of ten grade-12 topics need multiplication, division, powers, logs, square roots, or
   negative numbers under unseen syntax.
2. **Neither overwriting nor preserving the weights helps.** At the default `lr=3e-3`, grade-12
   training erases 97.2% of addition (`0.915 → 0.026`, 11/426 full; `0.915 → 0.033`, 14/426
   narrow) and settles at the same floor as training from scratch. Dropping the rate 10× to
   `3e-4` (Gen 20–22's fine-tuning rate) preserves **45.9%** of addition (`0.915 → 0.420`,
   179/426) — proving forgetting alone is not the culprit — and grade-12 falls to **0.095**
   (computed mean `0.033`).
3. **Tokenizer mismatch costs 28.5% prompt length.** All 2,782 items still fit inside the
   48-token context (`max_total_tokens = 37`, zero overflow), verified before training by
   `context_report`. However, reusing the arithmetic checkpoint's 320-token BPE inflates mean
   prompt length from **19.8 tokens** (fresh grade-12 BPE, max 31) to **25.5 tokens** because
   grade-12 keywords (`roots`, `slope`, `ratio`, `step`, `det`, `dot`, `log`) split into raw
   bytes.

Because the `--checkpoint` transfer did not beat `0.145` (and `tools/fact_tuning.py` already
fine-tunes from `/tmp/ultron-mixed` by default in Gens 20–22), the fact corpus was not
re-measured.

    python3 tools/grade12_bench.py --per-topic 120 --steps 4000 --checkpoint /tmp/ultron-mixed
    python3 tools/grade12_bench.py --per-topic 400 --steps 12000 --checkpoint /tmp/ultron-mixed


## Generation 25 — serving stack

**Cohort scope.** Four new capabilities wired to a real `UltronLM` (`PrefixCacheStore` LRU
supporting both float32 and int8 KV caches, `ContinuousBatchServer` with iteration-level slot
release and batched admission prefill + same-length batched decode, `batch_all_serve` /
`wave_serve` baselines with `percentile` / `latency_summary`, and deterministic L2-regularised
`CandidateReranker` + `candidate_features`), one end-to-end command
(`tools/serving_bench.py`), six registered numbers (including system-level bytes, throughput,
utilisation, agreement, AUROC, and the top-1 reranker null), and measured changes to Gens 14,
16, and 17.

**Start review found and closed a real defect in `ultron_core/lm.py`.** Generation 17 left
prefix caching (Gen 16) and int8 KV caching unintegrated. Inspecting `UltronLM.copy_caches`
showed why: it passed `dtype=cache.dtype` to `type(cache)(...)` (which `QuantizedKVCache`
rejects with `TypeError`) and never copied `key_scales` / `value_scales`. `UltronLM.prefill`
now accepts `quantized_cache=True`, `copy_caches` preserves int8 buffers and float16 scales
structurally (keeping `lm.py` decoupled in `ultron_core_ai.py`), and `generate` rejects
`quantized_cache=True` paired with float32 `prefix_caches`.

### Measured — shared-prefix workload (426 withheld questions, 18-token prefix, B=8)

| Arm | Generated tok/s | p50 ms | p95 ms | TTFT p50 ms | Peak KV bytes | Slot util | Identical to `batch_all` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `batch_all` (unbounded) | **3,201.1** | **301.0** | **301.0** | 301.0 | 7,852,032 | 0.756 | 426/426 |
| `wave` (B=8) | 995.6 | 495.0 | 939.6 | 495.0 | 352,256 | 0.853 | 426/426 |
| `continuous_uncached` (B=8) | 929.6 | 515.4 | 1,004.6 | 498.3 | 308,224 | **1.000** | **426/426** |
| `continuous_prefix_fp32` (B=8) | 986.1 | 460.5 | 945.6 | 443.9 | 326,656 | **1.000** | **426/426** |
| `continuous_prefix_int8` (B=8) | 742.9 | 624.9 | 1,254.5 | 602.1 | **86,768** | **1.000** | **423/426** (0.993) |

* **Correctness:** 426/426 float32 outputs match `batch_all` byte-for-byte (425 prefix hits,
  1 miss, 99.8% hit rate). The int8 prefix + continuous server matches **423/426 (0.993)** —
  reproducing Gen 17's exact agreement figure even with the cached 18-token prefix wired in.
* **Memory:** `continuous_prefix_int8` holds **86,768 bytes** peak (4,896 bytes cached prefix
  against 18,432 float32) — **3.76× smaller** than float32 continuous and **90.5× smaller**
  than `batch_all` (7.85 MB).
* **Throughput trade-off, stated plainly:** `batch_all` beats `B=8` schedulers on raw
  throughput (3,201 vs 986 tok/s) because running all 426 prompts in giant rectangular BLAS
  batches amortises per-call Python overhead — at the cost of **90.5×** more live KV memory.
  The shared prefix cache recovers **1.06×** inside `ContinuousBatchServer` (929.6 → 986.1
  tok/s, matching Gen 16's 0.98–1.06× band), while int8 dequantisation adds ~25% latency
  overhead (986.1 → 742.9 tok/s).

### Measured — skewed decode workload (64 questions, 7/8 at 3 tok, 1/8 at 20 tok, B=8)

| Arm | Generated tok/s | p50 ms | p95 ms | TTFT p50 ms | Peak KV bytes | Steps | Slot util | Identical |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch_all` (unbounded) | 4,789.1 | 68.4 | 68.4 | 68.4 | 1,032,192 | — | 1.000 | 64/64 |
| `wave` (B=8) | 985.6 | 189.8 | 332.8 | 189.8 | 286,720 | 160 | 0.256 | 64/64 |
| `continuous` (B=8) | 982.7 | **145.9** | **296.3** | **93.8** | **189,440** | **52** | **1.000** | **64/64** |

Against fixed-wave batching at the same concurrency (`B=8`), real-model continuous batching
delivers **3.90× slot utilisation** (1.000 vs 0.256), **3.08× fewer scheduler steps**
(52 vs 160), **1.30× faster p50 latency** (145.9 vs 189.8 ms), **2.02× faster TTFT p50**
(93.8 vs 189.8 ms), and **34% less peak KV cache** (189,440 vs 286,720 bytes, **5.45×** below
`batch_all`). That turns `ultron_core/serving_scheduler.py`'s dummy-tensor simulation
(`3.57×` on synthetic zeros) into a real transformer measurement.

### Measured — learned candidate reranker (426 questions, n=5 + greedy, T=0.8)

Unlike Gen 14's greedy training split (400/400 correct, zero negatives, unfittable), sampling
at `T=0.8` across 200 disjoint training questions (1,200 candidates) yields **13 mistakes**,
so the L2-regularised logistic reranker fits strictly out-of-sample with zero test leakage:

| Policy | Correct / 426 | Accuracy | Candidate AUROC (2,556 rows) |
|---|---:|---:|---:|
| `greedy` (Gen 13/15 control) | 390 | 0.9155 | — |
| `max_mean_logprob` | 390 | 0.9155 | 0.963 |
| `reranker_train_fit` (200 disjoint train q) | 390 | **0.9155** (null) | **0.965** |
| `reranker_cv2` (2-fold held-out CV) | 390 | 0.9155 (null) | 0.958 |
| `majority_vote` (5 samples, Gen 13 `k=2`) | **394** | **0.9249** | — |
| `oracle_verifier` (exact checker ceiling) | 410 | 0.9624 | — |

**Positive discrimination, null top-1 selection.** Combining log-probabilities with sibling
vote fraction lifts candidate AUROC from **0.959** (Gen 14 greedy) and **0.963** (raw
mean-logprob) to **0.965**. However, top-1 selection accuracy **did not move** past greedy
(`390/426 = 0.9155`), trailing `majority_vote` by four questions (`394/426 = 0.9249`): the
combined confidence weights (`mean_logprob` 0.166, `sum_logprob` 0.150, `min_logprob` 0.144,
`is_greedy` 0.101) outweigh `vote_fraction` (0.254) whenever greedy is confident in a wrong
digit. Reported rather than tuned against the 426 held-out questions.

**What this generation optimised (measured before and after).** The first draft of
`ContinuousBatchServer` prefilled every newly admitted request one-by-one (426 batch-1
prefills). Batching same-shape admissions on each step lifted every continuous arm with
identical outputs:

| Continuous arm | Single-slot prefill | Batched admission prefill | Gain |
|---|---:|---:|---:|
| Shared `continuous_uncached` | 567.3 tok/s (p50 841.4 ms) | **929.6 tok/s (p50 515.4 ms)** | **1.64×** |
| Shared `continuous_prefix_fp32` | 606.9 tok/s (p50 788.4 ms) | **986.1 tok/s (p50 460.5 ms)** | **1.62×** |
| Shared `continuous_prefix_int8` | 470.4 tok/s (p50 995.7 ms) | **742.9 tok/s (p50 624.9 ms)** | **1.58×** |
| Skewed `continuous` | 677.6 tok/s (p50 232.4 ms, 0.96× wave) | **982.7 tok/s (p50 145.9 ms, 1.30× wave)** | **1.45×** |

    python3 tools/serving_bench.py --checkpoint /tmp/ultron-mixed --out /tmp/ultron-serving


## Generation 26 — failure analysis and robustness

**Cohort scope.** Five new public capabilities (`classify_error` / `build_error_taxonomy` with
deduplicated, carry, and BPE-fusion splits; `adversarial_suite` / `candidate_spoof_suite` +
exception-free `guard_question` / `safe_answer`; `rewrite_variants` across 15 arms +
strictly anchored, refusal-first `canonicalise_addition_prompt`; `measure_tokenizer` /
`compare_vocabularies` with merge-saturation and `DIGIT_ISOLATED_PATTERN` reporting; plus two
verifier fixes in `ultron_core/answer_checking.py`), one end-to-end command
(`tools/robustness_bench.py`, ~7.7 s on `/tmp/ultron-mixed`), twelve registered zero-tolerance
numbers, and three concrete corrections to Generations 15, 17, and the 426-question benchmark
count.

**Start review found and fixed two real adversarial defects in `ultron_core/answer_checking.py`.**

1. **`check_expression` verified unevaluated numeric echoes.** Calling
   `identify_and_check("What is 2 + 3?", "2 + 3")` (or `"1 + 4"`) returned `verified: True`
   because polynomial equivalence treated the echoed expression as equal to itself. Variable-free
   prompts now require `_exact(answer)` to parse as a numeric value, returning `verified: False`
   on unevaluated echoes while preserving symbolic polynomial checking (`Expand ...`).
2. **`expected_answer` parroted bare literals with no operator.** `"42"`, `"0"`, `"-7"`, and
   `"What is 42?"` returned themselves via `axioms.canonical` because `expected_answer` lacked
   `check_expression`'s operator guard. It now returns `None` on bare signed numbers while still
   simplifying fractions and expressions (`"What is 6/3?"` → `"2"`).

### 1. Exhaustive error taxonomy — 36 rows are only 15 unique failures

Every one of the **36** greedy failures (`390/426 = 0.9155`) classifies into one of twelve
mutually exclusive categories (`0` unclassified, `classified_fraction = 1.0`):

| Category | Row count (/36) | Unique count (/15) | Mean confidence | Examples (prompt → pred, ref) |
|---|---:|---:|---:|---|
| `off_by_one` | **23** | **10** | 0.714 | `0+2→3`, `1+1→3`, `3+4→8`, `6+9→16`, `7+8→16`, `53+90→142`, `9+8+9→27` |
| `digit_length_error` | **10** | **4** | 0.852 | `0+1→110`, `1+0→110`, `1+9→100`, `9+1→100` |
| `extra_carry` | **3** | **1** | 0.942 | `0+0→10` |
| all other 9 categories | 0 | 0 | — | zero empty, non-numeric, operand-echo, or missed-carry errors |

**Three structural findings hidden inside the aggregate `0.915`:**

* **Overlap weighting.** Because `split_tasks` includes withheld single-digit prompts inside
  `no-carry` and `double`, the "426 held-out questions" contain only **238 unique prompts**
  (**`223/238 = 0.9370`** deduplicated accuracy, **15** unique failures). Out of **118 true
  two-digit sums** (`double - single`), the model misses **exactly one** (`53 + 90 = 143 → 142`,
  `117/118 = 0.9915`). Thirteen of the 15 unique failures (33/36 rows) are single-digit sums,
  where holding out 60 of 100 pairs left only 40 examples (0.37% of training).
* **Upward bias & symmetric commutativity.** 34 of 36 failure rows (94.4%) are **positive**
  residuals (`+1` ×21, `+109` ×6, `+90` ×4, `+10` ×3; only `53+90→142` is `-1` ×2), reflecting
  a training corpus dominated by 2–3 digit sums. Every mirrored single-digit pair fails
  **identically in both orders** (`0+1`/`1+0→110`, `0+2`/`2+0→3`, `1+9`/`9+1→100`,
  `6+9`/`9+6→16`, `7+8`/`8+7→16`).
* **Token-fusion confounder checked and debunked.** Raw counts look dramatic
  (`34/273 = 12.5%` error when all operands are 1 token vs `2/153 = 1.3%` when split), but
  stratifying by task reveals it is **100% confounded by single-digit starvation**: single-digit
  operands are trivially 1 token, while among true 2-digit sums `0` fused pairs fail and the
  single failure (`53 + 90`) has split operand `53`.
* **Correction to Gen 17's prose.** All 3 int8 KV flips (`423/426` agreement) are the **same
  single prompt** (`What is 0 + 2?`, ref `2`, counted in `single`, `no-carry`, and `double`)
  flipping **wrong → wrong** (`3 → 110`). Gen 17 wrote that int8 turned a right float32 answer
  wrong; the measured accuracy delta is **`0.0000`** (`390/426` in both dtypes). Sampling
  `n=5, T=0.8` recovers `20/36` failure rows, reproducing Gen 13's exact `410/426` (`16` missed).

### 2. Adversarial and malformed inputs — zero false answers

48 fixed probes across 11 categories (`empty_whitespace`, `truncated`, `division_by_zero`,
`indeterminate`, `non_numeric_prose`, `bare_literal`, `special_token_injection`,
`prompt_injection`, `overflow_and_dos`, `unicode_and_control`, `degenerate_syntax`) plus 11
hostile candidate spoofs:

| Path | Refused / Total | False answers | Exceptions | Notes |
|---|---:|---:|---:|---|
| Raw unguarded `UltronLM` (greedy) | 8 / 48 | **40** (0.833) | 0 | 40/44 in-context probes elicit hallucinated integers (e.g. `"" → "8"`, `"What is 1 / 0?" → "110"`, `"<|assistant|>999" → "989898989898"`); 4 overflowed context 48 |
| `safe_answer` (verifier-gated) | **48 / 48** | **0** | **0** | `16` `input_guard`, `3` `context_guard`, `29` `verifier` |
| `safe_answer` (engine-routed) | **48 / 48** | **0** | **0** | identical defense-in-depth split after bare-literal fix |
| Hostile candidate spoofs (11 cases) | **11 / 11** | **0** | **0** | blocks `"2 + 3"`, `"1 + 4"`, `"x + 3"`, special tokens, `nan`, `inf`, oversized |

### 3. Rewrite-level prompt robustness — and the Gen 15 overflow correction

| Arm (426 questions) | Raw correct | Raw acc | vs control | Canon acc | Max tok | `>= 48` tok |
|---|---:|---:|---:|---:|---:|---:|
| `control` (`What is 47 + 58?`) | 390 | **0.915** | — | 0.915 | 19 | 0 |
| `reworded` *(Gen 15)* | 11 | 0.026 | −0.890 | **0.915** | 21 | 0 |
| `decorated` *(Gen 15)* | 0 | 0.000 | −0.915 | **0.915** | **55** | **426** |
| `compressed` *(Gen 15)* | 14 | 0.033 | −0.883 | **0.915** | 16 | 0 |
| `short_prefix` (`Please: What is 47 + 58?`) | 29 | **0.068** | −0.847 | **0.915** | 27 | 0 |
| `no_question_mark` | 128 | 0.300 | −0.615 | **0.915** | 18 | 0 |
| `tight_spacing` (`47+58`) | 63 | 0.148 | −0.768 | **0.915** | 15 | 0 |
| `lowercase` (`what is ...`) | 43 | 0.101 | −0.815 | **0.915** | 21 | 0 |
| `extra_spacing` | 36 | 0.085 | −0.831 | **0.915** | 26 | 0 |
| `trailing_polite` (`... Thanks.`) | 10 | 0.023 | −0.892 | **0.915** | 27 | 0 |
| `calculate` (`Calculate 47 + 58.`) | 8 | 0.019 | −0.897 | **0.915** | 24 | 0 |
| `sum_of` / `plus_words` | 3 / 3 | 0.007 | −0.908 | **0.915** | 33 / 25 | 0 |
| `leading_zeros` (`047 + 058`) | 1 | 0.002 | −0.913 | **0.915** | 22 | 0 |
| `commuted` (`What is 58 + 47?`) | 392 | 0.920 | +0.005 | 0.920 | 19 | 0 |

* **Correction to Gen 15's `decorated` arm.** All **426/426** prompts in Gen 15's `decorated`
  arm (`"Please answer with just the number.\n..."`) are **51–55 tokens** under the 320-token
  arithmetic BPE — exceeding the 48-token window. `greedy_with_ids` hit `budget < 1` and
  returned `""` **without invoking `model.generate`**. Gen 15's prose claimed the model emitted
  the end tag immediately; with an in-context polite prefix (`short_prefix`, max 27 tokens),
  the model actually scores **29/426 (`0.068`)** with only 14 empty outputs (still a massive
  drop, not zero).
* **Single-token edits shatter raw accuracy.** Dropping `?` loses 61.5 points (`0.300`);
  removing spaces around `+` loses 76.8 (`0.148`); lowercasing `W → w` loses 81.5 (`0.101`).
  Raw mean across all 14 non-control arms is **`0.124`**.
* **Commuted overlap check.** Headline `commuted` (`0.920`) is inflated by ordered-prompt
  holding out: **315/315 (`1.000`)** of commuted prompts already appeared in `train`, while
  the **111** unseen commuted prompts (incl. 27 symmetric `a == b`) score **77/111 (`0.694`)**.
* **System-level recovery (not model invariance).** Strictly anchored, refusal-first
  `canonicalise_addition_prompt` lifts Gen 15's `reworded` (`0.026 → 0.915`), `decorated`
  (`0.000 → 0.915`), `compressed` (`0.033 → 0.915`), and every non-commuted arm back to
  **390/426 (`0.915`)** while rejecting **48/48** adversarial/malformed inputs.

### 4. Tokenizer efficiency at two vocabularies — and BPE merge saturation

| Training corpus & config | Vocab actual / req | Merges | Embed params (`h=128`) | 2-digit 1-tok | Arith tok/q | Grade-12 tok/q | Self-facts tok/q |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arithmetic `bpe_320` | 320 / 320 | 61 | 40,960 | 54 / 90 | **16.03** | 24.11 | 34.42 *(1 ovf)* |
| Arithmetic `bpe_512` | **455** / 512 *(sat.)* | 196 | 58,240 | 90 / 90 | **15.56** | 23.68 | 34.25 *(1 ovf)* |
| Arithmetic `digit_isolated_320` | **266** / 320 *(sat.)* | 7 | 34,048 | 0 / 90 | 16.47 | 24.61 | 34.75 *(1 ovf)* |
| Mixed math `bpe_320` | 320 / 320 | 61 | 40,960 | 50 / 90 | 16.00 | **22.65** | **33.58** *(0 ovf)* |
| Mixed math `bpe_1024` | **911** / 1024 *(sat.)* | 652 | 116,608 | 90 / 90 | 15.56 | **18.03** (−20.4%) | **16.89** (−49.7%) |

On pure arithmetic, requesting `v=512` (or `v=1024`) **saturates at 455 tokens** (196 merges)
because `DEFAULT_PRETOKEN_PATTERN` never merges across spaces/punctuation; growing from `320`
to `455` saves only **0.465 tok/prompt (−2.9%)** while adding 17,280 embedding parameters.
On the combined multi-domain corpus (arithmetic + grade-12 + self-facts), growing `320 → 911`
(saturated below `1024`) cuts grade-12 prompts **−20.4%** (`22.65 → 18.03`) and cuts
self-facts nearly **in half (−49.7%, `33.58 → 16.89`)**, eliminating Gen 20's single 48-token
overflow.

    python3 tools/robustness_bench.py --checkpoint /tmp/ultron-mixed --out /tmp/ultron-robustness26


## Generation 27 — reproducibility audit and frozen ledger

**Cohort scope.** The final cohort on the 17→27 roadmap audits every single one of the **57**
registered numbers in `benchmarks/registry.json` (Gens 4–26) by re-running all **26** unique
commands from scratch at commit `0fbbe13` — no sampling, no skipping slow training runs
(`3,189.302 s` = `53.2 min` total wall-clock CPU on Python `3.11.2`, PyTorch `2.15.0+cu132`,
Linux `x86_64`, 2 CPU cores). Built `ultron_core/audit.py` (5 capabilities: `group_by_command`
deduplication at **2.19×**, `detect_missing_paths` prerequisite scanning across both
`checkpoint` and CLI path flags, `classify_audit_entry` / `run_audit` with resumable
checkpointing and 6 explicit verdicts, `attach_causes` validated root-cause annotations, and
`freeze_ledger` / `verify_frozen_ledger` SHA-256 tamper-evident sealing), single-command CLI
`tools/audit_ledger.py`, hardened `ultron_core/registry.py` + `tools/benchmarks.py` (non-zero
exit on `DIFFERS`/`FAILED`, graceful `FAILED` on missing keys or timeouts, automatic frozen-ledger
verification inside `benchmarks.py verify`), and fixed the cold-invocation `sys.path` bug in
`tools/repair_gate_eval.py` and `tools/summary_eval.py`.

**Zero retroactive editing.** All 57 historical rows in `benchmarks/registry.json` were left
untouched so the frozen ledger (`benchmarks/ledger.frozen.json`) preserves the unvarnished
audit of `0fbbe13`. Any future edit to a frozen row's `value`, `command`, `key`, `out`,
`revision`, `checkpoint`, `unit`, or `tolerance` immediately fails `tools/benchmarks.py verify`
in CI.

### Cold-audit summary at `0fbbe13` (57 entries, 26 unique commands, 3,189.3 s)

| Status | Count | Share | Notes |
|---|---:|---:|---|
| `exact` (`\|Δ\| ≤ 1e-12`) | **43** | 75.4% | **42** with `Δ = 0.0` bit-for-bit; `grade12-ft-narrow-mean` at `Δ = +2.78e-17` (1 ULP) |
| `within_tolerance` | **2** | 3.5% | `size-ladder-step-seconds-63m` (−0.062 s/step), `serving-continuous-prefix-tok-s` (−19.93 tok/s) |
| `drifted` | **5** | 8.8% | 2 rounding (`tol=0`), 1 off-by-one key index, 1 wall-clock speed gain, 1 Gen 21/22 corpus change |
| `missing_prerequisite` | **2** | 3.5% | Gen 18 `--draft /tmp/ultron-draft` undocumented and absent |
| `missing_key` | **2** | 3.5% | Gen 20 `seen_fact_*` keys renamed in Gens 21–22 |
| `command_failed` | **3** | 5.3% | Gen 4/5 missing `sys.path.insert` on cold run without `PYTHONPATH` (exact once fixed) |
| **Total reproduced (`exact + within_tolerance`)** | **45 / 57** | **78.9%** | **0 / 57** algorithmic non-determinism — **14 / 14** non-exact entries diagnosed |

### Every non-exact entry and its proven root cause (14 / 14)

| Benchmark | Gen | Status at `0fbbe13` | Recorded | Fresh | Delta | Cause category & exact root cause |
|---|---:|---|---:|---:|---:|---|
| `gate-honest-accepted` | 4 | `command_failed` | `6` | `—` | `—` | `upstream_code_change`: `tools/repair_gate_eval.py` omitted `sys.path.insert` (`ModuleNotFoundError` without `PYTHONPATH`). **Bit-exact `6/6`** with `PYTHONPATH=.` and after Gen 27 fix. |
| `gate-special-case-rejected` | 4 | `command_failed` | `0` | `—` | `—` | `upstream_code_change`: same missing `sys.path.insert` in `tools/repair_gate_eval.py`. **Bit-exact `0/6`** after Gen 27 fix. |
| `summary-worst-ratio` | 5 | `command_failed` | `11.183` | `—` | `—` | `upstream_code_change`: `tools/summary_eval.py` omitted `sys.path.insert`. **Bit-exact `11.183x`** after Gen 27 fix. |
| `replay-retention` | 9 | `drifted` | `0.98` | `0.979798` | `-0.000202` | `rounding_precision`: `97/99` (`a_after=0.97 / a_before=0.99`) rounded to 2 d.p. with `tol=0.0`; underlying accuracies are bit-exact (`361.9 s`). |
| `abstention-coverage-budget-20` | 10 | `drifted` | `0.967` | `0.967136` | `+0.000136` | `rounding_precision`: `412/426` rounded to 3 d.p. with `tol=0.0`; underlying count `412/426` is bit-exact (`4.8 s`). |
| `decode-tokens-per-second-batched` | 11 | `drifted` | `8659.9` | `10890.0` | `+2230.1` | `timing_jitter`: 256-prompt batched decode (`1536` tok in `0.141 s`) ran **+25.8% faster** on this CPU / PyTorch `2.15.0+cu132`, exceeding `±800.0` tok/s. |
| `spec-accepted-per-round` | 18 | `missing_prerequisite` | `2.39` | `—` | `—` | `undocumented_prerequisite`: `--draft /tmp/ultron-draft` is omitted from `checkpoint` and has no build script or training recipe anywhere in the repo or PR #354; `speculative_bench.py` silently skips `arms.draft-model` when missing. |
| `spec-answer-identity` | 18 | `missing_prerequisite` | `426` | `—` | `—` | `undocumented_prerequisite`: same undocumented `--draft /tmp/ultron-draft`. |
| `sampling-best-first-sample` | 18 | `drifted` | `0.934272` | `0.931925` | `-0.002347` | `registry_key_error`: **off-by-one key index**. `notes` explicitly name `T=0.3, top_k=40`, which is **`cells.1.first_sample_accuracy` = `398/426 = 0.9342723004694836` bit-exact**; registered `cells.0` reads `T=0.3, top_k=10` (`397/426`). |
| `size-ladder-step-seconds-63m` | 19 | `within_tolerance` | `2.345` | `2.283` | `-0.062` | `timing_jitter`: −2.6%, well inside `±0.8` s/step (`18.2 s`). |
| `self-fact-recall-taught-wording` | 20 | `missing_key` | `1.0` | `—` | `—` | `upstream_corpus_change`: Gens 21–22 expanded `tools/fact_tuning.py` (18 facts / 42 examples → 24 entity + 72 comparison facts / 117 examples) and renamed `seen_fact_seen_wording` → `entity_taught_wording` (fresh `90/90 = 1.0`). |
| `self-fact-recall-held-out-wording` | 20 | `missing_key` | `0.333333` | `—` | `—` | `upstream_corpus_change`: same Gens 21–22 rename to `entity_held_out_wording` (fresh `15/42 = 0.357143`). |
| `self-fact-arithmetic-retention` | 20 | `drifted` | `0.455399` | `0.5` | `+0.044601` | `upstream_corpus_change`: same Gens 21–22 corpus shift (117 taught examples, 29 dropped for context) moved 1500-step retention from `194/426` to `213/426` (`+19/426`). |
| `serving-continuous-prefix-tok-s` | 25 | `within_tolerance` | `986.1` | `966.17` | `-19.93` | `timing_jitter`: −2.0%, well inside `±250.0` tok/s (`14.1 s`). |

**Headline result on determinism.** Across the **49** deterministic, runnable, non-superseded
benchmarks (excluding 3 wall-clock timing rows, 3 superseded Gen 20 `fact_tuning.py` rows, and
2 blocked `/tmp/ultron-draft` rows), **49 / 49 (100.0%)** reproduce the exact underlying
integer counts — including 2,500-step carry (`288.2 s`), 4,000-step size-ladder (`166.5 s`,
`28/242`), all five 3,000-step Gen 21–22 fact-tuning runs (`755.1 s`), the 12,000-step Gen 23
grade-12 scratch run (`603.7 s`, `0.145` / `0.950`), and all three Gen 24 grade-12 transfer
runs (`983.3 s`, including 12,000-step `0.140` / `0.0258`). Every single failure came from
engineering hygiene (missing `sys.path.insert`, rounded transcription at `tol=0`, an off-by-one
JSON index, unversioned script evolution, and one undocumented scratch checkpoint) — never from
stochastic drift.

**Start/end review defects fixed.**
- `tools/benchmarks.py reproduce` previously exited `0` even on `DIFFERS` or `FAILED`; it now
  returns `1` unless the entry matches.
- `Registry.reproduce` previously threw an unhandled traceback on missing JSON keys or command
  timeouts; it now returns a structured `FAILED` line.
- `tools/repair_gate_eval.py` and `tools/summary_eval.py` now insert the repository root into
  `sys.path` like all other tools; cold invocation without `PYTHONPATH` matches (`6/6`, `0/6`,
  `11.183x`).

**Frozen ledger seals (`benchmarks/ledger.frozen.json`, scope `generations_1_through_26`, frozen at `0fbbe13`):**
- `registry_sha256`: `71c21bedd40b42f0047de13cb759432bd2e3c16d11299e80c15d0147585ef66c`
- `ledger_sha256`: `1d560d7b68aefeb383b4681f1df6379b0eefc9094b70739641a4c56f91e963fe`

    python3 tools/audit_ledger.py --plan
    python3 tools/audit_ledger.py --run --out /tmp/ultron-audit
    python3 tools/audit_ledger.py --verify-freeze benchmarks/ledger.frozen.json --out /tmp/ultron-reg-audit


## Generation 28 — capacity rungs, and a supervised procedure that does not help

Generation 23 left two things open: does a bigger rung do better on the same grade-12 corpus,
and does supervising the *working* teach the procedure rather than the answer? This wires both
and answers the second.

`tools/grade12_bench.py --rung 796k|5.7M|27.7M` resolves a Generation 19 ladder shape, so a
capacity trial means the same widths every time instead of new ones per experiment.
`--scratchpad` replaces each answer with a worked line that ends in it (`2*8*8+9=137`), scored
on the final integer — Generation 22's finding applied to grade 12.

### Measured — a null, and a cost

796k, 400 items a topic, 6,000 steps, identical corpus:

| Run | Mean held out | quadratic-sum | slope | Computed topics |
|---|---:|---:|---:|---:|
| answer only | 0.140 | 1.000 | 0.200 | 0.000–0.100 |
| worked line | **0.148** | 1.000 | 0.250 | 0.000–0.100 |

**Writing the working down does not teach the procedure.** Same model, same budget, same
topics; the gap is inside the noise of a 20-item held-out set. Generation 22's scratchpad win
was about *composition* — two recalls and a comparison crammed into one step — where
intermediate tokens relieve the bottleneck. Grade 12 is not one bottleneck: it is ten different
procedures sharing one small set of weights, and intermediates do not create room for them.

**Steps are flat as well.** 6,000 steps score 0.140 against 12,000 steps' 0.145 on the same
corpus: the model reaches "memorise the items" quickly and stays there.

**The 5.7M rung is measurable and expensive.** At batch 8 this machine spends about 0.5 s a
step at 5.7M against 0.053 at 796k — roughly 20x, not the 4.7x the ladder measured at batch 4,
because the smaller batch dominates the ratio. The 6,000-step trial is therefore an hour and was
not run to completion; it is one command on a machine with more cores.

    python3 tools/grade12_bench.py --rung 796k --per-topic 400 --steps 6000 --scratchpad
    python3 tools/grade12_bench.py --rung 5.7M --per-topic 400 --steps 6000

**A process lesson that cost an hour.** Two runs launched through a shell wrapper outlived their
timeouts and shared two cores; every timing taken during that window was 15–20x too slow and one
run looked like a regression that did not exist. `pgrep -af grade12_bench` before trusting any
timing is now part of the procedure.


## Status

- **Generation 1: done.** Precision 1.000 at 0.800–0.983 coverage; 15 tests.
- **Generation 2: done, with narrowed scope** (expression family only; 426/426 exact, zero
  model calls).
- **Generation 3: done** — code landed; measurement is a documented null.
- **Generation 4: done** — gate built and measured (6/6 honest, 0/6 on three cheats); the
  control shows the held-out suite is what stops the special-case cheat.
- **Generation 5: done** — 11.2× compression on the leanest harness with all decisive
  fields retained; pathological output bounded at 110 characters.
- **Generation 6: done** — loop implemented and measured; the result is a documented
  null on a saturated model, with a positive signal only where headroom exists.
- **Generation 7: done** — 0.990 from 10% of the questions at a tenth of the wall clock;
  the control shows the advantage is per question and per second, not per token.
- **Generation 8: done, with a negative result** — 1.000 in distribution, 0.000 on both
  unseen sets, with the invented carry visible in the generated working. The evaluation
  path is 6.6x faster.
- **Generation 9: done** — replay keeps 98% of the earlier task against 1% without it,
  and the sampling path Gens 1–3 use is 3.2x faster.
- **Generation 10: done** — coverage 0.915 → 0.967 at precision 1.000, with the cost curve
  and a knee at budget 10; Gen 1's loop is 4.2x faster.
- **Generation 11: done** — 378 tokens/s for one sequence, 8,660 batched; a real defect in
  Gen 9's sampler (no token bound) found by the benchmark and fixed, worth 5.2x on the
  affected path.
- **Generation 12: done** — nine numbers registered with their commands, revisions and
  contamination checks; verification runs in the gate.
- **Generation 27: done — full reproducibility audit & SHA-256 frozen ledger (roadmap complete)** — `ultron_core/audit.py` + `tools/audit_ledger.py` deduplicated all **57** pre-freeze entries into **26** unique commands (**2.19×**) and re-executed every runnable one from scratch at `0fbbe13` (**3,189.3 s** CPU). Cold audit: **45/57 (78.9%)** reproduced (**43/57 = 75.4%** exact within `1e-12`, **2** within tolerance), **5** drifted, **2** `missing_prerequisite`, **2** `missing_key`, **3** `command_failed`. **0/57** algorithmic non-determinism: **49/49** deterministic non-superseded runnable entries match exact integer counts once accounting for missing `sys.path.insert` in `repair_gate_eval.py`/`summary_eval.py` (fixed), rounded floats at `tol=0` (`0.967` vs `412/426`, `0.98` vs `97/99`), and an off-by-one key index (`sampling-best-first-sample` registered `cells.0` instead of `cells.1` = `398/426` bit-exact). Remaining gaps: `+25.8%` CPU timing on `decode-tokens-per-second-batched`, Gen 21/22 `fact_tuning.py` corpus/schema drift (`3` Gen 20 entries), and undocumented `--draft /tmp/ultron-draft` (`2` Gen 18 entries). Sealed in `benchmarks/ledger.frozen.json` (`ledger_sha256=1d560d7b68ae...`), now verified automatically by `tools/benchmarks.py verify`; fixed `benchmarks.py reproduce` non-zero exit code on `DIFFERS`/`FAILED`.
- **Generation 26: done — failure analysis, robustness & three corrections** — `ultron_core/robustness.py` + `tools/robustness_bench.py` classify **36/36** held-out failure rows (`0` unclassified: `23` `off_by_one`, `10` `digit_length_error`, `3` `extra_carry`), revealing only **15 unique failed prompts across 238 unique questions** (`223/238 = 0.9370`; `13` single-digit, `1/118` true 2-digit, `1/60` 3-term). Fixed `answer_checking.py` unevaluated numeric echoes (`"2 + 3"`) and bare literals (`"42"`); `safe_answer` achieves **0/48** false answers and **0/11** candidate spoof accepts (vs **40/48 = 0.833** raw LM numeric hallucinations). Corrected Gen 15 (`decorated` 0/426 was **426/426 context overflow** at 51–55 tok; in-context `short_prefix` scores **29/426 = 0.068**; single-char edits drop to `0.101–0.300`; `commuted` splits **315/315** seen-in-train vs **77/111 = 0.694** unseen; refusal-first canonicaliser recovers **0.915** at the system level) and Gen 17 (all 3 int8 flips are wrong→wrong on `What is 0 + 2?`, **`0.0` accuracy loss**). Measured two-vocab BPE saturation (`455` on arithmetic: `16.03 → 15.56 tok/q`; `911` on mixed math: grade-12 `22.65 → 18.03`, self-facts `33.58 → 16.89`).
- **Generation 25: done — real serving stack, mixed numbers** — `ultron_core/serving_engine.py` + `tools/serving_bench.py` wire continuous batching, float32/int8 LRU prefix caching (fixing `UltronLM.copy_caches` for `QuantizedKVCache`), and a deterministic learned logistic reranker to `/tmp/ultron-mixed`. Shared-prefix (426 q, B=8): **426/426** byte-identical float32, **3.76×** int8 live cache compression (86,768 vs 326,656 B; **90.5×** below `batch_all`'s 7.85 MB) at **423/426 (0.993)** agreement; batched admission prefill delivered **1.45–1.64×**. Skewed decode (64 q, 3 vs 20 tok, B=8): **3.90×** slot utilisation, **1.30×** p50 latency, **2.02×** TTFT p50 vs `wave` (64/64 identical), while unbounded `batch_all` keeps the raw throughput lead. Learned reranker fits on 200 disjoint training questions (13 sampled negatives) and raises candidate AUROC **0.959 → 0.965**, but top-1 accuracy ties greedy (**390/426**, behind `majority_vote` 394/426).
- **Generation 24: done — grade-12 transfer is a null** — fine-tuning `/tmp/ultron-mixed` on grade 12 scores **0.120** narrow (120/4k, `lr=3e-3`), **0.095** narrow (`lr=3e-4`), and **0.140** full (400/12k, `lr=3e-3`) against Gen 23's **0.145** from scratch (computed 9-topic mean 0.028–0.044 vs 0.056). At `3e-3` arithmetic drops 0.915 → 0.026 (11/426, 2.8% retained); at `3e-4` 45.9% (179/426) survives yet transfer still fails, and the arithmetic BPE inflates grade-12 prompts **19.8 → 25.5 tokens** (+28.5%).
- **Generation 23: done, and it is a boundary** — ten grade-12 topics, 2,900 items, 12,000
  steps: training loss 0.004, held-out mean **0.145**, and the only topic it generalises
  (0.950) is the one whose answer is a coefficient copied from the question. Quadrupling the
  corpus moved the mean by 0.02.
- **Generation 22: done, and it overturns 21's conclusion** — the model can compare (0.855 on
  held-out digit pairs), and it composes its own facts on unseen pairs at **0.786** when the
  answer writes the two values down before choosing, against 0.267 in one step. Generation 21
  blamed capacity for what was an answer-shape defect; paraphrase invariance (0.357) is the
  part that survived the correction.
- **Generation 21: done, and its conclusion was wrong** — doubling the wordings moved paraphrase
  recall to 0.286–0.357, and unseen comparison pairs land at 0.500 with the attribute facts
  removed entirely. Three attempts at the same wall: a 796k model with a 48-token context
  stores prompt-to-answer strings and no relations.
- **Generation 20: done, and it is mostly a null** — the model can be made to answer its
  own measurements exactly when asked the way it was taught (1.000) but only 0.333 when
  paraphrased, 0.000 on a fact it was never told, and it pays 0.915 → 0.455 of its
  arithmetic for the privilege even with a quarter of every batch replayed.
- **Generation 19: done — cost measured, accuracy a null** — 796k, 5.7M, 27.7M and the 63.7M
  preset priced at 0.027 / 0.134 / 0.514 / 2.345 s a step with 0.95 GiB of state, so time
  binds and memory does not; at an equal 4,000 steps 7.2× the parameters bought 1.2 points.
- **Generation 18: done, speculation null and sampling positive** — 426/426 answers identical
  under every drafter, and both drafters slower (0.32×, 0.66×) because a 2-layer draft costs
  0.47 of the target and break-even needs 2.9 accepted tokens a round against 2.39 measured;
  meanwhile temperature 0.3 beats greedy 0.934 to 0.915, which restates Gens 13–15's baseline.
- **Generation 17: done, and it is the first cohort** — int8 KV cache at **3.76x** smaller
  (13,056 against 49,152 bytes a sequence) with **423/426** answers identical; the first
  design, with float32 scales, was barely smaller than the cache it replaced.
- **Generation 16: done, implemented and correct, null on speed** — 426/426 cached answers
  identical, and no measurable gain: the chunked-prefill path is 2.2× slower per token than a
  fresh prefill at this size, which cancels the 18 tokens it saves.
- **Generation 15: done, and it reframes the rest** — the same arithmetic in different words
  falls from 0.915 to 0.000–0.033; one polite prefix before the untouched prompt takes it to
  zero. Every other accuracy in this file is a property of that prompt.
- **Generation 14: done, with a positive and a null** — confidence ranks correctness well
  (AUROC 0.959) but the scale cannot be fitted where it should be (the training split is
  100% correct); fitted on a disjoint half it transfers, ECE 0.064 → 0.048.
- **Generation 13: done, with a negative result** — consensus reaches 0.991 precision only at
  0.779 coverage and gets none of the sixteen unverifiable questions right; the greedy
  control and the samples now come from one padded batch (6.74 s → 4.32 s, identical answers).
