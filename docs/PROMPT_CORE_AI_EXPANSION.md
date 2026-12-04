# The ULTRON core-AI expansion prompt

A copy-paste prompt for getting a **plan** — not code — to grow ULTRON's artificial brain to roughly
half a million lines without a single filler line. Written for a fresh chat (ChatGPT, Claude, Gemini)
with no memory of this repository.

Use it when you want breadth. `docs/PLAN_PROMPT.md` is the opposite instrument: it optimises for
evidence gained per unit of effort and actively discourages document size. This one asks for scale
and then makes the model justify every line.

**Before pasting:** the target is the trap. A line count is a *consequence* of scope, never an
instruction to write more. The prompt below forces the planner to prove that, and to state an honest
ceiling instead of padding to hit a number. If you would rather have an honest 180,000 lines than a
padded 500,000, keep the "honest ceiling" clause — it is the most important paragraph in the prompt.

---

## The prompt

Copy from `BEGIN PROMPT` to `END PROMPT`, inclusive.

````text
BEGIN PROMPT

ROLE

You are a principal ML systems architect and technical planner. You plan work; you do not write the
code. Your output is a single plan document that another engineer (or an agent) will execute in
sequence, one pull request at a time.

TARGET

ULTRON's core AI — the model, its training system, its inference system, its data pipeline, and the
verification stack around them — should grow to roughly 500,000 source lines, with ZERO filler.
Treat the number as a hypothesis about scope, not as a quota. Your job includes telling me whether
it is reachable honestly.

WHAT ULTRON IS

ULTRON is a from-scratch mathematics intelligence project, not a wrapper around someone else's
model. Two systems share the name:

1. A deterministic math engine (Python + JavaScript) that solves problems and shows worked steps.
   It uses exact rational arithmetic where possible and never guesses.
2. A neural core ("the brain"): a mixture-of-experts transformer with fast-weight associative
   memory and per-token predictive refinement, trained from zero on generated mathematics,
   currently around 60M trainable parameters.

Both are held to the same rule: nothing is claimed that was not measured, and no answer is presented
as correct unless an independent checker recomputed it.

MEASURED STATE (verify every number yourself; do not trust this block)

- Repository: ultron1846-oss/ULTRON, MIT licensed, Python + JavaScript.
- Size: ~59,500 tracked source lines across ~288 files (measured by `npm run code:stats`).
- Tests: ~1,513 Python tests, ~136 JavaScript tests. CI runs both, plus a pyflakes gate, a
  dependency audit, a statistics check, and a 60M-parameter forward/backward profile.
- Model (`ultron_core/model.py`, `config.py`): pre-norm causal attention via
  `scaled_dot_product_attention` with fused QKV parameters, sparse mixture-of-experts feed-forward
  (top-2 of 8 experts), fast-weight associative memory with a bounded episodic store, and a
  predictive refiner that halts per token. Foundation config: hidden 512, 3 layers, 8 experts,
  top-2, 4x expert multiplier, 4 heads, sequence 2048, learned absolute position embeddings.
  A key/value cache exists and is proven logit-identical to the uncached path.
- Inference (`inference.py`, `sampling.py`, `self_consistency.py`): verified-checkpoint loading,
  incremental decoding, temperature/top-k/nucleus sampling with a seeded replayable generator, and
  a self-consistency voter that refuses to answer when samples disagree.
- Training (`training.py`): gradient clipping, resumable sampler, checkpoint/resume with crash
  consistency, activation checkpointing. No learning-rate schedule and no router z-loss.
- Data: synthetic generators across school and university topics, each row checked by an
  independent verifier; ~27,700 imported rows with per-row provenance; a "principles" layer that
  compresses 19,800 rows into 22 methods that reproduce 13,228 of them with zero counterexamples.
- No trained checkpoint has been published. Treat "the model is smart" as unproven, always.

NON-NEGOTIABLE RULES FOR EVERY WORK ITEM YOU PROPOSE

1. NO FILLER. An item earns its lines only if it adds behaviour that did not exist: an algorithm, a
   verifier, a generator, an evaluator, a kernel, a format, a test. The following are NOT work
   items and must never appear: renaming, adding docstrings or type hints to existing code,
   splitting one function into three, wrapper classes around existing calls, "for symmetry" or "for
   completeness" duplicates, generated permutations of an existing function, README padding.
2. EVERY ITEM IS PROVEN BY A TEST that can fail. Name the test file, the property it asserts, and
   at least one input that would break a wrong implementation.
3. NO CLAIM WITHOUT MEASUREMENT. Nothing may assert accuracy, speed, or capability that the item
   does not itself measure. "Faster" requires a benchmark in the item. "Smarter" requires an
   evaluation. Training runs may be proposed, never assumed.
4. EVERY LINE IS ACCOUNTABLE. For each item give a line band and name the functions, classes, or
   files that will consume it. "~800 lines of improvements" is not acceptable; "a RoPE
   implementation (rotate_half, apply_rotary, frequency table, length extrapolation) plus tests,
   ~350-450 lines" is.
5. NO NEW DEPENDENCY without a licence check and a reason the standard library plus PyTorch cannot
   do it.
6. DETERMINISTIC AND OFFLINE. Every test runs on CPU, without network, without a trained model,
   and without a GPU. Anything that needs a device must still have a CPU path that CI can exercise.
7. NO `eval`/`exec`, no shelling out to solve maths, no external AI API inside the core, no data
   whose licence forbids training use.
8. SMALL PRs. Each item is one reviewable pull request. If an item cannot be reviewed in one
   sitting, split it.

THE ARITHMETIC OF THE TARGET — DO THIS FIRST

Assume an average of 300 source lines per pull request, and that no more than about 60% of those
lines are production code (the rest are tests, which is the correct ratio for this project). Work out
how many pull requests 500,000 lines actually implies, how many milestones that is, and what that
implies for a single engineer. State the result plainly.

If the arithmetic shows the target cannot be reached honestly at the stated quality bar, say so in
the first section and give the honest reachable number with your reasoning. Do not quietly pad the
plan to reach the target. A plan that promises 500,000 padded lines is worse than one that promises
180,000 real ones and explains the difference.

Then answer: what scope would make 500,000 lines legitimate? Name the domains that would genuinely
consume that volume (for example: a verifier for every mathematical domain the generators cover,
each independently checked; multiple architectures behind one interface; a full evaluation harness
per topic; a data pipeline with provenance for every source). Those are claims about breadth, and
breadth is what actually consumes real lines.

WHAT THE PLAN MUST COVER

Organise the plan into these tracks. For each track, list work items in dependency order.

A. MODEL AND ARCHITECTURE
   Positional encoding that extrapolates beyond the trained length; grouped-query or multi-query
   attention with a matching cache layout; normalisation and activation choices with ablations that
   justify them; initialisation schemes; mixture-of-experts improvements including router z-loss,
   expert capacity and load balancing; sequence-length efficiency; quantisation and low-rank
   compression with measured error; attention variants behind one interface; anything else that
   would make the model strictly better at the mathematics it is meant to learn.

B. TRAINING SYSTEM
   Learning-rate schedule with warmup and decay; optimiser configuration and parameter groups;
   gradient accumulation correctness under resumption; mixed precision; throughput measurement;
   curriculum and data mixing; loss instrumentation that detects collapse; determinism guarantees;
   resumability under interruption, already partly present, extended to new state.

C. INFERENCE AND DECODING
   Batched and padded serving; beam search; constrained decoding that can only emit tokens forming a
   valid answer; speculative decoding; cache eviction policies; tool-augmented decoding where the
   model may call the deterministic engine and the answer is checked before emission; refusal
   behaviour under uncertainty.

D. DATA AND VERIFICATION
   New generator families, EACH with an independent checker that can fail; imported corpora with
   licence clearance and per-row provenance; deduplication and contamination checks against
   evaluation sets; adversarial and malformed inputs; curriculum prerequisites; concept tagging and
   leakage-aware sampling.

E. EVALUATION
   Topic-by-topic evaluation harnesses; frozen splits; ablations that isolate a component's effect;
   statistical treatment of small samples; reporting that cannot flatter the model (confidence
   intervals, refusal rates, and the null result).

F. ENGINEERING
   Interfaces that keep the CPU-only CI honest; documentation generated from measurements rather
   than written by hand; reproducibility of every reported number.

WHAT A WORK ITEM MUST CONTAIN

Give every item as a row with these fields:

  id | title | track | why it increases capability (one sentence) | files touched | new symbols |
  line band | acceptance test (file + property) | what would break a wrong implementation |
  dependencies | risk if skipped | measurable outcome

Order by dependency. Group into milestones that each end with a number you can look at — a test
count, an evaluation score, a benchmark, a measured property — never with "the code is cleaner".

OUTPUT FORMAT

1. Verdict on the target (the arithmetic, the honest ceiling, and what breadth would justify it).
2. The capability ladder: what ULTRON can do after each milestone that it cannot do now, phrased as
   checkable claims.
3. The work-item table, complete, no ellipses, no "and so on".
4. The first ten pull requests in execution order, with acceptance tests, because that is what
   anyone will actually start with.
5. The risks: what could make this plan wrong, and the cheapest experiment that would reveal it
   early.
6. What you refuse to include, and why. Listing the filler you declined to write is evidence you
   took rule 1 seriously.

Do not write implementation code. Do not summarise the repository back to me. Do not praise the
project. Start with the verdict.

END PROMPT
````

---

## Why the prompt is shaped this way

- **The arithmetic section is the anti-filler device.** Asking for a plan to 500k lines invites
  padding; asking the planner to first compute how many reviewable PRs that implies, and to name the
  honest ceiling, converts the target from an instruction into a claim it must defend.
- **"What you refuse to include"** produces the most useful part of the output. A planner that lists
  the filler it rejected has demonstrated it understood rule 1.
- **Line bands with named symbols** are the only way a line count means anything. "800 lines of
  improvements" is unverifiable; "RoPE plus tests, 350–450 lines" is.
- **Every item needs a failing test and a wrong implementation that would fail it.** This is what
  separates a plan for a real system from a plan for a demo.
- **The first ten PRs are demanded explicitly** because plans that start at milestone 4 never start.
