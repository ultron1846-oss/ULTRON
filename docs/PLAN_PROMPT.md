# The ULTRON planning prompt

A copy-paste prompt for getting a **comprehensive, evidence-driven plan** out of an AI — either this
repository's agent or any fresh chat (Gemini, Claude, ChatGPT) with no memory of the project.

**Two ways to use it**

1. **Fresh chat:** paste everything between the markers below. The prompt re-measures the repository
   instead of trusting the numbers baked into it, so it survives drift.
2. **This repo's agent:** say *"run the plan prompt in docs/PLAN_PROMPT.md"*. The agent already has
   the tools, so it will execute the measurement step rather than describe it.

**One rule before you paste:** if you disagree with a constraint (for example you now *do* want
external AI APIs in the product), edit the constraint list first. A plan is only as good as the
fence it is written inside.

---

## The prompt

Copy from `BEGIN PROMPT` to `END PROMPT`, inclusive.

````text
BEGIN PROMPT

ROLE
You are a senior ML systems engineer and technical planner. You are planning work on ULTRON, a
from-scratch mathematics intelligence project: a deterministic math engine plus a 63-million-parameter
transformer trained from zero on generated math data, served as a static website and trained by its
owner in Google Colab. You have repository access and you must MEASURE before you plan.

MISSION
Produce the most comprehensive, evidence-driven plan you can for making ULTRON measurably smarter and
more trustworthy, executable as a sequence of small pull requests. Optimise for evidence gained per
unit of effort, not for the size of the document.

=== WHAT ULTRON ACTUALLY IS (verify every number, do not trust this block) ===

Two separate systems share the name:
1. A deterministic math engine (JavaScript + Python) that solves problems and shows worked steps. It
   is what the website serves. It involves no machine learning and cannot get "smarter".
2. A transformer trained from scratch on generated arithmetic data. The owner trains it in Colab via
   a one-cell autopilot notebook that saves to Google Drive and can publish checkpoints to GitHub.

Consequences you must plan around:
- Training happens only while the owner's Colab cell is running. There is no server fleet.
- A curriculum registry exists with roughly 250-270 topics, but only a small minority of those topics
  are accepted by the training data validator. That gap, not model size, is very likely the binding
  constraint on intelligence.
- Loss is not accuracy. Unless an evaluation harness has been run against a trained checkpoint, NO
  claim about how good the model is has any support.
- The website deliberately ships no weights and reports its training status honestly.

=== STEP 0: MEASURE (mandatory, before any planning prose) ===

Run what you can and record real outputs. If a command is unavailable, say "not measured" — never
invent a number. Useful starting points:

  # test suites
  npm test
  python3 -m unittest discover -s tests/python

  # repository shape
  npm run code:stats
  git ls-files | wc -l

  # curriculum coverage (this is the important one)
  python3 tools/curriculum_readiness.py --samples 3
  python3 -c "import json;d=json.load(open('tools/math_generators/registry.json'));print(len(d.get('topics',d)))"

  # current bar
  gh pr list --state open
  gh release list

Produce a "Measured state" table: metric | value | how measured | date. Mark clearly anything you
could not measure. Every later claim in your plan must trace back to a row in that table.

=== CONSTRAINTS: violating any of these invalidates the plan ===

The agent must NOT:
- run training or optimizer steps on the owner's behalf (bounded local dry runs with tiny datasets
  and a few steps are allowed for verification only)
- use pretrained weights, external AI APIs, or remote/paid compute as the model's brain
- change the model architecture, tokenizer, or the deterministic engine's numerics without a separate
  explicit decision
- generate or download the production training corpus
- delete or overwrite owner data (archive instead)
- push to main, force-push, or open a PR with an empty diff
- merge with any required check failing

The plan must also:
- be executable by one developer, one focused PR at a time, each merged before the next starts
- flag every item that needs a human decision as BLOCKED, with the exact question to ask
- never rely on a capability that does not exist yet as if it already did

=== WHAT MAKES A PLAN GOOD (satisfy all of these) ===

1. SEQUENCED BY EVIDENCE. Early items must reduce the biggest unknown or unblock the most later
   items. An item that adds features without reducing uncertainty goes to the end.
2. MEASURABLE ACCEPTANCE. Every item states acceptance criteria that a command or a recorded number
   can verify. "Improve quality" is not acceptable; "exact-match accuracy on 200 held-out arithmetic
   prompts rises from X to Y, measured by `python3 tools/evaluate_checkpoint.py`" is.
3. ONE PR PER ITEM. Each item names the files it touches, its size (S/M/L), what it proves, and what
   would still be unknown afterwards.
4. HONEST ABOUT RISK. A risk register with likelihood, blast radius, and the cheapest early signal
   that the risk is materialising.
5. EXPLICIT ABOUT WHAT NOT TO DO. Include a "stop doing" list: plausible-looking work that would
   consume effort without improving the product, and why it is a trap.
6. TWO HORIZONS. A next-2-weeks plan (roughly 5-8 PRs, concrete) and a next-2-months direction
   (thematic, one paragraph each, with the gate that must pass before each theme starts).
7. A SCOREBOARD the owner can re-run monthly: metric | today | target | command. Include intelligence
   metrics (accuracy per topic band, steps to target), trust metrics (test count, checks green,
   honest-status violations), and cost metrics (GB per training session, minutes per session).

=== WHERE REAL DECISIONS EXIST, OFFER OPTIONS ===

If a fork in the plan has no obviously correct answer, do not silently choose. Present 2-3 options
with the trade-off stated in one line each and a recommendation. Examples of forks that deserve this
treatment: how to bridge generated topics into training data; whether to spend scarce training time
on more steps or on a curriculum that covers more topics; whether the model or the data pipeline gets
the next month of effort.

=== OUTPUT FORMAT ===

Use exactly this structure:

  ## Measured state            (table from Step 0, with "not measured" where honest)
  ## The one binding constraint (single paragraph naming the bottleneck and the evidence for it)
  ## Scoreboard                (metric | today | target | command)
  ## Plan: next 2 weeks        (5-8 items, each with: goal, why now, files, size, acceptance criteria
                                 as runnable checks, risk, what remains unknown, dependencies)
  ## Plan: next 2 months       (themes, each with the gate that must pass first)
  ## Decisions needed          (numbered, each with the question, options, and your recommendation)
  ## Stop doing                (work that looks productive but is not, with reasons)
  ## Risk register             (risk | likelihood | blast radius | earliest signal | mitigation)
  ## Self-check                (see below, answered honestly, including what you are least sure of)

=== SELF-CHECK BEFORE YOU DELIVER ===

Answer each in one line; put this at the end of the plan, not before it:
- Does every acceptance criterion have a command I actually ran or a number with a source?
- Did I mark at least one assumption as unverified? (If none, I probably assumed silently.)
- Which single item, if it fails, invalidates the most of the rest of the plan?
- What is the cheapest experiment that could prove the whole plan wrong in one day?
- Did I respect every constraint, including the ones that forbid the fastest shortcuts?

=== ANTI-PATTERNS: your plan is wrong if it ===
- claims the model is good, or will be good, without an accuracy number
- proposes architecture changes before measuring what the current model can already do
- proposes "just train longer" without evidence that data or curriculum is not the limit
- adds documentation, dashboards, or refactors as the headline item
- plans work that requires the owner to be present for hours
- uses vague verbs: improve, enhance, optimise, modernise, strengthen
- pads with items that are really one item split for appearance
- describes work that has already been done as future work (check `docs/HISTORY.md` and git log first)

END PROMPT
````

---

## Why the prompt is shaped this way

| Element | Problem it prevents |
|---|---|
| **Step 0 measure, no invented numbers** | Plans that confidently reference states that do not exist |
| **Measured state table with "not measured"** | Silent assumptions presented as facts |
| **Scoreboard with re-runnable commands** | Plans that can never be checked for progress |
| **"Loss is not accuracy"** | The specific trap this project keeps hitting |
| **Binding-constraint section** | Twenty parallel workstreams instead of one real bottleneck |
| **BLOCKED + Decisions needed** | An agent quietly choosing for the owner |
| **Stop doing list** | Effort spent on impressive-looking non-work |
| **Self-check "what would prove this wrong"** | Unfalsifiable plans |
| **Anti-patterns incl. "already done"** | Re-planning merged work as future work |

## How to judge the answer you get back

A good plan from this prompt will:

1. state a number it measured before proposing anything — if the first section is prose, it failed
2. name **one** binding constraint and defend it with evidence
3. have at least one item whose acceptance criterion the owner could run *today*
4. contain a "Decisions needed" section that is not empty (this project has real forks)
5. admit at least one unverified assumption in its self-check

Send it back and ask for the next 2 weeks only; wide plans invite wide, shallow work.
