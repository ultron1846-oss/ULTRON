# Open-source maths data

Owner decision (2026-12-03): **other open-source training data may be used, cherry-picking the maths.**

This does not change the two rules that still hold:

- **No pretrained weights.** A model's parameters never enter ULTRON's brain.
- **No external AI API.** No service answers on ULTRON's behalf.

Data is not either of those. A public maths corpus is a book, not a brain.

## The rule that makes importing safe

**A row enters only if this repository can independently check it.** Not "the source says
so" — the claim is recomputed here.

GSM8K exposes its arithmetic as calculator annotations:

```
Natalia sold 48/2 = <<48/2=24>>24 clips in May.
Natalia sold 48+24 = <<48+24=72>>72 clips altogether.
#### 72
```

`tools/import_open_math_dataset.py` re-evaluates every `<<expr=result>>` with a whitelisted exact
arithmetic evaluator (AST whitelist over `+ - * /`, `Fraction` results, depth-limited — **never
`eval`**), and requires:

1. every annotation recomputes exactly,
2. the `#### N` final answer equals the last annotation's result,
3. the question and solution fit sane bounds,
4. no duplicate questions.

Rows that fail are dropped **and counted by reason**, in the manifest.

## What is downloaded right now

| Dataset | Rows kept | Licence | Steps | Disk |
|---|---|---|---|---|
| GSM8K (`openai/grade-school-math`) | **6,924 / 7,473** | MIT | **all rows** | 6.3 MB |
| SVAMP (`arkilpatel/SVAMP`) | **999 / 1,000** | MIT | none | 0.6 MB |
| DeepMind generator (33 modules) | **19,800 generated** | Apache-2.0 | none | 11.1 MB |
| **Total** | **27,723 verified rows** | MIT + Apache-2.0 | 6,924 with steps | **18.2 MB** |

All three live in `data/external/` (git-ignored) with a `.manifest.json` each, pinned to a commit and
carrying the source file's `sha256`. The DeepMind rows are *generated* rather than downloaded, so
their manifest records the commit, the NumPy-2 patch digest and the digest of the patched file.

## Measured result — GSM8K (openai/grade-school-math)

| | |
|---|---|
| Source rows | **7,473** |
| Kept after verification | **6,924 (92.7%)** |
| Dropped: final answer disagrees with last annotation | 448 |
| Dropped: no checkable annotations | 95 |
| Dropped: question length | 4 |
| Dropped: unparseable annotation | 2 |
| Licence | **MIT**, © 2021 OpenAI |
| Pinned commit | recorded in the manifest; `sha256` of the source file too |

Compare with what the project generates: 5,000 rows of single-topic arithmetic, no worked steps.
This is 6,924 rows **with multi-step wording and verified intermediate arithmetic**.

## Measured result — SVAMP (arkilpatel/SVAMP)

SVAMP states each row as a problem plus the equation that solves it, so the same rule applies with a
different check: the equation is recomputed exactly and must equal the stated answer.

| | |
|---|---|
| Source rows | **1,000** |
| Kept | **999 (99.9%)** |
| Dropped | 1 — its own equation does not equal its stated answer |
| Licence | **MIT**, © 2021 Arkil Patel |
| Worked steps | **none** — SVAMP gives an equation, not prose steps |

That last row matters: these 999 rows can teach *answer prediction* but not *reasoning traces*, and
the importer records `has_steps: false` on every one of them rather than letting a consumer assume
otherwise.

## Usage

```bash
# see what would be kept, write nothing
python3 tools/import_open_math_dataset.py --source gsm8k --dry-run

# write rows + manifest (pinned to a resolved commit)
python3 tools/import_open_math_dataset.py --source gsm8k --limit 2000

# reproducible: pin the commit yourself
python3 tools/import_open_math_dataset.py --source gsm8k --commit <40-hex-sha>
```

Output: `data/external/<source>.jsonl` plus `.manifest.json`. Datasets are **git-ignored** —
they are reproducible from the pinned commit and digest, and do not belong in git.

## Every kept row says what it is

```json
{
  "id": "sha256 of source+question",
  "source": "gsm8k",
  "question": "...",
  "steps": ["Natalia sold 48/2 = <<48/2=24>>24 clips in May.", "..."],
  "answer": "72",
  "annotations_verified": 2,
  "validation": "arithmetic_annotations_verified",
  "license": "MIT",
  "provenance": "openai/grade-school-math@<sha>:grade_school_math/data/train.jsonl"
}
```

`arithmetic_annotations_verified` is deliberately **not** the same label as a locally generated
row's `semantically_checked`:

- a local row's answer is re-derived from the generator's own ingredients;
- an imported row's *arithmetic* is re-derived, but the **natural-language problem statement** is
  the source's own claim, which this repository cannot verify (does the story actually describe
  that equation? only a human can say).

That distinction is why imported rows live in their own file. Mixing them into training is a
**separate, explicit decision** (question open below), not something a flag does quietly.

## Licensing

MIT permits commercial use, redistribution and modification with attribution. The manifest records
attribution (`GSM8K, Cobbe et al. 2021, OpenAI`) and the licence per row, so any derived dataset
carries its own provenance.

Before importing any *other* source, check its licence. Datasets with research-only or
non-commercial terms must not be added here.

## A third source: DeepMind's generator, and a survey of what else exists

`tools/import_deepmind_math.py` generates rows from
`deepmind/mathematics_dataset` (Apache-2.0) and keeps only those whose answer
`ultron_core/answer_checking.py` can re-derive: **19,800 rows across 33 modules,
0 failures on an offline audit**. The corpus is 27,723 rows in total (GSM8K 6,924,
SVAMP 999, DeepMind 19,800). `docs/FREE_MATH_DATA_SOURCES.md` is the full survey — every
source checked against licence, reachability and verifiability, including the
ones refused (MATH/PRM800K on AoPS provenance, ASDiv on CC BY-NC, AQuA for
having nothing to recompute).

## Compressed principles: the rules instead of the rows

A corpus teaches a model what to answer; it does not teach *how the answer is
found*. `ultron_core/principles.py` keeps that second thing: 22 principles, each a
**method** that reproduces a whole family of rows by the rule a textbook would
state, and each replayed against the corpus before it is written.

```bash
python3 -m ultron_core.principles --out data/principles/principles.jsonl \
    --markdown docs/PRINCIPLES.md
# 22 principles, 13,228 of 19,800 rows reproduced, 0 counterexamples,
# 27 KB of principle against 11.1 MB of rows (about 411x smaller)
```

The worked example for the first principle is the kind of thing the corpus cannot
say at all:

```
align on the units digit, then add column by column
  5225
  1192
------
  4033
carry one for every ten the column reaches: the answer is 4033
```

Three rules keep this honest: the method never calls the checker that verified the
row; where the concept *is* the arithmetic, the method does not use the arithmetic
shortcut (addition is a column loop with carries, multiplication is partial
products, division is repeated subtraction, gcd is Euclid, sorting is comparison
only); and a single counterexample aborts the build instead of being averaged away.

**This does not train anything.** Parameters change only when a trainer runs, and
training remains disabled. What exists now is the *material* such a run would use:
27,723 verified rows, plus 22 principles that explain 13,228 of them.

## How imported rows are mixed (decided)

**Option 2: mix with a declared ratio**, recorded in the manifest. Implemented in
`ultron_core/training_mix.py` and documented in [`TRAINING_DATA_MIX.md`](TRAINING_DATA_MIX.md):

```bash
python3 -m ultron_core.training_mix --generated 1400 --traces 1400 \
    --imported data/external/gsm8k.jsonl --ratio 70:30 --rows 4000 --out data/mix/train.jsonl
```

Three properties make it safe rather than merely convenient:

* every row carries `validation_status` naming **which check it passed** — `locally_generated_replayed`,
  `derived_axiom_trace_audited`, or `imported_arithmetic_annotations_verified`. An imported row cannot
  present itself as locally generated, and a row whose kind and status disagree is refused on read;
* the ratio is enforced, not approximated: an impossible ratio fails the run instead of quietly
  shrinking the import, and the manifest records both the declared and the achieved ratio;
* reading re-verifies every row by kind (generator replay, step audit, annotation recomputation) and
  checks the file against its digest — a hand-edited row is caught by its own content, not by trust.

Options 1 and 3 remain available and are simpler: keep `data/external/*.jsonl` for evaluation only, or
pre-train on the mix and fine-tune on generated data only.

## What this is not

- Not a shortcut to Claude. 27,723 verified rows — most of them short template questions — are not a
  reasoning corpus at frontier scale, and 61.8M parameters will not generalise from them to unseen mathematics.
- Not unverified data. Every kept row survived a recomputation.
- Not a licence to import anything. Each new source is its own decision with its own licence check.
