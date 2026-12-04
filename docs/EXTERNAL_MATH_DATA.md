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
| **Total** | **7,923 verified rows** | MIT | 6,924 with steps | **6.8 MB** |

Both live in `data/external/` (git-ignored) with a `.manifest.json` each, pinned to a commit and
carrying the source file's `sha256`.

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

## Open question: how should imported rows be mixed?

Not decided, and not needed until they are used:

1. **Never mix** — keep imported data for evaluation only.
2. **Mix with a declared ratio** (e.g. 1 imported row per 3 generated) recorded in the manifest and
   in `brain-info.json`, so a trained checkpoint's data provenance is unambiguous.
3. **Pre-train then fine-tune** on generated data, keeping the final model's data lineage clean.

Recommendation: **2**, because it keeps one training run reproducible from one manifest while the
question "does imported data help?" is answerable by comparison rather than belief.

## What this is not

- Not a shortcut to Claude. 6,924 grade-school word problems are not a reasoning corpus at frontier
  scale, and 61.8M parameters will not generalise from them to unseen mathematics.
- Not unverified data. Every kept row survived a recomputation.
- Not a licence to import anything. Each new source is its own decision with its own licence check.
