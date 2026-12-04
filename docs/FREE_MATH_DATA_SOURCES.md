# Free maths data: what exists, what ULTRON can use, and what it must refuse

Surveyed 2026-12-04 against four gates that do not move:

1. **Permissive licence only** — MIT, Apache-2.0, BSD-3-Clause, CC0. Enforced by
   `tests/python/test_import_open_math_dataset.py`, not by good intentions.
2. **Reachable from this sandbox** — `github.com`, `codeload.github.com`,
   `api.github.com`, `registry.npmjs.org`, `pypi.org`. A dataset that lives only on
   Hugging Face or Google Cloud Storage is out of reach here, whatever its licence.
3. **Every kept answer is recomputed here**, from the question text, exactly. A row
   that merely *asserts* an answer is not data; it is unverified text.
4. **No pretrained weights, no external API as the brain.** Unchanged.

Outcome: **three sources usable, 27,723 verified rows on disk**, and a printed
reason for every source that is not.

## What ULTRON has now

| source | licence | rows kept | how each row is verified |
|---|---|---|---|
| `openai/grade-school-math` (GSM8K) | MIT | **6,924** of 7,473 | every `<<expr=result>>` annotation recomputed; final answer must equal the last annotation |
| `arkilpatel/SVAMP` | MIT | **999** of 1,000 | its `Equation` recomputed and compared to the stated `Answer` |
| `deepmind/mathematics_dataset` | Apache-2.0 | **19,800** generated | answer re-derived from the question by one of twenty-six checkers in `ultron_core/answer_checking.py` |

Total 27,723 rows / 18.2 MB in `data/external/`, each with a `.manifest.json`
carrying the pinned commit, licence, digests and refusal histogram.

## The DeepMind generator is the best of the three

`deepmind/mathematics_dataset` (Saxton, Grefenstette, Hill, Kohli, 2018) is
**code that generates question/answer pairs**, Apache-2.0, with the pre-generated
corpus (2 million pairs per module) hosted on Google Cloud Storage — unreachable
here, and unnecessary. Running the code locally gives unlimited rows, reproducible
from a pinned commit, with the generator itself as the licence holder.

`tools/import_deepmind_math.py`:

```
$ PYTHONHASHSEED=0 python3 tools/import_deepmind_math.py --per-module 600
rows 19800 · rejected 11994 (11825 phrasings no checker recognises, 53 duplicates,
116 answers over the length budget, 0 disagreements)
commit 427f45075f84b8b9774950196ad63867ca20ffb3 · patch_sha256 4f02a6b8…
patched file mathematics_dataset/sample/polynomials.py · patch_file_sha256 b9dfd663…
dataset_sha256 6ee5efd5e691421f5287cd9d4d04e473ae17f7289f1b8738182e80f8db6b1683 · 11,118,120 B
$ python3 tools/import_deepmind_math.py --audit data/external/deepmind.jsonl
{"rows": 19800, "verified": 19800, "failure_count": 0}
```

19,800 rows over 33 modules, all re-derived **offline** (the audit needs no
upstream code, no network, and no trust in the generator).

`PYTHONHASHSEED=0` is not decoration. Upstream draws from Python sets, whose
iteration order randomises per process, so two runs with the same seed keep the
same *kind* of rows but not the same rows. Pinned, the corpus is reproducible to
the byte: a second run produced an identical file with an identical digest. The
importer records whatever `PYTHONHASHSEED` was in the manifest and prints a note
when it is unset.

Three honesty notes:

- **The importer enforces the mixer's budget.** `MAX_ANSWER_CHARS` is 64, the same
  number `ultron_core.training_mix` uses: a row that can be audited but never mixed
  is not corpus, so it is refused here instead of discovered later.
- **A compatibility patch is applied and recorded.** Upstream is from 2018 and
  calls `ndarray.itemset`, removed in NumPy 2, in two places. The patch is a
  two-line assignment rewrite; its digest goes in the manifest so a reader can
  see exactly what changed. Without it the polynomial modules cannot generate.
- **33 of 56 upstream modules are imported, 23 are not.** The unimported ones are
  the *composed* variants (a mashup of "Suppose <system of equations>", "Let
  f(x) = …", derivative chains and a final question), `polynomials__simplify_power`
  (fractional exponents), `algebra__polynomial_roots`, `arithmetic__simplify_surd`
  and `numbers__is_prime`. The first two groups are generator grammar we have not
  taught the verifier; the last two are refused for a harder reason — `is_prime`
  is not reproducible under reseeding in the upstream code, so its rows cannot be
  re-derived at all, and a surd identity is outside exact rational arithmetic.
  `no checker recognises this question: 11825` is not a failure of the data; it is
  a limit of the verifier, stated instead of hidden.

## Sources that were refused, with the reason

| source | licence | status | why refused |
|---|---|---|---|
| **MATH** (`hendrycks/math`) | MIT (repo) | **excluded** | the repository contains loaders and file lists, not the 12,500 problems. The data was served from Berkeley (unreachable here) and Hugging Face, where it was **removed in January 2025 after a DMCA notice from Art of Problem Solving**, the competition archive the problems came from. Fetching it from a mirror would be a copyright question dressed as a licence question. |
| **ASDiv** (`chaochun/nlu-asdiv-dataset`) | **CC BY-NC 4.0** | **excluded** | non-commercial. 2,305 problems with a `Formula` per problem would otherwise be ideal — it is the natural extension of SVAMP. Refused on licence alone. |
| **AQuA-RAT** (`google-deepmind/AQuA`) | Apache-2.0 | **not yet** | reachable (31 MB, verified) and permissively licensed, but the answer is a multiple-choice letter and the rationale contains no checkable annotation: there is nothing to recompute. Would need an option-elimination checker first. |
| **PRM800K** (`openai/prm800k`) | MIT (code) | **excluded** | 800k step-level labels — exactly the supervision ULTRON's step checker could use. But the problems are MATH/AoPS-sourced, so an MIT licence on the *labels* does not settle the provenance of the *problems*. Same reason as MATH. |
| MetaMathQA, MathInstruct, Orca-Math, OpenMathInstruct-2, NuminaMath | mixed (several CC-BY-4.0/NC) | **not reachable** | Hugging Face only. Not in the sandbox allowlist, and the licence of several is outside the permissive set. |

### Textbooks: the prose ULTRON would want, and why none of it is imported

A principle needs a *statement*, and textbooks are where statements come from. Every
candidate was checked for the same three gates - licence, reachability, and whether
the licence survives compression:

| source | licence | status | why |
|---|---|---|---|
| **OpenStax Prealgebra 2e** (`openstax/osbooks-prealgebra-bundle`) | **CC BY-NC-SA 4.0** | **excluded** | reachable (568 MB bundle of CNXML modules, `LICENSE` inspected) and exactly the right level - whole numbers, place value, fractions - but the NC term is refused outright, the same reason ASDiv was refused. |
| **Book of Proof** and other ND titles | CC BY-ND | **excluded** | "no derivatives". Compressing an explanation into a principle *is* a derivative, so the licence would forbid the only thing ULTRON would do with it. |
| **Selinger, *Linear Algebra*** | CC BY 4.0 | **not used** | reachable and permissive, but undergraduate linear algebra: no row of the verified corpus is about vector spaces, so nothing could be checked against it. A candidate for later, not now. |
| **AlJabr** (`wenweili/AlJabr-1`) | CC BY 4.0 | **not used** | reachable, permissive, high-school algebra - in Chinese. Useful if the corpus ever needs Chinese exposition; useless as English teaching text. |

So the statements in `docs/PRINCIPLES.md` are **written here**, from the mathematics,
with no upstream prose copied. That is also why they can be short: nothing is being
summarised second-hand.

### What would change those verdicts

- **A local fetch the owner runs.** If the owner downloads a corpus in Colab and
  drops it in Drive, the *licence* gate still applies, but reachability stops
  being the blocker. The recompute gate would still drop every row without a
  checkable claim.
- **More checkers.** This is what the last round did: adding exact
  differentiation, positional-notation, rounding, base-conversion, factorisation,
  ordering, sequence, clock, unit-conversion and sampling-without-replacement
  checkers took the DeepMind import from 15 modules / 6,000 rows to 33 modules /
  19,800 rows **without downloading a single new byte**. AQuA's multiple-choice
  rows would need an option-elimination checker, and DeepMind's 23 remaining
  modules need a grammar for the composed "Suppose … / Let f(x) = …" contexts.

## Data in general: what a 61.8M maths model actually needs

| need | free source that fits the gates | status |
|---|---|---|
| arithmetic fluency | DeepMind `arithmetic__*` (5,600 rows imported) | ✅ |
| one-variable algebra | DeepMind `algebra__linear_1d` (400) + core generator | ✅ |
| worked step traces | `ultron_core/axiom_traces.py` (generated, not imported) | ✅ |
| word problems | GSM8K (6,924), SVAMP (999) | ✅ |
| competition mathematics | MATH / PRM800K — refused (provenance) | ❌ |
| proofs | none that is both free-to-redistribute and verifiable | ❌ |
| Chinese/multilingual maths (TAL-SCQ, CMATH) | not reachable, licence unverified | ❌ |
| evaluation-only benchmarks | `ultron_core/frozen_evaluation.py` already holds out local topics; imported rows are not used for scoring | ✅ local only |

Note what the table is *not*: it is not a claim that ULTRON is close to Claude or
Qwen. 27,723 verified rows and a step checker are a foundation for measuring
reasoning, not a substitute for the billions of tokens those models saw.

## Reproduce

```bash
python3 tools/import_open_math_dataset.py --source gsm8k --limit 7000
python3 tools/import_open_math_dataset.py --source svamp --limit 1000
python3 tools/import_deepmind_math.py --per-module 400
python3 tools/import_deepmind_math.py --audit data/external/deepmind.jsonl   # offline re-check
python3 -m ultron_core.training_mix --generated 1400 --traces 1400 \
    --imported data/external/deepmind.jsonl --ratio 70:30 --rows 4000 --out data/mix/train.jsonl
```

The data files are git-ignored: they are reproduced from pinned commits, not
committed. The manifests record what a given run actually contained.
