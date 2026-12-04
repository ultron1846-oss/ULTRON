# Mixing local and imported maths at a declared ratio

The owner allowed open-source maths data. The danger that creates is not
licensing — it is that an imported row quietly starts behaving like a locally
generated one: counted in the same topic, verified by nothing, indistinguishable
six months later.

`ultron_core/training_mix.py` makes the two impossible to confuse.

## Every row says which check it passed

| kind | `validation_status` | verified by |
|---|---|---|
| `generated` | `locally_generated_replayed` | `validate_generated_math_sample` rebuilds prompt and answer from the recorded generation parameters, then the `example_id` digest is recomputed |
| `trace` | `derived_axiom_trace_audited` | `axiom_traces.from_row` re-audits every step against `check_equation_step` |
| `imported` | `imported_arithmetic_annotations_verified` | every `<<expr=result>>` is recomputed by `axioms.audit_prose_step`; SVAMP's `Equation` is compared to its answer |
| `recomputed` | `imported_answer_recomputed` | `answer_checking.identify_and_check` re-derives the answer from the question text (DeepMind rows; no worked steps) |

The status is on the row, not only in the manifest, so a reader who opens
`train.jsonl` sees `"imported_arithmetic_annotations_verified"` next to the row
it applies to. `from_dict` refuses a row whose `kind` and `validation_status`
disagree — an imported row cannot relabel itself as locally generated, and a row
that has been edited fails its own `row_id`.

`TrainingRow.detail` is deep-copied on construction, so holding the list you
passed in cannot edit a verified row afterwards.

Rows of kind `imported` and `recomputed` both count as external: `plan_mix` accepts
either in the imported list and refuses either in the local list, so a recomputed
row cannot pass itself off as locally generated data.

## The ratio is declared, enforced, and reported

```bash
python3 -m ultron_core.training_mix --generated 1400 --traces 1400 \
    --imported data/external/gsm8k.jsonl --ratio 70:30 --rows 4000 \
    --out data/mix/train.jsonl
```

```
rows 4000 · bytes 4,575,960 · sha256 a253c93e…
counts_by_kind {generated 1400, trace 1400, imported 1200}
declared_ratio 70:30   achieved_ratio 70:30   binding requested
validation_status_by_kind {…}
imported_sources ["GSM8K (Cobbe et al., 2021, OpenAI) (MIT)"]
```

- `--rows` is exact. If a source cannot fill its slot the run **fails** and says
  by how much — an undeclared 95/5 mix is exactly how "we only added a little
  external data" becomes false.
- Without `--rows` the mix grows to the largest size the declared ratio allows
  and `binding` says which source stopped it.
- Rows are interleaved by running deficit, so the ratio holds in **every prefix**,
  not just in the total. A concatenated file would otherwise show the model all
  of one source first.
- `MixPolicy` refuses a mix that is mostly imported data (`MAX_IMPORTED_SHARE = 1/2`)
  unless the ceiling is raised explicitly. Silent is the thing being prevented.

## Reading is re-verification

`read_mixed_dataset` checks the file against the manifest digest **before**
parsing (a whole-file edit is reported as an edit), then re-verifies every row by
kind and recomputes its `row_id`. Measured: 4,000 rows re-verified in 1.7s.

```
$ python3 -m ultron_core.training_mix --verify data/mix/train.jsonl
{"rows": 4000, "counts_by_kind": {...}, "validation_status": {...},
 "topics": {...}, "rows_with_steps": 2600, "imported_share": 0.3}
```

## A generator bug this work found

Feeding 1,400 generated rows into the mixer aborted mid-stream:
`generate_examples` refused its own row. `polynomial_definite_integral` handled
`lower == upper` by adding 1 to the upper bound, which produced `x=5` and
`x=5/3` — outside the `|numerator| ≤ 4` that the generator's independent
validator declares. So a quarter of all integral rows could never be generated
at scale; only short runs hid it.

Fixed by redrawing the upper bound from the same distribution, with a regression
test that runs 3,000 rows over every topic and asserts bounds stay in range:
**0 bad rows in 20,000**, and `generate_examples(seed=7, count=5000)` now
completes.

## What this does not do

- It does not train. No notebook cell uses the mix yet; that wiring is next.
- It does not prove the imported rows are good maths — only that their arithmetic
  recomputes. A wrong *reasoning* pattern with correct annotations still passes.
- It does not re-weight by topic, difficulty or law. The ratio is by source and
  nothing else.
