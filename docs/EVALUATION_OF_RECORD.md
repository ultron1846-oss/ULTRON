# Evaluation of record

How ULTRON turns a saved checkpoint into a claim someone can check.

**Status: the harness exists; no trained checkpoint has been evaluated yet.** Until a run produces
a number below, the project has no measurable model quality — loss curves are not evidence.

## What counts as the score

| Element | Rule |
|---|---|
| Task | Greedy generation from the prompt only. No tools, no oracle, no answer lookup. |
| Metric | **Exact-match accuracy** on the final answer, scored by `evaluate_predictions`. |
| Uncertainty | 95% **Wilson** interval, always reported beside the point estimate. |
| Set | Prompts generated with an **evaluation seed that differs from the training data seed**. |
| Provenance | Checkpoint path, checkpoint step, seeds, sample counts, and token budget are recorded. |

A number without its interval and sample count is not a result. "It learned" is not a result.

## Running it

```bash
# a real checkpoint
python3 tools/evaluate_checkpoint.py checkpoints/latest.pt --samples 50 --suite arithmetic

# every allowlisted topic, JSON for the record
python3 tools/evaluate_checkpoint.py checkpoints/latest.pt --suite all --samples 50 \
    --json-out eval-$(date -u +%Y%m%dT%H%M%SZ).json

# wiring check with no checkpoint (randomly initialised model)
python3 tools/evaluate_checkpoint.py --dry-run --samples 5
```

## The guard that makes the score meaningful

An evaluation on prompts the model trained on reports fiction. The tool refuses to run when the
evaluation seed equals either the notebook's data seed (`DATA_SEED`, default 7) or the seed recorded
in the checkpoint's training settings. Both seeds are printed in every report so a reader can verify
disjointness rather than trust it.

## Reading the output

```
DRY RUN - random initialisation, this is a wiring check, not a measurement
seeds: eval=1013 training-data=7 disjoint=True
overall exact-match: 0/3 = 0.0% (95% CI 0.0%-56.1%)
  arithmetic                         0/  3 =  0.0%  (95% CI  0.0%-56.1%)
no training was performed; this only measured an existing model
```

- **0/3** is not the same as "broken" and not the same as "0%" as a fact — the interval says 0-56%,
  which is what three samples can support.
- A **dry run** evaluates random weights. It proves the pipeline runs; it says nothing about quality.
- `valid_answer_rate` distinguishes "answered wrongly" from "produced nothing parseable". A model
  that never emits a parseable answer needs decoding or tokenisation work, not more training.

## What this document does not claim

- That any training run exists. No checkpoint is committed to this repository (verified: zero
  `*.pt`/`*.pth`/`*.safetensors`/`*.onnx` files tracked).
- That the allowlist of eight topics is sufficient. Accuracy on eight topics is a floor for what
  the architecture can do, not a ceiling for the product.
- That an interval from 50 samples settles anything. It bounds the claim; it does not make it large.

## Recording a result

When a real session is evaluated, append one row and keep the JSON artifact:

| date | checkpoint step | topics | samples | exact-match | 95% CI | notes |
|---|---|---|---|---|---|---|
| — | — | — | — | **not measured** | — | no checkpoint evaluated yet |

The auditor of this row should be able to reproduce it with the command above and the recorded seed.
