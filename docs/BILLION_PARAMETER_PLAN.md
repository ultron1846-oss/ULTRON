# A few billion parameters: what it costs, and why this machine cannot pay

The trained model in this repository is ~900,000 parameters. The obvious next question
is what a *billion-scale* model would require. This document answers it with arithmetic
produced by `tools/scale_report.py` and `ultron_core/scale.py`, both of which are
tested, and then states plainly which part of the plan is blocked and why.

## The honest headline

A multi-billion-parameter model **cannot be trained in this container**. Not "would be
slow": cannot.

| Constraint | This machine | 3B model needs |
|---|---:|---:|
| RAM available | **2.7 GiB**, no swap | **35.5 GiB** of optimiser state at bf16 (40.7 GiB at fp32), plus activations |
| Accelerators | none (`torch.cuda.is_available()` is `False`) | roughly 713 H100-hours at 400 TFLOP/s effective |
| Disk free | 12 GiB | 5.4 GiB weights + 54B tokens of text (~120 GB) |
| Cores | 2 | thousands, for a run measured in weeks |

The ratio for the 3B preset is about **15×** more memory than the machine has, before a
single activation tensor. Any claim to have produced such weights here would be a lie,
so what follows is the opposite: the exact cost, the code path that is ready, and the
commands that would run it on hardware that exists.

## The cost table

Produced by `python3 tools/scale_report.py --presets 1b 3b 7b`. Parameter counts are
verified two ways for every row: an analytic derivation from the configuration and a
meta-device build that asks torch for its own count, which the tests require to agree
exactly.

| Preset | Parameters | Chinchilla tokens | Training FLOPs | bf16 state | fp32 state | Accelerator-hours @ 400 TFLOP/s | CPU-years here |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1b | 1,128,898,560 | 22,577,971,200 | 1.87e+20 | 14.8 GiB | 17.0 GiB | 130 | 148 |
| 3b | 2,715,719,168 | 54,314,383,360 | 1.03e+21 | 35.5 GiB | 40.7 GiB | 713 | 857 |
| 7b | 5,776,879,616 | 115,537,592,320 | 4.47e+21 | 75.5 GiB | 86.5 GiB | 3,104 | 3,877 |

Read the two right-hand columns together. 713 accelerator-hours is roughly a month on
one H100 or **a day and a half on twenty**. The same run on this container's CPU is
**857 years**, extrapolated from the measured 6,157 tokens/s at 886,144 parameters.
The gap is not a software problem.

### What each column means

* **Parameters** - exact, from `ultron_core.scale.parameter_breakdown`, with tied
  embeddings counted once and GQA's smaller K/V projections accounted for.
* **Chinchilla tokens** - `20 × parameters`, the compute-optimal rule of thumb. A real
  run is usually trained well past it.
* **Training FLOPs** - `6·N·D` plus the attention term, which
  `training_flops(..., include_attention=False)` can remove for comparison.
* **bf16 state** - weights 2 B + gradients 2 B + fp32 master 2 B + two moments 8 B per
  parameter, plus an explicitly modelled activation allowance with checkpointing on.
* **fp32 state** - the familiar 16 bytes per parameter, because the weights *are* the
  master copy in that layout.
* **Accelerator-hours** - at 400 TFLOP/s effective per device. That is an assumption
  (an H100's bf16 peak is ~990 TFLOP/s and a tuned run sustains roughly 40% of it);
  change `ACCELERATOR_TFLOPS` and the column changes with it.
* **CPU-years here** - extrapolated by assuming token cost scales with parameters. It
  is the least certain number in the table and the most decisive.

## What already works at any size

The model is configuration-driven, so the *same* code expresses 900K and 3B parameters:

```python
from ultron_core.scale import preset, parameter_breakdown, training_footprint
config = preset("3b")                                  # 2,715,719,168 parameters
print(parameter_breakdown(config)["total"])
print(training_footprint(config, 1, config.context).gib())
```

`build_meta_model(preset("3b"))` instantiates the full architecture on torch's `meta`
device in about a second, allocating shapes but no storage, so the architecture is
verified at 3B on a laptop while the weights remain imaginary. That is the boundary this
repository is honest about: **the architecture scales, the training does not**.

## What a real 3B run would need, in order

1. **Data.** 54.3B tokens is about 120 GB of text at this tokenizer's 2.27 chars/token.
   The repository's documentation is 0.58M tokens, i.e. **0.001%** of it. A real run
   needs a curated web/code/maths mixture, deduplicated, with a document-level split.
2. **Hardware.** 20 accelerators for ~1.5 days, or a smaller device for proportionally
   longer. Memory per device must hold the sharded state: 35.5 GiB total means 4 GPUs at
   80 GB can hold the optimiser state with room for activations only after sharding or
   ZeRO-style partitioning, which this codebase does not implement.
3. **Sharding.** Not present. `pretrain.Trainer` is single-process. Data-parallel training
   needs gradient all-reduce; tensor/pipeline parallelism needs different module wiring.
4. **Precision.** bf16 autocast plus an fp32 master copy is what the footprint assumes;
   the training loop currently runs fp32 on CPU. This is a small change on GPU and an
   untested one.
5. **Evaluation.** Held-out loss, bits/token and a sample, exactly as
   `tools/train_ultron.py` already reports - plus, at that size, task accuracy against
   the verifiers.

Steps 1, 3 and 4 are real engineering. None of them is a mystery, and none can happen
without step 2.

## Why not simply "make the numbers bigger"

A configuration that cannot be trained is a specification, not a model. Filling the
repository with 3B-scale constants and calling it done would produce exactly the failure
this project is meant to avoid: numbers that look like capability and are not. The rule
applied here is the one from `CAPABILITIES.md` - a row says **trained** only when a
checkpoint exists whose loss curve is committed.

## If you have the hardware

The same training loop runs unchanged on a GPU host:

```bash
# 1. Verify the configuration is internally consistent (seconds, no allocation)
python3 tools/scale_report.py --presets 3b --json

# 2. Prepare data: one document per file, document-level split is automatic
python3 - <<'PY'
from ultron_core.bpe import train_bpe
from pathlib import Path
text = Path("corpus.txt").read_text()
train_bpe(text, vocab_size=32_000, specials=["<|endoftext|>"]).save("tokenizer.json")
PY

# 3. Train (needs a GPU build of torch; expect days, not minutes)
python3 tools/train_ultron.py --corpus corpus_dir \
    --vocab 32000 --context 2048 --hidden 3072 --layers 26 --heads 24 --kv-heads 8 \
    --steps 200000 --batch-size 32 --lr 1.5e-4 --warmup 2000 --out /checkpoints/3b
```

The loop checkpoints weights, both optimiser states, the step and both configs, so a
preempted run resumes where it stopped
(`Trainer.load` + `run`, covered by `tests/python/test_pretrain.py::CheckpointTest`).

## Summary

| Claim | Status |
|---|---|
| The architecture supports a few billion parameters | **Yes**, verified by a meta-device build and two independent parameter counts |
| The cost of training it is known | **Yes**, tabulated above, with assumptions stated |
| A few-billion-parameter model has been trained | **No** - 2.7 GiB of RAM against 35.5 GiB of optimiser state |
| A ~900K-parameter model has been trained here | **Yes**, see [language_model.md](language_model.md) |
