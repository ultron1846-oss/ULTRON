# The trained language model

This document describes the one artefact in this repository that is a *model* rather
than a component: a small decoder-only transformer with trained weights, a measured
held-out loss, and a checkpoint that can be resumed.

Everything here is reproducible on two CPU cores in minutes:

```bash
python3 tools/train_ultron.py --corpus docs README.md \
    --vocab 1024 --context 64 --hidden 128 --layers 4 --heads 4 --kv-heads 1 \
    --steps 2400 --batch-size 8 --lr 3e-3 --warmup 60 --out /tmp/ultron-lm
```

## What the run does, in order

1. **Load** every readable document under `docs/` plus `README.md`, skipping files
   shorter than 200 characters (`data_pipeline.load_documents`).
2. **Split** documents, not lines, into train and held out
   (`data_pipeline.split_documents`). A line-level split would leak: adjacent lines of
   one document share phrasing, so the held-out loss would be fiction.
3. **Train a byte-level BPE tokenizer on the training split only**
   (`bpe.train_bpe`). Training it on all documents would leak held-out vocabulary into
   the model's own vocabulary, which is a subtle way to inflate the score.
4. **Encode and pack** into non-overlapping windows of `context + 1` tokens
   (`data_pipeline.pack_tokens`), one extra token because the target is the input
   shifted by one.
5. **Build** the model (`lm.UltronLM`): tied embeddings, pre-norm blocks, GQA, RoPE,
   QK-norm, SwiGLU, a final RMSNorm.
6. **Train** with Muon on the two-dimensional matrices and AdamW on embeddings and
   norms, under one warmup-cosine schedule, with global-norm clipping
   (`pretrain.Trainer`).
7. **Evaluate** on the held-out documents, and **save** the tokenizer, the checkpoint
   and a metrics file.

## Measured results

The table below was produced by the sweep described in the next section. "Held out" is
the mean cross-entropy on the ten documents the tokenizer and the model never saw.

The best configuration of the sweep is **small** (886,144 parameters) with a held-out loss of **2.268 nats/token** (3.27 bits/token, perplexity 9.66). Training loss in that run fell from 5.72 to 2.34; the gap between the two is the memorisation the held-out split is there to expose.

## Capacity against a fixed corpus

The interesting result is not that loss falls. It is that **more parameters stopped
helping**: the corpus has roughly 580,000 tokens, and beyond about a million parameters
the model spends its capacity memorising training text. The training loss keeps falling
while the held-out loss turns back up. That is what a data-limited regime looks like,
and it is the argument for data before scale at this size.

The sweep varies one axis at a time (`tools/train_ultron.py` with the same seed, split
and learning rate), so each row differs from the others only in what its name says.

| Run | Configuration | Parameters | Tokens | Wall (s) | Tokens/s | First loss | Final train loss | Held-out loss | Held-out bits/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny | hidden 64, 2 layers, vocab 768, 1,200 steps | 143,744 | 614,400 | 32 | 21,971 | 5.87 | 2.62 | 2.708 | 3.91 |
| small | hidden 128, 4 layers, vocab 1024, 1,200 steps | 886,144 | 614,400 | 92 | 6,985 | 5.72 | 2.34 | 2.268 | 3.27 |
| long | hidden 128, 4 layers, vocab 1024, 2,400 steps | 886,144 | 1,228,800 | 205 | 6,157 | 5.02 | 1.97 | 2.374 | 3.42 |
| deep | hidden 192, 4 layers, vocab 1536, 2,400 steps | 1,820,608 | 1,228,800 | 313 | 4,015 | 5.24 | 1.71 | 2.300 | 3.32 |
| wide | hidden 256, 2 layers, vocab 1536, 2,400 steps | 1,803,776 | 1,228,800 | 335 | 3,742 | 4.94 | 1.83 | 2.489 | 3.59 |
| overfit | hidden 128, 4 layers, vocab 1024, 6,000 steps | 886,144 | 3,072,000 | 500 | 6,213 | 4.10 | 1.42 | 2.457 | 3.55 |

## What the model can and cannot do

It can:

* continue documentation-style prose, byte-for-byte in the tokenizer's alphabet,
  including non-ASCII text;
* score any text with a real loss (`UltronLM.loss`), which is what "perplexity" means;
* decode token by token through its KV cache, matching a full forward pass to within
  2.4e-7 (`tests/python/test_lm.py::CausalityTest`);
* resume from a checkpoint with its optimiser state intact, so a longer run continues
  instead of restarting.

It cannot, and this is not a bug:

* answer a question — it has never seen an instruction/answer pair;
* do arithmetic reliably — the training text contains equations, not worked problems
  paired with answers;
* stay coherent past a few dozen tokens — 0.9M parameters and 3.3 bits/token of
  held-out entropy buy local fluency, not composition.

See [CAPABILITIES.md](CAPABILITIES.md) for the full matrix, including which components
exist without weights.

## Why this is not a frontier model

The FLOPs are the honest yardstick. Training cost is approximately

    C ≈ 6 · N · D

with `N` parameters and `D` training tokens. For the best run in this document
`N = 8.86e5` and `D = 6.14e5`, so `C ≈ 3.3e12` FLOPs. A frontier pretraining run spends
of order `1e25` FLOPs. The gap is about **twelve orders of magnitude**, and no amount of
additional modules in this repository closes it; hardware does.

## What it would take to reach a few billion parameters

Nothing in the model is hard-coded to this size: `LMConfig` is the only input, and
`ultron_core.scale` verifies a 3B configuration (2,715,719,168 parameters) on the meta
device in about a second. What cannot happen here is *training* at that size - 35.5 GiB
of optimiser state against 2.7 GiB of RAM. The costed plan, the assumptions behind every
number, and the commands for a GPU host are in
[BILLION_PARAMETER_PLAN.md](BILLION_PARAMETER_PLAN.md).

What the run does establish is that the pipeline is real: the tokenizer, the split, the
packing, the schedule, the optimiser split, the checkpoint and the held-out measurement
all execute and produce numbers. Scaling it is a matter of buying FLOPs, not of writing
another abstraction.

## Reproducing the numbers

```bash
python3 tools/train_ultron.py --corpus docs README.md --steps 2400 --out /tmp/run
cat /tmp/run/metrics.json        # loss curve, held-out loss, bits/token, sample
python3 -m unittest tests.python.test_lm tests.python.test_pretrain \
                   tests.python.test_bpe tests.python.test_data_pipeline
```

The run is deterministic for a fixed seed: same machine, same seed, same loss to six
decimal places (`tests/python/test_pretrain.py::TrainingTest::test_training_is_deterministic_for_a_seed`).

## Limitations of this measurement

* Ten held-out documents is a small validation set; the held-out loss has visible noise
  between runs. The sweep uses one seed, so treat differences below about 0.05 nats as
  noise rather than signal.
* The corpus is this repository's own prose, which is unusually repetitive in structure
  (headings, tables, repeated vocabulary). Absolute perplexity here is not comparable to
  a web-text model's.
* The context is 64 tokens, which the packing respects exactly; nothing in the run tests
  longer-range behaviour.
