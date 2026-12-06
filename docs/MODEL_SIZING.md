# How big can Ultron be, and what changes with size

The model's size is a configuration, not a constant. This document states what actually
scales today, what was measured, and where the wall is.

## What scales

| Knob | Where | Default |
|---|---|---|
| width, layers | `--hidden`, `--layers` | 128, 4 |
| attention heads | `--heads` | derived: width ÷ 64, adjusted to divide the width |
| key/value heads | `--kv-heads` | derived: a quarter of the query heads |
| MLP width | `--intermediate-size` | derived: the 8/3 rule, rounded up to 64 |
| context, RoPE base | `--context`, `--rope-base` | 48, 10,000 |
| vocabulary | `--vocab` | 320 (arithmetic corpus) |

Heads used to be hard-coded at four with one KV head, which is right for a 128-wide model
and wrong for anything larger: a 768-wide model would have had 192-value heads. The count
is now derived from the width (`suggest_head_count`) and can be overridden.

`config/runtime.json` declares the shape that changes the parameter count, so a size lives
in a file rather than in a command line. Schema version 2 adds `intermediate_size` and
`rope_base` to it; a file from version 1 is refused rather than half-applied.

## Counting parameters without building the model

`estimate_parameters(config)` computes the count from the shape alone. Building a
2.7-billion-parameter model is not possible here, but its size must still be checkable.

It is **exact**, not approximate: compared against real builds at seven shapes from 886K to
267M parameters, the difference is zero in every case (the first draft was off by exactly
one `hidden_size` tensor — the final norm — which the test now pins down).

## Shipped presets

| Config | Parameters | Weights | Context |
|---|---:|---:|---:|
| `config/runtime.json` | 886,144 | 3 MiB | 64 |
| `config/pilot.json` | 24,126,976 | 92 MiB | 256 |
| `config/sixty-million.json` | 63,718,400 | 243 MiB | 512 |
| `config/flagship.json` | 2,673,067,840 | 10,197 MiB | 4,096 |

The flagship lands within 1% of the 2.7-billion target the project has always quoted, and
it is checked by a test that never allocates it.

## Measured throughput

Two points, both real runs on two CPU cores, both single-file PyTorch:

| Model | Parameters | Training tokens/s | Decode tokens/s | Source |
|---|---:|---:|---:|---|
| arithmetic SFT, 48-token context | 796,032 | 7,111 | 492 | `tools/size_ladder.py` |
| 5.7M rung, same corpus shape | 5,723,392 | 1,433 | 171 | `tools/size_ladder.py` |
| 27.7M rung, same corpus shape | 27,700,992 | 374 | 62 | `tools/size_ladder.py` |
| **`config/sixty-million.json`** | 63,718,400 | **218** | 37 | `tools/size_ladder.py --preset` |
| pilot geometry | 22,699,520 | 267 | — | 15 steps, loss 5.73 → 1.83, 7,680 tokens |

The 63.7M row used to be an extrapolation of about 95 tokens/s. It is now a measurement, and
the extrapolation was wrong by 2.3×: throughput falls *faster* than in proportion to
parameters once the matrices stop fitting in cache, so the earlier estimate was optimistic
about the largest model in the same proportion that it was pessimistic about the smallest.

For scale: the arithmetic corpus is about 3.8 million tokens per epoch. At 218 tokens/s one
epoch takes roughly 4.8 hours; at the preset's own 512-token context a training step costs
2.345 s, so 10,000 steps take 6.5 hours.

## Where the wall is

- **63.7M fits and trains here.** Weights are 243 MiB; AdamW keeps about three copies
  (weights, momentum, variance) plus activations, so roughly 1 GiB — inside the sandbox's
  2.7 GiB.
- **2.67B does not fit.** Weights alone are ~10 GiB and the training state about 30 GiB. That
  configuration is declarable and countable, and it is not trainable on this machine. No
  claim in this repository says otherwise.
- **Time, not memory, bites first, and it is now measured.** The 63.7M preset's training
  state — weights, gradients, both AdamW accumulators — is 0.95 GiB, comfortably inside
  2.7 GiB, while a single step costs 2.345 s. `size_ladder.ceiling` reports the two limits
  separately for that reason: at 2 GiB and one second a step, 63,718,400 parameters fit in
  memory and 27,700,992 fit in time, and the preset is the one that is infeasible.

## What was and was not done

**Done:** derived head geometry, MLP width and RoPE base; `estimate_parameters` validated
exactly against real builds; three shipped presets; schema version 2 validated by tests; a
22.7M-parameter model trained end to end with throughput measured.

**Measured since:** the 63.7M preset's step cost, throughput and memory, all on this machine
(Generation 19); and accuracy at an equal 4,000-step budget for the 796k and 5.7M rungs,
where 7.2× the parameters bought 1.2 points (0.116 → 0.128) for 4.7× the time per step.

**Not done:** the 63.7M preset has still never been trained; the flagship has never been
instantiated; no scaling law for *quality* has been measured — the equal-budget comparison
above is a snapshot of models that have not converged, so it bounds nothing. Whether a 63.7M
model is better at this arithmetic than the 796K one remains open, and now costs 6.5 hours to
ask rather than an unquantified "eleven hours per epoch".

## Reproducing

```bash
# counts (no allocation, includes the 2.7B flagship)
python3 -c "from ultron_core.config_schema import load_config; \
from ultron_core.lm import estimate_parameters; \
print(estimate_parameters(load_config('config/flagship.json').model.lm_config())['unique'])"

# a real multi-million-parameter run, with measured throughput
python3 tools/sft_demo.py --tasks single,triple --steps 15 --batch-size 8 \
    --hidden 512 --layers 8 --context 64 --held-out 20 --out /tmp/ultron-pilot
```
