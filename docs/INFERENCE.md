# ULTRON inference API

## Public API

The public entry points are exported from `ultron_core` and implemented in
`ultron_core.inference`:

- `load_inference_engine(checkpoint_path, tokenizer=None, device="cpu")`
  selects a checkpoint only when its SHA-256 sidecar verifies (or uses the
  existing verified backup), validates the checkpoint format and model
  configuration, checks tokenizer version/vocabulary compatibility, builds
  the matching `NeuroSparseModel`, and restores model weights with
  `restore_rng=False`.
- `ULTRONInferenceEngine.generate(prompt, max_new_tokens=64)` validates the
  prompt and token IDs, runs greedy decoding in `torch.inference_mode()`,
  validates output shape and finite logits, decodes the generated IDs, and
  returns a structured result with a finish reason and explicit execution
  flags.
- `load_compressed_inference_engine(artifact_path, parent_checkpoint_path,
  parent_checkpoint_id=...)` loads the verified parent checkpoint, replays
  the compressed artifact recipe on a copy, strictly loads the artifact
  state, and exposes that model through the same inference API.

## Runtime behavior and limits

Inference is model-only. No command-tool context, external AI API, remote
service, optimizer, or training controller is invoked. Checkpoint loading
does not restore global Python/Torch RNG state. The engine temporarily enters
evaluation mode and restores the model's previous training flag after each
request. ULTRON's episodic memory is reset before and after an independent
request. `close()` resets memory, marks the engine closed, and releases its
model reference; use a context manager to ensure cleanup.

Checkpoints and compressed deployment artifacts are distinct formats.
`load_checkpoint`/ `load_inference_engine` load the parent training checkpoint;
they do not directly load a compressed artifact. The compressed inference
entry point requires the parent checkpoint and the stable parent identifier
recorded by the artifact. A compressed artifact is never substituted for the
foundation training checkpoint.

## Validation boundary

Tests use small, deterministic initialized weights and temporary checkpoint
or artifact files. They exercise tokenizer/model compatibility, checkpoint
integrity and backup selection, autoregressive invocation, output formatting,
read-only parameters, artifact reconstruction, truncation/corruption rejection,
and serialized-size reporting. These are **software-pipeline tests**, not a
trained ULTRON evaluation. An initialized random model can generate tokens
successfully while providing no demonstrated mathematical competence. No
accuracy, reasoning, proof, generalization, speed, or deployment-memory claim
follows from these tests.


## Cooperative cancellation and request resource bounds (Phase 9 follow-up)


`generate(..., cancel_event=event)` accepts an event-like object exposing
`is_set()`. Cancellation is checked between autoregressive forward calls.
A pre-cancelled request returns `finish_reason="cancelled"`, an empty token
list, and `model_invoked=false`. If cancellation is requested while a model
forward is already running, that forward cannot be interrupted; the engine
finishes the current step and stops before the next forward. The normal
per-request cleanup still resets model memory and restores the prior
train/eval mode.

Inference rejects prompts longer than **16,384 characters** before tokenization.
Generation remains bounded by the existing 256-token request cap and the
checkpoint's `max_sequence_length`. The result includes these logical
limits and explicitly reports `physical_memory_enforced=false`.

These are input/context bounds, not an operating-system RSS cap or a GPU
VRAM reservation. PyTorch allocation and model-specific activation memory
remain device/runtime dependent. Do not describe this API as enforcing a
physical memory budget. A caller that needs hard process-memory isolation must
run inference inside an externally resource-limited process/container.

Cancellation and resource-bound tests use small initialized fixture models.
They establish API behavior only; no trained checkpoint was available for
trained-model inference, quality, target-device latency, or memory claims.

## Incremental decoding (key/value cache)

`generate()` used to re-run the whole prefix for every new token, so a coherent
completion cost `O(n²)` forward passes in sequence length. `NeuroSparseModel.forward`
now accepts `past_key_values` and `use_cache`:

- `past_key_values` is one `(key, value)` pair per block, each shaped
  `[batch, heads, past_sequence, head_dim]`. Only the new tokens are passed in
  `input_ids`, and position embeddings start after the cached prefix.
- `use_cache=True` adds `present_key_values` to the returned mapping. Nothing is
  added when the flag is off, so training paths and their key-set assertions are
  unchanged.
- `NeuroSparseBlock.forward` always returns five values now
  `(hidden, balance, error, steps, present_key_value)`; `present_key_value` is
  `None` unless the cache was requested.

The cache is only legitimate if it is the *same* model. `tests/python/test_kv_cache.py`
asserts, on a deterministic fixture model, that prefix, per-step and chunked
continuation logits equal the uncached full-forward logits to `1e-4` (measured
disagreement is ~3e-6, i.e. float32 reassociation), that the cache grows by the
number of new positions, and that the engine produces byte-identical token IDs
with and without the cache.

Deliberate limits, each enforced rather than documented-only:

- **Unpadded batches only.** Cached padding positions would be attended to by
  later steps, so `past_key_values` together with `attention_mask` raises.
- **No activation checkpointing with a cache.** Checkpointing recomputes blocks
  and cannot hand back per-layer keys; requesting both in training raises.
- **Sequence length is still capped** by the checkpoint's `max_sequence_length`
  across cached + new positions.

Fixture measurement (single CPU, `torch.set_num_threads(2)`, h=128, 2 layers,
8 experts, 4 heads, best of 3 runs of 16 decode steps): 96-token prefix
**0.0404 s cached vs 0.1284 s uncached (3.2x)**, 384-token prefix
**0.0455 s vs 0.2289 s (5.0x)**. The gain grows with prefix length because the
uncached path re-reads the prefix each step. These are single-machine fixture
numbers, not a trained-model, accelerator, or product latency claim.

`generate()` reports `decoding.cached`, `decoding.prefill_tokens` and
`decoding.mean_token_entropy`, so a caller can see which path ran and how
uncertain the model was. A model whose `forward` does not accept the cache
arguments is decoded by recomputation, and `decoding.cached` says `false`.

## Sampling policy

`generate(..., sampling=SamplingParams(...))` replaces fixed greedy decoding with
an explicit, replayable policy (`ultron_core.sampling`):

| field | meaning |
| --- | --- |
| `temperature` | `0.0` (default) is greedy; higher is flatter |
| `top_k` | keep the `k` best logits; `0` disables |
| `top_p` | nucleus: shortest descending prefix reaching `p`; `1.0` disables |
| `seed` | seeds a private `torch.Generator`, so a run replays exactly |

Filters are applied after temperature, in the order top-k then top-p, and can
never empty the distribution: the best token always survives. Greedy ignores the
filters entirely rather than pretending to truncate. `Sampler.describe()` reports
`mode` and `reproducible`, and the result carries `sampling.policy` plus the draw
count.

Tests assert the properties that matter: greedy is the argmax and deterministic;
`top_k=1` is greedy; a seed replays and different seeds diverge; 4,000 seeded
draws match the declared probabilities; truncated support is exact; entropy of a
point mass is 0 and of a uniform distribution is `log V`.

## Self-consistency instead of one guess

`ultron_core.self_consistency.self_consistency(engine, prompt, samples=5, sampling=...)`
draws several independent completions and votes on the extracted answer. It is the
one inference-time trick that raises accuracy without any new weights: when the
model agrees with itself under sampling, that agreement is evidence; when it does
not, the honest output is no answer.

Rules, all enforced:

- a **greedy** policy is refused for more than one sample, because identical draws
  would produce agreement of exactly `1.0` by construction;
- each sample gets its own seed (`seed + index`), so a whole run is reproducible;
- completions flagged by `decoding.find_loop`/`find_line_loop` are excluded from
  the vote and counted in `excluded_looped`;
- answers are compared after exact-fraction normalisation (`1,200` = `1200.0`);
- a **tie is never broken**: the result is `decided: false` with `answer: null`;
- `coverage` reports how many samples produced an answer at all, so abstentions
  cannot pass for consensus;
- every sample is returned, including excluded ones;
- `verified` stays `false` with `verification: "none: agreement is
  self-consistency, not an external check"`. Agreement is not correctness, and
  nothing here recomputes the arithmetic.

What this does **not** claim: no trained checkpoint exists, so no accuracy number
is attached to this layer. The tests use a stub engine and assert the voting
behaviour, not mathematical skill.
