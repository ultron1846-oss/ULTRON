# What Ultron is able to do

This file is the honest answer to one question, kept current as the repository grows.
It separates three things that are easy to blur together:

1. **Trained** — there are weights, produced by a run whose loss curve is in this
   repository, and a measured held-out number.
2. **Implemented** — the mechanism exists and is covered by tests, but no weights
   carry it. It is a component, not a behaviour.
3. **Absent** — nothing exists yet, whatever the roadmap says.

Last audited at the commit that added the language model itself
(`ultron_core/lm.py`, `ultron_core/pretrain.py`, `tools/train_ultron.py`).
Numbers quoted here come from `docs/language_model.md` and the module docstrings they
point at; they are measured on the CPU in this container, not estimated.

## The short answer

Ultron today is a **verified component library plus one small language model that has
actually been trained**. The best model of the sweep is 886,144 parameters, trained for
92 seconds on the repository's own documentation, and it reaches a held-out loss of
2.268 nats/token (3.27 bits/token, perplexity 9.66) on ten documents it never saw. It
cannot solve problems, hold a conversation, or do arithmetic. The 80,000-line library
around it is what a real training run *would* need; the run itself is now small enough
to finish on two CPU cores.

A sample of what it produces, verbatim, is unglamorous and worth quoting:

> " the directly to the signed is true from the last as a checker of most constants.
> - A subtraction and the "

That is local syntax with no meaning behind it. It is what 0.9M parameters trained on
0.6M tokens of repository prose can do, and claiming more would be dishonest.

| Question | Answer today | Evidence |
|---|---|---|
| Does Ultron have weights? | Yes, up to 1.82M parameters; the best held-out run is 886K | `docs/language_model.md`, `tools/train_ultron.py` |
| Can it be trained end to end from a corpus? | Yes: tokenizer → split → packing → training → checkpoint | 85 tests across four new test files |
| Does it generalise to held-out documents? | Yes, measured against a disjoint split | held-out loss in `docs/language_model.md` |
| Can it solve maths or science problems? | **No.** Nothing in the training run teaches it to | scoring section below |
| Can it hold a conversation? | **No.** There is no instruction-tuning stage and no chat format | absent |
| Is it as capable as a frontier model? | **No**, and the gap is quantified below | this file |
| Can it be scaled to a few billion parameters? | The architecture yes, verified on the meta device; the training no, see below | `ultron_core/scale.py`, `docs/BILLION_PARAMETER_PLAN.md` |

## Pillar 1 — compute, data, talent

| Requirement | Status | What exists | What is missing |
|---|---|---|---|
| Accelerators | Absent (by environment) | `torch.cuda.is_available()` is `False`; every measurement in this file is CPU, 2 vCPU, 1 thread per matmul | GPU kernels, multi-node launch, NCCL |
| Enough tokens | Scaled down | 0.58M tokens of repository documentation, split document-wise | The 10T-token corpora frontier runs use; a deduplicated web crawl |
| Training throughput | Scaled down | 3,700-22,000 tokens/s depending on size; every run writes its own tokens/s | Megatron-class parallelism, activation recomputation at scale |
| Model size as a configurable axis | Implemented | `ultron_core/scale.py`: 1B/3B/7B presets, parameter counts verified two ways | weights at that size: 35.5 GiB of state against 2.7 GiB of RAM |
| Team / iteration | Not applicable | One agent, one branch, one PR per batch | Everything a research organisation provides |

The compute claim is deliberately unglamorous: on this hardware a frontier run is
impossible, so the deliverable is a *correct* pipeline whose numbers are real. The
FLOPs accounting that makes the gap concrete is in the scaling section of
`docs/language_model.md`.

## Pillar 2 — architecture and pretraining recipe

| Ingredient | Status | Where | Measured |
|---|---|---|---|
| Decoder-only transformer | **Trained** | `ultron_core/transformer_block.py`, `ultron_core/lm.py` | pre-norm blocks, RMSNorm, SwiGLU, no biases |
| Grouped-query attention | **Trained** | `ultron_core/attention.py` | 1 KV head for 6 query heads in the run |
| Rotary positions | **Trained** | `ultron_core/attention.py` | base 10,000; chunked-prefill cache equivalence 2.4e-7 |
| QK-norm | **Trained** | `ultron_core/attention.py` | per-head RMSNorm before rotation |
| Byte-level BPE tokenizer | **Trained** | `ultron_core/bpe.py` | 1,536 tokens, 2.27 chars/token, lossless on emoji and invalid UTF-8 |
| Document-level split (no leakage) | **Trained** | `ultron_core/data_pipeline.py` | 89 train / 10 held-out documents, disjoint |
| Packed fixed-length windows | **Trained** | `ultron_core/data_pipeline.py` | `[windows, context+1]`, targets shifted by one |
| Tied input/output embeddings | **Trained** | `ultron_core/lm.py` | head costs zero extra parameters |
| Muon on matrices, AdamW on the rest | **Trained** | `ultron_core/muon.py`, `ultron_core/pretrain.py` | 28 matrices on Muon, 10 tensors on AdamW |
| Warmup-cosine schedule | **Trained** | `ultron_core/training_stability.py` | one schedule drives both optimisers |
| Gradient clipping | **Trained** | `ultron_core/training_stability.py` | clip count recorded; a 1e-4 limit clips every step in tests |
| Loss-spike guard | Implemented | `ultron_core/training_stability.py` | skipped steps do not move weights (test) |
| Resumable checkpoints | **Trained** | `ultron_core/pretrain.py` | weights, both optimiser states, step, both configs |
| Mixture of experts | Implemented | `ultron_core/mlp_moe.py`, `routing.py` | sparse output ≡ dense within 2.98e-8; load CV 0.461 → 0.043 |
| Long context via windowed attention | Implemented | `ultron_core/long_context.py` | 128k context cache 32× smaller at 4k window |
| Paged KV cache | Implemented | `ultron_core/paged_kv_cache.py` | fragmentation waste 0.229 vs 0.928 |
| Latent / compressed attention | Implemented | `ultron_core/latent_attention.py` | — |
| Grade-12 transfer from arithmetic checkpoint | **Measured, null** | `ultron_core/grade12_math.py` (`context_report`, `transfer_summary`) + `tools/grade12_bench.py --checkpoint`: **0.120** narrow (`lr=3e-3`), **0.095** narrow (`lr=3e-4`), **0.140** full (`400/12k`) against Gen 23's **0.145** from scratch (9-topic computed mean 0.028–0.044). `3e-3` wipes 97.2% of addition (`11/426`); `3e-4` preserves 45.9% (`179/426`) and still fails; arithmetic BPE inflates prompts 19.8 → 25.5 tokens (+28.5%) |
| Worked-line supervision | **Measured, null** | `working_for` + `--scratchpad`: same corpus, model and 6,000 steps score **0.148** with the procedure written out against **0.140** answer-only. Gen 22's intermediate-step win was composition; grade 12 is ten procedures competing for one small set of weights |
| Ladder rungs as experiment shapes | **Implemented** | `--rung 796k|5.7M|27.7M` resolves Gen 19's shapes so capacity trials are comparable; the 5.7M shape was measured at ~0.5 s/step at batch 8 here — an hour for a 6,000-step trial |
| Grade-12 corpus, two-route verified | **Implemented** | `ultron_core/grade12_math.py`: ten procedural topics — Vieta, logs, derivatives, arithmetic and geometric series, `C(n,2)`, determinant, dot product, complex modulus, slope — every answer recomputed independently in the tests, every held-out item unseen. `capacity()` discovers a topic's finite table rather than assuming one |
| Grade-12 held-out grading | **Measured, boundary** | `tools/grade12_bench.py`: 2,900 items, 12,000 steps, training loss 0.004, held-out mean **0.145**. The single topic it generalises (0.950) is the one whose answer is a coefficient copied from the prompt; five computed topics sit at 0.000, and 4x the corpus moved the mean by 0.02 |
| Composition of recalled facts | **Measured, positive** | `--answer-style scratch`: on pairs never trained on, `which is bigger, rung 27.7m or rung 5.7m?` writes `27700992 5723392` then answers `27700992` — **11/14 = 0.786**, against 4/15 when the same comparison must happen in one forward pass, and against 0.286 when the answer is an entity name. No retrieval layer: the values come out of the weights |
| Comparison is learnable at 796k | **Measured** | Held-out digit pairs after 800 steps: **0.855**; the same comparisons over its own 7–10 digit counts with the numbers in the prompt: **0.727**. Generation 21's "capacity is the boundary" was an answer-shape defect |
| Composition, tested rather than assumed | **Measured, null** | `comparison_facts` computes *which is bigger* / *is A faster than B* from the entities' numbers, and `split_comparisons` holds out **pairs**, never entities, so a held-out pair joins two taught numbers. Unseen pairs score 0.286 on the full table, 0.625 on four rungs (5/8, chased down to 5/14 on the saved model) and exactly **0.500** with the attribute families removed — chance |
| Paraphrase invariance, doubled and still failing | **Measured, null** | Six wordings a family with two held out: taught wordings **1.000**, held-out wordings **0.286–0.357**, against 0.333 in Gen 20 with half the wordings. `tools/fact_tuning.py --arm replay --steps 3000` |
| Table size is not the binding constraint | **Measured** | `--entities` and `--families` shrink the task: 24 entities (0.286 unseen pairs), 4 rungs (0.625 of 8, 0.357 of 14), relations only (0.500). Three scopes, one result — the boundary is capacity, and Gen 19 prices the next rung at 0.134 s/step |
| Ultron's own measurements, in its parameters | **Measured, mostly a null** | `ultron_core/self_facts.py` + `tools/fact_tuning.py`: 46 facts (preset parameter counts and contexts derived through `estimate_parameters`, plus the ladder's measured costs with their revision and machine). After 1,500 steps at 3e-4 the model answers taught wordings **1.000** against 0.000 before training, **0.333** on held-out wordings and **0.000** on a fact it was never told |
| Self-knowledge stated and interrogated | **Implemented** | `tools/fact_tuning.py --save` writes the tuned checkpoint and `--ask` queries it: `parameters of sixty-million?` returns `63718400`, while `step seconds for rung 27.7m?` returns that rung's parameter count — a stored number per name, not a stored fact |
| Replay-priced fine-tuning of a second subject | **Measured** | Teaching 24 facts costs arithmetic 0.915 → 0.362 with no replay, 0.455 at 25% replay and 0.479 at 50%, with recall identical at every fraction; a 796k model has no spare capacity for a second subject, unlike Gen 9's arithmetic-on-arithmetic case |
| Size ladder, priced | **Measured** | `ultron_core/size_ladder.py` + `tools/size_ladder.py`: one command builds and prices four rungs — 796k, 5.7M, 27.7M and the 63.7M preset — at 0.027 / 0.134 / 0.514 / 2.345 s a training step, and the preset fits in 0.95 GiB of state, so **time binds, not memory** |
| The scaling question, answered as a null | **Measured, null** | At an equal 4,000-step budget 5.7M reaches 0.128 against 796k's 0.116 for 4.7x the time per step (and a worse final loss); at 500 steps every rung is at chance, so the ladder is unreadable below ~2k steps — `tools/size_ladder.py --train 796k,5.7M --steps 4000` |
| Machine ceiling, reported as a limit rather than a claim | **Measured** | `ceiling(rows, seconds, bytes)` names the binding limit separately from the affordable one: 63,718,400 parameters fit in 2 GiB, 27,700,992 fit in a second a step, and any rung past either is listed as unaffordable instead of dropped |
| Speculative decoding | Implemented | `ultron_core/speculative.py` | 3.36 tokens/step at acceptance 2.40 |
| Quantization for serving | Implemented | `ultron_core/quantization.py` | int4 per-group-128 at 4.25 bits, error 0.12 |
| Continued pretraining at longer context | Absent | — | the run uses a single 64-token context |
| Low-precision (FP8/BF16) training | Absent | `ultron_core/precision.py` only describes policy | no FP8 matmul exists on CPU |
| Multi-token prediction heads | Absent | — | — |
| Data mixture / curriculum at scale | Absent | `ultron_core/curriculum.py` covers the maths checker track only | no code/web/multilingual mixture |

## Pillar 3 — post-training

| Stage | Status | Note |
|---|---|---|
| Model size is a configuration | **Measured** | `docs/MODEL_SIZING.md`: estimator exact at 7 shapes (886K-267M); presets 24M / 63.7M / 2.673B; 22.7M trained at 267 tok/s |
| Supervised fine-tuning on instructions | **Measured** | `ultron_core/sft.py` + `tools/sft_demo.py`: answer-only loss; single-digit addition 0.000 → 0.840 on held-out questions |
| Two-digit addition | **Measured** | `docs/ARITHMETIC_CAPABILITY.md`: 0.000 → 0.880 on 200 unseen sums; 4,000 steps reached 0.455 |
| Three-term addition | **Measured** | `docs/ARITHMETIC_CAPABILITY.md`: 0.010 → 0.990 on 100 unseen questions, 3,000 steps |
| Test-gated code repair | Implemented, gate **measured** | `ultron_core/code_repair.py` + `tools/repair_gate_eval.py`: 6/6 honest patches accepted, 0/6 for test pruning, special-casing and collateral breakage; with the held-out suite withheld the special-case cheat is accepted 6/6 |
| Structured failure summaries | Implemented, **measured** | `tools/summary_eval.py`: 4,888 → 436 characters (11.2×) with 6/6 decisive fields kept; a 2,000-element assertion reduces to 110 characters inside a hard 800-character budget |
| Repair loop over refuted answers | Implemented, **null** | `docs/GENERATIONS.md` Gen 3: 404 vs 403 answered at equal budget; escalation helps weak tasks, hurts strong ones |
| Engine as a solver | **Measured** | `expected_answer()` exact to the fraction; routing answers 426/426 with zero model calls |
| Verifier-gated answering (precision at coverage) | **Measured** | `docs/GENERATIONS.md`: precision 1.000 at 0.800–0.983 coverage on 426 withheld questions |
| Agent iteration speed | **Measured** | `tools/test_select.py` + `ultron_core/agent_index.py`: reverse-import-graph test selection runs 8 modules in 6.8 s where the suite takes 180 s (26×) for a change to `ultron_core/sft.py`, and caught both planted bugs it was given; non-Python and unindexed changes fall back to the full suite with the reason. `tools/repo_map.py` renders the repository in 962 tokens; see `docs/AGENT_SPEED.md` |
| Benchmark registry | **Enforced** | `benchmarks/registry.json` + `tools/benchmarks.py`: twelve numbers with their commands, revisions and checkpoints; `verify` runs in `tools/preflight.py`; `reproduce` re-runs one and compares |
| Decode throughput | **Measured** | `tools/decode_bench.py`: 378 tokens/s for one sequence one at a time, 8,660 for 256 batched rows; 7.5x throughput for 32x the work; `sample_batch` 5.2x faster after its unbounded-decode defect was fixed |
| Robustness to rewording | **Measured, and it reframes the rest** | `tools/prompt_robustness_eval.py`: the same 426 withheld questions fall from 0.915 with the training template to 0.026 in words, 0.033 as a bare expression and 0.000 behind one polite sentence. Every other accuracy in this file is a property of that prompt |
| Confidence calibration | **Measured, with a null** | `tools/calibration_eval.py`: AUROC 0.959 on 426 withheld questions at 0.915 accuracy; ECE 0.058, almost all of it the top bin; no scale can be fitted on the training split (400/400 correct), and fitted on a disjoint half it transfers, ECE 0.064 → 0.048 |
| Self-consistency without a verifier | **Measured, negative** | `tools/consistency_eval.py`: agreement among five samples reaches 0.991 precision only at 0.779 coverage and still misses three questions; on the sixteen questions the exact checker cannot verify, consensus answers all sixteen and gets none right, so precision falls 1.000 → 0.962 as coverage rises 0.962 → 1.000 |
| Abstention frontier at fixed precision | **Measured** | `tools/abstention_eval.py`: coverage 0.915 → 0.967 at precision 1.000 as the budget goes 1 → 20, for 1.00 → 1.83 mean calls; the frontier's knee is at 10 |
| Batched greedy in the guard loop | **Measured** | `answer_with_guarantee(..., draft=...)`: the 426-question run takes 0.84 s against 3.54 s (4.2x) at precision 1.000, coverage differing by one question from floating-point rounding |
| Replay against catastrophic forgetting | **Measured** | `tools/replay_eval.py`: after 2,000 steps on a new task, the earlier task drops 0.990 → 0.010 without replay and 0.990 → 0.970 with 25% replay; new-task accuracy 0.865 against 0.835 |
| Speculative decoding | Implemented, **null on speed** | `LM.generate_speculative` + `ultron_core/drafters.py`: 426/426 answers identical to greedy, 2.39 accepted tokens a round at k=4 (break-even for a drafter costing 0.47× the target is 2.9), 0.32× with a 2-layer draft and 0.66× with prompt lookup at 0.2% acceptance |
| Sampling policy at fixed budget | **Measured** | `tools/sampling_sweep.py`: temperature 0.3 with top_k 40 scores **0.934** on the first sample against greedy's 0.915, and any-of-5 peaks at 0.965; greedy is not the best single-sample policy on this model |
| Quantized KV cache | **Measured** | `ultron_core/kv_quant.py` + `tools/kv_memory_bench.py`: int8 values with half-precision scales take the cache from 49,152 to **13,056 bytes** a sequence (**3.76x**) with **423/426** answers identical; float32 scales would have been 2.0x at head_dim 4, which is why the scale type is measured, not assumed |
| Shared-prefix KV caching | Implemented, **null on speed** | `UltronLM.prefill` + `generate(..., prefix_caches=...)`: 426/426 answers byte-identical to the uncached path, and 0.98–1.06× end-to-end on a 48-token context, because chunked prefill costs 0.29 ms/token against 0.13 ms fresh. `tools/prefix_cache_bench.py` |
| Batched sampling for test-time compute | **Measured** | `UltronLM.sample_batch`: the 426-question best-of-5 and oracle measurement runs in 8.95 s against 28.75 s (3.2x) at the same accuracy; `include_greedy` puts the control in row 0 of the same batch, 6.74 s → 4.32 s bit-identically; in the verifier-gated loop with early exit it is slower (4.33 s against 3.77 s) and is off by default |
| Carry-chain scratchpad | Implemented, **null on transfer** | `tools/carry_eval.py`: 1.000 in distribution with 200/200 correct workings, 0.000 on non-carrying pairs and 0.000 on three-digit operands; the model invents a carry the transcript shape demands (`2+6=9 c1` for `82 + 16`) |
| Batched greedy evaluation | **Measured** | `UltronLM.generate_batch` + `evaluate_answers`: 200 withheld questions in 0.19 s against 1.24 s one at a time (6.6x), byte-identical outputs; 17.9x on a 60-prompt micro-benchmark |
| Sample efficiency of process labels | **Measured** | `tools/sample_efficiency.py`: scratchpad reaches 0.990 from 980 questions in 163 s; direct needs all 9,800 questions and 1,565 s to reach 1.000 — a 10x saving in questions and wall clock, comparable per supervised token |
| Intermediate steps (scratchpad) | **Measured** | `docs/INTERMEDIATE_STEPS.md`: working reproduced 200/200 in distribution, 0.000 out of distribution — a format, not an algorithm |
| Two-step expressions `(a+b)*(c+d)` | **Measured** | direct 0.985, scratchpad 1.000 on 200 held out; both 0.000 on unseen two-digit operands |
| One model across four arithmetic shapes | **Measured** | single 0.783, no-carry 0.938, triple 0.983, double 0.921 on 426 withheld questions, trained together |
| Preference optimisation (DPO/PPO) | Absent | No preference dataset, no reward model |
| RL with verifiable rewards | Implemented, **null** | `ultron_core/rlvr.py` + `tools/rlvr_eval.py`: 2,000 steps take the four-shape checkpoint from 390/426 to 348/426; at 300 steps it holds 390/426; single-digit 47/60 → 52/60 against a matched SFT control's 51/60. 1,231 of 2,000 batches were flat, so the loop mostly had nothing to learn from |
| Adversarial self-correction protocol (4 phases) | Implemented | `ultron_core/reasoning_protocol.py`, validated; not measured (needs a model that follows prose) |
| Test-time compute: best-of-N with verifier | **Measured** | `docs/TEST_TIME_COMPUTE.md`: 0.033 → 0.100 on three-term sums, equalling the oracle ceiling |
| Generator–critic–refiner | Implemented | `ultron_core/test_time.py::critic_refine`, unit-tested with scripted critics |
| Ensemble across solvers | Implemented | `ultron_core/test_time.py::ensemble`, callable registry; no provider SDK exists here |
| Chain-of-thought distillation | Absent | — |
| Tool use / retrieval during generation | Absent from the model | The deterministic maths engine is separate code, not a model capability |

This is the largest honest gap. The trained model predicts documentation text; it has
never seen an instruction/answer pair, so asking it a question is out of distribution by
construction.

## Pillar 4 — serving

| Requirement | Status | Where | Measured |
|---|---|---|---|
| KV cache with incremental decode | **Trained** (used) | `ultron_core/attention.py` | token-by-token decode matches a full pass to 2.4e-7 |
| Batched greedy/sampled generation | **Trained** (used) | `ultron_core/lm.py` | greedy is deterministic; sampling reproducible per generator seed |
| Real-model continuous batching + prefix cache | **Measured** | `ultron_core/serving_engine.py` + `tools/serving_bench.py` | 426/426 byte-identical fp32; **3.90×** slot utilisation, **1.30×** p50 latency, **2.02×** TTFT p50 vs `wave` on skewed decode (`B=8`); batched admission prefill **1.45–1.64×**; unbounded `batch_all` keeps raw tok/s (3,201 vs 986) at 90.5× peak cache bytes |
| Quantized int8 prefix cache inside scheduler | **Measured** | `ultron_core/lm.py` (`prefill(..., quantized_cache=True)`, `copy_caches`) + `PrefixCacheStore` | **3.76×** live KV compression (86,768 vs 326,656 B; prefix 4,896 vs 18,432 B) with **423/426 (0.993)** agreement; dequant costs ~25% tok/s |
| Learned candidate reranker (out-of-sample) | **Measured, mixed** | `ultron_core/serving_engine.py` (`CandidateReranker`, `candidate_features`) | fitted on 200 disjoint training questions (13 sampled negatives): candidate AUROC **0.965** (vs 0.959 Gen 14), top-1 accuracy **390/426 (0.915)** null against greedy (`majority_vote` 394/426) |
| Error taxonomy & deduplicated failure audit | **Measured** | `ultron_core/robustness.py` (`classify_error`, `build_error_taxonomy`) + `tools/robustness_bench.py` | **36/36** failures classified (`23` off-by-one, `10` digit-length, `3` extra-carry; `0` unclassified); **238** unique prompts (**223/238 = 0.937**, `15` unique failures, `1/118` true 2-digit); int8 KV flips are all `0 + 2` wrong→wrong (`0.0` accuracy loss) |
| Adversarial/malformed guard & verifier hardening | **Measured** | `ultron_core/robustness.py` (`guard_question`, `safe_answer`, `adversarial_suite`) + `ultron_core/answer_checking.py` | **0/48** false answers, **0** exceptions, **0/11** hostile candidate spoof accepts (fixed numeric echo `"2 + 3"` and bare literal `"42"`) vs **40/48 (0.833)** raw unguarded LM numeric hallucinations |
| 15-arm rewrite robustness & canonicaliser | **Measured** | `ultron_core/robustness.py` (`rewrite_variants`, `canonicalise_addition_prompt`) | raw non-control mean **0.124** (Gen 15 `decorated` was 426/426 context overflow; in-context `short_prefix` **0.068**; `commuted` 315/315 seen vs 77/111 unseen = 0.694); system-level canonicaliser restores **390/426 (0.915)** while rejecting 48/48 malformed inputs |
| Multi-vocabulary BPE efficiency & saturation | **Measured** | `ultron_core/robustness.py` (`compare_vocabularies`, `DIGIT_ISOLATED_PATTERN`) | arithmetic saturates at **455** (`16.03 → 15.56 tok/q`, +17,280 embed params); mixed math saturates at **911** (grade-12 `22.65 → 18.03`, −20.4%; self-facts `33.58 → 16.89`, −49.7%) |
| Deduplicated reproducibility auditor | **Measured** | `ultron_core/audit.py` (`group_by_command`, `detect_missing_paths`, `run_audit`, `classify_audit_entry`, `attach_causes`) + `tools/audit_ledger.py` | **57/57** pre-freeze entries audited across **26** unique commands (**2.19×** dedup, `3,189.3 s` CPU @ `0fbbe13`): **45/57** reproduced (**43** exact, **2** within tol), **14/14** non-exact diagnosed, **0** algorithmic non-determinism |
| Tamper-evident frozen benchmark ledger | **Verified in CI** | `ultron_core/audit.py` (`freeze_ledger`, `verify_frozen_ledger`, `canonical_registry_sha256`) + `benchmarks/ledger.frozen.json` + `tools/benchmarks.py verify` | SHA-256 seal (`1d560d7b68ae...`) over all 57 Gen 4–26 rows (`registry_sha256=71c21bedd40b...`); rejects edits to any frozen value, key, command, or tolerance; `benchmarks.py reproduce` now exits non-zero on `DIFFERS`/`FAILED` |
| Multi-mirror pretrained weight loader (opt-in) | **Implemented & verified offline** | `ultron_core/pretrained.py` (`ensure_weights`, `NativePretrainedLM`, `load_into_ultron_lm`, `pack_for_mirror`, `OllamaClient`) + `.github/workflows/mirror-pretrained-weights.yml` + `notebooks/ULTRON_PRETRAINED_MATH.ipynb` | **6** Apache-2.0 presets (`qwen2.5-math-1.5b` default, `qwen3-1.7b` STEM default), **4** automatic download mirrors (`github_release → huggingface → modelscope → kaggle`) + Ollama; **3/3** architectures (`qwen2`, `qwen3` sharded/untied, `llama`) pass KV-cache logit parity (`<1e-5`) & split-chunk SHA-256 round-trip (`.safetensors` only; weights not stored in Git) |
| 16-topic Mathematics word-problem verifier & 56-topic STEM router | **Measured** | `ultron_core/math_word_problems.py` (`solve_math_deterministic`, `MathWordProblemEngine`, `classify_topic`) + `tools/ask_ultron.py` | **48/48 (1.000)** exact verified accuracy across all **16/16** Mathematics topics offline (`3` curated problems/topic), plus topic routing across **20** Science & **20** Technology topics (`56` total) with honest `needs_weights` refusal on open-ended prose |
| From-scratch native Math-16 neural weights (`ultron-math16-native`) | **Trained & measured** | `ultron_core/math16_weights.py` (`train_math16_weights`, `apply_layer_sharing`, `augment_slot_prompt_ids`, `compute_weight_efficiency_metrics`, `export_ultron_lm_to_hf`, `evaluate_tir_expr`, `bind_number_slots`, `train_math16_hf_tokenizer`) + `ultron_core/pretrained.py` (`quantize_state_dict_int8`, `dequantize_state_dict_int8`) + `tools/train_math16_weights.py` + `.github/workflows/train-native-weights.yml` | **0.51M** unique (**0.95M** effective) 6-layer `3×2` looped `UltronLM` (`qwen3` QK-Norm + GQA, **Muon** orthogonalized momentum, training-only aux semantic heads, `slot_chatml_v2`, per-row **`int8`** `.safetensors`: **0.54 MB**, **`4.51` bits/eff-param**, **`3.76×` fewer params & `7.15×` smaller** than v3 `1.92M`/`3.84 MB`, `rank_ratio` **`0.673`** vs `0.228`, `0.00e+00` reload parity) over **48** disjoint parametric families (`16/16` Math topics): `held_out_numbers` **100.0% topic (192/192), 98.4% TIR (189/192, 14/16 topics 100%)**; `held_out_phrasings` **87.0% topic (167/192), 68.8% TIR (132/192, `2.13×` v3, rescuing 84/140 regex misses)** |
| Auto-resumable checkpoint sync (Colab / Kaggle / any GPU) | **Implemented & verified** | `ultron_core/checkpoint_sync.py` (`save_resumable_state`, `load_resumable_state`, `verify_snapshot_dir`, `LocalDirSyncBackend`, `HuggingFaceSyncBackend`, `CheckpointSyncManager`, `resolve_hf_token`, `check_resume_equivalence`) + `tools/resumable_train.py` + `notebooks/ULTRON_RESUMABLE_GPU_TRAIN.ipynb` | Atomic fsynced snapshots (`model`, `Muon`+`AdamW` optimizers, schedulers, Python/PyTorch/NumPy RNG, cursor, EMA, aux heads) with SHA-256 manifests, corruption fallback, monotonic step guard, `SIGTERM`/`SIGINT` pause-and-push, private-by-default HF Hub & single Google Drive/local sync; **0.00e+00** `max_weight_diff` and **0.00e+00** `max_loss_diff` across interrupt → push → wipe → pull → resume (`benchmarks/registry.json`) |
| Hybrid verified distillation, scaled dual-GPU student presets & 3-tier cascade | **Implemented & verified** (CPU CI smoke trained; `3m`–`62m` presets untrained pending GPU runs) | `ultron_core/hybrid_distill.py` (`SCALED_STUDENT_CONFIGS`, `count_scaled_student_params`, `verify_and_select_candidate`, `normalize_external_problem_rows`, `harvest_verified_traces`, `train_student_from_traces`, `finetune_teacher_lora`, `HybridMathCascade`, `run_hybrid_pipeline_benchmark`) + `tools/hybrid_distill.py` + `notebooks/ULTRON_HYBRID_GPU_STUDIO.ipynb` | Verifier-filtered TIR trace harvest (`verified_trace_rate=1.0`, `97/97` kept, unsafe/wrong teacher traces rejected fail-closed), lazy-imported 4-bit QLoRA/LoRA teacher trainer, dual-GPU `torchrun` DDP + AMP (`fp16`/`bf16`) + grad-accum + `Muon` + `int8` scaled looped `UltronLM` presets (`student-3m` `2.92M`/`5.57M`, `student-15m` `15.22M`/`28.32M`, `student-33m` `33.28M`/`61.29M`, `student-62m` `61.37M`/`116.42M` eff), **0.00e+00** student resume `max_weight_diff`, and 3-tier `HybridMathCascade` (`3/3` routing: deterministic SymPy `verified=True` → native student TIR `verified=False` → teacher best-of-N consensus `verified=False`; `benchmarks/registry.json`) |
| Continuous batching | Implemented | `ultron_core/serving_scheduler.py` | 3.57× throughput and 6.25× utilisation on a skewed workload |
| Admission with reserved blocks |Implemented | `ultron_core/serving_scheduler.py` | 0 preemptions vs 1, mean batch 1.28 vs 1.88 |
| Speculative decoding | Implemented | `ultron_core/speculative.py` | 3.36 tokens per verification step |
| Quantized weights | Implemented | `ultron_core/quantization.py` | 4.25 bits/weight at 0.12 error |
| HTTP server / OpenAI-compatible API | Absent | — | no service binds a socket |
| Multi-tenant isolation, rate limits, auth | Absent | — | — |
| Streaming tokens over a socket | Absent | — | — |

## Can it be a few-billion-parameter model?

That question has two different answers and they must not be merged.

* **The architecture: yes.** `build_meta_model(preset("3b"))` instantiates
  2,715,719,168 parameters on the meta device in about a second, and
  `verify_parameter_count` agrees with an independent analytic derivation. No layer,
  head count or width is hard-coded to the small model.
* **The training: no, not on this machine.** The 3B preset needs 35.5 GiB of
  mixed-precision optimiser state and roughly 713 accelerator-hours; this container has
  2.7 GiB of RAM, no swap and no GPU. The ratio is about 15x before a single activation.

`tools/scale_report.py` prints the full cost table with every assumption stated. No 3B
weights exist in this repository, and none will be created by changing a constant.

## Grading the model against real problems

The verifiers in this repository can score an answer exactly, and
`tools/evaluate_checkpoint.py` is the harness for the older notebook checkpoint format.
For the language model trained here the expected score is **zero**, and the reason is
structural rather than mysterious: the model was trained on prose from this repository,
never on problem/solution pairs, and it answers by continuing text. Any claim that it
"solves arithmetic" would be false. The honest statement is that the *infrastructure* to
score a sampled completion exists and the model is not yet the thing being scored.

## What would move each row from absent to implemented

Ordered by cost, cheapest first:

1. **A curriculum beyond two-digit addition** — instruction data and an SFT pass exist
   (`tools/sft_demo.py`), single-digit addition is at 0.840 and two-digit at 0.880 on held-out
   questions (`docs/ARITHMETIC_CAPABILITY.md`), three-term addition at 0.983, and one model
   now carries all four shapes at once, and a scratchpad style exists
   (`docs/INTERMEDIATE_STEPS.md`) - but it is a learned format: 200/200 in distribution,
   0.000 on unseen two-digit operands. The next step is a task where intermediate state is
   genuinely required (carry chains), and a sample-efficiency comparison.
2. **Verifier-scored RL** — sample completions, score with the existing Level-1
   checkers, use the score as a reward. The pieces exist; the loop does not.
3. **Longer context** — train at 64, then continue at 512 with the windowed attention
   already implemented, and report the loss at both lengths.
4. **A served endpoint** — wrap `UltronLM.generate` behind continuous batching and
   return tokens over HTTP. The scheduler and cache are already measured.
5. **Scale** — the same code with more layers and more tokens, which needs hardware this
   container does not have.

## Rules this file follows

* A row says **trained** only when a checkpoint exists whose loss curve is committed.
* A number appears only with the module or document that produced it.
* Anything untested is called out as untested rather than described as working.
