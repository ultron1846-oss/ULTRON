# Phase 13 — free-runtime feasibility recheck

**Date:** 2026-12-01  
**Purpose:** Determine whether the existing $0, iPad-first, no-phone-verification preference has a realistic notebook runtime candidate.  
**Result:** Research complete; operational acceptance is still pending. No runtime was launched.

## Provider decision

### Google Colab — conditional primary candidate

Google's current [Colab FAQ](https://research.google.com/colaboratory/faq.html) states that free resources are not guaranteed; usage limits, idle timeouts, VM lifetime, and GPU type can vary. Free notebooks can run for at most 12 hours depending on availability and usage patterns. The FAQ does not promise a particular GPU or fixed free-tier limits, and free VMs use a standard system-memory profile.

Colab's free-tier rules also prohibit remote control, distributed workers, and primarily bypassing the notebook interface with a web UI. Therefore:
- Colab may be considered only as an interactive notebook environment.
- Do not host an ULTRON training web service on a free managed runtime.
- Do not pool multiple free accounts/runtimes to bypass provider limits or treat them as one distributed trainer.
- Every future experiment must be resumable and save checkpoints frequently; session termination is expected operational risk.

**Decision:** keep Colab as a possible notebook-based candidate, not an available or guaranteed training server. Owner must verify account access and actual resource allocation from iPad.

### Hugging Face ZeroGPU — auxiliary only

Current [ZeroGPU documentation](https://huggingface.co/docs/hub/main/spaces-zerogpu) lists 5 GPU-minutes per day for free accounts, shared dynamically with queue priority and eligibility requirements. It is designed for on-demand functions in Gradio Spaces, not sustained multi-hour model training. Static Spaces do not provide compute, and dedicated GPU hardware is billed.

**Decision:** use only for brief compatibility/inference smoke checks if the account is eligible and the task fits the quota. Do not use it for training or activate paid credits/hardware under the $0 constraint.

### Other providers

- Lightning AI remains excluded under the current no-phone-verification constraint; do not treat promotional credits or phone-verified GPU hours as guaranteed free capacity.
- Kaggle remains excluded per the user's project constraint.
- No distributed or multi-host training implementation exists; multiple free runtimes cannot be combined into a single larger training device.

## Model memory and practicality

The candidate foundation has 63,400,451 total parameters and 61,826,048 trainable parameters. The previously documented FP32 weights + gradients + two AdamW moments floor is about 949.4 MiB before activations, temporary tensors, attention workspace, allocator overhead, batches, and checkpoint transfer. The full-size hosted CPU profile measured peak process RSS of 1,077.6 MB during checkpoint loading, but this does not measure training memory on Colab or iPad.

A free runtime may be sufficient for architecture/preflight or carefully bounded experiments, but no reliable conclusion about full training feasibility can be made until the owner measures actual hardware and a training-memory estimate is validated without executing optimizer steps.

## Owner runtime acceptance checklist

- [ ] Open a clean Colab notebook from iPad; confirm login, verification, and payment prompts.
- [ ] Record allocated CPU, system RAM, GPU model/VRAM, disk capacity/free space, and runtime restrictions.
- [ ] Verify approved package installation and repository access without pretrained weights or external AI APIs.
- [ ] Run environment/preflight checks only; do not execute optimizer steps during this phase.
- [ ] Verify checkpoint save/export/restore after a runtime restart using a non-training fixture.
- [ ] Confirm no billing activation, paid credits, or charges.
- [ ] Recheck official provider terms immediately before any future approved experiment.

## Phase exit status

**Phase 13 research/documentation chunk complete; owner operational acceptance pending.** The only plausible candidate is conditional notebook-based Colab. ZeroGPU is auxiliary only. Phase 14 remains a readiness gate, and training still requires separate explicit authorization.
