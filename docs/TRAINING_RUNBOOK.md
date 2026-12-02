# ULTRON training runbook (post-authorization)

**Status:** engineering preparation only. This document assembles the *existing,
tested* interfaces into a sequence an owner can run after the Phase 14 gates are
accepted and a **separate explicit training authorization** is given. It grants
no authorization, executes nothing, and is not itself a training result.

Related: [Phase 14 readiness gate](PHASE14_READINESS_GATE_2026-12-01.md) ·
[owner notebook](OWNER_NOTEBOOK.md) ·
[free-runtime review (Colab)](FREE_RUNTIME_REVIEW.md) ·
[TRAINING.md](TRAINING.md) ·
[frozen evaluation protocol](FROZEN_EVALUATION_PROTOCOL.md) ·
[optimizer contract](OPTIMIZER_CONTRACT.md)

## 0. Preconditions (all required before step D)

1. Phase 14 owner gates accepted: iPad/Colab runtime acceptance, no-billing
   confirmation, GitHub secret scanning/push protection, Supabase decisions,
   LICENSE choice (inventory: [DEPENDENCY_LICENSES.md](DEPENDENCY_LICENSES.md)).
2. Dataset provenance, split integrity, and contamination review accepted;
   frozen held-out evaluation split recorded.
3. Checkpoint/recovery plan, resource budget, and evaluation protocol accepted.
4. Explicit training authorization recorded by the owner (the controller
   enforces this at runtime — see step D).
5. Independent-review stance decided (reviewed or explicitly waived in
   writing).

## 1. Environment (Colab or any approved local runtime)

```bash
git clone https://github.com/ultron1846-oss/ULTRON.git && cd ULTRON
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2,<3.0'
python -m pip install -r requirements-test.txt
python -c "import torch, ultron_core; print(torch.__version__)"
```

Record actual CPU, RAM, GPU/VRAM, disk, and session lifetime (the free-runtime
review requires this). Free-tier Colab is a *conditional* notebook candidate:
maximum ~12-hour notebooks, idle timeouts, dynamic availability — plan
resumable checkpoints accordingly. Never use Colab as an unattended service.

## 2. Artifacts you must already have (from the owner notebook)

Run [`notebooks/ULTRON_OWNER_PREFLIGHT.ipynb`](../notebooks/ULTRON_OWNER_PREFLIGHT.ipynb)
in order (it performs no training). You need:

- `ultron-runtime-config.json` — schema-v1 export from the website Settings
  (validated by `RuntimeConfig`);
- an existing verified ULTRON JSONL dataset + `.manifest.json` sidecar;
- split-ID metadata JSON bound to the exact dataset SHA-256.

## 3. Build the verified preflight (step B)

```python
from pathlib import Path
from ultron_core.runtime_config import RuntimeConfig            # schema-v1 loader
from ultron_core.verified_preflight import build_verified_training_preflight

runtime = RuntimeConfig.from_json(Path("ultron-runtime-config.json").read_text())
SAMPLER_SEED = 0                     # owner-chosen; must equal TrainingSettings.seed
preflight = build_verified_training_preflight(
    "data/train.jsonl",              # dataset + .manifest.json sidecar
    "data/split-ids.json",           # split-ID metadata bound to the dataset SHA-256
    runtime,
    # model_config defaults to NeuroSparseConfig.foundation()
    sampler_seed=SAMPLER_SEED,
)
report = preflight.report          # non-authorizing: status == "PREFLIGHT_ONLY"
train_loader = preflight.train_loader
initial_data_state = preflight.initial_data_state
# ... later: preflight.close()
```

`RuntimeConfig` deliberately has no seed or authorization fields
(`training_authorized`/`remote_execution_enabled` are fixed `False`). The seed
lives here, in `sampler_seed`, and must equal `TrainingSettings.seed` below;
batch size, sequence length, and accumulation limits come from the runtime
config and the trainer re-checks the settings against the report.

Guarantees (enforced in code): semantic dataset + split validation, token-limit
streaming, manifest-bound snapshot, vocabulary/sequence-length compatibility,
**no model weights, no optimizer, no steps**. The report must stay
non-authorizing (`training_authorized=False`, `optimizer_steps=0`,
`remote_execution_enabled=False`) — the trainer re-checks every field.

## 4. Model, seed, optimizer (step C)

```python
import torch
from ultron_core import NeuroSparseConfig, NeuroSparseModel
from ultron_core.training import make_optimizer, seed_training_rng

seed_training_rng(seed=SAMPLER_SEED, deterministic=False)
config = NeuroSparseConfig.foundation()          # 63,400,451 params (61,826,048 trainable)
model = NeuroSparseModel(config)
optimizer = make_optimizer(model, learning_rate=3e-4)   # AdamW contract: OPTIMIZER_CONTRACT.md
```

## 5. Bounded training loop (step D — requires explicit authorization)

```python
from ultron_core.training import TrainingSettings, run_training_steps
from ultron_core.checkpoint import save_checkpoint

settings = TrainingSettings(
    max_steps=100,                      # hard cap [1, 1000]
    gradient_accumulation_steps=runtime.gradient_accumulation_steps,  # must match runtime/report; [1, 128]
    gradient_clip_norm=1.0,
    max_seconds=1800,                   # best-effort wall cap [1, 3600] s
    write_memory=False,                 # MUST stay False (memory-writing raises NotImplementedError)
    seed=SAMPLER_SEED,                  # must match preflight sampler_seed
    precision="fp32",
)

def on_checkpoint(global_step, ctx):    # controller calls: callback(global_step, {...})
    save_checkpoint(
        f"checkpoints/step-{global_step}.pt",
        model, config,
        optimizer=optimizer,
        step=global_step,
        data_state=ctx["data_state"],
        dataset_manifest_sha256=ctx["dataset_manifest_sha256"],
        split_manifest_sha256=ctx.get("split_manifest_sha256"),
        training_settings=ctx.get("training_settings"),
    )

result = run_training_steps(
    model, train_loader, optimizer, report,
    settings=settings,
    training_authorized=True,           # <-- ONLY after step 0.4; default False raises PermissionError
    checkpoint_callback=on_checkpoint,
    initial_data_state=initial_data_state,
    sampler=train_loader.sampler,       # ResumableRandomSampler, num_workers=0, drop_last=False
)
```

Controller behavior (tested): preflight re-validation before the first batch;
train-split-only loaders; manifest-bound verified snapshot checks; gradient
accumulation/clipping/finite checks; step and wall-time caps; memory guard at
controller boundaries; sampler state saved/restored around DataLoader iterator
creation; `initial_data_state` must equal the checkpoint resume cursor.

## 6. Resume (step E)

```python
from ultron_core.checkpoint import load_checkpoint

load_checkpoint("checkpoints/step-100.pt", model, optimizer=optimizer)
# Read the checkpoint's saved metadata sidecar and pass that dict as
# resume_metadata (it contains data_state); re-supply initial_data_state
# (must equal the resume cursor) plus the same sampler. The controller
# rejects model-only loads presented as complete resumes.
```

Exact uninterrupted-vs-resumed numerical equivalence at full scale remains a
separate acceptance item (synthetic equivalence is tested).

## 7. Frozen evaluation (step F)

Model-only evaluation requires an owner-approved checkpoint, verified
integrity, exact tokenizer/config compatibility, a frozen evaluation manifest,
deterministic inference settings, no command-tool context, and a recorded
runtime — see [FROZEN_EVALUATION_PROTOCOL.md](FROZEN_EVALUATION_PROTOCOL.md).
Tool-assisted scores must be reported separately. Keep the final evaluation
split out of model selection, prompt tuning, threshold tuning, and calibration.

## 8. Hard limits quick reference

| Constraint | Value | Where enforced |
| --- | --- | --- |
| `max_steps` | 1–1000 | `TrainingSettings.__post_init__` |
| `gradient_accumulation_steps` | 1–128 | same |
| `max_seconds` | 1–3600 (best-effort) | same + controller boundaries |
| `write_memory` | must be `False` | `run_training_steps` raises `NotImplementedError` |
| Authorization | `training_authorized=True` | `PermissionError` otherwise |
| Preflight | `PREFLIGHT_ONLY`, non-authorizing, 64-hex dataset hash | `run_training_steps` |
| Dataset | verified indexed snapshot, `train` split, manifest match | `run_training_steps` |
| Checkpoint `data_state` | requires `dataset_manifest_sha256` | `save_checkpoint` |
| Foundation params | 63,400,451 total / 61,826,048 trainable | `NeuroSparseConfig.foundation()` |

## 9. What this runbook does not do

No training, optimizer step, corpus generation, remote/paid compute, external
AI API, weight publication, or architecture change is performed or authorized
by this document. Model-quality claims remain zero until a trained checkpoint
is evaluated under the frozen protocol.
