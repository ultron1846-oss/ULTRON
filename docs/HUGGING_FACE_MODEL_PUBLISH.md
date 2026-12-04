# Publishing a checkpoint to Hugging Face

`tools/publish_checkpoint_to_hugging_face.py` turns a verified ULTRON checkpoint into a
Hugging Face model repository. It is the counterpart to
`tools/publish_checkpoint_to_github.py`: same rule (nothing leaves the machine without an
explicit decision and a token), different destination.

## What it produces

A folder that is complete before any upload happens:

| File | Contents |
| --- | --- |
| `model.safetensors` | Every weight as a tensor container. Tied weights (the LM head shares the embedding matrix) are stored once. |
| `config.json` | The architecture configuration exactly as the checkpoint records it, plus `architectures`, `model_type`, `tie_word_embeddings`, and an `ultron` block with the checkpoint digest, step count, parameter counts and tied-weight aliases. |
| `vocab.json` | ULTRON's documented math vocabulary, written only when the vocabulary size proves it is the canonical one. |
| `tokenizer_config.json` | Declares that the tokenizer is an `UltronMathTokenizer` with no `AutoTokenizer` mapping. |
| `ultron_checkpoint.json` | Provenance: checkpoint SHA-256, step, dataset and split hashes, training settings, and `training_performed_by_exporter: false`. |
| `README.md` | The model card described below. |
| `LICENSE` | The repository licence (MIT). |
| `CHECKSUMS.sha256` | SHA-256 for every file above, so a download can be verified offline. |

The export is byte-deterministic: the same checkpoint and configuration produce the same
`model.safetensors` and `config.json` every time, which is what makes the checksums
meaningful.

## Why safetensors

A `.bin` state dict is a pickle, and a pickle can execute code when it is loaded. A
tensor container cannot. The export therefore writes safetensors, and the tests load the
result back with the official reader and compare every tensor with the saved model.

Storage-sharing aliases cannot be written twice, so `lm_head.weight` is dropped and
declared in `config.json` as `ultron.tied_weights`. Loading restores the alias before
`load_state_dict(..., strict=True)`, so nothing is silently missing:

```python
import json
from safetensors.torch import load_file
from ultron_core.config import NeuroSparseConfig
from ultron_core.model import NeuroSparseModel

document = json.loads(open("config.json").read())
model = NeuroSparseModel(NeuroSparseConfig(**document["ultron"]["config"]))
state = load_file("model.safetensors")
for alias in document["ultron"]["tied_weights"]:
    state[alias["alias"]] = state[alias["stored_as"]]
model.load_state_dict(state, strict=True)
```

## What the model card says

The card is generated from the checkpoint metadata, not from enthusiasm:

- **Zero recorded steps** → the first paragraph says the parameters are an untrained
  random initialisation, that the loss has never been minimised, and that every output is
  meaningless. The `untrained` tag is added to the front matter.
- **Recorded steps** → it reports the number and states that recorded steps are not a
  capability claim: no accuracy, reasoning, proof or generalisation result is attached.
- Either way it lists parameter counts, hidden size, layers, heads, experts, sequence
  length, vocabulary, checkpoint digest and licence, and repeats that
  `AutoModelForCausalLM.from_pretrained(...)` does not work for this architecture.

`config.json` deliberately omits `auto_map`. Pointing it at Python files that do not
exist in the repository would be worse than stating the limitation plainly.

## Usage

Build only (no network, no credential):

    python -m tools.publish_checkpoint_to_hugging_face \
        --checkpoint artifacts/brain.pt \
        --out artifacts/hf-ultron \
        --repo-id <owner>/ultron

Build and upload privately:

    export HUGGINGFACE_TOKEN=...   # or HF_TOKEN; or add it to Colab secrets
    python -m tools.publish_checkpoint_to_hugging_face \
        --checkpoint artifacts/brain.pt --out artifacts/hf-ultron \
        --repo-id <owner>/ultron --publish --dry-run     # inspect first

    python -m tools.publish_checkpoint_to_hugging_face \
        --checkpoint artifacts/brain.pt --out artifacts/hf-ultron \
        --repo-id <owner>/ultron --publish

Pass `--private` to create a private repository. Without it the repository is **public**
and the tool prints that warning; the summary carries `public_warning` either way.

## Token handling

The token is read only from the environment (or Colab's secret store), under one of
`HF_TOKEN`, `HUGGINGFACE_TOKEN` or `HUGGINGFACE_HUB_TOKEN`, in that order - so the secret
can be named the more literal `HUGGINGFACE_TOKEN` without renaming anything. An empty
value counts as absent, which means an unfilled secret fails closed instead of uploading
anonymously. The token is never printed, never written to disk, never returned in the
summary, and never accepted from a chat prompt. With no token the upload is **skipped**, not failed: the built folder
is still the deliverable, exactly like the GitHub release publisher.

## What has and has not been verified

Verified in CI, without network access:

- the export folder is complete and byte-deterministic;
- safetensors round-trips every tensor, and declared ties reconstruct a strict model;
- `config.json` matches the checkpoint configuration and digest;
- `CHECKSUMS.sha256` matches the files on disk;
- an untrained checkpoint produces the untrained wording, a stepped one produces the
  step wording, and neither claims a capability;
- a corrupted checkpoint is refused by the integrity check;
- the upload builds the documented commit request (repository creation, multipart body,
  per-file parts, `Authorization` header, selected revision) against a fake opener, and
  the token never appears in the summary or the log.

**Not** verified: a real upload to huggingface.co. This repository's sandbox cannot reach
the Hub and holds no credential, so the first real upload is an owner action. That is why
`--dry-run` and the built-folder-first design exist: the exact bytes can be inspected
before anything becomes public.

## Where the repository actually gets created

Nobody has to create the Hub repository by hand. `publish()` calls
`POST /api/repos/create` with `exist_ok`, so the repository is created (or reused)
by the same command that uploads the weights. Two things are still required, and
neither can be done from a chat:

1. a Hugging Face **write token**, and
2. a machine that can reach `huggingface.co`.

ULTRON's development sandbox has neither: outbound network is restricted to
GitHub, npm and PyPI, and the project deliberately holds no Hub credential. So
the upload is an owner action - but it is one action, not a manual setup.

### Option A - one click in GitHub Actions

`.github/workflows/publish-hugging-face.yml` runs the publish on a GitHub runner,
which *can* reach the Hub:

1. Add a Hugging Face token with write scope as the repository secret
   `HUGGINGFACE_TOKEN` (or `HF_TOKEN` - both are accepted)
   (Settings -> Secrets and variables -> Actions -> New repository secret).
2. Actions -> "Publish checkpoint to Hugging Face" -> Run workflow, with the
   repository id (for example `ultron1846/ultron`), the release tag and asset
   name, whether it should be private, and type `publish` to confirm.

The workflow never runs on push or pull request, refuses to continue without the
secret, refuses to continue without the typed confirmation, never prints the
token, and records the checksums and model card as a build artifact so the result
can be inspected without a Hub account. It downloads the checkpoint from the
rolling GitHub release, so the Hub copy always matches the artifact that was
already published and verified there.

### Option B - one command on a machine with a token

    export HUGGINGFACE_TOKEN=...
    python -m tools.publish_checkpoint_to_hugging_face \
        --checkpoint latest.pt --out artifacts/hf-model \
        --repo-id <owner>/<name> --publish --private

### What "there is nothing to publish yet" means

The rolling release `brain-latest` does not exist yet, because no training run has
published a checkpoint. Until one does, there are no parameters to put on the Hub:
the exporter can only package the untrained random initialisation, which it would
label as such. The correct order is: train (Colab notebook) -> checkpoint published
to `brain-latest` -> this workflow (or the command above) creates the Hub
repository and uploads that checkpoint.
