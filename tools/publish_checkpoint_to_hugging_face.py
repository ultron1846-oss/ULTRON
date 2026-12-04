"""Package a verified ULTRON checkpoint as a Hugging Face model repository.

The owner already publishes weights to GitHub releases; this is the same idea
aimed at the place people actually look for models. Three decisions shape it:

* **Build first, upload second.** ``build_model_repository`` writes a complete,
  inspectable folder on disk - weights, config, tokenizer, provenance, checksums
  and a model card - and ``publish`` uploads exactly those bytes. A failed upload
  cannot leave a half-written repository, and the owner can open ``README.md``
  and decide before anything becomes public.
* **Weights are safetensors.** A pickle can execute code when loaded; a tensor
  container cannot. Tied weights (the LM head shares the embedding matrix) are
  stored once and declared with ``tie_word_embeddings``, which is what every
  frontier checkpoint does.
* **The card says what the metadata says.** "Weights exist" and "the model can
  do mathematics" are different claims. When the checkpoint records zero
  training steps the card says, in the first paragraph, that the parameters are
  an untrained random initialisation and the outputs are meaningless.

This is not a ``transformers`` implementation and the card does not pretend to
be one: ``config.json`` carries no ``auto_map``, and loading requires
``ultron_core``.

The token is never printed, never written to disk, never returned, and never
accepted from a chat prompt: it is read from the environment (or Colab's secret
store) under one of the names in ``TOKEN_ENV_NAMES``, in that order. The default
is ``HF_TOKEN``; ``HUGGINGFACE_TOKEN`` accepts the more literal spelling an owner
may prefer for a GitHub secret. Stdlib + torch + safetensors only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from importlib.util import find_spec
import urllib.error
import urllib.request
from pathlib import Path
import uuid

from ultron_core.checkpoint import _metadata_path, _normalize_saved_config
from ultron_core.config import NeuroSparseConfig, count_parameters, count_total_parameters
from ultron_core.inference import _verified_checkpoint_source
from ultron_core.math_tokenizer import MathVocabulary

API = "https://huggingface.co"
# Accepted environment names, most specific first. The Hub ecosystem uses
# HF_TOKEN; an owner who names a GitHub secret HUGGINGFACE_TOKEN should not have
# to rename it, and huggingface_hub historically used the two longer forms.
TOKEN_ENV_NAMES = ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACE_HUB_TOKEN")
TOKEN_ENV = TOKEN_ENV_NAMES[0]
DEFAULT_REVISION = "main"
# The Hub rejects single files above 50 GB even with LFS; a checkpoint this size
# would be a mistake long before it hit that limit.
MAX_FILE_BYTES = 20 * 1024 ** 3
LICENSE_ID = "mit"
ARCHITECTURE = "UltronNeuroSparseForCausalLM"
MODEL_TYPE = "ultron-neurosparse"

PUBLIC_WARNING = (
    "Hugging Face publishing is ON: the repository is PUBLIC unless private=True, "
    "and anyone can download these weights."
)


def resolve_token(env=None, userdata=None) -> str | None:
    """Find a token without ever accepting one from a user-facing prompt.

    Every accepted name is checked in ``TOKEN_ENV_NAMES`` order: first the
    environment, then Colab's secret store when available. An empty value counts
    as absent, so an unfilled GitHub secret cannot masquerade as a credential.
    """
    env = os.environ if env is None else env
    for name in TOKEN_ENV_NAMES:
        token = (env.get(name) or "").strip()
        if token:
            return token
    if userdata is not None:
        for name in TOKEN_ENV_NAMES:
            try:
                found = userdata(name)
            except Exception:
                continue
            token = (found or "").strip()
            if token:
                return token
        return None
    try:  # pragma: no cover - only inside Colab
        from google.colab import userdata as colab_userdata  # type: ignore

        for name in TOKEN_ENV_NAMES:
            token = (colab_userdata.get(name) or "").strip()
            if token:
                return token
        return None
    except Exception:
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint_payload(checkpoint_path: Path) -> tuple[dict, str]:
    """Return the integrity-verified payload and the checkpoint's SHA-256."""
    import torch

    source = _verified_checkpoint_source(checkpoint_path)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a mapping")
    if not isinstance(payload.get("config"), dict) or not isinstance(payload.get("model"), dict):
        raise ValueError("checkpoint config or model state is malformed")
    metadata_path = _metadata_path(checkpoint_path)
    if not metadata_path.is_file():
        metadata_path = _metadata_path(Path(str(checkpoint_path) + ".backup"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        raise ValueError("checkpoint metadata sidecar is missing or unsupported")
    digest = metadata.get("checkpoint_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("checkpoint metadata does not record a SHA-256 digest")
    return payload, digest


def _split_tied_weights(state: dict) -> tuple[dict, list[dict]]:
    """Drop storage-sharing aliases so safetensors can store each tensor once."""
    kept: dict = {}
    tied: list[dict] = []
    seen: dict[int, str] = {}
    for name, tensor in state.items():
        pointer = tensor.untyped_storage().data_ptr()
        if pointer in seen:
            tied.append({"alias": name, "stored_as": seen[pointer]})
            continue
        seen[pointer] = name
        kept[name] = tensor
    return kept, tied


def _model_card(*, repo_id: str | None, config: NeuroSparseConfig, step: int,
                checkpoint_sha256: str, trainable: int, total: int,
                tied: list[dict], licence: str) -> str:
    untrained = step == 0
    status = (
        "**Untrained: zero training steps are recorded for this checkpoint.** The "
        "parameters are a random initialisation, the loss has never been minimised, "
        "and every output this model produces is meaningless. It is published so the "
        "architecture and packaging can be inspected, not so it can be used."
        if untrained
        else
        f"The checkpoint records **{step:,} training steps**. Recorded steps are not "
        "a capability claim: no accuracy, reasoning, proof or generalisation result "
        "is attached to these weights, and none should be inferred from them."
    )
    repository = repo_id or "<owner>/<name>"
    return f"""---
license: {licence}
library_name: ultron-core
tags:
  - mathematics
  - mixture-of-experts
  - {MODEL_TYPE}
  - {"untrained" if untrained else "from-scratch"}
---

# ULTRON — {repository}

ULTRON is a from-scratch, mathematically-focused language model core: causal
self-attention, a sparse mixture-of-experts feed-forward path, a fast-weight
associative memory, and predictive refinement with adaptive halting per token.
This repository holds one verified checkpoint of that model.

## Status

{status}

| Property | Value |
| --- | --- |
| Training steps recorded | {step:,} |
| Trainable parameters | {trainable:,} |
| Total parameters (incl. frozen memory projections) | {total:,} |
| Hidden size | {config.hidden_size} |
| Layers | {config.num_layers} |
| Attention heads | {config.num_attention_heads} |
| Experts / top-k | {config.num_experts} / {config.top_k} |
| Max sequence length | {config.max_sequence_length} |
| Vocabulary | {config.vocab_size} |
| Checkpoint SHA-256 | `{checkpoint_sha256}` |
| Licence | `{licence.upper()}` |

## Files

- `model.safetensors` — weights as a tensor container, loadable without executing code.
- `config.json` — the architecture configuration, exactly as the checkpoint records it.
- `vocab.json` — ULTRON's documented math vocabulary (a lexer mapping, not a
  Hugging Face tokenizer; there is no `AutoTokenizer` for it).
- `ultron_checkpoint.json` — provenance: checkpoint digest, step, dataset and split
  hashes, training settings.
- `LICENSE` — the repository licence.
- `CHECKSUMS.sha256` — SHA-256 for every file above.

{("- Tied weights stored once: " + ", ".join(f"`{entry['alias']}` -> `{entry['stored_as']}`" for entry in tied)) if tied else ""}

## Loading

```python
from ultron_core.config import NeuroSparseConfig
from ultron_core.model import NeuroSparseModel
from safetensors.torch import load_file

document = json.loads(open("config.json").read())
config = NeuroSparseConfig(**document["ultron"]["config"])
model = NeuroSparseModel(config)
state = load_file("model.safetensors")
for alias in document["ultron"]["tied_weights"]:
    state[alias["alias"]] = state[alias["stored_as"]]
model.load_state_dict(state, strict=True)   # strict: no silently missing weights
```

There is no `transformers` implementation of this architecture yet, so
`AutoModelForCausalLM.from_pretrained(...)` does **not** work. `config.json`
deliberately omits `auto_map`: pointing it at Python files that do not exist in
this repository would be worse than saying so plainly.

## What has not been done

- No training run is claimed here beyond the steps recorded above.
- No benchmark, accuracy, or capability result accompanies these weights.
- The tokenizer is a documented lexer for a math subset, not a general one.

## Licence

Released under the {licence.upper()} licence, matching the ULTRON repository.
"""


def build_model_repository(
    checkpoint_path,
    out_dir,
    *,
    repo_id: str | None = None,
    licence: str = LICENSE_ID,
    force: bool = False,
    log=print,
) -> dict:
    """Write a Hub-ready model folder from one verified checkpoint.

    Refuses to write into a non-empty directory unless ``force=True``, so an
    earlier export cannot be silently mixed with a newer one.
    """
    # safetensors' torch bridge converts every tensor through numpy, and PyTorch's
    # CPU wheel does not depend on numpy, so a missing numpy surfaces as an
    # obscure AttributeError from inside a third-party library. Name it here.
    if find_spec("numpy") is None:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "the export needs numpy: safetensors' torch bridge converts tensors "
            "through it, and PyTorch does not depend on numpy"
        )
    from safetensors.torch import save_file

    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file() and not Path(str(checkpoint) + ".backup").is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    target = Path(out_dir)
    if target.exists() and any(target.iterdir()) and not force:
        raise FileExistsError(f"{target} is not empty; pass force=True to replace its files")
    target.mkdir(parents=True, exist_ok=True)

    payload, checkpoint_sha256 = _load_checkpoint_payload(checkpoint)
    saved_config = _normalize_saved_config(payload["config"])
    config = NeuroSparseConfig(**saved_config)
    state = payload["model"]
    step = payload.get("step", 0)
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("checkpoint step must be a non-negative integer")

    stored, tied = _split_tied_weights(state)
    save_file(stored, str(target / "model.safetensors"))

    trainable = count_parameters(config)
    total = count_total_parameters(config)
    configuration = {
        "architectures": [ARCHITECTURE],
        "model_type": MODEL_TYPE,
        "tie_word_embeddings": bool(tied),
        "torch_dtype": "float32",
        **config.to_dict(),
        "ultron": {
            "schema_version": 1,
            "checkpoint_sha256": checkpoint_sha256,
            "training_steps": step,
            "trainable_parameters": trainable,
            "total_parameters": total,
            "tied_weights": tied,
            "config": config.to_dict(),
            "framework": "ultron-core",
            "transformers_compatible": False,
        },
    }
    (target / "config.json").write_text(
        json.dumps(configuration, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # The checkpoint does not store the vocabulary; it is recoverable only when the
    # checkpoint was trained against the canonical one, which the size proves.
    default_vocabulary = MathVocabulary.default()
    vocabulary = default_vocabulary if config.vocab_size == len(default_vocabulary) else None
    if isinstance(payload.get("vocabulary"), dict):
        vocabulary = MathVocabulary.from_dict(payload["vocabulary"])
    if vocabulary is not None:
        (target / "vocab.json").write_text(vocabulary.to_json(), encoding="utf-8")
    (target / "tokenizer_config.json").write_text(
        json.dumps({
            "tokenizer_class": "UltronMathTokenizer",
            "vocabulary_file": "vocab.json" if vocabulary is not None else None,
            "transformers_compatible": False,
            "note": (
                "ULTRON uses a deterministic lexer over a documented math subset. "
                "This is not a Hugging Face tokenizer and has no AutoTokenizer mapping."
            ),
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    provenance = {
        "schema_version": 1,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_step": step,
        "dataset_manifest_sha256": payload.get("dataset_manifest_sha256"),
        "split_manifest_sha256": payload.get("split_manifest_sha256"),
        "training_settings": payload.get("training_settings"),
        "format_version": payload.get("format_version"),
        "config": config.to_dict(),
        "tied_weights": tied,
        "untrained": step == 0,
        "training_performed_by_exporter": False,
    }
    (target / "ultron_checkpoint.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    licence_file = Path(__file__).resolve().parent.parent / "LICENSE"
    if licence_file.is_file():
        (target / "LICENSE").write_text(licence_file.read_text(encoding="utf-8"), encoding="utf-8")

    (target / "README.md").write_text(
        _model_card(
            repo_id=repo_id, config=config, step=step,
            checkpoint_sha256=checkpoint_sha256, trainable=trainable, total=total,
            tied=tied, licence=licence,
        ),
        encoding="utf-8",
    )

    files = sorted(path for path in target.iterdir() if path.is_file())
    lines = [f"{_sha256(path)}  {path.name}" for path in files]
    (target / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = sorted(path for path in target.iterdir() if path.is_file())

    report = {
        "status": "built",
        "repo_dir": str(target),
        "repo_id": repo_id,
        "step": step,
        "untrained": step == 0,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "checkpoint_sha256": checkpoint_sha256,
        "tied_weights": tied,
        "files": [{"name": path.name, "bytes": path.stat().st_size,
                   "sha256": _sha256(path)} for path in files],
    }
    log(f"built {len(files)} file(s) in {target} for step {step}")
    if report["untrained"]:
        log("warning: the checkpoint records zero training steps; the model card says so")
    return report


def _write_commit_body(repo_dir: Path, commit_message: str, destination: Path) -> str:
    """Write the Hub commit payload to ``destination``; return its Content-Type.

    The Hub's commit API takes one ``header`` part listing every path (newline
    delimited JSON), then one ``file`` part per path with the raw bytes. The body
    is streamed to a temporary file rather than built in memory, because a
    foundation checkpoint is hundreds of megabytes.
    """
    files = sorted(path for path in Path(repo_dir).iterdir() if path.is_file())
    boundary = "----ultron" + uuid.uuid4().hex
    header = json.dumps({"key": "header", "value": {
        "summary": commit_message, "description": "",
    }}) + "\n"
    for path in files:
        header += json.dumps({"key": "file", "value": {"path": path.name}}) + "\n"

    with destination.open("wb") as out:
        out.write(f"--{boundary}\r\n".encode("utf-8"))
        out.write(b'Content-Disposition: form-data; name="header"; filename="header.ndjson"\r\n')
        out.write(b"Content-Type: application/octet-stream\r\n\r\n")
        out.write(header.encode("utf-8"))
        out.write(b"\r\n")
        for path in files:
            out.write(f"--{boundary}\r\n".encode("utf-8"))
            out.write(
                f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                .encode("utf-8")
            )
            out.write(b"Content-Type: application/octet-stream\r\n\r\n")
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    out.write(chunk)
            out.write(b"\r\n")
        out.write(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}"


def _request(opener, method, url, token, *, data=None, headers=None, timeout=1800):
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Authorization", "Bearer " + token)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read()
            return response.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 409):
            return exc.code, {}
        raise


def _create_repository(opener, repo_id: str, token: str, private: bool, endpoint: str):
    owner, _, name = repo_id.rpartition("/")
    payload = {"name": name or repo_id, "type": "model", "private": bool(private),
               "exist_ok": True}
    if owner:
        payload["organization"] = owner
    status, body = _request(
        opener, "POST", f"{endpoint}/api/repos/create", token,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    if status not in (200, 201, 409):
        raise RuntimeError(f"repository creation failed with status {status}")
    return body.get("url") or f"{endpoint}/{repo_id}"


def publish(
    repo_dir,
    *,
    repo_id: str,
    token: str | None = None,
    private: bool = True,
    revision: str = DEFAULT_REVISION,
    commit_message: str = "Upload ULTRON checkpoint",
    endpoint: str = API,
    opener=None,
    log=print,
    dry_run: bool = False,
) -> dict:
    """Upload an already-built model folder to the Hub.

    Returns a summary dict. Without a token the upload is *skipped*, not failed:
    the built folder is still the deliverable, exactly like the GitHub release
    publisher. The token never appears in the summary or the log.
    """
    directory = Path(repo_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"model repository folder not found: {directory}")
    if not isinstance(repo_id, str) or not repo_id.strip() or " " in repo_id.strip():
        raise ValueError("repo_id must be a non-empty '<owner>/<name>' style identifier")
    repo_id = repo_id.strip().strip("/")
    files = sorted(path for path in directory.iterdir() if path.is_file())
    if not files:
        raise ValueError(f"{directory} contains no files to publish")
    for path in files:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"{path.name} exceeds the {MAX_FILE_BYTES} byte upload limit")

    summary = {
        "status": "pending",
        "repo_id": repo_id,
        "private": bool(private),
        "revision": revision,
        "repo_url": f"{endpoint}/{repo_id}",
        "files": [{"name": path.name, "bytes": path.stat().st_size} for path in files],
        "public_warning": None if private else PUBLIC_WARNING,
    }
    if dry_run:
        summary["status"] = "dry-run"
        return summary

    token = token or resolve_token()
    if not token:
        summary["status"] = "skipped"
        summary["reason"] = (
            "no Hugging Face token available; set "
            + " or ".join(TOKEN_ENV_NAMES)
            + " in the environment (or add it to Colab secrets) to publish"
        )
        log("Hugging Face publish skipped: " + summary["reason"])
        return summary

    opener = opener or urllib.request.build_opener()
    if not private:
        log(PUBLIC_WARNING)
    summary["repo_url"] = _create_repository(opener, repo_id, token, private, endpoint)

    handle, name = tempfile.mkstemp(prefix=".ultron-upload-", suffix=".multipart")
    os.close(handle)
    body_path = Path(name)
    try:
        content_type = _write_commit_body(directory, commit_message, body_path)
        size = body_path.stat().st_size
        with body_path.open("rb") as body:
            status, _ = _request(
                opener, "POST",
                f"{endpoint}/api/models/{repo_id}/commit/{revision}",
                token, data=body,
                headers={"Content-Type": content_type, "Content-Length": str(size)},
            )
    finally:
        body_path.unlink(missing_ok=True)
    if status not in (200, 201):
        raise RuntimeError(f"commit failed with status {status}")

    summary["uploaded"] = [{"name": path.name} for path in files]
    summary["status"] = "published"
    log(f"published {len(files)} file(s) to {repo_id}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and optionally publish a Hugging Face model repository "
                    "from a verified ULTRON checkpoint."
    )
    parser.add_argument("--checkpoint", required=True, help="path to the verified checkpoint")
    parser.add_argument("--out", required=True, help="folder to build the model repository in")
    parser.add_argument("--repo-id", default=None, help="'<owner>/<name>' on the Hub")
    parser.add_argument("--private", action="store_true", help="create a private repository")
    parser.add_argument("--publish", action="store_true", help="upload after building")
    parser.add_argument("--dry-run", action="store_true", help="build and describe, never upload")
    parser.add_argument("--force", action="store_true", help="write into a non-empty folder")
    parser.add_argument("--licence", default=LICENSE_ID)
    args = parser.parse_args(argv)

    try:
        report = build_model_repository(
            args.checkpoint, args.out, repo_id=args.repo_id,
            licence=args.licence, force=args.force,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
    if not args.publish:
        print("built only; pass --publish with a Hugging Face token in "
              + " or ".join(TOKEN_ENV_NAMES) + " to upload")
        return 0
    if not args.repo_id:
        print("error: --publish requires --repo-id")
        return 2
    result = publish(
        report["repo_dir"], repo_id=args.repo_id, private=args.private,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in ("published", "skipped", "dry-run") else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
