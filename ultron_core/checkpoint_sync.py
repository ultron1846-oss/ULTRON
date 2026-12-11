"""Crash-safe, SHA-256-verified resumable checkpoints and cloud/Drive sync.

Designed for legitimate single-account, single-session GPU training across
interruptible runtimes (Colab, Kaggle, Lightning AI, or rented cloud GPUs):

* Every snapshot writes weights, optimizer states (AdamW and/or Muon), LR
  schedulers, exact RNG state (Python, PyTorch CPU/CUDA, optional NumPy), and
  caller cursor/EMA/auxiliary state to a temporary file, fsyncs, verifies
  SHA-256 checksums, and atomically flips ``latest.json``.
* Backends sync verified snapshots to a persistent local folder (e.g. a single
  mounted Google Drive or Kaggle working directory) and/or a private Hugging
  Face Hub model repository using one token from the environment or notebook
  secret store. Tokens are never logged, printed, serialized, or returned.
* On resume, the manager selects the highest SHA-256-verified step across local
  and remote backends, rejecting corrupt or tampered downloads before touching
  ``latest.json``.
"""

from __future__ import annotations

import dataclasses as _dataclasses
import hashlib as _hashlib
import hmac as _hmac
import json as _json
import os as _os
import random as _random
import re as _re
import shutil as _shutil
import signal as _signal
import tempfile as _tempfile
import threading as _threading
import time as _time
import urllib.error as _urllib_error
import urllib.parse as _urllib_parse
import urllib.request as _urllib_request
import uuid as _uuid
from datetime import datetime as _datetime, timezone as _timezone
from pathlib import Path as _Path
from typing import Any as _Any, Callable as _Callable, Mapping as _Mapping, Sequence as _Sequence

import torch as _torch

SYNC_FORMAT_VERSION = 1
HF_API_ENDPOINT = "https://huggingface.co"
TOKEN_ENV_NAMES = ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACE_HUB_TOKEN")

_HEX64_RE = _re.compile(r"^[0-9a-f]{64}$")
_STEP_DIR_RE = _re.compile(r"^step-(\d{1,10})$")
_REPO_ID_RE = _re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_SAFE_FILENAME_RE = _re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_UPLOAD_BYTES = 20 * 1024 ** 3


class CheckpointIntegrityError(RuntimeError):
    """Raised when a resumable checkpoint fails SHA-256, schema, or fingerprint checks."""


@_dataclasses.dataclass(frozen=True)
class CheckpointSyncManifest:
    """Integrity manifest written beside each atomic ``step-NNNNNNN`` snapshot."""

    format_version: int
    run_id: str
    step: int
    total_steps: int
    config_name: str
    optimizer: str
    seed: int
    device_saved: str
    loss: float
    saved_at_utc: str
    host_tag: str
    config_fingerprint: str | None
    files: dict[str, dict[str, _Any]]

    def to_dict(self) -> dict[str, _Any]:
        return _dataclasses.asdict(self)


@_dataclasses.dataclass(frozen=True)
class SyncResult:
    """Outcome summary of one checkpoint sync pull/push call (never carries secrets)."""

    action: str  # "pushed" | "pulled" | "skipped" | "up_to_date"
    backend: str
    step: int | None
    files_transferred: int = 0
    bytes_transferred: int = 0
    verified: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, _Any]:
        return _dataclasses.asdict(self)


def _utc_now() -> str:
    return _datetime.now(_timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: _Path) -> str:
    digest = _hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_dir(directory: _Path) -> None:
    flags = _os.O_RDONLY | getattr(_os, "O_DIRECTORY", 0)
    try:
        fd = _os.open(directory, flags)
    except OSError:
        return
    try:
        _os.fsync(fd)
    except OSError:
        pass
    finally:
        _os.close(fd)


def _atomic_write_bytes(path: _Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = _tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = _Path(tmp_name)
    try:
        with _os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            _os.fsync(stream.fileno())
        tmp.chmod(0o644)
        _os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_json(path: _Path, payload: _Mapping[str, _Any]) -> None:
    encoded = (_json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _atomic_copy_file(src: _Path, dst: _Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = _tempfile.mkstemp(prefix="." + dst.name + ".", suffix=".tmp", dir=dst.parent)
    tmp = _Path(tmp_name)
    written = 0
    try:
        with src.open("rb") as fin, _os.fdopen(fd, "wb") as fout:
            while True:
                chunk = fin.read(1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
                written += len(chunk)
            fout.flush()
            _os.fsync(fout.fileno())
        tmp.chmod(0o644)
        _os.replace(tmp, dst)
        _fsync_dir(dst.parent)
        return written
    finally:
        tmp.unlink(missing_ok=True)


def _to_cpu_tree(obj: _Any) -> _Any:
    if isinstance(obj, _torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_tree(v) for v in obj)
    return obj


def _move_optimizer_state_to_param_devices(optimizer: _torch.optim.Optimizer) -> None:
    """Align restored optimizer tensor buffers with each parameter's current device."""
    for group in optimizer.param_groups:
        for param in group.get("params", ()):
            state = optimizer.state.get(param)
            if not isinstance(state, dict):
                continue
            target_dev = param.device
            for key, value in list(state.items()):
                if not isinstance(value, _torch.Tensor):
                    continue
                # PyTorch non-capturable AdamW keeps 0-D scalar 'step' on CPU.
                if key == "step" and value.ndim == 0 and not group.get("capturable", False):
                    state[key] = value.to(device="cpu")
                elif value.device != target_dev:
                    state[key] = value.to(device=target_dev)


def _capture_rng_state() -> dict[str, _Any]:
    np_state = None
    try:
        import numpy as _np  # type: ignore

        np_state = _np.random.get_state()
    except Exception:
        np_state = None
    cuda_states: list[_torch.Tensor] = []
    if _torch.cuda.is_available():
        try:
            cuda_states = [t.cpu().clone() for t in _torch.cuda.get_rng_state_all()]
        except Exception:
            cuda_states = []
    return {
        "python": _random.getstate(),
        "torch_cpu": _torch.random.get_rng_state().cpu().clone(),
        "torch_cuda": cuda_states,
        "numpy": np_state,
    }


def _restore_rng_state(state: _Mapping[str, _Any]) -> None:
    if not isinstance(state, _Mapping) or "python" not in state or "torch_cpu" not in state:
        raise CheckpointIntegrityError("checkpoint RNG state is missing required keys")
    _random.setstate(state["python"])
    cpu_state = state["torch_cpu"]
    if not isinstance(cpu_state, _torch.Tensor) or cpu_state.dtype != _torch.uint8:
        raise CheckpointIntegrityError("checkpoint torch_cpu RNG state is malformed")
    _torch.random.set_rng_state(cpu_state.cpu())
    cuda_states = state.get("torch_cuda") or []
    if (
        isinstance(cuda_states, list)
        and cuda_states
        and _torch.cuda.is_available()
        and len(cuda_states) == _torch.cuda.device_count()
        and all(isinstance(t, _torch.Tensor) and t.dtype == _torch.uint8 for t in cuda_states)
    ):
        _torch.cuda.set_rng_state_all([t.cpu() for t in cuda_states])
    np_state = state.get("numpy")
    if np_state is not None:
        try:
            import numpy as _np  # type: ignore

            _np.random.set_state(np_state)
        except Exception:
            pass


def _is_safe_filename(name: str) -> bool:
    if not isinstance(name, str) or not name or name in (".", ".."):
        return False
    if "/" in name or "\\" in name or ".." in name:
        return False
    return bool(_SAFE_FILENAME_RE.match(name))


def _is_safe_step_dirname(name: str) -> bool:
    return isinstance(name, str) and bool(_STEP_DIR_RE.fullmatch(name))


def _sanitize_text(text: str, secret: str | None) -> str:
    if secret:
        return text.replace(secret, "[REDACTED]")
    return text


def _normalize_prefix(prefix: str) -> str:
    cleaned = prefix.strip().strip("/")
    if not cleaned:
        return ""
    parts = cleaned.split("/")
    for part in parts:
        if not part or part in (".", "..") or not _SAFE_FILENAME_RE.match(part):
            raise ValueError(f"unsafe remote sync prefix segment: {part!r}")
    return "/".join(parts)


def detect_runtime_environment(env: _Mapping[str, str] | None = None) -> dict[str, _Any]:
    """Identify the current authorized execution environment (read-only)."""
    src = _os.environ if env is None else env
    if "KAGGLE_KERNEL_RUN_TYPE" in src or "KAGGLE_URL_BASE" in src:
        platform = "kaggle"
        default_sync = "/kaggle/working/ultron-resumable"
    elif "COLAB_RELEASE_TAG" in src or "COLAB_GPU" in src or _Path("/content/drive").exists():
        platform = "colab"
        default_sync = (
            "/content/drive/MyDrive/ULTRON/resumable"
            if _Path("/content/drive/MyDrive").is_dir()
            else "/content/ultron-resumable"
        )
    elif "LIGHTNING_CLOUD_PROJECT_ID" in src or "LIGHTNING_CLOUDSPACE_HOST" in src:
        platform = "lightning"
        default_sync = str(_Path.home() / "ultron-resumable")
    else:
        platform = "local"
        default_sync = str(_Path.home() / ".cache" / "ultron" / "resumable")
    cuda_available = bool(_torch.cuda.is_available())
    gpu_name = _torch.cuda.get_device_name(0) if cuda_available else None
    return {
        "platform": platform,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "default_sync_dir": default_sync,
    }


def resolve_hf_token(
    env: _Mapping[str, str] | None = None,
    *,
    userdata_getter: _Callable[[str], str | None] | None = None,
) -> str | None:
    """Resolve a single Hugging Face token from env or notebook secrets.

    Never reads tokens from interactive chat prompts, never prints them, and
    returns ``None`` when only blank values exist.
    """
    src = _os.environ if env is None else env
    for name in TOKEN_ENV_NAMES:
        val = (src.get(name) or "").strip()
        if val:
            return val
    if userdata_getter is not None:
        for name in TOKEN_ENV_NAMES:
            try:
                found = userdata_getter(name)
            except Exception:
                continue
            val = (found or "").strip()
            if val:
                return val
        return None
    if env is not None:
        return None
    # Single-session notebook secret store fallbacks (Colab or Kaggle)
    try:  # pragma: no cover - only inside Google Colab
        from google.colab import userdata as _colab_userdata  # type: ignore

        for name in TOKEN_ENV_NAMES:
            val = (_colab_userdata.get(name) or "").strip()
            if val:
                return val
    except Exception:
        pass
    try:  # pragma: no cover - only inside Kaggle
        from kaggle_secrets import UserSecretsClient as _KaggleSecrets  # type: ignore

        client = _KaggleSecrets()
        for name in TOKEN_ENV_NAMES:
            try:
                val = (client.get_secret(name) or "").strip()
            except Exception:
                continue
            if val:
                return val
    except Exception:
        pass
    return None


def verify_snapshot_dir(snapshot_dir: str | _Path) -> list[str]:
    """Return a list of integrity problems for one ``step-NNNNNNN`` folder (empty = valid)."""
    root = _Path(snapshot_dir)
    if not root.is_dir():
        return [f"snapshot directory missing: {root}"]
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return [f"manifest.json missing in {root}"]
    try:
        manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"manifest.json unreadable: {exc}"]
    if not isinstance(manifest, dict):
        return ["manifest.json must be a JSON object"]
    if manifest.get("format_version") != SYNC_FORMAT_VERSION:
        return [f"unsupported manifest format_version: {manifest.get('format_version')!r}"]
    step = manifest.get("step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return [f"invalid step in manifest: {step!r}"]
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return ["manifest.files must be a non-empty mapping"]
    if "state.pt" not in files:
        return ["manifest.files missing required entry 'state.pt'"]

    problems: list[str] = []
    resolved_root = root.resolve()
    for fname, meta in sorted(files.items()):
        if not _is_safe_filename(fname):
            problems.append(f"unsafe file path in manifest: {fname!r}")
            continue
        if not isinstance(meta, dict):
            problems.append(f"invalid metadata entry for {fname}")
            continue
        expected_hash = meta.get("sha256")
        expected_bytes = meta.get("bytes")
        if not isinstance(expected_hash, str) or not _HEX64_RE.fullmatch(expected_hash):
            problems.append(f"invalid sha256 digest in manifest for {fname}")
            continue
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            problems.append(f"invalid byte count in manifest for {fname}")
            continue
        fpath = root / fname
        if fpath.is_symlink():
            problems.append(f"unsafe symlink inside snapshot: {fname}")
            continue
        if not fpath.is_file():
            problems.append(f"missing snapshot file: {fname}")
            continue
        try:
            fpath.resolve().relative_to(resolved_root)
        except ValueError:
            problems.append(f"path escapes snapshot root: {fname}")
            continue
        actual_bytes = fpath.stat().st_size
        if actual_bytes != expected_bytes:
            problems.append(f"size mismatch for {fname}: expected {expected_bytes}, got {actual_bytes}")
            continue
        actual_hash = _sha256_file(fpath)
        if not _hmac.compare_digest(actual_hash, expected_hash):
            problems.append(f"sha256 mismatch for {fname}")
    return problems


def read_latest_pointer(directory: str | _Path) -> dict[str, _Any] | None:
    """Read and minimally validate ``latest.json`` inside ``directory`` (or ``None``)."""
    latest_path = _Path(directory) / "latest.json"
    if not latest_path.is_file():
        return None
    try:
        data = _json.loads(latest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("format_version") != SYNC_FORMAT_VERSION:
        return None
    step = data.get("step")
    snap_name = data.get("snapshot")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return None
    if not _is_safe_step_dirname(snap_name):
        return None
    return data


def _list_step_dirs_desc(directory: _Path) -> list[tuple[int, _Path]]:
    if not directory.is_dir():
        return []
    found: list[tuple[int, _Path]] = []
    for entry in directory.iterdir():
        if not entry.is_dir() or entry.is_symlink():
            continue
        m = _STEP_DIR_RE.fullmatch(entry.name)
        if m:
            found.append((int(m.group(1)), entry))
    found.sort(key=lambda item: item[0], reverse=True)
    return found


def _prune_old_snapshots(directory: _Path, keep_last: int, protected_name: str) -> None:
    if keep_last <= 0:
        return
    step_dirs = _list_step_dirs_desc(directory)
    kept = 0
    for _step, path in step_dirs:
        if path.name == protected_name:
            kept += 1
            continue
        if kept < keep_last:
            kept += 1
            continue
        _shutil.rmtree(path, ignore_errors=True)


def save_resumable_state(
    directory: str | _Path,
    *,
    step: int,
    total_steps: int,
    model: _torch.nn.Module,
    optimizers: _Mapping[str, _torch.optim.Optimizer] | None = None,
    lr_schedulers: _Mapping[str, _Any] | None = None,
    extra_state: _Mapping[str, _Any] | None = None,
    extra_files: _Mapping[str, str | _Path] | None = None,
    run_id: str = "default",
    config_name: str = "",
    optimizer_name: str = "",
    seed: int = 0,
    loss: float = 0.0,
    keep_last: int = 2,
    host_tag: str | None = None,
) -> _Path:
    """Atomically save a SHA-256-verified resumable training snapshot.

    Writes ``step-NNNNNNN/state.pt`` and ``step-NNNNNNN/manifest.json`` via
    fsynced temp files and flips ``latest.json`` last so mid-save crashes never
    damage the previous valid snapshot.
    """
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be a non-negative integer, got {step!r}")
    root = _Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    snap_name = f"step-{step:07d}"
    snap_dir = root / snap_name
    stage_dir = _Path(_tempfile.mkdtemp(prefix=f".{snap_name}.", suffix=".stage", dir=root))

    try:
        device_saved = "cpu"
        for p in model.parameters():
            device_saved = str(p.device)
            break

        opt_states = {
            name: _to_cpu_tree(opt.state_dict())
            for name, opt in sorted((optimizers or {}).items())
            if opt is not None
        }
        sched_states = {
            name: _to_cpu_tree(sched.state_dict())
            for name, sched in sorted((lr_schedulers or {}).items())
            if sched is not None
        }
        extra_cpu = _to_cpu_tree(dict(extra_state or {}))
        fingerprint = extra_cpu.get("config_fingerprint")
        if fingerprint is not None and not isinstance(fingerprint, str):
            fingerprint = str(fingerprint)

        payload = {
            "format_version": SYNC_FORMAT_VERSION,
            "run_id": str(run_id),
            "step": int(step),
            "total_steps": int(total_steps),
            "config_name": str(config_name),
            "optimizer": str(optimizer_name),
            "seed": int(seed),
            "loss": float(loss),
            "saved_at_utc": _utc_now(),
            "device_saved": device_saved,
            "model_state_dict": _to_cpu_tree(model.state_dict()),
            "optimizer_state_dicts": opt_states,
            "scheduler_state_dicts": sched_states,
            "rng_state": _capture_rng_state(),
            "extra_state": extra_cpu,
        }

        state_path = stage_dir / "state.pt"
        with state_path.open("wb") as stream:
            _torch.save(payload, stream)
            stream.flush()
            _os.fsync(stream.fileno())
        state_path.chmod(0o644)

        file_entries: dict[str, dict[str, _Any]] = {
            "state.pt": {
                "sha256": _sha256_file(state_path),
                "bytes": state_path.stat().st_size,
            }
        }
        for fname, src_path in sorted((extra_files or {}).items()):
            if not _is_safe_filename(fname) or fname in ("state.pt", "manifest.json"):
                raise ValueError(f"invalid extra snapshot filename: {fname!r}")
            src = _Path(src_path)
            if not src.is_file():
                raise FileNotFoundError(f"extra snapshot file missing: {src}")
            dst = stage_dir / fname
            nbytes = _atomic_copy_file(src, dst)
            file_entries[fname] = {"sha256": _sha256_file(dst), "bytes": nbytes}

        resolved_host = host_tag or detect_runtime_environment()["platform"]
        manifest = CheckpointSyncManifest(
            format_version=SYNC_FORMAT_VERSION,
            run_id=str(run_id),
            step=int(step),
            total_steps=int(total_steps),
            config_name=str(config_name),
            optimizer=str(optimizer_name),
            seed=int(seed),
            device_saved=device_saved,
            loss=float(loss),
            saved_at_utc=payload["saved_at_utc"],
            host_tag=str(resolved_host),
            config_fingerprint=fingerprint,
            files=file_entries,
        )
        _atomic_write_json(stage_dir / "manifest.json", manifest.to_dict())

        # Swap staged snapshot into final step-NNNNNNN path cleanly
        if snap_dir.exists():
            old_dir = root / f".{snap_name}.{_uuid.uuid4().hex[:8]}.old"
            _os.replace(snap_dir, old_dir)
            try:
                _os.replace(stage_dir, snap_dir)
            finally:
                _shutil.rmtree(old_dir, ignore_errors=True)
        else:
            _os.replace(stage_dir, snap_dir)
        _fsync_dir(root)

        # Flip latest.json ONLY after snapshot contents and manifest are durable
        pointer = {
            "format_version": SYNC_FORMAT_VERSION,
            "run_id": str(run_id),
            "step": int(step),
            "total_steps": int(total_steps),
            "snapshot": snap_name,
            "manifest_sha256": _sha256_file(snap_dir / "manifest.json"),
            "config_fingerprint": fingerprint,
            "loss": float(loss),
            "saved_at_utc": payload["saved_at_utc"],
            "host_tag": str(resolved_host),
        }
        _atomic_write_json(root / "latest.json", pointer)
        _prune_old_snapshots(root, keep_last=keep_last, protected_name=snap_name)
        return snap_dir
    finally:
        if stage_dir.exists():
            _shutil.rmtree(stage_dir, ignore_errors=True)


def load_resumable_state(
    directory: str | _Path,
    *,
    model: _torch.nn.Module | None = None,
    optimizers: _Mapping[str, _torch.optim.Optimizer] | None = None,
    lr_schedulers: _Mapping[str, _Any] | None = None,
    map_location: str | _torch.device = "cpu",
    restore_rng: bool = True,
    step: int | None = None,
    expected_fingerprint: str | None = None,
    fallback_to_previous: bool = False,
) -> dict[str, _Any]:
    """Verify SHA-256 digests and restore a resumable training snapshot.

    Refuses corrupt/truncated/tampered snapshots before calling ``torch.load``.
    When ``fallback_to_previous=True`` and the newest snapshot is corrupt, scans
    older ``step-*`` snapshots in descending order and restores the newest valid one.
    """
    root = _Path(directory)
    candidates: list[_Path] = []
    if step is not None:
        candidates.append(root / f"step-{int(step):07d}")
    else:
        pointer = read_latest_pointer(root)
        if pointer is not None:
            candidates.append(root / pointer["snapshot"])
        if fallback_to_previous or not candidates:
            for _s, path in _list_step_dirs_desc(root):
                if path not in candidates:
                    candidates.append(path)

    if not candidates:
        raise FileNotFoundError(f"no resumable checkpoints found in {root}")

    last_error = "no valid snapshot found"
    chosen: _Path | None = None
    for cand in candidates:
        problems = verify_snapshot_dir(cand)
        if not problems:
            chosen = cand
            break
        last_error = f"{cand.name}: " + "; ".join(problems)
        if not fallback_to_previous or step is not None:
            raise CheckpointIntegrityError(f"checkpoint integrity verification failed ({last_error})")

    if chosen is None:
        raise CheckpointIntegrityError(f"all candidate checkpoints failed integrity checks ({last_error})")

    manifest = _json.loads((chosen / "manifest.json").read_text(encoding="utf-8"))
    if expected_fingerprint is not None:
        actual_fp = manifest.get("config_fingerprint")
        if actual_fp != expected_fingerprint:
            raise CheckpointIntegrityError(
                f"checkpoint config_fingerprint mismatch: expected {expected_fingerprint!r}, got {actual_fp!r}"
            )

    # Safe: state.pt passed strict manifest SHA-256 + byte-length verification above.
    payload = _torch.load(chosen / "state.pt", map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != SYNC_FORMAT_VERSION:
        raise CheckpointIntegrityError(f"malformed payload format in {chosen / 'state.pt'}")

    if model is not None:
        # load_state_dict copies tensors in-place, preserving cross-layer parameter aliasing.
        model.load_state_dict(payload["model_state_dict"], strict=True)

    saved_opts = payload.get("optimizer_state_dicts") or {}
    if optimizers:
        for name, opt in optimizers.items():
            if opt is None:
                continue
            if name not in saved_opts:
                raise CheckpointIntegrityError(f"missing optimizer state {name!r} in {chosen.name}")
            opt.load_state_dict(saved_opts[name])
            _move_optimizer_state_to_param_devices(opt)

    saved_scheds = payload.get("scheduler_state_dicts") or {}
    if lr_schedulers:
        for name, sched in lr_schedulers.items():
            if sched is None:
                continue
            if name not in saved_scheds:
                raise CheckpointIntegrityError(f"missing scheduler state {name!r} in {chosen.name}")
            sched.load_state_dict(saved_scheds[name])

    if restore_rng:
        _restore_rng_state(payload.get("rng_state", {}))

    return {
        "step": int(payload["step"]),
        "total_steps": int(payload.get("total_steps", 0)),
        "run_id": payload.get("run_id", "default"),
        "config_name": payload.get("config_name", ""),
        "optimizer": payload.get("optimizer", ""),
        "seed": int(payload.get("seed", 0)),
        "loss": float(payload.get("loss", 0.0)),
        "saved_at_utc": payload.get("saved_at_utc", ""),
        "snapshot_dir": str(chosen),
        "manifest": manifest,
        "extra_state": payload.get("extra_state") or {},
        "map_location": str(map_location),
    }


def local_latest_verified_step(directory: str | _Path) -> int | None:
    """Return the step of the active verified ``latest.json`` snapshot, or ``None``."""
    root = _Path(directory)
    pointer = read_latest_pointer(root)
    if pointer is None:
        return None
    snap_dir = root / pointer["snapshot"]
    if verify_snapshot_dir(snap_dir):
        return None
    return int(pointer["step"])


class CheckpointSyncBackend:
    """Abstract base for single-account persistent checkpoint sync backends."""

    name: str = "base"

    def remote_latest(self) -> dict[str, _Any] | None:
        raise NotImplementedError

    def push(self, local_dir: str | _Path, *, force: bool = False) -> SyncResult:
        raise NotImplementedError

    def pull(self, local_dir: str | _Path, *, force: bool = False) -> SyncResult:
        raise NotImplementedError


class LocalDirSyncBackend(CheckpointSyncBackend):
    """Sync verified snapshots to a mounted folder (Google Drive, Kaggle, NFS, disk)."""

    name = "local_dir"

    def __init__(self, remote_dir: str | _Path, *, keep_last: int = 2) -> None:
        self.remote_dir = _Path(remote_dir)
        self.keep_last = int(keep_last)

    def remote_latest(self) -> dict[str, _Any] | None:
        return read_latest_pointer(self.remote_dir)

    def push(self, local_dir: str | _Path, *, force: bool = False) -> SyncResult:
        src_root = _Path(local_dir)
        pointer = read_latest_pointer(src_root)
        if pointer is None:
            return SyncResult("skipped", self.name, None, reason="no local latest.json snapshot")
        snap_name = pointer["snapshot"]
        step = int(pointer["step"])
        src_snap = src_root / snap_name
        problems = verify_snapshot_dir(src_snap)
        if problems:
            return SyncResult("skipped", self.name, step, reason="local snapshot invalid: " + problems[0])

        remote_ptr = self.remote_latest()
        if remote_ptr is not None and not force:
            r_step = int(remote_ptr["step"])
            if r_step > step:
                return SyncResult(
                    "skipped",
                    self.name,
                    step,
                    reason=f"remote has newer step {r_step} > local {step}",
                )
            if r_step == step and not verify_snapshot_dir(self.remote_dir / remote_ptr["snapshot"]):
                return SyncResult("up_to_date", self.name, step, verified=True)

        self.remote_dir.mkdir(parents=True, exist_ok=True)
        stage_dir = _Path(_tempfile.mkdtemp(prefix=f".{snap_name}.", suffix=".stage", dir=self.remote_dir))
        total_bytes = 0
        file_count = 0
        try:
            manifest = _json.loads((src_snap / "manifest.json").read_text(encoding="utf-8"))
            for fname in sorted(manifest["files"]):
                total_bytes += _atomic_copy_file(src_snap / fname, stage_dir / fname)
                file_count += 1
            total_bytes += _atomic_copy_file(src_snap / "manifest.json", stage_dir / "manifest.json")
            file_count += 1
            stage_problems = verify_snapshot_dir(stage_dir)
            if stage_problems:
                return SyncResult(
                    "skipped", self.name, step, reason="staged copy failed integrity: " + stage_problems[0]
                )
            dst_snap = self.remote_dir / snap_name
            if dst_snap.exists():
                old = self.remote_dir / f".{snap_name}.{_uuid.uuid4().hex[:8]}.old"
                _os.replace(dst_snap, old)
                try:
                    _os.replace(stage_dir, dst_snap)
                finally:
                    _shutil.rmtree(old, ignore_errors=True)
            else:
                _os.replace(stage_dir, dst_snap)
            _fsync_dir(self.remote_dir)
            _atomic_write_json(self.remote_dir / "latest.json", pointer)
            _prune_old_snapshots(self.remote_dir, keep_last=self.keep_last, protected_name=snap_name)
            return SyncResult("pushed", self.name, step, file_count, total_bytes, verified=True)
        finally:
            if stage_dir.exists():
                _shutil.rmtree(stage_dir, ignore_errors=True)

    def pull(self, local_dir: str | _Path, *, force: bool = False) -> SyncResult:
        dst_root = _Path(local_dir)
        remote_ptr = self.remote_latest()
        if remote_ptr is None:
            return SyncResult("skipped", self.name, None, reason="no remote checkpoint found")
        snap_name = remote_ptr["snapshot"]
        r_step = int(remote_ptr["step"])
        l_step = local_latest_verified_step(dst_root)
        if not force and l_step is not None and l_step >= r_step:
            return SyncResult("up_to_date", self.name, l_step, verified=True)

        remote_snap = self.remote_dir / snap_name
        problems = verify_snapshot_dir(remote_snap)
        if problems:
            return SyncResult("skipped", self.name, r_step, reason="remote snapshot corrupt: " + problems[0])

        dst_root.mkdir(parents=True, exist_ok=True)
        stage_dir = _Path(_tempfile.mkdtemp(prefix=f".{snap_name}.", suffix=".pull", dir=dst_root))
        total_bytes = 0
        file_count = 0
        try:
            manifest = _json.loads((remote_snap / "manifest.json").read_text(encoding="utf-8"))
            for fname in sorted(manifest["files"]):
                total_bytes += _atomic_copy_file(remote_snap / fname, stage_dir / fname)
                file_count += 1
            total_bytes += _atomic_copy_file(remote_snap / "manifest.json", stage_dir / "manifest.json")
            file_count += 1
            if verify_snapshot_dir(stage_dir):
                return SyncResult("skipped", self.name, r_step, reason="pulled snapshot failed sha256 check")
            dst_snap = dst_root / snap_name
            if dst_snap.exists():
                old = dst_root / f".{snap_name}.{_uuid.uuid4().hex[:8]}.old"
                _os.replace(dst_snap, old)
                try:
                    _os.replace(stage_dir, dst_snap)
                finally:
                    _shutil.rmtree(old, ignore_errors=True)
            else:
                _os.replace(stage_dir, dst_snap)
            _fsync_dir(dst_root)
            _atomic_write_json(dst_root / "latest.json", remote_ptr)
            return SyncResult("pulled", self.name, r_step, file_count, total_bytes, verified=True)
        finally:
            if stage_dir.exists():
                _shutil.rmtree(stage_dir, ignore_errors=True)


class HuggingFaceSyncBackend(CheckpointSyncBackend):
    """Sync verified snapshots to a single (private-by-default) Hugging Face Hub repo.

    Uses pure-stdlib streaming HTTP multipart commits so it requires zero extra
    packages beyond Python + PyTorch. Accepts one token from env or notebook
    secrets and never logs, prints, or returns it.
    """

    name = "huggingface"

    def __init__(
        self,
        repo_id: str,
        *,
        prefix: str = "checkpoints",
        revision: str = "main",
        private: bool = True,
        token: str | None = None,
        env: _Mapping[str, str] | None = None,
        endpoint: str = HF_API_ENDPOINT,
        opener: _Any = None,
        timeout: float = 600.0,
        log: _Callable[[str], None] | None = None,
    ) -> None:
        cleaned = (repo_id or "").strip().strip("/")
        if not _REPO_ID_RE.fullmatch(cleaned):
            raise ValueError(f"repo_id must be '<owner>/<name>' with safe characters, got {repo_id!r}")
        self.repo_id = cleaned
        self.prefix = _normalize_prefix(prefix)
        self.revision = (revision or "main").strip()
        if not _SAFE_FILENAME_RE.fullmatch(self.revision):
            raise ValueError(f"unsafe revision: {revision!r}")
        self.private = bool(private)
        self._explicit_token = token
        self._env = env
        self.endpoint = endpoint.rstrip("/")
        self._opener = opener
        self.timeout = float(timeout)
        self._log = log or (lambda _msg: None)

    def _get_token(self) -> str | None:
        if self._explicit_token is not None:
            tok = self._explicit_token.strip()
            return tok or None
        return resolve_hf_token(env=self._env)

    def _remote_path(self, *parts: str) -> str:
        joined = "/".join(p.strip("/") for p in parts if p)
        return f"{self.prefix}/{joined}" if self.prefix else joined

    def _http_opener(self) -> _Any:
        return self._opener if self._opener is not None else _urllib_request.build_opener()

    def _api_request(
        self,
        method: str,
        url: str,
        token: str | None,
        *,
        data: _Any = None,
        headers: _Mapping[str, str] | None = None,
    ) -> tuple[int, bytes]:
        req = _urllib_request.Request(url, data=data, method=method)
        if token:
            req.add_header("Authorization", "Bearer " + token)
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with self._http_opener().open(req, timeout=self.timeout) as resp:
                return int(getattr(resp, "status", 200)), resp.read()
        except _urllib_error.HTTPError as exc:
            if exc.code in (404, 409):
                return int(exc.code), b""
            raise RuntimeError(
                _sanitize_text(f"Hugging Face HTTP {exc.code} during {method} {url}", token)
            ) from None
        except Exception as exc:
            raise RuntimeError(_sanitize_text(f"Hugging Face request failed: {exc}", token)) from None

    def _download_to_file(self, rel_path: str, dst: _Path, token: str | None) -> int | None:
        quoted = _urllib_parse.quote(rel_path, safe="/")
        url = f"{self.endpoint}/{self.repo_id}/resolve/{self.revision}/{quoted}"
        req = _urllib_request.Request(url, method="GET")
        if token:
            req.add_header("Authorization", "Bearer " + token)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = _tempfile.mkstemp(prefix="." + dst.name + ".", suffix=".dl", dir=dst.parent)
        tmp = _Path(tmp_name)
        written = 0
        try:
            with self._http_opener().open(req, timeout=self.timeout) as resp, _os.fdopen(fd, "wb") as fout:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fout.write(chunk)
                    written += len(chunk)
                fout.flush()
                _os.fsync(fout.fileno())
            tmp.chmod(0o644)
            _os.replace(tmp, dst)
            return written
        except _urllib_error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise RuntimeError(
                _sanitize_text(f"Hugging Face download HTTP {exc.code} for {rel_path}", token)
            ) from None
        finally:
            tmp.unlink(missing_ok=True)

    def _ensure_repo(self, token: str) -> None:
        owner, _, name = self.repo_id.rpartition("/")
        payload: dict[str, _Any] = {
            "name": name,
            "type": "model",
            "private": self.private,
            "exist_ok": True,
        }
        if owner:
            payload["organization"] = owner
        status, _body = self._api_request(
            "POST",
            f"{self.endpoint}/api/repos/create",
            token,
            data=_json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        if status not in (200, 201, 409):
            raise RuntimeError(f"Hugging Face repo creation returned HTTP {status}")

    def _write_multipart_commit(
        self,
        uploads: _Sequence[tuple[str, _Path]],
        commit_message: str,
        destination: _Path,
    ) -> tuple[str, int]:
        boundary = "----ultron-sync-" + _uuid.uuid4().hex
        lines = [_json.dumps({"key": "header", "value": {"summary": commit_message, "description": ""}})]
        for rel_path, _local in uploads:
            lines.append(_json.dumps({"key": "file", "value": {"path": rel_path}}))
        header_bytes = ("\n".join(lines) + "\n").encode("utf-8")

        raw_bytes = 0
        with destination.open("wb") as out:
            out.write(f"--{boundary}\r\n".encode("utf-8"))
            out.write(b'Content-Disposition: form-data; name="header"; filename="header.ndjson"\r\n')
            out.write(b"Content-Type: application/octet-stream\r\n\r\n")
            out.write(header_bytes)
            out.write(b"\r\n")
            for rel_path, local_path in uploads:
                size = local_path.stat().st_size
                if size > _MAX_UPLOAD_BYTES:
                    raise ValueError(f"{local_path.name} exceeds {_MAX_UPLOAD_BYTES} byte upload limit")
                raw_bytes += size
                out.write(f"--{boundary}\r\n".encode("utf-8"))
                out.write(
                    f'Content-Disposition: form-data; name="file"; filename="{local_path.name}"\r\n'.encode("utf-8")
                )
                out.write(b"Content-Type: application/octet-stream\r\n\r\n")
                with local_path.open("rb") as fin:
                    while True:
                        chunk = fin.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                out.write(b"\r\n")
            out.write(f"--{boundary}--\r\n".encode("utf-8"))
        return f"multipart/form-data; boundary={boundary}", raw_bytes

    def remote_latest(self) -> dict[str, _Any] | None:
        token = self._get_token()
        rel = self._remote_path("latest.json")
        quoted = _urllib_parse.quote(rel, safe="/")
        url = f"{self.endpoint}/{self.repo_id}/resolve/{self.revision}/{quoted}"
        try:
            status, body = self._api_request("GET", url, token)
        except RuntimeError:
            return None
        if status != 200 or not body:
            return None
        try:
            data = _json.loads(body.decode("utf-8"))
        except ValueError:
            return None
        if (
            not isinstance(data, dict)
            or data.get("format_version") != SYNC_FORMAT_VERSION
            or isinstance(data.get("step"), bool)
            or not isinstance(data.get("step"), int)
            or not _is_safe_step_dirname(data.get("snapshot"))
        ):
            return None
        return data

    def push(self, local_dir: str | _Path, *, force: bool = False) -> SyncResult:
        token = self._get_token()
        if not token:
            reason = "no Hugging Face token found in " + "/".join(TOKEN_ENV_NAMES)
            self._log("HF sync push skipped: " + reason)
            return SyncResult("skipped", self.name, None, reason=reason)

        src_root = _Path(local_dir)
        pointer = read_latest_pointer(src_root)
        if pointer is None:
            return SyncResult("skipped", self.name, None, reason="no local latest.json snapshot")
        snap_name = pointer["snapshot"]
        step = int(pointer["step"])
        src_snap = src_root / snap_name
        problems = verify_snapshot_dir(src_snap)
        if problems:
            return SyncResult("skipped", self.name, step, reason="local snapshot invalid: " + problems[0])

        remote_ptr = self.remote_latest()
        if remote_ptr is not None and not force:
            r_step = int(remote_ptr["step"])
            if r_step > step:
                return SyncResult("skipped", self.name, step, reason=f"remote has newer step {r_step} > {step}")
            if r_step == step and remote_ptr.get("manifest_sha256") == pointer.get("manifest_sha256"):
                return SyncResult("up_to_date", self.name, step, verified=True)

        self._ensure_repo(token)
        manifest = _json.loads((src_snap / "manifest.json").read_text(encoding="utf-8"))
        uploads: list[tuple[str, _Path]] = []
        for fname in sorted(manifest["files"]):
            uploads.append((self._remote_path(snap_name, fname), src_snap / fname))
        uploads.append((self._remote_path(snap_name, "manifest.json"), src_snap / "manifest.json"))
        uploads.append((self._remote_path("latest.json"), src_root / "latest.json"))

        fd, tmp_name = _tempfile.mkstemp(prefix=".ultron-hf-commit-", suffix=".multipart")
        _os.close(fd)
        body_path = _Path(tmp_name)
        try:
            ctype, raw_bytes = self._write_multipart_commit(
                uploads,
                f"Sync ULTRON checkpoint {snap_name} (step {step})",
                body_path,
            )
            body_size = body_path.stat().st_size
            with body_path.open("rb") as stream:
                status, _resp = self._api_request(
                    "POST",
                    f"{self.endpoint}/api/models/{self.repo_id}/commit/{self.revision}",
                    token,
                    data=stream,
                    headers={"Content-Type": ctype, "Content-Length": str(body_size)},
                )
        finally:
            body_path.unlink(missing_ok=True)
        if status not in (200, 201):
            raise RuntimeError(f"Hugging Face commit failed with HTTP {status}")

        self._log(f"HF sync pushed {snap_name} ({len(uploads)} files, {raw_bytes:,} B) -> {self.repo_id}")
        return SyncResult("pushed", self.name, step, len(uploads), raw_bytes, verified=True)

    def push_export_dir(self, export_dir: str | _Path, *, remote_subdir: str = "", commit_message: str = "Publish final ULTRON weights") -> SyncResult:
        """Upload an exported final ``model.safetensors`` folder to the same repo."""
        token = self._get_token()
        if not token:
            return SyncResult("skipped", self.name, None, reason="no Hugging Face token available")
        root = _Path(export_dir)
        files = sorted(p for p in root.iterdir() if p.is_file() and _is_safe_filename(p.name))
        if not files:
            return SyncResult("skipped", self.name, None, reason=f"no files in {root}")
        self._ensure_repo(token)
        sub = _normalize_prefix(remote_subdir)
        uploads = [(f"{sub}/{p.name}" if sub else p.name, p) for p in files]
        fd, tmp_name = _tempfile.mkstemp(prefix=".ultron-hf-export-", suffix=".multipart")
        _os.close(fd)
        body_path = _Path(tmp_name)
        try:
            ctype, raw_bytes = self._write_multipart_commit(uploads, commit_message, body_path)
            body_size = body_path.stat().st_size
            with body_path.open("rb") as stream:
                status, _resp = self._api_request(
                    "POST",
                    f"{self.endpoint}/api/models/{self.repo_id}/commit/{self.revision}",
                    token,
                    data=stream,
                    headers={"Content-Type": ctype, "Content-Length": str(body_size)},
                )
        finally:
            body_path.unlink(missing_ok=True)
        if status not in (200, 201):
            raise RuntimeError(f"Hugging Face export commit failed with HTTP {status}")
        self._log(f"HF published {len(uploads)} export file(s) ({raw_bytes:,} B) -> {self.repo_id}")
        return SyncResult("pushed", self.name, None, len(uploads), raw_bytes, verified=True)

    def pull(self, local_dir: str | _Path, *, force: bool = False) -> SyncResult:
        token = self._get_token()
        remote_ptr = self.remote_latest()
        if remote_ptr is None:
            return SyncResult("skipped", self.name, None, reason="no remote latest.json found")
        snap_name = remote_ptr["snapshot"]
        r_step = int(remote_ptr["step"])
        dst_root = _Path(local_dir)
        l_step = local_latest_verified_step(dst_root)
        if not force and l_step is not None and l_step >= r_step:
            return SyncResult("up_to_date", self.name, l_step, verified=True)

        dst_root.mkdir(parents=True, exist_ok=True)
        stage_dir = _Path(_tempfile.mkdtemp(prefix=f".{snap_name}.", suffix=".hfpull", dir=dst_root))
        total_bytes = 0
        file_count = 0
        try:
            m_bytes = self._download_to_file(
                self._remote_path(snap_name, "manifest.json"),
                stage_dir / "manifest.json",
                token,
            )
            if m_bytes is None:
                return SyncResult("skipped", self.name, r_step, reason="remote manifest.json missing")
            total_bytes += m_bytes
            file_count += 1
            expected_mhash = remote_ptr.get("manifest_sha256")
            if isinstance(expected_mhash, str) and _HEX64_RE.fullmatch(expected_mhash):
                if not _hmac.compare_digest(_sha256_file(stage_dir / "manifest.json"), expected_mhash):
                    return SyncResult("skipped", self.name, r_step, reason="remote manifest.json sha256 mismatch")
            manifest = _json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
            files = manifest.get("files")
            if not isinstance(files, dict) or not files:
                return SyncResult("skipped", self.name, r_step, reason="remote manifest files empty")
            for fname in sorted(files):
                if not _is_safe_filename(fname):
                    return SyncResult("skipped", self.name, r_step, reason=f"unsafe remote file name: {fname!r}")
                got = self._download_to_file(self._remote_path(snap_name, fname), stage_dir / fname, token)
                if got is None:
                    return SyncResult("skipped", self.name, r_step, reason=f"remote file missing: {fname}")
                total_bytes += got
                file_count += 1
            problems = verify_snapshot_dir(stage_dir)
            if problems:
                return SyncResult("skipped", self.name, r_step, reason="downloaded snapshot corrupt: " + problems[0])
            dst_snap = dst_root / snap_name
            if dst_snap.exists():
                old = dst_root / f".{snap_name}.{_uuid.uuid4().hex[:8]}.old"
                _os.replace(dst_snap, old)
                try:
                    _os.replace(stage_dir, dst_snap)
                finally:
                    _shutil.rmtree(old, ignore_errors=True)
            else:
                _os.replace(stage_dir, dst_snap)
            _fsync_dir(dst_root)
            _atomic_write_json(dst_root / "latest.json", remote_ptr)
            self._log(f"HF sync pulled {snap_name} ({file_count} files, {total_bytes:,} B) <- {self.repo_id}")
            return SyncResult("pulled", self.name, r_step, file_count, total_bytes, verified=True)
        finally:
            if stage_dir.exists():
                _shutil.rmtree(stage_dir, ignore_errors=True)


class CheckpointSyncManager:
    """Coordinate step/time periodic saves and highest-verified-step sync across backends."""

    def __init__(
        self,
        local_dir: str | _Path,
        *,
        backends: _Sequence[CheckpointSyncBackend] = (),
        save_every_steps: int = 0,
        save_every_seconds: float = 0.0,
        log: _Callable[[str], None] | None = None,
    ) -> None:
        self.local_dir = _Path(local_dir)
        self.backends: list[CheckpointSyncBackend] = list(backends)
        self.save_every_steps = max(0, int(save_every_steps))
        self.save_every_seconds = max(0.0, float(save_every_seconds))
        self._log = log or (lambda _msg: None)
        self._last_saved_step = 0
        self._last_saved_mono = _time.monotonic()
        self.events: list[dict[str, _Any]] = []
        self._stop_event = _threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def install_stop_signal_handlers(self) -> None:
        """Catch SIGTERM/SIGINT so preempted sessions save & push before exiting."""

        def _handle(_signum: int, _frame: _Any) -> None:
            self._stop_event.set()

        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(_signal, sig_name, None)
            if sig is not None:
                try:
                    _signal.signal(sig, _handle)
                except (ValueError, OSError):
                    pass

    def mark_saved(self, *, step: int, now_monotonic: float | None = None) -> None:
        self._last_saved_step = int(step)
        self._last_saved_mono = _time.monotonic() if now_monotonic is None else float(now_monotonic)

    def should_save(self, *, step: int, now_monotonic: float | None = None) -> bool:
        if step <= self._last_saved_step:
            return False
        if self.save_every_steps > 0 and (step - self._last_saved_step) >= self.save_every_steps:
            return True
        now = _time.monotonic() if now_monotonic is None else float(now_monotonic)
        if self.save_every_seconds > 0.0 and (now - self._last_saved_mono) >= self.save_every_seconds:
            return True
        return False

    def pull_latest(self, *, force: bool = False) -> SyncResult:
        """Pull the highest verified checkpoint step across all configured backends."""
        local_step = local_latest_verified_step(self.local_dir)
        if not self.backends:
            res = SyncResult(
                "up_to_date" if local_step is not None else "skipped",
                "local_only",
                local_step,
                verified=local_step is not None,
                reason=None if local_step is not None else "no sync backends configured",
            )
            self.events.append(res.to_dict())
            return res

        ranked: list[tuple[int, CheckpointSyncBackend]] = []
        for backend in self.backends:
            try:
                ptr = backend.remote_latest()
            except Exception as exc:
                self._log(f"sync probe warning ({backend.name}): {exc}")
                continue
            if ptr is not None:
                ranked.append((int(ptr["step"]), backend))
        ranked.sort(key=lambda item: item[0], reverse=True)

        if not ranked:
            res = SyncResult(
                "up_to_date" if local_step is not None else "skipped",
                ",".join(b.name for b in self.backends),
                local_step,
                verified=local_step is not None,
                reason=None if local_step is not None else "no remote checkpoint found",
            )
            self.events.append(res.to_dict())
            return res

        last_skip: SyncResult | None = None
        for r_step, backend in ranked:
            if not force and local_step is not None and local_step >= r_step:
                res = SyncResult("up_to_date", backend.name, local_step, verified=True)
                self.events.append(res.to_dict())
                return res
            try:
                res = backend.pull(self.local_dir, force=force)
            except Exception as exc:
                res = SyncResult("skipped", backend.name, r_step, reason=str(exc))
            self.events.append(res.to_dict())
            if res.action in ("pulled", "up_to_date"):
                return res
            last_skip = res

        return last_skip or SyncResult("skipped", "none", local_step, reason="all remote candidates failed")

    def push_latest(self, *, force: bool = False) -> list[SyncResult]:
        """Push the newest verified local snapshot to every configured backend."""
        results: list[SyncResult] = []
        for backend in self.backends:
            try:
                res = backend.push(self.local_dir, force=force)
            except Exception as exc:
                res = SyncResult("skipped", backend.name, None, reason=str(exc))
            self.events.append(res.to_dict())
            results.append(res)
        return results

    def status(self) -> dict[str, _Any]:
        """Return a secret-free status snapshot across local and remote backends."""
        local_ptr = read_latest_pointer(self.local_dir)
        local_valid = local_latest_verified_step(self.local_dir)
        remotes: list[dict[str, _Any]] = []
        for backend in self.backends:
            ptr = backend.remote_latest()
            remotes.append({
                "backend": backend.name,
                "step": int(ptr["step"]) if ptr else None,
                "snapshot": ptr["snapshot"] if ptr else None,
                "saved_at_utc": ptr.get("saved_at_utc") if ptr else None,
            })
        return {
            "local_dir": str(self.local_dir),
            "local_step": local_valid,
            "local_snapshot": local_ptr["snapshot"] if local_ptr else None,
            "local_verified": local_valid is not None,
            "remotes": remotes,
        }


def check_resume_equivalence(
    *,
    work_dir: str | _Path,
    config_name: str = "loop",
    optimizer_name: str = "muon",
    prompt_style_version: int = 2,
    total_steps: int = 6,
    split_step: int = 3,
    batch_size: int = 4,
    train_per_family: int = 2,
    seed: int = 42,
    dtype: str = "int8",
    **train_kwargs: _Any,
) -> dict[str, _Any]:
    """Prove uninterrupted training == interrupt -> push -> wipe -> pull -> resume."""
    from safetensors.torch import load_file as _load_safetensors
    from .math16_weights import train_math16_weights as _train_math16

    if not (0 < split_step < total_steps):
        raise ValueError(f"split_step ({split_step}) must satisfy 0 < split_step < total_steps ({total_steps})")

    root = _Path(work_dir)
    if root.exists():
        _shutil.rmtree(root)
    base_out = root / "baseline"
    res_out = root / "resumed"
    ckpt_a = root / "session_a_ckpt"
    ckpt_b = root / "session_b_ckpt"
    remote_sync = root / "remote_sync"

    common = dict(
        config_name=config_name,
        optimizer_name=optimizer_name,
        prompt_style_version=prompt_style_version,
        steps=total_steps,
        batch_size=batch_size,
        train_per_family=train_per_family,
        eval_numbers_per_family=1,
        eval_phrasings_per_family=1,
        eval_limit=2,
        max_new_tokens=8,
        seed=seed,
        dtype=dtype,
        skip_eval=True,
        **train_kwargs,
    )

    # 1. Uninterrupted reference run (0 -> total_steps)
    ref_report = _train_math16(out_dir=base_out, **common)

    # 2. Session A: train 0 -> split_step, save & push to remote sync backend, then wipe local
    backend = LocalDirSyncBackend(remote_sync, keep_last=2)
    mgr_a = CheckpointSyncManager(ckpt_a, backends=[backend], save_every_steps=split_step)
    part_a = _train_math16(
        out_dir=res_out,
        checkpoint_dir=ckpt_a,
        resume=True,
        max_session_steps=split_step,
        sync_manager=mgr_a,
        **common,
    )
    _shutil.rmtree(ckpt_a, ignore_errors=True)

    # 3. Session B: brand-new empty directory pulls verified snapshot and resumes split_step -> total_steps
    mgr_b = CheckpointSyncManager(ckpt_b, backends=[backend], save_every_steps=total_steps)
    part_b = _train_math16(
        out_dir=res_out,
        checkpoint_dir=ckpt_b,
        resume=True,
        sync_manager=mgr_b,
        **common,
    )

    ref_tensors = _load_safetensors(str(base_out / "model.safetensors"), device="cpu")
    res_tensors = _load_safetensors(str(res_out / "model.safetensors"), device="cpu")
    if set(ref_tensors) != set(res_tensors):
        raise RuntimeError("baseline and resumed safetensors keys differ")
    max_w_diff = 0.0
    for key in ref_tensors:
        diff = float((ref_tensors[key].float() - res_tensors[key].float()).abs().max().item())
        if diff > max_w_diff:
            max_w_diff = diff

    ref_losses = [row["loss"] for row in ref_report.get("loss_history", [])]
    res_losses = [row["loss"] for row in part_b.get("loss_history", [])]
    max_loss_diff = abs(float(ref_report["final_loss"]) - float(part_b["final_loss"]))
    for a, b in zip(ref_losses, res_losses):
        max_loss_diff = max(max_loss_diff, abs(float(a) - float(b)))

    pulled_events = [e for e in mgr_b.events if e.get("action") == "pulled"]
    pulled_step = int(pulled_events[0]["step"]) if pulled_events else 0
    total_problems = int(ref_report.get("checksum_problems", 0)) + int(part_b.get("checksum_problems", 0))

    return {
        "config_name": config_name,
        "optimizer": optimizer_name,
        "dtype": dtype,
        "total_steps": int(total_steps),
        "split_step": int(split_step),
        "session_a_paused": bool(part_a.get("paused", False)),
        "session_a_step": int(part_a.get("completed_step", 0)),
        "pulled_step": pulled_step,
        "resumed_from_step": int(part_b.get("resumed_from_step", 0)),
        "completed_step": int(part_b.get("completed_step", 0)),
        "baseline_final_loss": float(ref_report["final_loss"]),
        "resumed_final_loss": float(part_b["final_loss"]),
        "max_loss_diff": float(max_loss_diff),
        "max_weight_diff": float(max_w_diff),
        "checksum_problems": total_problems,
        "tokens_seen_match": int(ref_report["tokens_seen"]) == int(part_b["tokens_seen"]),
        "exact_match": bool(
            max_w_diff == 0.0
            and max_loss_diff == 0.0
            and total_problems == 0
            and pulled_step == split_step
            and int(part_b.get("resumed_from_step", 0)) == split_step
            and int(ref_report["tokens_seen"]) == int(part_b["tokens_seen"])
        ),
    }


__all__ = [
    "CheckpointIntegrityError",
    "CheckpointSyncBackend",
    "CheckpointSyncManager",
    "CheckpointSyncManifest",
    "HF_API_ENDPOINT",
    "HuggingFaceSyncBackend",
    "LocalDirSyncBackend",
    "SYNC_FORMAT_VERSION",
    "SyncResult",
    "TOKEN_ENV_NAMES",
    "check_resume_equivalence",
    "detect_runtime_environment",
    "load_resumable_state",
    "local_latest_verified_step",
    "read_latest_pointer",
    "resolve_hf_token",
    "save_resumable_state",
    "verify_snapshot_dir",
]
