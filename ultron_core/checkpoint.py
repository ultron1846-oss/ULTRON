from __future__ import annotations
import copy, hashlib, hmac, json, os, random, shutil, tempfile
from pathlib import Path
import torch
from .config import NeuroSparseConfig
from .math_tokenizer import TOKENIZER_VERSION
from .data_state import validate_training_data_state

_FORMAT_VERSION = 5

def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _fsync_directory(directory: Path) -> None:
    """Persist a completed os.replace() rename across power loss (POSIX).

    File contents are fsynced before rename; fsyncing the parent directory
    makes the rename itself durable. Unsupported filesystems are tolerated.
    """
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _manifest(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")

def _metadata_path(path: Path) -> Path:
    return Path(str(path) + ".metadata.json")


def _atomic_write_json(path: Path, payload: dict) -> None:
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)

def _backup(path: Path) -> Path:
    return Path(str(path) + ".bak")

def _valid_pair(path: Path, manifest: Path) -> bool:
    try:
        fields = manifest.read_text(encoding="utf-8").split()
        return bool(fields and len(fields[0]) == 64
                    and all(ch in "0123456789abcdef" for ch in fields[0])
                    and hmac.compare_digest(fields[0], _digest(path)))
    except OSError:
        return False

def _atomic_copy(source: Path, destination: Path) -> None:
    fd, name = tempfile.mkstemp(prefix="." + destination.name + ".", suffix=".tmp", dir=destination.parent)
    temporary = Path(name)
    try:
        with source.open("rb") as src, os.fdopen(fd, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    finally:
        temporary.unlink(missing_ok=True)

def _capture_rng() -> dict:
    return {"python": random.getstate(), "torch_cpu": torch.random.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def _restore_rng(state: dict) -> None:
    if not isinstance(state, dict) or not {"python", "torch_cpu", "torch_cuda"} <= set(state):
        raise ValueError("checkpoint RNG state is malformed")
    random.setstate(state["python"])
    cpu = state["torch_cpu"]
    if not isinstance(cpu, torch.Tensor) or cpu.dtype != torch.uint8:
        raise ValueError("checkpoint CPU RNG state is malformed")
    torch.random.set_rng_state(cpu.cpu())
    cuda = state["torch_cuda"]
    if not isinstance(cuda, list) or any(not isinstance(x, torch.Tensor) for x in cuda):
        raise ValueError("checkpoint CUDA RNG state is malformed")
    if cuda:
        if not torch.cuda.is_available() or len(cuda) != torch.cuda.device_count():
            raise ValueError("checkpoint CUDA RNG state does not match available devices")
        torch.cuda.set_rng_state_all(cuda)


def _normalize_saved_config(config: dict) -> dict:
    """Interpret pre-tokenizer-version checkpoint configs as tokenizer v1."""
    if not isinstance(config, dict):
        return config
    normalized = dict(config)
    normalized.setdefault("tokenizer_version", TOKENIZER_VERSION)
    version = normalized["tokenizer_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != TOKENIZER_VERSION:
        raise ValueError("checkpoint config tokenizer version is unsupported")
    return normalized

def _validate_model_state(model: torch.nn.Module, model_state: dict) -> None:
    expected = model.state_dict()
    if model_state.keys() != expected.keys():
        missing = sorted(map(str, set(expected) - set(model_state)))
        unexpected = sorted(map(str, set(model_state) - set(expected)))
        raise ValueError(f"checkpoint model state keys do not match (missing={missing}, unexpected={unexpected})")
    for name, target in expected.items():
        actual = model_state[name]
        if not isinstance(target, torch.Tensor) or not isinstance(actual, torch.Tensor):
            raise ValueError(f"checkpoint model state entry {name!r} must be a tensor")
        if actual.shape != target.shape:
            raise ValueError(f"checkpoint model state tensor {name!r} has shape {tuple(actual.shape)}; expected {tuple(target.shape)}")
        if actual.layout != target.layout:
            raise ValueError(f"checkpoint model state tensor {name!r} has layout {actual.layout}; expected {target.layout}")
        if actual.dtype != target.dtype:
            raise ValueError(f"checkpoint model state tensor {name!r} has dtype {actual.dtype}; expected {target.dtype}")

def _validate_training_settings(settings: dict | None) -> dict | None:
    if settings is None:
        return None
    if not isinstance(settings, dict):
        raise TypeError("training_settings must be a dictionary or None")
    allowed = {"precision", "seed", "gradient_accumulation_steps", "deterministic", "profile_performance", "activation_checkpointing"}
    if set(settings) - allowed:
        raise ValueError("training_settings contains unsupported fields")
    precision = settings.get("precision", "fp32")
    if precision not in ("fp32", "bf16"):
        raise ValueError("training_settings precision must be fp32 or bf16")
    seed = settings.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63):
        raise ValueError("training_settings seed is invalid")
    accumulation = settings.get("gradient_accumulation_steps")
    if accumulation is not None and (isinstance(accumulation, bool) or not isinstance(accumulation, int) or not 1 <= accumulation <= 128):
        raise ValueError("training_settings gradient_accumulation_steps is invalid")
    for name in ("deterministic", "profile_performance", "activation_checkpointing"):
        if name in settings and not isinstance(settings[name], bool):
            raise TypeError(f"training_settings {name} must be boolean")
    return copy.deepcopy(settings)


def _validate_data_state_hash_binding(data_state: dict | None, dataset_hash: str | None) -> None:
    """Reject cursor/sampler hashes that are not bound to the checkpoint dataset."""
    if data_state is None:
        return

    cursor_hash = data_state.get("dataset_manifest_sha256")
    if cursor_hash is not None:
        if (not isinstance(cursor_hash, str) or len(cursor_hash) != 64
                or any(char not in "0123456789abcdef" for char in cursor_hash)):
            raise ValueError("checkpoint data_state dataset manifest hash is malformed")
        if dataset_hash is None or not hmac.compare_digest(cursor_hash, dataset_hash):
            raise ValueError("checkpoint data_state dataset manifest hash does not match checkpoint")

    sampler_state = data_state.get("sampler_state")
    if sampler_state is not None:
        if not isinstance(sampler_state, dict):
            raise ValueError("checkpoint sampler state is malformed")
        sampler_hash = sampler_state.get("dataset_manifest_sha256")
        if (not isinstance(sampler_hash, str) or len(sampler_hash) != 64
                or any(char not in "0123456789abcdef" for char in sampler_hash)):
            raise ValueError("checkpoint sampler dataset manifest hash is malformed")
        if dataset_hash is None or not hmac.compare_digest(sampler_hash, dataset_hash):
            raise ValueError("checkpoint sampler dataset manifest hash does not match checkpoint")



def _validate_checkpoint_data_state_contract(
    data_state: dict | None, dataset_hash: str | None
) -> dict | None:
    """Validate new-format resumable cursors before checkpoint serialization/restoration.

    Older checkpoints without a complete sampler cursor remain readable. New
    cursor metadata must carry its batch size and be internally consistent with
    the checkpoint's dataset hash, seed, split size, and accumulation setting.
    """
    if data_state is None:
        return None
    if not isinstance(data_state, dict):
        raise TypeError("data_state must be a dictionary or None")
    split_hash = data_state.get("split_manifest_sha256")
    if split_hash is not None and (
        not isinstance(split_hash, str) or len(split_hash) != 64
        or any(char not in "0123456789abcdef" for char in split_hash)
    ):
        raise ValueError("data_state split manifest hash is malformed")
    sampler_state = data_state.get("sampler_state")
    if sampler_state is None or "batch_size" not in data_state:
        return copy.deepcopy(data_state)
    if dataset_hash is None:
        raise ValueError("resumable data_state requires a dataset manifest SHA-256")
    return validate_training_data_state(
        data_state,
        dataset_manifest_sha256=dataset_hash,
        dataset_size=data_state.get("dataset_size"),
        batch_size=data_state.get("batch_size"),
        seed=data_state.get("seed"),
        gradient_accumulation_steps=data_state.get("gradient_accumulation_steps"),
        split_manifest_sha256=split_hash,
    )



def save_checkpoint(path, model: torch.nn.Module, config: NeuroSparseConfig,
                   optimizer=None, step: int = 0, scheduler=None, data_state=None,
                   dataset_manifest_sha256=None, training_settings=None,
                   split_manifest_sha256=None):
    if not isinstance(config, NeuroSparseConfig):
        raise TypeError("config must be a NeuroSparseConfig")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    model_config = getattr(model, "config", None)
    if model_config is not None and model_config.to_dict() != config.to_dict():
        raise ValueError("checkpoint config does not match model config")
    if data_state is not None and not isinstance(data_state, dict):
        raise TypeError("data_state must be a dictionary or None")
    if data_state is not None and dataset_manifest_sha256 is None:
        raise ValueError("data_state requires a dataset manifest SHA-256")
    cursor_training_settings = (
        data_state.get("training_settings") if isinstance(data_state, dict) else None
    )
    cursor_split_hash = (
        data_state.get("split_manifest_sha256") if isinstance(data_state, dict) else None
    )
    if split_manifest_sha256 is None:
        split_manifest_sha256 = cursor_split_hash
    if split_manifest_sha256 is not None and (
        not isinstance(split_manifest_sha256, str) or len(split_manifest_sha256) != 64
        or any(char not in "0123456789abcdef" for char in split_manifest_sha256)
    ):
        raise ValueError("split_manifest_sha256 must be a lowercase SHA-256 hex digest")
    if cursor_split_hash is not None and cursor_split_hash != split_manifest_sha256:
        raise ValueError("top-level and data_state split manifest hashes must match")
    if split_manifest_sha256 is not None and data_state is not None and cursor_split_hash != split_manifest_sha256:
        raise ValueError("split-bound checkpoint data_state must include split_manifest_sha256")
    if training_settings is None:
        training_settings = cursor_training_settings
    training_settings = _validate_training_settings(training_settings)
    cursor_training_settings = _validate_training_settings(cursor_training_settings)
    if (training_settings is not None and cursor_training_settings is not None
            and training_settings != cursor_training_settings):
        raise ValueError("top-level and data_state training_settings must match")
    if dataset_manifest_sha256 is not None and (
            not isinstance(dataset_manifest_sha256, str) or len(dataset_manifest_sha256) != 64
            or any(char not in "0123456789abcdef" for char in dataset_manifest_sha256)):
        raise ValueError("dataset_manifest_sha256 must be a lowercase SHA-256 hex digest")
    _validate_data_state_hash_binding(data_state, dataset_manifest_sha256)
    data_state = _validate_checkpoint_data_state_contract(data_state, dataset_manifest_sha256)
    if scheduler is not None and not hasattr(scheduler, "state_dict"):
        raise TypeError("scheduler must provide state_dict")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(target)
    backup_path, backup_manifest = _backup(target), _backup(manifest)
    metadata_path = _metadata_path(target)
    backup_metadata = _backup(metadata_path)
    # Remove temp residue left by a previous save that died before its
    # finally-block ran (SIGKILL/OOM). Single-writer checkpointing: no other
    # save of this path can be in flight here.
    for pattern in (f".{target.name}.*.tmp", f".{manifest.name}.*.tmp",
                    f".{metadata_path.name}.*.tmp"):
        for stale in target.parent.glob(pattern):
            try:
                stale.unlink()
            except OSError:
                pass
    if _valid_pair(target, manifest):
        _atomic_copy(target, backup_path)
        _atomic_copy(manifest, backup_manifest)
        if metadata_path.is_file():
            _atomic_copy(metadata_path, backup_metadata)
    payload = {
        "format_version": _FORMAT_VERSION, "config": config.to_dict(),
        "model": model.state_dict(), "step": step,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": _capture_rng(), "data_state": data_state,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "training_settings": training_settings,
    }
    fd, name = tempfile.mkstemp(prefix="." + target.name + ".", suffix=".tmp", dir=target.parent)
    temporary = Path(name)
    manifest_temporary = None
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        digest = _digest(temporary)
        os.replace(temporary, target)
        _fsync_directory(target.parent)
        manifest_fd, manifest_name = tempfile.mkstemp(prefix="." + manifest.name + ".", suffix=".tmp", dir=target.parent)
        manifest_temporary = Path(manifest_name)
        with os.fdopen(manifest_fd, "w", encoding="utf-8") as stream:
            stream.write(digest + "  " + target.name + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(manifest_temporary, manifest)
        _fsync_directory(target.parent)
        _atomic_write_json(metadata_path, {
            "schema_version": 1,
            "checkpoint_sha256": digest,
            "format_version": _FORMAT_VERSION,
            "step": step,
            "config": config.to_dict(),
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "split_manifest_sha256": split_manifest_sha256,
            "data_state": data_state,
            "training_settings": training_settings,
            "optimizer_state_present": optimizer is not None,
            "scheduler_state_present": scheduler is not None,
            "rng_state_present": True,
        })
        return {"path": str(target), "sha256": digest, "step": step}
    finally:
        temporary.unlink(missing_ok=True)
        if manifest_temporary is not None:
            manifest_temporary.unlink(missing_ok=True)


def inspect_checkpoint_resume_metadata(
    path,
    *,
    expected_dataset_manifest_sha256: str,
    expected_dataset_size: int,
    expected_batch_size: int,
    expected_seed: int,
    expected_gradient_accumulation_steps: int,
    expected_config: dict | None = None,
    expected_split_manifest_sha256: str | None = None,
) -> dict:
    """Return a metadata-only resume compatibility report without torch.load.

    The JSON sidecar is advisory. It is bound to the checkpoint bytes by SHA-256;
    actual restore must still use load_checkpoint and revalidate the payload.
    """
    target = Path(path)
    blockers = []
    try:
        metadata = json.loads(_metadata_path(target).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {
            "compatible": False,
            "blockers": ["checkpoint metadata sidecar is missing or invalid"],
            "metadata_only": True,
            "checkpoint_deserialized": False,
            "weights_loaded": False,
        }
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        blockers.append("checkpoint metadata schema is unsupported")
        metadata = metadata if isinstance(metadata, dict) else {}
    try:
        manifest_fields = _manifest(target).read_text(encoding="utf-8").split()
        actual_digest = _digest(target)
        if not manifest_fields or not hmac.compare_digest(manifest_fields[0], actual_digest):
            blockers.append("checkpoint integrity manifest does not match checkpoint bytes")
        if metadata.get("checkpoint_sha256") != actual_digest:
            blockers.append("metadata sidecar is not bound to the current checkpoint bytes")
    except OSError:
        blockers.append("checkpoint or integrity manifest is missing")
    if metadata.get("dataset_manifest_sha256") != expected_dataset_manifest_sha256:
        blockers.append("checkpoint dataset hash does not match expected dataset")
    saved_split_hash = metadata.get("split_manifest_sha256")
    if saved_split_hash is None and isinstance(metadata.get("data_state"), dict):
        saved_split_hash = metadata["data_state"].get("split_manifest_sha256")
    if expected_split_manifest_sha256 is not None and (
        not isinstance(expected_split_manifest_sha256, str)
        or len(expected_split_manifest_sha256) != 64
        or any(char not in "0123456789abcdef" for char in expected_split_manifest_sha256)
    ):
        blockers.append("expected split manifest hash is malformed")
    if saved_split_hash is not None and expected_split_manifest_sha256 is None:
        blockers.append("expected split manifest hash is required for this checkpoint")
    elif expected_split_manifest_sha256 is not None and saved_split_hash != expected_split_manifest_sha256:
        blockers.append("checkpoint split manifest hash does not match expected split")
    try:
        saved_config = _normalize_saved_config(metadata.get("config", {}))
    except ValueError:
        saved_config = {}
        blockers.append("checkpoint config tokenizer version is unsupported")
    try:
        normalized_expected_config = (
            _normalize_saved_config(expected_config) if expected_config is not None else None
        )
    except ValueError:
        normalized_expected_config = None
        blockers.append("requested config tokenizer version is unsupported")
    if normalized_expected_config is not None and saved_config != normalized_expected_config:
        blockers.append("checkpoint model config does not match requested config")
    if not metadata.get("optimizer_state_present"):
        blockers.append("checkpoint has no optimizer state for resume")
    if not metadata.get("rng_state_present"):
        blockers.append("checkpoint has no RNG state for resume")
    data_state = metadata.get("data_state")
    try:
        validate_training_data_state(
            data_state,
            dataset_manifest_sha256=expected_dataset_manifest_sha256,
            dataset_size=expected_dataset_size,
            batch_size=expected_batch_size,
            seed=expected_seed,
            gradient_accumulation_steps=expected_gradient_accumulation_steps,
            split_manifest_sha256=expected_split_manifest_sha256,
        )
    except (TypeError, ValueError) as exc:
        blockers.append("checkpoint data cursor is incompatible: " + str(exc))
    settings = metadata.get("training_settings")
    if isinstance(settings, dict):
        if settings.get("seed", expected_seed) != expected_seed:
            blockers.append("checkpoint training seed does not match")
        if settings.get("gradient_accumulation_steps", expected_gradient_accumulation_steps) != expected_gradient_accumulation_steps:
            blockers.append("checkpoint gradient accumulation setting does not match")
    return {
        "compatible": not blockers,
        "blockers": blockers,
        "step": metadata.get("step"),
        "format_version": metadata.get("format_version"),
        "dataset_manifest_sha256": metadata.get("dataset_manifest_sha256"),
        "split_manifest_sha256": saved_split_hash,
        "split_manifest_hash_verified": (
            expected_split_manifest_sha256 is not None
            and saved_split_hash == expected_split_manifest_sha256
        ),
        "metadata_only": True,
        "checkpoint_deserialized": False,
        "weights_loaded": False,
    }



def load_checkpoint(path, model: torch.nn.Module, optimizer=None, map_location="cpu",
                   scheduler=None, restore_rng: bool = True,
                   expected_dataset_manifest_sha256=None,
                   expected_split_manifest_sha256=None):
    target = Path(path)
    manifest = _manifest(target)
    backup_path, backup_manifest = _backup(target), _backup(_manifest(target))
    if _valid_pair(target, manifest):
        source = target
    elif _valid_pair(backup_path, backup_manifest):
        source = backup_path
    else:
        if not target.is_file() and not backup_path.is_file():
            raise FileNotFoundError("checkpoint/manifest missing")
        raise ValueError("checkpoint and backup integrity verification failed")
    payload = torch.load(source, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a mapping")
    version = payload.get("format_version")
    if version not in (2, 3, 4, _FORMAT_VERSION):
        raise ValueError("unsupported checkpoint format")
    saved_config, model_state, step = payload.get("config"), payload.get("model"), payload.get("step")
    if not isinstance(saved_config, dict) or not isinstance(model_state, dict):
        raise ValueError("checkpoint config/model state is malformed")
    saved_config = _normalize_saved_config(saved_config)
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("checkpoint step must be a non-negative integer")
    model_config = getattr(model, "config", None)
    if model_config is not None and model_config.to_dict() != saved_config:
        raise ValueError("checkpoint config does not match target model config")
    _validate_model_state(model, model_state)
    opt_state = payload.get("optimizer")
    if optimizer is not None and opt_state is None:
        raise ValueError("checkpoint does not contain optimizer state")
    if opt_state is not None and not isinstance(opt_state, dict):
        raise ValueError("checkpoint optimizer state is malformed")
    sched_state = payload.get("scheduler")
    if scheduler is not None and not isinstance(sched_state, dict):
        raise ValueError("checkpoint does not contain scheduler state")
    if sched_state is not None and not isinstance(sched_state, dict):
        raise ValueError("checkpoint scheduler state is malformed")
    data_state = payload.get("data_state")
    if data_state is not None and not isinstance(data_state, dict):
        raise ValueError("checkpoint data state is malformed")
    training_settings = _validate_training_settings(payload.get("training_settings"))
    cursor_training_settings = (
        data_state.get("training_settings") if isinstance(data_state, dict) else None
    )
    cursor_training_settings = _validate_training_settings(cursor_training_settings)
    if (training_settings is not None and cursor_training_settings is not None
            and training_settings != cursor_training_settings):
        raise ValueError("checkpoint training_settings metadata is inconsistent")
    if training_settings is None:
        training_settings = cursor_training_settings
    dataset_hash = payload.get("dataset_manifest_sha256")
    if dataset_hash is not None and (
            not isinstance(dataset_hash, str) or len(dataset_hash) != 64
            or any(char not in "0123456789abcdef" for char in dataset_hash)):
        raise ValueError("checkpoint dataset manifest hash is malformed")
    _validate_data_state_hash_binding(data_state, dataset_hash)
    data_state = _validate_checkpoint_data_state_contract(data_state, dataset_hash)
    split_hash = payload.get("split_manifest_sha256")
    cursor_split_hash = (
        data_state.get("split_manifest_sha256") if isinstance(data_state, dict) else None
    )
    if split_hash is None:
        split_hash = cursor_split_hash
    elif data_state is not None and cursor_split_hash is None:
        raise ValueError("checkpoint data_state split manifest hash is missing")
    elif cursor_split_hash is not None and split_hash != cursor_split_hash:
        raise ValueError("checkpoint split manifest metadata is inconsistent")
    if split_hash is not None and (
        not isinstance(split_hash, str) or len(split_hash) != 64
        or any(char not in "0123456789abcdef" for char in split_hash)
    ):
        raise ValueError("checkpoint split manifest hash is malformed")
    if expected_split_manifest_sha256 is not None and (
        not isinstance(expected_split_manifest_sha256, str)
        or len(expected_split_manifest_sha256) != 64
        or any(char not in "0123456789abcdef" for char in expected_split_manifest_sha256)
    ):
        raise ValueError("expected_split_manifest_sha256 must be a lowercase SHA-256 hex digest")
    if split_hash is not None and expected_split_manifest_sha256 is None:
        raise ValueError("expected split manifest hash is required to restore a split-bound checkpoint")
    if expected_split_manifest_sha256 is not None:
        if split_hash is None or not hmac.compare_digest(split_hash, expected_split_manifest_sha256):
            raise ValueError("checkpoint split manifest hash does not match expected split")
    split_manifest_hash_verified = expected_split_manifest_sha256 is not None and split_hash == expected_split_manifest_sha256
    if expected_dataset_manifest_sha256 is not None and (
            not isinstance(expected_dataset_manifest_sha256, str)
            or len(expected_dataset_manifest_sha256) != 64
            or any(char not in "0123456789abcdef" for char in expected_dataset_manifest_sha256)):
        raise ValueError("expected_dataset_manifest_sha256 must be a lowercase SHA-256 hex digest")
    if data_state is not None and expected_dataset_manifest_sha256 is None:
        raise ValueError("expected dataset manifest hash is required to restore a data cursor")
    dataset_hash_verified = False
    if expected_dataset_manifest_sha256 is not None:
        if dataset_hash is None:
            raise ValueError("checkpoint has no dataset manifest hash for expected dataset")
        if not hmac.compare_digest(dataset_hash, expected_dataset_manifest_sha256):
            raise ValueError("checkpoint dataset manifest hash does not match expected dataset")
        dataset_hash_verified = True
    rng_state = payload.get("rng")
    if restore_rng and version >= 3 and not isinstance(rng_state, dict):
        raise ValueError("checkpoint RNG state is missing")
    model_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt_before = copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
    sched_before = copy.deepcopy(scheduler.state_dict()) if scheduler is not None else None
    rng_before = _capture_rng() if restore_rng else None
    try:
        if optimizer is not None:
            optimizer.load_state_dict(opt_state)
        if scheduler is not None:
            scheduler.load_state_dict(sched_state)
        model.load_state_dict(model_state)
        if restore_rng and version >= 3:
            _restore_rng(rng_state)
    except Exception:
        model.load_state_dict(model_before)
        if optimizer is not None:
            optimizer.load_state_dict(opt_before)
        if scheduler is not None:
            scheduler.load_state_dict(sched_before)
        if restore_rng and rng_before is not None:
            _restore_rng(rng_before)
        raise
    return {"step": step, "config": saved_config, "sha256": _digest(source),
            "source_path": str(source), "data_state": data_state,
            "dataset_manifest_sha256": dataset_hash,
            "split_manifest_sha256": split_hash,
            "split_manifest_hash_verified": split_manifest_hash_verified,
            "format_version": version,
            "rng_restored": bool(restore_rng and version >= 3),
            "dataset_hash_verified": dataset_hash_verified,
            "optimizer_state_present": opt_state is not None,
            "optimizer_restored": bool(optimizer is not None and opt_state is not None),
            "scheduler_state_present": sched_state is not None,
            "scheduler_restored": bool(scheduler is not None and sched_state is not None),
            "training_settings": training_settings}
