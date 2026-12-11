"""Multi-mirror pretrained weight downloader, cache, and native safetensors importer.

Supports Apache-2.0 open-weight models in ``qwen2`` (Qwen2.5-Math, Qwen2.5),
``qwen3`` (Qwen3 dense), and ``llama`` (Llama-3, SmolLM2) formats using safe
``.safetensors`` containers only (pickled ``.bin``/``.pkl`` weights are rejected).

To guarantee reliable loading from any network (local laptop, Google Colab, CI, or
restricted sandboxes that only reach ``github.com``), :func:`ensure_weights` checks a
persistent local cache first and then fails over automatically across:

1. ``github_release`` — owner-mirrored release on ``ultron1846-oss/ULTRON`` (handles
   split ``.partNNN`` files under GitHub's 2 GiB release asset cap + SHA-256).
2. ``huggingface`` — canonical Hugging Face Hub repository.
3. ``modelscope`` — official Alibaba first-party mirror.
4. ``kaggle`` — official Kaggle Models mirror (Google CDN).

Optional local quantized serving via Ollama (``http://127.0.0.1:11434``) is exposed
through :class:`OllamaClient`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from .attention import KVCache, RMSNorm, RotaryEmbedding, SwiGLU
from .lm import LMConfig, UltronLM

DEFAULT_GITHUB_REPO = "ultron1846-oss/ULTRON"
DEFAULT_PRESET = "qwen2.5-math-1.5b"
DEFAULT_STEM_PRESET = "qwen3-1.7b"
DEFAULT_NATIVE_PRESET = "ultron-math16-native"
DEFAULT_SPLIT_BYTES = 1_900_000_000  # strictly under GitHub Releases' 2 GiB cap
DEFAULT_MIRROR_ORDER: tuple[str, ...] = (
    "github_release",
    "huggingface",
    "modelscope",
    "kaggle",
)

SUPPORTED_MODEL_TYPES: tuple[str, ...] = ("qwen2", "qwen3", "llama")

_PICKLE_SUFFIXES = (".bin", ".pkl", ".pickle", ".pt", ".pth", ".ckpt")
_PART_PATTERN = re.compile(r"^(.+)\.part(\d{3,})$")
_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_USER_AGENT = "ultron-pretrained-loader/1.0"
_REQUIRED_CONFIG_FILES = ("config.json",)
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
_OPTIONAL_META_FILES = ("generation_config.json", "LICENSE", "README.md", "CHECKSUMS.sha256")


class PretrainedError(RuntimeError):
    """Raised when downloading, verifying, or loading pretrained weights fails."""


@dataclass(frozen=True)
class MirrorEndpoint:
    """One upstream website/mirror capable of serving a model preset."""

    kind: str
    label: str
    url: str
    identifier: str
    notes: str = ""


@dataclass(frozen=True)
class ModelPreset:
    """Curated open-weight model preset with verified multi-mirror locations."""

    name: str
    display_name: str
    repo_id: str
    architecture: str
    params_billions: float
    domains: str
    approx_bf16_gb: float
    approx_q4_gb: float
    context_length: int
    license: str
    math_benchmark_note: str
    release_tag: str
    ollama_tag: str
    mirrors: tuple[MirrorEndpoint, ...]
    recommended_for: str

    def mirror_by_kind(self, kind: str) -> MirrorEndpoint | None:
        for mirror in self.mirrors:
            if mirror.kind == kind:
                return mirror
        return None


def _build_preset(
    *,
    name: str,
    display_name: str,
    repo_id: str,
    architecture: str,
    params_billions: float,
    domains: str,
    approx_bf16_gb: float,
    approx_q4_gb: float,
    context_length: int,
    math_benchmark_note: str,
    kaggle_slug: str,
    ollama_tag: str,
    recommended_for: str,
    github_repo: str = DEFAULT_GITHUB_REPO,
) -> ModelPreset:
    release_tag = f"pretrained-{name}"
    mirrors = (
        MirrorEndpoint(
            kind="github_release",
            label="GitHub Releases (owner mirror)",
            url=f"https://github.com/{github_repo}/releases/tag/{release_tag}",
            identifier=f"{github_repo}@{release_tag}",
            notes="Owner-mirrored via .github/workflows/mirror-pretrained-weights.yml; works even behind HF-blocking firewalls.",
        ),
        MirrorEndpoint(
            kind="huggingface",
            label="Hugging Face Hub",
            url=f"https://huggingface.co/{repo_id}",
            identifier=repo_id,
            notes="Canonical upstream safetensors repository.",
        ),
        MirrorEndpoint(
            kind="modelscope",
            label="ModelScope (official Alibaba mirror)",
            url=f"https://modelscope.cn/models/{repo_id}",
            identifier=repo_id,
            notes="Official first-party Qwen mirror; use when huggingface.co is unavailable or throttled.",
        ),
        MirrorEndpoint(
            kind="kaggle",
            label="Kaggle Models (Google CDN mirror)",
            url=f"https://www.kaggle.com/models/{kaggle_slug}",
            identifier=kaggle_slug,
            notes="Official Kaggle Models distribution via kagglehub.",
        ),
    )
    return ModelPreset(
        name=name,
        display_name=display_name,
        repo_id=repo_id,
        architecture=architecture,
        params_billions=params_billions,
        domains=domains,
        approx_bf16_gb=approx_bf16_gb,
        approx_q4_gb=approx_q4_gb,
        context_length=context_length,
        license="Apache-2.0",
        math_benchmark_note=math_benchmark_note,
        release_tag=release_tag,
        ollama_tag=ollama_tag,
        mirrors=mirrors,
        recommended_for=recommended_for,
    )


MODEL_CATALOG: dict[str, ModelPreset] = {
    p.name: p
    for p in (
        _build_preset(
            name="qwen2.5-math-1.5b",
            display_name="Qwen2.5-Math-1.5B-Instruct",
            repo_id="Qwen/Qwen2.5-Math-1.5B-Instruct",
            architecture="qwen2",
            params_billions=1.54,
            domains="mathematics",
            approx_bf16_gb=3.1,
            approx_q4_gb=1.1,
            context_length=4096,
            math_benchmark_note="MATH ~75.8% CoT / ~79.9% TIR, GSM8K 84.8% (Apache-2.0)",
            kaggle_slug="qwen-lm/qwen2.5-math/transformers/1.5b-instruct",
            ollama_tag="mightykatun/qwen2.5-math:1.5b",
            recommended_for="Default Mathematics-first specialist for laptops and free Colab GPUs.",
        ),
        _build_preset(
            name="qwen2.5-math-7b",
            display_name="Qwen2.5-Math-7B-Instruct",
            repo_id="Qwen/Qwen2.5-Math-7B-Instruct",
            architecture="qwen2",
            params_billions=7.62,
            domains="mathematics",
            approx_bf16_gb=15.2,
            approx_q4_gb=4.7,
            context_length=4096,
            math_benchmark_note="MATH 83.6% CoT / 85.3% TIR, GSM8K 95.2% (Apache-2.0)",
            kaggle_slug="qwen-lm/qwen2.5-math/transformers/7b-instruct",
            ollama_tag="mightykatun/qwen2.5-math:7b",
            recommended_for="Strongest compact Math specialist (free Colab T4 16 GB or 8+ GB GPU in Q4).",
        ),
        _build_preset(
            name="qwen3-0.6b",
            display_name="Qwen3-0.6B",
            repo_id="Qwen/Qwen3-0.6B",
            architecture="qwen3",
            params_billions=0.60,
            domains="mathematics+science+technology",
            approx_bf16_gb=1.2,
            approx_q4_gb=0.5,
            context_length=32768,
            math_benchmark_note="Edge thinking model with QK-norm; fast CPU load (<1.5 GB RAM).",
            kaggle_slug="qwen-lm/qwen-3/transformers/0.6b",
            ollama_tag="qwen3:0.6b",
            recommended_for="Ultra-lightweight always-on CPU machines (<4 GB RAM).",
        ),
        _build_preset(
            name="qwen3-1.7b",
            display_name="Qwen3-1.7B",
            repo_id="Qwen/Qwen3-1.7B",
            architecture="qwen3",
            params_billions=1.72,
            domains="mathematics+science+technology",
            approx_bf16_gb=3.4,
            approx_q4_gb=1.2,
            context_length=32768,
            math_benchmark_note="Balanced thinking model covering Math, Science, and Technology.",
            kaggle_slug="qwen-lm/qwen-3/transformers/1.7b",
            ollama_tag="qwen3:1.7b",
            recommended_for="Default all-STEM preset (Math + Science + Tech) on laptops/Colab.",
        ),
        _build_preset(
            name="qwen3-4b",
            display_name="Qwen3-4B",
            repo_id="Qwen/Qwen3-4B",
            architecture="qwen3",
            params_billions=4.02,
            domains="mathematics+science+technology",
            approx_bf16_gb=8.0,
            approx_q4_gb=2.6,
            context_length=32768,
            math_benchmark_note="Strong dense thinking model across university Math, Science & Tech.",
            kaggle_slug="qwen-lm/qwen-3/transformers/4b",
            ollama_tag="qwen3:4b",
            recommended_for="Best all-around Math + Science + Tech quality on free Colab T4 / 8 GB GPU.",
        ),
        _build_preset(
            name="qwen2.5-0.5b",
            display_name="Qwen2.5-0.5B-Instruct",
            repo_id="Qwen/Qwen2.5-0.5B-Instruct",
            architecture="qwen2",
            params_billions=0.49,
            domains="mathematics+science+technology",
            approx_bf16_gb=1.0,
            approx_q4_gb=0.4,
            context_length=32768,
            math_benchmark_note="Tiny single-shard (<1 GB) checkpoint; fits unsplit in 1 GitHub asset.",
            kaggle_slug="qwen-lm/qwen-2.5/transformers/0.5b-instruct",
            ollama_tag="qwen2.5:0.5b",
            recommended_for="Fastest single-file smoke test on low-RAM CPU hardware.",
        ),
        ModelPreset(
            name="ultron-math16-native",
            display_name="ULTRON-Math16-Native-0.51M (looped Qwen3, from scratch)",
            repo_id=f"{DEFAULT_GITHUB_REPO}/ultron-math16-native",
            architecture="qwen3",
            params_billions=0.00051,
            domains="mathematics",
            approx_bf16_gb=0.00102,
            approx_q4_gb=0.00054,
            context_length=192,
            license="MIT",
            math_benchmark_note=(
                "Trained from scratch by ULTRON (509,952 unique / 952,320 effective params, "
                "6-layer 3x2 looped Qwen3/GQA with Muon, 0.54 MB int8 safetensors = 4.51 bits/eff-param, "
                "3.76x fewer params & 7.15x smaller than v3 1.92M): held-out numbers topic 100.0% (192/192), "
                "TIR 98.4% (189/192, 14/16 topics 100%); unseen phrasings topic 87.0% (167/192), "
                "TIR 68.8% (132/192, 2.13x v3)."
            ),
            release_tag="pretrained-ultron-math16-native",
            ollama_tag="(native PyTorch/safetensors — no Ollama needed)",
            mirrors=(
                MirrorEndpoint(
                    kind="github_release",
                    label="GitHub Releases (ULTRON native weights)",
                    url=f"https://github.com/{DEFAULT_GITHUB_REPO}/releases/tag/pretrained-ultron-math16-native",
                    identifier=f"{DEFAULT_GITHUB_REPO}@pretrained-ultron-math16-native",
                    notes="ULTRON's own from-scratch safetensors release; works behind strict GitHub-only firewalls.",
                ),
            ),
            recommended_for=(
                "Instant offline/CPU download (0.54 MB int8) with zero Hugging Face dependency; "
                "for open-ended prose/Science/Tech use qwen2.5-math-1.5b or qwen3-1.7b."
            ),
        ),
    )
}


def list_presets() -> list[ModelPreset]:
    """Return all curated presets in display order."""
    return list(MODEL_CATALOG.values())


def get_preset(name: str) -> ModelPreset:
    """Look up a model preset by short name or upstream repo_id."""
    key = name.strip().lower()
    if key in MODEL_CATALOG:
        return MODEL_CATALOG[key]
    for preset in MODEL_CATALOG.values():
        if preset.repo_id.lower() == key or preset.display_name.lower() == key:
            return preset
    available = ", ".join(MODEL_CATALOG)
    raise PretrainedError(f"unknown model preset {name!r}; available: {available}")


def default_cache_dir() -> Path:
    """Persistent cache root outside Git (respects ``ULTRON_MODEL_CACHE``)."""
    override = os.environ.get("ULTRON_MODEL_CACHE", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "ultron" / "models"


def validate_safe_relpath(raw: str, *, reject_pickle: bool = False) -> str:
    """Validate that a manifest filename cannot traverse directories or load pickles."""
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or "\x00" in cleaned:
        raise PretrainedError(f"unsafe relative path: {raw!r}")
    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise PretrainedError(f"path traversal rejected: {raw!r}")
    if reject_pickle and Path(cleaned).suffix.lower() in _PICKLE_SUFFIXES:
        raise PretrainedError(
            f"pickled weight file {raw!r} rejected; only .safetensors weights are permitted"
        )
    return cleaned


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Streaming SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_checksums(directory: Path, *, filename: str = "CHECKSUMS.sha256") -> Path:
    """Write deterministic ``sha256  relpath`` checksums for all files in ``directory``."""
    root = Path(directory)
    lines: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel in (filename, ".ultron_manifest.json"):
            continue
        lines.append(f"{sha256_file(path)}  {rel}")
    out_path = root / filename
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def verify_checksums(directory: Path, *, filename: str = "CHECKSUMS.sha256") -> list[str]:
    """Verify every line of ``CHECKSUMS.sha256``; return list of problem strings."""
    root = Path(directory)
    manifest = root / filename
    if not manifest.is_file():
        return [f"missing {filename} in {root}"]
    problems: list[str] = []
    for lineno, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2:
            problems.append(f"{filename}:{lineno}: malformed checksum line")
            continue
        expected_hex, raw_rel = parts[0].lower(), parts[1].strip()
        if raw_rel.startswith("*"):
            raw_rel = raw_rel[1:]
        try:
            rel = validate_safe_relpath(raw_rel)
        except PretrainedError as error:
            problems.append(f"{filename}:{lineno}: {error}")
            continue
        target = root / rel
        if not target.is_file():
            problems.append(f"{filename}:{lineno}: missing file {rel}")
            continue
        actual_hex = sha256_file(target)
        if actual_hex != expected_hex:
            problems.append(
                f"{rel}: sha256 mismatch (expected {expected_hex[:12]}..., got {actual_hex[:12]}...)"
            )
    return problems


def split_large_file(
    source: Path,
    *,
    max_bytes: int = DEFAULT_SPLIT_BYTES,
    remove_source: bool = False,
) -> list[Path]:
    """Split ``source`` into ``<name>.part001``, ``.part002``, ... when larger than ``max_bytes``."""
    if max_bytes <= 0:
        raise PretrainedError("max_bytes must be positive")
    src = Path(source)
    if not src.is_file():
        raise PretrainedError(f"cannot split missing file {src}")
    size = src.stat().st_size
    if size <= max_bytes:
        return [src]
    parts: list[Path] = []
    buf_size = min(4 * 1024 * 1024, max_bytes)
    with src.open("rb") as inp:
        index = 1
        while True:
            remaining = max_bytes
            chunk = inp.read(min(buf_size, remaining))
            if not chunk:
                break
            part_path = src.with_name(f"{src.name}.part{index:03d}")
            with part_path.open("wb") as out:
                while chunk:
                    out.write(chunk)
                    remaining -= len(chunk)
                    if remaining <= 0:
                        break
                    chunk = inp.read(min(buf_size, remaining))
            parts.append(part_path)
            index += 1
    if remove_source:
        src.unlink()
    return parts


def reassemble_split_files(directory: Path, *, remove_parts: bool = False) -> list[Path]:
    """Reassemble any ``*.partNNN`` split files in ``directory`` atomically."""
    root = Path(directory)
    groups: dict[str, list[tuple[int, Path]]] = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_file():
            continue
        match = _PART_PATTERN.match(entry.name)
        if not match:
            continue
        base_name = validate_safe_relpath(match.group(1), reject_pickle=True)
        part_num = int(match.group(2))
        groups.setdefault(base_name, []).append((part_num, entry))

    rebuilt: list[Path] = []
    for base_name, items in sorted(groups.items()):
        items.sort(key=lambda pair: pair[0])
        expected_seq = list(range(1, len(items) + 1))
        actual_seq = [num for num, _ in items]
        if actual_seq != expected_seq:
            raise PretrainedError(
                f"incomplete split parts for {base_name}: got {actual_seq}, expected {expected_seq}"
            )
        dest = root / base_name
        tmp = root / f".{base_name}.reassembling"
        try:
            with tmp.open("wb") as out:
                for _, part_path in items:
                    with part_path.open("rb") as inp:
                        shutil.copyfileobj(inp, out, length=4 * 1024 * 1024)
            os.replace(tmp, dest)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise
        if remove_parts:
            for _, part_path in items:
                part_path.unlink()
        rebuilt.append(dest)
    return rebuilt


def _http_download(url: str, dest: Path, *, timeout: float = 60.0) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise PretrainedError(f"refusing non-HTTPS weight URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and parsed.hostname in ("api.github.com", "github.com"):
        req.add_header("Authorization", f"Bearer {token}")
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if hf_token and parsed.hostname == "huggingface.co":
        req.add_header("Authorization", f"Bearer {hf_token}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.downloading")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        os.replace(tmp, dest)
    except (urllib.error.URLError, OSError) as error:
        if tmp.exists():
            tmp.unlink()
        raise PretrainedError(f"download failed for {url}: {error}") from error


def _default_download_mirror(mirror: MirrorEndpoint, target_dir: Path, *, timeout: float = 60.0) -> None:
    """Download a preset from one mirror using safe stdlib HTTP or official SDK."""
    target_dir.mkdir(parents=True, exist_ok=True)

    if mirror.kind == "github_release":
        repo, tag = mirror.identifier.split("@", 1)
        api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": _USER_AGENT, "Accept": "application/vnd.github+json"},
        )
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                release = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as error:
            raise PretrainedError(f"GitHub release {mirror.identifier} unavailable: {error}") from error
        assets = release.get("assets") or []
        if not assets:
            raise PretrainedError(f"GitHub release {mirror.identifier} has no assets")
        for asset in assets:
            name = validate_safe_relpath(str(asset["name"]), reject_pickle=True)
            dl_url = str(asset["browser_download_url"])
            _http_download(dl_url, target_dir / name, timeout=max(timeout, 300.0))
        return

    if mirror.kind == "huggingface":
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
        except ImportError:
            snapshot_download = None
        if snapshot_download is not None:
            try:
                snapshot_download(
                    repo_id=mirror.identifier,
                    local_dir=str(target_dir),
                    ignore_patterns=["*.bin", "*.pt", "*.pth", "*.msgpack", "*.h5", "*.ot"],
                )
                return
            except Exception as error:
                raise PretrainedError(f"huggingface_hub failed for {mirror.identifier}: {error}") from error
        # Pure-stdlib HTTPS fallback against HF tree API
        base = f"https://huggingface.co/{mirror.identifier}/resolve/main"
        _http_download(f"{base}/config.json", target_dir / "config.json", timeout=timeout)
        for name in (*_TOKENIZER_FILES, *_OPTIONAL_META_FILES):
            try:
                _http_download(f"{base}/{name}", target_dir / name, timeout=timeout)
            except PretrainedError:
                pass
        try:
            _http_download(
                f"{base}/model.safetensors.index.json",
                target_dir / "model.safetensors.index.json",
                timeout=timeout,
            )
            index = json.loads((target_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            shards = sorted(set(index.get("weight_map", {}).values()))
            for shard in shards:
                safe = validate_safe_relpath(shard, reject_pickle=True)
                _http_download(f"{base}/{safe}", target_dir / safe, timeout=max(timeout, 600.0))
        except PretrainedError:
            _http_download(
                f"{base}/model.safetensors",
                target_dir / "model.safetensors",
                timeout=max(timeout, 600.0),
            )
        return

    if mirror.kind == "modelscope":
        try:
            from modelscope.hub.snapshot_download import snapshot_download as ms_download  # type: ignore[import-not-found]
        except ImportError as error:
            raise PretrainedError(
                "modelscope package not installed (install with: pip install modelscope)"
            ) from error
        try:
            ms_download(
                mirror.identifier,
                local_dir=str(target_dir),
                ignore_file_pattern=[r".*\.bin$", r".*\.pt$", r".*\.pth$", r".*\.msgpack$"],
            )
            return
        except Exception as error:
            raise PretrainedError(f"ModelScope download failed for {mirror.identifier}: {error}") from error

    if mirror.kind == "kaggle":
        try:
            import kagglehub  # type: ignore[import-not-found]
        except ImportError as error:
            raise PretrainedError(
                "kagglehub package not installed (install with: pip install kagglehub)"
            ) from error
        try:
            downloaded = Path(kagglehub.model_download(mirror.identifier))
            for item in downloaded.rglob("*"):
                if not item.is_file():
                    continue
                rel = validate_safe_relpath(item.relative_to(downloaded).as_posix())
                if Path(rel).suffix.lower() in _PICKLE_SUFFIXES:
                    continue
                dest = target_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest)
            return
        except Exception as error:
            raise PretrainedError(f"Kaggle download failed for {mirror.identifier}: {error}") from error

    raise PretrainedError(f"unsupported mirror kind: {mirror.kind!r}")


def _is_valid_checkpoint_dir(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if not (directory / "config.json").is_file():
        return False
    has_single = (directory / "model.safetensors").is_file()
    has_sharded = (directory / "model.safetensors.index.json").is_file()
    has_any_safe = any(directory.glob("*.safetensors"))
    return has_single or has_sharded or has_any_safe


@dataclass(frozen=True)
class ResolvedWeights:
    """Verified local checkpoint directory produced by :func:`ensure_weights`."""

    preset: str
    path: Path
    source_mirror: str
    cached_manifest: Path
    files: tuple[str, ...]
    checksums_verified: bool


def ensure_weights(
    preset_or_path: str | Path = DEFAULT_PRESET,
    *,
    cache_dir: Path | None = None,
    mirrors: Sequence[str] = DEFAULT_MIRROR_ORDER,
    github_repo: str = DEFAULT_GITHUB_REPO,
    downloader: Callable[[MirrorEndpoint, Path], None] | None = None,
    verify: bool = True,
    timeout: float = 60.0,
) -> ResolvedWeights:
    """Resolve pretrained weights from local path, persistent cache, or multi-mirror failover."""
    candidate = Path(preset_or_path).expanduser()
    if _is_valid_checkpoint_dir(candidate):
        verified = False
        if verify and (candidate / "CHECKSUMS.sha256").is_file():
            problems = verify_checksums(candidate)
            if problems:
                raise PretrainedError(f"checksum failure in {candidate}: {'; '.join(problems[:5])}")
            verified = True
        manifest = candidate / ".ultron_manifest.json"
        files = tuple(sorted(p.name for p in candidate.iterdir() if p.is_file()))
        return ResolvedWeights(
            preset=candidate.name,
            path=candidate,
            source_mirror="local_path",
            cached_manifest=manifest,
            files=files,
            checksums_verified=verified,
        )

    preset = get_preset(str(preset_or_path))
    cache_root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    target = cache_root / preset.name
    manifest_path = target / ".ultron_manifest.json"

    if _is_valid_checkpoint_dir(target):
        verified = False
        if verify and (target / "CHECKSUMS.sha256").is_file():
            problems = verify_checksums(target)
            if not problems:
                verified = True
            else:
                shutil.rmtree(target)
        if _is_valid_checkpoint_dir(target):
            files = tuple(sorted(p.name for p in target.iterdir() if p.is_file()))
            return ResolvedWeights(
                preset=preset.name,
                path=target,
                source_mirror="local_cache",
                cached_manifest=manifest_path,
                files=files,
                checksums_verified=verified,
            )

    dl = downloader or (lambda ep, d: _default_download_mirror(ep, d, timeout=timeout))
    errors: list[str] = []
    cache_root.mkdir(parents=True, exist_ok=True)

    for kind in mirrors:
        endpoint = preset.mirror_by_kind(kind)
        if endpoint is None:
            continue
        if kind == "github_release" and github_repo != DEFAULT_GITHUB_REPO:
            endpoint = MirrorEndpoint(
                kind="github_release",
                label=endpoint.label,
                url=f"https://github.com/{github_repo}/releases/tag/{preset.release_tag}",
                identifier=f"{github_repo}@{preset.release_tag}",
                notes=endpoint.notes,
            )
        staging = Path(tempfile.mkdtemp(prefix=f".{preset.name}-{kind}-", dir=str(cache_root)))
        try:
            dl(endpoint, staging)
            checksums_ok = False
            if verify and (staging / "CHECKSUMS.sha256").is_file():
                problems = verify_checksums(staging)
                if problems:
                    raise PretrainedError("checksum mismatch: " + "; ".join(problems[:4]))
                checksums_ok = True
            rebuilt = reassemble_split_files(staging, remove_parts=True)
            if rebuilt and checksums_ok:
                write_checksums(staging)
            if not _is_valid_checkpoint_dir(staging):
                raise PretrainedError(
                    f"mirror {kind} did not yield config.json + .safetensors weights"
                )
            if not (staging / "CHECKSUMS.sha256").is_file():
                write_checksums(staging)
                checksums_ok = True
            manifest_data = {
                "preset": preset.name,
                "repo_id": preset.repo_id,
                "license": preset.license,
                "source_mirror": kind,
                "source_url": endpoint.url,
                "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "checksums_verified": checksums_ok,
            }
            (staging / ".ultron_manifest.json").write_text(
                json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8",
            )
            if target.exists():
                shutil.rmtree(target)
            os.replace(staging, target)
            files = tuple(sorted(p.name for p in target.iterdir() if p.is_file()))
            return ResolvedWeights(
                preset=preset.name,
                path=target,
                source_mirror=kind,
                cached_manifest=target / ".ultron_manifest.json",
                files=files,
                checksums_verified=checksums_ok,
            )
        except Exception as error:
            errors.append(f"{kind} ({endpoint.url}): {error}")
            shutil.rmtree(staging, ignore_errors=True)

    joined = "\n  - ".join(errors) if errors else "no mirrors enabled"
    if preset.name == DEFAULT_NATIVE_PRESET or preset.ollama_tag.startswith("("):
        tip = (
            f"Tip: train locally in ~4 min with "
            f"`python3 tools/train_math16_weights.py --config loop --optimizer muon --prompt-version 2 --dtype int8 --install-cache`, "
            f"or run the GitHub Actions workflow 'Train and publish ULTRON native Math-16 weights' "
            f"to publish {preset.release_tag} onto https://github.com/{github_repo}/releases."
        )
    else:
        tip = (
            f"Tip: run the GitHub Actions workflow 'Mirror pretrained weights' once to publish "
            f"{preset.release_tag} onto https://github.com/{github_repo}/releases, or run "
            f"`ollama run {preset.ollama_tag}` locally."
        )
    raise PretrainedError(
        f"could not download preset {preset.name!r} from any mirror:\n  - {joined}\n{tip}"
    )


def pack_for_mirror(
    source_dir: Path,
    output_dir: Path,
    *,
    max_asset_bytes: int = DEFAULT_SPLIT_BYTES,
) -> list[Path]:
    """Copy safe model files to ``output_dir``, split files over ``max_asset_bytes``, write SHA-256."""
    src = Path(source_dir)
    out = Path(output_dir)
    if not _is_valid_checkpoint_dir(src):
        raise PretrainedError(f"{src} is not a valid safetensors checkpoint directory")
    out.mkdir(parents=True, exist_ok=True)
    produced: list[Path] = []
    for item in sorted(src.iterdir()):
        if not item.is_file():
            continue
        if item.name.startswith(".") or item.name == "CHECKSUMS.sha256":
            continue
        if item.suffix.lower() in _PICKLE_SUFFIXES:
            continue
        dest = out / validate_safe_relpath(item.name, reject_pickle=True)
        shutil.copy2(item, dest)
        parts = split_large_file(dest, max_bytes=max_asset_bytes, remove_source=True)
        produced.extend(parts)
    checksum_file = write_checksums(out)
    produced.append(checksum_file)
    return produced


# ---------------------------------------------------------------------------
# Hugging Face config inspection + native PyTorch/safetensors decoder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HFArchitectureSpec:
    """Validated architecture parameters extracted from a Hugging Face ``config.json``."""

    model_type: str
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    tied_embeddings: bool
    qkv_bias: bool
    qk_norm: bool
    eos_token_ids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_hf_config(config: Mapping[str, Any]) -> HFArchitectureSpec:
    """Parse and validate a Hugging Face ``config.json`` dict for qwen2/qwen3/llama."""
    raw_type = str(config.get("model_type", "")).lower().strip()
    if raw_type not in SUPPORTED_MODEL_TYPES:
        raise PretrainedError(
            f"unsupported model_type {raw_type!r}; supported: {SUPPORTED_MODEL_TYPES}"
        )
    hidden = int(config["hidden_size"])
    num_heads = int(config["num_attention_heads"])
    num_kv_heads = int(config.get("num_key_value_heads", num_heads))
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise PretrainedError(
            f"invalid head counts: num_heads={num_heads}, num_kv_heads={num_kv_heads}"
        )
    head_dim = int(config.get("head_dim") or (hidden // num_heads))
    if head_dim <= 0 or head_dim % 2 != 0:
        raise PretrainedError(f"head_dim must be positive and even, got {head_dim}")

    raw_eos = config.get("eos_token_id", ())
    if isinstance(raw_eos, int):
        eos_ids = (raw_eos,)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids = tuple(int(x) for x in raw_eos)
    else:
        eos_ids = ()

    return HFArchitectureSpec(
        model_type=raw_type,
        vocab_size=int(config["vocab_size"]),
        hidden_size=hidden,
        num_layers=int(config["num_hidden_layers"]),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=int(config["intermediate_size"]),
        max_position_embeddings=int(config.get("max_position_embeddings", 2048)),
        rms_norm_eps=float(config.get("rms_norm_eps", 1e-6)),
        rope_theta=float(config.get("rope_theta", 10_000.0)),
        tied_embeddings=bool(config.get("tie_word_embeddings", True)),
        qkv_bias=bool(config.get("attention_bias", raw_type == "qwen2")),
        qk_norm=(raw_type == "qwen3"),
        eos_token_ids=eos_ids,
    )


_SHARED_PROJ_SUFFIXES: tuple[str, ...] = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


def quantize_state_dict_int8(
    state: Mapping[str, torch.Tensor],
    *,
    min_numel: int = 256,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Quantize eligible 2-D weight tensors with symmetric per-row ``int8`` scales.

    1-D tensors (such as RMSNorm vectors) and tiny matrices stay in ``float32``
    so normalization precision is preserved at negligible byte cost.
    """
    out: dict[str, torch.Tensor] = {}
    sq_err = 0.0
    sq_ref = 0.0
    max_abs_err = 0.0
    fp32_bytes = 0
    quant_bytes = 0
    quantized_count = 0

    for key, tensor in state.items():
        w = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        fp32_bytes += w.numel() * 4
        if w.ndim == 2 and w.numel() >= min_numel:
            row_max = w.abs().amax(dim=-1, keepdim=True)
            scale = (row_max / 127.0).clamp_min(1e-8)
            q = torch.round(w / scale).clamp(-127, 127).to(torch.int8).contiguous()
            scale_1d = scale.squeeze(-1).to(torch.float32).contiguous()
            # Keep exact zeros for zero rows so dequantization is lossless there.
            zero_rows = row_max.squeeze(-1) == 0
            if zero_rows.any():
                q[zero_rows] = 0
                scale_1d[zero_rows] = 0.0
            recon = q.to(torch.float32) * scale_1d.unsqueeze(-1)
            diff = recon - w
            sq_err += float((diff * diff).sum().item())
            sq_ref += float((w * w).sum().item())
            max_abs_err = max(max_abs_err, float(diff.abs().max().item()))
            out[key] = q
            out[f"{key}.scale"] = scale_1d
            quant_bytes += q.numel() + scale_1d.numel() * 4
            quantized_count += 1
        else:
            out[key] = w
            quant_bytes += w.numel() * 4

    rel_err = math.sqrt(sq_err / sq_ref) if sq_ref > 0.0 else 0.0
    stats = {
        "scheme": "int8_per_channel",
        "quantized_tensors": quantized_count,
        "fp32_bytes": fp32_bytes,
        "quantized_bytes": quant_bytes,
        "compression_vs_fp32": round(fp32_bytes / max(quant_bytes, 1), 4),
        "relative_frobenius_error": round(rel_err, 6),
        "max_abs_error": round(max_abs_err, 6),
    }
    return out, stats


def dequantize_state_dict_int8(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Dequantize any symmetric per-row ``int8`` + ``.scale`` pairs in ``state``."""
    scale_keys = [k for k in state if k.endswith(".scale")]
    if not scale_keys:
        return dict(state)
    out: dict[str, torch.Tensor] = {}
    consumed_scales: set[str] = set()
    for skey in scale_keys:
        base = skey[:-6]
        if base not in state:
            raise PretrainedError(f"orphan quantization scale tensor without weight: {skey!r}")
        q = state[base]
        sc = state[skey]
        if q.dtype != torch.int8 or q.ndim != 2:
            raise PretrainedError(
                f"invalid quantized tensor {base!r}: expected 2-D int8, got shape={tuple(q.shape)} dtype={q.dtype}"
            )
        if sc.ndim != 1 or sc.shape[0] != q.shape[0]:
            raise PretrainedError(
                f"scale shape mismatch for {base!r}: weight={tuple(q.shape)}, scale={tuple(sc.shape)}"
            )
        out[base] = q.to(torch.float32) * sc.to(torch.float32).unsqueeze(-1)
        consumed_scales.add(skey)
    for key, tensor in state.items():
        if key in consumed_scales or key in out:
            continue
        out[key] = tensor
    return out


def _expand_shared_layer_tensors(
    state: dict[str, torch.Tensor],
    layer_sharing: Any,
    num_layers: int | None,
) -> dict[str, torch.Tensor]:
    """Expand cross-layer tied 2-D projections declared by ``ultron_metadata.layer_sharing``."""
    if not isinstance(layer_sharing, list) or not layer_sharing:
        raise PretrainedError(f"invalid layer_sharing metadata: expected non-empty list, got {layer_sharing!r}")
    if num_layers is not None and len(layer_sharing) != num_layers:
        raise PretrainedError(
            f"layer_sharing length {len(layer_sharing)} != num_hidden_layers {num_layers}"
        )
    mapping: list[int] = []
    for dst, raw_src in enumerate(layer_sharing):
        if isinstance(raw_src, bool) or not isinstance(raw_src, int):
            raise PretrainedError(f"layer_sharing[{dst}] must be int, got {raw_src!r}")
        if raw_src < 0 or raw_src > dst or raw_src >= len(layer_sharing):
            raise PretrainedError(f"layer_sharing[{dst}]={raw_src} out of valid range [0, {dst}]")
        if layer_sharing[raw_src] != raw_src:
            raise PretrainedError(f"layer_sharing[{dst}]={raw_src} must point to a canonical root layer")
        mapping.append(raw_src)

    expanded = dict(state)
    for dst, src in enumerate(mapping):
        if dst == src:
            continue
        for suffix in _SHARED_PROJ_SUFFIXES:
            src_key = f"model.layers.{src}.{suffix}"
            dst_key = f"model.layers.{dst}.{suffix}"
            if dst_key not in expanded:
                if src_key not in expanded:
                    raise PretrainedError(
                        f"layer_sharing maps layer {dst} -> {src}, but {src_key!r} is missing"
                    )
                expanded[dst_key] = expanded[src_key]
    return expanded


def load_safetensors_dir(
    model_dir: Path,
    *,
    dtype: torch.dtype | None = None,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Load all tensors from single or sharded ``.safetensors`` files in ``model_dir``."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    shard_names: list[str]
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise PretrainedError(f"empty weight_map in {index_path}")
        shard_names = sorted({validate_safe_relpath(str(v), reject_pickle=True) for v in weight_map.values()})
    elif (root / "model.safetensors").is_file():
        shard_names = ["model.safetensors"]
    else:
        found = sorted(p.name for p in root.glob("*.safetensors"))
        if not found:
            raise PretrainedError(f"no .safetensors weight files found in {root}")
        shard_names = found

    raw_state: dict[str, torch.Tensor] = {}
    for shard in shard_names:
        shard_path = root / shard
        if not shard_path.is_file():
            raise PretrainedError(f"missing safetensors shard {shard_path}")
        loaded = load_file(str(shard_path), device=device)
        raw_state.update(loaded)

    raw_state = dequantize_state_dict_int8(raw_state)

    cfg_path = root / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cfg = {}
        meta = cfg.get("ultron_metadata") if isinstance(cfg, dict) else None
        if isinstance(meta, dict) and meta.get("layer_sharing") is not None:
            nl = int(cfg["num_hidden_layers"]) if "num_hidden_layers" in cfg else None
            raw_state = _expand_shared_layer_tensors(raw_state, meta["layer_sharing"], nl)

    if dtype is None:
        return raw_state
    return {key: tensor.to(dtype=dtype) for key, tensor in raw_state.items()}


class _HFGroupedQueryAttention(nn.Module):
    """Exact GQA + NeoX RoPE reusing ULTRON's RMSNorm, RotaryEmbedding, and KVCache."""

    def __init__(self, spec: HFArchitectureSpec, max_context: int):
        super().__init__()
        self.num_heads = spec.num_heads
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.head_dim
        self.q_proj = nn.Linear(spec.hidden_size, spec.num_heads * spec.head_dim, bias=spec.qkv_bias)
        self.k_proj = nn.Linear(spec.hidden_size, spec.num_kv_heads * spec.head_dim, bias=spec.qkv_bias)
        self.v_proj = nn.Linear(spec.hidden_size, spec.num_kv_heads * spec.head_dim, bias=spec.qkv_bias)
        self.o_proj = nn.Linear(spec.num_heads * spec.head_dim, spec.hidden_size, bias=False)
        self.q_norm = RMSNorm(spec.head_dim, eps=spec.rms_norm_eps) if spec.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(spec.head_dim, eps=spec.rms_norm_eps) if spec.qk_norm else nn.Identity()
        self.rotary = RotaryEmbedding(spec.head_dim, max_sequence_length=max_context, base=spec.rope_theta)

    def forward(
        self,
        hidden: torch.Tensor,
        cache: KVCache | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, _ = hidden.shape
        q = self.q_proj(hidden).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if positions is None and cache is not None:
            positions = torch.arange(cache.length, cache.length + length, device=hidden.device)
        q = self.rotary(q, positions=positions)
        k = self.rotary(k, positions=positions)

        if cache is not None:
            k, v = cache.append(k, v)

        repeat = self.num_heads // self.num_kv_heads
        if repeat > 1:
            k_full = k.repeat_interleave(repeat, dim=1)
            v_full = v.repeat_interleave(repeat, dim=1)
        else:
            k_full, v_full = k, v

        total_kv = k_full.shape[-2]
        if length == 1 or (cache is None and length == total_kv):
            attn_out = F.scaled_dot_product_attention(
                q, k_full, v_full, is_causal=(length > 1),
            )
        else:
            q_pos = torch.arange(total_kv - length, total_kv, device=hidden.device)[:, None]
            k_pos = torch.arange(total_kv, device=hidden.device)[None, :]
            mask = k_pos <= q_pos
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask)

        merged = attn_out.transpose(1, 2).contiguous().view(batch, length, self.num_heads * self.head_dim)
        return self.o_proj(merged)


class _HFDecoderLayer(nn.Module):
    def __init__(self, spec: HFArchitectureSpec, max_context: int):
        super().__init__()
        self.input_layernorm = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.self_attn = _HFGroupedQueryAttention(spec, max_context=max_context)
        self.post_attention_layernorm = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.mlp = SwiGLU(spec.hidden_size, intermediate_size=spec.intermediate_size, dropout=0.0)

    def forward(
        self,
        hidden: torch.Tensor,
        cache: KVCache | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), cache=cache, positions=positions)
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class NativePretrainedLM(nn.Module):
    """Hugging Face Qwen2/Qwen3/Llama decoder assembled directly on ULTRON's attention primitives."""

    def __init__(self, spec: HFArchitectureSpec, *, max_context: int | None = None):
        super().__init__()
        self.spec = spec
        self.max_context = min(
            spec.max_position_embeddings,
            max_context if max_context is not None else min(spec.max_position_embeddings, 4096),
        )
        self.embed_tokens = nn.Embedding(spec.vocab_size, spec.hidden_size)
        self.layers = nn.ModuleList(
            _HFDecoderLayer(spec, max_context=self.max_context) for _ in range(spec.num_layers)
        )
        self.norm = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.lm_head = (
            None if spec.tied_embeddings else nn.Linear(spec.hidden_size, spec.vocab_size, bias=False)
        )

    def allocate_caches(self, *, batch_size: int = 1, max_length: int | None = None) -> list[KVCache]:
        cap = min(max_length or self.max_context, self.max_context)
        dtype = self.embed_tokens.weight.dtype
        device = self.embed_tokens.weight.device
        return [
            KVCache(
                batch_size=batch_size,
                num_kv_heads=self.spec.num_kv_heads,
                max_sequence_length=cap,
                head_dim=self.spec.head_dim,
                dtype=dtype,
                device=device,
            )
            for _ in range(self.spec.num_layers)
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        caches: Sequence[KVCache] | None = None,
    ) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        for idx, layer in enumerate(self.layers):
            layer_cache = None if caches is None else caches[idx]
            hidden = layer(hidden, cache=layer_cache)
        hidden = self.norm(hidden)
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        return F.linear(hidden, weight)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 40,
        eos_token_ids: Sequence[int] | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise PretrainedError("generate expects input_ids of shape [1, seq_len]")
        prompt_len = input_ids.shape[1]
        budget = min(max_new_tokens, self.max_context - prompt_len)
        if budget <= 0:
            return input_ids
        stops = set(self.spec.eos_token_ids if eos_token_ids is None else eos_token_ids)
        caches = self.allocate_caches(batch_size=1, max_length=prompt_len + budget)
        logits = self.forward(input_ids, caches=caches)[:, -1, :]
        generated = [input_ids]
        for _ in range(budget):
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = logits.float() / temperature
                if top_k > 0 and top_k < scaled.shape[-1]:
                    vals, _ = torch.topk(scaled, top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < vals[:, -1:], -math.inf)
                probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            tok_id = int(next_tok.item())
            if tok_id in stops:
                break
            generated.append(next_tok)
            logits = self.forward(next_tok, caches=caches)[:, -1, :]
        return torch.cat(generated, dim=1)


def load_native_pretrained(
    model_dir: Path,
    *,
    dtype: torch.dtype | None = None,
    device: str = "cpu",
    max_context: int | None = None,
) -> NativePretrainedLM:
    """Load a Hugging Face safetensors directory into :class:`NativePretrainedLM`."""
    root = Path(model_dir)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise PretrainedError(f"missing config.json in {root}")
    spec = inspect_hf_config(json.loads(config_path.read_text(encoding="utf-8")))
    raw = load_safetensors_dir(root, dtype=dtype, device=device)

    has_qkv_bias = "model.layers.0.self_attn.q_proj.bias" in raw
    if has_qkv_bias != spec.qkv_bias:
        spec = HFArchitectureSpec(**{**spec.to_dict(), "qkv_bias": has_qkv_bias})
    if not spec.tied_embeddings and "lm_head.weight" not in raw:
        spec = HFArchitectureSpec(**{**spec.to_dict(), "tied_embeddings": True})

    model = NativePretrainedLM(spec, max_context=max_context)
    if dtype is not None:
        model = model.to(dtype=dtype)

    mapped: dict[str, torch.Tensor] = {}
    for key, tensor in raw.items():
        if key == "lm_head.weight":
            if not spec.tied_embeddings:
                mapped["lm_head.weight"] = tensor
            continue
        if key.startswith("model."):
            mapped[key[len("model."):]] = tensor
        else:
            mapped[key] = tensor

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    missing = [k for k in missing if not k.endswith(("cos_table", "sin_table"))]
    if missing or unexpected:
        raise PretrainedError(
            f"weight mismatch loading {root}: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    model.to(device=device)
    model.eval()
    return model


def load_into_ultron_lm(
    model_dir: Path,
    *,
    max_context: int | None = None,
    device: str = "cpu",
) -> UltronLM:
    """Import a compatible Hugging Face checkpoint directly into ``ultron_core.lm.UltronLM``."""
    root = Path(model_dir)
    spec = inspect_hf_config(json.loads((root / "config.json").read_text(encoding="utf-8")))
    if spec.qkv_bias:
        raise PretrainedError(
            "UltronLM does not use separate QKV-only bias; use load_native_pretrained() for qwen2"
        )
    if spec.head_dim != spec.hidden_size // spec.num_heads:
        raise PretrainedError(
            f"checkpoint head_dim={spec.head_dim} != hidden_size//num_heads; use load_native_pretrained()"
        )
    if abs(spec.rms_norm_eps - 1e-6) > 1e-9:
        raise PretrainedError(
            f"UltronLM fixes RMSNorm eps=1e-6 (checkpoint uses {spec.rms_norm_eps}); "
            "use load_native_pretrained()"
        )

    raw = load_safetensors_dir(root, dtype=torch.float32, device=device)
    ctx = min(spec.max_position_embeddings, max_context or min(spec.max_position_embeddings, 4096))
    lm_cfg = LMConfig(
        vocab_size=spec.vocab_size,
        hidden_size=spec.hidden_size,
        num_layers=spec.num_layers,
        num_heads=spec.num_heads,
        num_kv_heads=spec.num_kv_heads,
        intermediate_size=spec.intermediate_size,
        context=ctx,
        rope_base=spec.rope_theta,
        qk_norm=spec.qk_norm,
        tied_embeddings=spec.tied_embeddings,
    )
    model = UltronLM(lm_cfg)
    mapped: dict[str, torch.Tensor] = {
        "embed.weight": raw["model.embed_tokens.weight"],
        "stack.final_norm.weight": raw["model.norm.weight"],
    }
    if not spec.tied_embeddings:
        mapped["lm_head.weight"] = raw["lm_head.weight"]
    for i in range(spec.num_layers):
        src_p = f"model.layers.{i}"
        dst_p = f"stack.blocks.{i}"
        mapped[f"{dst_p}.attention_norm.weight"] = raw[f"{src_p}.input_layernorm.weight"]
        mapped[f"{dst_p}.feed_forward_norm.weight"] = raw[f"{src_p}.post_attention_layernorm.weight"]
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mapped[f"{dst_p}.attention.{proj}.weight"] = raw[f"{src_p}.self_attn.{proj}.weight"]
        if spec.qk_norm:
            mapped[f"{dst_p}.attention.q_norm.weight"] = raw[f"{src_p}.self_attn.q_norm.weight"]
            mapped[f"{dst_p}.attention.k_norm.weight"] = raw[f"{src_p}.self_attn.k_norm.weight"]
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mapped[f"{dst_p}.feed_forward.{proj}.weight"] = raw[f"{src_p}.mlp.{proj}.weight"]
    model.load_state_dict(mapped, strict=True)
    model.to(device=device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Tokenizer adapter (uses `tokenizers` when available, pure-Python BPE fallback)
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class HFTokenizerAdapter:
    """Unified encode/decode wrapper over Hugging Face ``tokenizer.json``."""

    def __init__(
        self,
        *,
        fast_tokenizer: Any = None,
        vocab: Mapping[str, int] | None = None,
        merges: Sequence[tuple[str, str]] = (),
        special_tokens: Mapping[str, int] | None = None,
        pre_tokenizer_pattern: str | None = None,
    ):
        self._fast = fast_tokenizer
        self._vocab = dict(vocab or {})
        self._inv_vocab = {idx: tok for tok, idx in self._vocab.items()}
        self._ranks = {pair: i for i, pair in enumerate(merges)}
        self._special = dict(special_tokens or {})
        for tok, idx in self._special.items():
            self._inv_vocab[idx] = tok
        self._b2u = _bytes_to_unicode()
        self._u2b = {v: k for k, v in self._b2u.items()}
        self._pre_re = re.compile(pre_tokenizer_pattern) if pre_tokenizer_pattern else None
        self._special_re = (
            re.compile("|".join(re.escape(k) for k in sorted(self._special, key=len, reverse=True)))
            if self._special
            else None
        )

    def _bpe(self, token: str) -> list[str]:
        word = list(token)
        if len(word) <= 1 or not self._ranks:
            return word
        while len(word) > 1:
            best_pair: tuple[str, str] | None = None
            best_rank = math.inf
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self._ranks.get(pair, math.inf)
                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or not math.isfinite(best_rank):
                break
            first, second = best_pair
            merged: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        return word

    def encode(self, text: str) -> list[int]:
        if self._fast is not None:
            return list(self._fast.encode(text).ids)
        segments: list[tuple[bool, str]] = []
        if self._special_re is not None:
            pos = 0
            for match in self._special_re.finditer(text):
                if match.start() > pos:
                    segments.append((False, text[pos:match.start()]))
                segments.append((True, match.group(0)))
                pos = match.end()
            if pos < len(text):
                segments.append((False, text[pos:]))
        else:
            segments.append((False, text))

        ids: list[int] = []
        for is_special, seg in segments:
            if is_special:
                ids.append(self._special[seg])
                continue
            chunks = self._pre_re.findall(seg) if self._pre_re is not None else [seg]
            for chunk in chunks:
                encoded = "".join(self._b2u[b] for b in chunk.encode("utf-8"))
                for piece in self._bpe(encoded):
                    if piece in self._vocab:
                        ids.append(self._vocab[piece])
                    else:
                        for ch in piece:
                            if ch in self._vocab:
                                ids.append(self._vocab[ch])
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        if self._fast is not None:
            return str(self._fast.decode(list(ids), skip_special_tokens=skip_special_tokens))
        special_ids = set(self._special.values())
        buf = bytearray()
        chunks: list[str] = []
        for idx in ids:
            if skip_special_tokens and idx in special_ids:
                continue
            tok = self._inv_vocab.get(int(idx), "")
            if idx in special_ids:
                if buf:
                    chunks.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                chunks.append(tok)
                continue
            if all(ch in self._u2b for ch in tok):
                buf.extend(self._u2b[ch] for ch in tok)
            else:
                if buf:
                    chunks.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                chunks.append(tok)
        if buf:
            chunks.append(buf.decode("utf-8", errors="replace"))
        return "".join(chunks)


def load_hf_tokenizer(model_dir: Path) -> HFTokenizerAdapter:
    """Load ``tokenizer.json`` from ``model_dir`` (uses ``tokenizers`` crate if installed)."""
    tok_path = Path(model_dir) / "tokenizer.json"
    if not tok_path.is_file():
        raise PretrainedError(f"missing tokenizer.json in {model_dir}")
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
        return HFTokenizerAdapter(fast_tokenizer=Tokenizer.from_file(str(tok_path)))
    except ImportError:
        pass
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    model_block = raw.get("model", {})
    vocab = {str(k): int(v) for k, v in model_block.get("vocab", {}).items()}
    merges: list[tuple[str, str]] = []
    for item in model_block.get("merges", ()):
        if isinstance(item, str) and " " in item:
            a, b = item.split(" ", 1)
            merges.append((a, b))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            merges.append((str(item[0]), str(item[1])))
    special = {
        str(entry["content"]): int(entry["id"])
        for entry in raw.get("added_tokens", ())
        if entry.get("special")
    }
    pre_pattern: str | None = None
    pre_block = raw.get("pre_tokenizer")
    if isinstance(pre_block, dict):
        pat = pre_block.get("pattern")
        if isinstance(pat, dict) and isinstance(pat.get("Regex"), str):
            pre_pattern = pat["Regex"]
        elif isinstance(pre_block.get("pretokenizers"), list):
            for sub in pre_block["pretokenizers"]:
                if isinstance(sub, dict) and isinstance(sub.get("pattern"), dict):
                    rx = sub["pattern"].get("Regex")
                    if isinstance(rx, str):
                        pre_pattern = rx
                        break
    return HFTokenizerAdapter(
        vocab=vocab,
        merges=merges,
        special_tokens=special,
        pre_tokenizer_pattern=pre_pattern,
    )


def read_prompt_style(model_dir: Path) -> str:
    """Return ``ultron_metadata.prompt_style`` from ``config.json`` (default ``chatml``)."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return "chatml"
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "chatml"
    meta = raw.get("ultron_metadata")
    if isinstance(meta, dict) and isinstance(meta.get("prompt_style"), str):
        return meta["prompt_style"]
    return "chatml"


def format_chat_prompt(
    question: str,
    *,
    domain: str = "mathematics",
    topic: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Format a Qwen2.5-Math / Qwen3 ChatML instruction prompt."""
    if system_prompt is None:
        if domain == "mathematics":
            focus = f" Focus area: {topic.replace('_', ' ')}." if topic else ""
            system_prompt = (
                "You are ULTRON, a rigorous mathematics assistant. "
                "Please reason step by step, verify your arithmetic, and put your final "
                "answer within \\boxed{}." + focus
            )
        else:
            focus = f" ({topic.replace('_', ' ')})" if topic else ""
            system_prompt = (
                f"You are ULTRON, a rigorous {domain}{focus} assistant. "
                "Reason step by step with exact units and put any final numeric or "
                "symbolic answer within \\boxed{}."
            )
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{question.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


class NativePretrainedBackend:
    """Text-generation adapter wrapping :class:`NativePretrainedLM` + :class:`HFTokenizerAdapter`."""

    def __init__(
        self,
        name: str,
        model: NativePretrainedLM,
        tokenizer: HFTokenizerAdapter,
        *,
        prompt_style: str = "chatml",
    ):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.prompt_style = prompt_style

    def _adapt_prompt(self, prompt: str) -> str:
        if self.prompt_style in ("compact_chatml", "slot_chatml", "slot_chatml_v2"):
            marker = "<|im_start|>user\n"
            idx = prompt.find(marker)
            if idx != -1:
                prompt = prompt[idx:]
        if self.prompt_style in ("slot_chatml", "slot_chatml_v2"):
            end_marker = "<|im_end|>"
            start = prompt.find("<|im_start|>user\n")
            end = prompt.find(end_marker)
            if start != -1 and end != -1:
                q_start = start + len("<|im_start|>user\n")
                question = prompt[q_start:end]
                from .math16_weights import bind_number_slots
                templated, slots = bind_number_slots(question)
                if self.prompt_style == "slot_chatml_v2":
                    templated = f"[slots={len(slots)}] {templated}"
                prompt = prompt[:q_start] + templated + prompt[end:]
        return prompt

    def generate_text(self, prompt: str, *, max_new_tokens: int = 512) -> str:
        adapted = self._adapt_prompt(prompt)
        ids = self.tokenizer.encode(adapted)
        if not ids:
            raise PretrainedError("prompt encoded to zero tokens")
        device = self.model.embed_tokens.weight.device
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = self.model.generate(inp, max_new_tokens=max_new_tokens, temperature=0.0)
        new_ids = out[0, len(ids):].tolist()
        return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()


class OllamaClient:
    """Opt-in local Ollama backend restricted to loopback hosts by default."""

    def __init__(self, model: str, *, base_url: str = "http://127.0.0.1:11434", timeout: float = 120.0):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.hostname not in _ALLOWED_LOCAL_HOSTS:
            raise PretrainedError(
                f"OllamaClient allows loopback hosts only for security, got {parsed.hostname!r}"
            )
        self.name = f"ollama:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate_text(self, prompt: str, *, max_new_tokens: int = 512) -> str:
        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": max_new_tokens},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": _USER_AGENT},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as error:
            raise PretrainedError(
                f"Ollama request failed ({self.base_url}): {error}. "
                f"Start Ollama and pull the model with: ollama pull {self.model}"
            ) from error
        return str(data.get("response", "")).strip()


__all__ = [
    "DEFAULT_GITHUB_REPO",
    "DEFAULT_MIRROR_ORDER",
    "DEFAULT_NATIVE_PRESET",
    "DEFAULT_PRESET",
    "DEFAULT_SPLIT_BYTES",
    "DEFAULT_STEM_PRESET",
    "HFArchitectureSpec",
    "HFTokenizerAdapter",
    "MODEL_CATALOG",
    "MirrorEndpoint",
    "ModelPreset",
    "NativePretrainedBackend",
    "NativePretrainedLM",
    "OllamaClient",
    "PretrainedError",
    "ResolvedWeights",
    "SUPPORTED_MODEL_TYPES",
    "default_cache_dir",
    "dequantize_state_dict_int8",
    "ensure_weights",
    "format_chat_prompt",
    "get_preset",
    "inspect_hf_config",
    "list_presets",
    "load_hf_tokenizer",
    "load_into_ultron_lm",
    "load_native_pretrained",
    "load_safetensors_dir",
    "pack_for_mirror",
    "quantize_state_dict_int8",
    "read_prompt_style",
    "reassemble_split_files",
    "sha256_file",
    "split_large_file",
    "validate_safe_relpath",
    "verify_checksums",
    "write_checksums",
]
