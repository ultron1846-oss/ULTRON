"""Generation 27: deduplicated reproducibility auditing and tamper-evident frozen ledger.

Re-derives every entry in ``benchmarks/registry.json`` without repeating shared
commands, detects hidden missing prerequisites in command arguments (such as an
undocumented ``--draft`` checkpoint), classifies exact matches vs tolerance vs drift,
attaches structured root causes to every non-exact result, and seals the outcome in a
SHA-256 tamper-evident ledger (``benchmarks/ledger.frozen.json``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ultron_core.registry import Benchmark, Registry, RegistryError, extract

LEDGER_FORMAT = 1

EXACT_EPSILON = 1e-12

AUDIT_STATUSES = (
    "exact",
    "within_tolerance",
    "drifted",
    "missing_prerequisite",
    "missing_key",
    "command_failed",
)

CAUSE_CATEGORIES = (
    "timing_jitter",
    "upstream_corpus_change",
    "upstream_code_change",
    "registry_key_error",
    "undocumented_prerequisite",
    "checkpoint_mismatch",
    "non_determinism",
    "rounding_precision",
    "timeout",
    "unknown",
)

_INPUT_PATH_FLAGS = frozenset({
    "--checkpoint",
    "--target",
    "--draft",
    "--model",
    "--pairs-from",
    "--preset",
})

_SELF_TRAINING_SCRIPTS = (
    ("size_ladder.py", "--train"),
)


class AuditError(ValueError):
    """Raised when an audit payload, cause annotation, or frozen ledger is invalid."""


@dataclass(frozen=True)
class CommandGroup:
    """Benchmarks that share the exact same expanded command and output directory."""

    index: int
    command: str
    out: str
    benchmarks: tuple[Benchmark, ...]
    missing_paths: tuple[str, ...]

    @property
    def script(self) -> str:
        tokens = shlex.split(self.command)
        return tokens[0] if tokens else ""


@dataclass(frozen=True)
class AuditEntry:
    """Reproducibility result for one registered benchmark."""

    name: str
    revision: str
    recorded: float
    fresh: float | None
    delta: float | None
    rel_delta: float | None
    tolerance: float
    unit: str
    status: str
    command: str
    key: str
    out: str
    seconds: float
    detail: str = ""
    cause_category: str | None = None
    cause_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AuditEntry":
        status = str(raw["status"])
        if status not in AUDIT_STATUSES:
            raise AuditError(f"unknown audit status {status!r} for {raw.get('name')!r}")
        fresh = raw.get("fresh")
        delta = raw.get("delta")
        rel_delta = raw.get("rel_delta")
        return cls(
            name=str(raw["name"]),
            revision=str(raw["revision"]),
            recorded=float(raw["recorded"]),
            fresh=None if fresh is None else float(fresh),
            delta=None if delta is None else float(delta),
            rel_delta=None if rel_delta is None else float(rel_delta),
            tolerance=float(raw.get("tolerance", 0.0)),
            unit=str(raw.get("unit", "")),
            status=status,
            command=str(raw["command"]),
            key=str(raw["key"]),
            out=str(raw["out"]),
            seconds=float(raw.get("seconds", 0.0)),
            detail=str(raw.get("detail", "")),
            cause_category=raw.get("cause_category"),
            cause_note=raw.get("cause_note"),
        )


def _is_self_trained_checkpoint(command: str) -> bool:
    tokens = shlex.split(command)
    if not tokens:
        return False
    script_name = Path(tokens[0]).name
    for target_script, required_flag in _SELF_TRAINING_SCRIPTS:
        if script_name == target_script and required_flag in tokens:
            return True
    return False


def _resolve_input_path(token: str, repository: Path | None) -> Path:
    candidate = Path(token)
    if candidate.is_absolute() or repository is None:
        return candidate
    return repository / candidate


def detect_missing_paths(
    benchmark: Benchmark,
    *,
    repository: Path | None = None,
) -> list[str]:
    """Return missing input artifact paths referenced by ``benchmark``.

    Inspects both ``benchmark.checkpoint`` (unless the command trains that checkpoint
    from scratch) and input-path CLI flags inside ``benchmark.command`` (such as
    ``--draft``, ``--target``, ``--checkpoint``, ``--preset``).
    """
    expanded = benchmark.command.replace("{out}", benchmark.out)
    tokens = shlex.split(expanded)
    candidates: list[str] = []

    if benchmark.checkpoint and not _is_self_trained_checkpoint(expanded):
        candidates.append(benchmark.checkpoint)

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _INPUT_PATH_FLAGS and idx + 1 < len(tokens):
            candidates.append(tokens[idx + 1])
            idx += 2
            continue
        for flag in _INPUT_PATH_FLAGS:
            prefix = f"{flag}="
            if tok.startswith(prefix):
                candidates.append(tok[len(prefix):])
                break
        idx += 1

    seen: set[str] = set()
    missing: list[str] = []
    for raw in candidates:
        if raw in seen:
            continue
        seen.add(raw)
        if not _resolve_input_path(raw, repository).exists():
            missing.append(raw)
    return missing


def group_by_command(
    benchmarks: Sequence[Benchmark],
    *,
    repository: Path | None = None,
) -> list[CommandGroup]:
    """Group benchmarks by unique ``(expanded_command, out)`` preserving order."""
    buckets: dict[tuple[str, str], list[Benchmark]] = {}
    order: list[tuple[str, str]] = []
    for benchmark in benchmarks:
        expanded = benchmark.command.replace("{out}", benchmark.out)
        key = (expanded, benchmark.out)
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(benchmark)

    groups: list[CommandGroup] = []
    for index, (expanded, out) in enumerate(order):
        members = tuple(buckets[(expanded, out)])
        missing_set: list[str] = []
        for member in members:
            for path in detect_missing_paths(member, repository=repository):
                if path not in missing_set:
                    missing_set.append(path)
        groups.append(CommandGroup(
            index=index,
            command=expanded,
            out=out,
            benchmarks=members,
            missing_paths=tuple(missing_set),
        ))
    return groups


def classify_audit_entry(
    benchmark: Benchmark,
    fresh: float,
    *,
    seconds: float,
    detail: str = "",
) -> AuditEntry:
    """Classify a numeric ``fresh`` reading against ``benchmark``."""
    if not math.isfinite(fresh):
        return AuditEntry(
            name=benchmark.name,
            revision=benchmark.revision,
            recorded=benchmark.value,
            fresh=None,
            delta=None,
            rel_delta=None,
            tolerance=benchmark.tolerance,
            unit=benchmark.unit,
            status="missing_key",
            command=benchmark.command,
            key=benchmark.key,
            out=benchmark.out,
            seconds=seconds,
            detail=f"non-finite value {fresh!r}",
        )
    delta = fresh - benchmark.value
    abs_delta = abs(delta)
    rel_delta = None if benchmark.value == 0.0 else delta / benchmark.value
    if abs_delta <= EXACT_EPSILON:
        status = "exact"
    elif abs_delta <= benchmark.tolerance:
        status = "within_tolerance"
    else:
        status = "drifted"
    return AuditEntry(
        name=benchmark.name,
        revision=benchmark.revision,
        recorded=benchmark.value,
        fresh=fresh,
        delta=delta,
        rel_delta=rel_delta,
        tolerance=benchmark.tolerance,
        unit=benchmark.unit,
        status=status,
        command=benchmark.command,
        key=benchmark.key,
        out=benchmark.out,
        seconds=seconds,
        detail=detail,
    )


def _failure_entry(
    benchmark: Benchmark,
    status: str,
    *,
    seconds: float,
    detail: str,
) -> AuditEntry:
    return AuditEntry(
        name=benchmark.name,
        revision=benchmark.revision,
        recorded=benchmark.value,
        fresh=None,
        delta=None,
        rel_delta=None,
        tolerance=benchmark.tolerance,
        unit=benchmark.unit,
        status=status,
        command=benchmark.command,
        key=benchmark.key,
        out=benchmark.out,
        seconds=seconds,
        detail=detail,
    )


def _evaluate_metrics_file(
    group: CommandGroup,
    *,
    seconds: float,
    detail_prefix: str = "",
) -> list[AuditEntry]:
    metrics_path = Path(group.out) / "metrics.json"
    if not metrics_path.is_file():
        return [
            _failure_entry(
                b,
                "command_failed",
                seconds=seconds,
                detail=f"{detail_prefix}no {metrics_path} after run",
            )
            for b in group.benchmarks
        ]
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [
            _failure_entry(
                b,
                "command_failed",
                seconds=seconds,
                detail=f"{detail_prefix}invalid metrics.json: {error}",
            )
            for b in group.benchmarks
        ]
    out_entries: list[AuditEntry] = []
    for benchmark in group.benchmarks:
        try:
            fresh = extract(payload, benchmark.key)
        except RegistryError as error:
            out_entries.append(_failure_entry(
                benchmark,
                "missing_key",
                seconds=seconds,
                detail=f"{detail_prefix}{error}",
            ))
            continue
        out_entries.append(classify_audit_entry(
            benchmark,
            fresh,
            seconds=seconds,
            detail=detail_prefix.rstrip(": "),
        ))
    return out_entries


def run_audit(
    benchmarks: Sequence[Benchmark],
    *,
    repository: Path,
    timeout: float = 1800.0,
    existing: Mapping[str, AuditEntry] | None = None,
    reuse_outputs: bool = False,
    on_group_done: Any = None,
) -> list[AuditEntry]:
    """Run every unique command once and return entries in original benchmark order.

    ``existing`` supplies previously completed entries (by benchmark name) to resume an
    interrupted audit without re-running finished commands.
    """
    repository = Path(repository)
    prior = dict(existing or {})
    groups = group_by_command(benchmarks, repository=repository)
    results_by_name: dict[str, AuditEntry] = {}

    for group in groups:
        if all(b.name in prior for b in group.benchmarks):
            group_entries = [prior[b.name] for b in group.benchmarks]
            for entry in group_entries:
                results_by_name[entry.name] = entry
            continue

        if group.missing_paths:
            reason = "missing prerequisite path(s): " + ", ".join(group.missing_paths)
            group_entries = [
                _failure_entry(b, "missing_prerequisite", seconds=0.0, detail=reason)
                for b in group.benchmarks
            ]
        elif reuse_outputs and (Path(group.out) / "metrics.json").is_file():
            group_entries = _evaluate_metrics_file(
                group, seconds=0.0, detail_prefix="reused existing output: ",
            )
        else:
            started = time.monotonic()
            try:
                completed = subprocess.run(
                    [sys.executable, *shlex.split(group.command)],
                    cwd=repository,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                elapsed = round(time.monotonic() - started, 3)
                if completed.returncode != 0:
                    tail = " ".join((completed.stderr or completed.stdout).splitlines()[-4:])
                    group_entries = [
                        _failure_entry(
                            b,
                            "command_failed",
                            seconds=elapsed,
                            detail=f"exit {completed.returncode}: {tail}",
                        )
                        for b in group.benchmarks
                    ]
                else:
                    group_entries = _evaluate_metrics_file(group, seconds=elapsed)
            except subprocess.TimeoutExpired:
                elapsed = round(time.monotonic() - started, 3)
                group_entries = [
                    _failure_entry(
                        b,
                        "command_failed",
                        seconds=elapsed,
                        detail=f"timed out after {timeout:g}s",
                    )
                    for b in group.benchmarks
                ]

        for entry in group_entries:
            results_by_name[entry.name] = entry
        if on_group_done is not None:
            on_group_done(group, group_entries)

    return [results_by_name[b.name] for b in benchmarks]


def attach_causes(
    entries: Sequence[AuditEntry],
    causes: Mapping[str, tuple[str, str]],
) -> list[AuditEntry]:
    """Attach validated ``(category, note)`` root-cause annotations to audit entries."""
    annotated: list[AuditEntry] = []
    for entry in entries:
        if entry.name not in causes:
            annotated.append(entry)
            continue
        category, note = causes[entry.name]
        if category not in CAUSE_CATEGORIES:
            raise AuditError(
                f"unknown cause category {category!r} for {entry.name!r}; "
                f"expected one of {CAUSE_CATEGORIES}"
            )
        if not str(note).strip():
            raise AuditError(f"cause note for {entry.name!r} must be non-empty")
        annotated.append(replace(entry, cause_category=category, cause_note=str(note).strip()))
    return annotated


def summarise_audit(
    entries: Sequence[AuditEntry],
    *,
    unique_commands: int | None = None,
) -> dict[str, Any]:
    """Compute exact counts, rates, command deduplication ratio, and total runtime."""
    counts = {status: 0 for status in AUDIT_STATUSES}
    seen_commands: dict[tuple[str, str], float] = {}
    for entry in entries:
        counts[entry.status] = counts.get(entry.status, 0) + 1
        cmd_key = (entry.command.replace("{out}", entry.out), entry.out)
        if cmd_key not in seen_commands or entry.seconds > seen_commands[cmd_key]:
            seen_commands[cmd_key] = entry.seconds

    total = len(entries)
    cmd_count = len(seen_commands) if unique_commands is None else int(unique_commands)
    reproduced = counts["exact"] + counts["within_tolerance"]
    failed = counts["missing_key"] + counts["command_failed"]
    return {
        "total": total,
        "unique_commands": cmd_count,
        "command_dedup_ratio": (total / cmd_count) if cmd_count > 0 else 0.0,
        "counts": counts,
        "reproduced": reproduced,
        "reproduced_rate": (reproduced / total) if total > 0 else 0.0,
        "exact_rate": (counts["exact"] / total) if total > 0 else 0.0,
        "drifted_count": counts["drifted"],
        "missing_prerequisite_count": counts["missing_prerequisite"],
        "failed_count": failed,
        "total_command_seconds": round(sum(seen_commands.values()), 3),
    }


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _canonical_benchmark_record(benchmark: Benchmark) -> dict[str, Any]:
    return {
        "name": benchmark.name,
        "value": benchmark.value,
        "unit": benchmark.unit,
        "command": benchmark.command,
        "key": benchmark.key,
        "out": benchmark.out,
        "revision": benchmark.revision,
        "checkpoint": benchmark.checkpoint,
        "tolerance": benchmark.tolerance,
    }


def canonical_registry_sha256(benchmarks: Sequence[Benchmark]) -> str:
    """Deterministic SHA-256 digest of the canonicalised fields of ``benchmarks``."""
    ordered = sorted(
        (_canonical_benchmark_record(b) for b in benchmarks),
        key=lambda row: row["name"],
    )
    return _sha256_json(ordered)


def capture_environment() -> dict[str, Any]:
    """Capture hardware and software versions that affect reproducibility."""
    torch_version = "unavailable"
    try:
        import torch  # noqa: PLC0415
        torch_version = str(torch.__version__)
    except ImportError:
        pass
    return {
        "python": platform.python_version(),
        "torch": torch_version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
    }


def freeze_ledger(
    benchmarks: Sequence[Benchmark],
    entries: Sequence[AuditEntry],
    *,
    revision: str,
    environment: Mapping[str, Any] | None = None,
    frozen_at_utc: str | None = None,
    scope: str = "generations_1_through_26",
    require_causes: bool = True,
) -> dict[str, Any]:
    """Build and SHA-256-seal a frozen reproducibility ledger payload."""
    bench_by_name = {b.name: b for b in benchmarks}
    entry_by_name = {e.name: e for e in entries}
    if set(bench_by_name) != set(entry_by_name):
        missing = sorted(set(bench_by_name) - set(entry_by_name))
        extra = sorted(set(entry_by_name) - set(bench_by_name))
        raise AuditError(
            f"entries do not match frozen benchmarks (missing={missing}, extra={extra})"
        )

    if require_causes:
        unexplained = [
            e.name for e in entries
            if e.status != "exact" and (not e.cause_category or not e.cause_note)
        ]
        if unexplained:
            raise AuditError(
                "non-exact entries require documented (cause_category, cause_note): "
                + ", ".join(unexplained)
            )

    ordered_benchmarks = list(benchmarks)
    ordered_entries = [entry_by_name[b.name] for b in ordered_benchmarks]
    groups = group_by_command(ordered_benchmarks)
    summary = summarise_audit(ordered_entries, unique_commands=len(groups))

    body: dict[str, Any] = {
        "format": LEDGER_FORMAT,
        "scope": scope,
        "frozen_at_revision": revision,
        "frozen_at_utc": frozen_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": dict(environment) if environment is not None else capture_environment(),
        "registry_sha256": canonical_registry_sha256(ordered_benchmarks),
        "frozen_benchmarks": [_canonical_benchmark_record(b) for b in ordered_benchmarks],
        "summary": summary,
        "entries": [e.to_dict() for e in ordered_entries],
    }
    body["ledger_sha256"] = _sha256_json(body)
    return body


def load_frozen_ledger(path: Path) -> dict[str, Any]:
    """Read and parse a frozen ledger JSON file."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AuditError(f"cannot read frozen ledger {path}: {error}") from error
    if not isinstance(raw, dict) or raw.get("format") != LEDGER_FORMAT:
        raise AuditError(f"unsupported frozen ledger format in {path}")
    return raw


def verify_frozen_ledger(
    ledger_path: Path,
    registry_path: Path,
    *,
    allow_extra: bool = True,
) -> list[str]:
    """Verify SHA-256 integrity of ``ledger_path`` and consistency with ``registry_path``.

    Returns a list of error strings (empty means valid).
    """
    problems: list[str] = []
    try:
        raw = load_frozen_ledger(ledger_path)
    except AuditError as error:
        return [str(error)]

    recorded_seal = raw.get("ledger_sha256")
    if not isinstance(recorded_seal, str) or len(recorded_seal) != 64:
        problems.append("frozen ledger: missing or malformed ledger_sha256")
    else:
        body = {k: v for k, v in raw.items() if k != "ledger_sha256"}
        computed_seal = _sha256_json(body)
        if computed_seal != recorded_seal:
            problems.append(
                f"frozen ledger: ledger_sha256 mismatch "
                f"(recorded {recorded_seal[:12]}..., computed {computed_seal[:12]}...)"
            )

    try:
        registry = Registry.load(registry_path)
    except (OSError, RegistryError) as error:
        problems.append(f"frozen ledger: cannot read registry {registry_path}: {error}")
        return problems

    reg_by_name = {b.name: b for b in registry.benchmarks}
    frozen_records = raw.get("frozen_benchmarks", [])
    frozen_names = [str(row["name"]) for row in frozen_records]

    matched_benchmarks: list[Benchmark] = []
    for row in frozen_records:
        name = str(row["name"])
        if name not in reg_by_name:
            problems.append(f"frozen ledger: benchmark {name!r} removed from registry")
            continue
        current = reg_by_name[name]
        matched_benchmarks.append(current)
        current_row = _canonical_benchmark_record(current)
        for field_name in ("value", "unit", "command", "key", "out", "revision", "checkpoint", "tolerance"):
            if current_row[field_name] != row.get(field_name):
                problems.append(
                    f"frozen ledger: {name}.{field_name} changed "
                    f"({row.get(field_name)!r} -> {current_row[field_name]!r})"
                )

    if len(matched_benchmarks) == len(frozen_records):
        computed_reg_sha = canonical_registry_sha256(matched_benchmarks)
        if computed_reg_sha != raw.get("registry_sha256"):
            problems.append(
                "frozen ledger: registry_sha256 mismatch against current registry entries"
            )

    if not allow_extra:
        extras = sorted(set(reg_by_name) - set(frozen_names))
        if extras:
            problems.append(
                f"frozen ledger: {len(extras)} unfrozen benchmark(s) in registry: "
                + ", ".join(extras)
            )

    for entry_raw in raw.get("entries", []):
        status = entry_raw.get("status")
        if status not in AUDIT_STATUSES:
            problems.append(f"frozen ledger: unknown status {status!r} for {entry_raw.get('name')!r}")
        elif status != "exact":
            cat = entry_raw.get("cause_category")
            note = entry_raw.get("cause_note")
            if cat not in CAUSE_CATEGORIES or not str(note or "").strip():
                problems.append(
                    f"frozen ledger: non-exact entry {entry_raw.get('name')!r} "
                    f"lacks a valid cause annotation"
                )

    return problems


__all__ = [
    "AUDIT_STATUSES",
    "AuditEntry",
    "AuditError",
    "CAUSE_CATEGORIES",
    "CommandGroup",
    "EXACT_EPSILON",
    "LEDGER_FORMAT",
    "attach_causes",
    "canonical_registry_sha256",
    "capture_environment",
    "classify_audit_entry",
    "detect_missing_paths",
    "freeze_ledger",
    "group_by_command",
    "load_frozen_ledger",
    "run_audit",
    "summarise_audit",
    "verify_frozen_ledger",
]
