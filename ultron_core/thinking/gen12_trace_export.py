"""
Generation 12 — Reasoning trace export.

Thinking traces are saved as JSONL for audit and training with SHA-256 integrity.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ultron_core.lm import UltronLM

__all__ = [
    "ReasoningTrace",
    "TraceExporter",
    "TraceVerifier",
    "export_trace",
    "export_traces",
    "verify_trace",
    "load_traces",
    "verify_trace_file",
    "build_trace_from_result",
]


@dataclass
class ReasoningTrace:
    trace_id: str
    prompt: list[int]
    prompt_text: str
    thinking: str
    answer: str
    thinking_tokens: int
    answer_tokens: int
    confidence: float
    difficulty_score: float
    tool_calls: list[dict[str, Any]]
    phases: list[dict[str, Any]]
    timestamp: str
    generation: int = 12
    sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_hash: bool = True) -> dict[str, Any]:
        data = {
            "trace_id": self.trace_id,
            "prompt": list(self.prompt),
            "prompt_text": self.prompt_text,
            "thinking": self.thinking,
            "answer": self.answer,
            "thinking_tokens": self.thinking_tokens,
            "answer_tokens": self.answer_tokens,
            "confidence": self.confidence,
            "difficulty_score": self.difficulty_score,
            "tool_calls": list(self.tool_calls),
            "phases": list(self.phases),
            "timestamp": self.timestamp,
            "generation": self.generation,
            "metadata": dict(self.metadata),
        }
        if include_hash and self.sha256:
            data["sha256"] = self.sha256
        return data

    def compute_sha256(self) -> str:
        content = {k: v for k, v in self.to_dict(include_hash=False).items()
                   if k not in ("sha256", "trace_id")}
        canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def compute_trace_id(self) -> str:
        content = f"{self.prompt_text}{self.thinking}{self.answer}"
        return hashlib.sha256(content.encode()).hexdigest()


@dataclass
class TraceExportResult:
    traces_exported: int
    file_path: str
    bytes_written: int
    export_time_ms: float


class TraceExporter:
    def __init__(
        self,
        trace_path: Optional[str | Path] = None,
        auto_export: bool = False,
        compress: bool = False,
    ) -> None:
        self.trace_path = Path(trace_path) if trace_path else None
        self.auto_export = auto_export
        self.compress = compress
        self._export_count = 0
        self._total_bytes = 0

    def export_trace(self, trace: ReasoningTrace, path: Optional[str | Path] = None) -> TraceExportResult:
        target = Path(path) if path else self.trace_path
        if target is None:
            raise ValueError("no trace path configured")
        start = time.perf_counter()
        trace.trace_id = trace.compute_trace_id()
        trace.sha256 = trace.compute_sha256()
        trace.timestamp = datetime.now(timezone.utc).isoformat()
        line = json.dumps(trace.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        line_bytes = line.encode()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("ab") as f:
            f.write(line_bytes)
        elapsed = (time.perf_counter() - start) * 1000.0
        self._export_count += 1
        self._total_bytes += len(line_bytes)
        return TraceExportResult(1, str(target), len(line_bytes), elapsed)

    def export_traces(self, traces: list[ReasoningTrace], path: Optional[str | Path] = None) -> TraceExportResult:
        target = Path(path) if path else self.trace_path
        if target is None:
            raise ValueError("no trace path configured")
        start = time.perf_counter()
        total_bytes = 0
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("ab") as f:
            for trace in traces:
                trace.trace_id = trace.compute_trace_id()
                trace.sha256 = trace.compute_sha256()
                trace.timestamp = datetime.now(timezone.utc).isoformat()
                line = json.dumps(trace.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
                line_bytes = line.encode()
                f.write(line_bytes)
                total_bytes += len(line_bytes)
        elapsed = (time.perf_counter() - start) * 1000.0
        self._export_count += len(traces)
        self._total_bytes += total_bytes
        return TraceExportResult(len(traces), str(target), total_bytes, elapsed)


class TraceVerifier:
    def verify_trace(self, trace_dict: dict[str, Any]) -> bool:
        stored_hash = trace_dict.get("sha256", "")
        if not stored_hash:
            return False
        content = {k: v for k, v in trace_dict.items() if k not in ("sha256", "trace_id")}
        canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
        expected = hashlib.sha256(canonical.encode()).hexdigest()
        return stored_hash == expected

    def verify_trace_id(self, trace_dict: dict[str, Any]) -> bool:
        stored_id = trace_dict.get("trace_id", "")
        if not stored_id:
            return False
        content = f"{trace_dict.get('prompt_text', '')}{trace_dict.get('thinking', '')}{trace_dict.get('answer', '')}"
        expected = hashlib.sha256(content.encode()).hexdigest()
        return stored_id == expected

    def verify_trace_file(self, path: str | Path) -> list[str]:
        errors: list[str] = []
        target = Path(path)
        if not target.exists():
            return [f"file not found: {target}"]
        with target.open("r") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    trace = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"line {line_num}: invalid JSON: {exc}")
                    continue
                if not self.verify_trace(trace):
                    errors.append(f"line {line_num}: SHA-256 mismatch")
                if not self.verify_trace_id(trace):
                    errors.append(f"line {line_num}: trace_id mismatch")
        return errors


def export_trace(trace: ReasoningTrace, path: str | Path) -> TraceExportResult:
    exporter = TraceExporter(trace_path=path)
    return exporter.export_trace(trace)


def export_traces(traces: list[ReasoningTrace], path: str | Path) -> TraceExportResult:
    exporter = TraceExporter(trace_path=path)
    return exporter.export_traces(traces)


def verify_trace(trace_dict: dict[str, Any]) -> bool:
    return TraceVerifier().verify_trace(trace_dict)


def verify_trace_file(path: str | Path) -> list[str]:
    return TraceVerifier().verify_trace_file(path)


def load_traces(path: str | Path, verify: bool = True) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    target = Path(path)
    if not target.exists():
        return traces
    verifier = TraceVerifier()
    with target.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                trace = json.loads(line)
            except json.JSONDecodeError:
                continue
            if verify and not verifier.verify_trace(trace):
                continue
            traces.append(trace)
    return traces


def build_trace_from_result(
    result: dict[str, Any],
    prompt_ids: list[int],
    prompt_text: str,
    generation: int = 12,
) -> ReasoningTrace:
    return ReasoningTrace(
        trace_id="",
        prompt=list(prompt_ids),
        prompt_text=prompt_text,
        thinking=result.get("thinking", ""),
        answer=result.get("answer", ""),
        thinking_tokens=result.get("thinking_tokens", 0),
        answer_tokens=result.get("answer_tokens", 0),
        confidence=result.get("thinking_quality", 0.0),
        difficulty_score=result.get("difficulty_score", 0.0),
        tool_calls=result.get("tool_calls", []),
        phases=result.get("phases", []),
        timestamp=datetime.now(timezone.utc).isoformat(),
        generation=generation,
        metadata={
            "thinking_visible": result.get("thinking_visible", True),
            "thinking_budget": result.get("thinking_budget", 0),
        },
    )
