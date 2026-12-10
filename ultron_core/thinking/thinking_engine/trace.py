"""
Trace export system for the thinking engine.

Provides trace entry management, trace summarisation, multi-format export,
and trace hashing with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import hashlib
import json
import uuid


@dataclass
class TraceEntry:
    """A single trace entry."""

    entry_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    stage: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    data: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "stage": self.stage,
            "timestamp": self.timestamp,
            "data": self.data,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraceEntry":
        return cls(
            entry_id=data.get("entry_id", str(uuid.uuid4())[:8]),
            stage=data.get("stage", ""),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
            data=data.get("data", {}),
            duration_ms=data.get("duration_ms", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraceEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"TraceEntry({self.stage}, {self.duration_ms}ms)"


@dataclass
class TraceSummary:
    """Summary of a complete trace."""

    summary_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    total_entries: int = 0
    stages: list[str] = field(default_factory=list)
    total_duration_ms: float = 0.0
    hash: Optional[str] = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def compute_hash(self, entries: list[TraceEntry]) -> str:
        """Compute a SHA-256 hash of the trace entries."""
        raw = json.dumps(
            [e.to_dict() for e in entries], sort_keys=True, default=str
        ).encode()
        self.hash = hashlib.sha256(raw).hexdigest()
        return self.hash

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_id": self.summary_id,
            "total_entries": self.total_entries,
            "stages": self.stages,
            "total_duration_ms": self.total_duration_ms,
            "hash": self.hash,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraceSummary":
        return cls(
            summary_id=data.get("summary_id", str(uuid.uuid4())[:8]),
            total_entries=data.get("total_entries", 0),
            stages=data.get("stages", []),
            total_duration_ms=data.get("total_duration_ms", 0.0),
            hash=data.get("hash"),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def clone(self) -> "TraceSummary":
        return TraceSummary.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraceSummary):
            return NotImplemented
        return self.total_entries == other.total_entries

    def __hash__(self) -> int:
        return hash(self.total_entries)

    def __str__(self) -> str:
        return f"TraceSummary(entries={self.total_entries}, stages={len(self.stages)})"


@dataclass
class TraceExport:
    """An exported trace in a specific format."""

    export_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    format: str = "json"  # json, text, compressed
    content: str = ""
    size_bytes: int = 0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_id": self.export_id,
            "format": self.format,
            "content": self.content,
            "size_bytes": self.size_bytes,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraceExport":
        return cls(
            export_id=data.get("export_id", str(uuid.uuid4())[:8]),
            format=data.get("format", "json"),
            content=data.get("content", ""),
            size_bytes=data.get("size_bytes", 0),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraceExport):
            return NotImplemented
        return self.export_id == other.export_id

    def __hash__(self) -> int:
        return hash(self.export_id)

    def __str__(self) -> str:
        return f"TraceExport(format={self.format}, size={self.size_bytes})"


__all__ = [
    "TraceEntry",
    "TraceSummary",
    "TraceExport",
]