"""
Streaming pipeline for the thinking engine.

Provides streaming chunk management, streaming result tracking,
TTFT/TTFA timing, and backpressure handling with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


@dataclass
class StreamingChunk:
    """A single streaming chunk."""

    chunk_index: int
    chunk_type: str
    content: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    size_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "chunk_type": self.chunk_type,
            "content": self.content,
            "timestamp": self.timestamp,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StreamingChunk":
        return cls(
            chunk_index=data["chunk_index"],
            chunk_type=data["chunk_type"],
            content=data["content"],
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
            size_bytes=data.get("size_bytes", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StreamingChunk):
            return NotImplemented
        return self.chunk_index == other.chunk_index

    def __hash__(self) -> int:
        return hash(self.chunk_index)

    def __str__(self) -> str:
        return f"StreamingChunk({self.chunk_index}:{self.chunk_type})"


@dataclass
class StreamingResult:
    """Result of a streaming generation."""

    chunks: list[StreamingChunk] = field(default_factory=list)
    total_chunks: int = 0
    ttft_seconds: Optional[float] = None
    ttfa_seconds: Optional[float] = None
    completed: bool = False
    stream_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunks": [c.to_dict() for c in self.chunks],
            "total_chunks": self.total_chunks,
            "ttft_seconds": self.ttft_seconds,
            "ttfa_seconds": self.ttfa_seconds,
            "completed": self.completed,
            "stream_id": self.stream_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StreamingResult":
        return cls(
            chunks=[StreamingChunk.from_dict(c) for c in data.get("chunks", [])],
            total_chunks=data.get("total_chunks", 0),
            ttft_seconds=data.get("ttft_seconds"),
            ttfa_seconds=data.get("ttfa_seconds"),
            completed=data.get("completed", False),
            stream_id=data.get("stream_id", ""),
        )

    def clone(self) -> "StreamingResult":
        return StreamingResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StreamingResult):
            return NotImplemented
        return self.stream_id == other.stream_id

    def __hash__(self) -> int:
        return hash(self.stream_id)

    def __str__(self) -> str:
        return f"StreamingResult(chunks={self.total_chunks}, completed={self.completed})"


@dataclass
class StreamingEvent:
    """A streaming lifecycle event."""

    event_id: str = ""
    event_type: str = ""  # start, chunk, done, error
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StreamingEvent":
        return cls(
            event_id=data.get("event_id", ""),
            event_type=data.get("event_type", ""),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StreamingEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __str__(self) -> str:
        return f"StreamingEvent({self.event_type})"


__all__ = [
    "StreamingChunk",
    "StreamingResult",
    "StreamingEvent",
]