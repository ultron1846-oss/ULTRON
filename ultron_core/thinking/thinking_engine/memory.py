"""
Memory system for the thinking engine.

Provides memory entry management, query processing, retrieval results,
and memory consolidation with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import uuid


@dataclass
class MemoryEntry:
    """A single memory entry."""

    entry_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    content: str = ""
    entry_type: str = "general"  # general, thinking, answer, tool, claim
    confidence: float = 0.8
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    access_count: int = 0
    last_accessed: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def record_access(self) -> None:
        """Record an access to this entry."""
        self.access_count += 1
        self.last_accessed = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "content": self.content,
            "entry_type": self.entry_type,
            "confidence": self.confidence,
            "created_at": self.created_at,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed,
            "tags": self.tags,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryEntry":
        return cls(
            entry_id=data.get("entry_id", str(uuid.uuid4())[:8]),
            content=data.get("content", ""),
            entry_type=data.get("entry_type", "general"),
            confidence=data.get("confidence", 0.8),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
            access_count=data.get("access_count", 0),
            last_accessed=data.get("last_accessed"),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
        )

    def clone(self) -> "MemoryEntry":
        return MemoryEntry.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MemoryEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"MemoryEntry({self.entry_type}, conf={self.confidence:.2f})"


@dataclass
class MemoryQuery:
    """A query to the memory system."""

    query_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    query_text: str = ""
    top_k: int = 5
    min_confidence: float = 0.0
    entry_types: Optional[list[str]] = None
    tags: Optional[list[str]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query_text": self.query_text,
            "top_k": self.top_k,
            "min_confidence": self.min_confidence,
            "entry_types": self.entry_types,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryQuery":
        return cls(
            query_id=data.get("query_id", str(uuid.uuid4())[:8]),
            query_text=data.get("query_text", ""),
            top_k=data.get("top_k", 5),
            min_confidence=data.get("min_confidence", 0.0),
            entry_types=data.get("entry_types"),
            tags=data.get("tags"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MemoryQuery):
            return NotImplemented
        return self.query_id == other.query_id

    def __hash__(self) -> int:
        return hash(self.query_id)

    def __str__(self) -> str:
        return f"MemoryQuery(text={self.query_text[:30]}..., top_k={self.top_k})"


@dataclass
class MemoryResult:
    """Result of a memory query."""

    query: MemoryQuery
    entries: list[MemoryEntry] = field(default_factory=list)
    total_found: int = 0
    search_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query.to_dict(),
            "entries": [e.to_dict() for e in self.entries],
            "total_found": self.total_found,
            "search_time_ms": self.search_time_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryResult":
        return cls(
            query=MemoryQuery.from_dict(data["query"]),
            entries=[MemoryEntry.from_dict(e) for e in data.get("entries", [])],
            total_found=data.get("total_found", 0),
            search_time_ms=data.get("search_time_ms", 0.0),
        )

    def clone(self) -> "MemoryResult":
        return MemoryResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MemoryResult):
            return NotImplemented
        return self.query == other.query

    def __hash__(self) -> int:
        return hash(self.query.query_id)

    def __str__(self) -> str:
        return f"MemoryResult(entries={len(self.entries)}, found={self.total_found})"


__all__ = [
    "MemoryEntry",
    "MemoryQuery",
    "MemoryResult",
]