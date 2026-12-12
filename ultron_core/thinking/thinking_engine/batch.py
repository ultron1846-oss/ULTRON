"""
Batch processing engine for the thinking engine.

Provides batch item management, batch result tracking, concurrency control,
and batch export with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import uuid


@dataclass
class BatchItem:
    """A single item in a batch."""

    item_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    prompt: str | list[int] = ""
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    completed: bool = False
    processing_time_ms: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "prompt": self.prompt,
            "result": self.result,
            "error": self.error,
            "completed": self.completed,
            "processing_time_ms": self.processing_time_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BatchItem":
        return cls(
            item_id=data.get("item_id", str(uuid.uuid4())[:8]),
            prompt=data.get("prompt", ""),
            result=data.get("result"),
            error=data.get("error"),
            completed=data.get("completed", False),
            processing_time_ms=data.get("processing_time_ms"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BatchItem):
            return NotImplemented
        return self.item_id == other.item_id

    def __hash__(self) -> int:
        return hash(self.item_id)

    def __str__(self) -> str:
        return f"BatchItem(id={self.item_id}, completed={self.completed})"


@dataclass
class BatchResult:
    """Result of a batch generation."""

    batch_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    items: list[BatchItem] = field(default_factory=list)
    total_items: int = 0
    completed_items: int = 0
    failed_items: int = 0

    @property
    def success_rate(self) -> float:
        if self.total_items == 0:
            return 0.0
        return self.completed_items / self.total_items

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "items": [i.to_dict() for i in self.items],
            "total_items": self.total_items,
            "completed_items": self.completed_items,
            "failed_items": self.failed_items,
            "success_rate": self.success_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BatchResult":
        return cls(
            batch_id=data.get("batch_id", str(uuid.uuid4())[:8]),
            items=[BatchItem.from_dict(i) for i in data.get("items", [])],
            total_items=data.get("total_items", 0),
            completed_items=data.get("completed_items", 0),
            failed_items=data.get("failed_items", 0),
        )

    def clone(self) -> "BatchResult":
        return BatchResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BatchResult):
            return NotImplemented
        return self.batch_id == other.batch_id

    def __hash__(self) -> int:
        return hash(self.batch_id)

    def __str__(self) -> str:
        return f"BatchResult(total={self.total_items}, completed={self.completed_items})"


@dataclass
class BatchConfig:
    """Configuration for batch processing."""

    max_workers: int = 4
    max_batch_size: int = 32
    prefetch_factor: int = 2
    enable_concurrency: bool = True
    timeout_seconds: float = 300.0
    retry_count: int = 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_workers": self.max_workers,
            "max_batch_size": self.max_batch_size,
            "prefetch_factor": self.prefetch_factor,
            "enable_concurrency": self.enable_concurrency,
            "timeout_seconds": self.timeout_seconds,
            "retry_count": self.retry_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BatchConfig":
        return cls(
            max_workers=data.get("max_workers", 4),
            max_batch_size=data.get("max_batch_size", 32),
            prefetch_factor=data.get("prefetch_factor", 2),
            enable_concurrency=data.get("enable_concurrency", True),
            timeout_seconds=data.get("timeout_seconds", 300.0),
            retry_count=data.get("retry_count", 3),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BatchConfig):
            return NotImplemented
        return self.max_workers == other.max_workers

    def __hash__(self) -> int:
        return hash(self.max_workers)

    def __str__(self) -> str:
        return f"BatchConfig(workers={self.max_workers}, batch_size={self.max_batch_size})"


__all__ = [
    "BatchItem",
    "BatchResult",
    "BatchConfig",
]