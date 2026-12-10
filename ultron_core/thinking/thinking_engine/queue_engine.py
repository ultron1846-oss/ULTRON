"""
Queue engine for the thinking engine.

Provides queue definitions, queue items, queue operations, queue
statistics, and queue configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class QueueDefinition:
    """A single queue definition."""

    queue_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    queue_type: str = "fifo"  # fifo, lifo, priority
    max_size: int = 10_000
    enabled: bool = True
    auto_expire_seconds: Optional[int] = None
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "queue_id": self.queue_id,
            "name": self.name,
            "queue_type": self.queue_type,
            "max_size": self.max_size,
            "enabled": self.enabled,
            "auto_expire_seconds": self.auto_expire_seconds,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueueDefinition":
        return cls(
            queue_id=data.get("queue_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            queue_type=data.get("queue_type", "fifo"),
            max_size=data.get("max_size", 10_000),
            enabled=data.get("enabled", True),
            auto_expire_seconds=data.get("auto_expire_seconds"),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QueueDefinition):
            return NotImplemented
        return self.queue_id == other.queue_id

    def __hash__(self) -> int:
        return hash(self.queue_id)

    def __str__(self) -> str:
        return f"QueueDefinition({self.name}, type={self.queue_type}, max_size={self.max_size})"


@dataclass
class QueueItem:
    """A single item in a queue."""

    item_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    queue_id: str = ""
    payload: Any = None
    priority: int = 0
    enqueued_at: str = ""
    dequeued_at: Optional[str] = None
    attempt_count: int = 0
    max_attempts: int = 3
    status: str = "pending"  # pending, processing, completed, failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "queue_id": self.queue_id,
            "payload": str(self.payload) if self.payload is not None else None,
            "priority": self.priority,
            "enqueued_at": self.enqueued_at,
            "dequeued_at": self.dequeued_at,
            "attempt_count": self.attempt_count,
            "max_attempts": self.max_attempts,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueueItem":
        return cls(
            item_id=data.get("item_id", str(uuid.uuid4())[:16]),
            queue_id=data.get("queue_id", ""),
            payload=data.get("payload"),
            priority=data.get("priority", 0),
            enqueued_at=data.get("enqueued_at", ""),
            dequeued_at=data.get("dequeued_at"),
            attempt_count=data.get("attempt_count", 0),
            max_attempts=data.get("max_attempts", 3),
            status=data.get("status", "pending"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QueueItem):
            return NotImplemented
        return self.item_id == other.item_id

    def __hash__(self) -> int:
        return hash(self.item_id)

    def __str__(self) -> str:
        return f"QueueItem(id={self.item_id[:8]}, priority={self.priority}, status={self.status})"


@dataclass
class QueueOperation:
    """A queue operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    queue_id: str = ""
    operation_type: str = "enqueue"  # enqueue, dequeue, peek, clear
    item_id: Optional[str] = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "queue_id": self.queue_id,
            "operation_type": self.operation_type,
            "item_id": self.item_id,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueueOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            queue_id=data.get("queue_id", ""),
            operation_type=data.get("operation_type", "enqueue"),
            item_id=data.get("item_id"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QueueOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"QueueOperation({self.operation_type}, success={self.success})"


@dataclass
class QueueManager:
    """A manager of queues."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    queues: dict[str, QueueDefinition] = field(default_factory=dict)
    items: dict[str, list[QueueItem]] = field(default_factory=dict)
    operations: list[QueueOperation] = field(default_factory=list)

    def create_queue(self, queue: QueueDefinition) -> None:
        """Create a new queue."""
        self.queues[queue.queue_id] = queue
        self.items[queue.queue_id] = []

    def delete_queue(self, queue_id: str) -> bool:
        """Delete a queue. Returns True if deleted."""
        if queue_id in self.queues:
            del self.queues[queue_id]
            del self.items[queue_id]
            return True
        return False

    def get_queue(self, queue_id: str) -> Optional[QueueDefinition]:
        """Get a queue by ID."""
        return self.queues.get(queue_id)

    def enqueue(self, queue_id: str, item: QueueItem) -> bool:
        """Enqueue an item."""
        if queue_id not in self.queues:
            return False
        queue = self.queues[queue_id]
        if len(self.items[queue_id]) >= queue.max_size:
            return False
        self.items[queue_id].append(item)
        if queue.queue_type == "priority":
            self.items[queue_id].sort(key=lambda i: i.priority, reverse=True)
        return True

    def dequeue(self, queue_id: str) -> Optional[QueueItem]:
        """Dequeue an item."""
        if queue_id not in self.queues or not self.items[queue_id]:
            return None
        queue = self.queues[queue_id]
        if queue.queue_type == "lifo":
            item = self.items[queue_id].pop()
        else:
            item = self.items[queue_id].pop(0)
        item.dequeued_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        item.status = "completed"
        return item

    def peek(self, queue_id: str) -> Optional[QueueItem]:
        """Peek at the next item without removing it."""
        if queue_id not in self.queues or not self.items[queue_id]:
            return None
        if self.queues[queue_id].queue_type == "lifo":
            return self.items[queue_id][-1]
        return self.items[queue_id][0]

    def queue_count(self) -> int:
        """Return the number of queues."""
        return len(self.queues)

    def total_item_count(self) -> int:
        """Return the total number of items across all queues."""
        return sum(len(items) for items in self.items.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "queues": {qid: q.to_dict() for qid, q in self.queues.items()},
            "items": {
                qid: [i.to_dict() for i in items] for qid, items in self.items.items()
            },
            "operations": [o.to_dict() for o in self.operations],
            "queue_count": self.queue_count(),
            "total_item_count": self.total_item_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueueManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            queues={qid: QueueDefinition.from_dict(q) for qid, q in data.get("queues", {}).items()},
            items={
                qid: [QueueItem.from_dict(i) for i in items]
                for qid, items in data.get("items", {}).items()
            },
            operations=[QueueOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "QueueManager":
        return QueueManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QueueManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"QueueManager({self.name}, queues={self.queue_count()}, items={self.total_item_count()})"


@dataclass
class QueueConfig:
    """Queue engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_queues: int = 1000
    default_max_size: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_queues": self.max_queues,
            "default_max_size": self.default_max_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueueConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_queues=data.get("max_queues", 1000),
            default_max_size=data.get("default_max_size", 10_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QueueConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"QueueConfig({self.name}, max_queues={self.max_queues})"


__all__ = [
    "QueueDefinition",
    "QueueItem",
    "QueueOperation",
    "QueueManager",
    "QueueConfig",
]