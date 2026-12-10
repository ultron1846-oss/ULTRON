"""
Heap engine for the thinking engine.

Provides heap definitions, heap nodes, heap operations, heap
statistics, and heap configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class HeapDefinition:
    """A single heap definition."""

    heap_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    heap_type: str = "min"  # min, max
    max_size: int = 10_000
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "heap_id": self.heap_id,
            "name": self.name,
            "heap_type": self.heap_type,
            "max_size": self.max_size,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HeapDefinition":
        return cls(
            heap_id=data.get("heap_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            heap_type=data.get("heap_type", "min"),
            max_size=data.get("max_size", 10_000),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HeapDefinition):
            return NotImplemented
        return self.heap_id == other.heap_id

    def __hash__(self) -> int:
        return hash(self.heap_id)

    def __str__(self) -> str:
        return f"HeapDefinition({self.name}, type={self.heap_type}, max_size={self.max_size})"


@dataclass
class HeapNode:
    """A node in a heap."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    heap_id: str = ""
    priority: float = 0.0
    value: Any = None
    inserted_at: str = ""
    removed_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "heap_id": self.heap_id,
            "priority": self.priority,
            "value": str(self.value) if self.value is not None else None,
            "inserted_at": self.inserted_at,
            "removed_at": self.removed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HeapNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            heap_id=data.get("heap_id", ""),
            priority=data.get("priority", 0.0),
            value=data.get("value"),
            inserted_at=data.get("inserted_at", ""),
            removed_at=data.get("removed_at"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HeapNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"HeapNode(priority={self.priority}, removed={self.removed_at is not None})"


@dataclass
class HeapOperation:
    """A heap operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    heap_id: str = ""
    operation_type: str = "insert"  # insert, extract, peek, clear
    node_id: Optional[str] = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "heap_id": self.heap_id,
            "operation_type": self.operation_type,
            "node_id": self.node_id,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HeapOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            heap_id=data.get("heap_id", ""),
            operation_type=data.get("operation_type", "insert"),
            node_id=data.get("node_id"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HeapOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"HeapOperation({self.operation_type}, success={self.success})"


@dataclass
class HeapManager:
    """A manager of heaps."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    heaps: dict[str, HeapDefinition] = field(default_factory=dict)
    nodes: dict[str, list[HeapNode]] = field(default_factory=dict)
    operations: list[HeapOperation] = field(default_factory=list)

    def create_heap(self, heap: HeapDefinition) -> None:
        """Create a new heap."""
        self.heaps[heap.heap_id] = heap
        self.nodes[heap.heap_id] = []

    def delete_heap(self, heap_id: str) -> bool:
        """Delete a heap. Returns True if deleted."""
        if heap_id in self.heaps:
            del self.heaps[heap_id]
            del self.nodes[heap_id]
            return True
        return False

    def get_heap(self, heap_id: str) -> Optional[HeapDefinition]:
        """Get a heap by ID."""
        return self.heaps.get(heap_id)

    def insert(self, heap_id: str, value: Any, priority: float = 0.0) -> Optional[str]:
        """Insert a value into a heap."""
        if heap_id not in self.heaps:
            return None
        heap = self.heaps[heap_id]
        if len(self.nodes[heap_id]) >= heap.max_size:
            return None
        node = HeapNode(
            heap_id=heap_id,
            priority=priority,
            value=value,
            inserted_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.nodes[heap_id].append(node)
        # Sort based on heap type
        reverse = heap.heap_type == "max"
        self.nodes[heap_id].sort(key=lambda n: n.priority, reverse=reverse)
        return node.node_id

    def extract(self, heap_id: str) -> Optional[HeapNode]:
        """Extract the top node from a heap."""
        if heap_id not in self.heaps or not self.nodes[heap_id]:
            return None
        node = self.nodes[heap_id].pop(0)
        node.removed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return node

    def peek(self, heap_id: str) -> Optional[HeapNode]:
        """Peek at the top node without removing it."""
        if heap_id not in self.heaps or not self.nodes[heap_id]:
            return None
        return self.nodes[heap_id][0]

    def clear(self, heap_id: str) -> int:
        """Clear all nodes from a heap. Returns count cleared."""
        if heap_id not in self.heaps:
            return 0
        count = len(self.nodes[heap_id])
        self.nodes[heap_id] = []
        return count

    def heap_count(self) -> int:
        """Return the number of heaps."""
        return len(self.heaps)

    def total_node_count(self) -> int:
        """Return the total number of nodes across all heaps."""
        return sum(len(nodes) for nodes in self.nodes.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "heaps": {hid: h.to_dict() for hid, h in self.heaps.items()},
            "nodes": {
                hid: [n.to_dict() for n in nds] for hid, nds in self.nodes.items()
            },
            "operations": [o.to_dict() for o in self.operations],
            "heap_count": self.heap_count(),
            "total_node_count": self.total_node_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HeapManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            heaps={hid: HeapDefinition.from_dict(h) for hid, h in data.get("heaps", {}).items()},
            nodes={
                hid: [HeapNode.from_dict(n) for n in nds]
                for hid, nds in data.get("nodes", {}).items()
            },
            operations=[HeapOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "HeapManager":
        return HeapManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HeapManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"HeapManager({self.name}, heaps={self.heap_count()}, nodes={self.total_node_count()})"


@dataclass
class HeapConfig:
    """Heap engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_heaps: int = 1000
    default_max_size: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_heaps": self.max_heaps,
            "default_max_size": self.default_max_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HeapConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_heaps=data.get("max_heaps", 1000),
            default_max_size=data.get("default_max_size", 10_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HeapConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"HeapConfig({self.name}, max_heaps={self.max_heaps})"


__all__ = [
    "HeapDefinition",
    "HeapNode",
    "HeapOperation",
    "HeapManager",
    "HeapConfig",
]