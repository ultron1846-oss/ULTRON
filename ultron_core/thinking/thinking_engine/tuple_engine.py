"""
Tuple engine for the thinking engine.

Provides tuple definitions, tuple elements, tuple operations, tuple
statistics, and tuple configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class TupleDefinition:
    """A single tuple definition."""

    tuple_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    element_types: list[str] = field(default_factory=list)  # ["string", "int", ...]
    max_size: int = 1000
    immutable: bool = True
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tuple_id": self.tuple_id,
            "name": self.name,
            "element_types": self.element_types,
            "max_size": self.max_size,
            "immutable": self.immutable,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TupleDefinition":
        return cls(
            tuple_id=data.get("tuple_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            element_types=data.get("element_types", []),
            max_size=data.get("max_size", 1000),
            immutable=data.get("immutable", True),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TupleDefinition):
            return NotImplemented
        return self.tuple_id == other.tuple_id

    def __hash__(self) -> int:
        return hash(self.tuple_id)

    def __str__(self) -> str:
        return f"TupleDefinition({self.name}, types={self.element_types}, immutable={self.immutable})"


@dataclass
class TupleElement:
    """An element in a tuple."""

    element_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    tuple_id: str = ""
    index: int = 0
    value: Any = None
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "element_id": self.element_id,
            "tuple_id": self.tuple_id,
            "index": self.index,
            "value": str(self.value) if self.value is not None else None,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TupleElement":
        return cls(
            element_id=data.get("element_id", str(uuid.uuid4())[:16]),
            tuple_id=data.get("tuple_id", ""),
            index=data.get("index", 0),
            value=data.get("value"),
            created_at=data.get("created_at", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TupleElement):
            return NotImplemented
        return self.element_id == other.element_id

    def __hash__(self) -> int:
        return hash(self.element_id)

    def __str__(self) -> str:
        return f"TupleElement(index={self.index}, value={self.value})"


@dataclass
class TupleOperation:
    """A tuple operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    tuple_id: str = ""
    operation_type: str = "create"  # create, get, unpack, compare
    element_index: Optional[int] = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "tuple_id": self.tuple_id,
            "operation_type": self.operation_type,
            "element_index": self.element_index,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TupleOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            tuple_id=data.get("tuple_id", ""),
            operation_type=data.get("operation_type", "create"),
            element_index=data.get("element_index"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TupleOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"TupleOperation({self.operation_type}, success={self.success})"


@dataclass
class TupleManager:
    """A manager of tuples."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    tuples: dict[str, TupleDefinition] = field(default_factory=dict)
    elements: dict[str, list[TupleElement]] = field(default_factory=dict)
    operations: list[TupleOperation] = field(default_factory=list)

    def create_tuple(self, tuple_def: TupleDefinition) -> None:
        """Create a new tuple definition."""
        self.tuples[tuple_def.tuple_id] = tuple_def
        self.elements[tuple_def.tuple_id] = []

    def delete_tuple(self, tuple_id: str) -> bool:
        """Delete a tuple. Returns True if deleted."""
        if tuple_id in self.tuples:
            del self.tuples[tuple_id]
            del self.elements[tuple_id]
            return True
        return False

    def get_tuple(self, tuple_id: str) -> Optional[TupleDefinition]:
        """Get a tuple by ID."""
        return self.tuples.get(tuple_id)

    def set_element(self, tuple_id: str, index: int, value: Any) -> Optional[str]:
        """Set an element at a specific index."""
        if tuple_id not in self.tuples:
            return None
        tuple_def = self.tuples[tuple_id]
        if tuple_def.immutable and self.elements[tuple_id]:
            return None  # Cannot modify immutable tuple after creation
        # Ensure elements list is large enough
        elements = self.elements[tuple_id]
        while len(elements) <= index:
            elements.append(TupleElement(
                tuple_id=tuple_id,
                index=len(elements),
                value=None,
                created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            ))
        if index < len(elements):
            elements[index].value = value
            return elements[index].element_id
        return None

    def get_element(self, tuple_id: str, index: int) -> Optional[Any]:
        """Get an element value at a specific index."""
        if tuple_id not in self.elements or index < 0 or index >= len(self.elements[tuple_id]):
            return None
        return self.elements[tuple_id][index].value

    def unpack(self, tuple_id: str) -> list[Any]:
        """Unpack a tuple into a list of values."""
        if tuple_id not in self.elements:
            return []
        return [e.value for e in self.elements[tuple_id]]

    def compare(self, tuple_id1: str, tuple_id2: str) -> bool:
        """Compare two tuples for equality."""
        vals1 = self.unpack(tuple_id1)
        vals2 = self.unpack(tuple_id2)
        return vals1 == vals2

    def tuple_count(self) -> int:
        """Return the number of tuples."""
        return len(self.tuples)

    def total_element_count(self) -> int:
        """Return the total number of elements across all tuples."""
        return sum(len(elems) for elems in self.elements.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "tuples": {tid: t.to_dict() for tid, t in self.tuples.items()},
            "elements": {
                tid: [e.to_dict() for e in els] for tid, els in self.elements.items()
            },
            "operations": [o.to_dict() for o in self.operations],
            "tuple_count": self.tuple_count(),
            "total_element_count": self.total_element_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TupleManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            tuples={tid: TupleDefinition.from_dict(t) for tid, t in data.get("tuples", {}).items()},
            elements={
                tid: [TupleElement.from_dict(e) for e in els]
                for tid, els in data.get("elements", {}).items()
            },
            operations=[TupleOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "TupleManager":
        return TupleManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TupleManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"TupleManager({self.name}, tuples={self.tuple_count()}, elements={self.total_element_count()})"


@dataclass
class TupleConfig:
    """Tuple engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_tuples: int = 1000
    default_max_size: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_tuples": self.max_tuples,
            "default_max_size": self.default_max_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TupleConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_tuples=data.get("max_tuples", 1000),
            default_max_size=data.get("default_max_size", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TupleConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"TupleConfig({self.name}, max_tuples={self.max_tuples})"


__all__ = [
    "TupleDefinition",
    "TupleElement",
    "TupleOperation",
    "TupleManager",
    "TupleConfig",
]