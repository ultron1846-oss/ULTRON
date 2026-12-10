"""
Set engine for the thinking engine.

Provides set definitions, set elements, set operations, set
statistics, and set configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class SetDefinition:
    """A single set definition."""

    set_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_size: int = 10_000
    element_type: str = "any"  # any, string, int, float, bool
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "set_id": self.set_id,
            "name": self.name,
            "max_size": self.max_size,
            "element_type": self.element_type,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SetDefinition":
        return cls(
            set_id=data.get("set_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_size=data.get("max_size", 10_000),
            element_type=data.get("element_type", "any"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SetDefinition):
            return NotImplemented
        return self.set_id == other.set_id

    def __hash__(self) -> int:
        return hash(self.set_id)

    def __str__(self) -> str:
        return f"SetDefinition({self.name}, type={self.element_type}, max_size={self.max_size})"


@dataclass
class SetElement:
    """An element in a set."""

    element_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    set_id: str = ""
    value: Any = None
    added_at: str = ""
    removed_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "element_id": self.element_id,
            "set_id": self.set_id,
            "value": str(self.value) if self.value is not None else None,
            "added_at": self.added_at,
            "removed_at": self.removed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SetElement":
        return cls(
            element_id=data.get("element_id", str(uuid.uuid4())[:16]),
            set_id=data.get("set_id", ""),
            value=data.get("value"),
            added_at=data.get("added_at", ""),
            removed_at=data.get("removed_at"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SetElement):
            return NotImplemented
        return self.element_id == other.element_id

    def __hash__(self) -> int:
        return hash(self.element_id)

    def __str__(self) -> str:
        return f"SetElement(value={self.value}, removed={self.removed_at is not None})"


@dataclass
class SetOperation:
    """A set operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    set_id: str = ""
    operation_type: str = "add"  # add, remove, clear, union, intersection
    element_id: Optional[str] = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "set_id": self.set_id,
            "operation_type": self.operation_type,
            "element_id": self.element_id,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SetOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            set_id=data.get("set_id", ""),
            operation_type=data.get("operation_type", "add"),
            element_id=data.get("element_id"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SetOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"SetOperation({self.operation_type}, success={self.success})"


@dataclass
class SetManager:
    """A manager of sets."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    sets: dict[str, SetDefinition] = field(default_factory=dict)
    elements: dict[str, list[SetElement]] = field(default_factory=dict)
    operations: list[SetOperation] = field(default_factory=list)

    def create_set(self, set_def: SetDefinition) -> None:
        """Create a new set."""
        self.sets[set_def.set_id] = set_def
        self.elements[set_def.set_id] = []

    def delete_set(self, set_id: str) -> bool:
        """Delete a set. Returns True if deleted."""
        if set_id in self.sets:
            del self.sets[set_id]
            del self.elements[set_id]
            return True
        return False

    def get_set(self, set_id: str) -> Optional[SetDefinition]:
        """Get a set by ID."""
        return self.sets.get(set_id)

    def add_element(self, set_id: str, value: Any) -> Optional[str]:
        """Add an element to a set."""
        if set_id not in self.sets:
            return None
        set_def = self.sets[set_id]
        if len(self.elements[set_id]) >= set_def.max_size:
            return None
        # Check for duplicates
        for elem in self.elements[set_id]:
            if elem.value == value:
                return elem.element_id
        element = SetElement(
            set_id=set_id,
            value=value,
            added_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.elements[set_id].append(element)
        return element.element_id

    def remove_element(self, set_id: str, value: Any) -> bool:
        """Remove an element from a set by value."""
        if set_id not in self.sets:
            return False
        for i, elem in enumerate(self.elements[set_id]):
            if elem.value == value:
                elem.removed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                del self.elements[set_id][i]
                return True
        return False

    def contains(self, set_id: str, value: Any) -> bool:
        """Check if a set contains a value."""
        if set_id not in self.sets:
            return False
        return any(elem.value == value for elem in self.elements[set_id])

    def union(self, set_id1: str, set_id2: str) -> list[Any]:
        """Return the union of two sets."""
        vals1 = {e.value for e in self.elements.get(set_id1, [])}
        vals2 = {e.value for e in self.elements.get(set_id2, [])}
        return list(vals1 | vals2)

    def intersection(self, set_id1: str, set_id2: str) -> list[Any]:
        """Return the intersection of two sets."""
        vals1 = {e.value for e in self.elements.get(set_id1, [])}
        vals2 = {e.value for e in self.elements.get(set_id2, [])}
        return list(vals1 & vals2)

    def difference(self, set_id1: str, set_id2: str) -> list[Any]:
        """Return the difference of two sets (set1 - set2)."""
        vals1 = {e.value for e in self.elements.get(set_id1, [])}
        vals2 = {e.value for e in self.elements.get(set_id2, [])}
        return list(vals1 - vals2)

    def set_count(self) -> int:
        """Return the number of sets."""
        return len(self.sets)

    def total_element_count(self) -> int:
        """Return the total number of elements across all sets."""
        return sum(len(elems) for elems in self.elements.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "sets": {sid: s.to_dict() for sid, s in self.sets.items()},
            "elements": {
                sid: [e.to_dict() for e in elems] for sid, elems in self.elements.items()
            },
            "operations": [o.to_dict() for o in self.operations],
            "set_count": self.set_count(),
            "total_element_count": self.total_element_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SetManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            sets={sid: SetDefinition.from_dict(s) for sid, s in data.get("sets", {}).items()},
            elements={
                sid: [SetElement.from_dict(e) for e in elems]
                for sid, elems in data.get("elements", {}).items()
            },
            operations=[SetOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "SetManager":
        return SetManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SetManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"SetManager({self.name}, sets={self.set_count()}, elements={self.total_element_count()})"


@dataclass
class SetConfig:
    """Set engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_sets: int = 1000
    default_max_size: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_sets": self.max_sets,
            "default_max_size": self.default_max_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SetConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_sets=data.get("max_sets", 1000),
            default_max_size=data.get("default_max_size", 10_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SetConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SetConfig({self.name}, max_sets={self.max_sets})"


__all__ = [
    "SetDefinition",
    "SetElement",
    "SetOperation",
    "SetManager",
    "SetConfig",
]