"""
List engine for the thinking engine.

Provides list definitions, list items, list operations, list
statistics, and list configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class ListDefinition:
    """A single list definition."""

    list_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    item_type: str = "any"  # any, string, int, float, bool
    max_size: int = 10_000
    ordered: bool = True
    unique: bool = False
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "list_id": self.list_id,
            "name": self.name,
            "item_type": self.item_type,
            "max_size": self.max_size,
            "ordered": self.ordered,
            "unique": self.unique,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ListDefinition":
        return cls(
            list_id=data.get("list_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            item_type=data.get("item_type", "any"),
            max_size=data.get("max_size", 10_000),
            ordered=data.get("ordered", True),
            unique=data.get("unique", False),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ListDefinition):
            return NotImplemented
        return self.list_id == other.list_id

    def __hash__(self) -> int:
        return hash(self.list_id)

    def __str__(self) -> str:
        return f"ListDefinition({self.name}, type={self.item_type}, ordered={self.ordered})"


@dataclass
class ListItem:
    """An item in a list."""

    item_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    list_id: str = ""
    value: Any = None
    index: int = 0
    inserted_at: str = ""
    removed_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "list_id": self.list_id,
            "value": str(self.value) if self.value is not None else None,
            "index": self.index,
            "inserted_at": self.inserted_at,
            "removed_at": self.removed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ListItem":
        return cls(
            item_id=data.get("item_id", str(uuid.uuid4())[:16]),
            list_id=data.get("list_id", ""),
            value=data.get("value"),
            index=data.get("index", 0),
            inserted_at=data.get("inserted_at", ""),
            removed_at=data.get("removed_at"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ListItem):
            return NotImplemented
        return self.item_id == other.item_id

    def __hash__(self) -> int:
        return hash(self.item_id)

    def __str__(self) -> str:
        return f"ListItem(value={self.value}, index={self.index})"


@dataclass
class ListOperation:
    """A list operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    list_id: str = ""
    operation_type: str = "append"  # append, insert, remove, pop, clear, sort
    item_id: Optional[str] = None
    index: Optional[int] = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "list_id": self.list_id,
            "operation_type": self.operation_type,
            "item_id": self.item_id,
            "index": self.index,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ListOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            list_id=data.get("list_id", ""),
            operation_type=data.get("operation_type", "append"),
            item_id=data.get("item_id"),
            index=data.get("index"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ListOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"ListOperation({self.operation_type}, success={self.success})"


@dataclass
class ListManager:
    """A manager of lists."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    lists: dict[str, ListDefinition] = field(default_factory=dict)
    items: dict[str, list[ListItem]] = field(default_factory=dict)
    operations: list[ListOperation] = field(default_factory=list)

    def create_list(self, list_def: ListDefinition) -> None:
        """Create a new list."""
        self.lists[list_def.list_id] = list_def
        self.items[list_def.list_id] = []

    def delete_list(self, list_id: str) -> bool:
        """Delete a list. Returns True if deleted."""
        if list_id in self.lists:
            del self.lists[list_id]
            del self.items[list_id]
            return True
        return False

    def get_list(self, list_id: str) -> Optional[ListDefinition]:
        """Get a list by ID."""
        return self.lists.get(list_id)

    def append(self, list_id: str, value: Any) -> Optional[str]:
        """Append a value to a list."""
        if list_id not in self.lists:
            return None
        list_def = self.lists[list_id]
        if len(self.items[list_id]) >= list_def.max_size:
            return None
        if list_def.unique:
            for item in self.items[list_id]:
                if item.value == value:
                    return item.item_id
        item = ListItem(
            list_id=list_id,
            value=value,
            index=len(self.items[list_id]),
            inserted_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.items[list_id].append(item)
        return item.item_id

    def insert(self, list_id: str, index: int, value: Any) -> Optional[str]:
        """Insert a value at a specific index."""
        if list_id not in self.lists:
            return None
        list_def = self.lists[list_id]
        if len(self.items[list_id]) >= list_def.max_size:
            return None
        item = ListItem(
            list_id=list_id,
            value=value,
            index=index,
            inserted_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.items[list_id].insert(index, item)
        # Re-index subsequent items
        for i in range(index + 1, len(self.items[list_id])):
            self.items[list_id][i].index = i
        return item.item_id

    def remove_at(self, list_id: str, index: int) -> bool:
        """Remove an item at a specific index."""
        if list_id not in self.lists or index < 0 or index >= len(self.items[list_id]):
            return False
        item = self.items[list_id].pop(index)
        item.removed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        # Re-index subsequent items
        for i in range(index, len(self.items[list_id])):
            self.items[list_id][i].index = i
        return True

    def get(self, list_id: str, index: int) -> Optional[Any]:
        """Get a value at a specific index."""
        if list_id not in self.items or index < 0 or index >= len(self.items[list_id]):
            return None
        return self.items[list_id][index].value

    def sort(self, list_id: str, reverse: bool = False) -> bool:
        """Sort the list items by value."""
        if list_id not in self.lists:
            return False
        try:
            self.items[list_id].sort(key=lambda i: str(i.value), reverse=reverse)
            for i, item in enumerate(self.items[list_id]):
                item.index = i
            return True
        except Exception:
            return False

    def clear(self, list_id: str) -> int:
        """Clear all items from a list. Returns count cleared."""
        if list_id not in self.lists:
            return 0
        count = len(self.items[list_id])
        self.items[list_id] = []
        return count

    def list_count(self) -> int:
        """Return the number of lists."""
        return len(self.lists)

    def total_item_count(self) -> int:
        """Return the total number of items across all lists."""
        return sum(len(items) for items in self.items.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "lists": {lid: l.to_dict() for lid, l in self.lists.items()},
            "items": {
                lid: [i.to_dict() for i in its] for lid, its in self.items.items()
            },
            "operations": [o.to_dict() for o in self.operations],
            "list_count": self.list_count(),
            "total_item_count": self.total_item_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ListManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            lists={lid: ListDefinition.from_dict(l) for lid, l in data.get("lists", {}).items()},
            items={
                lid: [ListItem.from_dict(i) for i in its]
                for lid, its in data.get("items", {}).items()
            },
            operations=[ListOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "ListManager":
        return ListManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ListManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"ListManager({self.name}, lists={self.list_count()}, items={self.total_item_count()})"


@dataclass
class ListConfig:
    """List engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_lists: int = 1000
    default_max_size: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_lists": self.max_lists,
            "default_max_size": self.default_max_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ListConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_lists=data.get("max_lists", 1000),
            default_max_size=data.get("default_max_size", 10_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ListConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ListConfig({self.name}, max_lists={self.max_lists})"


__all__ = [
    "ListDefinition",
    "ListItem",
    "ListOperation",
    "ListManager",
    "ListConfig",
]