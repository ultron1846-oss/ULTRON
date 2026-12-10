"""
Map engine for the thinking engine.

Provides map definitions, map entries, map operations, map
statistics, and map configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class MapDefinition:
    """A single map definition."""

    map_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    key_type: str = "string"  # string, int, any
    value_type: str = "any"  # any, string, int, float, bool
    max_size: int = 10_000
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_id": self.map_id,
            "name": self.name,
            "key_type": self.key_type,
            "value_type": self.value_type,
            "max_size": self.max_size,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MapDefinition":
        return cls(
            map_id=data.get("map_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            key_type=data.get("key_type", "string"),
            value_type=data.get("value_type", "any"),
            max_size=data.get("max_size", 10_000),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MapDefinition):
            return NotImplemented
        return self.map_id == other.map_id

    def __hash__(self) -> int:
        return hash(self.map_id)

    def __str__(self) -> str:
        return f"MapDefinition({self.name}, {self.key_type}->{self.value_type}, max_size={self.max_size})"


@dataclass
class MapEntry:
    """An entry in a map."""

    entry_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    map_id: str = ""
    key: Any = None
    value: Any = None
    inserted_at: str = ""
    updated_at: Optional[str] = None
    removed_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "map_id": self.map_id,
            "key": str(self.key) if self.key is not None else None,
            "value": str(self.value) if self.value is not None else None,
            "inserted_at": self.inserted_at,
            "updated_at": self.updated_at,
            "removed_at": self.removed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MapEntry":
        return cls(
            entry_id=data.get("entry_id", str(uuid.uuid4())[:16]),
            map_id=data.get("map_id", ""),
            key=data.get("key"),
            value=data.get("value"),
            inserted_at=data.get("inserted_at", ""),
            updated_at=data.get("updated_at"),
            removed_at=data.get("removed_at"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MapEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"MapEntry(key={self.key}, value={self.value}, removed={self.removed_at is not None})"


@dataclass
class MapOperation:
    """A map operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    map_id: str = ""
    operation_type: str = "put"  # put, get, remove, clear
    key: Any = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "map_id": self.map_id,
            "operation_type": self.operation_type,
            "key": str(self.key) if self.key is not None else None,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MapOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            map_id=data.get("map_id", ""),
            operation_type=data.get("operation_type", "put"),
            key=data.get("key"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MapOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"MapOperation({self.operation_type}, success={self.success})"


@dataclass
class MapManager:
    """A manager of maps."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    maps: dict[str, MapDefinition] = field(default_factory=dict)
    entries: dict[str, dict[Any, MapEntry]] = field(default_factory=dict)
    operations: list[MapOperation] = field(default_factory=list)

    def create_map(self, map_def: MapDefinition) -> None:
        """Create a new map."""
        self.maps[map_def.map_id] = map_def
        self.entries[map_def.map_id] = {}

    def delete_map(self, map_id: str) -> bool:
        """Delete a map. Returns True if deleted."""
        if map_id in self.maps:
            del self.maps[map_id]
            del self.entries[map_id]
            return True
        return False

    def get_map(self, map_id: str) -> Optional[MapDefinition]:
        """Get a map by ID."""
        return self.maps.get(map_id)

    def put(self, map_id: str, key: Any, value: Any) -> Optional[str]:
        """Put a key-value pair into a map."""
        if map_id not in self.maps:
            return None
        map_def = self.maps[map_id]
        if len(self.entries[map_id]) >= map_def.max_size:
            return None
        entry_id = str(uuid.uuid4())[:16]
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if key in self.entries[map_id]:
            existing = self.entries[map_id][key]
            existing.value = value
            existing.updated_at = now
            return existing.entry_id
        entry = MapEntry(
            entry_id=entry_id,
            map_id=map_id,
            key=key,
            value=value,
            inserted_at=now,
        )
        self.entries[map_id][key] = entry
        return entry_id

    def get(self, map_id: str, key: Any) -> Optional[Any]:
        """Get a value from a map by key."""
        if map_id not in self.entries or key not in self.entries[map_id]:
            return None
        return self.entries[map_id][key].value

    def remove(self, map_id: str, key: Any) -> bool:
        """Remove a key-value pair from a map."""
        if map_id not in self.entries or key not in self.entries[map_id]:
            return False
        entry = self.entries[map_id][key]
        entry.removed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        del self.entries[map_id][key]
        return True

    def keys(self, map_id: str) -> list[Any]:
        """Return all keys in a map."""
        if map_id not in self.entries:
            return []
        return list(self.entries[map_id].keys())

    def values(self, map_id: str) -> list[Any]:
        """Return all values in a map."""
        if map_id not in self.entries:
            return []
        return [e.value for e in self.entries[map_id].values()]

    def map_count(self) -> int:
        """Return the number of maps."""
        return len(self.maps)

    def total_entry_count(self) -> int:
        """Return the total number of entries across all maps."""
        return sum(len(ents) for ents in self.entries.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "maps": {mid: m.to_dict() for mid, m in self.maps.items()},
            "entries": {
                mid: {str(k): e.to_dict() for k, e in ents.items()}
                for mid, ents in self.entries.items()
            },
            "operations": [o.to_dict() for o in self.operations],
            "map_count": self.map_count(),
            "total_entry_count": self.total_entry_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MapManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            maps={mid: MapDefinition.from_dict(m) for mid, m in data.get("maps", {}).items()},
            entries={
                mid: {k: MapEntry.from_dict(e) for k, e in ents.items()}
                for mid, ents in data.get("entries", {}).items()
            },
            operations=[MapOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "MapManager":
        return MapManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MapManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"MapManager({self.name}, maps={self.map_count()}, entries={self.total_entry_count()})"


@dataclass
class MapConfig:
    """Map engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_maps: int = 1000
    default_max_size: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_maps": self.max_maps,
            "default_max_size": self.default_max_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MapConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_maps=data.get("max_maps", 1000),
            default_max_size=data.get("default_max_size", 10_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MapConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"MapConfig({self.name}, max_maps={self.max_maps})"


__all__ = [
    "MapDefinition",
    "MapEntry",
    "MapOperation",
    "MapManager",
    "MapConfig",
]