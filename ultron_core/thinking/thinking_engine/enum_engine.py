"""
Enum engine for the thinking engine.

Provides enum definitions, enum values, enum operations, enum
registries, and enum configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class EnumValue:
    """A single value in an enum."""

    value_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    value: Any = None
    description: Optional[str] = None
    ordinal: int = 0
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value_id": self.value_id,
            "name": self.name,
            "value": self.value,
            "description": self.description,
            "ordinal": self.ordinal,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnumValue":
        return cls(
            value_id=data.get("value_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            value=data.get("value"),
            description=data.get("description"),
            ordinal=data.get("ordinal", 0),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EnumValue):
            return NotImplemented
        return self.value_id == other.value_id

    def __hash__(self) -> int:
        return hash(self.value_id)

    def __str__(self) -> str:
        return f"EnumValue({self.name}={self.value}, ordinal={self.ordinal})"


@dataclass
class EnumDefinition:
    """A single enum definition."""

    enum_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    values: list[EnumValue] = field(default_factory=list)
    allow_duplicates: bool = False
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def add_value(self, value: EnumValue) -> None:
        """Add a value to the enum."""
        if not self.allow_duplicates:
            for v in self.values:
                if v.value == value.value:
                    return
        self.values.append(value)
        # Re-index ordinals
        for i, v in enumerate(self.values):
            v.ordinal = i

    def remove_value(self, name: str) -> bool:
        """Remove a value by name. Returns True if removed."""
        for i, v in enumerate(self.values):
            if v.name == name:
                del self.values[i]
                self._reindex()
                return True
        return False

    def get_value_by_name(self, name: str) -> Optional[EnumValue]:
        """Get a value by name."""
        for v in self.values:
            if v.name == name:
                return v
        return None

    def get_value_by_value(self, val: Any) -> Optional[EnumValue]:
        """Get a value by its actual value."""
        for v in self.values:
            if v.value == val:
                return v
        return None

    def _reindex(self) -> None:
        """Re-index ordinals."""
        for i, v in enumerate(self.values):
            v.ordinal = i

    def value_count(self) -> int:
        """Return the number of values."""
        return len(self.values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enum_id": self.enum_id,
            "name": self.name,
            "description": self.description,
            "values": [v.to_dict() for v in self.values],
            "allow_duplicates": self.allow_duplicates,
            "enabled": self.enabled,
            "properties": self.properties,
            "value_count": self.value_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnumDefinition":
        return cls(
            enum_id=data.get("enum_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            values=[EnumValue.from_dict(v) for v in data.get("values", [])],
            allow_duplicates=data.get("allow_duplicates", False),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EnumDefinition):
            return NotImplemented
        return self.enum_id == other.enum_id

    def __hash__(self) -> int:
        return hash(self.enum_id)

    def __str__(self) -> str:
        return f"EnumDefinition({self.name}, values={self.value_count()})"


@dataclass
class EnumOperation:
    """An enum operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    enum_id: str = ""
    operation_type: str = "add_value"  # add_value, remove_value, lookup
    value_name: Optional[str] = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "enum_id": self.enum_id,
            "operation_type": self.operation_type,
            "value_name": self.value_name,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnumOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            enum_id=data.get("enum_id", ""),
            operation_type=data.get("operation_type", "add_value"),
            value_name=data.get("value_name"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EnumOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"EnumOperation({self.operation_type}, success={self.success})"


@dataclass
class EnumRegistry:
    """A registry of enums."""

    registry_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    enums: dict[str, EnumDefinition] = field(default_factory=dict)
    operations: list[EnumOperation] = field(default_factory=list)

    def register_enum(self, enum_def: EnumDefinition) -> None:
        """Register an enum in the registry."""
        self.enums[enum_def.enum_id] = enum_def

    def unregister_enum(self, enum_id: str) -> bool:
        """Unregister an enum. Returns True if removed."""
        if enum_id in self.enums:
            del self.enums[enum_id]
            return True
        return False

    def get_enum(self, enum_id: str) -> Optional[EnumDefinition]:
        """Get an enum by ID."""
        return self.enums.get(enum_id)

    def get_enum_by_name(self, name: str) -> Optional[EnumDefinition]:
        """Get an enum by name."""
        for e in self.enums.values():
            if e.name == name:
                return e
        return None

    def add_value(self, enum_id: str, value: EnumValue) -> bool:
        """Add a value to an enum in the registry."""
        enum_def = self.enums.get(enum_id)
        if enum_def is None:
            return False
        enum_def.add_value(value)
        return True

    def lookup(self, enum_id: str, value_name: str) -> Optional[Any]:
        """Look up a value in an enum by name."""
        enum_def = self.enums.get(enum_id)
        if enum_def is None:
            return None
        val = enum_def.get_value_by_name(value_name)
        return val.value if val else None

    def enum_count(self) -> int:
        """Return the number of enums."""
        return len(self.enums)

    def total_value_count(self) -> int:
        """Return the total number of values across all enums."""
        return sum(e.value_count() for e in self.enums.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "registry_id": self.registry_id,
            "name": self.name,
            "enums": {eid: e.to_dict() for eid, e in self.enums.items()},
            "operations": [o.to_dict() for o in self.operations],
            "enum_count": self.enum_count(),
            "total_value_count": self.total_value_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnumRegistry":
        return cls(
            registry_id=data.get("registry_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            enums={eid: EnumDefinition.from_dict(e) for eid, e in data.get("enums", {}).items()},
            operations=[EnumOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "EnumRegistry":
        return EnumRegistry.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EnumRegistry):
            return NotImplemented
        return self.registry_id == other.registry_id

    def __hash__(self) -> int:
        return hash(self.registry_id)

    def __str__(self) -> str:
        return f"EnumRegistry({self.name}, enums={self.enum_count()})"


@dataclass
class EnumConfig:
    """Enum engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_enums: int = 1000
    max_values_per_enum: int = 100

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_enums": self.max_enums,
            "max_values_per_enum": self.max_values_per_enum,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnumConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_enums=data.get("max_enums", 1000),
            max_values_per_enum=data.get("max_values_per_enum", 100),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EnumConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"EnumConfig({self.name}, max_enums={self.max_enums})"


__all__ = [
    "EnumValue",
    "EnumDefinition",
    "EnumOperation",
    "EnumRegistry",
    "EnumConfig",
]