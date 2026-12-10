"""
String engine for the thinking engine.

Provides string definitions, string operations, string transformations,
string statistics, and string configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class StringDefinition:
    """A single string definition."""

    string_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    value: str = ""
    max_length: int = 1_000_000
    encoding: str = "utf-8"
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "string_id": self.string_id,
            "name": self.name,
            "value": self.value,
            "max_length": self.max_length,
            "encoding": self.encoding,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StringDefinition":
        return cls(
            string_id=data.get("string_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            value=data.get("value", ""),
            max_length=data.get("max_length", 1_000_000),
            encoding=data.get("encoding", "utf-8"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    @property
    def length(self) -> int:
        """Return the length of the string."""
        return len(self.value)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StringDefinition):
            return NotImplemented
        return self.string_id == other.string_id

    def __hash__(self) -> int:
        return hash(self.string_id)

    def __str__(self) -> str:
        return f"StringDefinition({self.name}, len={self.length})"


@dataclass
class StringOperation:
    """A string operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    string_id: str = ""
    operation_type: str = "transform"  # transform, slice, replace, split, join
    input_string: str = ""
    output_string: str = ""
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "string_id": self.string_id,
            "operation_type": self.operation_type,
            "input_string": self.input_string,
            "output_string": self.output_string,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StringOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            string_id=data.get("string_id", ""),
            operation_type=data.get("operation_type", "transform"),
            input_string=data.get("input_string", ""),
            output_string=data.get("output_string", ""),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StringOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"StringOperation({self.operation_type}, success={self.success})"


@dataclass
class StringTransform:
    """A string transformation definition."""

    transform_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    transform_type: str = "uppercase"  # uppercase, lowercase, title, strip, reverse
    pattern: Optional[str] = None
    replacement: Optional[str] = None
    enabled: bool = True

    def apply(self, text: str) -> str:
        """Apply the transformation to a string."""
        if not self.enabled:
            return text
        if self.transform_type == "uppercase":
            return text.upper()
        elif self.transform_type == "lowercase":
            return text.lower()
        elif self.transform_type == "title":
            return text.title()
        elif self.transform_type == "strip":
            return text.strip()
        elif self.transform_type == "reverse":
            return text[::-1]
        elif self.transform_type == "replace" and self.pattern and self.replacement:
            return text.replace(self.pattern, self.replacement)
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "transform_id": self.transform_id,
            "name": self.name,
            "transform_type": self.transform_type,
            "pattern": self.pattern,
            "replacement": self.replacement,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StringTransform":
        return cls(
            transform_id=data.get("transform_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            transform_type=data.get("transform_type", "uppercase"),
            pattern=data.get("pattern"),
            replacement=data.get("replacement"),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StringTransform):
            return NotImplemented
        return self.transform_id == other.transform_id

    def __hash__(self) -> int:
        return hash(self.transform_id)

    def __str__(self) -> str:
        return f"StringTransform({self.name}, type={self.transform_type})"


@dataclass
class StringManager:
    """A manager of strings and transformations."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    strings: dict[str, StringDefinition] = field(default_factory=dict)
    operations: list[StringOperation] = field(default_factory=list)
    transforms: dict[str, StringTransform] = field(default_factory=dict)

    def add_string(self, string_def: StringDefinition) -> None:
        """Add a string to the manager."""
        self.strings[string_def.string_id] = string_def

    def add_transform(self, transform: StringTransform) -> None:
        """Add a transform to the manager."""
        self.transforms[transform.transform_id] = transform

    def get_string(self, string_id: str) -> Optional[StringDefinition]:
        """Get a string by ID."""
        return self.strings.get(string_id)

    def get_transform(self, transform_id: str) -> Optional[StringTransform]:
        """Get a transform by ID."""
        return self.transforms.get(transform_id)

    def apply_transform(self, string_id: str, transform_id: str) -> Optional[str]:
        """Apply a transform to a string."""
        string_def = self.strings.get(string_id)
        transform = self.transforms.get(transform_id)
        if string_def is None or transform is None:
            return None
        result = transform.apply(string_def.value)
        operation = StringOperation(
            string_id=string_id,
            operation_type="transform",
            input_string=string_def.value,
            output_string=result,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.operations.append(operation)
        return result

    def concatenate(self, string_ids: list[str], separator: str = "") -> Optional[str]:
        """Concatenate multiple strings."""
        parts = []
        for sid in string_ids:
            s = self.strings.get(sid)
            if s is not None:
                parts.append(s.value)
        return separator.join(parts)

    def string_count(self) -> int:
        """Return the number of strings."""
        return len(self.strings)

    def transform_count(self) -> int:
        """Return the number of transforms."""
        return len(self.transforms)

    def operation_count(self) -> int:
        """Return the number of operations."""
        return len(self.operations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "strings": {sid: s.to_dict() for sid, s in self.strings.items()},
            "transforms": {tid: t.to_dict() for tid, t in self.transforms.items()},
            "operations": [o.to_dict() for o in self.operations],
            "string_count": self.string_count(),
            "transform_count": self.transform_count(),
            "operation_count": self.operation_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StringManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            strings={sid: StringDefinition.from_dict(s) for sid, s in data.get("strings", {}).items()},
            transforms={tid: StringTransform.from_dict(t) for tid, t in data.get("transforms", {}).items()},
            operations=[StringOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "StringManager":
        return StringManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StringManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"StringManager({self.name}, strings={self.string_count()}, transforms={self.transform_count()})"


@dataclass
class StringConfig:
    """String engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_strings: int = 1000
    default_max_length: int = 1_000_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_strings": self.max_strings,
            "default_max_length": self.default_max_length,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StringConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_strings=data.get("max_strings", 1000),
            default_max_length=data.get("default_max_length", 1_000_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StringConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"StringConfig({self.name}, max_strings={self.max_strings})"


__all__ = [
    "StringDefinition",
    "StringOperation",
    "StringTransform",
    "StringManager",
    "StringConfig",
]