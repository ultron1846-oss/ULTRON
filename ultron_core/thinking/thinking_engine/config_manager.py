"""
Configuration management engine for the thinking engine.

Provides config layer management, override resolution, config validation,
and hot-reload support with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ConfigLayer:
    """A single configuration layer."""

    layer_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    priority: int = 0
    data: dict[str, Any] = field(default_factory=dict)
    readonly: bool = False

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from this layer."""
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Set a value in this layer."""
        if self.readonly:
            raise PermissionError(f"config layer {self.name} is readonly")
        self.data[key] = value

    def delete(self, key: str) -> bool:
        """Delete a key from this layer. Returns True if deleted."""
        if self.readonly:
            raise PermissionError(f"config layer {self.name} is readonly")
        if key in self.data:
            del self.data[key]
            return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "name": self.name,
            "priority": self.priority,
            "data": self.data,
            "readonly": self.readonly,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfigLayer":
        return cls(
            layer_id=data.get("layer_id", str(uuid.uuid4())[:8]),
            name=data.get("name", ""),
            priority=data.get("priority", 0),
            data=data.get("data", {}),
            readonly=data.get("readonly", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConfigLayer):
            return NotImplemented
        return self.layer_id == other.layer_id

    def __hash__(self) -> int:
        return hash(self.layer_id)

    def __str__(self) -> str:
        return f"ConfigLayer({self.name}, priority={self.priority})"


import uuid  # noqa: E402


@dataclass
class ConfigOverride:
    """A configuration override."""

    override_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    key: str = ""
    value: Any = None
    source: str = ""
    priority: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "override_id": self.override_id,
            "key": self.key,
            "value": self.value,
            "source": self.source,
            "priority": self.priority,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfigOverride":
        return cls(
            override_id=data.get("override_id", str(uuid.uuid4())[:8]),
            key=data.get("key", ""),
            value=data.get("value"),
            source=data.get("source", ""),
            priority=data.get("priority", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConfigOverride):
            return NotImplemented
        return self.override_id == other.override_id

    def __hash__(self) -> int:
        return hash(self.override_id)

    def __str__(self) -> str:
        return f"ConfigOverride({self.key}={self.value}, source={self.source})"


@dataclass
class ConfigValidationResult:
    """Result of validating a configuration."""

    valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    validated_keys: list[str] = field(default_factory=list)

    def add_error(self, message: str) -> None:
        """Add a validation error."""
        self.errors.append(message)
        self.valid = False

    def add_warning(self, message: str) -> None:
        """Add a validation warning."""
        self.warnings.append(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "validated_keys": self.validated_keys,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfigValidationResult":
        return cls(
            valid=data.get("valid", True),
            errors=data.get("errors", []),
            warnings=data.get("warnings", []),
            validated_keys=data.get("validated_keys", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConfigValidationResult):
            return NotImplemented
        return self.valid == other.valid

    def __hash__(self) -> int:
        return hash(self.valid)

    def __str__(self) -> str:
        return f"ConfigValidationResult(valid={self.valid}, errors={len(self.errors)})"


__all__ = [
    "ConfigLayer",
    "ConfigOverride",
    "ConfigValidationResult",
]