"""
Deserializer engine for the thinking engine.

Provides deserializer definitions, format handlers, deserialization
results, and deserializer configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import json
import pickle
import base64


@dataclass
class DeserializerDefinition:
    """A deserializer definition."""

    deserializer_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    format: str = "json"  # json, pickle, base64, text
    mime_type: str = "application/json"
    handler: Optional[Callable] = None
    enabled: bool = True
    strict_mode: bool = False

    def deserialize(self, text: str) -> Any:
        """Deserialize data from a string."""
        if not self.enabled:
            return text
        if self.handler is not None:
            return self.handler(text)
        if self.format == "json":
            return json.loads(text)
        elif self.format == "pickle":
            return pickle.loads(base64.b64decode(text.encode("ascii")))
        elif self.format == "base64":
            return base64.b64decode(text.encode("ascii")).decode()
        else:
            return text

    def can_handle(self, format_name: str) -> bool:
        """Check if this deserializer can handle a format."""
        return self.enabled and self.format == format_name

    def to_dict(self) -> dict[str, Any]:
        return {
            "deserializer_id": self.deserializer_id,
            "name": self.name,
            "format": self.format,
            "mime_type": self.mime_type,
            "enabled": self.enabled,
            "strict_mode": self.strict_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeserializerDefinition":
        return cls(
            deserializer_id=data.get("deserializer_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            format=data.get("format", "json"),
            mime_type=data.get("mime_type", "application/json"),
            enabled=data.get("enabled", True),
            strict_mode=data.get("strict_mode", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DeserializerDefinition):
            return NotImplemented
        return self.deserializer_id == other.deserializer_id

    def __hash__(self) -> int:
        return hash(self.deserializer_id)

    def __str__(self) -> str:
        return f"DeserializerDefinition({self.name}, format={self.format})"


import uuid  # noqa: E402


@dataclass
class DeserializationResult:
    """Result of a deserialization operation."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    deserializer_id: str = ""
    format: str = ""
    input_size: int = 0
    output_size: int = 0
    duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "deserializer_id": self.deserializer_id,
            "format": self.format,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeserializationResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            deserializer_id=data.get("deserializer_id", ""),
            format=data.get("format", ""),
            input_size=data.get("input_size", 0),
            output_size=data.get("output_size", 0),
            duration_ms=data.get("duration_ms", 0.0),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DeserializationResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"DeserializationResult(format={self.format}, success={self.success})"


@dataclass
class DeserializerConfig:
    """Deserializer configuration."""

    config_id: str = ""
    default_format: str = "json"
    max_input_size: int = 10 * 1024 * 1024  # 10 MiB
    strict_mode: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "default_format": self.default_format,
            "max_input_size": self.max_input_size,
            "strict_mode": self.strict_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeserializerConfig":
        return cls(
            config_id=data.get("config_id", ""),
            default_format=data.get("default_format", "json"),
            max_input_size=data.get("max_input_size", 10 * 1024 * 1024),
            strict_mode=data.get("strict_mode", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DeserializerConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"DeserializerConfig(format={self.default_format}, strict={self.strict_mode})"


__all__ = [
    "DeserializerDefinition",
    "DeserializationResult",
    "DeserializerConfig",
]