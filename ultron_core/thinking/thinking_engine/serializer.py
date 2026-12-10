"""
Serializer engine for the thinking engine.

Provides serializer definitions, format registries, serialization
results, and serializer configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import json
import pickle
import base64


@dataclass
class SerializerDefinition:
    """A serializer definition."""

    serializer_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    format: str = "json"  # json, pickle, base64, text
    mime_type: str = "application/json"
    handler: Optional[Callable] = None
    enabled: bool = True

    def serialize(self, data: Any) -> str:
        """Serialize data to a string."""
        if not self.enabled:
            return str(data)
        if self.handler is not None:
            return self.handler(data)
        if self.format == "json":
            return json.dumps(data, default=str)
        elif self.format == "pickle":
            return base64.b64encode(pickle.dumps(data)).decode("ascii")
        elif self.format == "base64":
            return base64.b64encode(str(data).encode()).decode("ascii")
        else:
            return str(data)

    def deserialize(self, text: str) -> Any:
        """Deserialize data from a string."""
        if not self.enabled:
            return text
        if self.format == "json":
            return json.loads(text)
        elif self.format == "pickle":
            return pickle.loads(base64.b64decode(text.encode("ascii")))
        elif self.format == "base64":
            return base64.b64decode(text.encode("ascii")).decode()
        else:
            return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "serializer_id": self.serializer_id,
            "name": self.name,
            "format": self.format,
            "mime_type": self.mime_type,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SerializerDefinition":
        return cls(
            serializer_id=data.get("serializer_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            format=data.get("format", "json"),
            mime_type=data.get("mime_type", "application/json"),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SerializerDefinition):
            return NotImplemented
        return self.serializer_id == other.serializer_id

    def __hash__(self) -> int:
        return hash(self.serializer_id)

    def __str__(self) -> str:
        return f"SerializerDefinition({self.name}, format={self.format})"


import uuid  # noqa: E402


@dataclass
class SerializationResult:
    """Result of a serialization operation."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    serializer_id: str = ""
    format: str = ""
    input_size: int = 0
    output_size: int = 0
    duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

    @property
    def compression_ratio(self) -> float:
        if self.output_size == 0:
            return 0.0
        return self.input_size / self.output_size

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "serializer_id": self.serializer_id,
            "format": self.format,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
            "compression_ratio": self.compression_ratio,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SerializationResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            serializer_id=data.get("serializer_id", ""),
            format=data.get("format", ""),
            input_size=data.get("input_size", 0),
            output_size=data.get("output_size", 0),
            duration_ms=data.get("duration_ms", 0.0),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SerializationResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"SerializationResult(format={self.format}, ratio={self.compression_ratio:.2f}x)"


@dataclass
class SerializerConfig:
    """Serializer configuration."""

    config_id: str = ""
    default_format: str = "json"
    max_output_size: int = 10 * 1024 * 1024  # 10 MiB
    compression_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "default_format": self.default_format,
            "max_output_size": self.max_output_size,
            "compression_enabled": self.compression_enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SerializerConfig":
        return cls(
            config_id=data.get("config_id", ""),
            default_format=data.get("default_format", "json"),
            max_output_size=data.get("max_output_size", 10 * 1024 * 1024),
            compression_enabled=data.get("compression_enabled", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SerializerConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SerializerConfig(format={self.default_format}, compression={self.compression_enabled})"


__all__ = [
    "SerializerDefinition",
    "SerializationResult",
    "SerializerConfig",
]