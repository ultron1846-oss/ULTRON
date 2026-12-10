"""
Adapter engine for the thinking engine.

Provides adapter definitions, adapter registration, adapter conversion
results, and adapter configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import uuid


@dataclass
class AdapterDefinition:
    """A single adapter definition."""

    adapter_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    source_type: str = ""
    target_type: str = ""
    handler: Optional[Callable] = None
    enabled: bool = True
    priority: int = 0

    def convert(self, data: Any) -> Any:
        """Convert data from source type to target type."""
        if not self.enabled:
            return data
        if self.handler is not None:
            return self.handler(data)
        return data

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "name": self.name,
            "source_type": self.source_type,
            "target_type": self.target_type,
            "enabled": self.enabled,
            "priority": self.priority,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdapterDefinition":
        return cls(
            adapter_id=data.get("adapter_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            source_type=data.get("source_type", ""),
            target_type=data.get("target_type", ""),
            enabled=data.get("enabled", True),
            priority=data.get("priority", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AdapterDefinition):
            return NotImplemented
        return self.adapter_id == other.adapter_id

    def __hash__(self) -> int:
        return hash(self.adapter_id)

    def __str__(self) -> str:
        return f"AdapterDefinition({self.name}, {self.source_type}->{self.target_type})"


@dataclass
class AdapterConversion:
    """A single adapter conversion record."""

    conversion_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    adapter_id: str = ""
    source_type: str = ""
    target_type: str = ""
    input_size: int = 0
    output_size: int = 0
    duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversion_id": self.conversion_id,
            "adapter_id": self.adapter_id,
            "source_type": self.source_type,
            "target_type": self.target_type,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdapterConversion":
        return cls(
            conversion_id=data.get("conversion_id", str(uuid.uuid4())[:16]),
            adapter_id=data.get("adapter_id", ""),
            source_type=data.get("source_type", ""),
            target_type=data.get("target_type", ""),
            input_size=data.get("input_size", 0),
            output_size=data.get("output_size", 0),
            duration_ms=data.get("duration_ms", 0.0),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AdapterConversion):
            return NotImplemented
        return self.conversion_id == other.conversion_id

    def __hash__(self) -> int:
        return hash(self.conversion_id)

    def __str__(self) -> str:
        return f"AdapterConversion({self.source_type}->{self.target_type}, success={self.success})"


@dataclass
class AdapterConfig:
    """Adapter configuration."""

    config_id: str = ""
    auto_register: bool = True
    max_adapters: int = 100
    cache_conversions: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "auto_register": self.auto_register,
            "max_adapters": self.max_adapters,
            "cache_conversions": self.cache_conversions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdapterConfig":
        return cls(
            config_id=data.get("config_id", ""),
            auto_register=data.get("auto_register", True),
            max_adapters=data.get("max_adapters", 100),
            cache_conversions=data.get("cache_conversions", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AdapterConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"AdapterConfig(auto_register={self.auto_register}, max={self.max_adapters})"


__all__ = [
    "AdapterDefinition",
    "AdapterConversion",
    "AdapterConfig",
]