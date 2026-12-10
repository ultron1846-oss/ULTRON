"""
Interceptor engine for the thinking engine.

Provides interceptor registration, interceptor phases, interceptor
execution results, and interceptor configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class InterceptorRegistration:
    """Registration of an interceptor."""

    interceptor_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    phase: str = "pre"  # pre, post, around
    handler: Optional[Callable] = None
    priority: int = 0
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "interceptor_id": self.interceptor_id,
            "name": self.name,
            "phase": self.phase,
            "priority": self.priority,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InterceptorRegistration":
        return cls(
            interceptor_id=data.get("interceptor_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            phase=data.get("phase", "pre"),
            priority=data.get("priority", 0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, InterceptorRegistration):
            return NotImplemented
        return self.interceptor_id == other.interceptor_id

    def __hash__(self) -> int:
        return hash(self.interceptor_id)

    def __str__(self) -> str:
        return f"InterceptorRegistration({self.name}, phase={self.phase})"


@dataclass
class InterceptorResult:
    """Result of interceptor execution."""

    interceptor_id: str = ""
    phase: str = ""
    executed: bool = False
    modified: bool = False
    duration_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "interceptor_id": self.interceptor_id,
            "phase": self.phase,
            "executed": self.executed,
            "modified": self.modified,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InterceptorResult":
        return cls(
            interceptor_id=data.get("interceptor_id", ""),
            phase=data.get("phase", ""),
            executed=data.get("executed", False),
            modified=data.get("modified", False),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, InterceptorResult):
            return NotImplemented
        return self.interceptor_id == other.interceptor_id

    def __hash__(self) -> int:
        return hash(self.interceptor_id)

    def __str__(self) -> str:
        return f"InterceptorResult({self.phase}, executed={self.executed})"


@dataclass
class InterceptorConfig:
    """Interceptor configuration."""

    config_id: str = ""
    max_interceptors_per_phase: int = 10
    timeout_seconds: float = 5.0
    fail_on_error: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "max_interceptors_per_phase": self.max_interceptors_per_phase,
            "timeout_seconds": self.timeout_seconds,
            "fail_on_error": self.fail_on_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InterceptorConfig":
        return cls(
            config_id=data.get("config_id", ""),
            max_interceptors_per_phase=data.get("max_interceptors_per_phase", 10),
            timeout_seconds=data.get("timeout_seconds", 5.0),
            fail_on_error=data.get("fail_on_error", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, InterceptorConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"InterceptorConfig(max={self.max_interceptors_per_phase}, timeout={self.timeout_seconds}s)"


__all__ = [
    "InterceptorRegistration",
    "InterceptorResult",
    "InterceptorConfig",
]