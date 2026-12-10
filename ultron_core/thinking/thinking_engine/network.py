"""
Network and API client engine for the thinking engine.

Provides network configuration, retry policy, connection management,
and API client settings with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class NetworkConfig:
    """Network configuration for API clients."""

    config_id: str = ""
    default_timeout_seconds: float = 30.0
    max_timeout_seconds: float = 300.0
    connect_timeout_seconds: float = 10.0
    read_timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_base: float = 0.5
    retry_backoff_max: float = 30.0
    max_connections: int = 100
    max_connections_per_host: int = 10

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "default_timeout_seconds": self.default_timeout_seconds,
            "max_timeout_seconds": self.max_timeout_seconds,
            "connect_timeout_seconds": self.connect_timeout_seconds,
            "read_timeout_seconds": self.read_timeout_seconds,
            "max_retries": self.max_retries,
            "retry_backoff_base": self.retry_backoff_base,
            "retry_backoff_max": self.retry_backoff_max,
            "max_connections": self.max_connections,
            "max_connections_per_host": self.max_connections_per_host,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NetworkConfig":
        return cls(
            config_id=data.get("config_id", ""),
            default_timeout_seconds=data.get("default_timeout_seconds", 30.0),
            max_timeout_seconds=data.get("max_timeout_seconds", 300.0),
            connect_timeout_seconds=data.get("connect_timeout_seconds", 10.0),
            read_timeout_seconds=data.get("read_timeout_seconds", 60.0),
            max_retries=data.get("max_retries", 3),
            retry_backoff_base=data.get("retry_backoff_base", 0.5),
            retry_backoff_max=data.get("retry_backoff_max", 30.0),
            max_connections=data.get("max_connections", 100),
            max_connections_per_host=data.get("max_connections_per_host", 10),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NetworkConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"NetworkConfig(timeout={self.default_timeout_seconds}s, retries={self.max_retries})"


@dataclass
class NetworkResult:
    """Result of a network operation."""

    operation_id: str = ""
    success: bool = True
    status_code: Optional[int] = None
    response_time_ms: float = 0.0
    error: Optional[str] = None
    retry_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "success": self.success,
            "status_code": self.status_code,
            "response_time_ms": self.response_time_ms,
            "error": self.error,
            "retry_count": self.retry_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NetworkResult":
        return cls(
            operation_id=data.get("operation_id", ""),
            success=data.get("success", True),
            status_code=data.get("status_code"),
            response_time_ms=data.get("response_time_ms", 0.0),
            error=data.get("error"),
            retry_count=data.get("retry_count", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NetworkResult):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"NetworkResult(success={self.success}, code={self.status_code})"


__all__ = [
    "NetworkConfig",
    "NetworkResult",
]