"""
Health check engine for the thinking engine.

Provides health check definitions, health status tracking, component
health reporting, and health configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time


@dataclass
class HealthCheck:
    """A single health check definition."""

    check_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    component: str = ""
    name: str = ""
    check_type: str = "liveness"  # liveness, readiness, startup
    interval_seconds: int = 30
    timeout_seconds: int = 10
    failure_threshold: int = 3
    success_threshold: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "component": self.component,
            "name": self.name,
            "check_type": self.check_type,
            "interval_seconds": self.interval_seconds,
            "timeout_seconds": self.timeout_seconds,
            "failure_threshold": self.failure_threshold,
            "success_threshold": self.success_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HealthCheck":
        return cls(
            check_id=data.get("check_id", str(uuid.uuid4())[:16]),
            component=data.get("component", ""),
            name=data.get("name", ""),
            check_type=data.get("check_type", "liveness"),
            interval_seconds=data.get("interval_seconds", 30),
            timeout_seconds=data.get("timeout_seconds", 10),
            failure_threshold=data.get("failure_threshold", 3),
            success_threshold=data.get("success_threshold", 1),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HealthCheck):
            return NotImplemented
        return self.check_id == other.check_id

    def __hash__(self) -> int:
        return hash(self.check_id)

    def __str__(self) -> str:
        return f"HealthCheck({self.name}, type={self.check_type})"


import uuid  # noqa: E402


@dataclass
class HealthStatus:
    """Health status result for a component."""

    component: str = ""
    status: str = "healthy"  # healthy, degraded, unhealthy, unknown
    last_checked_at: Optional[float] = None
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    message: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)

    def record_success(self, timestamp: float) -> None:
        """Record a successful health check."""
        self.last_checked_at = timestamp
        self.consecutive_successes += 1
        self.consecutive_failures = 0
        if self.consecutive_successes >= 1:
            self.status = "healthy"

    def record_failure(self, timestamp: float, message: Optional[str] = None) -> None:
        """Record a failed health check."""
        self.last_checked_at = timestamp
        self.consecutive_failures += 1
        self.consecutive_successes = 0
        self.message = message
        if self.consecutive_failures >= 3:
            self.status = "unhealthy"
        else:
            self.status = "degraded"

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "status": self.status,
            "last_checked_at": self.last_checked_at,
            "consecutive_failures": self.consecutive_failures,
            "consecutive_successes": self.consecutive_successes,
            "message": self.message,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HealthStatus":
        return cls(
            component=data.get("component", ""),
            status=data.get("status", "healthy"),
            last_checked_at=data.get("last_checked_at"),
            consecutive_failures=data.get("consecutive_failures", 0),
            consecutive_successes=data.get("consecutive_successes", 0),
            message=data.get("message"),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HealthStatus):
            return NotImplemented
        return self.component == other.component

    def __hash__(self) -> int:
        return hash(self.component)

    def __str__(self) -> str:
        return f"HealthStatus({self.component}, {self.status})"


@dataclass
class HealthConfig:
    """Health monitoring configuration."""

    config_id: str = ""
    enabled: bool = True
    check_interval_seconds: int = 30
    unhealthy_threshold: int = 3
    degraded_threshold: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "enabled": self.enabled,
            "check_interval_seconds": self.check_interval_seconds,
            "unhealthy_threshold": self.unhealthy_threshold,
            "degraded_threshold": self.degraded_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HealthConfig":
        return cls(
            config_id=data.get("config_id", ""),
            enabled=data.get("enabled", True),
            check_interval_seconds=data.get("check_interval_seconds", 30),
            unhealthy_threshold=data.get("unhealthy_threshold", 3),
            degraded_threshold=data.get("degraded_threshold", 1),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HealthConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"HealthConfig(enabled={self.enabled}, interval={self.check_interval_seconds}s)"


__all__ = [
    "HealthCheck",
    "HealthStatus",
    "HealthConfig",
]