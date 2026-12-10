"""
Circuit breaker engine for the thinking engine.

Provides circuit breaker states, failure threshold management, half-open
recovery, and circuit breaker configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time


@dataclass
class CircuitBreakerConfig:
    """Configuration for a circuit breaker."""

    config_id: str = ""
    failure_threshold: int = 5
    recovery_timeout_seconds: float = 30.0
    half_open_max_calls: int = 3
    success_threshold_for_close: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout_seconds": self.recovery_timeout_seconds,
            "half_open_max_calls": self.half_open_max_calls,
            "success_threshold_for_close": self.success_threshold_for_close,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CircuitBreakerConfig":
        return cls(
            config_id=data.get("config_id", ""),
            failure_threshold=data.get("failure_threshold", 5),
            recovery_timeout_seconds=data.get("recovery_timeout_seconds", 30.0),
            half_open_max_calls=data.get("half_open_max_calls", 3),
            success_threshold_for_close=data.get("success_threshold_for_close", 2),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CircuitBreakerConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"CircuitBreakerConfig(threshold={self.failure_threshold}, timeout={self.recovery_timeout_seconds}s)"


@dataclass
class CircuitBreakerState:
    """Current state of a circuit breaker."""

    breaker_id: str = ""
    state: str = "closed"  # closed, open, half_open
    failure_count: int = 0
    success_count: int = 0
    last_failure_at: Optional[float] = None
    last_success_at: Optional[float] = None
    opened_at: Optional[float] = None
    half_open_calls: int = 0

    def record_success(self, timestamp: float) -> None:
        """Record a successful call."""
        self.last_success_at = timestamp
        self.success_count += 1
        if self.state == "half_open":
            self.half_open_calls += 1
            if self.success_count >= 2:  # will be set externally
                pass

    def record_failure(self, timestamp: float) -> None:
        """Record a failed call."""
        self.last_failure_at = timestamp
        self.failure_count += 1

    def open(self, timestamp: float) -> None:
        """Open the circuit breaker."""
        self.state = "open"
        self.opened_at = timestamp
        self.half_open_calls = 0

    def half_open(self, timestamp: float) -> None:
        """Move to half-open state."""
        self.state = "half_open"
        self.half_open_calls = 0

    def close(self, timestamp: float) -> None:
        """Close the circuit breaker."""
        self.state = "closed"
        self.failure_count = 0
        self.success_count = 0
        self.half_open_calls = 0
        self.opened_at = None

    @property
    def is_open(self) -> bool:
        return self.state == "open"

    @property
    def is_closed(self) -> bool:
        return self.state == "closed"

    @property
    def is_half_open(self) -> bool:
        return self.state == "half_open"

    def to_dict(self) -> dict[str, Any]:
        return {
            "breaker_id": self.breaker_id,
            "state": self.state,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "last_failure_at": self.last_failure_at,
            "last_success_at": self.last_success_at,
            "opened_at": self.opened_at,
            "half_open_calls": self.half_open_calls,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CircuitBreakerState":
        return cls(
            breaker_id=data.get("breaker_id", ""),
            state=data.get("state", "closed"),
            failure_count=data.get("failure_count", 0),
            success_count=data.get("success_count", 0),
            last_failure_at=data.get("last_failure_at"),
            last_success_at=data.get("last_success_at"),
            opened_at=data.get("opened_at"),
            half_open_calls=data.get("half_open_calls", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CircuitBreakerState):
            return NotImplemented
        return self.breaker_id == other.breaker_id

    def __hash__(self) -> int:
        return hash(self.breaker_id)

    def __str__(self) -> str:
        return f"CircuitBreakerState({self.state}, failures={self.failure_count})"


__all__ = [
    "CircuitBreakerConfig",
    "CircuitBreakerState",
]