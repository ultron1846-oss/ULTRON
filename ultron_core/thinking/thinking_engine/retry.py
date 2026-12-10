"""
Retry engine for the thinking engine.

Provides retry policy definitions, backoff strategies, retry state
management, and retry configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time


@dataclass
class RetryPolicy:
    """A retry policy configuration."""

    policy_id: str = ""
    max_attempts: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 60.0
    backoff_multiplier: float = 2.0
    jitter_enabled: bool = True
    retryable_errors: tuple[str, ...] = ("timeout", "connection_error", "rate_limit")

    def delay_for_attempt(self, attempt: int) -> float:
        """Compute the delay before the given attempt number (0-indexed)."""
        delay = self.base_delay_seconds * (self.backoff_multiplier ** attempt)
        delay = min(delay, self.max_delay_seconds)
        if self.jitter_enabled:
            import random
            delay = delay * (0.5 + random.random())
        return delay

    def is_retryable(self, error_type: str) -> bool:
        """Check if an error type is retryable."""
        return error_type in self.retryable_errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "max_attempts": self.max_attempts,
            "base_delay_seconds": self.base_delay_seconds,
            "max_delay_seconds": self.max_delay_seconds,
            "backoff_multiplier": self.backoff_multiplier,
            "jitter_enabled": self.jitter_enabled,
            "retryable_errors": list(self.retryable_errors),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RetryPolicy":
        return cls(
            policy_id=data.get("policy_id", ""),
            max_attempts=data.get("max_attempts", 3),
            base_delay_seconds=data.get("base_delay_seconds", 1.0),
            max_delay_seconds=data.get("max_delay_seconds", 60.0),
            backoff_multiplier=data.get("backoff_multiplier", 2.0),
            jitter_enabled=data.get("jitter_enabled", True),
            retryable_errors=tuple(data.get("retryable_errors", ["timeout", "connection_error", "rate_limit"])),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RetryPolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"RetryPolicy(max_attempts={self.max_attempts}, base_delay={self.base_delay_seconds}s)"


@dataclass
class RetryState:
    """Current state of a retry operation."""

    operation_id: str = ""
    attempt_count: int = 0
    last_error: Optional[str] = None
    first_attempt_at: Optional[float] = None
    last_attempt_at: Optional[float] = None
    completed: bool = False
    success: bool = False

    def start(self, timestamp: float) -> None:
        """Mark the start of the first attempt."""
        self.first_attempt_at = timestamp
        self.last_attempt_at = timestamp
        self.attempt_count = 1

    def record_attempt(self, timestamp: float, error: Optional[str] = None) -> None:
        """Record an additional attempt."""
        self.attempt_count += 1
        self.last_attempt_at = timestamp
        if error:
            self.last_error = error

    def complete(self, success: bool, timestamp: float) -> None:
        """Mark the operation as complete."""
        self.completed = True
        self.success = success
        self.last_attempt_at = timestamp

    @property
    def elapsed_seconds(self) -> Optional[float]:
        if self.first_attempt_at is None or self.last_attempt_at is None:
            return None
        return self.last_attempt_at - self.first_attempt_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "attempt_count": self.attempt_count,
            "last_error": self.last_error,
            "first_attempt_at": self.first_attempt_at,
            "last_attempt_at": self.last_attempt_at,
            "completed": self.completed,
            "success": self.success,
            "elapsed_seconds": self.elapsed_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RetryState":
        return cls(
            operation_id=data.get("operation_id", ""),
            attempt_count=data.get("attempt_count", 0),
            last_error=data.get("last_error"),
            first_attempt_at=data.get("first_attempt_at"),
            last_attempt_at=data.get("last_attempt_at"),
            completed=data.get("completed", False),
            success=data.get("success", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RetryState):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"RetryState(op={self.operation_id}, attempts={self.attempt_count}, success={self.success})"


__all__ = [
    "RetryPolicy",
    "RetryState",
]