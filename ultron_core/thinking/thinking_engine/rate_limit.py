"""
Rate limiting engine for the thinking engine.

Provides rate limiter configuration, token bucket state, leaky bucket
state, and rate limit check results with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time


@dataclass
class RateLimitConfig:
    """Configuration for a rate limiter."""

    config_id: str = ""
    requests_per_second: float = 10.0
    burst_capacity: int = 20
    algorithm: str = "token_bucket"  # token_bucket, leaky_bucket

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "requests_per_second": self.requests_per_second,
            "burst_capacity": self.burst_capacity,
            "algorithm": self.algorithm,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RateLimitConfig":
        return cls(
            config_id=data.get("config_id", ""),
            requests_per_second=data.get("requests_per_second", 10.0),
            burst_capacity=data.get("burst_capacity", 20),
            algorithm=data.get("algorithm", "token_bucket"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RateLimitConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"RateLimitConfig({self.requests_per_second} rps, burst={self.burst_capacity})"


@dataclass
class TokenBucket:
    """Token bucket state for rate limiting."""

    bucket_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    capacity: int = 20
    tokens: float = 0.0
    refill_rate: float = 10.0  # tokens per second
    last_refill_at: float = field(default_factory=time.time)

    def refill(self, now: Optional[float] = None) -> None:
        """Refill tokens based on elapsed time."""
        if now is None:
            now = time.time()
        elapsed = now - self.last_refill_at
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill_at = now

    def consume(self, tokens: int = 1, now: Optional[float] = None) -> bool:
        """Try to consume tokens. Returns True if successful."""
        self.refill(now)
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

    @property
    def available_tokens(self) -> float:
        self.refill()
        return self.tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_id": self.bucket_id,
            "capacity": self.capacity,
            "tokens": self.tokens,
            "refill_rate": self.refill_rate,
            "last_refill_at": self.last_refill_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TokenBucket":
        return cls(
            bucket_id=data.get("bucket_id", str(uuid.uuid4())[:16]),
            capacity=data.get("capacity", 20),
            tokens=data.get("tokens", 20.0),
            refill_rate=data.get("refill_rate", 10.0),
            last_refill_at=data.get("last_refill_at", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TokenBucket):
            return NotImplemented
        return self.bucket_id == other.bucket_id

    def __hash__(self) -> int:
        return hash(self.bucket_id)

    def __str__(self) -> str:
        return f"TokenBucket(tokens={self.tokens:.1f}/{self.capacity})"


import uuid  # noqa: E402


@dataclass
class RateLimitResult:
    """Result of a rate limit check."""

    allowed: bool = True
    remaining: int = 0
    reset_at: Optional[float] = None
    retry_after_seconds: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "remaining": self.remaining,
            "reset_at": self.reset_at,
            "retry_after_seconds": self.retry_after_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RateLimitResult":
        return cls(
            allowed=data.get("allowed", True),
            remaining=data.get("remaining", 0),
            reset_at=data.get("reset_at"),
            retry_after_seconds=data.get("retry_after_seconds"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RateLimitResult):
            return NotImplemented
        return self.allowed == other.allowed

    def __hash__(self) -> int:
        return hash(self.allowed)

    def __str__(self) -> str:
        return f"RateLimitResult(allowed={self.allowed}, remaining={self.remaining})"


__all__ = [
    "RateLimitConfig",
    "TokenBucket",
    "RateLimitResult",
]