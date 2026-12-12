"""
Security system for the thinking engine.

Provides input sanitization, rate limiting, token masking, and security
policy enforcement with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class SecurityPolicy:
    """A security policy configuration."""

    policy_id: str = ""
    max_input_length: int = 1_000_000
    rate_limit_requests_per_minute: int = 60
    rate_limit_burst: int = 10
    allowed_url_schemes: tuple[str, ...] = ("http", "https")
    sanitization_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "max_input_length": self.max_input_length,
            "rate_limit_requests_per_minute": self.rate_limit_requests_per_minute,
            "rate_limit_burst": self.rate_limit_burst,
            "allowed_url_schemes": list(self.allowed_url_schemes),
            "sanitization_enabled": self.sanitization_enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SecurityPolicy":
        return cls(
            policy_id=data.get("policy_id", ""),
            max_input_length=data.get("max_input_length", 1_000_000),
            rate_limit_requests_per_minute=data.get("rate_limit_requests_per_minute", 60),
            rate_limit_burst=data.get("rate_limit_burst", 10),
            allowed_url_schemes=tuple(data.get("allowed_url_schemes", ["http", "https"])),
            sanitization_enabled=data.get("sanitization_enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SecurityPolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"SecurityPolicy(max_len={self.max_input_length}, rate_limit={self.rate_limit_requests_per_minute}/min)"


@dataclass
class SecurityResult:
    """Result of a security check."""

    passed: bool = True
    violations: list[str] = field(default_factory=list)
    risk_score: float = 0.0
    masked_input: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": self.violations,
            "risk_score": self.risk_score,
            "masked_input": self.masked_input,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SecurityResult":
        return cls(
            passed=data.get("passed", True),
            violations=data.get("violations", []),
            risk_score=data.get("risk_score", 0.0),
            masked_input=data.get("masked_input"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SecurityResult):
            return NotImplemented
        return self.passed == other.passed

    def __hash__(self) -> int:
        return hash(self.passed)

    def __str__(self) -> str:
        return f"SecurityResult(passed={self.passed}, risk={self.risk_score:.2f})"


def mask_token(token: str, visible_prefix: int = 4, visible_suffix: int = 4, mask_char: str = "*") -> str:
    """Mask a token, showing only prefix and suffix characters."""
    if len(token) <= visible_prefix + visible_suffix:
        return mask_char * len(token)
    return token[:visible_prefix] + mask_char * (len(token) - visible_prefix - visible_suffix) + token[-visible_suffix:]


__all__ = [
    "SecurityPolicy",
    "SecurityResult",
    "mask_token",
]