"""
Refusal system for the thinking engine.

Provides refusal threshold management, refusal category classification,
refusal reason generation, and refusal result tracking with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class RefusalReason:
    """A single refusal reason."""

    category: str
    reason: str
    severity: float = 0.0
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "reason": self.reason,
            "severity": self.severity,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RefusalReason":
        return cls(
            category=data["category"],
            reason=data["reason"],
            severity=data.get("severity", 0.0),
            confidence=data.get("confidence", 0.5),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RefusalReason):
            return NotImplemented
        return self.category == other.category and self.reason == other.reason

    def __hash__(self) -> int:
        return hash((self.category, self.reason))

    def __str__(self) -> str:
        return f"RefusalReason({self.category}: {self.reason[:40]}...)"


@dataclass
class RefusalResult:
    """Result of a refusal check."""

    refused: bool = False
    threshold: float = 0.0
    category: Optional[str] = None
    reasons: list[RefusalReason] = field(default_factory=list)
    refusal_message: Optional[str] = None

    def add_reason(self, reason: RefusalReason) -> None:
        """Add a refusal reason."""
        self.reasons.append(reason)

    @property
    def reason_count(self) -> int:
        return len(self.reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "refused": self.refused,
            "threshold": self.threshold,
            "category": self.category,
            "reasons": [r.to_dict() for r in self.reasons],
            "refusal_message": self.refusal_message,
            "reason_count": self.reason_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RefusalResult":
        return cls(
            refused=data.get("refused", False),
            threshold=data.get("threshold", 0.0),
            category=data.get("category"),
            reasons=[RefusalReason.from_dict(r) for r in data.get("reasons", [])],
            refusal_message=data.get("refusal_message"),
        )

    def clone(self) -> "RefusalResult":
        return RefusalResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RefusalResult):
            return NotImplemented
        return self.refused == other.refused

    def __hash__(self) -> int:
        return hash(self.refused)

    def __str__(self) -> str:
        return f"RefusalResult(refused={self.refused}, category={self.category})"


__all__ = [
    "RefusalReason",
    "RefusalResult",
]