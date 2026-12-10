"""
Uncertainty quantification engine for the thinking engine.

Provides uncertainty estimation, confidence intervals, entropy-based
uncertainty, and refusal-on-uncertainty logic with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class UncertaintyEstimate:
    """A single uncertainty estimate."""

    estimate_id: str = ""
    method: str = "entropy"  # entropy, variance, ensemble
    value: float = 0.0
    confidence_level: float = 0.95
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate_id": self.estimate_id,
            "method": self.method,
            "value": self.value,
            "confidence_level": self.confidence_level,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UncertaintyEstimate":
        return cls(
            estimate_id=data.get("estimate_id", ""),
            method=data.get("method", "entropy"),
            value=data.get("value", 0.0),
            confidence_level=data.get("confidence_level", 0.95),
            timestamp=data.get("timestamp", ""),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UncertaintyEstimate):
            return NotImplemented
        return self.estimate_id == other.estimate_id

    def __hash__(self) -> int:
        return hash(self.estimate_id)

    def __str__(self) -> str:
        return f"UncertaintyEstimate({self.method}={self.value:.3f})"


@dataclass
class ConfidenceInterval:
    """A confidence interval for an estimate."""

    lower: float = 0.0
    upper: float = 1.0
    confidence_level: float = 0.95
    method: str = "normal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "confidence_level": self.confidence_level,
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfidenceInterval":
        return cls(
            lower=data.get("lower", 0.0),
            upper=data.get("upper", 1.0),
            confidence_level=data.get("confidence_level", 0.95),
            method=data.get("method", "normal"),
        )

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConfidenceInterval):
            return NotImplemented
        return self.lower == other.lower and self.upper == other.upper

    def __hash__(self) -> int:
        return hash((self.lower, self.upper))

    def __str__(self) -> str:
        return f"ConfidenceInterval({self.lower:.3f}, {self.upper:.3f})"


@dataclass
class UncertaintyBreakdown:
    """Detailed uncertainty breakdown."""

    aleatoric: float = 0.0
    epistemic: float = 0.0
    total: float = 0.0
    entropy: float = 0.0
    variance: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "aleatoric": self.aleatoric,
            "epistemic": self.epistemic,
            "total": self.total,
            "entropy": self.entropy,
            "variance": self.variance,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UncertaintyBreakdown":
        return cls(
            aleatoric=data.get("aleatoric", 0.0),
            epistemic=data.get("epistemic", 0.0),
            total=data.get("total", 0.0),
            entropy=data.get("entropy", 0.0),
            variance=data.get("variance", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UncertaintyBreakdown):
            return NotImplemented
        return self.total == other.total

    def __hash__(self) -> int:
        return hash(self.total)

    def __str__(self) -> str:
        return f"UncertaintyBreakdown(total={self.total:.3f})"


@dataclass
class UncertaintyResult:
    """Result of uncertainty quantification."""

    estimates: list[UncertaintyEstimate] = field(default_factory=list)
    breakdown: Optional[UncertaintyBreakdown] = None
    confidence_intervals: list[ConfidenceInterval] = field(default_factory=list)
    should_refuse: bool = False
    refusal_threshold: float = 0.7
    overall_confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimates": [e.to_dict() for e in self.estimates],
            "breakdown": self.breakdown.to_dict() if self.breakdown else None,
            "confidence_intervals": [c.to_dict() for c in self.confidence_intervals],
            "should_refuse": self.should_refuse,
            "refusal_threshold": self.refusal_threshold,
            "overall_confidence": self.overall_confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UncertaintyResult":
        return cls(
            estimates=[
                UncertaintyEstimate.from_dict(e) for e in data.get("estimates", [])
            ],
            breakdown=UncertaintyBreakdown.from_dict(data["breakdown"])
            if data.get("breakdown")
            else None,
            confidence_intervals=[
                ConfidenceInterval.from_dict(c)
                for c in data.get("confidence_intervals", [])
            ],
            should_refuse=data.get("should_refuse", False),
            refusal_threshold=data.get("refusal_threshold", 0.7),
            overall_confidence=data.get("overall_confidence", 0.5),
        )

    def clone(self) -> "UncertaintyResult":
        return UncertaintyResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UncertaintyResult):
            return NotImplemented
        return self.should_refuse == other.should_refuse

    def __hash__(self) -> int:
        return hash(self.should_refuse)

    def __str__(self) -> str:
        return f"UncertaintyResult(refuse={self.should_refuse}, conf={self.overall_confidence:.2f})"


__all__ = [
    "UncertaintyEstimate",
    "ConfidenceInterval",
    "UncertaintyBreakdown",
    "UncertaintyResult",
]