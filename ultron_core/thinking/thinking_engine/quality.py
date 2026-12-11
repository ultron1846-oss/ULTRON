"""
Quality scoring engine for the thinking engine.

Provides quality scoring, tier classification, breakdown analysis,
and recommendation generation with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class QualityDimension:
    """A single quality dimension score."""

    name: str
    score: float = 0.0
    weight: float = 1.0
    description: Optional[str] = None

    @property
    def weighted_score(self) -> float:
        return self.score * self.weight

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "score": self.score,
            "weight": self.weight,
            "weighted_score": self.weighted_score,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QualityDimension":
        return cls(
            name=data["name"],
            score=data.get("score", 0.0),
            weight=data.get("weight", 1.0),
            description=data.get("description"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QualityDimension):
            return NotImplemented
        return self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __str__(self) -> str:
        return f"QualityDimension({self.name}={self.score:.2f})"


@dataclass
class QualityResult:
    """Result of quality scoring."""

    overall_score: float = 0.0
    tier: str = "low"
    dimensions: list[QualityDimension] = field(default_factory=list)
    confidence: float = 0.5
    recommendations: list[str] = field(default_factory=list)

    @property
    def dimension_count(self) -> int:
        return len(self.dimensions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_score": self.overall_score,
            "tier": self.tier,
            "dimensions": [d.to_dict() for d in self.dimensions],
            "confidence": self.confidence,
            "recommendations": self.recommendations,
            "dimension_count": self.dimension_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QualityResult":
        return cls(
            overall_score=data.get("overall_score", 0.0),
            tier=data.get("tier", "low"),
            dimensions=[QualityDimension.from_dict(d) for d in data.get("dimensions", [])],
            confidence=data.get("confidence", 0.5),
            recommendations=data.get("recommendations", []),
        )

    def clone(self) -> "QualityResult":
        return QualityResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QualityResult):
            return NotImplemented
        return self.overall_score == other.overall_score

    def __hash__(self) -> int:
        return hash(self.overall_score)

    def __str__(self) -> str:
        return f"QualityResult(score={self.overall_score:.2f}, tier={self.tier})"


__all__ = [
    "QualityDimension",
    "QualityResult",
]