"""
Quality scoring system for the thinking engine.

Provides quality scoring models, tier classification, dimension analysis,
and quality trend tracking with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class QualityModel:
    """A quality scoring model configuration."""

    model_id: str = ""
    name: str = "default"
    version: str = "1.0"
    weights: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "version": self.version,
            "weights": self.weights,
            "thresholds": self.thresholds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QualityModel":
        return cls(
            model_id=data.get("model_id", ""),
            name=data.get("name", "default"),
            version=data.get("version", "1.0"),
            weights=data.get("weights", {}),
            thresholds=data.get("thresholds", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QualityModel):
            return NotImplemented
        return self.model_id == other.model_id

    def __hash__(self) -> int:
        return hash(self.model_id)

    def __str__(self) -> str:
        return f"QualityModel({self.name} v{self.version})"


@dataclass
class QualityTrend:
    """A quality trend over time."""

    trend_id: str = ""
    timestamp: str = ""
    quality_score: float = 0.0
    trend_direction: str = "stable"  # improving, declining, stable
    change_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trend_id": self.trend_id,
            "timestamp": self.timestamp,
            "quality_score": self.quality_score,
            "trend_direction": self.trend_direction,
            "change_rate": self.change_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QualityTrend":
        return cls(
            trend_id=data.get("trend_id", ""),
            timestamp=data.get("timestamp", ""),
            quality_score=data.get("quality_score", 0.0),
            trend_direction=data.get("trend_direction", "stable"),
            change_rate=data.get("change_rate", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QualityTrend):
            return NotImplemented
        return self.trend_id == other.trend_id

    def __hash__(self) -> int:
        return hash(self.trend_id)

    def __str__(self) -> str:
        return f"QualityTrend(score={self.quality_score:.2f}, dir={self.trend_direction})"


__all__ = [
    "QualityModel",
    "QualityTrend",
]