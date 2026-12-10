"""
Adaptive budget system for the thinking engine.

Provides adaptive budget computation, difficulty-based adjustment,
budget extension, and budget tracking with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class AdaptiveBudget:
    """Adaptive budget configuration and result."""

    base_budget: int
    difficulty_score: float = 0.0
    multiplier: float = 1.0
    adjusted_budget: int = 0
    extension_used: bool = False
    extension_amount: int = 0
    max_budget: int = 512
    min_budget: int = 1

    def compute(self) -> int:
        """Compute the adjusted budget."""
        adjusted = int(self.base_budget * self.multiplier)
        adjusted = max(self.min_budget, min(self.max_budget, adjusted))
        self.adjusted_budget = adjusted
        return adjusted

    def extend(self, additional: int) -> int:
        """Extend the budget by additional tokens."""
        if additional < 0:
            return self.adjusted_budget
        self.extension_used = True
        self.extension_amount = additional
        self.adjusted_budget = min(self.max_budget, self.adjusted_budget + additional)
        return self.adjusted_budget

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_budget": self.base_budget,
            "difficulty_score": self.difficulty_score,
            "multiplier": self.multiplier,
            "adjusted_budget": self.adjusted_budget,
            "extension_used": self.extension_used,
            "extension_amount": self.extension_amount,
            "max_budget": self.max_budget,
            "min_budget": self.min_budget,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdaptiveBudget":
        return cls(
            base_budget=data.get("base_budget", 64),
            difficulty_score=data.get("difficulty_score", 0.0),
            multiplier=data.get("multiplier", 1.0),
            adjusted_budget=data.get("adjusted_budget", 64),
            extension_used=data.get("extension_used", False),
            extension_amount=data.get("extension_amount", 0),
            max_budget=data.get("max_budget", 512),
            min_budget=data.get("min_budget", 1),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AdaptiveBudget):
            return NotImplemented
        return self.adjusted_budget == other.adjusted_budget

    def __hash__(self) -> int:
        return hash(self.adjusted_budget)

    def __str__(self) -> str:
        return f"AdaptiveBudget(base={self.base_budget}, adjusted={self.adjusted_budget})"


@dataclass
class DifficultyScore:
    """A difficulty score with breakdown."""

    score: float = 0.0
    band: str = "simple"
    components: dict[str, float] = field(default_factory=dict)
    threshold_simple: float = 0.3
    threshold_moderate: float = 0.6
    threshold_complex: float = 0.8

    def classify(self) -> str:
        """Classify the difficulty into a band."""
        if self.score < self.threshold_simple:
            self.band = "simple"
        elif self.score < self.threshold_moderate:
            self.band = "moderate"
        elif self.score < self.threshold_complex:
            self.band = "complex"
        else:
            self.band = "very_complex"
        return self.band

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "band": self.band,
            "components": self.components,
            "threshold_simple": self.threshold_simple,
            "threshold_moderate": self.threshold_moderate,
            "threshold_complex": self.threshold_complex,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DifficultyScore":
        return cls(
            score=data.get("score", 0.0),
            band=data.get("band", "simple"),
            components=data.get("components", {}),
            threshold_simple=data.get("threshold_simple", 0.3),
            threshold_moderate=data.get("threshold_moderate", 0.6),
            threshold_complex=data.get("threshold_complex", 0.8),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DifficultyScore):
            return NotImplemented
        return self.score == other.score

    def __hash__(self) -> int:
        return hash(self.score)

    def __str__(self) -> str:
        return f"DifficultyScore(score={self.score:.2f}, band={self.band})"


__all__ = [
    "AdaptiveBudget",
    "DifficultyScore",
]