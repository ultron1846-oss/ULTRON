"""
Meta reasoning engine for the thinking engine.

Provides meta reasoning configuration, self-critique rounds, recursive
reasoning depth, and critique threshold management with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class CritiqueRound:
    """A single self-critique round."""

    round_number: int
    critique: str
    score: float = 0.5
    suggested_changes: list[str] = field(default_factory=list)
    accepted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_number": self.round_number,
            "critique": self.critique,
            "score": self.score,
            "suggested_changes": self.suggested_changes,
            "accepted": self.accepted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CritiqueRound":
        return cls(
            round_number=data["round_number"],
            critique=data["critique"],
            score=data.get("score", 0.5),
            suggested_changes=data.get("suggested_changes", []),
            accepted=data.get("accepted", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CritiqueRound):
            return NotImplemented
        return self.round_number == other.round_number

    def __hash__(self) -> int:
        return hash(self.round_number)

    def __str__(self) -> str:
        return f"CritiqueRound(round={self.round_number}, score={self.score:.2f})"


@dataclass
class MetaReasoningResult:
    """Result of meta reasoning."""

    reasoning_depth: int = 2
    self_critique_enabled: bool = False
    critique_threshold: float = 0.5
    max_critique_rounds: int = 3
    enable_recursive_reasoning: bool = False
    max_recursion_depth: int = 3
    critique_rounds: list[CritiqueRound] = field(default_factory=list)
    final_confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "reasoning_depth": self.reasoning_depth,
            "self_critique_enabled": self.self_critique_enabled,
            "critique_threshold": self.critique_threshold,
            "max_critique_rounds": self.max_critique_rounds,
            "enable_recursive_reasoning": self.enable_recursive_reasoning,
            "max_recursion_depth": self.max_recursion_depth,
            "critique_rounds": [c.to_dict() for c in self.critique_rounds],
            "final_confidence": self.final_confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetaReasoningResult":
        return cls(
            reasoning_depth=data.get("reasoning_depth", 2),
            self_critique_enabled=data.get("self_critique_enabled", False),
            critique_threshold=data.get("critique_threshold", 0.5),
            max_critique_rounds=data.get("max_critique_rounds", 3),
            enable_recursive_reasoning=data.get("enable_recursive_reasoning", False),
            max_recursion_depth=data.get("max_recursion_depth", 3),
            critique_rounds=[
                CritiqueRound.from_dict(c) for c in data.get("critique_rounds", [])
            ],
            final_confidence=data.get("final_confidence", 0.5),
        )

    def clone(self) -> "MetaReasoningResult":
        return MetaReasoningResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetaReasoningResult):
            return NotImplemented
        return self.reasoning_depth == other.reasoning_depth

    def __hash__(self) -> int:
        return hash(self.reasoning_depth)

    def __str__(self) -> str:
        return f"MetaReasoningResult(depth={self.reasoning_depth}, rounds={len(self.critique_rounds)})"


__all__ = [
    "CritiqueRound",
    "MetaReasoningResult",
]