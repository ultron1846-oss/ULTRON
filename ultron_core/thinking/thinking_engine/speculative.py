"""
Speculative decode engine for the thinking engine.

Provides speculative decoding configuration, draft token management,
acceptance tracking, and speculative execution with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class DraftToken:
    """A single draft token for speculative decoding."""

    token_id: int
    token_text: str
    probability: float = 0.0
    position: int = 0
    accepted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "token_text": self.token_text,
            "probability": self.probability,
            "position": self.position,
            "accepted": self.accepted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DraftToken":
        return cls(
            token_id=data["token_id"],
            token_text=data["token_text"],
            probability=data.get("probability", 0.0),
            position=data.get("position", 0),
            accepted=data.get("accepted", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DraftToken):
            return NotImplemented
        return self.token_id == other.token_id

    def __hash__(self) -> int:
        return hash(self.token_id)

    def __str__(self) -> str:
        return f"DraftToken(id={self.token_id}, text={self.token_text[:20]}..., acc={self.accepted})"


@dataclass
class SpeculativeConfig:
    """Configuration for speculative decoding."""

    k: int = 5
    acceptance_rate: float = 0.8
    enable_speculative: bool = False
    max_draft_tokens: int = 32
    min_acceptance_rate: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "acceptance_rate": self.acceptance_rate,
            "enable_speculative": self.enable_speculative,
            "max_draft_tokens": self.max_draft_tokens,
            "min_acceptance_rate": self.min_acceptance_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeConfig":
        return cls(
            k=data.get("k", 5),
            acceptance_rate=data.get("acceptance_rate", 0.8),
            enable_speculative=data.get("enable_speculative", False),
            max_draft_tokens=data.get("max_draft_tokens", 32),
            min_acceptance_rate=data.get("min_acceptance_rate", 0.5),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeConfig):
            return NotImplemented
        return self.k == other.k

    def __hash__(self) -> int:
        return hash(self.k)

    def __str__(self) -> str:
        return f"SpeculativeConfig(k={self.k}, rate={self.acceptance_rate})"


@dataclass
class SpeculativeResult:
    """Result of speculative decoding."""

    draft_tokens: list[DraftToken] = field(default_factory=list)
    accepted_tokens: list[DraftToken] = field(default_factory=list)
    rejected_tokens: list[DraftToken] = field(default_factory=list)
    acceptance_rate: float = 0.0
    speedup_factor: float = 1.0
    total_drafts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_tokens": [t.to_dict() for t in self.draft_tokens],
            "accepted_tokens": [t.to_dict() for t in self.accepted_tokens],
            "rejected_tokens": [t.to_dict() for t in self.rejected_tokens],
            "acceptance_rate": self.acceptance_rate,
            "speedup_factor": self.speedup_factor,
            "total_drafts": self.total_drafts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeResult":
        return cls(
            draft_tokens=[DraftToken.from_dict(t) for t in data.get("draft_tokens", [])],
            accepted_tokens=[DraftToken.from_dict(t) for t in data.get("accepted_tokens", [])],
            rejected_tokens=[DraftToken.from_dict(t) for t in data.get("rejected_tokens", [])],
            acceptance_rate=data.get("acceptance_rate", 0.0),
            speedup_factor=data.get("speedup_factor", 1.0),
            total_drafts=data.get("total_drafts", 0),
        )

    def clone(self) -> "SpeculativeResult":
        return SpeculativeResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeResult):
            return NotImplemented
        return self.acceptance_rate == other.acceptance_rate

    def __hash__(self) -> int:
        return hash(self.acceptance_rate)

    def __str__(self) -> str:
        return f"SpeculativeResult(acceptance={self.acceptance_rate:.2%}, speedup={self.speedup_factor:.2f}x)"


__all__ = [
    "DraftToken",
    "SpeculativeConfig",
    "SpeculativeResult",
]