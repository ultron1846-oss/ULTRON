"""
Self-consistency system for the thinking engine.

Provides consistency voting, agreement scoring, candidate comparison,
and consistency result tracking with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ConsistencyVote:
    """A single consistency vote."""

    vote_id: str = ""
    candidate_id: str = ""
    voter_id: str = ""
    score: float = 0.0
    reasoning: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vote_id": self.vote_id,
            "candidate_id": self.candidate_id,
            "voter_id": self.voter_id,
            "score": self.score,
            "reasoning": self.reasoning,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConsistencyVote":
        return cls(
            vote_id=data.get("vote_id", ""),
            candidate_id=data.get("candidate_id", ""),
            voter_id=data.get("voter_id", ""),
            score=data.get("score", 0.0),
            reasoning=data.get("reasoning"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConsistencyVote):
            return NotImplemented
        return self.vote_id == other.vote_id

    def __hash__(self) -> int:
        return hash(self.vote_id)

    def __str__(self) -> str:
        return f"ConsistencyVote(candidate={self.candidate_id}, score={self.score:.2f})"


@dataclass
class ConsistencyResult:
    """Result of self-consistency voting."""

    sample_count: int = 0
    agreement_threshold: float = 0.5
    voting_method: str = "majority"
    votes: list[ConsistencyVote] = field(default_factory=list)
    agreement_score: float = 0.0
    consensus_reached: bool = False
    winning_candidate: Optional[str] = None

    @property
    def vote_count(self) -> int:
        return len(self.votes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "agreement_threshold": self.agreement_threshold,
            "voting_method": self.voting_method,
            "votes": [v.to_dict() for v in self.votes],
            "agreement_score": self.agreement_score,
            "consensus_reached": self.consensus_reached,
            "winning_candidate": self.winning_candidate,
            "vote_count": self.vote_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConsistencyResult":
        return cls(
            sample_count=data.get("sample_count", 0),
            agreement_threshold=data.get("agreement_threshold", 0.5),
            voting_method=data.get("voting_method", "majority"),
            votes=[ConsistencyVote.from_dict(v) for v in data.get("votes", [])],
            agreement_score=data.get("agreement_score", 0.0),
            consensus_reached=data.get("consensus_reached", False),
            winning_candidate=data.get("winning_candidate"),
        )

    def clone(self) -> "ConsistencyResult":
        return ConsistencyResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConsistencyResult):
            return NotImplemented
        return self.consensus_reached == other.consensus_reached

    def __hash__(self) -> int:
        return hash(self.consensus_reached)

    def __str__(self) -> str:
        return f"ConsistencyResult(votes={self.vote_count}, consensus={self.consensus_reached})"


__all__ = [
    "ConsistencyVote",
    "ConsistencyResult",
]