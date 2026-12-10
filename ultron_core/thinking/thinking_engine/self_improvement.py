"""
Self-improvement engine for the thinking engine.

Provides self-improvement configuration, feedback loops, improvement tracking,
and experience replay with full data structures.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class ImprovementRecord:
    """A single improvement record."""

    record_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    improvement_type: str = ""
    before_score: float = 0.0
    after_score: float = 0.0
    improvement_rate: float = 0.0
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def score_delta(self) -> float:
        return self.after_score - self.before_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "improvement_type": self.improvement_type,
            "before_score": self.before_score,
            "after_score": self.after_score,
            "improvement_rate": self.improvement_rate,
            "score_delta": self.score_delta,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImprovementRecord":
        return cls(
            record_id=data.get("record_id", str(uuid.uuid4())[:8]),
            improvement_type=data.get("improvement_type", ""),
            before_score=data.get("before_score", 0.0),
            after_score=data.get("after_score", 0.0),
            improvement_rate=data.get("improvement_rate", 0.0),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ImprovementRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ImprovementRecord({self.improvement_type}, delta={self.score_delta:+.3f})"


@dataclass
class FeedbackEntry:
    """A single feedback entry for self-improvement."""

    entry_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    feedback_text: str = ""
    rating: float = 0.0
    applied: bool = False
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "feedback_text": self.feedback_text,
            "rating": self.rating,
            "applied": self.applied,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeedbackEntry":
        return cls(
            entry_id=data.get("entry_id", str(uuid.uuid4())[:8]),
            feedback_text=data.get("feedback_text", ""),
            rating=data.get("rating", 0.0),
            applied=data.get("applied", False),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FeedbackEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"FeedbackEntry(rating={self.rating:.2f}, applied={self.applied})"


@dataclass
class SelfImprovementResult:
    """Result of self-improvement."""

    enabled: bool = False
    improvement_rate: float = 0.01
    feedback_loop_enabled: bool = False
    feedback_window: int = 10
    min_improvement: float = 0.0
    experience_replay_enabled: bool = False
    replay_frequency: int = 5
    improvement_records: list[ImprovementRecord] = field(default_factory=list)
    feedback_entries: list[FeedbackEntry] = field(default_factory=list)
    total_improvement: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "improvement_rate": self.improvement_rate,
            "feedback_loop_enabled": self.feedback_loop_enabled,
            "feedback_window": self.feedback_window,
            "min_improvement": self.min_improvement,
            "experience_replay_enabled": self.experience_replay_enabled,
            "replay_frequency": self.replay_frequency,
            "improvement_records": [r.to_dict() for r in self.improvement_records],
            "feedback_entries": [e.to_dict() for e in self.feedback_entries],
            "total_improvement": self.total_improvement,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SelfImprovementResult":
        return cls(
            enabled=data.get("enabled", False),
            improvement_rate=data.get("improvement_rate", 0.01),
            feedback_loop_enabled=data.get("feedback_loop_enabled", False),
            feedback_window=data.get("feedback_window", 10),
            min_improvement=data.get("min_improvement", 0.0),
            experience_replay_enabled=data.get("experience_replay_enabled", False),
            replay_frequency=data.get("replay_frequency", 5),
            improvement_records=[
                ImprovementRecord.from_dict(r)
                for r in data.get("improvement_records", [])
            ],
            feedback_entries=[
                FeedbackEntry.from_dict(e) for e in data.get("feedback_entries", [])
            ],
            total_improvement=data.get("total_improvement", 0.0),
        )

    def clone(self) -> "SelfImprovementResult":
        return SelfImprovementResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SelfImprovementResult):
            return NotImplemented
        return self.total_improvement == other.total_improvement

    def __hash__(self) -> int:
        return hash(self.total_improvement)

    def __str__(self) -> str:
        return f"SelfImprovementResult(enabled={self.enabled}, total={self.total_improvement:+.3f})"


__all__ = [
    "ImprovementRecord",
    "FeedbackEntry",
    "SelfImprovementResult",
]