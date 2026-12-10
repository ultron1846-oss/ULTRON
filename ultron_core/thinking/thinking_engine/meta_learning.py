"""
Meta-learning engine for the thinking engine.

Provides meta-learning configuration, experience replay, transfer learning,
and adaptation window management with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ExperienceEntry:
    """A single experience replay entry."""

    entry_id: str = ""
    state: str = ""
    action: str = ""
    reward: float = 0.0
    next_state: Optional[str] = None
    done: bool = False
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "state": self.state,
            "action": self.action,
            "reward": self.reward,
            "next_state": self.next_state,
            "done": self.done,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperienceEntry":
        return cls(
            entry_id=data.get("entry_id", ""),
            state=data.get("state", ""),
            action=data.get("action", ""),
            reward=data.get("reward", 0.0),
            next_state=data.get("next_state"),
            done=data.get("done", False),
            timestamp=data.get("timestamp", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExperienceEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"ExperienceEntry(reward={self.reward:.2f})"


@dataclass
class MetaLearningResult:
    """Result of meta-learning."""

    learning_rate: float = 0.01
    memory_size: int = 100
    experience_replay_enabled: bool = False
    transfer_learning_enabled: bool = False
    adaptation_window: int = 10
    replay_batch_size: int = 32
    improvement_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "memory_size": self.memory_size,
            "experience_replay_enabled": self.experience_replay_enabled,
            "transfer_learning_enabled": self.transfer_learning_enabled,
            "adaptation_window": self.adaptation_window,
            "replay_batch_size": self.replay_batch_size,
            "improvement_score": self.improvement_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetaLearningResult":
        return cls(
            learning_rate=data.get("learning_rate", 0.01),
            memory_size=data.get("memory_size", 100),
            experience_replay_enabled=data.get("experience_replay_enabled", False),
            transfer_learning_enabled=data.get("transfer_learning_enabled", False),
            adaptation_window=data.get("adaptation_window", 10),
            replay_batch_size=data.get("replay_batch_size", 32),
            improvement_score=data.get("improvement_score", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetaLearningResult):
            return NotImplemented
        return self.improvement_score == other.improvement_score

    def __hash__(self) -> int:
        return hash(self.improvement_score)

    def __str__(self) -> str:
        return f"MetaLearningResult(lr={self.learning_rate}, improvement={self.improvement_score:.3f})"


__all__ = [
    "ExperienceEntry",
    "MetaLearningResult",
]