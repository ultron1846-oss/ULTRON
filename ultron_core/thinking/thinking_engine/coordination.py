"""
Multi-agent coordination engine for the thinking engine.

Provides agent coordination, consensus building, conflict resolution,
and leader election with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import uuid


@dataclass
class AgentPosition:
    """A position taken by an agent in coordination."""

    agent_id: str
    position: str
    confidence: float = 0.5
    reasoning: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "position": self.position,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentPosition":
        return cls(
            agent_id=data["agent_id"],
            position=data["position"],
            confidence=data.get("confidence", 0.5),
            reasoning=data.get("reasoning"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentPosition):
            return NotImplemented
        return self.agent_id == other.agent_id

    def __hash__(self) -> int:
        return hash(self.agent_id)

    def __str__(self) -> str:
        return f"AgentPosition({self.agent_id}: {self.position[:30]}...)"


@dataclass
class CoordinationRound:
    """A single coordination round."""

    round_number: int
    positions: list[AgentPosition] = field(default_factory=list)
    consensus_reached: bool = False
    consensus_position: Optional[str] = None
    conflicts: list[str] = field(default_factory=list)

    def add_position(self, position: AgentPosition) -> None:
        """Add an agent position to the round."""
        self.positions.append(position)

    @property
    def agent_count(self) -> int:
        return len(self.positions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_number": self.round_number,
            "positions": [p.to_dict() for p in self.positions],
            "consensus_reached": self.consensus_reached,
            "consensus_position": self.consensus_position,
            "conflicts": self.conflicts,
            "agent_count": self.agent_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CoordinationRound":
        return cls(
            round_number=data["round_number"],
            positions=[AgentPosition.from_dict(p) for p in data.get("positions", [])],
            consensus_reached=data.get("consensus_reached", False),
            consensus_position=data.get("consensus_position"),
            conflicts=data.get("conflicts", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoordinationRound):
            return NotImplemented
        return self.round_number == other.round_number

    def __hash__(self) -> int:
        return hash(self.round_number)

    def __str__(self) -> str:
        return f"CoordinationRound(round={self.round_number}, consensus={self.consensus_reached})"


@dataclass
class CoordinationResult:
    """Result of multi-agent coordination."""

    rounds: list[CoordinationRound] = field(default_factory=list)
    final_position: Optional[str] = None
    consensus_reached: bool = False
    n_agents: int = 1
    coordination_method: str = "consensus"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": [r.to_dict() for r in self.rounds],
            "final_position": self.final_position,
            "consensus_reached": self.consensus_reached,
            "n_agents": self.n_agents,
            "coordination_method": self.coordination_method,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CoordinationResult":
        return cls(
            rounds=[CoordinationRound.from_dict(r) for r in data.get("rounds", [])],
            final_position=data.get("final_position"),
            consensus_reached=data.get("consensus_reached", False),
            n_agents=data.get("n_agents", 1),
            coordination_method=data.get("coordination_method", "consensus"),
        )

    def clone(self) -> "CoordinationResult":
        return CoordinationResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoordinationResult):
            return NotImplemented
        return self.consensus_reached == other.consensus_reached

    def __hash__(self) -> int:
        return hash(self.consensus_reached)

    def __str__(self) -> str:
        return f"CoordinationResult(consensus={self.consensus_reached}, agents={self.n_agents})"


__all__ = [
    "AgentPosition",
    "CoordinationRound",
    "CoordinationResult",
]