"""
Temporal reasoning engine for the thinking engine.

Provides temporal chain construction, temporal reasoning, duration estimation,
and temporal causal reasoning with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import uuid


@dataclass
class TemporalStep:
    """A single step in a temporal chain."""

    step_index: int
    event: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    duration_seconds: Optional[float] = None
    confidence: float = 0.5
    preceding_event: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "event": self.event,
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
            "confidence": self.confidence,
            "preceding_event": self.preceding_event,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalStep":
        return cls(
            step_index=data["step_index"],
            event=data["event"],
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
            duration_seconds=data.get("duration_seconds"),
            confidence=data.get("confidence", 0.5),
            preceding_event=data.get("preceding_event"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TemporalStep):
            return NotImplemented
        return self.step_index == other.step_index

    def __hash__(self) -> int:
        return hash(self.step_index)

    def __str__(self) -> str:
        return f"TemporalStep({self.step_index}: {self.event[:40]}...)"


@dataclass
class TemporalChain:
    """A chain of temporal events."""

    chain_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    steps: list[TemporalStep] = field(default_factory=list)
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    total_duration_seconds: Optional[float] = None
    discount_factor: float = 0.95
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def add_step(
        self,
        event: str,
        duration_seconds: Optional[float] = None,
        confidence: float = 0.5,
    ) -> TemporalStep:
        """Add a step to the temporal chain."""
        step = TemporalStep(
            step_index=len(self.steps),
            event=event,
            duration_seconds=duration_seconds,
            confidence=confidence,
            preceding_event=self.steps[-1].event if self.steps else None,
        )
        self.steps.append(step)
        return step

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "steps": [s.to_dict() for s in self.steps],
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_duration_seconds": self.total_duration_seconds,
            "discount_factor": self.discount_factor,
            "created_at": self.created_at,
            "step_count": self.step_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalChain":
        return cls(
            chain_id=data.get("chain_id", str(uuid.uuid4())[:8]),
            steps=[TemporalStep.from_dict(s) for s in data.get("steps", [])],
            start_time=data.get("start_time"),
            end_time=data.get("end_time"),
            total_duration_seconds=data.get("total_duration_seconds"),
            discount_factor=data.get("discount_factor", 0.95),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def clone(self) -> "TemporalChain":
        return TemporalChain.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TemporalChain):
            return NotImplemented
        return self.chain_id == other.chain_id

    def __hash__(self) -> int:
        return hash(self.chain_id)

    def __str__(self) -> str:
        return f"TemporalChain(id={self.chain_id}, steps={self.step_count})"


@dataclass
class TemporalRelation:
    """A temporal relation between two events."""

    before_event: str
    after_event: str
    relation_type: str = "before"  # before, after, during, overlaps
    confidence: float = 0.5
    time_gap_seconds: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "before_event": self.before_event,
            "after_event": self.after_event,
            "relation_type": self.relation_type,
            "confidence": self.confidence,
            "time_gap_seconds": self.time_gap_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalRelation":
        return cls(
            before_event=data["before_event"],
            after_event=data["after_event"],
            relation_type=data.get("relation_type", "before"),
            confidence=data.get("confidence", 0.5),
            time_gap_seconds=data.get("time_gap_seconds"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TemporalRelation):
            return NotImplemented
        return (
            self.before_event == other.before_event
            and self.after_event == other.after_event
        )

    def __hash__(self) -> int:
        return hash((self.before_event, self.after_event))

    def __str__(self) -> str:
        return f"TemporalRelation({self.before_event} {self.relation_type} {self.after_event})"


@dataclass
class TemporalResult:
    """Result of temporal reasoning."""

    chain: Optional[TemporalChain] = None
    relations: list[TemporalRelation] = field(default_factory=list)
    conclusion: Optional[str] = None
    confidence: float = 0.5
    method: str = "temporal_chain"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain": self.chain.to_dict() if self.chain else None,
            "relations": [r.to_dict() for r in self.relations],
            "conclusion": self.conclusion,
            "confidence": self.confidence,
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalResult":
        return cls(
            chain=TemporalChain.from_dict(data["chain"]) if data.get("chain") else None,
            relations=[
                TemporalRelation.from_dict(r) for r in data.get("relations", [])
            ],
            conclusion=data.get("conclusion"),
            confidence=data.get("confidence", 0.5),
            method=data.get("method", "temporal_chain"),
        )

    def clone(self) -> "TemporalResult":
        return TemporalResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TemporalResult):
            return NotImplemented
        return self.method == other.method

    def __hash__(self) -> int:
        return hash(self.method)

    def __str__(self) -> str:
        return f"TemporalResult(method={self.method}, conf={self.confidence:.2f})"


__all__ = [
    "TemporalStep",
    "TemporalChain",
    "TemporalRelation",
    "TemporalResult",
]