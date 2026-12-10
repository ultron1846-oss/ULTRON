"""
Beam search engine for the thinking engine.

Provides beam search definitions, beam search states, beam search
candidates, beam search results, and beam search configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class BeamSearchState:
    """A single beam search state."""

    state_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    sequence: list[Any] = field(default_factory=list)
    score: float = 0.0
    cumulative_log_prob: float = 0.0
    parent_id: Optional[str] = None
    depth: int = 0
    is_terminal: bool = False
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "name": self.name,
            "sequence": [str(s) for s in self.sequence],
            "score": self.score,
            "cumulative_log_prob": self.cumulative_log_prob,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "is_terminal": self.is_terminal,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BeamSearchState":
        return cls(
            state_id=data.get("state_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            sequence=data.get("sequence", []),
            score=data.get("score", 0.0),
            cumulative_log_prob=data.get("cumulative_log_prob", 0.0),
            parent_id=data.get("parent_id"),
            depth=data.get("depth", 0),
            is_terminal=data.get("is_terminal", False),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BeamSearchState):
            return NotImplemented
        return self.state_id == other.state_id

    def __hash__(self) -> int:
        return hash(self.state_id)

    def __str__(self) -> str:
        return f"BeamSearchState(depth={self.depth}, score={self.score:.3f}, terminal={self.is_terminal})"


@dataclass
class BeamSearchCandidate:
    """A beam search candidate."""

    candidate_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state_id: str = ""
    sequence: list[Any] = field(default_factory=list)
    score: float = 0.0
    log_prob: float = 0.0
    rank: int = 0
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "state_id": self.state_id,
            "sequence": [str(s) for s in self.sequence],
            "score": self.score,
            "log_prob": self.log_prob,
            "rank": self.rank,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BeamSearchCandidate":
        return cls(
            candidate_id=data.get("candidate_id", str(uuid.uuid4())[:16]),
            state_id=data.get("state_id", ""),
            sequence=data.get("sequence", []),
            score=data.get("score", 0.0),
            log_prob=data.get("log_prob", 0.0),
            rank=data.get("rank", 0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BeamSearchCandidate):
            return NotImplemented
        return self.candidate_id == other.candidate_id

    def __hash__(self) -> int:
        return hash(self.candidate_id)

    def __str__(self) -> str:
        return f"BeamSearchCandidate(rank={self.rank}, score={self.score:.3f})"


@dataclass
class BeamSearchResult:
    """A beam search result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    beam_width: int = 5
    max_depth: int = 100
    best_state_id: Optional[str] = None
    best_sequence: list[Any] = field(default_factory=list)
    best_score: float = 0.0
    candidates_explored: int = 0
    iterations: int = 0
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "name": self.name,
            "beam_width": self.beam_width,
            "max_depth": self.max_depth,
            "best_state_id": self.best_state_id,
            "best_sequence": [str(s) for s in self.best_sequence],
            "best_score": self.best_score,
            "candidates_explored": self.candidates_explored,
            "iterations": self.iterations,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BeamSearchResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            beam_width=data.get("beam_width", 5),
            max_depth=data.get("max_depth", 100),
            best_state_id=data.get("best_state_id"),
            best_sequence=data.get("best_sequence", []),
            best_score=data.get("best_score", 0.0),
            candidates_explored=data.get("candidates_explored", 0),
            iterations=data.get("iterations", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BeamSearchResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"BeamSearchResult(beam={self.beam_width}, best_score={self.best_score:.3f}, candidates={self.candidates_explored})"


@dataclass
class BeamSearchManager:
    """A manager of beam search states, candidates, and results."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    states: dict[str, BeamSearchState] = field(default_factory=dict)
    candidates: dict[str, BeamSearchCandidate] = field(default_factory=dict)
    results: dict[str, BeamSearchResult] = field(default_factory=dict)

    def add_state(self, state: BeamSearchState) -> None:
        """Add a state."""
        self.states[state.state_id] = state

    def add_candidate(self, candidate: BeamSearchCandidate) -> None:
        """Add a candidate."""
        self.candidates[candidate.candidate_id] = candidate

    def add_result(self, result: BeamSearchResult) -> None:
        """Add a result."""
        self.results[result.result_id] = result

    def get_state(self, state_id: str) -> Optional[BeamSearchState]:
        """Get a state by ID."""
        return self.states.get(state_id)

    def get_candidate(self, candidate_id: str) -> Optional[BeamSearchCandidate]:
        """Get a candidate by ID."""
        return self.candidates.get(candidate_id)

    def get_result(self, result_id: str) -> Optional[BeamSearchResult]:
        """Get a result by ID."""
        return self.results.get(result_id)

    def state_count(self) -> int:
        """Return the number of states."""
        return len(self.states)

    def candidate_count(self) -> int:
        """Return the number of candidates."""
        return len(self.candidates)

    def result_count(self) -> int:
        """Return the number of results."""
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "states": {sid: s.to_dict() for sid, s in self.states.items()},
            "candidates": {cid: c.to_dict() for cid, c in self.candidates.items()},
            "results": {rid: r.to_dict() for rid, r in self.results.items()},
            "state_count": self.state_count(),
            "candidate_count": self.candidate_count(),
            "result_count": self.result_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BeamSearchManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            states={sid: BeamSearchState.from_dict(s) for sid, s in data.get("states", {}).items()},
            candidates={cid: BeamSearchCandidate.from_dict(c) for cid, c in data.get("candidates", {}).items()},
            results={rid: BeamSearchResult.from_dict(r) for rid, r in data.get("results", {}).items()},
        )

    def clone(self) -> "BeamSearchManager":
        return BeamSearchManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BeamSearchManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"BeamSearchManager({self.name}, states={self.state_count()}, candidates={self.candidate_count()})"


@dataclass
class BeamSearchConfig:
    """Beam search engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_beam_width: int = 5
    default_max_depth: int = 100
    max_results: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_beam_width": self.default_beam_width,
            "default_max_depth": self.default_max_depth,
            "max_results": self.max_results,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BeamSearchConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_beam_width=data.get("default_beam_width", 5),
            default_max_depth=data.get("default_max_depth", 100),
            max_results=data.get("max_results", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BeamSearchConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"BeamSearchConfig({self.name}, beam_width={self.default_beam_width})"


__all__ = [
    "BeamSearchState",
    "BeamSearchCandidate",
    "BeamSearchResult",
    "BeamSearchManager",
    "BeamSearchConfig",
]