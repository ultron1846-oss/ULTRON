"""
Neural architecture search engine for the thinking engine.

Provides NAS configuration, architecture trials, search space definitions,
and trial result tracking with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ArchitectureSpec:
    """A neural architecture specification."""

    spec_id: str = ""
    search_space: str = "darts"
    layers: list[dict[str, Any]] = field(default_factory=list)
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    parameter_count: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "search_space": self.search_space,
            "layers": self.layers,
            "hyperparameters": self.hyperparameters,
            "parameter_count": self.parameter_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArchitectureSpec":
        return cls(
            spec_id=data.get("spec_id", ""),
            search_space=data.get("search_space", "darts"),
            layers=data.get("layers", []),
            hyperparameters=data.get("hyperparameters", {}),
            parameter_count=data.get("parameter_count"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArchitectureSpec):
            return NotImplemented
        return self.spec_id == other.spec_id

    def __hash__(self) -> int:
        return hash(self.spec_id)

    def __str__(self) -> str:
        return f"ArchitectureSpec(space={self.search_space}, layers={len(self.layers)})"


@dataclass
class ArchitectureTrial:
    """A single NAS trial."""

    trial_id: str = ""
    spec: Optional[ArchitectureSpec] = None
    metric: str = "accuracy"
    score: float = 0.0
    status: str = "pending"  # pending, running, completed, failed
    duration_seconds: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "spec": self.spec.to_dict() if self.spec else None,
            "metric": self.metric,
            "score": self.score,
            "status": self.status,
            "duration_seconds": self.duration_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArchitectureTrial":
        return cls(
            trial_id=data.get("trial_id", ""),
            spec=ArchitectureSpec.from_dict(data["spec"]) if data.get("spec") else None,
            metric=data.get("metric", "accuracy"),
            score=data.get("score", 0.0),
            status=data.get("status", "pending"),
            duration_seconds=data.get("duration_seconds"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArchitectureTrial):
            return NotImplemented
        return self.trial_id == other.trial_id

    def __hash__(self) -> int:
        return hash(self.trial_id)

    def __str__(self) -> str:
        return f"ArchitectureTrial(score={self.score:.4f}, status={self.status})"


@dataclass
class NASResult:
    """Result of neural architecture search."""

    search_space: str = "darts"
    max_trials: int = 10
    trials: list[ArchitectureTrial] = field(default_factory=list)
    best_spec: Optional[ArchitectureSpec] = None
    best_score: float = 0.0
    metric: str = "accuracy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "search_space": self.search_space,
            "max_trials": self.max_trials,
            "trials": [t.to_dict() for t in self.trials],
            "best_spec": self.best_spec.to_dict() if self.best_spec else None,
            "best_score": self.best_score,
            "metric": self.metric,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NASResult":
        return cls(
            search_space=data.get("search_space", "darts"),
            max_trials=data.get("max_trials", 10),
            trials=[ArchitectureTrial.from_dict(t) for t in data.get("trials", [])],
            best_spec=ArchitectureSpec.from_dict(data["best_spec"])
            if data.get("best_spec")
            else None,
            best_score=data.get("best_score", 0.0),
            metric=data.get("metric", "accuracy"),
        )

    def clone(self) -> "NASResult":
        return NASResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NASResult):
            return NotImplemented
        return self.best_score == other.best_score

    def __hash__(self) -> int:
        return hash(self.best_score)

    def __str__(self) -> str:
        return f"NASResult(best_score={self.best_score:.4f}, trials={len(self.trials)})"


__all__ = [
    "ArchitectureSpec",
    "ArchitectureTrial",
    "NASResult",
]