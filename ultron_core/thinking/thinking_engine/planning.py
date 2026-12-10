"""
Hierarchical planning engine for the thinking engine.

Provides plan construction, step decomposition, backtracking support,
and plan reuse with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import uuid


@dataclass
class PlanStep:
    """A single step in a plan."""

    step_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""
    parent_step_id: Optional[str] = None
    depth: int = 0
    status: str = "pending"  # pending, in_progress, completed, failed
    estimated_duration_seconds: Optional[float] = None
    actual_duration_seconds: Optional[float] = None
    success: Optional[bool] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "description": self.description,
            "parent_step_id": self.parent_step_id,
            "depth": self.depth,
            "status": self.status,
            "estimated_duration_seconds": self.estimated_duration_seconds,
            "actual_duration_seconds": self.actual_duration_seconds,
            "success": self.success,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanStep":
        return cls(
            step_id=data.get("step_id", str(uuid.uuid4())[:8]),
            description=data.get("description", ""),
            parent_step_id=data.get("parent_step_id"),
            depth=data.get("depth", 0),
            status=data.get("status", "pending"),
            estimated_duration_seconds=data.get("estimated_duration_seconds"),
            actual_duration_seconds=data.get("actual_duration_seconds"),
            success=data.get("success"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PlanStep):
            return NotImplemented
        return self.step_id == other.step_id

    def __hash__(self) -> int:
        return hash(self.step_id)

    def __str__(self) -> str:
        return f"PlanStep({self.depth}: {self.description[:40]}...)"


@dataclass
class PlanBranch:
    """A branch in a hierarchical plan."""

    branch_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_step_id: Optional[str] = None
    steps: list[PlanStep] = field(default_factory=list)
    is_active: bool = True
    backtracked: bool = False

    def add_step(self, step: PlanStep) -> None:
        """Add a step to the branch."""
        self.steps.append(step)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "parent_step_id": self.parent_step_id,
            "steps": [s.to_dict() for s in self.steps],
            "is_active": self.is_active,
            "backtracked": self.backtracked,
            "step_count": self.step_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanBranch":
        return cls(
            branch_id=data.get("branch_id", str(uuid.uuid4())[:8]),
            parent_step_id=data.get("parent_step_id"),
            steps=[PlanStep.from_dict(s) for s in data.get("steps", [])],
            is_active=data.get("is_active", True),
            backtracked=data.get("backtracked", False),
        )

    def clone(self) -> "PlanBranch":
        return PlanBranch.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PlanBranch):
            return NotImplemented
        return self.branch_id == other.branch_id

    def __hash__(self) -> int:
        return hash(self.branch_id)

    def __str__(self) -> str:
        return f"PlanBranch(id={self.branch_id}, steps={self.step_count})"


@dataclass
class PlanningResult:
    """Result of hierarchical planning."""

    root_step: Optional[PlanStep] = None
    branches: list[PlanBranch] = field(default_factory=list)
    max_depth: int = 5
    max_branches: int = 3
    backtracking_enabled: bool = False
    plan_confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_step": self.root_step.to_dict() if self.root_step else None,
            "branches": [b.to_dict() for b in self.branches],
            "max_depth": self.max_depth,
            "max_branches": self.max_branches,
            "backtracking_enabled": self.backtracking_enabled,
            "plan_confidence": self.plan_confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanningResult":
        return cls(
            root_step=PlanStep.from_dict(data["root_step"]) if data.get("root_step") else None,
            branches=[PlanBranch.from_dict(b) for b in data.get("branches", [])],
            max_depth=data.get("max_depth", 5),
            max_branches=data.get("max_branches", 3),
            backtracking_enabled=data.get("backtracking_enabled", False),
            plan_confidence=data.get("plan_confidence", 0.5),
        )

    def clone(self) -> "PlanningResult":
        return PlanningResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PlanningResult):
            return NotImplemented
        return self.max_depth == other.max_depth

    def __hash__(self) -> int:
        return hash(self.max_depth)

    def __str__(self) -> str:
        return f"PlanningResult(depth={self.max_depth}, branches={len(self.branches)})"


__all__ = [
    "PlanStep",
    "PlanBranch",
    "PlanningResult",
]