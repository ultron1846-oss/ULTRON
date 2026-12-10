"""
Flow engine for the thinking engine.

Provides flow definitions, flow steps, flow execution, flow results,
and flow configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class FlowStep:
    """A single step in a flow."""

    step_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    handler: Optional[Callable] = None
    enabled: bool = True
    next_step_ids: list[str] = field(default_factory=list)
    condition: Optional[Callable] = None
    timeout_seconds: Optional[float] = None

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute this flow step with the given context."""
        if not self.enabled:
            return {"step_id": self.step_id, "skipped": True}
        if self.condition is not None and not self.condition(context):
            return {"step_id": self.step_id, "skipped": True}
        if self.handler is not None:
            result = self.handler(context)
            return {"step_id": self.step_id, "result": result}
        return {"step_id": self.step_id, "result": None}

    def get_next_steps(self) -> list[str]:
        """Get the IDs of the next steps."""
        return list(self.next_step_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "next_step_ids": self.next_step_ids,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlowStep":
        return cls(
            step_id=data.get("step_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            enabled=data.get("enabled", True),
            next_step_ids=data.get("next_step_ids", []),
            timeout_seconds=data.get("timeout_seconds"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FlowStep):
            return NotImplemented
        return self.step_id == other.step_id

    def __hash__(self) -> int:
        return hash(self.step_id)

    def __str__(self) -> str:
        return f"FlowStep({self.name}, next={len(self.next_step_ids)})"


@dataclass
class FlowDefinition:
    """A flow definition containing steps."""

    flow_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    steps: dict[str, FlowStep] = field(default_factory=dict)
    start_step_id: Optional[str] = None
    end_step_ids: list[str] = field(default_factory=list)

    def add_step(self, step: FlowStep, is_start: bool = False, is_end: bool = False) -> None:
        """Add a step to the flow."""
        self.steps[step.step_id] = step
        if is_start:
            self.start_step_id = step.step_id
        if is_end:
            self.end_step_ids.append(step.step_id)

    def remove_step(self, step_id: str) -> bool:
        """Remove a step by ID. Returns True if removed."""
        if step_id in self.steps:
            del self.steps[step_id]
            if self.start_step_id == step_id:
                self.start_step_id = None
            self.end_step_ids = [eid for eid in self.end_step_ids if eid != step_id]
            return True
        return False

    def get_step(self, step_id: str) -> Optional[FlowStep]:
        """Get a step by ID."""
        return self.steps.get(step_id)

    def step_count(self) -> int:
        """Return the number of steps."""
        return len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "flow_id": self.flow_id,
            "name": self.name,
            "description": self.description,
            "steps": {sid: s.to_dict() for sid, s in self.steps.items()},
            "start_step_id": self.start_step_id,
            "end_step_ids": self.end_step_ids,
            "step_count": self.step_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlowDefinition":
        return cls(
            flow_id=data.get("flow_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            steps={sid: FlowStep.from_dict(s) for sid, s in data.get("steps", {}).items()},
            start_step_id=data.get("start_step_id"),
            end_step_ids=data.get("end_step_ids", []),
        )

    def clone(self) -> "FlowDefinition":
        return FlowDefinition.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FlowDefinition):
            return NotImplemented
        return self.flow_id == other.flow_id

    def __hash__(self) -> int:
        return hash(self.flow_id)

    def __str__(self) -> str:
        return f"FlowDefinition({self.name}, steps={self.step_count()})"


@dataclass
class FlowExecution:
    """A flow execution record."""

    execution_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    flow_id: str = ""
    steps_executed: list[str] = field(default_factory=list)
    step_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    completed: bool = False
    success: bool = True
    duration_ms: float = 0.0
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)

    def add_step_result(self, step_id: str, result: dict[str, Any]) -> None:
        """Add a step result."""
        self.steps_executed.append(step_id)
        self.step_results[step_id] = result

    def get_step_result(self, step_id: str) -> Optional[dict[str, Any]]:
        """Get a step result by ID."""
        return self.step_results.get(step_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "flow_id": self.flow_id,
            "steps_executed": self.steps_executed,
            "step_results": self.step_results,
            "completed": self.completed,
            "success": self.success,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "started_at": self.started_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlowExecution":
        return cls(
            execution_id=data.get("execution_id", str(uuid.uuid4())[:16]),
            flow_id=data.get("flow_id", ""),
            steps_executed=data.get("steps_executed", []),
            step_results=data.get("step_results", {}),
            completed=data.get("completed", False),
            success=data.get("success", True),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
            started_at=data.get("started_at", time.time()),
        )

    def clone(self) -> "FlowExecution":
        return FlowExecution.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FlowExecution):
            return NotImplemented
        return self.execution_id == other.execution_id

    def __hash__(self) -> int:
        return hash(self.execution_id)

    def __str__(self) -> str:
        return f"FlowExecution(steps={len(self.steps_executed)}, success={self.success})"


@dataclass
class FlowConfig:
    """Flow engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_steps: int = 1000
    max_execution_time_seconds: float = 300.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_steps": self.max_steps,
            "max_execution_time_seconds": self.max_execution_time_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlowConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_steps=data.get("max_steps", 1000),
            max_execution_time_seconds=data.get("max_execution_time_seconds", 300.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FlowConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"FlowConfig({self.name}, max_steps={self.max_steps})"


__all__ = [
    "FlowStep",
    "FlowDefinition",
    "FlowExecution",
    "FlowConfig",
]