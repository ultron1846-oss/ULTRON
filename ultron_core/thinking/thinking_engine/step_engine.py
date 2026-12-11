"""
Step engine for the thinking engine.

Provides step definitions, step execution, step chains, step results,
and step configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class StepDefinition:
    """A single step definition."""

    step_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    handler: Optional[Callable] = None
    enabled: bool = True
    order: int = 0
    timeout_seconds: Optional[float] = None
    depends_on: list[str] = field(default_factory=list)

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute this step with the given context."""
        if not self.enabled:
            return {"step_id": self.step_id, "skipped": True}
        if self.handler is not None:
            result = self.handler(context)
            return {"step_id": self.step_id, "result": result}
        return {"step_id": self.step_id, "result": None}

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "order": self.order,
            "timeout_seconds": self.timeout_seconds,
            "depends_on": self.depends_on,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepDefinition":
        return cls(
            step_id=data.get("step_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            enabled=data.get("enabled", True),
            order=data.get("order", 0),
            timeout_seconds=data.get("timeout_seconds"),
            depends_on=data.get("depends_on", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StepDefinition):
            return NotImplemented
        return self.step_id == other.step_id

    def __hash__(self) -> int:
        return hash(self.step_id)

    def __str__(self) -> str:
        return f"StepDefinition({self.name}, order={self.order})"


@dataclass
class StepExecution:
    """A single step execution record."""

    step_id: str
    step_name: str = ""
    executed: bool = False
    success: bool = True
    output: Any = None
    duration_ms: float = 0.0
    error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "step_name": self.step_name,
            "executed": self.executed,
            "success": self.success,
            "output": str(self.output) if self.output is not None else None,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepExecution":
        return cls(
            step_id=data["step_id"],
            step_name=data.get("step_name", ""),
            executed=data.get("executed", False),
            success=data.get("success", True),
            output=data.get("output"),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
            timestamp=data.get("timestamp", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StepExecution):
            return NotImplemented
        return self.step_id == other.step_id

    def __hash__(self) -> int:
        return hash(self.step_id)

    def __str__(self) -> str:
        return f"StepExecution({self.step_name}, success={self.success})"


@dataclass
class StepChain:
    """A chain of steps."""

    chain_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    steps: list[StepDefinition] = field(default_factory=list)
    stop_on_failure: bool = True

    def add_step(self, step: StepDefinition) -> None:
        """Add a step to the chain."""
        self.steps.append(step)

    def remove_step(self, step_id: str) -> bool:
        """Remove a step by ID. Returns True if removed."""
        for i, step in enumerate(self.steps):
            if step.step_id == step_id:
                del self.steps[i]
                return True
        return False

    def execute(self, context: dict[str, Any]) -> list[dict[str, Any]]:
        """Execute all steps in the chain."""
        results: list[dict[str, Any]] = []
        ordered = sorted(self.steps, key=lambda s: s.order)
        for step in ordered:
            result = step.execute(context)
            results.append(result)
            if not result.get("success", True) and self.stop_on_failure:
                break
        return results

    def step_count(self) -> int:
        """Return the number of steps."""
        return len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "name": self.name,
            "steps": [s.to_dict() for s in self.steps],
            "stop_on_failure": self.stop_on_failure,
            "step_count": self.step_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepChain":
        return cls(
            chain_id=data.get("chain_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            steps=[StepDefinition.from_dict(s) for s in data.get("steps", [])],
            stop_on_failure=data.get("stop_on_failure", True),
        )

    def clone(self) -> "StepChain":
        return StepChain.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StepChain):
            return NotImplemented
        return self.chain_id == other.chain_id

    def __hash__(self) -> int:
        return hash(self.chain_id)

    def __str__(self) -> str:
        return f"StepChain({self.name}, steps={self.step_count()})"


@dataclass
class StepConfig:
    """Step engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_steps: int = 1000
    enable_tracing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_steps": self.max_steps,
            "enable_tracing": self.enable_tracing,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_steps=data.get("max_steps", 1000),
            enable_tracing=data.get("enable_tracing", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StepConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"StepConfig({self.name}, max_steps={self.max_steps})"


__all__ = [
    "StepDefinition",
    "StepExecution",
    "StepChain",
    "StepConfig",
]