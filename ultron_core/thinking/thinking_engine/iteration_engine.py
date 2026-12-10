"""
Iteration engine for the thinking engine.

Provides iteration definitions, iteration results, iteration control,
and iteration configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class IterationDefinition:
    """A single iteration definition."""

    iteration_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    handler: Optional[Callable] = None
    enabled: bool = True
    max_iterations: int = 10
    convergence_threshold: float = 0.01
    timeout_seconds: Optional[float] = None

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute this iteration with the given context."""
        if not self.enabled:
            return {"iteration_id": self.iteration_id, "skipped": True}
        if self.handler is not None:
            result = self.handler(context)
            return {"iteration_id": self.iteration_id, "result": result}
        return {"iteration_id": self.iteration_id, "result": None}

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration_id": self.iteration_id,
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "max_iterations": self.max_iterations,
            "convergence_threshold": self.convergence_threshold,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IterationDefinition":
        return cls(
            iteration_id=data.get("iteration_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            enabled=data.get("enabled", True),
            max_iterations=data.get("max_iterations", 10),
            convergence_threshold=data.get("convergence_threshold", 0.01),
            timeout_seconds=data.get("timeout_seconds"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IterationDefinition):
            return NotImplemented
        return self.iteration_id == other.iteration_id

    def __hash__(self) -> int:
        return hash(self.iteration_id)

    def __str__(self) -> str:
        return f"IterationDefinition({self.name}, max={self.max_iterations})"


@dataclass
class IterationResult:
    """Result of a single iteration."""

    iteration_id: str
    iteration_number: int = 0
    executed: bool = False
    success: bool = True
    output: Any = None
    converged: bool = False
    duration_ms: float = 0.0
    error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration_id": self.iteration_id,
            "iteration_number": self.iteration_number,
            "executed": self.executed,
            "success": self.success,
            "output": str(self.output) if self.output is not None else None,
            "converged": self.converged,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IterationResult":
        return cls(
            iteration_id=data["iteration_id"],
            iteration_number=data.get("iteration_number", 0),
            executed=data.get("executed", False),
            success=data.get("success", True),
            output=data.get("output"),
            converged=data.get("converged", False),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
            timestamp=data.get("timestamp", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IterationResult):
            return NotImplemented
        return self.iteration_id == other.iteration_id

    def __hash__(self) -> int:
        return hash(self.iteration_id)

    def __str__(self) -> str:
        return f"IterationResult(num={self.iteration_number}, converged={self.converged})"


@dataclass
class IterationControl:
    """Control state for iteration loops."""

    control_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    current_iteration: int = 0
    max_iterations: int = 10
    converged: bool = False
    should_stop: bool = False
    convergence_history: list[float] = field(default_factory=list)

    def increment(self) -> None:
        """Increment the iteration counter."""
        self.current_iteration += 1

    def record_convergence(self, value: float) -> None:
        """Record a convergence value."""
        self.convergence_history.append(value)
        if len(self.convergence_history) >= 2:
            if abs(self.convergence_history[-1] - self.convergence_history[-2]) < 0.001:
                self.converged = True

    def should_continue(self) -> bool:
        """Check if iteration should continue."""
        if self.should_stop or self.converged:
            return False
        if self.current_iteration >= self.max_iterations:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_id": self.control_id,
            "current_iteration": self.current_iteration,
            "max_iterations": self.max_iterations,
            "converged": self.converged,
            "should_stop": self.should_stop,
            "convergence_history": self.convergence_history,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IterationControl":
        return cls(
            control_id=data.get("control_id", str(uuid.uuid4())[:16]),
            current_iteration=data.get("current_iteration", 0),
            max_iterations=data.get("max_iterations", 10),
            converged=data.get("converged", False),
            should_stop=data.get("should_stop", False),
            convergence_history=data.get("convergence_history", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IterationControl):
            return NotImplemented
        return self.control_id == other.control_id

    def __hash__(self) -> int:
        return hash(self.control_id)

    def __str__(self) -> str:
        return f"IterationControl(iter={self.current_iteration}, converged={self.converged})"


@dataclass
class IterationConfig:
    """Iteration engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_max_iterations: int = 10
    default_convergence_threshold: float = 0.01

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_max_iterations": self.default_max_iterations,
            "default_convergence_threshold": self.default_convergence_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IterationConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_max_iterations=data.get("default_max_iterations", 10),
            default_convergence_threshold=data.get("default_convergence_threshold", 0.01),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IterationConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"IterationConfig({self.name}, max={self.default_max_iterations})"


__all__ = [
    "IterationDefinition",
    "IterationResult",
    "IterationControl",
    "IterationConfig",
]