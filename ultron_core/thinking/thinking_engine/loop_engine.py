"""
Loop engine for the thinking engine.

Provides loop definitions, loop control, loop results, and loop
configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class LoopDefinition:
    """A single loop definition."""

    loop_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    handler: Optional[Callable] = None
    enabled: bool = True
    max_iterations: int = 100
    break_condition: Optional[Callable] = None
    timeout_seconds: Optional[float] = None

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute this loop with the given context."""
        if not self.enabled:
            return {"loop_id": self.loop_id, "skipped": True}
        if self.handler is not None:
            result = self.handler(context)
            return {"loop_id": self.loop_id, "result": result}
        return {"loop_id": self.loop_id, "result": None}

    def should_break(self, context: dict[str, Any]) -> bool:
        """Check if the loop should break."""
        if self.break_condition is not None:
            return self.break_condition(context)
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_id": self.loop_id,
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "max_iterations": self.max_iterations,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopDefinition":
        return cls(
            loop_id=data.get("loop_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            enabled=data.get("enabled", True),
            max_iterations=data.get("max_iterations", 100),
            timeout_seconds=data.get("timeout_seconds"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LoopDefinition):
            return NotImplemented
        return self.loop_id == other.loop_id

    def __hash__(self) -> int:
        return hash(self.loop_id)

    def __str__(self) -> str:
        return f"LoopDefinition({self.name}, max={self.max_iterations})"


@dataclass
class LoopControl:
    """Control state for loop execution."""

    control_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    current_iteration: int = 0
    max_iterations: int = 100
    broken: bool = False
    completed: bool = False

    def increment(self) -> None:
        """Increment the iteration counter."""
        self.current_iteration += 1

    def break_loop(self) -> None:
        """Mark the loop as broken."""
        self.broken = True

    def complete(self) -> None:
        """Mark the loop as completed."""
        self.completed = True

    def should_continue(self) -> bool:
        """Check if the loop should continue."""
        if self.broken or self.completed:
            return False
        if self.current_iteration >= self.max_iterations:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_id": self.control_id,
            "current_iteration": self.current_iteration,
            "max_iterations": self.max_iterations,
            "broken": self.broken,
            "completed": self.completed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopControl":
        return cls(
            control_id=data.get("control_id", str(uuid.uuid4())[:16]),
            current_iteration=data.get("current_iteration", 0),
            max_iterations=data.get("max_iterations", 100),
            broken=data.get("broken", False),
            completed=data.get("completed", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LoopControl):
            return NotImplemented
        return self.control_id == other.control_id

    def __hash__(self) -> int:
        return hash(self.control_id)

    def __str__(self) -> str:
        return f"LoopControl(iter={self.current_iteration}, broken={self.broken})"


@dataclass
class LoopResult:
    """Result of a loop execution."""

    loop_id: str
    iterations_completed: int = 0
    broke_early: bool = False
    output: Any = None
    duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_id": self.loop_id,
            "iterations_completed": self.iterations_completed,
            "broke_early": self.broke_early,
            "output": str(self.output) if self.output is not None else None,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopResult":
        return cls(
            loop_id=data["loop_id"],
            iterations_completed=data.get("iterations_completed", 0),
            broke_early=data.get("broke_early", False),
            output=data.get("output"),
            duration_ms=data.get("duration_ms", 0.0),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LoopResult):
            return NotImplemented
        return self.loop_id == other.loop_id

    def __hash__(self) -> int:
        return hash(self.loop_id)

    def __str__(self) -> str:
        return f"LoopResult(iterations={self.iterations_completed}, broke_early={self.broke_early})"


@dataclass
class LoopConfig:
    """Loop engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_max_iterations: int = 100
    enable_infinite_loop_protection: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_max_iterations": self.default_max_iterations,
            "enable_infinite_loop_protection": self.enable_infinite_loop_protection,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_max_iterations=data.get("default_max_iterations", 100),
            enable_infinite_loop_protection=data.get("enable_infinite_loop_protection", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LoopConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"LoopConfig({self.name}, max={self.default_max_iterations})"


__all__ = [
    "LoopDefinition",
    "LoopControl",
    "LoopResult",
    "LoopConfig",
]