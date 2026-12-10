"""
Round engine for the thinking engine.

Provides round definitions, round execution, round results, and round
configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class RoundDefinition:
    """A single round definition."""

    round_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    handler: Optional[Callable] = None
    enabled: bool = True
    order: int = 0
    max_iterations: int = 1
    timeout_seconds: Optional[float] = None

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute this round with the given context."""
        if not self.enabled:
            return {"round_id": self.round_id, "skipped": True}
        if self.handler is not None:
            result = self.handler(context)
            return {"round_id": self.round_id, "result": result}
        return {"round_id": self.round_id, "result": None}

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "order": self.order,
            "max_iterations": self.max_iterations,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoundDefinition":
        return cls(
            round_id=data.get("round_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            enabled=data.get("enabled", True),
            order=data.get("order", 0),
            max_iterations=data.get("max_iterations", 1),
            timeout_seconds=data.get("timeout_seconds"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RoundDefinition):
            return NotImplemented
        return self.round_id == other.round_id

    def __hash__(self) -> int:
        return hash(self.round_id)

    def __str__(self) -> str:
        return f"RoundDefinition({self.name}, order={self.order})"


@dataclass
class RoundExecution:
    """A single round execution record."""

    round_id: str
    round_name: str = ""
    executed: bool = False
    success: bool = True
    output: Any = None
    iterations: int = 0
    duration_ms: float = 0.0
    error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "round_name": self.round_name,
            "executed": self.executed,
            "success": self.success,
            "output": str(self.output) if self.output is not None else None,
            "iterations": self.iterations,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoundExecution":
        return cls(
            round_id=data["round_id"],
            round_name=data.get("round_name", ""),
            executed=data.get("executed", False),
            success=data.get("success", True),
            output=data.get("output"),
            iterations=data.get("iterations", 0),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
            timestamp=data.get("timestamp", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RoundExecution):
            return NotImplemented
        return self.round_id == other.round_id

    def __hash__(self) -> int:
        return hash(self.round_id)

    def __str__(self) -> str:
        return f"RoundExecution({self.round_name}, iterations={self.iterations})"


@dataclass
class RoundConfig:
    """Round engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_rounds: int = 10
    stop_on_convergence: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_rounds": self.max_rounds,
            "stop_on_convergence": self.stop_on_convergence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoundConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_rounds=data.get("max_rounds", 10),
            stop_on_convergence=data.get("stop_on_convergence", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RoundConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"RoundConfig({self.name}, max_rounds={self.max_rounds})"


__all__ = [
    "RoundDefinition",
    "RoundExecution",
    "RoundConfig",
]