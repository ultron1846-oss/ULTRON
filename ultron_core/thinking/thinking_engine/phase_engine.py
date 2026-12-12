"""
Phase engine for the thinking engine.

Provides phase definitions, phase execution, phase transitions, phase
results, and phase configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class PhaseDefinition:
    """A single phase definition."""

    phase_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    handler: Optional[Callable] = None
    enabled: bool = True
    required: bool = True
    order: int = 0
    timeout_seconds: Optional[float] = None
    depends_on: list[str] = field(default_factory=list)

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute this phase with the given context."""
        if not self.enabled:
            return {"phase_id": self.phase_id, "skipped": True}
        if self.handler is not None:
            result = self.handler(context)
            return {"phase_id": self.phase_id, "result": result}
        return {"phase_id": self.phase_id, "result": None}

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_id": self.phase_id,
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "required": self.required,
            "order": self.order,
            "timeout_seconds": self.timeout_seconds,
            "depends_on": self.depends_on,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhaseDefinition":
        return cls(
            phase_id=data.get("phase_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            enabled=data.get("enabled", True),
            required=data.get("required", True),
            order=data.get("order", 0),
            timeout_seconds=data.get("timeout_seconds"),
            depends_on=data.get("depends_on", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PhaseDefinition):
            return NotImplemented
        return self.phase_id == other.phase_id

    def __hash__(self) -> int:
        return hash(self.phase_id)

    def __str__(self) -> str:
        return f"PhaseDefinition({self.name}, order={self.order})"


@dataclass
class PhaseExecution:
    """A single phase execution record."""

    phase_id: str
    phase_name: str = ""
    executed: bool = False
    success: bool = True
    output: Any = None
    duration_ms: float = 0.0
    error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_id": self.phase_id,
            "phase_name": self.phase_name,
            "executed": self.executed,
            "success": self.success,
            "output": str(self.output) if self.output is not None else None,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhaseExecution":
        return cls(
            phase_id=data["phase_id"],
            phase_name=data.get("phase_name", ""),
            executed=data.get("executed", False),
            success=data.get("success", True),
            output=data.get("output"),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
            timestamp=data.get("timestamp", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PhaseExecution):
            return NotImplemented
        return self.phase_id == other.phase_id

    def __hash__(self) -> int:
        return hash(self.phase_id)

    def __str__(self) -> str:
        return f"PhaseExecution({self.phase_name}, success={self.success})"


@dataclass
class PhaseConfig:
    """Phase configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    phase_order: list[str] = field(default_factory=list)
    phase_definitions: dict[str, PhaseDefinition] = field(default_factory=dict)
    stop_on_failure: bool = True

    def add_phase(self, phase: PhaseDefinition) -> None:
        """Add a phase definition."""
        self.phase_definitions[phase.phase_id] = phase
        if phase.phase_id not in self.phase_order:
            self.phase_order.append(phase.phase_id)

    def remove_phase(self, phase_id: str) -> bool:
        """Remove a phase by ID. Returns True if removed."""
        if phase_id in self.phase_definitions:
            del self.phase_definitions[phase_id]
            self.phase_order = [pid for pid in self.phase_order if pid != phase_id]
            return True
        return False

    def get_phase(self, phase_id: str) -> Optional[PhaseDefinition]:
        """Get a phase definition by ID."""
        return self.phase_definitions.get(phase_id)

    def phase_count(self) -> int:
        """Return the number of phases."""
        return len(self.phase_definitions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "phase_order": self.phase_order,
            "phase_definitions": {
                pid: pd.to_dict() for pid, pd in self.phase_definitions.items()
            },
            "stop_on_failure": self.stop_on_failure,
            "phase_count": self.phase_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhaseConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            phase_order=data.get("phase_order", []),
            phase_definitions={
                pid: PhaseDefinition.from_dict(pd)
                for pid, pd in data.get("phase_definitions", {}).items()
            },
            stop_on_failure=data.get("stop_on_failure", True),
        )

    def clone(self) -> "PhaseConfig":
        return PhaseConfig.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PhaseConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"PhaseConfig({self.name}, phases={self.phase_count()})"


__all__ = [
    "PhaseDefinition",
    "PhaseExecution",
    "PhaseConfig",
]