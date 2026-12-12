"""
Pipeline stages engine for the thinking engine.

Provides pipeline stage definitions, stage execution results, stage
dependencies, and pipeline stage configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class StageDefinition:
    """A single pipeline stage definition."""

    stage_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    handler: Optional[Callable] = None
    enabled: bool = True
    required: bool = True
    timeout_seconds: Optional[float] = None
    retry_count: int = 0
    depends_on: list[str] = field(default_factory=list)
    condition: Optional[Callable] = None

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute this stage with the given context."""
        if not self.enabled:
            return {"stage_id": self.stage_id, "skipped": True}
        if self.condition is not None and not self.condition(context):
            return {"stage_id": self.stage_id, "skipped": True}
        if self.handler is not None:
            result = self.handler(context)
            return {"stage_id": self.stage_id, "result": result}
        return {"stage_id": self.stage_id, "result": None}

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "required": self.required,
            "timeout_seconds": self.timeout_seconds,
            "retry_count": self.retry_count,
            "depends_on": self.depends_on,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageDefinition":
        return cls(
            stage_id=data.get("stage_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            enabled=data.get("enabled", True),
            required=data.get("required", True),
            timeout_seconds=data.get("timeout_seconds"),
            retry_count=data.get("retry_count", 0),
            depends_on=data.get("depends_on", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StageDefinition):
            return NotImplemented
        return self.stage_id == other.stage_id

    def __hash__(self) -> int:
        return hash(self.stage_id)

    def __str__(self) -> str:
        return f"StageDefinition({self.name}, required={self.required})"


@dataclass
class StageExecutionResult:
    """Result of executing a single pipeline stage."""

    stage_id: str
    stage_name: str = ""
    executed: bool = False
    success: bool = True
    output: Any = None
    duration_ms: float = 0.0
    error: Optional[str] = None
    retry_count: int = 0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "stage_name": self.stage_name,
            "executed": self.executed,
            "success": self.success,
            "output": str(self.output) if self.output is not None else None,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "retry_count": self.retry_count,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageExecutionResult":
        return cls(
            stage_id=data["stage_id"],
            stage_name=data.get("stage_name", ""),
            executed=data.get("executed", False),
            success=data.get("success", True),
            output=data.get("output"),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
            retry_count=data.get("retry_count", 0),
            timestamp=data.get("timestamp", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StageExecutionResult):
            return NotImplemented
        return self.stage_id == other.stage_id

    def __hash__(self) -> int:
        return hash(self.stage_id)

    def __str__(self) -> str:
        return f"StageExecutionResult({self.stage_name}, success={self.success})"


@dataclass
class PipelineStageConfig:
    """Configuration for pipeline stages."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    stage_order: list[str] = field(default_factory=list)
    stage_definitions: dict[str, StageDefinition] = field(default_factory=dict)
    stop_on_failure: bool = True
    parallel_stages: list[str] = field(default_factory=list)

    def add_stage(self, stage: StageDefinition) -> None:
        """Add a stage definition."""
        self.stage_definitions[stage.stage_id] = stage
        if stage.stage_id not in self.stage_order:
            self.stage_order.append(stage.stage_id)

    def remove_stage(self, stage_id: str) -> bool:
        """Remove a stage by ID. Returns True if removed."""
        if stage_id in self.stage_definitions:
            del self.stage_definitions[stage_id]
            self.stage_order = [sid for sid in self.stage_order if sid != stage_id]
            return True
        return False

    def get_stage(self, stage_id: str) -> Optional[StageDefinition]:
        """Get a stage definition by ID."""
        return self.stage_definitions.get(stage_id)

    def stage_count(self) -> int:
        """Return the number of stages."""
        return len(self.stage_definitions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "stage_order": self.stage_order,
            "stage_definitions": {
                sid: sd.to_dict() for sid, sd in self.stage_definitions.items()
            },
            "stop_on_failure": self.stop_on_failure,
            "parallel_stages": self.parallel_stages,
            "stage_count": self.stage_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineStageConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            stage_order=data.get("stage_order", []),
            stage_definitions={
                sid: StageDefinition.from_dict(sd)
                for sid, sd in data.get("stage_definitions", {}).items()
            },
            stop_on_failure=data.get("stop_on_failure", True),
            parallel_stages=data.get("parallel_stages", []),
        )

    def clone(self) -> "PipelineStageConfig":
        return PipelineStageConfig.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PipelineStageConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"PipelineStageConfig({self.name}, stages={self.stage_count()})"


__all__ = [
    "StageDefinition",
    "StageExecutionResult",
    "PipelineStageConfig",
]