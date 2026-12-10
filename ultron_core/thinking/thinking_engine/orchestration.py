"""
Pipeline orchestration engine for the thinking engine.

Provides pipeline stage orchestration, conditional execution, retry logic,
stage dependencies, and pipeline execution control with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class PipelineStageConfig:
    """Configuration for a pipeline stage."""

    stage_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    handler: Optional[Callable] = None
    required: bool = True
    timeout_seconds: Optional[float] = None
    retry_count: int = 0
    condition: Optional[Callable] = None
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "name": self.name,
            "required": self.required,
            "timeout_seconds": self.timeout_seconds,
            "retry_count": self.retry_count,
            "depends_on": self.depends_on,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineStageConfig":
        return cls(
            stage_id=data.get("stage_id", str(uuid.uuid4())[:8]),
            name=data.get("name", ""),
            required=data.get("required", True),
            timeout_seconds=data.get("timeout_seconds"),
            retry_count=data.get("retry_count", 0),
            depends_on=data.get("depends_on", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PipelineStageConfig):
            return NotImplemented
        return self.stage_id == other.stage_id

    def __hash__(self) -> int:
        return hash(self.stage_id)

    def __str__(self) -> str:
        return f"PipelineStageConfig({self.name}, required={self.required})"


@dataclass
class PipelineExecution:
    """A single pipeline execution record."""

    execution_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    stage_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    execution_order: list[str] = field(default_factory=list)
    total_duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    completed_at: Optional[str] = None

    def add_stage_result(self, stage_name: str, result: dict[str, Any]) -> None:
        """Add a stage result."""
        self.stage_results[stage_name] = result
        self.execution_order.append(stage_name)

    def get_stage_result(self, stage_name: str) -> Optional[dict[str, Any]]:
        """Get a stage result by name."""
        return self.stage_results.get(stage_name)

    def get_failed_stages(self) -> list[str]:
        """Get list of failed stage names."""
        return [
            name
            for name, result in self.stage_results.items()
            if isinstance(result, dict) and result.get("error")
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "stage_results": self.stage_results,
            "execution_order": self.execution_order,
            "total_duration_ms": self.total_duration_ms,
            "success": self.success,
            "error": self.error,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineExecution":
        return cls(
            execution_id=data.get("execution_id", str(uuid.uuid4())[:8]),
            stage_results=data.get("stage_results", {}),
            execution_order=data.get("execution_order", []),
            total_duration_ms=data.get("total_duration_ms", 0.0),
            success=data.get("success", True),
            error=data.get("error"),
            started_at=data.get(
                "started_at",
                datetime.now(timezone.utc).isoformat(),
            ),
            completed_at=data.get("completed_at"),
        )

    def clone(self) -> "PipelineExecution":
        return PipelineExecution.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PipelineExecution):
            return NotImplemented
        return self.execution_id == other.execution_id

    def __hash__(self) -> int:
        return hash(self.execution_id)

    def __str__(self) -> str:
        return f"PipelineExecution(stages={len(self.stage_results)}, success={self.success})"


from datetime import datetime, timezone  # noqa: E402


@dataclass
class PipelineOrchestrationResult:
    """Result of pipeline orchestration."""

    execution: PipelineExecution
    stages_executed: int = 0
    stages_failed: int = 0
    stages_skipped: int = 0
    overall_success: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution": self.execution.to_dict(),
            "stages_executed": self.stages_executed,
            "stages_failed": self.stages_failed,
            "stages_skipped": self.stages_skipped,
            "overall_success": self.overall_success,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineOrchestrationResult":
        return cls(
            execution=PipelineExecution.from_dict(data["execution"]),
            stages_executed=data.get("stages_executed", 0),
            stages_failed=data.get("stages_failed", 0),
            stages_skipped=data.get("stages_skipped", 0),
            overall_success=data.get("overall_success", True),
        )

    def clone(self) -> "PipelineOrchestrationResult":
        return PipelineOrchestrationResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PipelineOrchestrationResult):
            return NotImplemented
        return self.overall_success == other.overall_success

    def __hash__(self) -> int:
        return hash(self.overall_success)

    def __str__(self) -> str:
        return f"PipelineOrchestrationResult(executed={self.stages_executed}, failed={self.stages_failed})"


class PipelineOrchestrator:
    """Orchestrates pipeline stage execution."""

    def __init__(self) -> None:
        self.stages: dict[str, PipelineStageConfig] = {}
        self.execution_history: list[PipelineExecution] = []

    def register_stage(self, config: PipelineStageConfig) -> None:
        """Register a pipeline stage."""
        self.stages[config.stage_id] = config

    def get_stage(self, stage_id: str) -> Optional[PipelineStageConfig]:
        """Get a stage configuration by ID."""
        return self.stages.get(stage_id)

    def list_stages(self) -> list[str]:
        """List all registered stage IDs."""
        return sorted(self.stages.keys())

    def remove_stage(self, stage_id: str) -> bool:
        """Remove a stage. Returns True if removed."""
        if stage_id in self.stages:
            del self.stages[stage_id]
            return True
        return False

    def execute(
        self,
        context: dict[str, Any],
        stage_order: Optional[list[str]] = None,
    ) -> PipelineOrchestrationResult:
        """Execute all applicable stages."""
        execution = PipelineExecution()
        order = stage_order or self.list_stages()
        stages_executed = 0
        stages_failed = 0
        stages_skipped = 0

        for stage_id in order:
            config = self.stages.get(stage_id)
            if config is None:
                continue

            # Check condition
            if config.condition is not None:
                try:
                    if not config.condition(context):
                        stages_skipped += 1
                        continue
                except Exception:
                    stages_skipped += 1
                    continue

            # Execute with retries
            result: dict[str, Any] = {}
            last_error: Optional[str] = None
            for attempt in range(config.retry_count + 1):
                try:
                    if config.handler is not None:
                        result = config.handler(context)
                    break
                except Exception as exc:
                    last_error = str(exc)
                    if attempt == config.retry_count:
                        stages_failed += 1
                        if config.required:
                            result = {"error": last_error, "stage": stage_id}
                            execution.add_stage_result(stage_id, result)
                            execution.success = False
                            execution.error = last_error
                            break

            if "error" not in result:
                stages_executed += 1
                if last_error:
                    result["error"] = last_error
            execution.add_stage_result(stage_id, result)

        execution.total_duration_ms = 0.0  # placeholder
        execution.completed_at = datetime.now(timezone.utc).isoformat()

        orchestration_result = PipelineOrchestrationResult(
            execution=execution,
            stages_executed=stages_executed,
            stages_failed=stages_failed,
            stages_skipped=stages_skipped,
            overall_success=execution.success,
        )
        self.execution_history.append(execution)
        return orchestration_result

    def get_execution_history(self) -> list[PipelineExecution]:
        """Get the execution history."""
        return list(self.execution_history)

    def clear_history(self) -> None:
        """Clear the execution history."""
        self.execution_history.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "stages": {
                sid: cfg.to_dict() for sid, cfg in self.stages.items()
            },
            "execution_count": len(self.execution_history),
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PipelineOrchestrator):
            return NotImplemented
        return self.stages == other.stages

    def __hash__(self) -> int:
        return hash(tuple(sorted(self.stages.keys())))

    def __str__(self) -> str:
        return f"PipelineOrchestrator(stages={len(self.stages)})"


__all__ = [
    "PipelineStageConfig",
    "PipelineExecution",
    "PipelineOrchestrationResult",
    "PipelineOrchestrator",
]