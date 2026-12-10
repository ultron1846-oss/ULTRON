"""
Diagnostics and profiling engine for the thinking engine.

Provides execution profiling, stage timing, performance monitoring,
and diagnostic reporting with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time


@dataclass
class StageProfile:
    """Profile data for a single pipeline stage."""

    stage_name: str
    call_count: int = 0
    total_duration_ms: float = 0.0
    min_duration_ms: float = 0.0
    max_duration_ms: float = 0.0
    error_count: int = 0

    @property
    def avg_duration_ms(self) -> float:
        if self.call_count == 0:
            return 0.0
        return self.total_duration_ms / self.call_count

    @property
    def error_rate(self) -> float:
        if self.call_count == 0:
            return 0.0
        return self.error_count / self.call_count

    def record_call(self, duration_ms: float, success: bool = True) -> None:
        """Record a stage call."""
        self.call_count += 1
        self.total_duration_ms += duration_ms
        if self.call_count == 1:
            self.min_duration_ms = duration_ms
            self.max_duration_ms = duration_ms
        else:
            self.min_duration_ms = min(self.min_duration_ms, duration_ms)
            self.max_duration_ms = max(self.max_duration_ms, duration_ms)
        if not success:
            self.error_count += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "call_count": self.call_count,
            "total_duration_ms": self.total_duration_ms,
            "min_duration_ms": self.min_duration_ms,
            "max_duration_ms": self.max_duration_ms,
            "avg_duration_ms": self.avg_duration_ms,
            "error_count": self.error_count,
            "error_rate": self.error_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageProfile":
        return cls(
            stage_name=data["stage_name"],
            call_count=data.get("call_count", 0),
            total_duration_ms=data.get("total_duration_ms", 0.0),
            min_duration_ms=data.get("min_duration_ms", 0.0),
            max_duration_ms=data.get("max_duration_ms", 0.0),
            error_count=data.get("error_count", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StageProfile):
            return NotImplemented
        return self.stage_name == other.stage_name

    def __hash__(self) -> int:
        return hash(self.stage_name)

    def __str__(self) -> str:
        return f"StageProfile({self.stage_name}, avg={self.avg_duration_ms:.1f}ms)"


@dataclass
class ExecutionProfile:
    """Profile data for a complete execution."""

    execution_id: str = ""
    start_time: str = ""
    end_time: Optional[str] = None
    total_duration_ms: float = 0.0
    stage_profiles: dict[str, StageProfile] = field(default_factory=dict)
    success: bool = True
    error_message: Optional[str] = None

    def record_stage(self, stage_name: str, duration_ms: float, success: bool = True) -> None:
        """Record a stage execution."""
        if stage_name not in self.stage_profiles:
            self.stage_profiles[stage_name] = StageProfile(stage_name=stage_name)
        self.stage_profiles[stage_name].record_call(duration_ms, success)

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_duration_ms": self.total_duration_ms,
            "stage_profiles": {
                name: p.to_dict() for name, p in self.stage_profiles.items()
            },
            "success": self.success,
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExecutionProfile":
        return cls(
            execution_id=data.get("execution_id", ""),
            start_time=data.get("start_time", ""),
            end_time=data.get("end_time"),
            total_duration_ms=data.get("total_duration_ms", 0.0),
            stage_profiles={
                name: StageProfile.from_dict(p)
                for name, p in data.get("stage_profiles", {}).items()
            },
            success=data.get("success", True),
            error_message=data.get("error_message"),
        )

    def clone(self) -> "ExecutionProfile":
        return ExecutionProfile.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExecutionProfile):
            return NotImplemented
        return self.execution_id == other.execution_id

    def __hash__(self) -> int:
        return hash(self.execution_id)

    def __str__(self) -> str:
        return f"ExecutionProfile(id={self.execution_id[:8]}, success={self.success})"


@dataclass
class DiagnosticReport:
    """A diagnostic report for the thinking engine."""

    report_id: str = ""
    generated_at: str = ""
    engine_stats: dict[str, Any] = field(default_factory=dict)
    stage_profiles: dict[str, StageProfile] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "generated_at": self.generated_at,
            "engine_stats": self.engine_stats,
            "stage_profiles": {
                name: p.to_dict() for name, p in self.stage_profiles.items()
            },
            "warnings": self.warnings,
            "errors": self.errors,
            "recommendations": self.recommendations,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiagnosticReport":
        return cls(
            report_id=data.get("report_id", ""),
            generated_at=data.get("generated_at", ""),
            engine_stats=data.get("engine_stats", {}),
            stage_profiles={
                name: StageProfile.from_dict(p)
                for name, p in data.get("stage_profiles", {}).items()
            },
            warnings=data.get("warnings", []),
            errors=data.get("errors", []),
            recommendations=data.get("recommendations", []),
        )

    def clone(self) -> "DiagnosticReport":
        return DiagnosticReport.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DiagnosticReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"DiagnosticReport(warnings={len(self.warnings)}, errors={len(self.errors)})"


__all__ = [
    "StageProfile",
    "ExecutionProfile",
    "DiagnosticReport",
]