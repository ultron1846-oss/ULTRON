"""
Protocol phase system for the thinking engine.

Provides protocol phase definitions, phase execution, phase transitions,
and phase result tracking with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import uuid


@dataclass
class ProtocolPhase:
    """A single protocol phase."""

    phase_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    description: Optional[str] = None
    order: int = 0
    enabled: bool = True
    required: bool = True
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_id": self.phase_id,
            "name": self.name,
            "description": self.description,
            "order": self.order,
            "enabled": self.enabled,
            "required": self.required,
            "config": self.config,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProtocolPhase":
        return cls(
            phase_id=data.get("phase_id", str(uuid.uuid4())[:8]),
            name=data.get("name", ""),
            description=data.get("description"),
            order=data.get("order", 0),
            enabled=data.get("enabled", True),
            required=data.get("required", True),
            config=data.get("config", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProtocolPhase):
            return NotImplemented
        return self.phase_id == other.phase_id

    def __hash__(self) -> int:
        return hash(self.phase_id)

    def __str__(self) -> str:
        return f"ProtocolPhase({self.name}, order={self.order})"


@dataclass
class ProtocolResult:
    """Result of a protocol phase execution."""

    phase_id: str
    phase_name: str
    executed: bool = False
    success: bool = False
    output: Optional[str] = None
    duration_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_id": self.phase_id,
            "phase_name": self.phase_name,
            "executed": self.executed,
            "success": self.success,
            "output": self.output,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProtocolResult":
        return cls(
            phase_id=data["phase_id"],
            phase_name=data["phase_name"],
            executed=data.get("executed", False),
            success=data.get("success", False),
            output=data.get("output"),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProtocolResult):
            return NotImplemented
        return self.phase_id == other.phase_id

    def __hash__(self) -> int:
        return hash(self.phase_id)

    def __str__(self) -> str:
        return f"ProtocolResult({self.phase_name}, success={self.success})"


@dataclass
class ProtocolConfig:
    """Configuration for protocol phases."""

    phase_names: tuple[str, ...] = ("decomposition", "hypotheses", "red_team", "synthesis")
    separator: str = "\n---\n"
    prefix_template: str = '<phase name="{name}">{content}</phase>'
    skip_phases: list[str] = field(default_factory=list)
    repeat_phases: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_names": list(self.phase_names),
            "separator": self.separator,
            "prefix_template": self.prefix_template,
            "skip_phases": self.skip_phases,
            "repeat_phases": self.repeat_phases,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProtocolConfig":
        return cls(
            phase_names=tuple(data.get("phase_names", ("decomposition", "hypotheses", "red_team", "synthesis"))),
            separator=data.get("separator", "\n---\n"),
            prefix_template=data.get("prefix_template", '<phase name="{name}">{content}</phase>'),
            skip_phases=data.get("skip_phases", []),
            repeat_phases=data.get("repeat_phases", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProtocolConfig):
            return NotImplemented
        return self.phase_names == other.phase_names

    def __hash__(self) -> int:
        return hash(self.phase_names)

    def __str__(self) -> str:
        return f"ProtocolConfig(phases={len(self.phase_names)})"


__all__ = [
    "ProtocolPhase",
    "ProtocolResult",
    "ProtocolConfig",
]