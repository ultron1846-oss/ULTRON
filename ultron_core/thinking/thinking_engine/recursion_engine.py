"""
Recursion engine for the thinking engine.

Provides recursion definitions, recursion control, recursion results,
and recursion configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class RecursionDefinition:
    """A single recursion definition."""

    recursion_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    handler: Optional[Callable] = None
    base_case_handler: Optional[Callable] = None
    recursive_case_handler: Optional[Callable] = None
    enabled: bool = True
    max_depth: int = 100
    timeout_seconds: Optional[float] = None

    def execute(self, context: dict[str, Any], depth: int = 0) -> dict[str, Any]:
        """Execute this recursion with the given context and depth."""
        if not self.enabled:
            return {"recursion_id": self.recursion_id, "skipped": True}
        if depth >= self.max_depth:
            return {
                "recursion_id": self.recursion_id,
                "depth": depth,
                "max_depth_reached": True,
            }
        if self.base_case_handler is not None and self.base_case_handler(context):
            if self.handler is not None:
                result = self.handler(context)
            else:
                result = context
            return {
                "recursion_id": self.recursion_id,
                "depth": depth,
                "base_case": True,
                "result": result,
            }
        if self.recursive_case_handler is not None:
            result = self.recursive_case_handler(context)
            return self.execute(result, depth + 1)
        return {
            "recursion_id": self.recursion_id,
            "depth": depth,
            "result": None,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "recursion_id": self.recursion_id,
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "max_depth": self.max_depth,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecursionDefinition":
        return cls(
            recursion_id=data.get("recursion_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            enabled=data.get("enabled", True),
            max_depth=data.get("max_depth", 100),
            timeout_seconds=data.get("timeout_seconds"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RecursionDefinition):
            return NotImplemented
        return self.recursion_id == other.recursion_id

    def __hash__(self) -> int:
        return hash(self.recursion_id)

    def __str__(self) -> str:
        return f"RecursionDefinition({self.name}, max_depth={self.max_depth})"


@dataclass
class RecursionControl:
    """Control state for recursion execution."""

    control_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    current_depth: int = 0
    max_depth: int = 100
    stack: list[dict[str, Any]] = field(default_factory=list)
    overflow: bool = False

    def push(self, frame: dict[str, Any]) -> None:
        """Push a frame onto the recursion stack."""
        if self.current_depth >= self.max_depth:
            self.overflow = True
            return
        self.stack.append(frame)
        self.current_depth += 1

    def pop(self) -> Optional[dict[str, Any]]:
        """Pop a frame from the recursion stack."""
        if self.stack:
            self.current_depth -= 1
            return self.stack.pop()
        return None

    def peek(self) -> Optional[dict[str, Any]]:
        """Peek at the top of the recursion stack."""
        if self.stack:
            return self.stack[-1]
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_id": self.control_id,
            "current_depth": self.current_depth,
            "max_depth": self.max_depth,
            "stack": self.stack,
            "overflow": self.overflow,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecursionControl":
        return cls(
            control_id=data.get("control_id", str(uuid.uuid4())[:16]),
            current_depth=data.get("current_depth", 0),
            max_depth=data.get("max_depth", 100),
            stack=data.get("stack", []),
            overflow=data.get("overflow", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RecursionControl):
            return NotImplemented
        return self.control_id == other.control_id

    def __hash__(self) -> int:
        return hash(self.control_id)

    def __str__(self) -> str:
        return f"RecursionControl(depth={self.current_depth}, overflow={self.overflow})"


@dataclass
class RecursionResult:
    """Result of a recursion execution."""

    recursion_id: str
    depth_reached: int = 0
    base_case_reached: bool = False
    max_depth_reached: bool = False
    output: Any = None
    duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "recursion_id": self.recursion_id,
            "depth_reached": self.depth_reached,
            "base_case_reached": self.base_case_reached,
            "max_depth_reached": self.max_depth_reached,
            "output": str(self.output) if self.output is not None else None,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecursionResult":
        return cls(
            recursion_id=data["recursion_id"],
            depth_reached=data.get("depth_reached", 0),
            base_case_reached=data.get("base_case_reached", False),
            max_depth_reached=data.get("max_depth_reached", False),
            output=data.get("output"),
            duration_ms=data.get("duration_ms", 0.0),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RecursionResult):
            return NotImplemented
        return self.recursion_id == other.recursion_id

    def __hash__(self) -> int:
        return hash(self.recursion_id)

    def __str__(self) -> str:
        return f"RecursionResult(depth={self.depth_reached}, base_case={self.base_case_reached})"


@dataclass
class RecursionConfig:
    """Recursion engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_max_depth: int = 100
    enable_depth_protection: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_max_depth": self.default_max_depth,
            "enable_depth_protection": self.enable_depth_protection,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecursionConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_max_depth=data.get("default_max_depth", 100),
            enable_depth_protection=data.get("enable_depth_protection", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RecursionConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"RecursionConfig({self.name}, max_depth={self.default_max_depth})"


__all__ = [
    "RecursionDefinition",
    "RecursionControl",
    "RecursionResult",
    "RecursionConfig",
]