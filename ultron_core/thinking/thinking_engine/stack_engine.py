"""
Stack engine for the thinking engine.

Provides stack definitions, stack frames, stack operations, stack
statistics, and stack configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class StackDefinition:
    """A single stack definition."""

    stack_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_size: int = 10_000
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stack_id": self.stack_id,
            "name": self.name,
            "max_size": self.max_size,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StackDefinition":
        return cls(
            stack_id=data.get("stack_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_size=data.get("max_size", 10_000),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StackDefinition):
            return NotImplemented
        return self.stack_id == other.stack_id

    def __hash__(self) -> int:
        return hash(self.stack_id)

    def __str__(self) -> str:
        return f"StackDefinition({self.name}, max_size={self.max_size})"


@dataclass
class StackFrame:
    """A frame in a stack."""

    frame_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    stack_id: str = ""
    data: Any = None
    pushed_at: str = ""
    popped_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "stack_id": self.stack_id,
            "data": str(self.data) if self.data is not None else None,
            "pushed_at": self.pushed_at,
            "popped_at": self.popped_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StackFrame":
        return cls(
            frame_id=data.get("frame_id", str(uuid.uuid4())[:16]),
            stack_id=data.get("stack_id", ""),
            data=data.get("data"),
            pushed_at=data.get("pushed_at", ""),
            popped_at=data.get("popped_at"),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StackFrame):
            return NotImplemented
        return self.frame_id == other.frame_id

    def __hash__(self) -> int:
        return hash(self.frame_id)

    def __str__(self) -> str:
        return f"StackFrame(id={self.frame_id[:8]}, popped={self.popped_at is not None})"


@dataclass
class StackOperation:
    """A stack operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    stack_id: str = ""
    operation_type: str = "push"  # push, pop, peek, clear
    frame_id: Optional[str] = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "stack_id": self.stack_id,
            "operation_type": self.operation_type,
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StackOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            stack_id=data.get("stack_id", ""),
            operation_type=data.get("operation_type", "push"),
            frame_id=data.get("frame_id"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StackOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"StackOperation({self.operation_type}, success={self.success})"


@dataclass
class StackManager:
    """A manager of stacks."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    stacks: dict[str, StackDefinition] = field(default_factory=dict)
    frames: dict[str, list[StackFrame]] = field(default_factory=dict)
    operations: list[StackOperation] = field(default_factory=list)

    def create_stack(self, stack: StackDefinition) -> None:
        """Create a new stack."""
        self.stacks[stack.stack_id] = stack
        self.frames[stack.stack_id] = []

    def delete_stack(self, stack_id: str) -> bool:
        """Delete a stack. Returns True if deleted."""
        if stack_id in self.stacks:
            del self.stacks[stack_id]
            del self.frames[stack_id]
            return True
        return False

    def get_stack(self, stack_id: str) -> Optional[StackDefinition]:
        """Get a stack by ID."""
        return self.stacks.get(stack_id)

    def push(self, stack_id: str, data: Any) -> Optional[str]:
        """Push data onto a stack."""
        if stack_id not in self.stacks:
            return None
        stack = self.stacks[stack_id]
        if len(self.frames[stack_id]) >= stack.max_size:
            return None
        frame = StackFrame(
            stack_id=stack_id,
            data=data,
            pushed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.frames[stack_id].append(frame)
        return frame.frame_id

    def pop(self, stack_id: str) -> Optional[StackFrame]:
        """Pop a frame from a stack."""
        if stack_id not in self.stacks or not self.frames[stack_id]:
            return None
        frame = self.frames[stack_id].pop()
        frame.popped_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return frame

    def peek(self, stack_id: str) -> Optional[StackFrame]:
        """Peek at the top frame without removing it."""
        if stack_id not in self.stacks or not self.frames[stack_id]:
            return None
        return self.frames[stack_id][-1]

    def clear(self, stack_id: str) -> int:
        """Clear all frames from a stack. Returns count cleared."""
        if stack_id not in self.stacks:
            return 0
        count = len(self.frames[stack_id])
        self.frames[stack_id] = []
        return count

    def stack_count(self) -> int:
        """Return the number of stacks."""
        return len(self.stacks)

    def total_frame_count(self) -> int:
        """Return the total number of frames across all stacks."""
        return sum(len(frames) for frames in self.frames.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "stacks": {sid: s.to_dict() for sid, s in self.stacks.items()},
            "frames": {
                sid: [f.to_dict() for f in frames] for sid, frames in self.frames.items()
            },
            "operations": [o.to_dict() for o in self.operations],
            "stack_count": self.stack_count(),
            "total_frame_count": self.total_frame_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StackManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            stacks={sid: StackDefinition.from_dict(s) for sid, s in data.get("stacks", {}).items()},
            frames={
                sid: [StackFrame.from_dict(f) for f in frames]
                for sid, frames in data.get("frames", {}).items()
            },
            operations=[StackOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "StackManager":
        return StackManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StackManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"StackManager({self.name}, stacks={self.stack_count()}, frames={self.total_frame_count()})"


@dataclass
class StackConfig:
    """Stack engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_stacks: int = 1000
    default_max_size: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_stacks": self.max_stacks,
            "default_max_size": self.default_max_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StackConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_stacks=data.get("max_stacks", 1000),
            default_max_size=data.get("default_max_size", 10_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StackConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"StackConfig({self.name}, max_stacks={self.max_stacks})"


__all__ = [
    "StackDefinition",
    "StackFrame",
    "StackOperation",
    "StackManager",
    "StackConfig",
]