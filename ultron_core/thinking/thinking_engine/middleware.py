"""
Middleware engine for the thinking engine.

Provides middleware definitions, middleware chain execution, middleware
context management, and middleware configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import uuid


@dataclass
class MiddlewareDefinition:
    """A middleware component definition."""

    middleware_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    handler: Optional[Callable] = None
    priority: int = 0
    enabled: bool = True
    before: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)

    def execute(self, context: dict[str, Any], next_handler: Optional[Callable] = None) -> Any:
        """Execute this middleware with an optional next handler."""
        if not self.enabled:
            if next_handler is not None:
                return next_handler(context)
            return context
        if self.handler is not None:
            return self.handler(context, next_handler)
        if next_handler is not None:
            return next_handler(context)
        return context

    def to_dict(self) -> dict[str, Any]:
        return {
            "middleware_id": self.middleware_id,
            "name": self.name,
            "priority": self.priority,
            "enabled": self.enabled,
            "before": self.before,
            "after": self.after,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MiddlewareDefinition":
        return cls(
            middleware_id=data.get("middleware_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            priority=data.get("priority", 0),
            enabled=data.get("enabled", True),
            before=data.get("before", []),
            after=data.get("after", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MiddlewareDefinition):
            return NotImplemented
        return self.middleware_id == other.middleware_id

    def __hash__(self) -> int:
        return hash(self.middleware_id)

    def __str__(self) -> str:
        return f"MiddlewareDefinition({self.name}, priority={self.priority})"


@dataclass
class MiddlewareChain:
    """A chain of middleware components."""

    chain_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    middlewares: list[MiddlewareDefinition] = field(default_factory=list)

    def add_middleware(self, middleware: MiddlewareDefinition) -> None:
        """Add a middleware to the chain."""
        self.middlewares.append(middleware)

    def remove_middleware(self, middleware_id: str) -> bool:
        """Remove a middleware by ID. Returns True if removed."""
        for i, mw in enumerate(self.middlewares):
            if mw.middleware_id == middleware_id:
                del self.middlewares[i]
                return True
        return False

    def execute(self, context: dict[str, Any]) -> Any:
        """Execute the middleware chain."""
        ordered = sorted(self.middlewares, key=lambda m: m.priority)

        def make_chain(idx: int) -> Callable:
            def inner(ctx: dict[str, Any]) -> Any:
                if idx >= len(ordered):
                    return ctx
                return ordered[idx].execute(ctx, make_chain(idx + 1))
            return inner

        return make_chain(0)(context)

    def middleware_count(self) -> int:
        """Return the number of middlewares in the chain."""
        return len(self.middlewares)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "name": self.name,
            "middlewares": [mw.to_dict() for mw in self.middlewares],
            "middleware_count": self.middleware_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MiddlewareChain":
        return cls(
            chain_id=data.get("chain_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            middlewares=[MiddlewareDefinition.from_dict(m) for m in data.get("middlewares", [])],
        )

    def clone(self) -> "MiddlewareChain":
        return MiddlewareChain.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MiddlewareChain):
            return NotImplemented
        return self.chain_id == other.chain_id

    def __hash__(self) -> int:
        return hash(self.chain_id)

    def __str__(self) -> str:
        return f"MiddlewareChain({self.name}, middlewares={self.middleware_count()})"


@dataclass
class MiddlewareContext:
    """Context passed through the middleware chain."""

    context_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    data: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def set(self, key: str, value: Any) -> None:
        """Set a value in the context."""
        self.data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from the context."""
        return self.data.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "data": self.data,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MiddlewareContext":
        return cls(
            context_id=data.get("context_id", str(uuid.uuid4())[:16]),
            data=data.get("data", {}),
            created_at=data.get("created_at", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MiddlewareContext):
            return NotImplemented
        return self.context_id == other.context_id

    def __hash__(self) -> int:
        return hash(self.context_id)

    def __str__(self) -> str:
        return f"MiddlewareContext(keys={len(self.data)})"


__all__ = [
    "MiddlewareDefinition",
    "MiddlewareChain",
    "MiddlewareContext",
]