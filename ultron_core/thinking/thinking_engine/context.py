"""
Context management system for the thinking engine.

Provides context overflow detection, context truncation, context window
management, and context statistics with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ContextWindow:
    """A context window configuration."""

    window_id: str = ""
    max_tokens: int = 4096
    used_tokens: int = 0
    available_tokens: int = 0
    overflow: bool = False

    @property
    def utilization(self) -> float:
        if self.max_tokens == 0:
            return 0.0
        return self.used_tokens / self.max_tokens

    def check_overflow(self, additional_tokens: int = 0) -> bool:
        """Check if adding tokens would cause overflow."""
        projected = self.used_tokens + additional_tokens
        self.overflow = projected > self.max_tokens
        self.available_tokens = max(0, self.max_tokens - projected)
        return self.overflow

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "max_tokens": self.max_tokens,
            "used_tokens": self.used_tokens,
            "available_tokens": self.available_tokens,
            "overflow": self.overflow,
            "utilization": self.utilization,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContextWindow":
        return cls(
            window_id=data.get("window_id", ""),
            max_tokens=data.get("max_tokens", 4096),
            used_tokens=data.get("used_tokens", 0),
            available_tokens=data.get("available_tokens", 4096),
            overflow=data.get("overflow", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ContextWindow):
            return NotImplemented
        return self.window_id == other.window_id

    def __hash__(self) -> int:
        return hash(self.window_id)

    def __str__(self) -> str:
        return f"ContextWindow(used={self.used_tokens}/{self.max_tokens}, overflow={self.overflow})"


@dataclass
class ContextTruncation:
    """Context truncation result."""

    truncation_id: str = ""
    original_tokens: int = 0
    truncated_tokens: int = 0
    removed_tokens: int = 0
    truncation_strategy: str = "tail"  # tail, head, middle
    preserved_sections: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "truncation_id": self.truncation_id,
            "original_tokens": self.original_tokens,
            "truncated_tokens": self.truncated_tokens,
            "removed_tokens": self.removed_tokens,
            "truncation_strategy": self.truncation_strategy,
            "preserved_sections": self.preserved_sections,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContextTruncation":
        return cls(
            truncation_id=data.get("truncation_id", ""),
            original_tokens=data.get("original_tokens", 0),
            truncated_tokens=data.get("truncated_tokens", 0),
            removed_tokens=data.get("removed_tokens", 0),
            truncation_strategy=data.get("truncation_strategy", "tail"),
            preserved_sections=data.get("preserved_sections", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ContextTruncation):
            return NotImplemented
        return self.truncation_id == other.truncation_id

    def __hash__(self) -> int:
        return hash(self.truncation_id)

    def __str__(self) -> str:
        return f"ContextTruncation(removed={self.removed_tokens}, strategy={self.truncation_strategy})"


__all__ = [
    "ContextWindow",
    "ContextTruncation",
]