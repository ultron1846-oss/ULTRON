"""
Logging system for the thinking engine.

Provides logging configuration, format support, rotation settings,
and trace context with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class LoggingConfig:
    """Logging configuration."""

    config_id: str = ""
    level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    format: str = "json"  # json, text
    max_line_length: int = 4096
    rotation_size_bytes: int = 10 * 1024 * 1024  # 10 MiB
    rotation_count: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "level": self.level,
            "format": self.format,
            "max_line_length": self.max_line_length,
            "rotation_size_bytes": self.rotation_size_bytes,
            "rotation_count": self.rotation_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoggingConfig":
        return cls(
            config_id=data.get("config_id", ""),
            level=data.get("level", "INFO"),
            format=data.get("format", "json"),
            max_line_length=data.get("max_line_length", 4096),
            rotation_size_bytes=data.get("rotation_size_bytes", 10 * 1024 * 1024),
            rotation_count=data.get("rotation_count", 5),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LoggingConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"LoggingConfig(level={self.level}, format={self.format})"


@dataclass
class LogEntry:
    """A single log entry."""

    entry_id: str = ""
    level: str = "INFO"
    message: str = ""
    timestamp: str = ""
    logger_name: str = ""
    trace_id: Optional[str] = None
    span_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "level": self.level,
            "message": self.message,
            "timestamp": self.timestamp,
            "logger_name": self.logger_name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LogEntry":
        return cls(
            entry_id=data.get("entry_id", ""),
            level=data.get("level", "INFO"),
            message=data.get("message", ""),
            timestamp=data.get("timestamp", ""),
            logger_name=data.get("logger_name", ""),
            trace_id=data.get("trace_id"),
            span_id=data.get("span_id"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LogEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"LogEntry({self.level}: {self.message[:40]}...)"


__all__ = [
    "LoggingConfig",
    "LogEntry",
]