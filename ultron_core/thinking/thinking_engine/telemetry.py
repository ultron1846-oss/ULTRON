"""
Telemetry system for the thinking engine.

Provides span management, event tracking, attribute propagation,
and telemetry context propagation with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time
import uuid


@dataclass
class TelemetrySpan:
    """A telemetry span representing an operation."""

    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    parent_span_id: Optional[str] = None
    name: str = ""
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"  # ok, error, unset

    @property
    def duration_ms(self) -> float:
        end = self.end_time if self.end_time is not None else time.time()
        return (end - self.start_time) * 1000.0

    def add_event(self, name: str, attributes: Optional[dict[str, Any]] = None) -> None:
        """Add an event to the span."""
        self.events.append(
            {
                "name": name,
                "timestamp": time.time(),
                "attributes": attributes or {},
            }
        )

    def set_attribute(self, key: str, value: Any) -> None:
        """Set an attribute on the span."""
        self.attributes[key] = value

    def end(self, status: str = "ok") -> None:
        """End the span."""
        self.end_time = time.time()
        self.status = status

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "attributes": self.attributes,
            "events": self.events,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TelemetrySpan":
        return cls(
            span_id=data.get("span_id", str(uuid.uuid4())[:16]),
            trace_id=data.get("trace_id", str(uuid.uuid4())[:16]),
            parent_span_id=data.get("parent_span_id"),
            name=data.get("name", ""),
            start_time=data.get("start_time", time.time()),
            end_time=data.get("end_time"),
            attributes=data.get("attributes", {}),
            events=data.get("events", []),
            status=data.get("status", "ok"),
        )

    def clone(self) -> "TelemetrySpan":
        return TelemetrySpan.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TelemetrySpan):
            return NotImplemented
        return self.span_id == other.span_id

    def __hash__(self) -> int:
        return hash(self.span_id)

    def __str__(self) -> str:
        return f"TelemetrySpan({self.name}, span={self.span_id[:8]}...)"


@dataclass
class TelemetryEvent:
    """A telemetry event."""

    event_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    timestamp: float = field(default_factory=time.time)
    attributes: dict[str, Any] = field(default_factory=dict)
    trace_id: Optional[str] = None
    span_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "name": self.name,
            "timestamp": self.timestamp,
            "attributes": self.attributes,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TelemetryEvent":
        return cls(
            event_id=data.get("event_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            timestamp=data.get("timestamp", time.time()),
            attributes=data.get("attributes", {}),
            trace_id=data.get("trace_id"),
            span_id=data.get("span_id"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TelemetryEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __str__(self) -> str:
        return f"TelemetryEvent({self.name})"


__all__ = [
    "TelemetrySpan",
    "TelemetryEvent",
]