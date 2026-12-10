"""
Audit logging engine for the thinking engine.

Provides audit log entries, audit event classification, audit trail
management, and audit configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time
import uuid


@dataclass
class AuditEntry:
    """A single audit log entry."""

    entry_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    timestamp: float = field(default_factory=time.time)
    event_type: str = ""
    actor_id: str = ""
    resource_id: str = ""
    action: str = ""
    outcome: str = "success"  # success, failure, unknown
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "actor_id": self.actor_id,
            "resource_id": self.resource_id,
            "action": self.action,
            "outcome": self.outcome,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AuditEntry":
        return cls(
            entry_id=data.get("entry_id", str(uuid.uuid4())[:16]),
            timestamp=data.get("timestamp", time.time()),
            event_type=data.get("event_type", ""),
            actor_id=data.get("actor_id", ""),
            resource_id=data.get("resource_id", ""),
            action=data.get("action", ""),
            outcome=data.get("outcome", "success"),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AuditEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"AuditEntry({self.action} by {self.actor_id}, outcome={self.outcome})"


@dataclass
class AuditConfig:
    """Audit configuration."""

    config_id: str = ""
    enabled: bool = True
    max_entries: int = 100_000
    retention_days: int = 90
    log_all_events: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "enabled": self.enabled,
            "max_entries": self.max_entries,
            "retention_days": self.retention_days,
            "log_all_events": self.log_all_events,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AuditConfig":
        return cls(
            config_id=data.get("config_id", ""),
            enabled=data.get("enabled", True),
            max_entries=data.get("max_entries", 100_000),
            retention_days=data.get("retention_days", 90),
            log_all_events=data.get("log_all_events", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AuditConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"AuditConfig(enabled={self.enabled}, max_entries={self.max_entries})"


@dataclass
class AuditTrail:
    """An audit trail containing multiple entries."""

    trail_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    entries: list[AuditEntry] = field(default_factory=list)

    def add_entry(self, entry: AuditEntry) -> None:
        """Add an entry to the trail."""
        self.entries.append(entry)

    def get_entries_by_type(self, event_type: str) -> list[AuditEntry]:
        """Get all entries of a given type."""
        return [e for e in self.entries if e.event_type == event_type]

    def get_entries_by_actor(self, actor_id: str) -> list[AuditEntry]:
        """Get all entries by a given actor."""
        return [e for e in self.entries if e.actor_id == actor_id]

    def entry_count(self) -> int:
        """Return the number of entries."""
        return len(self.entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trail_id": self.trail_id,
            "entries": [e.to_dict() for e in self.entries],
            "entry_count": self.entry_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AuditTrail":
        return cls(
            trail_id=data.get("trail_id", str(uuid.uuid4())[:16]),
            entries=[AuditEntry.from_dict(e) for e in data.get("entries", [])],
        )

    def clone(self) -> "AuditTrail":
        return AuditTrail.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AuditTrail):
            return NotImplemented
        return self.trail_id == other.trail_id

    def __hash__(self) -> int:
        return hash(self.trail_id)

    def __str__(self) -> str:
        return f"AuditTrail(entries={self.entry_count()})"


__all__ = [
    "AuditEntry",
    "AuditConfig",
    "AuditTrail",
]