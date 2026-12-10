"""
Alerting engine for the thinking engine.

Provides alert rule definitions, alert state management, notification
delivery, and alert escalation with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time
import uuid


@dataclass
class AlertRule:
    """A rule that triggers alerts based on conditions."""

    rule_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    metric_name: str = ""
    threshold: float = 0.0
    operator: str = "gt"  # gt, lt, eq, gte, lte
    severity: str = "warning"  # info, warning, error, critical
    enabled: bool = True
    cooldown_seconds: int = 300

    def evaluate(self, value: float) -> bool:
        """Evaluate the rule against a metric value."""
        if self.operator == "gt":
            return value > self.threshold
        elif self.operator == "lt":
            return value < self.threshold
        elif self.operator == "eq":
            return value == self.threshold
        elif self.operator == "gte":
            return value >= self.threshold
        elif self.operator == "lte":
            return value <= self.threshold
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "metric_name": self.metric_name,
            "threshold": self.threshold,
            "operator": self.operator,
            "severity": self.severity,
            "enabled": self.enabled,
            "cooldown_seconds": self.cooldown_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlertRule":
        return cls(
            rule_id=data.get("rule_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            metric_name=data.get("metric_name", ""),
            threshold=data.get("threshold", 0.0),
            operator=data.get("operator", "gt"),
            severity=data.get("severity", "warning"),
            enabled=data.get("enabled", True),
            cooldown_seconds=data.get("cooldown_seconds", 300),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlertRule):
            return NotImplemented
        return self.rule_id == other.rule_id

    def __hash__(self) -> int:
        return hash(self.rule_id)

    def __str__(self) -> str:
        return f"AlertRule({self.name}, {self.metric_name} {self.operator} {self.threshold})"


@dataclass
class AlertState:
    """The current state of an alert."""

    rule_id: str
    fired: bool = False
    last_fired_at: Optional[float] = None
    fire_count: int = 0
    acknowledged: bool = False
    acknowledged_at: Optional[float] = None
    resolved: bool = False
    resolved_at: Optional[float] = None

    def fire(self, timestamp: float) -> None:
        """Mark the alert as fired."""
        self.fired = True
        self.last_fired_at = timestamp
        self.fire_count += 1

    def acknowledge(self, timestamp: float) -> None:
        """Acknowledge the alert."""
        self.acknowledged = True
        self.acknowledged_at = timestamp

    def resolve(self, timestamp: float) -> None:
        """Resolve the alert."""
        self.resolved = True
        self.resolved_at = timestamp

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "fired": self.fired,
            "last_fired_at": self.last_fired_at,
            "fire_count": self.fire_count,
            "acknowledged": self.acknowledged,
            "acknowledged_at": self.acknowledged_at,
            "resolved": self.resolved,
            "resolved_at": self.resolved_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlertState":
        return cls(
            rule_id=data["rule_id"],
            fired=data.get("fired", False),
            last_fired_at=data.get("last_fired_at"),
            fire_count=data.get("fire_count", 0),
            acknowledged=data.get("acknowledged", False),
            acknowledged_at=data.get("acknowledged_at"),
            resolved=data.get("resolved", False),
            resolved_at=data.get("resolved_at"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlertState):
            return NotImplemented
        return self.rule_id == other.rule_id

    def __hash__(self) -> int:
        return hash(self.rule_id)

    def __str__(self) -> str:
        return f"AlertState(rule={self.rule_id}, fired={self.fired}, resolved={self.resolved})"


@dataclass
class NotificationConfig:
    """Configuration for alert notifications."""

    config_id: str = ""
    channel: str = "email"  # email, slack, webhook, pagerduty
    endpoint: str = ""
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "channel": self.channel,
            "endpoint": self.endpoint,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NotificationConfig":
        return cls(
            config_id=data.get("config_id", ""),
            channel=data.get("channel", "email"),
            endpoint=data.get("endpoint", ""),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NotificationConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"NotificationConfig(channel={self.channel}, enabled={self.enabled})"


__all__ = [
    "AlertRule",
    "AlertState",
    "NotificationConfig",
]