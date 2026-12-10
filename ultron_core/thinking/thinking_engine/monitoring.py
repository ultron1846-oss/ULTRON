"""
Monitoring and metrics engine for the thinking engine.

Provides metric collection, histogram tracking, counter management,
and metrics export with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time


@dataclass
class MetricPoint:
    """A single metric data point."""

    metric_name: str
    value: float
    timestamp: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    labels: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "value": self.value,
            "timestamp": self.timestamp,
            "labels": self.labels,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetricPoint":
        return cls(
            metric_name=data["metric_name"],
            value=data.get("value", 0.0),
            timestamp=data.get("timestamp", ""),
            labels=data.get("labels", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetricPoint):
            return NotImplemented
        return self.metric_name == other.metric_name

    def __hash__(self) -> int:
        return hash(self.metric_name)

    def __str__(self) -> str:
        return f"MetricPoint({self.metric_name}={self.value})"


@dataclass
class MetricSummary:
    """Summary of a metric over time."""

    metric_name: str
    count: int = 0
    sum: float = 0.0
    min: float = 0.0
    max: float = 0.0
    avg: float = 0.0

    @property
    def avg_value(self) -> float:
        if self.count == 0:
            return 0.0
        return self.sum / self.count

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "count": self.count,
            "sum": self.sum,
            "min": self.min,
            "max": self.max,
            "avg": self.avg_value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetricSummary":
        return cls(
            metric_name=data["metric_name"],
            count=data.get("count", 0),
            sum=data.get("sum", 0.0),
            min=data.get("min", 0.0),
            max=data.get("max", 0.0),
            avg=data.get("avg", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetricSummary):
            return NotImplemented
        return self.metric_name == other.metric_name

    def __hash__(self) -> int:
        return hash(self.metric_name)

    def __str__(self) -> str:
        return f"MetricSummary({self.metric_name}, avg={self.avg_value:.2f})"


@dataclass
class MonitoringConfig:
    """Configuration for monitoring."""

    enabled: bool = True
    export_interval_seconds: int = 60
    max_points: int = 10_000
    retention_seconds: int = 3600
    histogram_bins: int = 50

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "export_interval_seconds": self.export_interval_seconds,
            "max_points": self.max_points,
            "retention_seconds": self.retention_seconds,
            "histogram_bins": self.histogram_bins,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MonitoringConfig":
        return cls(
            enabled=data.get("enabled", True),
            export_interval_seconds=data.get("export_interval_seconds", 60),
            max_points=data.get("max_points", 10_000),
            retention_seconds=data.get("retention_seconds", 3600),
            histogram_bins=data.get("histogram_bins", 50),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MonitoringConfig):
            return NotImplemented
        return self.enabled == other.enabled

    def __hash__(self) -> int:
        return hash(self.enabled)

    def __str__(self) -> str:
        return f"MonitoringConfig(enabled={self.enabled}, max_points={self.max_points})"


__all__ = [
    "MetricPoint",
    "MetricSummary",
    "MonitoringConfig",
]