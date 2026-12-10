"""
Date engine for the thinking engine.

Provides date definitions, date operations, date formatting, date
ranges, and date configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid
from datetime import datetime, timezone, timedelta


@dataclass
class DateDefinition:
    """A single date definition."""

    date_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    value: str = ""  # ISO 8601 format string
    timezone: str = "UTC"
    format: str = "iso8601"  # iso8601, rfc3339, unix_timestamp
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "date_id": self.date_id,
            "name": self.name,
            "value": self.value,
            "timezone": self.timezone,
            "format": self.format,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DateDefinition":
        return cls(
            date_id=data.get("date_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            value=data.get("value", ""),
            timezone=data.get("timezone", "UTC"),
            format=data.get("format", "iso8601"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def parse(self) -> Optional[datetime]:
        """Parse the date value into a datetime object."""
        try:
            if self.format == "iso8601":
                return datetime.fromisoformat(self.value.replace("Z", "+00:00"))
            elif self.format == "unix_timestamp":
                return datetime.fromtimestamp(float(self.value), tz=timezone.utc)
            else:
                return datetime.fromisoformat(self.value)
        except Exception:
            return None

    def now(self) -> None:
        """Set the date to the current time."""
        self.value = datetime.now(timezone.utc).isoformat()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DateDefinition):
            return NotImplemented
        return self.date_id == other.date_id

    def __hash__(self) -> int:
        return hash(self.date_id)

    def __str__(self) -> str:
        return f"DateDefinition({self.name}, {self.value})"


@dataclass
class DateOperation:
    """A date operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    date_id: str = ""
    operation_type: str = "add"  # add, subtract, diff, format, parse
    operand: str = ""
    result: str = ""
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "date_id": self.date_id,
            "operation_type": self.operation_type,
            "operand": self.operand,
            "result": self.result,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DateOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            date_id=data.get("date_id", ""),
            operation_type=data.get("operation_type", "add"),
            operand=data.get("operand", ""),
            result=data.get("result", ""),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DateOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"DateOperation({self.operation_type}, operand={self.operand}, result={self.result})"


@dataclass
class DateRange:
    """A range of dates."""

    range_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    start_date: str = ""
    end_date: str = ""
    timezone: str = "UTC"
    enabled: bool = True

    def duration_days(self) -> float:
        """Return the duration of the range in days."""
        try:
            start = datetime.fromisoformat(self.start_date.replace("Z", "+00:00"))
            end = datetime.fromisoformat(self.end_date.replace("Z", "+00:00"))
            return (end - start).total_seconds() / 86400.0
        except Exception:
            return 0.0

    def contains(self, date_str: str) -> bool:
        """Check if a date is within the range."""
        try:
            dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            start = datetime.fromisoformat(self.start_date.replace("Z", "+00:00"))
            end = datetime.fromisoformat(self.end_date.replace("Z", "+00:00"))
            return start <= dt <= end
        except Exception:
            return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "range_id": self.range_id,
            "name": self.name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "timezone": self.timezone,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DateRange":
        return cls(
            range_id=data.get("range_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            start_date=data.get("start_date", ""),
            end_date=data.get("end_date", ""),
            timezone=data.get("timezone", "UTC"),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DateRange):
            return NotImplemented
        return self.range_id == other.range_id

    def __hash__(self) -> int:
        return hash(self.range_id)

    def __str__(self) -> str:
        return f"DateRange({self.name}, {self.start_date} to {self.end_date})"


@dataclass
class DateManager:
    """A manager of dates and ranges."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    dates: dict[str, DateDefinition] = field(default_factory=dict)
    operations: list[DateOperation] = field(default_factory=list)
    ranges: dict[str, DateRange] = field(default_factory=dict)

    def add_date(self, date_def: DateDefinition) -> None:
        """Add a date to the manager."""
        self.dates[date_def.date_id] = date_def

    def add_range(self, date_range: DateRange) -> None:
        """Add a date range to the manager."""
        self.ranges[date_range.range_id] = date_range

    def get_date(self, date_id: str) -> Optional[DateDefinition]:
        """Get a date by ID."""
        return self.dates.get(date_id)

    def get_range(self, range_id: str) -> Optional[DateRange]:
        """Get a date range by ID."""
        return self.ranges.get(range_id)

    def operate(self, date_id: str, operation_type: str, operand: str = "") -> Optional[str]:
        """Perform an operation on a date."""
        date_def = self.dates.get(date_id)
        if date_def is None:
            return None
        dt = date_def.parse()
        if dt is None:
            return None
        result: str
        if operation_type == "add":
            try:
                days = float(operand)
                result_dt = dt + timedelta(days=days)
                result = result_dt.isoformat()
            except Exception:
                return None
        elif operation_type == "subtract":
            try:
                days = float(operand)
                result_dt = dt - timedelta(days=days)
                result = result_dt.isoformat()
            except Exception:
                return None
        elif operation_type == "format":
            result = dt.strftime(operand or "%Y-%m-%d")
        else:
            return None
        date_def.value = result
        operation = DateOperation(
            date_id=date_id,
            operation_type=operation_type,
            operand=operand,
            result=result,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.operations.append(operation)
        return result

    def diff_days(self, date_id1: str, date_id2: str) -> Optional[float]:
        """Return the difference in days between two dates."""
        d1 = self.dates.get(date_id1)
        d2 = self.dates.get(date_id2)
        if d1 is None or d2 is None:
            return None
        dt1 = d1.parse()
        dt2 = d2.parse()
        if dt1 is None or dt2 is None:
            return None
        return abs((dt2 - dt1).total_seconds() / 86400.0)

    def date_count(self) -> int:
        """Return the number of dates."""
        return len(self.dates)

    def range_count(self) -> int:
        """Return the number of ranges."""
        return len(self.ranges)

    def operation_count(self) -> int:
        """Return the number of operations."""
        return len(self.operations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "dates": {did: d.to_dict() for did, d in self.dates.items()},
            "ranges": {rid: r.to_dict() for rid, r in self.ranges.items()},
            "operations": [o.to_dict() for o in self.operations],
            "date_count": self.date_count(),
            "range_count": self.range_count(),
            "operation_count": self.operation_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DateManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            dates={did: DateDefinition.from_dict(d) for did, d in data.get("dates", {}).items()},
            ranges={rid: DateRange.from_dict(r) for rid, r in data.get("ranges", {}).items()},
            operations=[DateOperation.from_dict(o) for o in data.get("operations", [])],
        )

    def clone(self) -> "DateManager":
        return DateManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DateManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"DateManager({self.name}, dates={self.date_count()}, ranges={self.range_count()})"


@dataclass
class DateConfig:
    """Date engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_dates: int = 1000
    max_ranges: int = 100
    default_timezone: str = "UTC"
    default_format: str = "iso8601"

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_dates": self.max_dates,
            "max_ranges": self.max_ranges,
            "default_timezone": self.default_timezone,
            "default_format": self.default_format,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DateConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_dates=data.get("max_dates", 1000),
            max_ranges=data.get("max_ranges", 100),
            default_timezone=data.get("default_timezone", "UTC"),
            default_format=data.get("default_format", "iso8601"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DateConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"DateConfig({self.name}, max_dates={self.max_dates})"


__all__ = [
    "DateDefinition",
    "DateOperation",
    "DateRange",
    "DateManager",
    "DateConfig",
]