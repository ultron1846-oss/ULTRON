"""
Timezone engine for the thinking engine.

Provides timezone definitions, timezone conversions, timezone offsets,
timezone databases, and timezone configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class TimezoneDefinition:
    """A single timezone definition."""

    timezone_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    abbreviation: str = ""
    offset_hours: float = 0.0
    offset_minutes: int = 0
    dst_enabled: bool = False
    country_code: Optional[str] = None
    region: Optional[str] = None
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timezone_id": self.timezone_id,
            "name": self.name,
            "abbreviation": self.abbreviation,
            "offset_hours": self.offset_hours,
            "offset_minutes": self.offset_minutes,
            "dst_enabled": self.dst_enabled,
            "country_code": self.country_code,
            "region": self.region,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimezoneDefinition":
        return cls(
            timezone_id=data.get("timezone_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            abbreviation=data.get("abbreviation", ""),
            offset_hours=data.get("offset_hours", 0.0),
            offset_minutes=data.get("offset_minutes", 0),
            dst_enabled=data.get("dst_enabled", False),
            country_code=data.get("country_code"),
            region=data.get("region"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    @property
    def total_offset_minutes(self) -> int:
        """Return the total offset in minutes."""
        return int(self.offset_hours * 60) + self.offset_minutes

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TimezoneDefinition):
            return NotImplemented
        return self.timezone_id == other.timezone_id

    def __hash__(self) -> int:
        return hash(self.timezone_id)

    def __str__(self) -> str:
        return f"TimezoneDefinition({self.name}, {self.abbreviation}, offset={self.offset_hours}h)"


@dataclass
class TimezoneConversion:
    """A timezone conversion record."""

    conversion_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    source_timezone_id: str = ""
    target_timezone_id: str = ""
    source_time: str = ""
    target_time: str = ""
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversion_id": self.conversion_id,
            "source_timezone_id": self.source_timezone_id,
            "target_timezone_id": self.target_timezone_id,
            "source_time": self.source_time,
            "target_time": self.target_time,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimezoneConversion":
        return cls(
            conversion_id=data.get("conversion_id", str(uuid.uuid4())[:16]),
            source_timezone_id=data.get("source_timezone_id", ""),
            target_timezone_id=data.get("target_timezone_id", ""),
            source_time=data.get("source_time", ""),
            target_time=data.get("target_time", ""),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TimezoneConversion):
            return NotImplemented
        return self.conversion_id == other.conversion_id

    def __hash__(self) -> int:
        return hash(self.conversion_id)

    def __str__(self) -> str:
        return f"TimezoneConversion({self.source_timezone_id[:8]}->{self.target_timezone_id[:8]}, success={self.success})"


@dataclass
class TimezoneOffset:
    """A timezone offset definition."""

    offset_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    timezone_id: str = ""
    standard_offset: float = 0.0
    dst_offset: float = 0.0
    dst_start: Optional[str] = None
    dst_end: Optional[str] = None
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "offset_id": self.offset_id,
            "timezone_id": self.timezone_id,
            "standard_offset": self.standard_offset,
            "dst_offset": self.dst_offset,
            "dst_start": self.dst_start,
            "dst_end": self.dst_end,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimezoneOffset":
        return cls(
            offset_id=data.get("offset_id", str(uuid.uuid4())[:16]),
            timezone_id=data.get("timezone_id", ""),
            standard_offset=data.get("standard_offset", 0.0),
            dst_offset=data.get("dst_offset", 0.0),
            dst_start=data.get("dst_start"),
            dst_end=data.get("dst_end"),
            enabled=data.get("enabled", True),
        )

    def current_offset(self, is_dst: bool = False) -> float:
        """Return the current offset based on DST status."""
        return self.dst_offset if is_dst else self.standard_offset

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TimezoneOffset):
            return NotImplemented
        return self.offset_id == other.offset_id

    def __hash__(self) -> int:
        return hash(self.offset_id)

    def __str__(self) -> str:
        return f"TimezoneOffset(tz={self.timezone_id[:8]}, std={self.standard_offset}h, dst={self.dst_offset}h)"


@dataclass
class TimezoneDatabase:
    """A database of timezones."""

    database_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    version: str = "1.0"
    timezones: dict[str, TimezoneDefinition] = field(default_factory=dict)
    offsets: dict[str, TimezoneOffset] = field(default_factory=dict)
    conversions: list[TimezoneConversion] = field(default_factory=list)

    def add_timezone(self, timezone: TimezoneDefinition) -> None:
        """Add a timezone to the database."""
        self.timezones[timezone.timezone_id] = timezone

    def add_offset(self, offset: TimezoneOffset) -> None:
        """Add an offset to the database."""
        self.offsets[offset.offset_id] = offset

    def get_timezone(self, timezone_id: str) -> Optional[TimezoneDefinition]:
        """Get a timezone by ID."""
        return self.timezones.get(timezone_id)

    def get_timezone_by_name(self, name: str) -> Optional[TimezoneDefinition]:
        """Get a timezone by name."""
        for tz in self.timezones.values():
            if tz.name == name:
                return tz
        return None

    def get_offset(self, offset_id: str) -> Optional[TimezoneOffset]:
        """Get an offset by ID."""
        return self.offsets.get(offset_id)

    def convert_time(self, source_tz_id: str, target_tz_id: str, time_str: str) -> Optional[str]:
        """Convert a time from one timezone to another."""
        source_tz = self.timezones.get(source_tz_id)
        target_tz = self.timezones.get(target_tz_id)
        if source_tz is None or target_tz is None:
            return None
        # Simple offset-based conversion
        offset_diff = target_tz.offset_hours - source_tz.offset_hours
        try:
            source_dt = time.strptime(time_str, "%Y-%m-%dT%H:%M:%S")
            source_epoch = time.mktime(source_dt)
            target_epoch = source_epoch + offset_diff * 3600
            target_time = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(target_epoch))
        except Exception:
            target_time = time_str
        conversion = TimezoneConversion(
            source_timezone_id=source_tz_id,
            target_timezone_id=target_tz_id,
            source_time=time_str,
            target_time=target_time,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.conversions.append(conversion)
        return target_time

    def timezone_count(self) -> int:
        """Return the number of timezones."""
        return len(self.timezones)

    def offset_count(self) -> int:
        """Return the number of offsets."""
        return len(self.offsets)

    def conversion_count(self) -> int:
        """Return the number of conversions."""
        return len(self.conversions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "database_id": self.database_id,
            "name": self.name,
            "version": self.version,
            "timezones": {tid: t.to_dict() for tid, t in self.timezones.items()},
            "offsets": {oid: o.to_dict() for oid, o in self.offsets.items()},
            "conversions": [c.to_dict() for c in self.conversions],
            "timezone_count": self.timezone_count(),
            "offset_count": self.offset_count(),
            "conversion_count": self.conversion_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimezoneDatabase":
        return cls(
            database_id=data.get("database_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            version=data.get("version", "1.0"),
            timezones={tid: TimezoneDefinition.from_dict(t) for tid, t in data.get("timezones", {}).items()},
            offsets={oid: TimezoneOffset.from_dict(o) for oid, o in data.get("offsets", {}).items()},
            conversions=[TimezoneConversion.from_dict(c) for c in data.get("conversions", [])],
        )

    def clone(self) -> "TimezoneDatabase":
        return TimezoneDatabase.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TimezoneDatabase):
            return NotImplemented
        return self.database_id == other.database_id

    def __hash__(self) -> int:
        return hash(self.database_id)

    def __str__(self) -> str:
        return f"TimezoneDatabase({self.name}, timezones={self.timezone_count()})"


@dataclass
class TimezoneConfig:
    """Timezone engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_timezone: str = "UTC"
    max_timezones: int = 500
    auto_detect: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_timezone": self.default_timezone,
            "max_timezones": self.max_timezones,
            "auto_detect": self.auto_detect,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimezoneConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_timezone=data.get("default_timezone", "UTC"),
            max_timezones=data.get("max_timezones", 500),
            auto_detect=data.get("auto_detect", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TimezoneConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"TimezoneConfig({self.name}, default={self.default_timezone})"


__all__ = [
    "TimezoneDefinition",
    "TimezoneConversion",
    "TimezoneOffset",
    "TimezoneDatabase",
    "TimezoneConfig",
]