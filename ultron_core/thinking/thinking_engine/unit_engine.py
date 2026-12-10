"""
Unit engine for the thinking engine.

Provides unit definitions, unit conversions, unit systems, unit
categories, and unit configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class UnitDefinition:
    """A single unit definition."""

    unit_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    symbol: str = ""
    category: str = ""  # length, weight, temperature, time, etc.
    system: str = "metric"  # metric, imperial, us_customary
    conversion_factor: float = 1.0
    offset: float = 0.0  # for temperature conversions
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "name": self.name,
            "symbol": self.symbol,
            "category": self.category,
            "system": self.system,
            "conversion_factor": self.conversion_factor,
            "offset": self.offset,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitDefinition":
        return cls(
            unit_id=data.get("unit_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            symbol=data.get("symbol", ""),
            category=data.get("category", ""),
            system=data.get("system", "metric"),
            conversion_factor=data.get("conversion_factor", 1.0),
            offset=data.get("offset", 0.0),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnitDefinition):
            return NotImplemented
        return self.unit_id == other.unit_id

    def __hash__(self) -> int:
        return hash(self.unit_id)

    def __str__(self) -> str:
        return f"UnitDefinition({self.name}, {self.symbol}, category={self.category})"


@dataclass
class UnitConversion:
    """A unit conversion record."""

    conversion_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    from_unit_id: str = ""
    to_unit_id: str = ""
    value: float = 0.0
    result: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversion_id": self.conversion_id,
            "from_unit_id": self.from_unit_id,
            "to_unit_id": self.to_unit_id,
            "value": self.value,
            "result": self.result,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitConversion":
        return cls(
            conversion_id=data.get("conversion_id", str(uuid.uuid4())[:16]),
            from_unit_id=data.get("from_unit_id", ""),
            to_unit_id=data.get("to_unit_id", ""),
            value=data.get("value", 0.0),
            result=data.get("result", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnitConversion):
            return NotImplemented
        return self.conversion_id == other.conversion_id

    def __hash__(self) -> int:
        return hash(self.conversion_id)

    def __str__(self) -> str:
        return f"UnitConversion({self.value}->{self.result}, success={self.success})"


@dataclass
class UnitSystem:
    """A system of units."""

    system_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    base_units: dict[str, str] = field(default_factory=dict)  # category -> unit_id
    units: dict[str, UnitDefinition] = field(default_factory=dict)
    enabled: bool = True

    def add_unit(self, unit: UnitDefinition) -> None:
        """Add a unit to the system."""
        self.units[unit.unit_id] = unit

    def set_base_unit(self, category: str, unit_id: str) -> None:
        """Set the base unit for a category."""
        self.base_units[category] = unit_id

    def get_unit(self, unit_id: str) -> Optional[UnitDefinition]:
        """Get a unit by ID."""
        return self.units.get(unit_id)

    def get_base_unit(self, category: str) -> Optional[UnitDefinition]:
        """Get the base unit for a category."""
        unit_id = self.base_units.get(category)
        if unit_id is None:
            return None
        return self.units.get(unit_id)

    def unit_count(self) -> int:
        """Return the number of units."""
        return len(self.units)

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_id": self.system_id,
            "name": self.name,
            "base_units": self.base_units,
            "units": {uid: u.to_dict() for uid, u in self.units.items()},
            "enabled": self.enabled,
            "unit_count": self.unit_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitSystem":
        return cls(
            system_id=data.get("system_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            base_units=data.get("base_units", {}),
            units={uid: UnitDefinition.from_dict(u) for uid, u in data.get("units", {}).items()},
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnitSystem):
            return NotImplemented
        return self.system_id == other.system_id

    def __hash__(self) -> int:
        return hash(self.system_id)

    def __str__(self) -> str:
        return f"UnitSystem({self.name}, units={self.unit_count()})"


@dataclass
class UnitConverter:
    """A unit converter."""

    converter_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    conversions: list[UnitConversion] = field(default_factory=list)

    def convert(self, from_unit: UnitDefinition, to_unit: UnitDefinition, value: float) -> Optional[float]:
        """Convert a value from one unit to another."""
        if from_unit.category != to_unit.category:
            return None
        # Convert to base unit first, then to target unit
        base_value = value * from_unit.conversion_factor + from_unit.offset
        if to_unit.conversion_factor == 0:
            return None
        result = (base_value - to_unit.offset) / to_unit.conversion_factor
        conversion = UnitConversion(
            from_unit_id=from_unit.unit_id,
            to_unit_id=to_unit.unit_id,
            value=value,
            result=result,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.conversions.append(conversion)
        return result

    def conversion_count(self) -> int:
        """Return the number of conversions."""
        return len(self.conversions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "converter_id": self.converter_id,
            "name": self.name,
            "conversions": [c.to_dict() for c in self.conversions],
            "conversion_count": self.conversion_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitConverter":
        return cls(
            converter_id=data.get("converter_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            conversions=[UnitConversion.from_dict(c) for c in data.get("conversions", [])],
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnitConverter):
            return NotImplemented
        return self.converter_id == other.converter_id

    def __hash__(self) -> int:
        return hash(self.converter_id)

    def __str__(self) -> str:
        return f"UnitConverter({self.name}, conversions={self.conversion_count()})"


@dataclass
class UnitManager:
    """A manager of units and systems."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    units: dict[str, UnitDefinition] = field(default_factory=dict)
    systems: dict[str, UnitSystem] = field(default_factory=dict)
    converter: UnitConverter = field(default_factory=UnitConverter)

    def add_unit(self, unit: UnitDefinition) -> None:
        """Add a unit to the manager."""
        self.units[unit.unit_id] = unit

    def add_system(self, system: UnitSystem) -> None:
        """Add a system to the manager."""
        self.systems[system.system_id] = system

    def get_unit(self, unit_id: str) -> Optional[UnitDefinition]:
        """Get a unit by ID."""
        return self.units.get(unit_id)

    def get_unit_by_symbol(self, symbol: str) -> Optional[UnitDefinition]:
        """Get a unit by symbol."""
        for u in self.units.values():
            if u.symbol == symbol:
                return u
        return None

    def get_system(self, system_id: str) -> Optional[UnitSystem]:
        """Get a system by ID."""
        return self.systems.get(system_id)

    def convert(self, from_symbol: str, to_symbol: str, value: float) -> Optional[float]:
        """Convert a value from one unit to another by symbol."""
        from_unit = self.get_unit_by_symbol(from_symbol)
        to_unit = self.get_unit_by_symbol(to_symbol)
        if from_unit is None or to_unit is None:
            return None
        return self.converter.convert(from_unit, to_unit, value)

    def unit_count(self) -> int:
        """Return the number of units."""
        return len(self.units)

    def system_count(self) -> int:
        """Return the number of systems."""
        return len(self.systems)

    def conversion_count(self) -> int:
        """Return the number of conversions."""
        return self.converter.conversion_count()

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "units": {uid: u.to_dict() for uid, u in self.units.items()},
            "systems": {sid: s.to_dict() for sid, s in self.systems.items()},
            "converter": self.converter.to_dict(),
            "unit_count": self.unit_count(),
            "system_count": self.system_count(),
            "conversion_count": self.conversion_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            units={uid: UnitDefinition.from_dict(u) for uid, u in data.get("units", {}).items()},
            systems={sid: UnitSystem.from_dict(s) for sid, s in data.get("systems", {}).items()},
            converter=UnitConverter.from_dict(data.get("converter", {})),
        )

    def clone(self) -> "UnitManager":
        return UnitManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnitManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"UnitManager({self.name}, units={self.unit_count()}, systems={self.system_count()})"


@dataclass
class UnitConfig:
    """Unit engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_system: str = "metric"
    max_units: int = 500
    max_systems: int = 50

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_system": self.default_system,
            "max_units": self.max_units,
            "max_systems": self.max_systems,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_system=data.get("default_system", "metric"),
            max_units=data.get("max_units", 500),
            max_systems=data.get("max_systems", 50),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnitConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"UnitConfig({self.name}, default_system={self.default_system})"


__all__ = [
    "UnitDefinition",
    "UnitConversion",
    "UnitSystem",
    "UnitConverter",
    "UnitManager",
    "UnitConfig",
]