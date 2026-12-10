"""
Measurement engine for the thinking engine.

Provides measurement definitions, measurement values, measurement
uncertainty, measurement results, and measurement configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class MeasurementDefinition:
    """A single measurement definition."""

    measurement_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    value: float = 0.0
    unit: str = ""
    uncertainty: float = 0.0
    confidence_level: float = 0.95
    instrument: Optional[str] = None
    timestamp: str = ""
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "measurement_id": self.measurement_id,
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "uncertainty": self.uncertainty,
            "confidence_level": self.confidence_level,
            "instrument": self.instrument,
            "timestamp": self.timestamp,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MeasurementDefinition":
        return cls(
            measurement_id=data.get("measurement_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            value=data.get("value", 0.0),
            unit=data.get("unit", ""),
            uncertainty=data.get("uncertainty", 0.0),
            confidence_level=data.get("confidence_level", 0.95),
            instrument=data.get("instrument"),
            timestamp=data.get("timestamp", ""),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    @property
    def lower_bound(self) -> float:
        """Return the lower bound of the measurement uncertainty."""
        return self.value - self.uncertainty

    @property
    def upper_bound(self) -> float:
        """Return the upper bound of the measurement uncertainty."""
        return self.value + self.uncertainty

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeasurementDefinition):
            return NotImplemented
        return self.measurement_id == other.measurement_id

    def __hash__(self) -> int:
        return hash(self.measurement_id)

    def __str__(self) -> str:
        return f"MeasurementDefinition({self.name}, {self.value} ± {self.uncertainty} {self.unit})"


@dataclass
class MeasurementResult:
    """A measurement result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    measurement_id: str = ""
    measured_value: float = 0.0
    expected_value: Optional[float] = None
    error: float = 0.0
    relative_error: float = 0.0
    within_tolerance: bool = True
    tolerance: float = 0.0
    timestamp: str = ""
    success: bool = True
    error_message: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "measurement_id": self.measurement_id,
            "measured_value": self.measured_value,
            "expected_value": self.expected_value,
            "error": self.error,
            "relative_error": self.relative_error,
            "within_tolerance": self.within_tolerance,
            "tolerance": self.tolerance,
            "timestamp": self.timestamp,
            "success": self.success,
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MeasurementResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            measurement_id=data.get("measurement_id", ""),
            measured_value=data.get("measured_value", 0.0),
            expected_value=data.get("expected_value"),
            error=data.get("error", 0.0),
            relative_error=data.get("relative_error", 0.0),
            within_tolerance=data.get("within_tolerance", True),
            tolerance=data.get("tolerance", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error_message=data.get("error_message"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeasurementResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"MeasurementResult(measured={self.measured_value}, within_tol={self.within_tolerance})"


@dataclass
class MeasurementUncertainty:
    """Uncertainty analysis for a measurement."""

    uncertainty_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    measurement_id: str = ""
    type_a_uncertainty: float = 0.0  # statistical
    type_b_uncertainty: float = 0.0  # instrumental/systematic
    combined_uncertainty: float = 0.0
    expanded_uncertainty: float = 0.0
    coverage_factor: float = 2.0
    degrees_of_freedom: int = 0

    def compute_combined(self) -> float:
        """Compute combined standard uncertainty."""
        self.combined_uncertainty = (self.type_a_uncertainty ** 2 + self.type_b_uncertainty ** 2) ** 0.5
        return self.combined_uncertainty

    def compute_expanded(self) -> float:
        """Compute expanded uncertainty."""
        self.compute_combined()
        self.expanded_uncertainty = self.coverage_factor * self.combined_uncertainty
        return self.expanded_uncertainty

    def to_dict(self) -> dict[str, Any]:
        return {
            "uncertainty_id": self.uncertainty_id,
            "measurement_id": self.measurement_id,
            "type_a_uncertainty": self.type_a_uncertainty,
            "type_b_uncertainty": self.type_b_uncertainty,
            "combined_uncertainty": self.combined_uncertainty,
            "expanded_uncertainty": self.expanded_uncertainty,
            "coverage_factor": self.coverage_factor,
            "degrees_of_freedom": self.degrees_of_freedom,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MeasurementUncertainty":
        return cls(
            uncertainty_id=data.get("uncertainty_id", str(uuid.uuid4())[:16]),
            measurement_id=data.get("measurement_id", ""),
            type_a_uncertainty=data.get("type_a_uncertainty", 0.0),
            type_b_uncertainty=data.get("type_b_uncertainty", 0.0),
            combined_uncertainty=data.get("combined_uncertainty", 0.0),
            expanded_uncertainty=data.get("expanded_uncertainty", 0.0),
            coverage_factor=data.get("coverage_factor", 2.0),
            degrees_of_freedom=data.get("degrees_of_freedom", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeasurementUncertainty):
            return NotImplemented
        return self.uncertainty_id == other.uncertainty_id

    def __hash__(self) -> int:
        return hash(self.uncertainty_id)

    def __str__(self) -> str:
        return f"MeasurementUncertainty(combined={self.combined_uncertainty}, expanded={self.expanded_uncertainty})"


@dataclass
class MeasurementSeries:
    """A series of measurements."""

    series_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    measurements: list[MeasurementDefinition] = field(default_factory=list)
    mean: float = 0.0
    standard_deviation: float = 0.0
    standard_error: float = 0.0
    enabled: bool = True

    def add_measurement(self, measurement: MeasurementDefinition) -> None:
        """Add a measurement to the series."""
        self.measurements.append(measurement)
        self._recompute_stats()

    def remove_measurement(self, measurement_id: str) -> bool:
        """Remove a measurement by ID. Returns True if removed."""
        for i, m in enumerate(self.measurements):
            if m.measurement_id == measurement_id:
                del self.measurements[i]
                self._recompute_stats()
                return True
        return False

    def _recompute_stats(self) -> None:
        """Recompute statistics for the series."""
        if not self.measurements:
            self.mean = 0.0
            self.standard_deviation = 0.0
            self.standard_error = 0.0
            return
        values = [m.value for m in self.measurements]
        n = len(values)
        self.mean = sum(values) / n
        if n > 1:
            variance = sum((v - self.mean) ** 2 for v in values) / (n - 1)
            self.standard_deviation = variance ** 0.5
            self.standard_error = self.standard_deviation / (n ** 0.5)
        else:
            self.standard_deviation = 0.0
            self.standard_error = 0.0

    def measurement_count(self) -> int:
        """Return the number of measurements."""
        return len(self.measurements)

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_id": self.series_id,
            "name": self.name,
            "measurements": [m.to_dict() for m in self.measurements],
            "mean": self.mean,
            "standard_deviation": self.standard_deviation,
            "standard_error": self.standard_error,
            "enabled": self.enabled,
            "measurement_count": self.measurement_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MeasurementSeries":
        return cls(
            series_id=data.get("series_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            measurements=[MeasurementDefinition.from_dict(m) for m in data.get("measurements", [])],
            mean=data.get("mean", 0.0),
            standard_deviation=data.get("standard_deviation", 0.0),
            standard_error=data.get("standard_error", 0.0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeasurementSeries):
            return NotImplemented
        return self.series_id == other.series_id

    def __hash__(self) -> int:
        return hash(self.series_id)

    def __str__(self) -> str:
        return f"MeasurementSeries({self.name}, measurements={self.measurement_count()}, mean={self.mean:.3f})"


@dataclass
class MeasurementConfig:
    """Measurement engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_uncertainty: float = 0.01
    default_confidence_level: float = 0.95
    max_measurements: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_uncertainty": self.default_uncertainty,
            "default_confidence_level": self.default_confidence_level,
            "max_measurements": self.max_measurements,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MeasurementConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_uncertainty=data.get("default_uncertainty", 0.01),
            default_confidence_level=data.get("default_confidence_level", 0.95),
            max_measurements=data.get("max_measurements", 10_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeasurementConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"MeasurementConfig({self.name}, default_unc={self.default_uncertainty})"


__all__ = [
    "MeasurementDefinition",
    "MeasurementResult",
    "MeasurementUncertainty",
    "MeasurementSeries",
    "MeasurementConfig",
]