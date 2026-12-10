"""
Calculus engine for the thinking engine.

Provides calculus definitions, derivatives, integrals, limits,
series expansions, and calculus configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class CalculusFunction:
    """A single calculus function definition."""

    function_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    expression: str = ""
    variable: str = "x"
    domain: Optional[str] = None
    range: Optional[str] = None
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_id": self.function_id,
            "name": self.name,
            "expression": self.expression,
            "variable": self.variable,
            "domain": self.domain,
            "range": self.range,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalculusFunction":
        return cls(
            function_id=data.get("function_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            expression=data.get("expression", ""),
            variable=data.get("variable", "x"),
            domain=data.get("domain"),
            range=data.get("range"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def evaluate(self, x: float) -> Optional[float]:
        """Evaluate the function at x."""
        try:
            expr = self.expression.replace(self.variable, str(x))
            return eval(expr, {"__builtins__": {}}, {"x": x})
        except Exception:
            return None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CalculusFunction):
            return NotImplemented
        return self.function_id == other.function_id

    def __hash__(self) -> int:
        return hash(self.function_id)

    def __str__(self) -> str:
        return f"CalculusFunction({self.name}, {self.variable} = {self.expression[:40]}...)"


@dataclass
class Derivative:
    """A derivative result."""

    derivative_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    function_id: str = ""
    variable: str = "x"
    order: int = 1  # 1 = first derivative, 2 = second, etc.
    derivative_expression: str = ""
    evaluated_at: Optional[float] = None
    evaluation_result: Optional[float] = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "derivative_id": self.derivative_id,
            "function_id": self.function_id,
            "variable": self.variable,
            "order": self.order,
            "derivative_expression": self.derivative_expression,
            "evaluated_at": self.evaluated_at,
            "evaluation_result": self.evaluation_result,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Derivative":
        return cls(
            derivative_id=data.get("derivative_id", str(uuid.uuid4())[:16]),
            function_id=data.get("function_id", ""),
            variable=data.get("variable", "x"),
            order=data.get("order", 1),
            derivative_expression=data.get("derivative_expression", ""),
            evaluated_at=data.get("evaluated_at"),
            evaluation_result=data.get("evaluation_result"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Derivative):
            return NotImplemented
        return self.derivative_id == other.derivative_id

    def __hash__(self) -> int:
        return hash(self.derivative_id)

    def __str__(self) -> str:
        return f"Derivative(order={self.order}, expr={self.derivative_expression[:40]}...)"


@dataclass
class Integral:
    """An integral result."""

    integral_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    function_id: str = ""
    variable: str = "x"
    integral_type: str = "indefinite"  # indefinite, definite
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    integral_expression: str = ""
    evaluated_result: Optional[float] = None
    constant_of_integration: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "integral_id": self.integral_id,
            "function_id": self.function_id,
            "variable": self.variable,
            "integral_type": self.integral_type,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "integral_expression": self.integral_expression,
            "evaluated_result": self.evaluated_result,
            "constant_of_integration": self.constant_of_integration,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Integral":
        return cls(
            integral_id=data.get("integral_id", str(uuid.uuid4())[:16]),
            function_id=data.get("function_id", ""),
            variable=data.get("variable", "x"),
            integral_type=data.get("integral_type", "indefinite"),
            lower_bound=data.get("lower_bound"),
            upper_bound=data.get("upper_bound"),
            integral_expression=data.get("integral_expression", ""),
            evaluated_result=data.get("evaluated_result"),
            constant_of_integration=data.get("constant_of_integration", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Integral):
            return NotImplemented
        return self.integral_id == other.integral_id

    def __hash__(self) -> int:
        return hash(self.integral_id)

    def __str__(self) -> str:
        return f"Integral(type={self.integral_type}, expr={self.integral_expression[:40]}...)"


@dataclass
class Limit:
    """A limit result."""

    limit_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    function_id: str = ""
    variable: str = "x"
    approach_value: float = 0.0
    direction: str = "both"  # left, right, both
    limit_value: Optional[float] = None
    exists: bool = True
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "limit_id": self.limit_id,
            "function_id": self.function_id,
            "variable": self.variable,
            "approach_value": self.approach_value,
            "direction": self.direction,
            "limit_value": self.limit_value,
            "exists": self.exists,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Limit":
        return cls(
            limit_id=data.get("limit_id", str(uuid.uuid4())[:16]),
            function_id=data.get("function_id", ""),
            variable=data.get("variable", "x"),
            approach_value=data.get("approach_value", 0.0),
            direction=data.get("direction", "both"),
            limit_value=data.get("limit_value"),
            exists=data.get("exists", True),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Limit):
            return NotImplemented
        return self.limit_id == other.limit_id

    def __hash__(self) -> int:
        return hash(self.limit_id)

    def __str__(self) -> str:
        return f"Limit({self.variable}->{self.approach_value}, exists={self.exists})"


@dataclass
class SeriesExpansion:
    """A series expansion result."""

    expansion_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    function_id: str = ""
    variable: str = "x"
    expansion_type: str = "taylor"  # taylor, maclaurin, fourier
    center: float = 0.0
    order: int = 5
    coefficients: list[float] = field(default_factory=list)
    expansion_expression: str = ""
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "expansion_id": self.expansion_id,
            "function_id": self.function_id,
            "variable": self.variable,
            "expansion_type": self.expansion_type,
            "center": self.center,
            "order": self.order,
            "coefficients": self.coefficients,
            "expansion_expression": self.expansion_expression,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SeriesExpansion":
        return cls(
            expansion_id=data.get("expansion_id", str(uuid.uuid4())[:16]),
            function_id=data.get("function_id", ""),
            variable=data.get("variable", "x"),
            expansion_type=data.get("expansion_type", "taylor"),
            center=data.get("center", 0.0),
            order=data.get("order", 5),
            coefficients=data.get("coefficients", []),
            expansion_expression=data.get("expansion_expression", ""),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SeriesExpansion):
            return NotImplemented
        return self.expansion_id == other.expansion_id

    def __hash__(self) -> int:
        return hash(self.expansion_id)

    def __str__(self) -> str:
        return f"SeriesExpansion(type={self.expansion_type}, order={self.order})"


@dataclass
class CalculusManager:
    """A manager of calculus functions, derivatives, integrals, limits, and series."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    functions: dict[str, CalculusFunction] = field(default_factory=dict)
    derivatives: dict[str, Derivative] = field(default_factory=dict)
    integrals: dict[str, Integral] = field(default_factory=dict)
    limits: dict[str, Limit] = field(default_factory=dict)
    series: dict[str, SeriesExpansion] = field(default_factory=dict)

    def add_function(self, func: CalculusFunction) -> None:
        """Add a function."""
        self.functions[func.function_id] = func

    def add_derivative(self, deriv: Derivative) -> None:
        """Add a derivative."""
        self.derivatives[deriv.derivative_id] = deriv

    def add_integral(self, integral: Integral) -> None:
        """Add an integral."""
        self.integrals[integral.integral_id] = integral

    def add_limit(self, limit: Limit) -> None:
        """Add a limit."""
        self.limits[limit.limit_id] = limit

    def add_series(self, series: SeriesExpansion) -> None:
        """Add a series expansion."""
        self.series[series.expansion_id] = series

    def get_function(self, function_id: str) -> Optional[CalculusFunction]:
        """Get a function by ID."""
        return self.functions.get(function_id)

    def get_derivative(self, derivative_id: str) -> Optional[Derivative]:
        """Get a derivative by ID."""
        return self.derivatives.get(derivative_id)

    def get_integral(self, integral_id: str) -> Optional[Integral]:
        """Get an integral by ID."""
        return self.integrals.get(integral_id)

    def get_limit(self, limit_id: str) -> Optional[Limit]:
        """Get a limit by ID."""
        return self.limits.get(limit_id)

    def get_series(self, expansion_id: str) -> Optional[SeriesExpansion]:
        """Get a series expansion by ID."""
        return self.series.get(expansion_id)

    def function_count(self) -> int:
        """Return the number of functions."""
        return len(self.functions)

    def derivative_count(self) -> int:
        """Return the number of derivatives."""
        return len(self.derivatives)

    def integral_count(self) -> int:
        """Return the number of integrals."""
        return len(self.integrals)

    def limit_count(self) -> int:
        """Return the number of limits."""
        return len(self.limits)

    def series_count(self) -> int:
        """Return the number of series expansions."""
        return len(self.series)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "functions": {fid: f.to_dict() for fid, f in self.functions.items()},
            "derivatives": {did: d.to_dict() for did, d in self.derivatives.items()},
            "integrals": {iid: i.to_dict() for iid, i in self.integrals.items()},
            "limits": {lid: l.to_dict() for lid, l in self.limits.items()},
            "series": {sid: s.to_dict() for sid, s in self.series.items()},
            "function_count": self.function_count(),
            "derivative_count": self.derivative_count(),
            "integral_count": self.integral_count(),
            "limit_count": self.limit_count(),
            "series_count": self.series_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalculusManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            functions={fid: CalculusFunction.from_dict(f) for fid, f in data.get("functions", {}).items()},
            derivatives={did: Derivative.from_dict(d) for did, d in data.get("derivatives", {}).items()},
            integrals={iid: Integral.from_dict(i) for iid, i in data.get("integrals", {}).items()},
            limits={lid: Limit.from_dict(l) for lid, l in data.get("limits", {}).items()},
            series={sid: SeriesExpansion.from_dict(s) for sid, s in data.get("series", {}).items()},
        )

    def clone(self) -> "CalculusManager":
        return CalculusManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CalculusManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"CalculusManager({self.name}, funcs={self.function_count()}, derivs={self.derivative_count()})"


@dataclass
class CalculusConfig:
    """Calculus engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_derivative_order: int = 1
    default_series_order: int = 5
    max_functions: int = 1000
    enable_symbolic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_derivative_order": self.default_derivative_order,
            "default_series_order": self.default_series_order,
            "max_functions": self.max_functions,
            "enable_symbolic": self.enable_symbolic,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalculusConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_derivative_order=data.get("default_derivative_order", 1),
            default_series_order=data.get("default_series_order", 5),
            max_functions=data.get("max_functions", 1000),
            enable_symbolic=data.get("enable_symbolic", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CalculusConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"CalculusConfig({self.name}, default_deriv_order={self.default_derivative_order})"


__all__ = [
    "CalculusFunction",
    "Derivative",
    "Integral",
    "Limit",
    "SeriesExpansion",
    "CalculusManager",
    "CalculusConfig",
]