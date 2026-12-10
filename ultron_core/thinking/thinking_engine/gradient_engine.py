"""
Gradient engine for the thinking engine.

Provides gradient definitions, gradient computations, gradient descent,
gradient applications, and gradient configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class GradientDefinition:
    """A single gradient definition."""

    gradient_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    function_expression: str = ""
    variables: list[str] = field(default_factory=list)
    partial_derivatives: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gradient_id": self.gradient_id,
            "name": self.name,
            "function_expression": self.function_expression,
            "variables": self.variables,
            "partial_derivatives": self.partial_derivatives,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GradientDefinition":
        return cls(
            gradient_id=data.get("gradient_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            function_expression=data.get("function_expression", ""),
            variables=data.get("variables", []),
            partial_derivatives=data.get("partial_derivatives", {}),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GradientDefinition):
            return NotImplemented
        return self.gradient_id == other.gradient_id

    def __hash__(self) -> int:
        return hash(self.gradient_id)

    def __str__(self) -> str:
        return f"GradientDefinition({self.name}, vars={len(self.variables)})"


@dataclass
class Gradient:
    """A computed gradient."""

    gradient_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    function_id: str = ""
    point: dict[str, float] = field(default_factory=dict)
    gradient_values: dict[str, float] = field(default_factory=dict)
    magnitude: float = 0.0
    direction: list[float] = field(default_factory=list)
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "gradient_id": self.gradient_id,
            "function_id": self.function_id,
            "point": self.point,
            "gradient_values": self.gradient_values,
            "magnitude": self.magnitude,
            "direction": self.direction,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gradient":
        return cls(
            gradient_id=data.get("gradient_id", str(uuid.uuid4())[:16]),
            function_id=data.get("function_id", ""),
            point=data.get("point", {}),
            gradient_values=data.get("gradient_values", {}),
            magnitude=data.get("magnitude", 0.0),
            direction=data.get("direction", []),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gradient):
            return NotImplemented
        return self.gradient_id == other.gradient_id

    def __hash__(self) -> int:
        return hash(self.gradient_id)

    def __str__(self) -> str:
        return f"Gradient(magnitude={self.magnitude:.4f}, dims={len(self.gradient_values)})"


@dataclass
class GradientDescent:
    """A gradient descent optimizer."""

    descent_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    learning_rate: float = 0.01
    max_iterations: int = 1000
    tolerance: float = 1e-6
    momentum: float = 0.0
    enabled: bool = True

    def optimize(
        self,
        gradient_fn: Callable[[dict[str, float]], dict[str, float]],
        initial_point: dict[str, float],
    ) -> dict[str, Any]:
        """Run gradient descent optimization."""
        point = dict(initial_point)
        velocity = {k: 0.0 for k in point}
        best_point = dict(point)
        best_value = float("inf")
        iterations = 0
        converged = False
        for i in range(self.max_iterations):
            iterations = i + 1
            grads = gradient_fn(point)
            # Update with momentum
            for var in point:
                velocity[var] = self.momentum * velocity[var] - self.learning_rate * grads.get(var, 0.0)
                point[var] += velocity[var]
            # Check convergence
            grad_norm = sum(g ** 2 for g in grads.values()) ** 0.5
            if grad_norm < self.tolerance:
                converged = True
                break
        return {
            "point": point,
            "iterations": iterations,
            "converged": converged,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "descent_id": self.descent_id,
            "name": self.name,
            "learning_rate": self.learning_rate,
            "max_iterations": self.max_iterations,
            "tolerance": self.tolerance,
            "momentum": self.momentum,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GradientDescent":
        return cls(
            descent_id=data.get("descent_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            learning_rate=data.get("learning_rate", 0.01),
            max_iterations=data.get("max_iterations", 1000),
            tolerance=data.get("tolerance", 1e-6),
            momentum=data.get("momentum", 0.0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GradientDescent):
            return NotImplemented
        return self.descent_id == other.descent_id

    def __hash__(self) -> int:
        return hash(self.descent_id)

    def __str__(self) -> str:
        return f"GradientDescent({self.name}, lr={self.learning_rate}, max_iter={self.max_iterations})"


@dataclass
class GradientApplication:
    """A gradient application record."""

    application_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    gradient_id: str = ""
    application_type: str = "update"  # update, normalize, clip
    applied_values: dict[str, float] = field(default_factory=dict)
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "application_id": self.application_id,
            "gradient_id": self.gradient_id,
            "application_type": self.application_type,
            "applied_values": self.applied_values,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GradientApplication":
        return cls(
            application_id=data.get("application_id", str(uuid.uuid4())[:16]),
            gradient_id=data.get("gradient_id", ""),
            application_type=data.get("application_type", "update"),
            applied_values=data.get("applied_values", {}),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GradientApplication):
            return NotImplemented
        return self.application_id == other.application_id

    def __hash__(self) -> int:
        return hash(self.application_id)

    def __str__(self) -> str:
        return f"GradientApplication(type={self.application_type}, success={self.success})"


@dataclass
class GradientManager:
    """A manager of gradients, gradient descent, and applications."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    definitions: dict[str, GradientDefinition] = field(default_factory=dict)
    gradients: dict[str, Gradient] = field(default_factory=dict)
    descents: dict[str, GradientDescent] = field(default_factory=dict)
    applications: dict[str, GradientApplication] = field(default_factory=dict)

    def add_definition(self, definition: GradientDefinition) -> None:
        """Add a gradient definition."""
        self.definitions[definition.gradient_id] = definition

    def add_gradient(self, gradient: Gradient) -> None:
        """Add a gradient."""
        self.gradients[gradient.gradient_id] = gradient

    def add_descent(self, descent: GradientDescent) -> None:
        """Add a gradient descent."""
        self.descents[descent.descent_id] = descent

    def add_application(self, application: GradientApplication) -> None:
        """Add a gradient application."""
        self.applications[application.application_id] = application

    def get_definition(self, gradient_id: str) -> Optional[GradientDefinition]:
        """Get a definition by ID."""
        return self.definitions.get(gradient_id)

    def get_gradient(self, gradient_id: str) -> Optional[Gradient]:
        """Get a gradient by ID."""
        return self.gradients.get(gradient_id)

    def get_descent(self, descent_id: str) -> Optional[GradientDescent]:
        """Get a descent by ID."""
        return self.descents.get(descent_id)

    def get_application(self, application_id: str) -> Optional[GradientApplication]:
        """Get an application by ID."""
        return self.applications.get(application_id)

    def definition_count(self) -> int:
        """Return the number of definitions."""
        return len(self.definitions)

    def gradient_count(self) -> int:
        """Return the number of gradients."""
        return len(self.gradients)

    def descent_count(self) -> int:
        """Return the number of descents."""
        return len(self.descents)

    def application_count(self) -> int:
        """Return the number of applications."""
        return len(self.applications)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "definitions": {gid: d.to_dict() for gid, d in self.definitions.items()},
            "gradients": {gid: g.to_dict() for gid, g in self.gradients.items()},
            "descents": {did: d.to_dict() for did, d in self.descents.items()},
            "applications": {aid: a.to_dict() for aid, a in self.applications.items()},
            "definition_count": self.definition_count(),
            "gradient_count": self.gradient_count(),
            "descent_count": self.descent_count(),
            "application_count": self.application_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GradientManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            definitions={gid: GradientDefinition.from_dict(d) for gid, d in data.get("definitions", {}).items()},
            gradients={gid: Gradient.from_dict(g) for gid, g in data.get("gradients", {}).items()},
            descents={did: GradientDescent.from_dict(d) for did, d in data.get("descents", {}).items()},
            applications={aid: GradientApplication.from_dict(a) for aid, a in data.get("applications", {}).items()},
        )

    def clone(self) -> "GradientManager":
        return GradientManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GradientManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"GradientManager({self.name}, defs={self.definition_count()}, grads={self.gradient_count()})"


@dataclass
class GradientConfig:
    """Gradient engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_learning_rate: float = 0.01
    default_max_iterations: int = 1000
    default_tolerance: float = 1e-6
    default_momentum: float = 0.0
    max_definitions: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_learning_rate": self.default_learning_rate,
            "default_max_iterations": self.default_max_iterations,
            "default_tolerance": self.default_tolerance,
            "default_momentum": self.default_momentum,
            "max_definitions": self.max_definitions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GradientConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_learning_rate=data.get("default_learning_rate", 0.01),
            default_max_iterations=data.get("default_max_iterations", 1000),
            default_tolerance=data.get("default_tolerance", 1e-6),
            default_momentum=data.get("default_momentum", 0.0),
            max_definitions=data.get("max_definitions", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GradientConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"GradientConfig({self.name}, lr={self.default_learning_rate})"


__all__ = [
    "GradientDefinition",
    "Gradient",
    "GradientDescent",
    "GradientApplication",
    "GradientManager",
    "GradientConfig",
]