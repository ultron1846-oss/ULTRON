"""
Linear algebra engine for the thinking engine.

Provides linear algebra definitions, vectors, matrices, decompositions,
linear systems, and linear algebra configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class Vector:
    """A mathematical vector."""

    vector_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    components: list[float] = field(default_factory=list)
    dimension: int = 0

    def __post_init__(self) -> None:
        self.dimension = len(self.components)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vector_id": self.vector_id,
            "name": self.name,
            "components": self.components,
            "dimension": self.dimension,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Vector":
        return cls(
            vector_id=data.get("vector_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            components=data.get("components", []),
        )

    def add(self, other: "Vector") -> Optional["Vector"]:
        """Add two vectors."""
        if self.dimension != other.dimension:
            return None
        return Vector(
            name=f"{self.name} + {other.name}",
            components=[a + b for a, b in zip(self.components, other.components)],
        )

    def subtract(self, other: "Vector") -> Optional["Vector"]:
        """Subtract two vectors."""
        if self.dimension != other.dimension:
            return None
        return Vector(
            name=f"{self.name} - {other.name}",
            components=[a - b for a, b in zip(self.components, other.components)],
        )

    def dot_product(self, other: "Vector") -> Optional[float]:
        """Compute the dot product of two vectors."""
        if self.dimension != other.dimension:
            return None
        return sum(a * b for a, b in zip(self.components, other.components))

    def cross_product(self, other: "Vector") -> Optional["Vector"]:
        """Compute the cross product of two 3D vectors."""
        if self.dimension != 3 or other.dimension != 3:
            return None
        a = self.components
        b = other.components
        return Vector(
            name=f"{self.name} x {other.name}",
            components=[
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ],
        )

    def magnitude(self) -> float:
        """Return the magnitude (norm) of the vector."""
        return sum(c ** 2 for c in self.components) ** 0.5

    def normalize(self) -> Optional["Vector"]:
        """Return a normalized version of the vector."""
        mag = self.magnitude()
        if mag == 0:
            return None
        return Vector(
            name=f"{self.name}_normalized",
            components=[c / mag for c in self.components],
        )

    def scalar_multiply(self, scalar: float) -> "Vector":
        """Multiply the vector by a scalar."""
        return Vector(
            name=f"{scalar} * {self.name}",
            components=[c * scalar for c in self.components],
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vector):
            return NotImplemented
        return self.vector_id == other.vector_id

    def __hash__(self) -> int:
        return hash(self.vector_id)

    def __str__(self) -> str:
        return f"Vector({self.name}, dim={self.dimension})"


@dataclass
class LinearSystem:
    """A system of linear equations."""

    system_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    coefficient_matrix: list[list[float]] = field(default_factory=list)
    constants: list[float] = field(default_factory=list)
    variables: list[str] = field(default_factory=list)
    solution: Optional[list[float]] = None
    solved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_id": self.system_id,
            "name": self.name,
            "coefficient_matrix": self.coefficient_matrix,
            "constants": self.constants,
            "variables": self.variables,
            "solution": self.solution,
            "solved": self.solved,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearSystem":
        return cls(
            system_id=data.get("system_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            coefficient_matrix=data.get("coefficient_matrix", []),
            constants=data.get("constants", []),
            variables=data.get("variables", []),
            solution=data.get("solution"),
            solved=data.get("solved", False),
        )

    def solve_gaussian(self) -> Optional[list[float]]:
        """Solve the system using Gaussian elimination."""
        n = len(self.constants)
        if n == 0:
            return None
        # Augmented matrix
        aug = [row[:] + [self.constants[i]] for i, row in enumerate(self.coefficient_matrix)]
        # Forward elimination
        for col in range(n):
            # Find pivot
            max_row = col
            for row in range(col + 1, n):
                if abs(aug[row][col]) > abs(aug[max_row][col]):
                    max_row = row
            if abs(aug[max_row][col]) < 1e-10:
                continue
            aug[col], aug[max_row] = aug[max_row], aug[col]
            # Eliminate below
            for row in range(col + 1, n):
                factor = aug[row][col] / aug[col][col]
                for k in range(col, n + 1):
                    aug[row][k] -= factor * aug[col][k]
        # Back substitution
        solution = [0.0] * n
        for i in range(n - 1, -1, -1):
            solution[i] = aug[i][n]
            for j in range(i + 1, n):
                solution[i] -= aug[i][j] * solution[j]
            if abs(aug[i][i]) > 1e-10:
                solution[i] /= aug[i][i]
        self.solution = solution
        self.solved = True
        return solution

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LinearSystem):
            return NotImplemented
        return self.system_id == other.system_id

    def __hash__(self) -> int:
        return hash(self.system_id)

    def __str__(self) -> str:
        return f"LinearSystem({self.name}, {len(self.variables)} vars, solved={self.solved})"


@dataclass
class MatrixDecomposition:
    """A matrix decomposition result."""

    decomposition_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    matrix_id: str = ""
    decomposition_type: str = "lu"  # lu, qr, svd, cholesky
    factors: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decomposition_id": self.decomposition_id,
            "matrix_id": self.matrix_id,
            "decomposition_type": self.decomposition_type,
            "factors": {k: str(v) for k, v in self.factors.items()},
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MatrixDecomposition":
        return cls(
            decomposition_id=data.get("decomposition_id", str(uuid.uuid4())[:16]),
            matrix_id=data.get("matrix_id", ""),
            decomposition_type=data.get("decomposition_type", "lu"),
            factors=data.get("factors", {}),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MatrixDecomposition):
            return NotImplemented
        return self.decomposition_id == other.decomposition_id

    def __hash__(self) -> int:
        return hash(self.decomposition_id)

    def __str__(self) -> str:
        return f"MatrixDecomposition(type={self.decomposition_type}, success={self.success})"


@dataclass
class LinearAlgebraManager:
    """A manager of vectors, linear systems, and decompositions."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    vectors: dict[str, Vector] = field(default_factory=dict)
    systems: dict[str, LinearSystem] = field(default_factory=dict)
    decompositions: dict[str, MatrixDecomposition] = field(default_factory=dict)

    def add_vector(self, vector: Vector) -> None:
        """Add a vector."""
        self.vectors[vector.vector_id] = vector

    def add_system(self, system: LinearSystem) -> None:
        """Add a linear system."""
        self.systems[system.system_id] = system

    def add_decomposition(self, decomp: MatrixDecomposition) -> None:
        """Add a decomposition."""
        self.decompositions[decomp.decomposition_id] = decomp

    def get_vector(self, vector_id: str) -> Optional[Vector]:
        """Get a vector by ID."""
        return self.vectors.get(vector_id)

    def get_system(self, system_id: str) -> Optional[LinearSystem]:
        """Get a linear system by ID."""
        return self.systems.get(system_id)

    def get_decomposition(self, decomp_id: str) -> Optional[MatrixDecomposition]:
        """Get a decomposition by ID."""
        return self.decompositions.get(decomp_id)

    def vector_count(self) -> int:
        """Return the number of vectors."""
        return len(self.vectors)

    def system_count(self) -> int:
        """Return the number of linear systems."""
        return len(self.systems)

    def decomposition_count(self) -> int:
        """Return the number of decompositions."""
        return len(self.decompositions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "vectors": {vid: v.to_dict() for vid, v in self.vectors.items()},
            "systems": {sid: s.to_dict() for sid, s in self.systems.items()},
            "decompositions": {did: d.to_dict() for did, d in self.decompositions.items()},
            "vector_count": self.vector_count(),
            "system_count": self.system_count(),
            "decomposition_count": self.decomposition_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearAlgebraManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            vectors={vid: Vector.from_dict(v) for vid, v in data.get("vectors", {}).items()},
            systems={sid: LinearSystem.from_dict(s) for sid, s in data.get("systems", {}).items()},
            decompositions={did: MatrixDecomposition.from_dict(d) for did, d in data.get("decompositions", {}).items()},
        )

    def clone(self) -> "LinearAlgebraManager":
        return LinearAlgebraManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LinearAlgebraManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"LinearAlgebraManager({self.name}, vecs={self.vector_count()}, systems={self.system_count()})"


@dataclass
class LinearAlgebraConfig:
    """Linear algebra engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_vectors: int = 1000
    max_systems: int = 500
    max_decompositions: int = 500
    gaussian_tolerance: float = 1e-10

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_vectors": self.max_vectors,
            "max_systems": self.max_systems,
            "max_decompositions": self.max_decompositions,
            "gaussian_tolerance": self.gaussian_tolerance,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearAlgebraConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_vectors=data.get("max_vectors", 1000),
            max_systems=data.get("max_systems", 500),
            max_decompositions=data.get("max_decompositions", 500),
            gaussian_tolerance=data.get("gaussian_tolerance", 1e-10),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LinearAlgebraConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"LinearAlgebraConfig({self.name}, max_vectors={self.max_vectors})"


__all__ = [
    "Vector",
    "LinearSystem",
    "MatrixDecomposition",
    "LinearAlgebraManager",
    "LinearAlgebraConfig",
]