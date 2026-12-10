"""
Algebra engine for the thinking engine.

Provides algebra definitions, equations, expressions, polynomial
operations, linear algebra, and algebra configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class AlgebraExpression:
    """A single algebra expression."""

    expression_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    expression: str = ""
    variables: list[str] = field(default_factory=list)
    expression_type: str = "polynomial"  # polynomial, rational, exponential, logarithmic
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression_id": self.expression_id,
            "name": self.name,
            "expression": self.expression,
            "variables": self.variables,
            "expression_type": self.expression_type,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlgebraExpression":
        return cls(
            expression_id=data.get("expression_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            expression=data.get("expression", ""),
            variables=data.get("variables", []),
            expression_type=data.get("expression_type", "polynomial"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def evaluate(self, values: dict[str, float]) -> Optional[float]:
        """Evaluate the expression with given variable values."""
        try:
            expr = self.expression
            for var, val in values.items():
                expr = expr.replace(var, str(val))
            return eval(expr, {"__builtins__": {}}, {})
        except Exception:
            return None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlgebraExpression):
            return NotImplemented
        return self.expression_id == other.expression_id

    def __hash__(self) -> int:
        return hash(self.expression_id)

    def __str__(self) -> str:
        return f"AlgebraExpression({self.name}, {self.expression[:40]}...)"


@dataclass
class AlgebraEquation:
    """A single algebra equation."""

    equation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    left_side: str = ""
    right_side: str = ""
    variables: list[str] = field(default_factory=list)
    equation_type: str = "linear"  # linear, quadratic, polynomial, differential
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "equation_id": self.equation_id,
            "name": self.name,
            "left_side": self.left_side,
            "right_side": self.right_side,
            "variables": self.variables,
            "equation_type": self.equation_type,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlgebraEquation":
        return cls(
            equation_id=data.get("equation_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            left_side=data.get("left_side", ""),
            right_side=data.get("right_side", ""),
            variables=data.get("variables", []),
            equation_type=data.get("equation_type", "linear"),
            enabled=data.get("enabled", True),
        )

    def solve(self, values: dict[str, float]) -> Optional[float]:
        """Solve the equation for given variable values."""
        try:
            left = eval(self.left_side, {"__builtins__": {}}, values)
            right = eval(self.right_side, {"__builtins__": {}}, values)
            return left - right
        except Exception:
            return None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlgebraEquation):
            return NotImplemented
        return self.equation_id == other.equation_id

    def __hash__(self) -> int:
        return hash(self.equation_id)

    def __str__(self) -> str:
        return f"AlgebraEquation({self.name}, {self.left_side} = {self.right_side})"


@dataclass
class Polynomial:
    """A polynomial expression."""

    polynomial_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    coefficients: list[float] = field(default_factory=list)  # [constant, x, x^2, ...]
    variable: str = "x"
    degree: int = 0

    def evaluate(self, x: float) -> float:
        """Evaluate the polynomial at x."""
        result = 0.0
        for i, coeff in enumerate(self.coefficients):
            result += coeff * (x ** i)
        return result

    def derivative(self) -> "Polynomial":
        """Compute the derivative of the polynomial."""
        if len(self.coefficients) <= 1:
            return Polynomial(name=f"{self.name}'", coefficients=[0.0], variable=self.variable)
        deriv_coeffs = [self.coefficients[i] * i for i in range(1, len(self.coefficients))]
        return Polynomial(name=f"{self.name}'", coefficients=deriv_coeffs, variable=self.variable)

    def integral(self, constant: float = 0.0) -> "Polynomial":
        """Compute the integral of the polynomial."""
        integ_coeffs = [constant]
        for i, coeff in enumerate(self.coefficients):
            integ_coeffs.append(coeff / (i + 1))
        return Polynomial(name=f"∫{self.name}", coefficients=integ_coeffs, variable=self.variable)

    @property
    def actual_degree(self) -> int:
        """Return the actual degree of the polynomial."""
        for i in range(len(self.coefficients) - 1, -1, -1):
            if self.coefficients[i] != 0:
                return i
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "polynomial_id": self.polynomial_id,
            "name": self.name,
            "coefficients": self.coefficients,
            "variable": self.variable,
            "degree": self.degree,
            "actual_degree": self.actual_degree,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Polynomial":
        return cls(
            polynomial_id=data.get("polynomial_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            coefficients=data.get("coefficients", []),
            variable=data.get("variable", "x"),
            degree=data.get("degree", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Polynomial):
            return NotImplemented
        return self.polynomial_id == other.polynomial_id

    def __hash__(self) -> int:
        return hash(self.polynomial_id)

    def __str__(self) -> str:
        terms = []
        for i, coeff in enumerate(self.coefficients):
            if coeff == 0:
                continue
            if i == 0:
                terms.append(f"{coeff}")
            elif i == 1:
                terms.append(f"{coeff}x")
            else:
                terms.append(f"{coeff}x^{i}")
        return f"Polynomial({self.name}: {' + '.join(terms) if terms else '0'})"


@dataclass
class Matrix:
    """A matrix for linear algebra."""

    matrix_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    rows: int = 0
    cols: int = 0
    data: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.data and self.rows > 0 and self.cols > 0:
            self.data = [[0.0] * self.cols for _ in range(self.rows)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix_id": self.matrix_id,
            "name": self.name,
            "rows": self.rows,
            "cols": self.cols,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Matrix":
        return cls(
            matrix_id=data.get("matrix_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            rows=data.get("rows", 0),
            cols=data.get("cols", 0),
            data=data.get("data", []),
        )

    def add(self, other: "Matrix") -> Optional["Matrix"]:
        """Add two matrices."""
        if self.rows != other.rows or self.cols != other.cols:
            return None
        result = Matrix(
            name=f"{self.name} + {other.name}",
            rows=self.rows,
            cols=self.cols,
            data=[
                [self.data[i][j] + other.data[i][j] for j in range(self.cols)]
                for i in range(self.rows)
            ],
        )
        return result

    def multiply(self, other: "Matrix") -> Optional["Matrix"]:
        """Multiply two matrices."""
        if self.cols != other.rows:
            return None
        result = Matrix(
            name=f"{self.name} * {other.name}",
            rows=self.rows,
            cols=other.cols,
            data=[
                [
                    sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                    for j in range(other.cols)
                ]
                for i in range(self.rows)
            ],
        )
        return result

    def transpose(self) -> "Matrix":
        """Transpose the matrix."""
        result = Matrix(
            name=f"{self.name}^T",
            rows=self.cols,
            cols=self.rows,
            data=[
                [self.data[i][j] for i in range(self.rows)]
                for j in range(self.cols)
            ],
        )
        return result

    def determinant(self) -> Optional[float]:
        """Compute the determinant of a square matrix."""
        if self.rows != self.cols:
            return None
        n = self.rows
        if n == 1:
            return self.data[0][0]
        if n == 2:
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        det = 0.0
        for j in range(n):
            sub = [
                [self.data[i][k] for k in range(n) if k != j]
                for i in range(1, n)
            ]
            sub_matrix = Matrix(name="sub", rows=n - 1, cols=n - 1, data=sub)
            det += ((-1) ** j) * self.data[0][j] * sub_matrix.determinant()
        return det

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.matrix_id == other.matrix_id

    def __hash__(self) -> int:
        return hash(self.matrix_id)

    def __str__(self) -> str:
        return f"Matrix({self.name}, {self.rows}x{self.cols})"


@dataclass
class AlgebraManager:
    """A manager of algebra expressions, equations, polynomials, and matrices."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    expressions: dict[str, AlgebraExpression] = field(default_factory=dict)
    equations: dict[str, AlgebraEquation] = field(default_factory=dict)
    polynomials: dict[str, Polynomial] = field(default_factory=dict)
    matrices: dict[str, Matrix] = field(default_factory=dict)

    def add_expression(self, expression: AlgebraExpression) -> None:
        """Add an expression."""
        self.expressions[expression.expression_id] = expression

    def add_equation(self, equation: AlgebraEquation) -> None:
        """Add an equation."""
        self.equations[equation.equation_id] = equation

    def add_polynomial(self, polynomial: Polynomial) -> None:
        """Add a polynomial."""
        self.polynomials[polynomial.polynomial_id] = polynomial

    def add_matrix(self, matrix: Matrix) -> None:
        """Add a matrix."""
        self.matrices[matrix.matrix_id] = matrix

    def get_expression(self, expression_id: str) -> Optional[AlgebraExpression]:
        """Get an expression by ID."""
        return self.expressions.get(expression_id)

    def get_equation(self, equation_id: str) -> Optional[AlgebraEquation]:
        """Get an equation by ID."""
        return self.equations.get(equation_id)

    def get_polynomial(self, polynomial_id: str) -> Optional[Polynomial]:
        """Get a polynomial by ID."""
        return self.polynomials.get(polynomial_id)

    def get_matrix(self, matrix_id: str) -> Optional[Matrix]:
        """Get a matrix by ID."""
        return self.matrices.get(matrix_id)

    def expression_count(self) -> int:
        """Return the number of expressions."""
        return len(self.expressions)

    def equation_count(self) -> int:
        """Return the number of equations."""
        return len(self.equations)

    def polynomial_count(self) -> int:
        """Return the number of polynomials."""
        return len(self.polynomials)

    def matrix_count(self) -> int:
        """Return the number of matrices."""
        return len(self.matrices)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "expressions": {eid: e.to_dict() for eid, e in self.expressions.items()},
            "equations": {eid: e.to_dict() for eid, e in self.equations.items()},
            "polynomials": {pid: p.to_dict() for pid, p in self.polynomials.items()},
            "matrices": {mid: m.to_dict() for mid, m in self.matrices.items()},
            "expression_count": self.expression_count(),
            "equation_count": self.equation_count(),
            "polynomial_count": self.polynomial_count(),
            "matrix_count": self.matrix_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlgebraManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            expressions={eid: AlgebraExpression.from_dict(e) for eid, e in data.get("expressions", {}).items()},
            equations={eid: AlgebraEquation.from_dict(e) for eid, e in data.get("equations", {}).items()},
            polynomials={pid: Polynomial.from_dict(p) for pid, p in data.get("polynomials", {}).items()},
            matrices={mid: Matrix.from_dict(m) for mid, m in data.get("matrices", {}).items()},
        )

    def clone(self) -> "AlgebraManager":
        return AlgebraManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlgebraManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"AlgebraManager({self.name}, exprs={self.expression_count()}, eqs={self.equation_count()}, polys={self.polynomial_count()}, mats={self.matrix_count()})"


@dataclass
class AlgebraConfig:
    """Algebra engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_expressions: int = 1000
    max_equations: int = 1000
    max_polynomials: int = 1000
    max_matrices: int = 100

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_expressions": self.max_expressions,
            "max_equations": self.max_equations,
            "max_polynomials": self.max_polynomials,
            "max_matrices": self.max_matrices,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlgebraConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_expressions=data.get("max_expressions", 1000),
            max_equations=data.get("max_equations", 1000),
            max_polynomials=data.get("max_polynomials", 1000),
            max_matrices=data.get("max_matrices", 100),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlgebraConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"AlgebraConfig({self.name}, max_exprs={self.max_expressions})"


__all__ = [
    "AlgebraExpression",
    "AlgebraEquation",
    "Polynomial",
    "Matrix",
    "AlgebraManager",
    "AlgebraConfig",
]