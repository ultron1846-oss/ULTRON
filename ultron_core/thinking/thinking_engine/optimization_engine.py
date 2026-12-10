"""
Optimization engine for the thinking engine.

Provides optimization definitions, optimization problems, objective
functions, constraints, optimization results, and optimization configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class OptimizationProblem:
    """A single optimization problem definition."""

    problem_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    objective_type: str = "minimize"  # minimize, maximize
    decision_variables: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "name": self.name,
            "objective_type": self.objective_type,
            "decision_variables": self.decision_variables,
            "constraints": self.constraints,
            "bounds": {k: list(v) for k, v in self.bounds.items()},
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OptimizationProblem":
        return cls(
            problem_id=data.get("problem_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            objective_type=data.get("objective_type", "minimize"),
            decision_variables=data.get("decision_variables", []),
            constraints=data.get("constraints", []),
            bounds={k: tuple(v) for k, v in data.get("bounds", {}).items()},
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OptimizationProblem):
            return NotImplemented
        return self.problem_id == other.problem_id

    def __hash__(self) -> int:
        return hash(self.problem_id)

    def __str__(self) -> str:
        return f"OptimizationProblem({self.name}, type={self.objective_type}, vars={len(self.decision_variables)})"


@dataclass
class ObjectiveFunction:
    """An objective function for optimization."""

    objective_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    expression: str = ""
    variables: list[str] = field(default_factory=list)
    function_type: str = "linear"  # linear, quadratic, nonlinear
    enabled: bool = True

    def evaluate(self, values: dict[str, float]) -> Optional[float]:
        """Evaluate the objective function."""
        try:
            expr = self.expression
            for var, val in values.items():
                expr = expr.replace(var, str(val))
            return eval(expr, {"__builtins__": {}}, {})
        except Exception:
            return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective_id": self.objective_id,
            "name": self.name,
            "expression": self.expression,
            "variables": self.variables,
            "function_type": self.function_type,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObjectiveFunction":
        return cls(
            objective_id=data.get("objective_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            expression=data.get("expression", ""),
            variables=data.get("variables", []),
            function_type=data.get("function_type", "linear"),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ObjectiveFunction):
            return NotImplemented
        return self.objective_id == other.objective_id

    def __hash__(self) -> int:
        return hash(self.objective_id)

    def __str__(self) -> str:
        return f"ObjectiveFunction({self.name}, type={self.function_type})"


@dataclass
class Constraint:
    """A constraint for optimization."""

    constraint_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    expression: str = ""
    constraint_type: str = "inequality"  # inequality, equality
    operator: str = "<="  # <=, >=, ==
    variables: list[str] = field(default_factory=list)
    enabled: bool = True

    def is_satisfied(self, values: dict[str, float]) -> bool:
        """Check if the constraint is satisfied."""
        try:
            lhs = eval(self.expression, {"__builtins__": {}}, values)
            if self.operator == "<=":
                return lhs <= 0
            elif self.operator == ">=":
                return lhs >= 0
            elif self.operator == "==":
                return abs(lhs) < 1e-10
            return False
        except Exception:
            return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "name": self.name,
            "expression": self.expression,
            "constraint_type": self.constraint_type,
            "operator": self.operator,
            "variables": self.variables,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Constraint":
        return cls(
            constraint_id=data.get("constraint_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            expression=data.get("expression", ""),
            constraint_type=data.get("constraint_type", "inequality"),
            operator=data.get("operator", "<="),
            variables=data.get("variables", []),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Constraint):
            return NotImplemented
        return self.constraint_id == other.constraint_id

    def __hash__(self) -> int:
        return hash(self.constraint_id)

    def __str__(self) -> str:
        return f"Constraint({self.name}, {self.constraint_type}, op={self.operator})"


@dataclass
class OptimizationResult:
    """An optimization result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    problem_id: str = ""
    algorithm: str = ""
    optimal_values: dict[str, float] = field(default_factory=dict)
    optimal_objective: float = 0.0
    iterations: int = 0
    converged: bool = False
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "problem_id": self.problem_id,
            "algorithm": self.algorithm,
            "optimal_values": self.optimal_values,
            "optimal_objective": self.optimal_objective,
            "iterations": self.iterations,
            "converged": self.converged,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OptimizationResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            problem_id=data.get("problem_id", ""),
            algorithm=data.get("algorithm", ""),
            optimal_values=data.get("optimal_values", {}),
            optimal_objective=data.get("optimal_objective", 0.0),
            iterations=data.get("iterations", 0),
            converged=data.get("converged", False),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OptimizationResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"OptimizationResult(algo={self.algorithm}, obj={self.optimal_objective:.4f}, converged={self.converged})"


@dataclass
class OptimizationAlgorithm:
    """An optimization algorithm definition."""

    algorithm_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    algorithm_type: str = "gradient_descent"  # gradient_descent, newton, simplex, genetic
    learning_rate: float = 0.01
    max_iterations: int = 1000
    tolerance: float = 1e-6
    enabled: bool = True

    def optimize(
        self,
        objective: ObjectiveFunction,
        constraints: list[Constraint],
        initial_values: dict[str, float],
    ) -> Optional[OptimizationResult]:
        """Run the optimization algorithm."""
        start_time = time.time()
        values = dict(initial_values)
        best_objective = objective.evaluate(values)
        if best_objective is None:
            return None
        iterations = 0
        for i in range(self.max_iterations):
            iterations = i + 1
            # Simple gradient descent step
            improved = False
            for var in values:
                for direction in [1, -1]:
                    test_values = dict(values)
                    test_values[var] += direction * self.learning_rate
                    test_obj = objective.evaluate(test_values)
                    if test_obj is not None:
                        if self._is_better(test_obj, best_objective):
                            all_ok = all(c.is_satisfied(test_values) for c in constraints)
                            if all_ok:
                                values = test_values
                                best_objective = test_obj
                                improved = True
                                break
            if not improved:
                break
            if abs(best_objective) < self.tolerance:
                break
        duration_ms = (time.time() - start_time) * 1000.0
        return OptimizationResult(
            problem_id="",
            algorithm=self.name,
            optimal_values=values,
            optimal_objective=best_objective,
            iterations=iterations,
            converged=abs(best_objective) < self.tolerance,
            duration_ms=duration_ms,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def _is_better(self, new_val: float, current_val: float) -> bool:
        """Check if new value is better than current."""
        return new_val < current_val  # For minimization

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "name": self.name,
            "algorithm_type": self.algorithm_type,
            "learning_rate": self.learning_rate,
            "max_iterations": self.max_iterations,
            "tolerance": self.tolerance,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OptimizationAlgorithm":
        return cls(
            algorithm_id=data.get("algorithm_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            algorithm_type=data.get("algorithm_type", "gradient_descent"),
            learning_rate=data.get("learning_rate", 0.01),
            max_iterations=data.get("max_iterations", 1000),
            tolerance=data.get("tolerance", 1e-6),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OptimizationAlgorithm):
            return NotImplemented
        return self.algorithm_id == other.algorithm_id

    def __hash__(self) -> int:
        return hash(self.algorithm_id)

    def __str__(self) -> str:
        return f"OptimizationAlgorithm({self.name}, type={self.algorithm_type}, lr={self.learning_rate})"


@dataclass
class OptimizationManager:
    """A manager of optimization problems, objectives, constraints, algorithms, and results."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    problems: dict[str, OptimizationProblem] = field(default_factory=dict)
    objectives: dict[str, ObjectiveFunction] = field(default_factory=dict)
    constraints: dict[str, Constraint] = field(default_factory=dict)
    algorithms: dict[str, OptimizationAlgorithm] = field(default_factory=dict)
    results: dict[str, OptimizationResult] = field(default_factory=dict)

    def add_problem(self, problem: OptimizationProblem) -> None:
        """Add an optimization problem."""
        self.problems[problem.problem_id] = problem

    def add_objective(self, objective: ObjectiveFunction) -> None:
        """Add an objective function."""
        self.objectives[objective.objective_id] = objective

    def add_constraint(self, constraint: Constraint) -> None:
        """Add a constraint."""
        self.constraints[constraint.constraint_id] = constraint

    def add_algorithm(self, algorithm: OptimizationAlgorithm) -> None:
        """Add an algorithm."""
        self.algorithms[algorithm.algorithm_id] = algorithm

    def add_result(self, result: OptimizationResult) -> None:
        """Add an optimization result."""
        self.results[result.result_id] = result

    def get_problem(self, problem_id: str) -> Optional[OptimizationProblem]:
        """Get a problem by ID."""
        return self.problems.get(problem_id)

    def get_objective(self, objective_id: str) -> Optional[ObjectiveFunction]:
        """Get an objective by ID."""
        return self.objectives.get(objective_id)

    def get_constraint(self, constraint_id: str) -> Optional[Constraint]:
        """Get a constraint by ID."""
        return self.constraints.get(constraint_id)

    def get_algorithm(self, algorithm_id: str) -> Optional[OptimizationAlgorithm]:
        """Get an algorithm by ID."""
        return self.algorithms.get(algorithm_id)

    def get_result(self, result_id: str) -> Optional[OptimizationResult]:
        """Get a result by ID."""
        return self.results.get(result_id)

    def problem_count(self) -> int:
        """Return the number of problems."""
        return len(self.problems)

    def objective_count(self) -> int:
        """Return the number of objectives."""
        return len(self.objectives)

    def constraint_count(self) -> int:
        """Return the number of constraints."""
        return len(self.constraints)

    def algorithm_count(self) -> int:
        """Return the number of algorithms."""
        return len(self.algorithms)

    def result_count(self) -> int:
        """Return the number of results."""
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "problems": {pid: p.to_dict() for pid, p in self.problems.items()},
            "objectives": {oid: o.to_dict() for oid, o in self.objectives.items()},
            "constraints": {cid: c.to_dict() for cid, c in self.constraints.items()},
            "algorithms": {aid: a.to_dict() for aid, a in self.algorithms.items()},
            "results": {rid: r.to_dict() for rid, r in self.results.items()},
            "problem_count": self.problem_count(),
            "objective_count": self.objective_count(),
            "constraint_count": self.constraint_count(),
            "algorithm_count": self.algorithm_count(),
            "result_count": self.result_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OptimizationManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            problems={pid: OptimizationProblem.from_dict(p) for pid, p in data.get("problems", {}).items()},
            objectives={oid: ObjectiveFunction.from_dict(o) for oid, o in data.get("objectives", {}).items()},
            constraints={cid: Constraint.from_dict(c) for cid, c in data.get("constraints", {}).items()},
            algorithms={aid: OptimizationAlgorithm.from_dict(a) for aid, a in data.get("algorithms", {}).items()},
            results={rid: OptimizationResult.from_dict(r) for rid, r in data.get("results", {}).items()},
        )

    def clone(self) -> "OptimizationManager":
        return OptimizationManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OptimizationManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"OptimizationManager({self.name}, problems={self.problem_count()}, algos={self.algorithm_count()})"


@dataclass
class OptimizationConfig:
    """Optimization engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_max_iterations: int = 1000
    default_tolerance: float = 1e-6
    default_learning_rate: float = 0.01
    max_problems: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_max_iterations": self.default_max_iterations,
            "default_tolerance": self.default_tolerance,
            "default_learning_rate": self.default_learning_rate,
            "max_problems": self.max_problems,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OptimizationConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_max_iterations=data.get("default_max_iterations", 1000),
            default_tolerance=data.get("default_tolerance", 1e-6),
            default_learning_rate=data.get("default_learning_rate", 0.01),
            max_problems=data.get("max_problems", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OptimizationConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"OptimizationConfig({self.name}, max_iters={self.default_max_iterations})"


__all__ = [
    "OptimizationProblem",
    "ObjectiveFunction",
    "Constraint",
    "OptimizationResult",
    "OptimizationAlgorithm",
    "OptimizationManager",
    "OptimizationConfig",
]