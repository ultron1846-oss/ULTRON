"""
Boolean engine for the thinking engine.

Provides boolean definitions, boolean operations, boolean expressions,
boolean logic, and boolean configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class BooleanDefinition:
    """A single boolean definition."""

    boolean_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    value: bool = False
    default_value: bool = False
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "boolean_id": self.boolean_id,
            "name": self.name,
            "value": self.value,
            "default_value": self.default_value,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BooleanDefinition":
        return cls(
            boolean_id=data.get("boolean_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            value=data.get("value", False),
            default_value=data.get("default_value", False),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def toggle(self) -> bool:
        """Toggle the boolean value."""
        self.value = not self.value
        return self.value

    def set_value(self, value: bool) -> None:
        """Set the boolean value."""
        self.value = value

    def reset(self) -> None:
        """Reset to default value."""
        self.value = self.default_value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BooleanDefinition):
            return NotImplemented
        return self.boolean_id == other.boolean_id

    def __hash__(self) -> int:
        return hash(self.boolean_id)

    def __str__(self) -> str:
        return f"BooleanDefinition({self.name}, value={self.value})"


@dataclass
class BooleanOperation:
    """A boolean operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    boolean_id: str = ""
    operation_type: str = "not"  # and, or, not, xor, nand, nor
    operand: bool = False
    result: bool = False
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "boolean_id": self.boolean_id,
            "operation_type": self.operation_type,
            "operand": self.operand,
            "result": self.result,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BooleanOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            boolean_id=data.get("boolean_id", ""),
            operation_type=data.get("operation_type", "not"),
            operand=data.get("operand", False),
            result=data.get("result", False),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BooleanOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"BooleanOperation({self.operation_type}, operand={self.operand}, result={self.result})"


@dataclass
class BooleanExpression:
    """A boolean expression with variables and operators."""

    expression_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    expression: str = ""
    variables: dict[str, bool] = field(default_factory=dict)
    operators: list[str] = field(default_factory=list)
    enabled: bool = True

    def evaluate(self) -> bool:
        """Evaluate the boolean expression."""
        if not self.enabled:
            return False
        # Simple evaluation: replace variables with values and evaluate
        expr = self.expression
        for var, val in self.variables.items():
            expr = expr.replace(var, str(val).lower())
        # Replace operators
        expr = expr.replace("AND", "and").replace("OR", "or").replace("NOT", "not")
        try:
            return bool(eval(expr, {"__builtins__": {}}, {}))
        except Exception:
            return False

    def add_variable(self, name: str, value: bool) -> None:
        """Add a variable to the expression."""
        self.variables[name] = value

    def add_operator(self, operator: str) -> None:
        """Add an operator to the expression."""
        self.operators.append(operator)

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression_id": self.expression_id,
            "name": self.name,
            "expression": self.expression,
            "variables": self.variables,
            "operators": self.operators,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BooleanExpression":
        return cls(
            expression_id=data.get("expression_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            expression=data.get("expression", ""),
            variables=data.get("variables", {}),
            operators=data.get("operators", []),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BooleanExpression):
            return NotImplemented
        return self.expression_id == other.expression_id

    def __hash__(self) -> int:
        return hash(self.expression_id)

    def __str__(self) -> str:
        return f"BooleanExpression({self.name}, expr={self.expression[:40]}...)"


@dataclass
class BooleanLogic:
    """Boolean logic operations."""

    logic_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    truth_table: dict[str, bool] = field(default_factory=dict)
    enabled: bool = True

    def and_op(self, a: bool, b: bool) -> bool:
        """Logical AND."""
        return a and b

    def or_op(self, a: bool, b: bool) -> bool:
        """Logical OR."""
        return a or b

    def not_op(self, a: bool) -> bool:
        """Logical NOT."""
        return not a

    def xor_op(self, a: bool, b: bool) -> bool:
        """Logical XOR."""
        return a != b

    def nand_op(self, a: bool, b: bool) -> bool:
        """Logical NAND."""
        return not (a and b)

    def nor_op(self, a: bool, b: bool) -> bool:
        """Logical NOR."""
        return not (a or b)

    def evaluate(self, operation: str, a: bool, b: Optional[bool] = None) -> bool:
        """Evaluate a boolean operation."""
        if not self.enabled:
            return False
        ops = {
            "and": self.and_op,
            "or": self.or_op,
            "not": self.not_op,
            "xor": self.xor_op,
            "nand": self.nand_op,
            "nor": self.nor_op,
        }
        if operation not in ops:
            return False
        if operation == "not":
            return ops[operation](a)
        if b is None:
            return False
        return ops[operation](a, b)

    def to_dict(self) -> dict[str, Any]:
        return {
            "logic_id": self.logic_id,
            "name": self.name,
            "truth_table": self.truth_table,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BooleanLogic":
        return cls(
            logic_id=data.get("logic_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            truth_table=data.get("truth_table", {}),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BooleanLogic):
            return NotImplemented
        return self.logic_id == other.logic_id

    def __hash__(self) -> int:
        return hash(self.logic_id)

    def __str__(self) -> str:
        return f"BooleanLogic({self.name}, enabled={self.enabled})"


@dataclass
class BooleanManager:
    """A manager of booleans and logic."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    booleans: dict[str, BooleanDefinition] = field(default_factory=dict)
    operations: list[BooleanOperation] = field(default_factory=list)
    expressions: dict[str, BooleanExpression] = field(default_factory=dict)
    logic: BooleanLogic = field(default_factory=BooleanLogic)

    def add_boolean(self, boolean_def: BooleanDefinition) -> None:
        """Add a boolean to the manager."""
        self.booleans[boolean_def.boolean_id] = boolean_def

    def add_expression(self, expression: BooleanExpression) -> None:
        """Add an expression to the manager."""
        self.expressions[expression.expression_id] = expression

    def get_boolean(self, boolean_id: str) -> Optional[BooleanDefinition]:
        """Get a boolean by ID."""
        return self.booleans.get(boolean_id)

    def get_expression(self, expression_id: str) -> Optional[BooleanExpression]:
        """Get an expression by ID."""
        return self.expressions.get(expression_id)

    def operate(self, boolean_id: str, operation_type: str, operand: bool = False) -> Optional[bool]:
        """Perform an operation on a boolean."""
        boolean_def = self.booleans.get(boolean_id)
        if boolean_def is None:
            return None
        value = boolean_def.value
        result: bool
        if operation_type == "not":
            result = not value
        elif operation_type == "and":
            result = value and operand
        elif operation_type == "or":
            result = value or operand
        elif operation_type == "xor":
            result = value != operand
        elif operation_type == "nand":
            result = not (value and operand)
        elif operation_type == "nor":
            result = not (value or operand)
        else:
            return None
        boolean_def.value = result
        operation = BooleanOperation(
            boolean_id=boolean_id,
            operation_type=operation_type,
            operand=operand,
            result=result,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.operations.append(operation)
        return result

    def evaluate_expression(self, expression_id: str) -> Optional[bool]:
        """Evaluate a boolean expression."""
        expression = self.expressions.get(expression_id)
        if expression is None:
            return None
        return expression.evaluate()

    def boolean_count(self) -> int:
        """Return the number of booleans."""
        return len(self.booleans)

    def expression_count(self) -> int:
        """Return the number of expressions."""
        return len(self.expressions)

    def operation_count(self) -> int:
        """Return the number of operations."""
        return len(self.operations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "booleans": {bid: b.to_dict() for bid, b in self.booleans.items()},
            "operations": [o.to_dict() for o in self.operations],
            "expressions": {eid: e.to_dict() for eid, e in self.expressions.items()},
            "logic": self.logic.to_dict(),
            "boolean_count": self.boolean_count(),
            "expression_count": self.expression_count(),
            "operation_count": self.operation_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BooleanManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            booleans={bid: BooleanDefinition.from_dict(b) for bid, b in data.get("booleans", {}).items()},
            operations=[BooleanOperation.from_dict(o) for o in data.get("operations", [])],
            expressions={eid: BooleanExpression.from_dict(e) for eid, e in data.get("expressions", {}).items()},
            logic=BooleanLogic.from_dict(data.get("logic", {})),
        )

    def clone(self) -> "BooleanManager":
        return BooleanManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BooleanManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"BooleanManager({self.name}, booleans={self.boolean_count()}, exprs={self.expression_count()})"


@dataclass
class BooleanConfig:
    """Boolean engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_booleans: int = 1000
    enable_short_circuit: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_booleans": self.max_booleans,
            "enable_short_circuit": self.enable_short_circuit,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BooleanConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_booleans=data.get("max_booleans", 1000),
            enable_short_circuit=data.get("enable_short_circuit", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BooleanConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"BooleanConfig({self.name}, max_booleans={self.max_booleans})"


__all__ = [
    "BooleanDefinition",
    "BooleanOperation",
    "BooleanExpression",
    "BooleanLogic",
    "BooleanManager",
    "BooleanConfig",
]