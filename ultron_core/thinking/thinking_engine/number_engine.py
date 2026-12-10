"""
Number engine for the thinking engine.

Provides number definitions, number operations, number statistics,
number sequence generation, and number configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class NumberDefinition:
    """A single number definition."""

    number_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    value: float = 0.0
    number_type: str = "float"  # int, float, decimal
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    precision: Optional[int] = None
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "number_id": self.number_id,
            "name": self.name,
            "value": self.value,
            "number_type": self.number_type,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "precision": self.precision,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NumberDefinition":
        return cls(
            number_id=data.get("number_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            value=data.get("value", 0.0),
            number_type=data.get("number_type", "float"),
            min_value=data.get("min_value"),
            max_value=data.get("max_value"),
            precision=data.get("precision"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def is_valid(self) -> bool:
        """Check if the number is within constraints."""
        if self.min_value is not None and self.value < self.min_value:
            return False
        if self.max_value is not None and self.value > self.max_value:
            return False
        return True

    def clamp(self) -> float:
        """Clamp the number to [min_value, max_value]."""
        if self.min_value is not None:
            self.value = max(self.min_value, self.value)
        if self.max_value is not None:
            self.value = min(self.max_value, self.value)
        if self.precision is not None:
            self.value = round(self.value, self.precision)
        return self.value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NumberDefinition):
            return NotImplemented
        return self.number_id == other.number_id

    def __hash__(self) -> int:
        return hash(self.number_id)

    def __str__(self) -> str:
        return f"NumberDefinition({self.name}, value={self.value}, valid={self.is_valid()})"


@dataclass
class NumberOperation:
    """A number operation record."""

    operation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    number_id: str = ""
    operation_type: str = "add"  # add, subtract, multiply, divide, power, modulo
    operand: float = 0.0
    result: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "number_id": self.number_id,
            "operation_type": self.operation_type,
            "operand": self.operand,
            "result": self.result,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NumberOperation":
        return cls(
            operation_id=data.get("operation_id", str(uuid.uuid4())[:16]),
            number_id=data.get("number_id", ""),
            operation_type=data.get("operation_type", "add"),
            operand=data.get("operand", 0.0),
            result=data.get("result", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NumberOperation):
            return NotImplemented
        return self.operation_id == other.operation_id

    def __hash__(self) -> int:
        return hash(self.operation_id)

    def __str__(self) -> str:
        return f"NumberOperation({self.operation_type}, operand={self.operand}, result={self.result})"


@dataclass
class NumberSequence:
    """A sequence of numbers."""

    sequence_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    numbers: list[float] = field(default_factory=list)
    sequence_type: str = "arithmetic"  # arithmetic, geometric, fibonacci
    start: float = 0.0
    step: float = 1.0
    count: int = 0

    def generate(self, count: int, start: float = 0.0, step: float = 1.0) -> list[float]:
        """Generate a sequence of numbers."""
        self.start = start
        self.step = step
        self.count = count
        self.numbers = []
        if self.sequence_type == "arithmetic":
            for i in range(count):
                self.numbers.append(start + i * step)
        elif self.sequence_type == "geometric":
            for i in range(count):
                self.numbers.append(start * (step ** i))
        elif self.sequence_type == "fibonacci":
            a, b = start, start + step
            for i in range(count):
                if i == 0:
                    self.numbers.append(a)
                elif i == 1:
                    self.numbers.append(b)
                else:
                    a, b = b, a + b
                    self.numbers.append(b)
        return self.numbers

    def sum(self) -> float:
        """Return the sum of all numbers."""
        return sum(self.numbers)

    def average(self) -> float:
        """Return the average of all numbers."""
        if not self.numbers:
            return 0.0
        return sum(self.numbers) / len(self.numbers)

    def min(self) -> Optional[float]:
        """Return the minimum number."""
        if not self.numbers:
            return None
        return min(self.numbers)

    def max(self) -> Optional[float]:
        """Return the maximum number."""
        if not self.numbers:
            return None
        return max(self.numbers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "name": self.name,
            "numbers": self.numbers,
            "sequence_type": self.sequence_type,
            "start": self.start,
            "step": self.step,
            "count": self.count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NumberSequence":
        return cls(
            sequence_id=data.get("sequence_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            numbers=data.get("numbers", []),
            sequence_type=data.get("sequence_type", "arithmetic"),
            start=data.get("start", 0.0),
            step=data.get("step", 1.0),
            count=data.get("count", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NumberSequence):
            return NotImplemented
        return self.sequence_id == other.sequence_id

    def __hash__(self) -> int:
        return hash(self.sequence_id)

    def __str__(self) -> str:
        return f"NumberSequence({self.name}, type={self.sequence_type}, count={self.count})"


@dataclass
class NumberManager:
    """A manager of numbers and sequences."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    numbers: dict[str, NumberDefinition] = field(default_factory=dict)
    operations: list[NumberOperation] = field(default_factory=list)
    sequences: dict[str, NumberSequence] = field(default_factory=dict)

    def add_number(self, number_def: NumberDefinition) -> None:
        """Add a number to the manager."""
        self.numbers[number_def.number_id] = number_def

    def add_sequence(self, sequence: NumberSequence) -> None:
        """Add a sequence to the manager."""
        self.sequences[sequence.sequence_id] = sequence

    def get_number(self, number_id: str) -> Optional[NumberDefinition]:
        """Get a number by ID."""
        return self.numbers.get(number_id)

    def get_sequence(self, sequence_id: str) -> Optional[NumberSequence]:
        """Get a sequence by ID."""
        return self.sequences.get(sequence_id)

    def operate(self, number_id: str, operation_type: str, operand: float) -> Optional[float]:
        """Perform an operation on a number."""
        number_def = self.numbers.get(number_id)
        if number_def is None:
            return None
        value = number_def.value
        result: float
        if operation_type == "add":
            result = value + operand
        elif operation_type == "subtract":
            result = value - operand
        elif operation_type == "multiply":
            result = value * operand
        elif operation_type == "divide":
            if operand == 0:
                return None
            result = value / operand
        elif operation_type == "power":
            result = value ** operand
        elif operation_type == "modulo":
            if operand == 0:
                return None
            result = value % operand
        else:
            return None
        number_def.value = result
        if not number_def.is_valid():
            number_def.clamp()
        operation = NumberOperation(
            number_id=number_id,
            operation_type=operation_type,
            operand=operand,
            result=result,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.operations.append(operation)
        return result

    def number_count(self) -> int:
        """Return the number of numbers."""
        return len(self.numbers)

    def operation_count(self) -> int:
        """Return the number of operations."""
        return len(self.operations)

    def sequence_count(self) -> int:
        """Return the number of sequences."""
        return len(self.sequences)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "numbers": {nid: n.to_dict() for nid, n in self.numbers.items()},
            "operations": [o.to_dict() for o in self.operations],
            "sequences": {sid: s.to_dict() for sid, s in self.sequences.items()},
            "number_count": self.number_count(),
            "operation_count": self.operation_count(),
            "sequence_count": self.sequence_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NumberManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            numbers={nid: NumberDefinition.from_dict(n) for nid, n in data.get("numbers", {}).items()},
            operations=[NumberOperation.from_dict(o) for o in data.get("operations", [])],
            sequences={sid: NumberSequence.from_dict(s) for sid, s in data.get("sequences", {}).items()},
        )

    def clone(self) -> "NumberManager":
        return NumberManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NumberManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"NumberManager({self.name}, numbers={self.number_count()}, ops={self.operation_count()})"


@dataclass
class NumberConfig:
    """Number engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_numbers: int = 1000
    default_precision: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_numbers": self.max_numbers,
            "default_precision": self.default_precision,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NumberConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_numbers=data.get("max_numbers", 1000),
            default_precision=data.get("default_precision"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NumberConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"NumberConfig({self.name}, max_numbers={self.max_numbers})"


__all__ = [
    "NumberDefinition",
    "NumberOperation",
    "NumberSequence",
    "NumberManager",
    "NumberConfig",
]