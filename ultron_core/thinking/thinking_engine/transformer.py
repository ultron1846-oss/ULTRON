"""
Transformer engine for the thinking engine.

Provides transformer definitions, transformation rules, transformation
pipelines, and transformation results with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import uuid


@dataclass
class TransformationRule:
    """A single transformation rule."""

    rule_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    input_type: str = "text"
    output_type: str = "text"
    handler: Optional[Callable] = None
    enabled: bool = True
    priority: int = 0

    def apply(self, data: Any) -> Any:
        """Apply the transformation rule to data."""
        if not self.enabled:
            return data
        if self.handler is not None:
            return self.handler(data)
        return data

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "input_type": self.input_type,
            "output_type": self.output_type,
            "enabled": self.enabled,
            "priority": self.priority,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransformationRule":
        return cls(
            rule_id=data.get("rule_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            input_type=data.get("input_type", "text"),
            output_type=data.get("output_type", "text"),
            enabled=data.get("enabled", True),
            priority=data.get("priority", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TransformationRule):
            return NotImplemented
        return self.rule_id == other.rule_id

    def __hash__(self) -> int:
        return hash(self.rule_id)

    def __str__(self) -> str:
        return f"TransformationRule({self.name}, {self.input_type}->{self.output_type})"


@dataclass
class TransformationPipeline:
    """A pipeline of transformation rules."""

    pipeline_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    rules: list[TransformationRule] = field(default_factory=list)

    def add_rule(self, rule: TransformationRule) -> None:
        """Add a rule to the pipeline."""
        self.rules.append(rule)

    def remove_rule(self, rule_id: str) -> bool:
        """Remove a rule by ID. Returns True if removed."""
        for i, rule in enumerate(self.rules):
            if rule.rule_id == rule_id:
                del self.rules[i]
                return True
        return False

    def execute(self, data: Any) -> Any:
        """Execute all rules in the pipeline."""
        ordered = sorted(self.rules, key=lambda r: r.priority)
        result = data
        for rule in ordered:
            result = rule.apply(result)
        return result

    def rule_count(self) -> int:
        """Return the number of rules."""
        return len(self.rules)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_id": self.pipeline_id,
            "name": self.name,
            "rules": [r.to_dict() for r in self.rules],
            "rule_count": self.rule_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransformationPipeline":
        return cls(
            pipeline_id=data.get("pipeline_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            rules=[TransformationRule.from_dict(r) for r in data.get("rules", [])],
        )

    def clone(self) -> "TransformationPipeline":
        return TransformationPipeline.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TransformationPipeline):
            return NotImplemented
        return self.pipeline_id == other.pipeline_id

    def __hash__(self) -> int:
        return hash(self.pipeline_id)

    def __str__(self) -> str:
        return f"TransformationPipeline({self.name}, rules={self.rule_count()})"


@dataclass
class TransformationResult:
    """Result of a transformation."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    input_type: str = ""
    output_type: str = ""
    original_data: Any = None
    transformed_data: Any = None
    rules_applied: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "input_type": self.input_type,
            "output_type": self.output_type,
            "original_data": str(self.original_data) if self.original_data is not None else None,
            "transformed_data": str(self.transformed_data) if self.transformed_data is not None else None,
            "rules_applied": self.rules_applied,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransformationResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            input_type=data.get("input_type", ""),
            output_type=data.get("output_type", ""),
            original_data=data.get("original_data"),
            transformed_data=data.get("transformed_data"),
            rules_applied=data.get("rules_applied", []),
            duration_ms=data.get("duration_ms", 0.0),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TransformationResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"TransformationResult({self.input_type}->{self.output_type}, success={self.success})"


__all__ = [
    "TransformationRule",
    "TransformationPipeline",
    "TransformationResult",
]