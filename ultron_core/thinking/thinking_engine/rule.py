"""
Rule engine for the thinking engine.

Provides rule definitions, rule conditions, rule actions, rule
evaluation results, and rule configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class RuleCondition:
    """A condition for a rule."""

    condition_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    field: str = ""
    operator: str = "eq"  # eq, ne, gt, lt, gte, lte, contains, matches
    value: Any = None
    negated: bool = False

    def evaluate(self, context: dict[str, Any]) -> bool:
        """Evaluate the condition against a context."""
        actual = context.get(self.field)
        if self.operator == "eq":
            result = actual == self.value
        elif self.operator == "ne":
            result = actual != self.value
        elif self.operator == "gt":
            result = actual > self.value
        elif self.operator == "lt":
            result = actual < self.value
        elif self.operator == "gte":
            result = actual >= self.value
        elif self.operator == "lte":
            result = actual <= self.value
        elif self.operator == "contains":
            result = self.value in str(actual) if actual is not None else False
        elif self.operator == "matches":
            import re
            result = bool(re.match(str(self.value), str(actual))) if actual is not None else False
        else:
            result = False
        return not result if self.negated else result

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "field": self.field,
            "operator": self.operator,
            "value": self.value,
            "negated": self.negated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleCondition":
        return cls(
            condition_id=data.get("condition_id", str(uuid.uuid4())[:16]),
            field=data.get("field", ""),
            operator=data.get("operator", "eq"),
            value=data.get("value"),
            negated=data.get("negated", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RuleCondition):
            return NotImplemented
        return self.condition_id == other.condition_id

    def __hash__(self) -> int:
        return hash(self.condition_id)

    def __str__(self) -> str:
        return f"RuleCondition({self.field} {self.operator} {self.value})"


@dataclass
class RuleAction:
    """An action for a rule."""

    action_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    action_type: str = "set"  # set, add, remove, call, log
    target: str = ""
    value: Any = None
    parameters: dict[str, Any] = field(default_factory=dict)

    def execute(self, context: dict[str, Any]) -> Any:
        """Execute the action against a context."""
        if self.action_type == "set":
            context[self.target] = self.value
            return self.value
        elif self.action_type == "add":
            if isinstance(context.get(self.target), list):
                context[self.target].append(self.value)
            return context.get(self.target)
        elif self.action_type == "remove":
            context.pop(self.target, None)
            return None
        elif self.action_type == "call":
            handler = self.parameters.get("handler")
            if callable(handler):
                return handler(context, self.value)
        elif self.action_type == "log":
            pass
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_type": self.action_type,
            "target": self.target,
            "value": self.value,
            "parameters": self.parameters,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleAction":
        return cls(
            action_id=data.get("action_id", str(uuid.uuid4())[:16]),
            action_type=data.get("action_type", "set"),
            target=data.get("target", ""),
            value=data.get("value"),
            parameters=data.get("parameters", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RuleAction):
            return NotImplemented
        return self.action_id == other.action_id

    def __hash__(self) -> int:
        return hash(self.action_id)

    def __str__(self) -> str:
        return f"RuleAction({self.action_type} {self.target}={self.value})"


import uuid  # noqa: E402


@dataclass
class RuleDefinition:
    """A rule definition."""

    rule_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    conditions: list[RuleCondition] = field(default_factory=list)
    actions: list[RuleAction] = field(default_factory=list)
    enabled: bool = True
    priority: int = 0
    match_all: bool = True  # True = all conditions must match (AND)

    def evaluate_conditions(self, context: dict[str, Any]) -> bool:
        """Evaluate all conditions against a context."""
        if not self.conditions:
            return True
        results = [c.evaluate(context) for c in self.conditions]
        if self.match_all:
            return all(results)
        return any(results)

    def execute_actions(self, context: dict[str, Any]) -> list[Any]:
        """Execute all actions against a context."""
        results: list[Any] = []
        for action in self.actions:
            results.append(action.execute(context))
        return results

    def condition_count(self) -> int:
        """Return the number of conditions."""
        return len(self.conditions)

    def action_count(self) -> int:
        """Return the number of actions."""
        return len(self.actions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "description": self.description,
            "conditions": [c.to_dict() for c in self.conditions],
            "actions": [a.to_dict() for a in self.actions],
            "enabled": self.enabled,
            "priority": self.priority,
            "match_all": self.match_all,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleDefinition":
        return cls(
            rule_id=data.get("rule_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            conditions=[RuleCondition.from_dict(c) for c in data.get("conditions", [])],
            actions=[RuleAction.from_dict(a) for a in data.get("actions", [])],
            enabled=data.get("enabled", True),
            priority=data.get("priority", 0),
            match_all=data.get("match_all", True),
        )

    def clone(self) -> "RuleDefinition":
        return RuleDefinition.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RuleDefinition):
            return NotImplemented
        return self.rule_id == other.rule_id

    def __hash__(self) -> int:
        return hash(self.rule_id)

    def __str__(self) -> str:
        return f"RuleDefinition({self.name}, conditions={self.condition_count()}, actions={self.action_count()})"


@dataclass
class RuleEvaluation:
    """Result of evaluating a rule."""

    rule_id: str = ""
    rule_name: str = ""
    conditions_met: bool = False
    actions_executed: int = 0
    duration_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "conditions_met": self.conditions_met,
            "actions_executed": self.actions_executed,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleEvaluation":
        return cls(
            rule_id=data.get("rule_id", ""),
            rule_name=data.get("rule_name", ""),
            conditions_met=data.get("conditions_met", False),
            actions_executed=data.get("actions_executed", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RuleEvaluation):
            return NotImplemented
        return self.rule_id == other.rule_id

    def __hash__(self) -> int:
        return hash(self.rule_id)

    def __str__(self) -> str:
        return f"RuleEvaluation({self.rule_name}, met={self.conditions_met})"


@dataclass
class RuleConfig:
    """Rule engine configuration."""

    config_id: str = ""
    max_rules: int = 500
    enable_tracing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "max_rules": self.max_rules,
            "enable_tracing": self.enable_tracing,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleConfig":
        return cls(
            config_id=data.get("config_id", ""),
            max_rules=data.get("max_rules", 500),
            enable_tracing=data.get("enable_tracing", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RuleConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"RuleConfig(max_rules={self.max_rules}, tracing={self.enable_tracing})"


__all__ = [
    "RuleCondition",
    "RuleAction",
    "RuleDefinition",
    "RuleEvaluation",
    "RuleConfig",
]