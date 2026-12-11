"""
Rule engine core for the thinking engine.

Provides the core rule engine, rule evaluation, rule matching,
and engine configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import time
import uuid


@dataclass
class EngineRule:
    """A rule stored in the rule engine."""

    rule_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    condition_fn: Optional[Callable] = None
    action_fn: Optional[Callable] = None
    enabled: bool = True
    priority: int = 0
    match_count: int = 0

    def matches(self, context: dict[str, Any]) -> bool:
        """Check if the rule matches a context."""
        if not self.enabled:
            return False
        if self.condition_fn is not None:
            return self.condition_fn(context)
        return True

    def execute(self, context: dict[str, Any]) -> Any:
        """Execute the rule's action."""
        if self.action_fn is not None:
            self.match_count += 1
            return self.action_fn(context)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "enabled": self.enabled,
            "priority": self.priority,
            "match_count": self.match_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EngineRule":
        return cls(
            rule_id=data.get("rule_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            enabled=data.get("enabled", True),
            priority=data.get("priority", 0),
            match_count=data.get("match_count", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EngineRule):
            return NotImplemented
        return self.rule_id == other.rule_id

    def __hash__(self) -> int:
        return hash(self.rule_id)

    def __str__(self) -> str:
        return f"EngineRule({self.name}, matches={self.match_count})"


@dataclass
class RuleEngine:
    """Core rule engine."""

    engine_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = "default"
    rules: list[EngineRule] = field(default_factory=list)
    evaluation_count: int = 0
    match_count: int = 0

    def add_rule(self, rule: EngineRule) -> None:
        """Add a rule to the engine."""
        self.rules.append(rule)

    def remove_rule(self, rule_id: str) -> bool:
        """Remove a rule by ID. Returns True if removed."""
        for i, rule in enumerate(self.rules):
            if rule.rule_id == rule_id:
                del self.rules[i]
                return True
        return False

    def evaluate(self, context: dict[str, Any]) -> list[dict[str, Any]]:
        """Evaluate all rules against a context."""
        self.evaluation_count += 1
        results: list[dict[str, Any]] = []
        ordered = sorted(self.rules, key=lambda r: r.priority)
        for rule in ordered:
            if rule.matches(context):
                self.match_count += 1
                result = rule.execute(context)
                results.append(
                    {
                        "rule_id": rule.rule_id,
                        "rule_name": rule.name,
                        "result": result,
                    }
                )
        return results

    def rule_count(self) -> int:
        """Return the number of rules."""
        return len(self.rules)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "name": self.name,
            "rules": [r.to_dict() for r in self.rules],
            "evaluation_count": self.evaluation_count,
            "match_count": self.match_count,
            "rule_count": self.rule_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleEngine":
        return cls(
            engine_id=data.get("engine_id", str(uuid.uuid4())[:16]),
            name=data.get("name", "default"),
            rules=[EngineRule.from_dict(r) for r in data.get("rules", [])],
            evaluation_count=data.get("evaluation_count", 0),
            match_count=data.get("match_count", 0),
        )

    def clone(self) -> "RuleEngine":
        return RuleEngine.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RuleEngine):
            return NotImplemented
        return self.engine_id == other.engine_id

    def __hash__(self) -> int:
        return hash(self.engine_id)

    def __str__(self) -> str:
        return f"RuleEngine({self.name}, rules={self.rule_count()})"


@dataclass
class RuleMatch:
    """A single rule match result."""

    match_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    rule_id: str = ""
    rule_name: str = ""
    context_keys: list[str] = field(default_factory=list)
    matched_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "context_keys": self.context_keys,
            "matched_at": self.matched_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleMatch":
        return cls(
            match_id=data.get("match_id", str(uuid.uuid4())[:16]),
            rule_id=data.get("rule_id", ""),
            rule_name=data.get("rule_name", ""),
            context_keys=data.get("context_keys", []),
            matched_at=data.get("matched_at", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RuleMatch):
            return NotImplemented
        return self.match_id == other.match_id

    def __hash__(self) -> int:
        return hash(self.match_id)

    def __str__(self) -> str:
        return f"RuleMatch(rule={self.rule_name}, at={self.matched_at})"


@dataclass
class EngineConfig:
    """Rule engine configuration."""

    config_id: str = ""
    max_rules: int = 1000
    enable_caching: bool = True
    cache_ttl_seconds: int = 300

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "max_rules": self.max_rules,
            "enable_caching": self.enable_caching,
            "cache_ttl_seconds": self.cache_ttl_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EngineConfig":
        return cls(
            config_id=data.get("config_id", ""),
            max_rules=data.get("max_rules", 1000),
            enable_caching=data.get("enable_caching", True),
            cache_ttl_seconds=data.get("cache_ttl_seconds", 300),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EngineConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"EngineConfig(max_rules={self.max_rules}, caching={self.enable_caching})"


__all__ = [
    "EngineRule",
    "RuleEngine",
    "RuleMatch",
    "EngineConfig",
]