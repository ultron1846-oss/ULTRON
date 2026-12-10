"""
Edge engine for the thinking engine.

Provides edge definitions, edge properties, edge weights, edge
execution results, and edge configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class EdgeDefinition:
    """A single edge definition."""

    edge_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    source_id: str = ""
    target_id: str = ""
    edge_type: str = "data"  # data, control, signal, trigger
    weight: float = 1.0
    enabled: bool = True
    condition: Optional[Callable] = None
    properties: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, context: dict[str, Any]) -> bool:
        """Evaluate if this edge should be traversed."""
        if not self.enabled:
            return False
        if self.condition is not None:
            return self.condition(context)
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "name": self.name,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type,
            "weight": self.weight,
            "enabled": self.enabled,
            "properties": self.properties,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EdgeDefinition":
        return cls(
            edge_id=data.get("edge_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            source_id=data.get("source_id", ""),
            target_id=data.get("target_id", ""),
            edge_type=data.get("edge_type", "data"),
            weight=data.get("weight", 1.0),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EdgeDefinition):
            return NotImplemented
        return self.edge_id == other.edge_id

    def __hash__(self) -> int:
        return hash(self.edge_id)

    def __str__(self) -> str:
        return f"EdgeDefinition({self.name}, {self.source_id[:8]}->{self.target_id[:8]}, weight={self.weight})"


@dataclass
class EdgeWeight:
    """A weight associated with an edge."""

    weight_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    edge_id: str = ""
    value: float = 0.0
    min_value: float = 0.0
    max_value: float = 1.0
    updated_at: str = ""

    def normalize(self) -> float:
        """Normalize the weight to [0, 1]."""
        if self.max_value == self.min_value:
            return 0.0
        return (self.value - self.min_value) / (self.max_value - self.min_value)

    def clamp(self) -> float:
        """Clamp the weight to [min_value, max_value]."""
        return max(self.min_value, min(self.max_value, self.value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "weight_id": self.weight_id,
            "edge_id": self.edge_id,
            "value": self.value,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EdgeWeight":
        return cls(
            weight_id=data.get("weight_id", str(uuid.uuid4())[:16]),
            edge_id=data.get("edge_id", ""),
            value=data.get("value", 0.0),
            min_value=data.get("min_value", 0.0),
            max_value=data.get("max_value", 1.0),
            updated_at=data.get("updated_at", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EdgeWeight):
            return NotImplemented
        return self.weight_id == other.weight_id

    def __hash__(self) -> int:
        return hash(self.weight_id)

    def __str__(self) -> str:
        return f"EdgeWeight(edge={self.edge_id[:8]}, value={self.value:.3f})"


@dataclass
class EdgeTraversal:
    """An edge traversal record."""

    traversal_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    edge_id: str = ""
    source_id: str = ""
    target_id: str = ""
    traversed_at: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    result: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "traversal_id": self.traversal_id,
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "traversed_at": self.traversed_at,
            "context": self.context,
            "result": self.result,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EdgeTraversal":
        return cls(
            traversal_id=data.get("traversal_id", str(uuid.uuid4())[:16]),
            edge_id=data.get("edge_id", ""),
            source_id=data.get("source_id", ""),
            target_id=data.get("target_id", ""),
            traversed_at=data.get("traversed_at", ""),
            context=data.get("context", {}),
            result=data.get("result"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EdgeTraversal):
            return NotImplemented
        return self.traversal_id == other.traversal_id

    def __hash__(self) -> int:
        return hash(self.traversal_id)

    def __str__(self) -> str:
        return f"EdgeTraversal({self.edge_id[:8]}->{self.target_id[:8]})"


@dataclass
class EdgeConfig:
    """Edge engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_edges: int = 100_000
    default_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_edges": self.max_edges,
            "default_weight": self.default_weight,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EdgeConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_edges=data.get("max_edges", 100_000),
            default_weight=data.get("default_weight", 1.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EdgeConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"EdgeConfig({self.name}, max_edges={self.max_edges})"


__all__ = [
    "EdgeDefinition",
    "EdgeWeight",
    "EdgeTraversal",
    "EdgeConfig",
]