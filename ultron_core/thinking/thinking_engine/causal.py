"""
Causal reasoning engine for the thinking engine.

Provides causal graph construction, causal inference, counterfactual
reasoning, and causal effect estimation with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import uuid


@dataclass
class CausalVariable:
    """A variable in a causal model."""

    variable_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    variable_type: str = "observed"  # observed, latent, treatment, outcome
    values: list[Any] = field(default_factory=list)
    description: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable_id": self.variable_id,
            "name": self.name,
            "variable_type": self.variable_type,
            "values": self.values,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CausalVariable":
        return cls(
            variable_id=data.get("variable_id", str(uuid.uuid4())[:8]),
            name=data.get("name", ""),
            variable_type=data.get("variable_type", "observed"),
            values=data.get("values", []),
            description=data.get("description"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalVariable):
            return NotImplemented
        return self.variable_id == other.variable_id

    def __hash__(self) -> int:
        return hash(self.variable_id)

    def __str__(self) -> str:
        return f"CausalVariable({self.name}, {self.variable_type})"


@dataclass
class CausalRelation:
    """A causal relationship between two variables."""

    cause_id: str
    effect_id: str
    strength: float = 0.5
    confidence: float = 0.5
    mechanism: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cause_id": self.cause_id,
            "effect_id": self.effect_id,
            "strength": self.strength,
            "confidence": self.confidence,
            "mechanism": self.mechanism,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CausalRelation":
        return cls(
            cause_id=data["cause_id"],
            effect_id=data["effect_id"],
            strength=data.get("strength", 0.5),
            confidence=data.get("confidence", 0.5),
            mechanism=data.get("mechanism"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalRelation):
            return NotImplemented
        return self.cause_id == other.cause_id and self.effect_id == other.effect_id

    def __hash__(self) -> int:
        return hash((self.cause_id, self.effect_id))

    def __str__(self) -> str:
        return f"CausalRelation({self.cause_id} -> {self.effect_id}, s={self.strength:.2f})"


@dataclass
class CausalGraph:
    """A causal graph model."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    variables: dict[str, CausalVariable] = field(default_factory=dict)
    relations: list[CausalRelation] = field(default_factory=list)
    max_edges: int = 50
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def add_variable(self, variable: CausalVariable) -> None:
        """Add a variable to the graph."""
        self.variables[variable.variable_id] = variable

    def add_relation(self, relation: CausalRelation) -> None:
        """Add a causal relation to the graph."""
        self.relations.append(relation)

    def get_parents(self, variable_id: str) -> list[str]:
        """Get parent variables of a given variable."""
        return [
            r.cause_id
            for r in self.relations
            if r.effect_id == variable_id
        ]

    def get_children(self, variable_id: str) -> list[str]:
        """Get child variables of a given variable."""
        return [
            r.effect_id
            for r in self.relations
            if r.cause_id == variable_id
        ]

    @property
    def variable_count(self) -> int:
        return len(self.variables)

    @property
    def relation_count(self) -> int:
        return len(self.relations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "variables": {vid: v.to_dict() for vid, v in self.variables.items()},
            "relations": [r.to_dict() for r in self.relations],
            "max_edges": self.max_edges,
            "created_at": self.created_at,
            "variable_count": self.variable_count,
            "relation_count": self.relation_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CausalGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:8]),
            variables={
                vid: CausalVariable.from_dict(v)
                for vid, v in data.get("variables", {}).items()
            },
            relations=[
                CausalRelation.from_dict(r) for r in data.get("relations", [])
            ],
            max_edges=data.get("max_edges", 50),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def clone(self) -> "CausalGraph":
        return CausalGraph.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"CausalGraph(id={self.graph_id}, vars={self.variable_count}, rels={self.relation_count})"


@dataclass
class Counterfactual:
    """A counterfactual scenario."""

    scenario_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    intervention: dict[str, Any] = field(default_factory=dict)
    outcome: Optional[str] = None
    probability: float = 0.5
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "intervention": self.intervention,
            "outcome": self.outcome,
            "probability": self.probability,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Counterfactual":
        return cls(
            scenario_id=data.get("scenario_id", str(uuid.uuid4())[:8]),
            intervention=data.get("intervention", {}),
            outcome=data.get("outcome"),
            probability=data.get("probability", 0.5),
            confidence=data.get("confidence", 0.5),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Counterfactual):
            return NotImplemented
        return self.scenario_id == other.scenario_id

    def __hash__(self) -> int:
        return hash(self.scenario_id)

    def __str__(self) -> str:
        return f"Counterfactual(id={self.scenario_id}, prob={self.probability:.2f})"


@dataclass
class CausalResult:
    """Result of causal inference."""

    graph: Optional[CausalGraph] = None
    counterfactuals: list[Counterfactual] = field(default_factory=list)
    root_causes: list[str] = field(default_factory=list)
    confidence: float = 0.5
    method: str = "causal_graph"

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph.to_dict() if self.graph else None,
            "counterfactuals": [c.to_dict() for c in self.counterfactuals],
            "root_causes": self.root_causes,
            "confidence": self.confidence,
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CausalResult":
        return cls(
            graph=CausalGraph.from_dict(data["graph"]) if data.get("graph") else None,
            counterfactuals=[
                Counterfactual.from_dict(c) for c in data.get("counterfactuals", [])
            ],
            root_causes=data.get("root_causes", []),
            confidence=data.get("confidence", 0.5),
            method=data.get("method", "causal_graph"),
        )

    def clone(self) -> "CausalResult":
        return CausalResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalResult):
            return NotImplemented
        return self.method == other.method

    def __hash__(self) -> int:
        return hash(self.method)

    def __str__(self) -> str:
        return f"CausalResult(method={self.method}, conf={self.confidence:.2f})"


__all__ = [
    "CausalVariable",
    "CausalRelation",
    "CausalGraph",
    "Counterfactual",
    "CausalResult",
]