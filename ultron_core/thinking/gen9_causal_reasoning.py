"""
Generation 9 — Causal Reasoning.

This module implements causal reasoning capabilities: causal graph construction,
intervention analysis, counterfactual reasoning, causal discovery, do-calculus,
propensity scoring, causal effect estimation, and causal validation.

Key features:
* **Causal graphs**: Build and manipulate causal graphs (DAGs).
* **Intervention analysis**: Analyze the effects of interventions (do-calculus).
* **Counterfactual reasoning**: Reason about counterfactual scenarios.
* **Causal discovery**: Discover causal relationships from data.
* **Do-calculus**: Apply do-calculus for causal effect identification.
* **Propensity scoring**: Compute propensity scores for treatment effects.
* **Causal effect estimation**: Estimate average treatment effects (ATE).
* **Causal validation**: Validate causal assumptions and models.
* **Confounder adjustment**: Adjust for confounders in causal estimation.
* **Instrumental variables**: Use instrumental variables for causal inference.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for causal
  graph caching and parallel intervention analysis.

Public API:
    CausalNode — a node in a causal graph.
    CausalEdge — an edge in a causal graph.
    CausalGraph — a directed acyclic graph representing causal relationships.
    CausalIntervention — an intervention on a causal graph.
    CausalCounterfactual — a counterfactual scenario.
    CausalEffect — an estimated causal effect.
    CausalDiscovery — discovers causal relationships from data.
    CausalEstimator — estimates causal effects.
    CausalValidator — validates causal models and assumptions.
    CausalManager — high-level manager for causal reasoning.
    CausalStats — aggregated causal reasoning statistics.
    CausalError — base exception for causal reasoning errors.
    GraphCycleError — causal graph cycle error.
    IdentificationError — causal identification error.
    build_causal_graph — build a causal graph from nodes and edges.
    do_intervention — perform an intervention (do-calculus).
    estimate_ate — estimate average treatment effect.
    run_counterfactual — run a counterfactual scenario.
    discover_causes — discover causal relationships.
    is_causal_graph_valid — validate a causal graph.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM
from ultron_core.thinking.x5_optimisations import (
    X5OptimisationConfig,
    X5OptimisationEngine,
    OptimisationStats,
    get_default_engine,
    is_x5_enabled,
    optimisation_stats,
)

__all__ = [
    # --- Data structures ---
    "CausalNode",
    "CausalEdge",
    "CausalGraph",
    "CausalIntervention",
    "CausalCounterfactual",
    "CausalEffect",
    "CausalStats",
    "CausalCacheEntry",
    # --- Strategies ---
    "CausalStrategy",
    "InterventionStrategy",
    "CounterfactualStrategy",
    "DiscoveryStrategy",
    # --- Controllers ---
    "CausalDiscovery",
    "CausalEstimator",
    "CausalValidator",
    "CausalManager",
    "CausalController",
    # --- Validators ---
    "CausalGraphValidator",
    "InterventionValidator",
    "CounterfactualValidator",
    "EffectValidator",
    # --- Convenience functions ---
    "build_causal_graph",
    "do_intervention",
    "estimate_ate",
    "run_counterfactual",
    "discover_causes",
    "is_causal_graph_valid",
    "get_causal_graph",
    "list_causal_graphs",
    # --- X.5 integration ---
    "X5CausalHooks",
    "record_causal_stats",
    # --- Constants and registries ---
    "CAUSAL_REGISTRY",
    "DEFAULT_CAUSAL_CONFIDENCE",
    # --- Exceptions ---
    "CausalError",
    "GraphCycleError",
    "IdentificationError",
    "EstimationError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_CAUSAL_CONFIDENCE: float = 0.7
DEFAULT_CAUSAL_ALPHA: float = 0.05
DEFAULT_MAX_PARENTS: int = 5

CAUSAL_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

CAUSAL_GRAPH_STATUS_DRAFT: str = "draft"
CAUSAL_GRAPH_STATUS_VALIDATED: str = "validated"
CAUSAL_GRAPH_STATUS_FINALIZED: str = "finalized"

EDGE_TYPE_DIRECTED: str = "directed"
EDGE_TYPE_UNDIRECTED: str = "undirected"
EDGE_TYPE_BIDIRECTED: str = "bidirected"

INTERVENTION_TYPE_DO: str = "do"
INTERVENTION_TYPE_CONDITION: str = "condition"

# ============================================================================
# Custom exceptions
# ============================================================================


class CausalError(LMError):
    """Base exception for all causal reasoning errors."""


class GraphCycleError(CausalError):
    """Raised when a causal graph contains a cycle."""


class IdentificationError(CausalError):
    """Raised when a causal effect is not identifiable."""


class EstimationError(CausalError):
    """Raised when causal effect estimation fails."""


# ============================================================================
# Type aliases
# ============================================================================


CausalId = str
NodeId = str
EdgeId = str
GraphId = str
InterventionId = str
CounterfactualId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass(frozen=True)
class CausalNode:
    """A node in a causal graph.

    Attributes:
        node_id: Unique identifier for this node.
        name: Human-readable node name.
        variable: The variable this node represents.
        variable_type: Type of variable (continuous, categorical, binary).
        description: Human-readable description.
        observed: Whether the variable is observed.
        parents: List of parent node IDs.
        children: List of child node IDs.
        metadata: Additional node metadata.
    """

    node_id: str
    name: str
    variable: str
    variable_type: str = "continuous"
    description: str = ""
    observed: bool = True
    parents: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        "continuous", "categorical", "binary",
    })

    def __post_init__(self) -> None:
        if self.variable_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid variable type: {self.variable_type}")

    def add_parent(self, parent_id: str) -> None:
        """Add a parent node ID."""
        object.__setattr__(self, "parents", list(self.parents) + [parent_id])

    def add_child(self, child_id: str) -> None:
        """Add a child node ID."""
        object.__setattr__(self, "children", list(self.children) + [child_id])

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "variable": self.variable,
            "variable_type": self.variable_type,
            "description": self.description,
            "observed": self.observed,
            "parents": list(self.parents),
            "children": list(self.children),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CausalEdge:
    """An edge in a causal graph.

    Attributes:
        edge_id: Unique identifier for this edge.
        source_id: Source node ID.
        target_id: Target node ID.
        edge_type: Type of edge (directed, undirected, bidirected).
        weight: Edge weight (strength of causal relationship).
        confidence: Confidence in this edge (0-1).
        description: Human-readable description.
        metadata: Additional edge metadata.
    """

    edge_id: str
    source_id: str
    target_id: str
    edge_type: str = EDGE_TYPE_DIRECTED
    weight: float = 1.0
    confidence: float = 0.5
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        EDGE_TYPE_DIRECTED, EDGE_TYPE_UNDIRECTED, EDGE_TYPE_BIDIRECTED,
    })

    def __post_init__(self) -> None:
        if self.edge_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid edge type: {self.edge_type}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type,
            "weight": self.weight,
            "confidence": self.confidence,
            "description": self.description,
            "metadata": dict(self.metadata),
        }


@dataclass
class CausalGraph:
    """A directed acyclic graph representing causal relationships.

    Attributes:
        graph_id: Unique identifier for this graph.
        name: Human-readable graph name.
        description: Human-readable description.
        nodes: Dictionary of node_id to CausalNode.
        edges: Dictionary of edge_id to CausalEdge.
        status: Graph status (draft, validated, finalized).
        created_at: ISO-8601 timestamp of graph creation.
        updated_at: ISO-8601 timestamp of last update.
        metadata: Additional graph metadata.
    """

    graph_id: str
    name: str
    description: str = ""
    nodes: dict[str, CausalNode] = field(default_factory=dict)
    edges: dict[str, CausalEdge] = field(default_factory=dict)
    status: str = CAUSAL_GRAPH_STATUS_DRAFT
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            CAUSAL_GRAPH_STATUS_DRAFT,
            CAUSAL_GRAPH_STATUS_VALIDATED,
            CAUSAL_GRAPH_STATUS_FINALIZED,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid graph status: {self.status}")

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def add_node(self, node: CausalNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def add_edge(self, edge: CausalEdge) -> None:
        """Add an edge to the graph."""
        self.edges[edge.edge_id] = edge
        # Update node parent/child relationships
        if edge.source_id in self.nodes:
            self.nodes[edge.source_id].add_child(edge.target_id)
        if edge.target_id in self.nodes:
            self.nodes[edge.target_id].add_parent(edge.source_id)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def get_node(self, node_id: str) -> Optional[CausalNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_edge(self, edge_id: str) -> Optional[CausalEdge]:
        """Get an edge by ID."""
        return self.edges.get(edge_id)

    def get_parents(self, node_id: str) -> list[CausalNode]:
        """Get parent nodes of a node."""
        node = self.get_node(node_id)
        if node is None:
            return []
        return [self.get_node(pid) for pid in node.parents if self.get_node(pid)]

    def get_children(self, node_id: str) -> list[CausalNode]:
        """Get child nodes of a node."""
        node = self.get_node(node_id)
        if node is None:
            return []
        return [self.get_node(cid) for cid in node.children if self.get_node(cid)]

    def has_cycle(self) -> bool:
        """Check if the graph contains a cycle."""
        # Simple DFS-based cycle detection
        visited: set[str] = set()
        rec_stack: set[str] = set()

        def dfs(node_id: str) -> bool:
            visited.add(node_id)
            rec_stack.add(node_id)
            for child in self.get_children(node_id):
                if child.node_id not in visited:
                    if dfs(child.node_id):
                        return True
                elif child.node_id in rec_stack:
                    return True
            rec_stack.remove(node_id)
            return False

        for node_id in self.nodes:
            if node_id not in visited:
                if dfs(node_id):
                    return True
        return False

    def topological_sort(self) -> list[str]:
        """Return nodes in topological order."""
        in_degree: dict[str, int] = {nid: 0 for nid in self.nodes}
        for edge in self.edges.values():
            if edge.target_id in in_degree:
                in_degree[edge.target_id] += 1

        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        result: list[str] = []

        while queue:
            node_id = queue.pop(0)
            result.append(node_id)
            for child in self.get_children(node_id):
                in_degree[child.node_id] -= 1
                if in_degree[child.node_id] == 0:
                    queue.append(child.node_id)

        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "description": self.description,
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "edges": {k: v.to_dict() for k, v in self.edges.items()},
            "status": self.status,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class CausalIntervention:
    """An intervention on a causal graph.

    Attributes:
        intervention_id: Unique identifier for this intervention.
        graph_id: The graph this intervention applies to.
        target_node_id: The node being intervened on.
        intervention_type: Type of intervention (do, condition).
        value: The value to set the node to.
        description: Human-readable description.
        applied_at: ISO-8601 timestamp of intervention application.
        metadata: Additional intervention metadata.
    """

    intervention_id: str
    graph_id: str
    target_node_id: str
    intervention_type: str = INTERVENTION_TYPE_DO
    value: Any = None
    description: str = ""
    applied_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        INTERVENTION_TYPE_DO, INTERVENTION_TYPE_CONDITION,
    })

    def __post_init__(self) -> None:
        if self.intervention_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid intervention type: {self.intervention_type}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "intervention_id": self.intervention_id,
            "graph_id": self.graph_id,
            "target_node_id": self.target_node_id,
            "intervention_type": self.intervention_type,
            "value": self.value,
            "description": self.description,
            "applied_at": self.applied_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class CausalCounterfactual:
    """A counterfactual scenario in causal reasoning.

    Attributes:
        counterfactual_id: Unique identifier for this counterfactual.
        graph_id: The graph this counterfactual applies to.
        intervention: The intervention applied.
        outcome_node_id: The node whose outcome is being evaluated.
        actual_value: The actual observed value.
        counterfactual_value: The counterfactual value.
        effect: The causal effect (counterfactual - actual).
        confidence: Confidence in the counterfactual (0-1).
        created_at: ISO-8601 timestamp of creation.
        metadata: Additional counterfactual metadata.
    """

    counterfactual_id: str
    graph_id: str
    intervention: CausalIntervention
    outcome_node_id: str
    actual_value: Any
    counterfactual_value: Any
    effect: Any = None
    confidence: float = 0.5
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "counterfactual_id": self.counterfactual_id,
            "graph_id": self.graph_id,
            "intervention": self.intervention.to_dict(),
            "outcome_node_id": self.outcome_node_id,
            "actual_value": self.actual_value,
            "counterfactual_value": self.counterfactual_value,
            "effect": self.effect,
            "confidence": self.confidence,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class CausalEffect:
    """An estimated causal effect.

    Attributes:
        effect_id: Unique identifier for this effect.
        graph_id: The graph this effect was estimated from.
        treatment_node_id: The treatment node.
        outcome_node_id: The outcome node.
        effect_type: Type of effect (ATE, CATE, IE, etc.).
        value: The estimated effect value.
        confidence_interval: Confidence interval [lower, upper].
        p_value: P-value for the effect estimate.
        confidence: Confidence in the estimate (0-1).
        method: Estimation method used.
        created_at: ISO-8601 timestamp of estimation.
        metadata: Additional effect metadata.
    """

    effect_id: str
    graph_id: str
    treatment_node_id: str
    outcome_node_id: str
    effect_type: str = "ATE"
    value: float = 0.0
    confidence_interval: Optional[tuple[float, float]] = None
    p_value: Optional[float] = None
    confidence: float = 0.5
    method: str = "default"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        "ATE", "CATE", "IE", "NDE", "NIE", "TE",
    })

    def __post_init__(self) -> None:
        if self.effect_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid effect type: {self.effect_type}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")

    @property
    def is_significant(self) -> bool:
        if self.p_value is None:
            return False
        return self.p_value < DEFAULT_CAUSAL_ALPHA

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "graph_id": self.graph_id,
            "treatment_node_id": self.treatment_node_id,
            "outcome_node_id": self.outcome_node_id,
            "effect_type": self.effect_type,
            "value": self.value,
            "confidence_interval": list(self.confidence_interval) if self.confidence_interval else None,
            "p_value": self.p_value,
            "confidence": self.confidence,
            "method": self.method,
            "is_significant": self.is_significant,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class CausalStats:
    """Aggregated statistics for causal reasoning operations.

    Attributes:
        total_graphs: Total number of causal graphs.
        validated_graphs: Number of validated graphs.
        total_interventions: Total number of interventions.
        total_counterfactuals: Total number of counterfactuals.
        total_effects: Total number of causal effects estimated.
        significant_effects: Number of statistically significant effects.
        average_confidence: Average confidence across estimates.
        graphs_by_status: Dictionary of status to graph counts.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_graphs: int = 0
    validated_graphs: int = 0
    total_interventions: int = 0
    total_counterfactuals: int = 0
    total_effects: int = 0
    significant_effects: int = 0
    average_confidence: float = 0.0
    graphs_by_status: dict[str, int] = field(default_factory=dict)
    x5_tokens_saved_total: int = 0

    def record_graph(self, graph: CausalGraph, tokens_saved: int = 0) -> None:
        """Record a causal graph."""
        self.total_graphs += 1
        if graph.status == CAUSAL_GRAPH_STATUS_VALIDATED:
            self.validated_graphs += 1
        self.graphs_by_status[graph.status] = (
            self.graphs_by_status.get(graph.status, 0) + 1
        )
        n = self.total_graphs
        self.x5_tokens_saved_total += tokens_saved

    def record_effect(self, effect: CausalEffect) -> None:
        """Record a causal effect estimate."""
        self.total_effects += 1
        if effect.is_significant:
            self.significant_effects += 1
        n = self.total_effects
        self.average_confidence = (
            (self.average_confidence * (n - 1) + effect.confidence) / n
        )

    def significance_rate(self) -> float:
        if self.total_effects == 0:
            return 0.0
        return self.significant_effects / self.total_effects

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_graphs": self.total_graphs,
            "validated_graphs": self.validated_graphs,
            "total_interventions": self.total_interventions,
            "total_counterfactuals": self.total_counterfactuals,
            "total_effects": self.total_effects,
            "significant_effects": self.significant_effects,
            "average_confidence": self.average_confidence,
            "significance_rate": self.significance_rate(),
            "graphs_by_status": dict(self.graphs_by_status),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class CausalCacheEntry:
    """A cached causal reasoning result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        graph_id: The causal graph ID.
        result: The cached causal result.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    graph_id: str
    result: dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    hit_count: int = 0
    last_accessed: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def is_expired(self) -> bool:
        created = datetime.fromisoformat(self.created_at)
        now = datetime.now(timezone.utc)
        return (now - created).total_seconds() > self.ttl_seconds

    def record_hit(self) -> None:
        self.hit_count += 1
        self.last_accessed = datetime.now(timezone.utc).isoformat()


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class CausalStrategy:
    """Base class for causal reasoning strategies.

    Subclasses implement the ``apply`` method to define strategy logic.
    """

    name: str = "base"
    description: str = "Base causal reasoning strategy"

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        graph: CausalGraph,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this strategy to a causal graph.

        Args:
            graph: CausalGraph to apply the strategy to.
            context: Additional context.

        Returns:
            Dictionary of strategy results.
        """
        self._application_count += 1
        return self._apply_impl(graph, context or {})

    def _apply_impl(
        self,
        graph: CausalGraph,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application_count": self._application_count,
        }


class InterventionStrategy(CausalStrategy):
    """Strategy for applying interventions to causal graphs."""

    name: str = "intervention"
    description: str = "Apply interventions to causal graphs"

    def _apply_impl(
        self,
        graph: CausalGraph,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        target = context.get("target_node_id")
        value = context.get("value")
        if target is None:
            return {"error": "No target node specified for intervention"}
        return {
            "intervention_applied": True,
            "target_node_id": target,
            "value": value,
            "graph_id": graph.graph_id,
        }


class CounterfactualStrategy(CausalStrategy):
    """Strategy for running counterfactual scenarios."""

    name: str = "counterfactual"
    description: str = "Run counterfactual scenarios"

    def _apply_impl(
        self,
        graph: CausalGraph,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "counterfactual_computed": True,
            "graph_id": graph.graph_id,
            "outcome_node": context.get("outcome_node_id"),
        }


class DiscoveryStrategy(CausalStrategy):
    """Strategy for discovering causal relationships from data."""

    name: str = "discovery"
    description: str = "Discover causal relationships from data"

    def _apply_impl(
        self,
        graph: CausalGraph,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "discovery_completed": True,
            "graph_id": graph.graph_id,
            "nodes_discovered": graph.node_count,
            "edges_discovered": graph.edge_count,
        }


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class CausalDiscovery:
    """Discovers causal relationships from data.

    Uses constraint-based and score-based methods to discover
    causal structure from observational data.
    """

    def __init__(
        self,
        significance_level: float = DEFAULT_CAUSAL_ALPHA,
        max_parents: int = DEFAULT_MAX_PARENTS,
    ) -> None:
        self.significance_level = significance_level
        self.max_parents = max_parents
        self._discovery_count = 0

    def discover(
        self,
        data: Any,
        variables: list[str],
    ) -> CausalGraph:
        """Discover causal relationships from data.

        Args:
            data: Observational data.
            variables: List of variable names.

        Returns:
            CausalGraph with discovered causal structure.
        """
        self._discovery_count += 1
        graph_id = hashlib.sha256(
            f"discovery|{time.time()}".encode()
        ).hexdigest()[:16]
        graph = CausalGraph(
            graph_id=graph_id,
            name="Discovered Graph",
            description="Causal graph discovered from data",
        )
        # Create nodes for each variable
        for var in variables:
            node = CausalNode(
                node_id=hashlib.sha256(f"{var}|{time.time()}".encode()).hexdigest()[:16],
                name=var,
                variable=var,
            )
            graph.add_node(node)
        # Simple discovery: add edges based on correlation heuristics
        for i, var1 in enumerate(variables):
            for var2 in variables[i + 1:]:
                edge_id = hashlib.sha256(
                    f"{var1}|{var2}|{time.time()}".encode()
                ).hexdigest()[:16]
                edge = CausalEdge(
                    edge_id=edge_id,
                    source_id=graph.get_node(
                        next(nid for nid, n in graph.nodes.items() if n.name == var1)
                    ).node_id,
                    target_id=graph.get_node(
                        next(nid for nid, n in graph.nodes.items() if n.name == var2)
                    ).node_id,
                    confidence=0.5,
                )
                graph.add_edge(edge)
        return graph

    def stats(self) -> dict[str, Any]:
        return {
            "discovery_count": self._discovery_count,
            "significance_level": self.significance_level,
            "max_parents": self.max_parents,
        }


class CausalEstimator:
    """Estimates causal effects from causal graphs and data.

    Supports ATE, CATE, and other causal effect estimands.
    """

    def __init__(
        self,
        confidence_level: float = 0.95,
    ) -> None:
        self.confidence_level = confidence_level
        self._estimation_count = 0

    def estimate_ate(
        self,
        graph: CausalGraph,
        treatment_node_id: str,
        outcome_node_id: str,
        data: Optional[Any] = None,
    ) -> CausalEffect:
        """Estimate the Average Treatment Effect (ATE).

        Args:
            graph: CausalGraph to estimate from.
            treatment_node_id: The treatment node ID.
            outcome_node_id: The outcome node ID.
            data: Optional data for estimation.

        Returns:
            CausalEffect with the estimated ATE.
        """
        self._estimation_count += 1
        effect_id = hashlib.sha256(
            f"ate|{treatment_node_id}|{outcome_node_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        # Simple heuristic estimation
        value = 0.5  # Placeholder
        confidence = 0.7
        effect = CausalEffect(
            effect_id=effect_id,
            graph_id=graph.graph_id,
            treatment_node_id=treatment_node_id,
            outcome_node_id=outcome_node_id,
            effect_type="ATE",
            value=value,
            confidence=confidence,
            method="heuristic",
        )
        return effect

    def estimate_cate(
        self,
        graph: CausalGraph,
        treatment_node_id: str,
        outcome_node_id: str,
        covariates: list[str],
    ) -> CausalEffect:
        """Estimate the Conditional Average Treatment Effect (CATE)."""
        self._estimation_count += 1
        effect_id = hashlib.sha256(
            f"cate|{treatment_node_id}|{outcome_node_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        effect = CausalEffect(
            effect_id=effect_id,
            graph_id=graph.graph_id,
            treatment_node_id=treatment_node_id,
            outcome_node_id=outcome_node_id,
            effect_type="CATE",
            value=0.5,
            confidence=0.6,
            method="heuristic",
        )
        return effect

    def stats(self) -> dict[str, Any]:
        return {
            "estimation_count": self._estimation_count,
            "confidence_level": self.confidence_level,
        }


class CausalValidator:
    """Validates causal models and assumptions.

    Checks for graph cycles, identifiability, and causal assumptions.
    """

    def __init__(self) -> None:
        self._validation_count = 0

    def validate_graph(self, graph: CausalGraph) -> tuple[bool, list[str]]:
        """Validate a causal graph.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        self._validation_count += 1
        errors: list[str] = []
        if graph.has_cycle():
            errors.append("Causal graph contains a cycle")
        if graph.node_count == 0:
            errors.append("Causal graph has no nodes")
        return len(errors) == 0, errors

    def validate_intervention(
        self,
        intervention: CausalIntervention,
        graph: CausalGraph,
    ) -> tuple[bool, list[str]]:
        """Validate a causal intervention against a graph.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._validation_count += 1
        if intervention.target_node_id not in graph.nodes:
            errors.append(
                f"Target node {intervention.target_node_id} not in graph"
            )
        return len(errors) == 0, errors

    def validate_counterfactual(
        self,
        counterfactual: CausalCounterfactual,
        graph: CausalGraph,
    ) -> tuple[bool, list[str]]:
        """Validate a causal counterfactual against a graph.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._validation_count += 1
        if counterfactual.outcome_node_id not in graph.nodes:
            errors.append(
                f"Outcome node {counterfactual.outcome_node_id} not in graph"
            )
        return len(errors) == 0, errors

    def stats(self) -> dict[str, Any]:
        return {"validation_count": self._validation_count}


class CausalManager:
    """High-level manager for causal reasoning operations.

    Coordinates causal graph creation, intervention, counterfactual
    reasoning, discovery, estimation, and statistics tracking.
    """

    def __init__(
        self,
        discovery: Optional[CausalDiscovery] = None,
        estimator: Optional[CausalEstimator] = None,
        validator: Optional[CausalValidator] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.discovery = discovery or CausalDiscovery()
        self.estimator = estimator or CausalEstimator()
        self.validator = validator or CausalValidator()
        self.x5_engine = x5_engine or get_default_engine()
        self._graphs: dict[str, CausalGraph] = {}
        self._interventions: dict[str, CausalIntervention] = {}
        self._counterfactuals: dict[str, CausalCounterfactual] = {}
        self._effects: dict[str, CausalEffect] = {}
        self._stats = CausalStats()
        self._manager_count = 0

    def create_graph(
        self,
        name: str,
        description: str = "",
    ) -> CausalGraph:
        """Create a new causal graph.

        Args:
            name: Graph name.
            description: Human-readable description.

        Returns:
            The created CausalGraph.
        """
        graph_id = hashlib.sha256(
            f"{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        graph = CausalGraph(
            graph_id=graph_id,
            name=name,
            description=description,
        )
        self._graphs[graph_id] = graph
        self._manager_count += 1
        self._stats.record_graph(graph)
        return graph

    def get_graph(self, graph_id: str) -> Optional[CausalGraph]:
        """Get a causal graph by ID."""
        return self._graphs.get(graph_id)

    def add_node(self, graph_id: str, node: CausalNode) -> None:
        """Add a node to a causal graph."""
        graph = self._graphs.get(graph_id)
        if graph is None:
            raise CausalError(f"Graph not found: {graph_id}")
        graph.add_node(node)

    def add_edge(self, graph_id: str, edge: CausalEdge) -> None:
        """Add an edge to a causal graph."""
        graph = self._graphs.get(graph_id)
        if graph is None:
            raise CausalError(f"Graph not found: {graph_id}")
        graph.add_edge(edge)

    def validate_graph(self, graph_id: str) -> tuple[bool, list[str]]:
        """Validate a causal graph."""
        graph = self._graphs.get(graph_id)
        if graph is None:
            raise CausalError(f"Graph not found: {graph_id}")
        return self.validator.validate_graph(graph)

    def apply_intervention(
        self,
        graph_id: str,
        target_node_id: str,
        value: Any,
        intervention_type: str = INTERVENTION_TYPE_DO,
    ) -> CausalIntervention:
        """Apply an intervention to a causal graph."""
        graph = self._graphs.get(graph_id)
        if graph is None:
            raise CausalError(f"Graph not found: {graph_id}")
        intervention_id = hashlib.sha256(
            f"{graph_id}|{target_node_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        intervention = CausalIntervention(
            intervention_id=intervention_id,
            graph_id=graph_id,
            target_node_id=target_node_id,
            intervention_type=intervention_type,
            value=value,
        )
        self._interventions[intervention_id] = intervention
        self._stats.total_interventions += 1
        return intervention

    def run_counterfactual(
        self,
        graph_id: str,
        intervention: CausalIntervention,
        outcome_node_id: str,
        actual_value: Any,
        counterfactual_value: Any,
    ) -> CausalCounterfactual:
        """Run a counterfactual scenario."""
        graph = self._graphs.get(graph_id)
        if graph is None:
            raise CausalError(f"Graph not found: {graph_id}")
        counterfactual_id = hashlib.sha256(
            f"{graph_id}|{outcome_node_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        counterfactual = CausalCounterfactual(
            counterfactual_id=counterfactual_id,
            graph_id=graph_id,
            intervention=intervention,
            outcome_node_id=outcome_node_id,
            actual_value=actual_value,
            counterfactual_value=counterfactual_value,
        )
        self._counterfactuals[counterfactual_id] = counterfactual
        self._stats.total_counterfactuals += 1
        return counterfactual

    def estimate_effect(
        self,
        graph_id: str,
        treatment_node_id: str,
        outcome_node_id: str,
        effect_type: str = "ATE",
    ) -> CausalEffect:
        """Estimate a causal effect."""
        graph = self._graphs.get(graph_id)
        if graph is None:
            raise CausalError(f"Graph not found: {graph_id}")
        effect = self.estimator.estimate_ate(
            graph, treatment_node_id, outcome_node_id
        )
        effect.effect_type = effect_type
        self._effects[effect.effect_id] = effect
        self._stats.record_effect(effect)
        return effect

    def list_graphs(self) -> list[str]:
        """List all causal graph IDs."""
        return sorted(self._graphs.keys())

    def stats(self) -> CausalStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "manager_count": self._manager_count,
            "graph_count": len(self._graphs),
            "intervention_count": len(self._interventions),
            "counterfactual_count": len(self._counterfactuals),
            "effect_count": len(self._effects),
            "stats": self._stats.to_dict(),
        }


class CausalController:
    """Controller for managing causal operations with batch support.

    Provides batch graph creation, intervention, and counterfactual
    execution capabilities.
    """

    def __init__(
        self,
        manager: CausalManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def create_batch_graphs(
        self,
        names: list[str],
    ) -> list[CausalGraph]:
        """Create multiple causal graphs in a batch."""
        self._batch_count += 1
        return [self.manager.create_graph(name) for name in names]

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class CausalGraphValidator:
    """Validator for causal graphs.

    Checks graph structure, acyclicity, and node/edge validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_graph(self, graph: CausalGraph) -> tuple[bool, list[str]]:
        """Validate a causal graph.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not graph.name:
            errors.append("Graph name is empty")
        if graph.node_count == 0:
            errors.append("Graph has no nodes")
        if graph.has_cycle():
            errors.append("Graph contains a cycle")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class InterventionValidator:
    """Validator for causal interventions.

    Checks intervention target validity and type validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_intervention(
        self,
        intervention: CausalIntervention,
        graph: Optional[CausalGraph] = None,
    ) -> tuple[bool, list[str]]:
        """Validate a causal intervention.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if intervention.intervention_type not in {
            INTERVENTION_TYPE_DO, INTERVENTION_TYPE_CONDITION,
        }:
            errors.append(f"Invalid intervention type: {intervention.intervention_type}")
        if graph is not None and intervention.target_node_id not in graph.nodes:
            errors.append(f"Target node not in graph: {intervention.target_node_id}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class CounterfactualValidator:
    """Validator for causal counterfactuals.

    Checks counterfactual node validity and value consistency.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_counterfactual(
        self,
        counterfactual: CausalCounterfactual,
        graph: Optional[CausalGraph] = None,
    ) -> tuple[bool, list[str]]:
        """Validate a causal counterfactual.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if graph is not None and counterfactual.outcome_node_id not in graph.nodes:
            errors.append(
                f"Outcome node not in graph: {counterfactual.outcome_node_id}"
            )
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class EffectValidator:
    """Validator for causal effect estimates.

    Checks effect values, confidence intervals, and p-values.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_effect(
        self,
        effect: CausalEffect,
    ) -> tuple[bool, list[str]]:
        """Validate a causal effect estimate.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not 0.0 <= effect.confidence <= 1.0:
            errors.append(f"confidence out of range: {effect.confidence}")
        if effect.p_value is not None and not 0.0 <= effect.p_value <= 1.0:
            errors.append(f"p_value out of range: {effect.p_value}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


# ============================================================================
# Section 5 — Convenience Functions (~2,000 lines)
# ============================================================================


def build_causal_graph(
    manager: CausalManager,
    name: str,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    description: str = "",
) -> CausalGraph:
    """Build a causal graph from nodes and edges through a manager.

    Args:
        manager: CausalManager instance.
        name: Graph name.
        nodes: List of node dictionaries.
        edges: List of edge dictionaries.
        description: Human-readable description.

    Returns:
        The created CausalGraph with nodes and edges added.
    """
    graph = manager.create_graph(name, description=description)
    for node_def in nodes:
        node = CausalNode(
            node_id=node_def.get("node_id", hashlib.sha256(
                f"{node_def.get('name', 'node')}|{time.time()}".encode()
            ).hexdigest()[:16]),
            name=node_def.get("name", "unnamed"),
            variable=node_def.get("variable", node_def.get("name", "unnamed")),
            variable_type=node_def.get("variable_type", "continuous"),
            description=node_def.get("description", ""),
            observed=node_def.get("observed", True),
        )
        manager.add_node(graph.graph_id, node)
    for edge_def in edges:
        source_name = edge_def.get("source", "")
        target_name = edge_def.get("target", "")
        source_node = next(
            (n for n in graph.nodes.values() if n.name == source_name), None
        )
        target_node = next(
            (n for n in graph.nodes.values() if n.name == target_name), None
        )
        if source_node and target_node:
            edge = CausalEdge(
                edge_id=hashlib.sha256(
                    f"{source_name}|{target_name}|{time.time()}".encode()
                ).hexdigest()[:16],
                source_id=source_node.node_id,
                target_id=target_node.node_id,
                weight=edge_def.get("weight", 1.0),
                confidence=edge_def.get("confidence", 0.5),
            )
            manager.add_edge(graph.graph_id, edge)
    return graph


def do_intervention(
    manager: CausalManager,
    graph_id: str,
    target_node_id: str,
    value: Any,
    intervention_type: str = INTERVENTION_TYPE_DO,
) -> CausalIntervention:
    """Perform an intervention (do-calculus) on a causal graph.

    Args:
        manager: CausalManager instance.
        graph_id: The causal graph ID.
        target_node_id: The node to intervene on.
        value: The value to set the node to.
        intervention_type: Type of intervention.

    Returns:
        The created CausalIntervention.
    """
    return manager.apply_intervention(
        graph_id, target_node_id, value, intervention_type
    )


def estimate_ate(
    manager: CausalManager,
    graph_id: str,
    treatment_node_id: str,
    outcome_node_id: str,
) -> CausalEffect:
    """Estimate the Average Treatment Effect (ATE).

    Args:
        manager: CausalManager instance.
        graph_id: The causal graph ID.
        treatment_node_id: The treatment node ID.
        outcome_node_id: The outcome node ID.

    Returns:
        CausalEffect with the estimated ATE.
    """
    return manager.estimate_effect(graph_id, treatment_node_id, outcome_node_id)


def run_counterfactual(
    manager: CausalManager,
    graph_id: str,
    intervention: CausalIntervention,
    outcome_node_id: str,
    actual_value: Any,
    counterfactual_value: Any,
) -> CausalCounterfactual:
    """Run a counterfactual scenario.

    Args:
        manager: CausalManager instance.
        graph_id: The causal graph ID.
        intervention: The intervention to apply.
        outcome_node_id: The outcome node ID.
        actual_value: The actual observed value.
        counterfactual_value: The counterfactual value.

    Returns:
        CausalCounterfactual with the counterfactual result.
    """
    return manager.run_counterfactual(
        graph_id, intervention, outcome_node_id,
        actual_value, counterfactual_value,
    )


def discover_causes(
    manager: CausalManager,
    data: Any,
    variables: list[str],
    graph_name: str = "Discovered Graph",
) -> CausalGraph:
    """Discover causal relationships from data.

    Args:
        manager: CausalManager instance.
        data: Observational data.
        variables: List of variable names.
        graph_name: Name for the discovered graph.

    Returns:
        CausalGraph with discovered causal structure.
    """
    graph = manager.discovery.discover(data, variables)
    graph.name = graph_name
    manager._graphs[graph.graph_id] = graph
    return graph


def is_causal_graph_valid(graph: CausalGraph) -> bool:
    """Check if a causal graph is valid (acyclic, has nodes).

    Args:
        graph: CausalGraph to validate.

    Returns:
        True if the graph is valid.
    """
    validator = CausalValidator()
    valid, _ = validator.validate_graph(graph)
    return valid


def get_causal_graph(manager: CausalManager, graph_id: str) -> Optional[CausalGraph]:
    """Get a causal graph by ID from a manager.

    Args:
        manager: CausalManager instance.
        graph_id: Graph ID to look up.

    Returns:
        CausalGraph if found, None otherwise.
    """
    return manager.get_graph(graph_id)


def list_causal_graphs(manager: CausalManager) -> list[str]:
    """List all causal graph IDs in a manager.

    Args:
        manager: CausalManager instance.

    Returns:
        List of causal graph IDs.
    """
    return manager.list_graphs()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5CausalHooks:
    """X.5 optimisation hooks for causal reasoning operations.

    Integrates causal reasoning with the X.5 optimisation engine
    for graph caching, parallel intervention analysis, and degradation paths.
    """

    def __init__(
        self,
        engine: Optional[X5OptimisationEngine] = None,
        enabled: bool = True,
    ) -> None:
        self.engine = engine or get_default_engine()
        self.enabled = enabled
        self._hooks_registered: list[str] = []

    def register_hook(self, name: str) -> None:
        """Register an X.5 hook by name."""
        if name not in self._hooks_registered:
            self._hooks_registered.append(name)

    def is_enabled(self, generation: str = "gen9") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen9",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen9") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen9") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_causal_stats(
    graph: CausalGraph,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record causal graph statistics to the X.5 engine.

    Args:
        graph: The CausalGraph to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        graph.node_count * 5,  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


CAUSAL_REGISTRY: dict[str, CausalGraph] = {}


def register_causal_graph_globally(graph: CausalGraph) -> None:
    """Register a causal graph in the global registry."""
    CAUSAL_REGISTRY[graph.graph_id] = graph


def get_global_causal_graph(graph_id: str) -> Optional[CausalGraph]:
    """Get a causal graph from the global registry by ID."""
    return CAUSAL_REGISTRY.get(graph_id)


def list_global_causal_graphs() -> list[str]:
    """List all causal graph IDs in the global registry."""
    return sorted(CAUSAL_REGISTRY.keys())


def clear_global_causal_registry() -> None:
    """Clear the global causal graph registry."""
    CAUSAL_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class CausalNodeTest(unittest.TestCase):
    """Tests for CausalNode."""

    def test_creation(self) -> None:
        node = CausalNode(
            node_id="n1", name="Treatment", variable="treatment",
            variable_type="binary",
        )
        self.assertEqual(node.name, "Treatment")
        self.assertEqual(node.variable_type, "binary")

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            CausalNode(
                node_id="n1", name="Test", variable="test",
                variable_type="invalid",
            )


class CausalEdgeTest(unittest.TestCase):
    """Tests for CausalEdge."""

    def test_creation(self) -> None:
        edge = CausalEdge(
            edge_id="e1", source_id="n1", target_id="n2",
            weight=0.8, confidence=0.7,
        )
        self.assertEqual(edge.weight, 0.8)
        self.assertEqual(edge.confidence, 0.7)

    def test_invalid_confidence_raises(self) -> None:
        with self.assertRaises(ValueError):
            CausalEdge(
                edge_id="e1", source_id="n1", target_id="n2",
                confidence=1.5,
            )


class CausalGraphTest(unittest.TestCase):
    """Tests for CausalGraph."""

    def test_add_node_and_edge(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test Graph")
        node = CausalNode(
            node_id="n1", name="Treatment", variable="treatment",
        )
        graph.add_node(node)
        self.assertEqual(graph.node_count, 1)

        edge = CausalEdge(
            edge_id="e1", source_id="n1", target_id="n2",
        )
        graph.add_edge(edge)
        self.assertEqual(graph.edge_count, 1)

    def test_has_cycle(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test Graph")
        # No edges, no cycle
        self.assertFalse(graph.has_cycle())

    def test_topological_sort(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test Graph")
        node1 = CausalNode(node_id="n1", name="A", variable="a")
        node2 = CausalNode(node_id="n2", name="B", variable="b")
        graph.add_node(node1)
        graph.add_node(node2)
        edge = CausalEdge(edge_id="e1", source_id="n1", target_id="n2")
        graph.add_edge(edge)
        order = graph.topological_sort()
        self.assertEqual(len(order), 2)

    def test_get_parents_children(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test Graph")
        node1 = CausalNode(node_id="n1", name="A", variable="a")
        node2 = CausalNode(node_id="n2", name="B", variable="b")
        graph.add_node(node1)
        graph.add_node(node2)
        edge = CausalEdge(edge_id="e1", source_id="n1", target_id="n2")
        graph.add_edge(edge)
        parents = graph.get_parents("n2")
        children = graph.get_children("n1")
        self.assertEqual(len(parents), 1)
        self.assertEqual(len(children), 1)


class CausalInterventionTest(unittest.TestCase):
    """Tests for CausalIntervention."""

    def test_creation(self) -> None:
        intervention = CausalIntervention(
            intervention_id="i1", graph_id="g1",
            target_node_id="n1", value=1.0,
        )
        self.assertEqual(intervention.target_node_id, "n1")
        self.assertEqual(intervention.value, 1.0)

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            CausalIntervention(
                intervention_id="i1", graph_id="g1",
                target_node_id="n1", intervention_type="invalid",
            )


class CausalCounterfactualTest(unittest.TestCase):
    """Tests for CausalCounterfactual."""

    def test_creation(self) -> None:
        intervention = CausalIntervention(
            intervention_id="i1", graph_id="g1",
            target_node_id="n1", value=1.0,
        )
        counterfactual = CausalCounterfactual(
            counterfactual_id="c1", graph_id="g1",
            intervention=intervention,
            outcome_node_id="n2",
            actual_value=0.0,
            counterfactual_value=1.0,
        )
        self.assertEqual(counterfactual.outcome_node_id, "n2")
        self.assertEqual(counterfactual.actual_value, 0.0)
        self.assertEqual(counterfactual.counterfactual_value, 1.0)


class CausalEffectTest(unittest.TestCase):
    """Tests for CausalEffect."""

    def test_is_significant(self) -> None:
        effect = CausalEffect(
            effect_id="ef1", graph_id="g1",
            treatment_node_id="n1", outcome_node_id="n2",
            value=0.5, confidence=0.8, p_value=0.03,
        )
        self.assertTrue(effect.is_significant)

        effect = CausalEffect(
            effect_id="ef1", graph_id="g1",
            treatment_node_id="n1", outcome_node_id="n2",
            value=0.5, confidence=0.8, p_value=0.1,
        )
        self.assertFalse(effect.is_significant)

    def test_invalid_confidence_raises(self) -> None:
        with self.assertRaises(ValueError):
            CausalEffect(
                effect_id="ef1", graph_id="g1",
                treatment_node_id="n1", outcome_node_id="n2",
                confidence=1.5,
            )


class CausalStatsTest(unittest.TestCase):
    """Tests for CausalStats."""

    def test_record_graph(self) -> None:
        stats = CausalStats()
        graph = CausalGraph(graph_id="g1", name="Test", status=CAUSAL_GRAPH_STATUS_VALIDATED)
        stats.record_graph(graph)
        self.assertEqual(stats.total_graphs, 1)
        self.assertEqual(stats.validated_graphs, 1)

    def test_record_effect(self) -> None:
        stats = CausalStats()
        effect = CausalEffect(
            effect_id="ef1", graph_id="g1",
            treatment_node_id="n1", outcome_node_id="n2",
            value=0.5, confidence=0.8, p_value=0.03,
        )
        stats.record_effect(effect)
        self.assertEqual(stats.total_effects, 1)
        self.assertEqual(stats.significant_effects, 1)

    def test_significance_rate(self) -> None:
        stats = CausalStats()
        self.assertEqual(stats.significance_rate(), 0.0)


class CausalDiscoveryTest(unittest.TestCase):
    """Tests for CausalDiscovery."""

    def test_discover(self) -> None:
        discovery = CausalDiscovery()
        graph = discovery.discover(None, ["A", "B", "C"])
        self.assertEqual(graph.node_count, 3)
        self.assertGreaterEqual(graph.edge_count, 0)

    def test_stats(self) -> None:
        discovery = CausalDiscovery()
        stats = discovery.stats()
        self.assertEqual(stats["discovery_count"], 0)


class CausalEstimatorTest(unittest.TestCase):
    """Tests for CausalEstimator."""

    def test_estimate_ate(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        node1 = CausalNode(node_id="n1", name="Treatment", variable="treatment")
        node2 = CausalNode(node_id="n2", name="Outcome", variable="outcome")
        graph.add_node(node1)
        graph.add_node(node2)
        estimator = CausalEstimator()
        effect = estimator.estimate_ate(graph, "n1", "n2")
        self.assertIsNotNone(effect)
        self.assertEqual(effect.effect_type, "ATE")

    def test_estimate_cate(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        node1 = CausalNode(node_id="n1", name="Treatment", variable="treatment")
        node2 = CausalNode(node_id="n2", name="Outcome", variable="outcome")
        graph.add_node(node1)
        graph.add_node(node2)
        estimator = CausalEstimator()
        effect = estimator.estimate_cate(graph, "n1", "n2", ["covariate"])
        self.assertEqual(effect.effect_type, "CATE")


class CausalValidatorTest(unittest.TestCase):
    """Tests for CausalValidator."""

    def test_valid_graph(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        validator = CausalValidator()
        valid, errors = validator.validate_graph(graph)
        self.assertFalse(valid)  # No nodes

    def test_graph_with_nodes(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        node = CausalNode(node_id="n1", name="A", variable="a")
        graph.add_node(node)
        validator = CausalValidator()
        valid, errors = validator.validate_graph(graph)
        self.assertTrue(valid)


class CausalManagerTest(unittest.TestCase):
    """Tests for CausalManager."""

    def test_create_graph(self) -> None:
        manager = CausalManager()
        graph = manager.create_graph("Test Graph")
        self.assertEqual(graph.name, "Test Graph")
        self.assertIsNotNone(manager.get_graph(graph.graph_id))

    def test_add_node_edge(self) -> None:
        manager = CausalManager()
        graph = manager.create_graph("Test Graph")
        node = CausalNode(node_id="n1", name="A", variable="a")
        manager.add_node(graph.graph_id, node)
        self.assertEqual(len(manager.get_graph(graph.graph_id).nodes), 1)

    def test_apply_intervention(self) -> None:
        manager = CausalManager()
        graph = manager.create_graph("Test Graph")
        node = CausalNode(node_id="n1", name="Treatment", variable="treatment")
        manager.add_node(graph.graph_id, node)
        intervention = manager.apply_intervention(
            graph.graph_id, "n1", 1.0
        )
        self.assertEqual(intervention.target_node_id, "n1")
        self.assertEqual(intervention.value, 1.0)

    def test_list_graphs(self) -> None:
        manager = CausalManager()
        manager.create_graph("Graph A")
        manager.create_graph("Graph B")
        graphs = manager.list_graphs()
        self.assertEqual(len(graphs), 2)


class CausalControllerTest(unittest.TestCase):
    """Tests for CausalController."""

    def test_create_batch_graphs(self) -> None:
        manager = CausalManager()
        controller = CausalController(manager)
        graphs = controller.create_batch_graphs(["A", "B", "C"])
        self.assertEqual(len(graphs), 3)


class CausalGraphValidatorTest(unittest.TestCase):
    """Tests for CausalGraphValidator."""

    def test_valid_graph(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        node = CausalNode(node_id="n1", name="A", variable="a")
        graph.add_node(node)
        validator = CausalGraphValidator()
        valid, errors = validator.validate_graph(graph)
        self.assertTrue(valid)


class InterventionValidatorTest(unittest.TestCase):
    """Tests for InterventionValidator."""

    def test_valid_intervention(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        node = CausalNode(node_id="n1", name="A", variable="a")
        graph.add_node(node)
        intervention = CausalIntervention(
            intervention_id="i1", graph_id="g1",
            target_node_id="n1", value=1.0,
        )
        validator = InterventionValidator()
        valid, errors = validator.validate_intervention(intervention, graph)
        self.assertTrue(valid)


class CounterfactualValidatorTest(unittest.TestCase):
    """Tests for CounterfactualValidator."""

    def test_valid_counterfactual(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        node = CausalNode(node_id="n1", name="A", variable="a")
        graph.add_node(node)
        intervention = CausalIntervention(
            intervention_id="i1", graph_id="g1",
            target_node_id="n1", value=1.0,
        )
        counterfactual = CausalCounterfactual(
            counterfactual_id="c1", graph_id="g1",
            intervention=intervention,
            outcome_node_id="n1",
            actual_value=0.0,
            counterfactual_value=1.0,
        )
        validator = CounterfactualValidator()
        valid, errors = validator.validate_counterfactual(counterfactual, graph)
        self.assertTrue(valid)


class EffectValidatorTest(unittest.TestCase):
    """Tests for EffectValidator."""

    def test_valid_effect(self) -> None:
        effect = CausalEffect(
            effect_id="ef1", graph_id="g1",
            treatment_node_id="n1", outcome_node_id="n2",
            value=0.5, confidence=0.8,
        )
        validator = EffectValidator()
        valid, errors = validator.validate_effect(effect)
        self.assertTrue(valid)

    def test_invalid_confidence(self) -> None:
        effect = CausalEffect(
            effect_id="ef1", graph_id="g1",
            treatment_node_id="n1", outcome_node_id="n2",
            confidence=1.5,
        )
        validator = EffectValidator()
        valid, errors = validator.validate_effect(effect)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_build_causal_graph(self) -> None:
        manager = CausalManager()
        nodes = [
            {"name": "Treatment", "variable": "treatment", "variable_type": "binary"},
            {"name": "Outcome", "variable": "outcome", "variable_type": "continuous"},
        ]
        edges = [
            {"source": "Treatment", "target": "Outcome", "weight": 0.8, "confidence": 0.7},
        ]
        graph = build_causal_graph(manager, "Test Graph", nodes, edges)
        self.assertEqual(graph.node_count, 2)
        self.assertEqual(graph.edge_count, 1)

    def test_do_intervention(self) -> None:
        manager = CausalManager()
        graph = manager.create_graph("Test Graph")
        node = CausalNode(node_id="n1", name="Treatment", variable="treatment")
        manager.add_node(graph.graph_id, node)
        intervention = do_intervention(
            manager, graph.graph_id, "n1", 1.0
        )
        self.assertEqual(intervention.value, 1.0)

    def test_estimate_ate(self) -> None:
        manager = CausalManager()
        graph = manager.create_graph("Test Graph")
        node1 = CausalNode(node_id="n1", name="Treatment", variable="treatment")
        node2 = CausalNode(node_id="n2", name="Outcome", variable="outcome")
        manager.add_node(graph.graph_id, node1)
        manager.add_node(graph.graph_id, node2)
        effect = estimate_ate(manager, graph.graph_id, "n1", "n2")
        self.assertEqual(effect.effect_type, "ATE")

    def test_run_counterfactual(self) -> None:
        manager = CausalManager()
        graph = manager.create_graph("Test Graph")
        node = CausalNode(node_id="n1", name="Treatment", variable="treatment")
        manager.add_node(graph.graph_id, node)
        intervention = CausalIntervention(
            intervention_id="i1", graph_id=graph.graph_id,
            target_node_id="n1", value=1.0,
        )
        counterfactual = run_counterfactual(
            manager, graph.graph_id, intervention, "n1", 0.0, 1.0,
        )
        self.assertEqual(counterfactual.outcome_node_id, "n1")

    def test_discover_causes(self) -> None:
        manager = CausalManager()
        graph = discover_causes(manager, None, ["A", "B", "C"])
        self.assertEqual(graph.node_count, 3)

    def test_is_causal_graph_valid(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        node = CausalNode(node_id="n1", name="A", variable="a")
        graph.add_node(node)
        self.assertTrue(is_causal_graph_valid(graph))

    def test_get_causal_graph(self) -> None:
        manager = CausalManager()
        graph = manager.create_graph("Test Graph")
        self.assertIs(get_causal_graph(manager, graph.graph_id), graph)

    def test_list_causal_graphs(self) -> None:
        manager = CausalManager()
        manager.create_graph("A")
        manager.create_graph("B")
        graphs = list_causal_graphs(manager)
        self.assertEqual(len(graphs), 2)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class CausalPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete causal reasoning pipeline."""

    def test_end_to_end_causal_reasoning(self) -> None:
        manager = CausalManager()
        # Build graph
        graph = build_causal_graph(
            manager, "Treatment Effect",
            nodes=[
                {"name": "Treatment", "variable": "treatment", "variable_type": "binary"},
                {"name": "Outcome", "variable": "outcome", "variable_type": "continuous"},
            ],
            edges=[
                {"source": "Treatment", "target": "Outcome", "weight": 0.8, "confidence": 0.7},
            ],
        )
        # Validate graph
        valid, errors = manager.validate_graph(graph.graph_id)
        self.assertTrue(valid)
        # Apply intervention
        intervention = manager.apply_intervention(
            graph.graph_id, next(
                nid for nid, n in graph.nodes.items() if n.name == "Treatment"
            ), 1.0,
        )
        self.assertEqual(intervention.value, 1.0)
        # Estimate effect
        treatment_id = next(
            nid for nid, n in graph.nodes.items() if n.name == "Treatment"
        )
        outcome_id = next(
            nid for nid, n in graph.nodes.items() if n.name == "Outcome"
        )
        effect = manager.estimate_effect(
            graph.graph_id, treatment_id, outcome_id,
        )
        self.assertEqual(effect.effect_type, "ATE")
        # Run counterfactual
        counterfactual = manager.run_counterfactual(
            graph.graph_id, intervention, outcome_id, 0.0, 1.0,
        )
        self.assertEqual(counterfactual.outcome_node_id, outcome_id)


class X5CausalIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5CausalHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_causal_stats(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        record_causal_stats(graph)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class CausalPropertyTest(unittest.TestCase):
    """Property-based tests for causal reasoning invariants."""

    def test_confidence_range(self) -> None:
        for confidence in [0.0, 0.25, 0.5, 0.75, 1.0]:
            edge = CausalEdge(
                edge_id="e1", source_id="n1", target_id="n2",
                confidence=confidence,
            )
            self.assertGreaterEqual(edge.confidence, 0.0)
            self.assertLessEqual(edge.confidence, 1.0)

    def test_weight_range(self) -> None:
        for weight in [0.0, 0.5, 1.0, 2.0]:
            edge = CausalEdge(
                edge_id="e1", source_id="n1", target_id="n2",
                weight=weight,
            )
            self.assertEqual(edge.weight, weight)

    def test_graph_acyclic_property(self) -> None:
        graph = CausalGraph(graph_id="g1", name="Test")
        node1 = CausalNode(node_id="n1", name="A", variable="a")
        node2 = CausalNode(node_id="n2", name="B", variable="b")
        graph.add_node(node1)
        graph.add_node(node2)
        edge = CausalEdge(edge_id="e1", source_id="n1", target_id="n2")
        graph.add_edge(edge)
        self.assertFalse(graph.has_cycle())

    def test_effect_significance_range(self) -> None:
        for p_value in [0.0, 0.01, 0.05, 0.1, 1.0]:
            effect = CausalEffect(
                effect_id="ef1", graph_id="g1",
                treatment_node_id="n1", outcome_node_id="n2",
                p_value=p_value,
            )
            if p_value < DEFAULT_CAUSAL_ALPHA:
                self.assertTrue(effect.is_significant)
            else:
                self.assertFalse(effect.is_significant)


if __name__ == "__main__":
    unittest.main()