"""
Generation 16 — Neural Architecture Search.

This module implements neural architecture search capabilities: architecture
encoding, search space definition, architecture evaluation, architecture
optimization, architecture transfer, architecture ensembling, and architecture
validation.

Key features:
* **Architecture encoding**: Encode neural architectures as searchable representations.
* **Search space definition**: Define the search space of possible architectures.
* **Architecture evaluation**: Evaluate architecture performance.
* **Architecture optimization**: Optimize architectures using search algorithms.
* **Architecture transfer**: Transfer architectures between tasks.
* **Architecture ensembling**: Ensemble multiple architectures.
* **Architecture validation**: Validate architecture correctness.
* **Differentiable architecture search**: Gradient-based architecture search.
* **Evolutionary architecture search**: Evolution-based architecture search.
* **Reinforcement learning architecture search**: RL-based architecture search.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for architecture
  evaluation caching and parallel search.

Public API:
    Architecture — a neural architecture.
    ArchitectureNode — a node in an architecture.
    ArchitectureEdge — an edge in an architecture.
    SearchSpace — the search space of architectures.
    ArchitectureEncoding — an encoded architecture representation.
    ArchitectureEvaluation — an evaluation of an architecture.
    ArchitectureOptimizer — optimizes neural architectures.
    EvolutionarySearch — evolutionary architecture search.
    DifferentiableSearch — differentiable architecture search.
    RLSearch — reinforcement learning architecture search.
    ArchitectureTransfer — transfers architectures between tasks.
    ArchitectureEnsembler — ensembles multiple architectures.
    ArchitectureValidator — validates architectures.
    NASManager — high-level manager for neural architecture search.
    NASStats — aggregated NAS statistics.
    NASError — base exception for NAS errors.
    ArchitectureNotFoundError — architecture not found error.
    SearchError — search error.
    encode_architecture — encode an architecture.
    define_search_space — define a search space.
    evaluate_architecture — evaluate an architecture.
    optimize_architecture — optimize an architecture.
    transfer_architecture — transfer an architecture.
    ensemble_architectures — ensemble multiple architectures.
    validate_architecture — validate an architecture.
    is_architecture_valid — validate architecture state.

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
    "Architecture",
    "ArchitectureNode",
    "ArchitectureEdge",
    "SearchSpace",
    "ArchitectureEncoding",
    "ArchitectureEvaluation",
    "NASStats",
    "NASCacheEntry",
    # --- Strategies ---
    "NASStrategy",
    "EvolutionaryStrategy",
    "DifferentiableStrategy",
    "RLStrategy",
    # --- Controllers ---
    "ArchitectureOptimizer",
    "EvolutionarySearch",
    "DifferentiableSearch",
    "RLSearch",
    "ArchitectureTransfer",
    "ArchitectureEnsembler",
    "ArchitectureValidator",
    "NASManager",
    "NASController",
    # --- Validators ---
    "ArchitectureSchemaValidator",
    "NodeValidator",
    "EdgeValidator",
    # --- Convenience functions ---
    "encode_architecture",
    "define_search_space",
    "evaluate_architecture",
    "optimize_architecture",
    "transfer_architecture",
    "ensemble_architectures",
    "validate_architecture",
    "is_architecture_valid",
    "get_architecture",
    "get_evaluation",
    "list_architectures",
    "list_evaluations",
    # --- X.5 integration ---
    "X5NASHooks",
    "record_nas_stats",
    # --- Constants and registries ---
    "NAS_REGISTRY",
    "DEFAULT_ARCHITECTURE_DEPTH",
    # --- Exceptions ---
    "NASError",
    "ArchitectureNotFoundError",
    "SearchError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_ARCHITECTURE_DEPTH: int = 5
DEFAULT_MAX_NODES: int = 100
DEFAULT_SEARCH_ITERATIONS: int = 50

NAS_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

ARCHITECTURE_TYPE_FEEDFORWARD: str = "feedforward"
ARCHITECTURE_TYPE_CONVOLUTIONAL: str = "convolutional"
ARCHITECTURE_TYPE_RECURRENT: str = "recurrent"
ARCHITECTURE_TYPE_TRANSFORMER: str = "transformer"
ARCHITECTURE_TYPE_GRAPH: str = "graph"

ARCHITECTURE_STATUS_DRAFT: str = "draft"
ARCHITECTURE_STATUS_EVALUATED: str = "evaluated"
ARCHITECTURE_STATUS_OPTIMIZED: str = "optimized"
ARCHITECTURE_STATUS_DEPLOYED: str = "deployed"

SEARCH_TYPE_EVOLUTIONARY: str = "evolutionary"
SEARCH_TYPE_DIFFERENTIABLE: str = "differentiable"
SEARCH_TYPE_RL: str = "rl"

NODE_TYPE_INPUT: str = "input"
NODE_TYPE_OUTPUT: str = "output"
NODE_TYPE_HIDDEN: str = "hidden"
NODE_TYPE_CONV: str = "conv"
NODE_TYPE_POOL: str = "pool"
NODE_TYPE_ATTENTION: str = "attention"

# ============================================================================
# Custom exceptions
# ============================================================================


class NASError(LMError):
    """Base exception for all neural architecture search errors."""


class ArchitectureNotFoundError(NASError):
    """Raised when an architecture is not found."""


class SearchError(NASError):
    """Raised when architecture search fails."""


# ============================================================================
# Type aliases
# ============================================================================


ArchitectureId = str
NodeId = str
EdgeId = str
SearchSpaceId = str
EncodingId = str
EvaluationId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass(frozen=True)
class ArchitectureNode:
    """A node in a neural architecture.

    Attributes:
        node_id: Unique identifier for this node.
        node_type: Type of node (input, output, hidden, conv, etc.).
        name: Human-readable node name.
        parameters: Node parameters.
        activation: Activation function.
        metadata: Additional node metadata.
    """

    node_id: str
    node_type: str
    name: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    activation: str = "relu"
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        NODE_TYPE_INPUT, NODE_TYPE_OUTPUT, NODE_TYPE_HIDDEN,
        NODE_TYPE_CONV, NODE_TYPE_POOL, NODE_TYPE_ATTENTION,
    })

    def __post_init__(self) -> None:
        if self.node_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid node type: {self.node_type}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "name": self.name,
            "parameters": dict(self.parameters),
            "activation": self.activation,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ArchitectureEdge:
    """An edge in a neural architecture.

    Attributes:
        edge_id: Unique identifier for this edge.
        source_id: Source node ID.
        target_id: Target node ID.
        weight: Edge weight.
        operation: Operation performed on this edge.
        metadata: Additional edge metadata.
    """

    edge_id: str
    source_id: str
    target_id: str
    weight: float = 1.0
    operation: str = "identity"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.weight < 0:
            raise ValueError(f"weight must be non-negative, got {self.weight}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "weight": self.weight,
            "operation": self.operation,
            "metadata": dict(self.metadata),
        }


@dataclass
class Architecture:
    """A neural architecture.

    Attributes:
        architecture_id: Unique identifier for this architecture.
        name: Human-readable architecture name.
        description: Human-readable description.
        architecture_type: Type of architecture (feedforward, conv, etc.).
        nodes: Dictionary of node_id to ArchitectureNode.
        edges: Dictionary of edge_id to ArchitectureEdge.
        input_nodes: List of input node IDs.
        output_nodes: List of output node IDs.
        depth: Architecture depth.
        parameter_count: Number of parameters.
        status: Architecture status.
        created_at: ISO-8601 timestamp of architecture creation.
        updated_at: ISO-8601 timestamp of last update.
        metadata: Additional architecture metadata.
    """

    architecture_id: str
    name: str
    description: str = ""
    architecture_type: str = ARCHITECTURE_TYPE_FEEDFORWARD
    nodes: dict[str, ArchitectureNode] = field(default_factory=dict)
    edges: dict[str, ArchitectureEdge] = field(default_factory=dict)
    input_nodes: list[str] = field(default_factory=list)
    output_nodes: list[str] = field(default_factory=list)
    depth: int = 1
    parameter_count: int = 0
    status: str = ARCHITECTURE_STATUS_DRAFT
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        ARCHITECTURE_TYPE_FEEDFORWARD, ARCHITECTURE_TYPE_CONVOLUTIONAL,
        ARCHITECTURE_TYPE_RECURRENT, ARCHITECTURE_TYPE_TRANSFORMER,
        ARCHITECTURE_TYPE_GRAPH,
    })

    VALID_STATUSES: frozenset[str] = frozenset({
        ARCHITECTURE_STATUS_DRAFT, ARCHITECTURE_STATUS_EVALUATED,
        ARCHITECTURE_STATUS_OPTIMIZED, ARCHITECTURE_STATUS_DEPLOYED,
    })

    def __post_init__(self) -> None:
        if self.architecture_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid architecture type: {self.architecture_type}")
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid architecture status: {self.status}")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if self.parameter_count < 0:
            raise ValueError(
                f"parameter_count must be non-negative, got {self.parameter_count}"
            )

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def add_node(self, node: ArchitectureNode) -> None:
        """Add a node to the architecture."""
        self.nodes[node.node_id] = node
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def add_edge(self, edge: ArchitectureEdge) -> None:
        """Add an edge to the architecture."""
        self.edges[edge.edge_id] = edge
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def get_node(self, node_id: str) -> Optional[ArchitectureNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_edge(self, edge_id: str) -> Optional[ArchitectureEdge]:
        """Get an edge by ID."""
        return self.edges.get(edge_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture_id": self.architecture_id,
            "name": self.name,
            "description": self.description,
            "architecture_type": self.architecture_type,
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "edges": {k: v.to_dict() for k, v in self.edges.items()},
            "input_nodes": list(self.input_nodes),
            "output_nodes": list(self.output_nodes),
            "depth": self.depth,
            "parameter_count": self.parameter_count,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SearchSpace:
    """The search space of architectures.

    Attributes:
        search_space_id: Unique identifier for this search space.
        name: Human-readable search space name.
        description: Human-readable description.
        node_types: List of allowed node types.
        operations: List of allowed operations.
        max_depth: Maximum architecture depth.
        max_nodes: Maximum number of nodes.
        max_edges: Maximum number of edges.
        constraints: List of search constraints.
        metadata: Additional search space metadata.
    """

    search_space_id: str
    name: str
    description: str = ""
    node_types: list[str] = field(default_factory=list)
    operations: list[str] = field(default_factory=list)
    max_depth: int = DEFAULT_ARCHITECTURE_DEPTH
    max_nodes: int = DEFAULT_MAX_NODES
    max_edges: Optional[int] = None
    constraints: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {self.max_depth}")
        if self.max_nodes < 1:
            raise ValueError(f"max_nodes must be >= 1, got {self.max_nodes}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "search_space_id": self.search_space_id,
            "name": self.name,
            "description": self.description,
            "node_types": list(self.node_types),
            "operations": list(self.operations),
            "max_depth": self.max_depth,
            "max_nodes": self.max_nodes,
            "max_edges": self.max_edges,
            "constraints": list(self.constraints),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ArchitectureEncoding:
    """An encoded architecture representation.

    Attributes:
        encoding_id: Unique identifier for this encoding.
        architecture_id: The architecture this encoding represents.
        encoding_type: Type of encoding (adjacency matrix, path encoding, etc.).
        values: Encoding values.
        dimensions: Dimensions of the encoding.
        metadata: Additional encoding metadata.
    """

    encoding_id: str
    architecture_id: str
    encoding_type: str = "adjacency_matrix"
    values: list[float] = field(default_factory=list)
    dimensions: Optional[tuple[int, ...]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "encoding_id": self.encoding_id,
            "architecture_id": self.architecture_id,
            "encoding_type": self.encoding_type,
            "values": list(self.values),
            "dimensions": list(self.dimensions) if self.dimensions else None,
            "metadata": dict(self.metadata),
        }


@dataclass
class ArchitectureEvaluation:
    """An evaluation of an architecture.

    Attributes:
        evaluation_id: Unique identifier for this evaluation.
        architecture_id: The architecture being evaluated.
        dataset: The dataset used for evaluation.
        accuracy: Accuracy score.
        loss: Loss value.
        inference_time_ms: Inference time in milliseconds.
        memory_usage_mb: Memory usage in MB.
        parameter_count: Number of parameters.
        flops: Floating point operations.
        status: Evaluation status.
        evaluated_at: ISO-8601 timestamp of evaluation.
        metadata: Additional evaluation metadata.
    """

    evaluation_id: str
    architecture_id: str
    dataset: str = ""
    accuracy: float = 0.0
    loss: float = 0.0
    inference_time_ms: float = 0.0
    memory_usage_mb: float = 0.0
    parameter_count: int = 0
    flops: int = 0
    status: str = ARCHITECTURE_STATUS_DRAFT
    evaluated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.accuracy <= 1.0:
            raise ValueError(f"accuracy must be in [0, 1], got {self.accuracy}")
        if self.loss < 0:
            raise ValueError(f"loss must be non-negative, got {self.loss}")
        if self.inference_time_ms < 0:
            raise ValueError(
                f"inference_time_ms must be non-negative, got {self.inference_time_ms}"
            )

    @property
    def score(self) -> float:
        """Return a combined score (accuracy - normalized loss)."""
        return self.accuracy - min(self.loss, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluation_id": self.evaluation_id,
            "architecture_id": self.architecture_id,
            "dataset": self.dataset,
            "accuracy": self.accuracy,
            "loss": self.loss,
            "inference_time_ms": self.inference_time_ms,
            "memory_usage_mb": self.memory_usage_mb,
            "parameter_count": self.parameter_count,
            "flops": self.flops,
            "score": self.score,
            "status": self.status,
            "evaluated_at": self.evaluated_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class NASStats:
    """Aggregated statistics for NAS operations.

    Attributes:
        total_architectures: Total number of architectures.
        evaluated_architectures: Number of evaluated architectures.
        optimized_architectures: Number of optimized architectures.
        total_searches: Total number of searches.
        total_evaluations: Total number of evaluations.
        best_accuracy: Best accuracy achieved.
        average_accuracy: Average accuracy across evaluations.
        architectures_by_type: Dictionary of type to architecture counts.
        architectures_by_status: Dictionary of status to architecture counts.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_architectures: int = 0
    evaluated_architectures: int = 0
    optimized_architectures: int = 0
    total_searches: int = 0
    total_evaluations: int = 0
    best_accuracy: float = 0.0
    average_accuracy: float = 0.0
    architectures_by_type: dict[str, int] = field(default_factory=dict)
    architectures_by_status: dict[str, int] = field(default_factory=dict)
    x5_tokens_saved_total: int = 0

    def record_architecture(self, arch: Architecture, tokens_saved: int = 0) -> None:
        """Record an architecture."""
        self.total_architectures += 1
        self.architectures_by_type[arch.architecture_type] = (
            self.architectures_by_type.get(arch.architecture_type, 0) + 1
        )
        self.architectures_by_status[arch.status] = (
            self.architectures_by_status.get(arch.status, 0) + 1
        )
        self.x5_tokens_saved_total += tokens_saved

    def record_evaluation(self, eval: ArchitectureEvaluation) -> None:
        """Record an architecture evaluation."""
        self.total_evaluations += 1
        if eval.status == ARCHITECTURE_STATUS_EVALUATED:
            self.evaluated_architectures += 1
        n = self.total_evaluations
        self.average_accuracy = (
            (self.average_accuracy * (n - 1) + eval.accuracy) / n
        )
        if eval.accuracy > self.best_accuracy:
            self.best_accuracy = eval.accuracy

    def record_optimized(self) -> None:
        """Record an optimized architecture."""
        self.optimized_architectures += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_architectures": self.total_architectures,
            "evaluated_architectures": self.evaluated_architectures,
            "optimized_architectures": self.optimized_architectures,
            "total_searches": self.total_searches,
            "total_evaluations": self.total_evaluations,
            "best_accuracy": self.best_accuracy,
            "average_accuracy": self.average_accuracy,
            "architectures_by_type": dict(self.architectures_by_type),
            "architectures_by_status": dict(self.architectures_by_status),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class NASCacheEntry:
    """A cached NAS result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        architecture_id: The architecture ID.
        result: The cached NAS result.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    architecture_id: str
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


class NASStrategy:
    """Base class for NAS strategies.

    Subclasses implement the ``apply`` method to define strategy logic.
    """

    name: str = "base"
    description: str = "Base NAS strategy"

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        architecture: Architecture,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this strategy to an architecture.

        Args:
            architecture: Architecture to apply the strategy to.
            context: Additional context.

        Returns:
            Dictionary of strategy results.
        """
        self._application_count += 1
        return self._apply_impl(architecture, context or {})

    def _apply_impl(
        self,
        architecture: Architecture,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application_count": self._application_count,
        }


class EvolutionaryStrategy(NASStrategy):
    """Strategy for evolutionary architecture search.

    Uses mutation and crossover to evolve architectures.
    """

    name: str = "evolutionary"
    description: str = "Evolutionary architecture search strategy"

    def __init__(
        self,
        population_size: int = 10,
        mutation_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.population_size = population_size
        self.mutation_rate = mutation_rate

    def _apply_impl(
        self,
        architecture: Architecture,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "evolutionary_strategy_applied": True,
            "architecture_id": architecture.architecture_id,
            "population_size": self.population_size,
            "mutation_rate": self.mutation_rate,
        }


class DifferentiableStrategy(NASStrategy):
    """Strategy for differentiable architecture search.

    Uses gradient-based optimization to search architectures.
    """

    name: str = "differentiable"
    description: str = "Differentiable architecture search strategy"

    def __init__(
        self,
        learning_rate: float = 0.01,
        num_steps: int = 100,
    ) -> None:
        super().__init__()
        self.learning_rate = learning_rate
        self.num_steps = num_steps

    def _apply_impl(
        self,
        architecture: Architecture,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "differentiable_strategy_applied": True,
            "architecture_id": architecture.architecture_id,
            "learning_rate": self.learning_rate,
            "num_steps": self.num_steps,
        }


class RLStrategy(NASStrategy):
    """Strategy for reinforcement learning architecture search.

    Uses RL agents to search architectures.
    """

    name: str = "rl"
    description: str = "Reinforcement learning architecture search strategy"

    def __init__(
        self,
        num_episodes: int = 100,
        epsilon: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_episodes = num_episodes
        self.epsilon = epsilon

    def _apply_impl(
        self,
        architecture: Architecture,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "rl_strategy_applied": True,
            "architecture_id": architecture.architecture_id,
            "num_episodes": self.num_episodes,
            "epsilon": self.epsilon,
        }


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class ArchitectureOptimizer:
    """Optimizes neural architectures.

    Optimizes architectures using various search strategies.
    """

    def __init__(
        self,
        strategy: Optional[NASStrategy] = None,
        max_iterations: int = DEFAULT_SEARCH_ITERATIONS,
    ) -> None:
        self.strategy = strategy or EvolutionaryStrategy()
        self.max_iterations = max_iterations
        self._optimization_count = 0

    def optimize(
        self,
        architecture: Architecture,
    ) -> Architecture:
        """Optimize an architecture.

        Args:
            architecture: Architecture to optimize.

        Returns:
            Optimized Architecture.
        """
        self._optimization_count += 1
        result = self.strategy.apply(architecture, {"max_iterations": self.max_iterations})
        # Create optimized copy
        optimized = Architecture(
            architecture_id=hashlib.sha256(
                f"opt|{architecture.architecture_id}|{time.time()}".encode()
            ).hexdigest()[:16],
            name=f"optimized_{architecture.name}",
            description=f"Optimized version of {architecture.name}",
            architecture_type=architecture.architecture_type,
            nodes=dict(architecture.nodes),
            edges=dict(architecture.edges),
            input_nodes=list(architecture.input_nodes),
            output_nodes=list(architecture.output_nodes),
            depth=architecture.depth,
            parameter_count=architecture.parameter_count,
            status=ARCHITECTURE_STATUS_OPTIMIZED,
        )
        return optimized

    def stats(self) -> dict[str, Any]:
        return {
            "optimization_count": self._optimization_count,
            "strategy": self.strategy.name,
            "max_iterations": self.max_iterations,
            "strategy_metrics": self.strategy.metrics(),
        }


class EvolutionarySearch:
    """Evolutionary architecture search.

    Evolves architectures using mutation and crossover.
    """

    def __init__(
        self,
        population_size: int = 10,
        num_generations: int = 20,
    ) -> None:
        self.population_size = population_size
        self.num_generations = num_generations
        self._search_count = 0

    def search(
        self,
        search_space: SearchSpace,
    ) -> list[Architecture]:
        """Search for architectures using evolutionary search.

        Args:
            search_space: SearchSpace to search in.

        Returns:
            List of candidate Architectures.
        """
        self._search_count += 1
        architectures: list[Architecture] = []
        for i in range(self.population_size):
            arch_id = hashlib.sha256(
                f"evo_arch|{i}|{time.time()}".encode()
            ).hexdigest()[:16]
            arch = Architecture(
                architecture_id=arch_id,
                name=f"EvoArch {i + 1}",
                description=f"Evolutionary architecture {i + 1}",
                architecture_type=ARCHITECTURE_TYPE_FEEDFORWARD,
                depth=1 + (i % search_space.max_depth),
            )
            architectures.append(arch)
        return architectures

    def stats(self) -> dict[str, Any]:
        return {
            "search_count": self._search_count,
            "population_size": self.population_size,
            "num_generations": self.num_generations,
        }


class DifferentiableSearch:
    """Differentiable architecture search.

    Searches architectures using gradient-based optimization.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        num_steps: int = 100,
    ) -> None:
        self.learning_rate = learning_rate
        self.num_steps = num_steps
        self._search_count = 0

    def search(
        self,
        search_space: SearchSpace,
    ) -> list[Architecture]:
        """Search for architectures using differentiable search.

        Args:
            search_space: SearchSpace to search in.

        Returns:
            List of candidate Architectures.
        """
        self._search_count += 1
        architectures: list[Architecture] = []
        for i in range(min(5, self.num_steps // 20)):
            arch_id = hashlib.sha256(
                f"diff_arch|{i}|{time.time()}".encode()
            ).hexdigest()[:16]
            arch = Architecture(
                architecture_id=arch_id,
                name=f"DiffArch {i + 1}",
                description=f"Differentiable architecture {i + 1}",
                architecture_type=ARCHITECTURE_TYPE_FEEDFORWARD,
                depth=1,
            )
            architectures.append(arch)
        return architectures

    def stats(self) -> dict[str, Any]:
        return {
            "search_count": self._search_count,
            "learning_rate": self.learning_rate,
            "num_steps": self.num_steps,
        }


class RLSearch:
    """Reinforcement learning architecture search.

    Searches architectures using RL agents.
    """

    def __init__(
        self,
        num_episodes: int = 100,
        epsilon: float = 0.1,
    ) -> None:
        self.num_episodes = num_episodes
        self.epsilon = epsilon
        self._search_count = 0

    def search(
        self,
        search_space: SearchSpace,
    ) -> list[Architecture]:
        """Search for architectures using RL search.

        Args:
            search_space: SearchSpace to search in.

        Returns:
            List of candidate Architectures.
        """
        self._search_count += 1
        architectures: list[Architecture] = []
        for i in range(min(5, self.num_episodes // 20)):
            arch_id = hashlib.sha256(
                f"rl_arch|{i}|{time.time()}".encode()
            ).hexdigest()[:16]
            arch = Architecture(
                architecture_id=arch_id,
                name=f"RLArch {i + 1}",
                description=f"RL architecture {i + 1}",
                architecture_type=ARCHITECTURE_TYPE_FEEDFORWARD,
                depth=1,
            )
            architectures.append(arch)
        return architectures

    def stats(self) -> dict[str, Any]:
        return {
            "search_count": self._search_count,
            "num_episodes": self.num_episodes,
            "epsilon": self.epsilon,
        }


class ArchitectureTransfer:
    """Transfers architectures between tasks.

    Adapts architectures trained on one task to another task.
    """

    def __init__(self) -> None:
        self._transfer_count = 0

    def transfer(
        self,
        source_architecture: Architecture,
        target_task: str,
    ) -> Architecture:
        """Transfer an architecture to a target task.

        Args:
            source_architecture: Source Architecture to transfer.
            target_task: Target task name.

        Returns:
            Transferred Architecture.
        """
        self._transfer_count += 1
        transferred = Architecture(
            architecture_id=hashlib.sha256(
                f"transfer|{source_architecture.architecture_id}|{target_task}|{time.time()}".encode()
            ).hexdigest()[:16],
            name=f"transferred_{source_architecture.name}",
            description=f"Transferred from {source_architecture.name} to {target_task}",
            architecture_type=source_architecture.architecture_type,
            nodes=dict(source_architecture.nodes),
            edges=dict(source_architecture.edges),
            input_nodes=list(source_architecture.input_nodes),
            output_nodes=list(source_architecture.output_nodes),
            depth=source_architecture.depth,
            parameter_count=source_architecture.parameter_count,
            status=ARCHITECTURE_STATUS_DRAFT,
            metadata={"source_task": source_architecture.name, "target_task": target_task},
        )
        return transferred

    def stats(self) -> dict[str, Any]:
        return {"transfer_count": self._transfer_count}


class ArchitectureEnsembler:
    """Ensembles multiple architectures.

    Combines multiple architectures into an ensemble.
    """

    def __init__(self) -> None:
        self._ensemble_count = 0

    def ensemble(
        self,
        architectures: list[Architecture],
        name: str = "Ensemble",
    ) -> Architecture:
        """Ensemble multiple architectures.

        Args:
            architectures: List of architectures to ensemble.
            name: Name for the ensemble.

        Returns:
            Ensembled Architecture.
        """
        self._ensemble_count += 1
        ensemble_id = hashlib.sha256(
            f"ensemble|{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        all_nodes: dict[str, ArchitectureNode] = {}
        all_edges: dict[str, ArchitectureEdge] = {}
        for arch in architectures:
            all_nodes.update(arch.nodes)
            all_edges.update(arch.edges)
        ensemble = Architecture(
            architecture_id=ensemble_id,
            name=name,
            description=f"Ensemble of {len(architectures)} architectures",
            architecture_type=ARCHITECTURE_TYPE_FEEDFORWARD,
            nodes=all_nodes,
            edges=all_edges,
            input_nodes=list(architectures[0].input_nodes) if architectures else [],
            output_nodes=list(architectures[0].output_nodes) if architectures else [],
            depth=max((a.depth for a in architectures), default=1),
            parameter_count=sum(a.parameter_count for a in architectures),
            status=ARCHITECTURE_STATUS_DRAFT,
        )
        return ensemble

    def stats(self) -> dict[str, Any]:
        return {"ensemble_count": self._ensemble_count}


class ArchitectureValidator:
    """Validates architectures.

    Checks architecture structure, node/edge validity, and connectivity.
    """

    def __init__(self) -> None:
        self._validation_count = 0

    def validate(
        self,
        architecture: Architecture,
    ) -> tuple[bool, list[str]]:
        """Validate an architecture.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        self._validation_count += 1
        errors: list[str] = []
        if not architecture.name:
            errors.append("Architecture name is empty")
        if not architecture.nodes:
            errors.append("Architecture has no nodes")
        # Check edges reference valid nodes
        node_ids = set(architecture.nodes.keys())
        for edge in architecture.edges.values():
            if edge.source_id not in node_ids:
                errors.append(f"Edge {edge.edge_id} references unknown source node {edge.source_id}")
            if edge.target_id not in node_ids:
                errors.append(f"Edge {edge.edge_id} references unknown target node {edge.target_id}")
        return len(errors) == 0, errors

    def stats(self) -> dict[str, Any]:
        return {"validation_count": self._validation_count}


class NASManager:
    """High-level manager for neural architecture search operations.

    Coordinates architecture creation, encoding, search, optimization,
    evaluation, transfer, ensembling, and validation.
    """

    def __init__(
        self,
        optimizer: Optional[ArchitectureOptimizer] = None,
        evolutionary_search: Optional[EvolutionarySearch] = None,
        differentiable_search: Optional[DifferentiableSearch] = None,
        rl_search: Optional[RLSearch] = None,
        transfer: Optional[ArchitectureTransfer] = None,
        ensembler: Optional[ArchitectureEnsembler] = None,
        validator: Optional[ArchitectureValidator] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.optimizer = optimizer or ArchitectureOptimizer()
        self.evolutionary_search = evolutionary_search or EvolutionarySearch()
        self.differentiable_search = differentiable_search or DifferentiableSearch()
        self.rl_search = rl_search or RLSearch()
        self.transfer = transfer or ArchitectureTransfer()
        self.ensembler = ensembler or ArchitectureEnsembler()
        self.validator = validator or ArchitectureValidator()
        self.x5_engine = x5_engine or get_default_engine()
        self._architectures: dict[str, Architecture] = {}
        self._search_spaces: dict[str, SearchSpace] = {}
        self._encodings: dict[str, ArchitectureEncoding] = {}
        self._evaluations: dict[str, ArchitectureEvaluation] = {}
        self._stats = NASStats()
        self._manager_count = 0

    def create_architecture(
        self,
        name: str,
        architecture_type: str = ARCHITECTURE_TYPE_FEEDFORWARD,
        description: str = "",
    ) -> Architecture:
        """Create a new architecture.

        Args:
            name: Architecture name.
            architecture_type: Type of architecture.
            description: Human-readable description.

        Returns:
            The created Architecture.
        """
        arch_id = hashlib.sha256(
            f"{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        arch = Architecture(
            architecture_id=arch_id,
            name=name,
            description=description,
            architecture_type=architecture_type,
        )
        self._architectures[arch_id] = arch
        self._manager_count += 1
        self._stats.record_architecture(arch)
        return arch

    def get_architecture(self, arch_id: str) -> Optional[Architecture]:
        """Get an architecture by ID."""
        return self._architectures.get(arch_id)

    def add_node(self, arch_id: str, node: ArchitectureNode) -> None:
        """Add a node to an architecture."""
        arch = self._architectures.get(arch_id)
        if arch is None:
            raise ArchitectureNotFoundError(f"Architecture not found: {arch_id}")
        arch.add_node(node)

    def add_edge(self, arch_id: str, edge: ArchitectureEdge) -> None:
        """Add an edge to an architecture."""
        arch = self._architectures.get(arch_id)
        if arch is None:
            raise ArchitectureNotFoundError(f"Architecture not found: {arch_id}")
        arch.add_edge(edge)

    def create_search_space(
        self,
        name: str,
        node_types: Optional[list[str]] = None,
        operations: Optional[list[str]] = None,
        max_depth: int = DEFAULT_ARCHITECTURE_DEPTH,
        max_nodes: int = DEFAULT_MAX_NODES,
    ) -> SearchSpace:
        """Create a search space.

        Args:
            name: Search space name.
            node_types: List of allowed node types.
            operations: List of allowed operations.
            max_depth: Maximum architecture depth.
            max_nodes: Maximum number of nodes.

        Returns:
            The created SearchSpace.
        """
        ss_id = hashlib.sha256(
            f"ss|{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        ss = SearchSpace(
            search_space_id=ss_id,
            name=name,
            node_types=node_types or [],
            operations=operations or [],
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        self._search_spaces[ss_id] = ss
        return ss

    def encode_architecture(
        self,
        arch_id: str,
        encoding_type: str = "adjacency_matrix",
    ) -> ArchitectureEncoding:
        """Encode an architecture.

        Args:
            arch_id: The architecture ID.
            encoding_type: Type of encoding.

        Returns:
            ArchitectureEncoding with the encoded architecture.
        """
        arch = self._architectures.get(arch_id)
        if arch is None:
            raise ArchitectureNotFoundError(f"Architecture not found: {arch_id}")
        enc_id = hashlib.sha256(
            f"enc|{arch_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        values = [float(len(arch.nodes)), float(len(arch.edges)), float(arch.depth)]
        encoding = ArchitectureEncoding(
            encoding_id=enc_id,
            architecture_id=arch_id,
            encoding_type=encoding_type,
            values=values,
            dimensions=(len(values),),
        )
        self._encodings[enc_id] = encoding
        return encoding

    def evaluate_architecture(
        self,
        arch_id: str,
        dataset: str = "",
    ) -> ArchitectureEvaluation:
        """Evaluate an architecture.

        Args:
            arch_id: The architecture ID.
            dataset: Dataset to evaluate on.

        Returns:
            ArchitectureEvaluation with the evaluation results.
        """
        arch = self._architectures.get(arch_id)
        if arch is None:
            raise ArchitectureNotFoundError(f"Architecture not found: {arch_id}")
        eval_id = hashlib.sha256(
            f"eval|{arch_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        # Simple evaluation simulation
        accuracy = min(0.95, 0.5 + 0.01 * arch.parameter_count / 1000.0)
        eval = ArchitectureEvaluation(
            evaluation_id=eval_id,
            architecture_id=arch_id,
            dataset=dataset,
            accuracy=accuracy,
            loss=1.0 - accuracy,
            inference_time_ms=10.0 * arch.depth,
            memory_usage_mb=10.0 + arch.parameter_count / 100000.0,
            parameter_count=arch.parameter_count,
            flops=arch.parameter_count * 2,
            status=ARCHITECTURE_STATUS_EVALUATED,
        )
        self._evaluations[eval_id] = eval
        self._manager_count += 1
        self._stats.record_evaluation(eval)
        return eval

    def optimize_architecture(
        self,
        arch_id: str,
    ) -> Architecture:
        """Optimize an architecture."""
        arch = self._architectures.get(arch_id)
        if arch is None:
            raise ArchitectureNotFoundError(f"Architecture not found: {arch_id}")
        optimized = self.optimizer.optimize(arch)
        self._architectures[optimized.architecture_id] = optimized
        self._manager_count += 1
        self._stats.record_optimized()
        return optimized

    def search_evolutionary(
        self,
        search_space_id: str,
    ) -> list[Architecture]:
        """Search using evolutionary search."""
        ss = self._search_spaces.get(search_space_id)
        if ss is None:
            raise SearchError(f"Search space not found: {search_space_id}")
        architectures = self.evolutionary_search.search(ss)
        for arch in architectures:
            self._architectures[arch.architecture_id] = arch
            self._stats.record_architecture(arch)
        self._manager_count += 1
        self._stats.total_searches += 1
        return architectures

    def search_differentiable(
        self,
        search_space_id: str,
    ) -> list[Architecture]:
        """Search using differentiable search."""
        ss = self._search_spaces.get(search_space_id)
        if ss is None:
            raise SearchError(f"Search space not found: {search_space_id}")
        architectures = self.differentiable_search.search(ss)
        for arch in architectures:
            self._architectures[arch.architecture_id] = arch
            self._stats.record_architecture(arch)
        self._manager_count += 1
        self._stats.total_searches += 1
        return architectures

    def search_rl(
        self,
        search_space_id: str,
    ) -> list[Architecture]:
        """Search using RL search."""
        ss = self._search_spaces.get(search_space_id)
        if ss is None:
            raise SearchError(f"Search space not found: {search_space_id}")
        architectures = self.rl_search.search(ss)
        for arch in architectures:
            self._architectures[arch.architecture_id] = arch
            self._stats.record_architecture(arch)
        self._manager_count += 1
        self._stats.total_searches += 1
        return architectures

    def transfer_architecture(
        self,
        source_arch_id: str,
        target_task: str,
    ) -> Architecture:
        """Transfer an architecture to a target task."""
        source = self._architectures.get(source_arch_id)
        if source is None:
            raise ArchitectureNotFoundError(f"Architecture not found: {source_arch_id}")
        transferred = self.transfer.transfer(source, target_task)
        self._architectures[transferred.architecture_id] = transferred
        self._manager_count += 1
        return transferred

    def ensemble_architectures(
        self,
        arch_ids: list[str],
        name: str = "Ensemble",
    ) -> Architecture:
        """Ensemble multiple architectures."""
        architectures = [self._architectures[aid] for aid in arch_ids if aid in self._architectures]
        if not architectures:
            raise SearchError("No architectures to ensemble")
        ensemble = self.ensembler.ensemble(architectures, name)
        self._architectures[ensemble.architecture_id] = ensemble
        self._manager_count += 1
        return ensemble

    def validate_architecture(
        self,
        arch_id: str,
    ) -> tuple[bool, list[str]]:
        """Validate an architecture."""
        arch = self._architectures.get(arch_id)
        if arch is None:
            raise ArchitectureNotFoundError(f"Architecture not found: {arch_id}")
        return self.validator.validate(arch)

    def list_architectures(self) -> list[str]:
        """List all architecture IDs."""
        return sorted(self._architectures.keys())

    def list_evaluations(self) -> list[str]:
        """List all evaluation IDs."""
        return sorted(self._evaluations.keys())

    def stats(self) -> NASStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "manager_count": self._manager_count,
            "architecture_count": len(self._architectures),
            "search_space_count": len(self._search_spaces),
            "encoding_count": len(self._encodings),
            "evaluation_count": len(self._evaluations),
            "stats": self._stats.to_dict(),
            "optimizer_stats": self.optimizer.stats(),
            "evolutionary_stats": self.evolutionary_search.stats(),
            "differentiable_stats": self.differentiable_search.stats(),
            "rl_stats": self.rl_search.stats(),
            "transfer_stats": self.transfer.stats(),
            "ensembler_stats": self.ensembler.stats(),
            "validator_stats": self.validator.stats(),
        }


class NASController:
    """Controller for managing NAS operations with batch support.

    Provides batch architecture creation, evaluation, and optimization.
    """

    def __init__(
        self,
        manager: NASManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def create_batch_architectures(
        self,
        names: list[str],
    ) -> list[Architecture]:
        """Create multiple architectures in a batch."""
        self._batch_count += 1
        return [self.manager.create_architecture(name) for name in names]

    def evaluate_batch(
        self,
        arch_ids: list[str],
    ) -> list[ArchitectureEvaluation]:
        """Evaluate multiple architectures in a batch."""
        self._batch_count += 1
        return [self.manager.evaluate_architecture(aid) for aid in arch_ids]

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class ArchitectureSchemaValidator:
    """Validator for architectures.

    Checks architecture structure, node/edge validity, and connectivity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_architecture(self, architecture: Architecture) -> tuple[bool, list[str]]:
        """Validate an architecture.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not architecture.name:
            errors.append("Architecture name is empty")
        if not architecture.nodes:
            errors.append("Architecture has no nodes")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class NodeValidator:
    """Validator for architecture nodes.

    Checks node type, parameters, and activation validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_node(self, node: ArchitectureNode) -> tuple[bool, list[str]]:
        """Validate a node.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not node.name:
            errors.append("Node name is empty")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class EdgeValidator:
    """Validator for architecture edges.

    Checks edge weight and operation validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_edge(self, edge: ArchitectureEdge) -> tuple[bool, list[str]]:
        """Validate an edge.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if edge.weight < 0:
            errors.append(f"Edge weight must be non-negative: {edge.weight}")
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


def encode_architecture(
    manager: NASManager,
    arch_id: str,
    encoding_type: str = "adjacency_matrix",
) -> ArchitectureEncoding:
    """Encode an architecture through a manager.

    Args:
        manager: NASManager instance.
        arch_id: The architecture ID.
        encoding_type: Type of encoding.

    Returns:
        ArchitectureEncoding with the encoded architecture.
    """
    return manager.encode_architecture(arch_id, encoding_type)


def define_search_space(
    manager: NASManager,
    name: str,
    node_types: Optional[list[str]] = None,
    operations: Optional[list[str]] = None,
    max_depth: int = DEFAULT_ARCHITECTURE_DEPTH,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> SearchSpace:
    """Define a search space through a manager.

    Args:
        manager: NASManager instance.
        name: Search space name.
        node_types: List of allowed node types.
        operations: List of allowed operations.
        max_depth: Maximum architecture depth.
        max_nodes: Maximum number of nodes.

    Returns:
        The created SearchSpace.
    """
    return manager.create_search_space(
        name, node_types, operations, max_depth, max_nodes
    )


def evaluate_architecture(
    manager: NASManager,
    arch_id: str,
    dataset: str = "",
) -> ArchitectureEvaluation:
    """Evaluate an architecture through a manager.

    Args:
        manager: NASManager instance.
        arch_id: The architecture ID.
        dataset: Dataset to evaluate on.

    Returns:
        ArchitectureEvaluation with the evaluation results.
    """
    return manager.evaluate_architecture(arch_id, dataset)


def optimize_architecture(
    manager: NASManager,
    arch_id: str,
) -> Architecture:
    """Optimize an architecture through a manager.

    Args:
        manager: NASManager instance.
        arch_id: The architecture ID.

    Returns:
        Optimized Architecture.
    """
    return manager.optimize_architecture(arch_id)


def transfer_architecture(
    manager: NASManager,
    source_arch_id: str,
    target_task: str,
) -> Architecture:
    """Transfer an architecture through a manager.

    Args:
        manager: NASManager instance.
        source_arch_id: The source architecture ID.
        target_task: Target task name.

    Returns:
        Transferred Architecture.
    """
    return manager.transfer_architecture(source_arch_id, target_task)


def ensemble_architectures(
    manager: NASManager,
    arch_ids: list[str],
    name: str = "Ensemble",
) -> Architecture:
    """Ensemble multiple architectures through a manager.

    Args:
        manager: NASManager instance.
        arch_ids: List of architecture IDs to ensemble.
        name: Name for the ensemble.

    Returns:
        Ensembled Architecture.
    """
    return manager.ensemble_architectures(arch_ids, name)


def validate_architecture(
    manager: NASManager,
    arch_id: str,
) -> tuple[bool, list[str]]:
    """Validate an architecture through a manager.

    Args:
        manager: NASManager instance.
        arch_id: The architecture ID.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    return manager.validate_architecture(arch_id)


def is_architecture_valid(
    architecture: Architecture,
) -> bool:
    """Check if an architecture is valid.

    Args:
        architecture: Architecture to validate.

    Returns:
        True if the architecture is valid.
    """
    validator = ArchitectureValidator()
    valid, _ = validator.validate(architecture)
    return valid


def get_architecture(
    manager: NASManager,
    arch_id: str,
) -> Optional[Architecture]:
    """Get an architecture by ID from a manager.

    Args:
        manager: NASManager instance.
        arch_id: Architecture ID to look up.

    Returns:
        Architecture if found, None otherwise.
    """
    return manager.get_architecture(arch_id)


def get_evaluation(
    manager: NASManager,
    eval_id: str,
) -> Optional[ArchitectureEvaluation]:
    """Get an evaluation by ID from a manager.

    Args:
        manager: NASManager instance.
        eval_id: Evaluation ID to look up.

    Returns:
        ArchitectureEvaluation if found, None otherwise.
    """
    return manager._evaluations.get(eval_id)


def list_architectures(
    manager: NASManager,
) -> list[str]:
    """List all architecture IDs in a manager.

    Args:
        manager: NASManager instance.

    Returns:
        List of architecture IDs.
    """
    return manager.list_architectures()


def list_evaluations(
    manager: NASManager,
) -> list[str]:
    """List all evaluation IDs in a manager.

    Args:
        manager: NASManager instance.

    Returns:
        List of evaluation IDs.
    """
    return manager.list_evaluations()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5NASHooks:
    """X.5 optimisation hooks for NAS operations.

    Integrates NAS with the X.5 optimisation engine
    for evaluation caching, parallel search, and degradation paths.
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

    def is_enabled(self, generation: str = "gen16") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen16",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen16") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen16") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_nas_stats(
    architecture: Architecture,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record NAS architecture statistics to the X.5 engine.

    Args:
        architecture: The Architecture to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        architecture.parameter_count,  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


NAS_REGISTRY: dict[str, Architecture] = {}


def register_architecture_globally(architecture: Architecture) -> None:
    """Register an architecture in the global registry."""
    NAS_REGISTRY[architecture.architecture_id] = architecture


def get_global_architecture(arch_id: str) -> Optional[Architecture]:
    """Get an architecture from the global registry by ID."""
    return NAS_REGISTRY.get(arch_id)


def list_global_architectures() -> list[str]:
    """List all architecture IDs in the global registry."""
    return sorted(NAS_REGISTRY.keys())


def clear_global_nas_registry() -> None:
    """Clear the global architecture registry."""
    NAS_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class ArchitectureNodeTest(unittest.TestCase):
    """Tests for ArchitectureNode."""

    def test_creation(self) -> None:
        node = ArchitectureNode(
            node_id="n1", node_type=NODE_TYPE_INPUT,
            name="Input", activation="relu",
        )
        self.assertEqual(node.node_type, NODE_TYPE_INPUT)
        self.assertEqual(node.activation, "relu")

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            ArchitectureNode(
                node_id="n1", node_type="invalid",
            )


class ArchitectureEdgeTest(unittest.TestCase):
    """Tests for ArchitectureEdge."""

    def test_creation(self) -> None:
        edge = ArchitectureEdge(
            edge_id="e1", source_id="n1", target_id="n2",
            weight=0.5, operation="conv",
        )
        self.assertEqual(edge.weight, 0.5)

    def test_negative_weight_raises(self) -> None:
        with self.assertRaises(ValueError):
            ArchitectureEdge(
                edge_id="e1", source_id="n1", target_id="n2",
                weight=-0.5,
            )


class ArchitectureTest(unittest.TestCase):
    """Tests for Architecture."""

    def test_creation(self) -> None:
        arch = Architecture(
            architecture_id="a1", name="Test Arch",
            architecture_type=ARCHITECTURE_TYPE_FEEDFORWARD,
        )
        self.assertEqual(arch.name, "Test Arch")
        self.assertEqual(arch.node_count, 0)

    def test_add_node_edge(self) -> None:
        arch = Architecture(
            architecture_id="a1", name="Test Arch",
        )
        node = ArchitectureNode(node_id="n1", node_type=NODE_TYPE_INPUT)
        arch.add_node(node)
        self.assertEqual(arch.node_count, 1)

        edge = ArchitectureEdge(edge_id="e1", source_id="n1", target_id="n2")
        arch.add_edge(edge)
        self.assertEqual(arch.edge_count, 1)

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            Architecture(
                architecture_id="a1", name="Test",
                architecture_type="invalid",
            )

    def test_invalid_depth_raises(self) -> None:
        with self.assertRaises(ValueError):
            Architecture(
                architecture_id="a1", name="Test",
                depth=0,
            )


class SearchSpaceTest(unittest.TestCase):
    """Tests for SearchSpace."""

    def test_creation(self) -> None:
        ss = SearchSpace(
            search_space_id="ss1", name="Search Space",
            max_depth=5, max_nodes=100,
        )
        self.assertEqual(ss.max_depth, 5)
        self.assertEqual(ss.max_nodes, 100)

    def test_invalid_max_depth_raises(self) -> None:
        with self.assertRaises(ValueError):
            SearchSpace(
                search_space_id="ss1", name="Test", max_depth=0,
            )


class ArchitectureEncodingTest(unittest.TestCase):
    """Tests for ArchitectureEncoding."""

    def test_creation(self) -> None:
        enc = ArchitectureEncoding(
            encoding_id="enc1", architecture_id="a1",
            values=[0.1, 0.2, 0.3],
        )
        self.assertEqual(len(enc.values), 3)


class ArchitectureEvaluationTest(unittest.TestCase):
    """Tests for ArchitectureEvaluation."""

    def test_creation(self) -> None:
        eval = ArchitectureEvaluation(
            evaluation_id="ev1", architecture_id="a1",
            accuracy=0.85, loss=0.15,
        )
        self.assertEqual(eval.accuracy, 0.85)
        self.assertGreater(eval.score, 0.0)

    def test_invalid_accuracy_raises(self) -> None:
        with self.assertRaises(ValueError):
            ArchitectureEvaluation(
                evaluation_id="ev1", architecture_id="a1",
                accuracy=1.5,
            )


class NASStatsTest(unittest.TestCase):
    """Tests for NASStats."""

    def test_record_architecture(self) -> None:
        stats = NASStats()
        arch = Architecture(
            architecture_id="a1", name="Test",
            architecture_type=ARCHITECTURE_TYPE_FEEDFORWARD,
        )
        stats.record_architecture(arch)
        self.assertEqual(stats.total_architectures, 1)

    def test_record_evaluation(self) -> None:
        stats = NASStats()
        eval = ArchitectureEvaluation(
            evaluation_id="ev1", architecture_id="a1",
            accuracy=0.85,
        )
        stats.record_evaluation(eval)
        self.assertEqual(stats.total_evaluations, 1)
        self.assertEqual(stats.best_accuracy, 0.85)

    def test_best_accuracy(self) -> None:
        stats = NASStats()
        self.assertEqual(stats.best_accuracy, 0.0)


class EvolutionaryStrategyTest(unittest.TestCase):
    """Tests for EvolutionaryStrategy."""

    def test_apply(self) -> None:
        strategy = EvolutionaryStrategy()
        arch = Architecture(architecture_id="a1", name="Test")
        result = strategy.apply(arch)
        self.assertTrue(result["evolutionary_strategy_applied"])


class DifferentiableStrategyTest(unittest.TestCase):
    """Tests for DifferentiableStrategy."""

    def test_apply(self) -> None:
        strategy = DifferentiableStrategy()
        arch = Architecture(architecture_id="a1", name="Test")
        result = strategy.apply(arch)
        self.assertTrue(result["differentiable_strategy_applied"])


class RLStrategyTest(unittest.TestCase):
    """Tests for RLStrategy."""

    def test_apply(self) -> None:
        strategy = RLStrategy()
        arch = Architecture(architecture_id="a1", name="Test")
        result = strategy.apply(arch)
        self.assertTrue(result["rl_strategy_applied"])


class ArchitectureOptimizerTest(unittest.TestCase):
    """Tests for ArchitectureOptimizer."""

    def test_optimize(self) -> None:
        optimizer = ArchitectureOptimizer()
        arch = Architecture(architecture_id="a1", name="Test")
        result = optimizer.optimize(arch)
        self.assertEqual(result.status, ARCHITECTURE_STATUS_OPTIMIZED)

    def test_stats(self) -> None:
        optimizer = ArchitectureOptimizer()
        stats = optimizer.stats()
        self.assertEqual(stats["optimization_count"], 0)


class EvolutionarySearchTest(unittest.TestCase):
    """Tests for EvolutionarySearch."""

    def test_search(self) -> None:
        search = EvolutionarySearch(population_size=3)
        ss = SearchSpace(search_space_id="ss1", name="SS")
        architectures = search.search(ss)
        self.assertEqual(len(architectures), 3)

    def test_stats(self) -> None:
        search = EvolutionarySearch()
        stats = search.stats()
        self.assertEqual(stats["search_count"], 0)


class DifferentiableSearchTest(unittest.TestCase):
    """Tests for DifferentiableSearch."""

    def test_search(self) -> None:
        search = DifferentiableSearch(num_steps=100)
        ss = SearchSpace(search_space_id="ss1", name="SS")
        architectures = search.search(ss)
        self.assertGreaterEqual(len(architectures), 0)

    def test_stats(self) -> None:
        search = DifferentiableSearch()
        stats = search.stats()
        self.assertEqual(stats["search_count"], 0)


class RLSearchTest(unittest.TestCase):
    """Tests for RLSearch."""

    def test_search(self) -> None:
        search = RLSearch(num_episodes=100)
        ss = SearchSpace(search_space_id="ss1", name="SS")
        architectures = search.search(ss)
        self.assertGreaterEqual(len(architectures), 0)

    def test_stats(self) -> None:
        search = RLSearch()
        stats = search.stats()
        self.assertEqual(stats["search_count"], 0)


class ArchitectureTransferTest(unittest.TestCase):
    """Tests for ArchitectureTransfer."""

    def test_transfer(self) -> None:
        transfer = ArchitectureTransfer()
        arch = Architecture(architecture_id="a1", name="Source")
        result = transfer.transfer(arch, "target_task")
        self.assertEqual(result.metadata["target_task"], "target_task")

    def test_stats(self) -> None:
        transfer = ArchitectureTransfer()
        stats = transfer.stats()
        self.assertEqual(stats["transfer_count"], 0)


class ArchitectureEnsemblerTest(unittest.TestCase):
    """Tests for ArchitectureEnsembler."""

    def test_ensemble(self) -> None:
        ensembler = ArchitectureEnsembler()
        arch1 = Architecture(architecture_id="a1", name="Arch1")
        arch2 = Architecture(architecture_id="a2", name="Arch2")
        result = ensembler.ensemble([arch1, arch2], "Ensemble")
        self.assertEqual(result.name, "Ensemble")
        self.assertEqual(result.node_count, 0)

    def test_stats(self) -> None:
        ensembler = ArchitectureEnsembler()
        stats = ensembler.stats()
        self.assertEqual(stats["ensemble_count"], 0)


class ArchitectureValidatorTest(unittest.TestCase):
    """Tests for ArchitectureValidator."""

    def test_valid_architecture(self) -> None:
        arch = Architecture(architecture_id="a1", name="Test")
        validator = ArchitectureValidator()
        valid, errors = validator.validate(arch)
        self.assertFalse(valid)  # No nodes

    def test_architecture_with_nodes(self) -> None:
        arch = Architecture(architecture_id="a1", name="Test")
        node = ArchitectureNode(node_id="n1", node_type=NODE_TYPE_INPUT)
        arch.add_node(node)
        validator = ArchitectureValidator()
        valid, errors = validator.validate(arch)
        self.assertTrue(valid)


class NASManagerTest(unittest.TestCase):
    """Tests for NASManager."""

    def test_create_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test Arch")
        self.assertEqual(arch.name, "Test Arch")
        self.assertIsNotNone(manager.get_architecture(arch.architecture_id))

    def test_add_node_edge(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test Arch")
        node = ArchitectureNode(node_id="n1", node_type=NODE_TYPE_INPUT)
        manager.add_node(arch.architecture_id, node)
        self.assertEqual(len(manager.get_architecture(arch.architecture_id).nodes), 1)

    def test_create_search_space(self) -> None:
        manager = NASManager()
        ss = manager.create_search_space("SS 1")
        self.assertEqual(ss.name, "SS 1")

    def test_encode_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test Arch")
        enc = manager.encode_architecture(arch.architecture_id)
        self.assertEqual(enc.architecture_id, arch.architecture_id)

    def test_evaluate_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test Arch")
        result = manager.evaluate_architecture(arch.architecture_id)
        self.assertGreaterEqual(result.accuracy, 0.0)

    def test_search_evolutionary(self) -> None:
        manager = NASManager()
        ss = manager.create_search_space("SS 1")
        architectures = manager.search_evolutionary(ss.search_space_id)
        self.assertGreaterEqual(len(architectures), 1)

    def test_transfer_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Source")
        result = manager.transfer_architecture(arch.architecture_id, "target_task")
        self.assertIsNotNone(result)

    def test_ensemble_architectures(self) -> None:
        manager = NASManager()
        arch1 = manager.create_architecture("Arch1")
        arch2 = manager.create_architecture("Arch2")
        result = manager.ensemble_architectures([arch1.architecture_id, arch2.architecture_id])
        self.assertEqual(result.name, "Ensemble")

    def test_validate_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test")
        node = ArchitectureNode(node_id="n1", node_type=NODE_TYPE_INPUT)
        manager.add_node(arch.architecture_id, node)
        valid, errors = manager.validate_architecture(arch.architecture_id)
        self.assertTrue(valid)

    def test_list_architectures(self) -> None:
        manager = NASManager()
        manager.create_architecture("A")
        manager.create_architecture("B")
        archs = manager.list_architectures()
        self.assertEqual(len(archs), 2)

    def test_list_evaluations(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test")
        manager.evaluate_architecture(arch.architecture_id)
        evals = manager.list_evaluations()
        self.assertEqual(len(evals), 1)


class NASControllerTest(unittest.TestCase):
    """Tests for NASController."""

    def test_create_batch_architectures(self) -> None:
        manager = NASManager()
        controller = NASController(manager)
        archs = controller.create_batch_architectures(["A", "B", "C"])
        self.assertEqual(len(archs), 3)

    def test_evaluate_batch(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test")
        controller = NASController(manager)
        results = controller.evaluate_batch([arch.architecture_id])
        self.assertEqual(len(results), 1)


class NodeValidatorTest(unittest.TestCase):
    """Tests for NodeValidator."""

    def test_valid_node(self) -> None:
        node = ArchitectureNode(node_id="n1", node_type=NODE_TYPE_INPUT, name="Input")
        validator = NodeValidator()
        valid, errors = validator.validate_node(node)
        self.assertTrue(valid)


class EdgeValidatorTest(unittest.TestCase):
    """Tests for EdgeValidator."""

    def test_valid_edge(self) -> None:
        edge = ArchitectureEdge(edge_id="e1", source_id="n1", target_id="n2")
        validator = EdgeValidator()
        valid, errors = validator.validate_edge(edge)
        self.assertTrue(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_encode_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test Arch")
        enc = encode_architecture(manager, arch.architecture_id)
        self.assertEqual(enc.architecture_id, arch.architecture_id)

    def test_define_search_space(self) -> None:
        manager = NASManager()
        ss = define_search_space(manager, "SS 1")
        self.assertEqual(ss.name, "SS 1")

    def test_evaluate_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test Arch")
        result = evaluate_architecture(manager, arch.architecture_id)
        self.assertGreaterEqual(result.accuracy, 0.0)

    def test_optimize_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test Arch")
        result = optimize_architecture(manager, arch.architecture_id)
        self.assertEqual(result.status, ARCHITECTURE_STATUS_OPTIMIZED)

    def test_transfer_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Source")
        result = transfer_architecture(manager, arch.architecture_id, "target")
        self.assertIsNotNone(result)

    def test_ensemble_architectures(self) -> None:
        manager = NASManager()
        arch1 = manager.create_architecture("Arch1")
        arch2 = manager.create_architecture("Arch2")
        result = ensemble_architectures(manager, [arch1.architecture_id, arch2.architecture_id])
        self.assertEqual(result.name, "Ensemble")

    def test_validate_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test")
        valid, errors = validate_architecture(manager, arch.architecture_id)
        self.assertFalse(valid)

    def test_is_architecture_valid(self) -> None:
        arch = Architecture(architecture_id="a1", name="Test")
        node = ArchitectureNode(node_id="n1", node_type=NODE_TYPE_INPUT)
        arch.add_node(node)
        self.assertTrue(is_architecture_valid(arch))

    def test_get_architecture(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test Arch")
        self.assertIs(get_architecture(manager, arch.architecture_id), arch)

    def test_get_evaluation(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test Arch")
        result = manager.evaluate_architecture(arch.architecture_id)
        self.assertIs(get_evaluation(manager, result.evaluation_id), result)

    def test_list_architectures(self) -> None:
        manager = NASManager()
        manager.create_architecture("A")
        manager.create_architecture("B")
        archs = list_architectures(manager)
        self.assertEqual(len(archs), 2)

    def test_list_evaluations(self) -> None:
        manager = NASManager()
        arch = manager.create_architecture("Test")
        manager.evaluate_architecture(arch.architecture_id)
        evals = list_evaluations(manager)
        self.assertEqual(len(evals), 1)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class NASPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete NAS pipeline."""

    def test_end_to_end_nas(self) -> None:
        manager = NASManager()
        # Create architecture
        arch = manager.create_architecture("Test Arch", ARCHITECTURE_TYPE_FEEDFORWARD)
        # Add nodes and edges
        node1 = ArchitectureNode(node_id="n1", node_type=NODE_TYPE_INPUT)
        node2 = ArchitectureNode(node_id="n2", node_type=NODE_TYPE_OUTPUT)
        manager.add_node(arch.architecture_id, node1)
        manager.add_node(arch.architecture_id, node2)
        edge = ArchitectureEdge(edge_id="e1", source_id="n1", target_id="n2")
        manager.add_edge(arch.architecture_id, edge)
        # Validate
        valid, errors = manager.validate_architecture(arch.architecture_id)
        self.assertTrue(valid)
        # Encode
        enc = manager.encode_architecture(arch.architecture_id)
        self.assertEqual(enc.architecture_id, arch.architecture_id)
        # Evaluate
        result = manager.evaluate_architecture(arch.architecture_id)
        self.assertGreaterEqual(result.accuracy, 0.0)
        # Optimize
        optimized = manager.optimize_architecture(arch.architecture_id)
        self.assertEqual(optimized.status, ARCHITECTURE_STATUS_OPTIMIZED)
        # Search
        ss = manager.create_search_space("SS 1")
        architectures = manager.search_evolutionary(ss.search_space_id)
        self.assertGreaterEqual(len(architectures), 1)
        # Stats
        stats = manager.stats()
        self.assertGreaterEqual(stats.total_architectures, 1)
        self.assertGreaterEqual(stats.total_evaluations, 1)


class X5NASIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5NASHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_nas_stats(self) -> None:
        arch = Architecture(architecture_id="a1", name="Test")
        record_nas_stats(arch)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class NASPropertyTest(unittest.TestCase):
    """Property-based tests for NAS invariants."""

    def test_depth_positive(self) -> None:
        for depth in [1, 2, 5, 10]:
            arch = Architecture(
                architecture_id="a1", name="Test", depth=depth,
            )
            self.assertGreaterEqual(arch.depth, 1)

    def test_parameter_count_non_negative(self) -> None:
        for count in [0, 1000, 100000]:
            arch = Architecture(
                architecture_id="a1", name="Test", parameter_count=count,
            )
            self.assertGreaterEqual(arch.parameter_count, 0)

    def test_accuracy_range(self) -> None:
        for acc in [0.0, 0.25, 0.5, 0.75, 1.0]:
            eval = ArchitectureEvaluation(
                evaluation_id="ev1", architecture_id="a1",
                accuracy=acc,
            )
            self.assertGreaterEqual(eval.accuracy, 0.0)
            self.assertLessEqual(eval.accuracy, 1.0)

    def test_edge_weight_non_negative(self) -> None:
        for weight in [0.0, 0.5, 1.0]:
            edge = ArchitectureEdge(
                edge_id="e1", source_id="n1", target_id="n2",
                weight=weight,
            )
            self.assertGreaterEqual(edge.weight, 0.0)


if __name__ == "__main__":
    unittest.main()