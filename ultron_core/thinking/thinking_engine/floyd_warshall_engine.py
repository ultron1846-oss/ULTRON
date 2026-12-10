"""
Floyd-Warshall engine for the thinking engine.

Provides Floyd-Warshall definitions, Floyd-Warshall graphs, Floyd-Warshall
all-pairs shortest paths, Floyd-Warshall matrices, Floyd-Warshall
results, and Floyd-Warshall configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class FloydWarshallNode:
    """A single Floyd-Warshall graph node."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state: str = ""
    index: int = 0
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "state": self.state,
            "index": self.index,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FloydWarshallNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            index=data.get("index", 0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FloydWarshallNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"FloydWarshallNode(state={self.state[:20]}, idx={self.index})"


@dataclass
class FloydWarshallEdge:
    """An edge in a Floyd-Warshall graph."""

    edge_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    from_state: str = ""
    to_state: str = ""
    weight: float = 0.0
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "weight": self.weight,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FloydWarshallEdge":
        return cls(
            edge_id=data.get("edge_id", str(uuid.uuid4())[:16]),
            from_state=data.get("from_state", ""),
            to_state=data.get("to_state", ""),
            weight=data.get("weight", 0.0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FloydWarshallEdge):
            return NotImplemented
        return self.edge_id == other.edge_id

    def __hash__(self) -> int:
        return hash(self.edge_id)

    def __str__(self) -> str:
        return f"FloydWarshallEdge({self.from_state[:8]}->{self.to_state[:8]}, w={self.weight})"


@dataclass
class FloydWarshallGraph:
    """A graph for Floyd-Warshall algorithm."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    nodes: dict[str, FloydWarshallNode] = field(default_factory=dict)
    edges: list[FloydWarshallEdge] = field(default_factory=list)
    node_to_index: dict[str, int] = field(default_factory=dict)

    def add_node(self, node: FloydWarshallNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node
        node.index = len(self.node_to_index)
        self.node_to_index[node.state] = node.index

    def add_edge(self, edge: FloydWarshallEdge) -> None:
        """Add an edge to the graph."""
        self.edges.append(edge)

    def get_weight(self, from_state: str, to_state: str) -> float:
        """Get the weight of an edge between two states."""
        for edge in self.edges:
            if edge.from_state == from_state and edge.to_state == to_state:
                return edge.weight
        return float("inf")

    def node_count(self) -> int:
        """Return the number of nodes."""
        return len(self.nodes)

    def edge_count(self) -> int:
        """Return the number of edges."""
        return len(self.edges)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "edges": [e.to_dict() for e in self.edges],
            "node_to_index": self.node_to_index,
            "node_count": self.node_count(),
            "edge_count": self.edge_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FloydWarshallGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            nodes={nid: FloydWarshallNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            edges=[FloydWarshallEdge.from_dict(e) for e in data.get("edges", [])],
            node_to_index=data.get("node_to_index", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FloydWarshallGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"FloydWarshallGraph({self.name}, nodes={self.node_count()}, edges={self.edge_count()})"


@dataclass
class FloydWarshallMatrix:
    """A distance matrix for Floyd-Warshall."""

    matrix_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    size: int = 0
    matrix: list[list[float]] = field(default_factory=list)
    next_node: list[list[Optional[str]]] = field(default_factory=list)
    computed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix_id": self.matrix_id,
            "graph_id": self.graph_id,
            "size": self.size,
            "matrix": self.matrix,
            "next_node": self.next_node,
            "computed": self.computed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FloydWarshallMatrix":
        return cls(
            matrix_id=data.get("matrix_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            size=data.get("size", 0),
            matrix=data.get("matrix", []),
            next_node=data.get("next_node", []),
            computed=data.get("computed", False),
        )

    def get_distance(self, i: int, j: int) -> float:
        """Get the distance from node i to node j."""
        if 0 <= i < self.size and 0 <= j < self.size:
            return self.matrix[i][j]
        return float("inf")

    def get_path(self, i: int, j: int) -> list[int]:
        """Get the path from node i to node j."""
        if self.next_node[i][j] is None:
            return []
        path = [i]
        while i != j:
            i = self.next_node[i][j]
            path.append(i)
        return path

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FloydWarshallMatrix):
            return NotImplemented
        return self.matrix_id == other.matrix_id

    def __hash__(self) -> int:
        return hash(self.matrix_id)

    def __str__(self) -> str:
        return f"FloydWarshallMatrix(size={self.size}x{self.size}, computed={self.computed})"


@dataclass
class FloydWarshallResult:
    """A Floyd-Warshall result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    distances: dict[str, dict[str, float]] = field(default_factory=dict)
    paths: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    has_negative_cycle: bool = False
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def get_distance(self, from_state: str, to_state: str) -> float:
        """Get the distance between two states."""
        return self.distances.get(from_state, {}).get(to_state, float("inf"))

    def get_path(self, from_state: str, to_state: str) -> list[str]:
        """Get the shortest path between two states."""
        return self.paths.get(from_state, {}).get(to_state, [])

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "graph_id": self.graph_id,
            "distances": self.distances,
            "paths": self.paths,
            "has_negative_cycle": self.has_negative_cycle,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FloydWarshallResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            distances=data.get("distances", {}),
            paths=data.get("paths", {}),
            has_negative_cycle=data.get("has_negative_cycle", False),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FloydWarshallResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"FloydWarshallResult(neg_cycle={self.has_negative_cycle}, pairs={len(self.distances)})"


@dataclass
class FloydWarshallSolver:
    """Floyd-Warshall all-pairs shortest path algorithm implementation."""

    solver_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""

    def solve(self, graph: FloydWarshallGraph) -> FloydWarshallResult:
        """Run Floyd-Warshall algorithm."""
        start_time = time.time()
        nodes = list(graph.nodes.keys())
        n = len(nodes)

        # Initialize distance matrix
        dist: dict[str, dict[str, float]] = {}
        next_node: dict[str, dict[str, Optional[str]]] = {}
        for i in nodes:
            dist[i] = {}
            next_node[i] = {}
            for j in nodes:
                if i == j:
                    dist[i][j] = 0.0
                    next_node[i][j] = None
                else:
                    w = graph.get_weight(i, j)
                    dist[i][j] = w
                    next_node[i][j] = j if w != float("inf") else None

        # Floyd-Warshall algorithm
        for k in nodes:
            for i in nodes:
                for j in nodes:
                    if dist[i][k] + dist[k][j] < dist[i][j]:
                        dist[i][j] = dist[i][k] + dist[k][j]
                        next_node[i][j] = next_node[i][k]

        # Check for negative cycles
        has_negative_cycle = False
        for i in nodes:
            if dist[i][i] < 0:
                has_negative_cycle = True
                break

        # Build paths
        paths: dict[str, dict[str, list[str]]] = {}
        for i in nodes:
            paths[i] = {}
            for j in nodes:
                if i == j:
                    paths[i][j] = [i]
                elif next_node[i][j] is not None:
                    path = [i]
                    curr = i
                    while curr != j:
                        curr = next_node[curr][j]
                        path.append(curr)
                    paths[i][j] = path
                else:
                    paths[i][j] = []

        return FloydWarshallResult(
            graph_id=graph.graph_id,
            distances=dist,
            paths=paths,
            has_negative_cycle=has_negative_cycle,
            duration_ms=(time.time() - start_time) * 1000.0,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver_id": self.solver_id,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FloydWarshallSolver":
        return cls(
            solver_id=data.get("solver_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FloydWarshallSolver):
            return NotImplemented
        return self.solver_id == other.solver_id

    def __hash__(self) -> int:
        return hash(self.solver_id)

    def __str__(self) -> str:
        return f"FloydWarshallSolver({self.name})"


@dataclass
class FloydWarshallManager:
    """A manager of Floyd-Warshall graphs, solvers, and results."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    graphs: dict[str, FloydWarshallGraph] = field(default_factory=dict)
    solvers: dict[str, FloydWarshallSolver] = field(default_factory=dict)
    results: dict[str, FloydWarshallResult] = field(default_factory=dict)
    matrices: dict[str, FloydWarshallMatrix] = field(default_factory=dict)

    def add_graph(self, graph: FloydWarshallGraph) -> None:
        """Add a graph."""
        self.graphs[graph.graph_id] = graph

    def add_solver(self, solver: FloydWarshallSolver) -> None:
        """Add a solver."""
        self.solvers[solver.solver_id] = solver

    def add_result(self, result: FloydWarshallResult) -> None:
        """Add a result."""
        self.results[result.result_id] = result

    def add_matrix(self, matrix: FloydWarshallMatrix) -> None:
        """Add a matrix."""
        self.matrices[matrix.matrix_id] = matrix

    def get_graph(self, graph_id: str) -> Optional[FloydWarshallGraph]:
        """Get a graph by ID."""
        return self.graphs.get(graph_id)

    def get_solver(self, solver_id: str) -> Optional[FloydWarshallSolver]:
        """Get a solver by ID."""
        return self.solvers.get(solver_id)

    def get_result(self, result_id: str) -> Optional[FloydWarshallResult]:
        """Get a result by ID."""
        return self.results.get(result_id)

    def get_matrix(self, matrix_id: str) -> Optional[FloydWarshallMatrix]:
        """Get a matrix by ID."""
        return self.matrices.get(matrix_id)

    def graph_count(self) -> int:
        """Return the number of graphs."""
        return len(self.graphs)

    def solver_count(self) -> int:
        """Return the number of solvers."""
        return len(self.solvers)

    def result_count(self) -> int:
        """Return the number of results."""
        return len(self.results)

    def matrix_count(self) -> int:
        """Return the number of matrices."""
        return len(self.matrices)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "graphs": {gid: g.to_dict() for gid, g in self.graphs.items()},
            "solvers": {sid: s.to_dict() for sid, s in self.solvers.items()},
            "results": {rid: r.to_dict() for rid, r in self.results.items()},
            "matrices": {mid: m.to_dict() for mid, m in self.matrices.items()},
            "graph_count": self.graph_count(),
            "solver_count": self.solver_count(),
            "result_count": self.result_count(),
            "matrix_count": self.matrix_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FloydWarshallManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            graphs={gid: FloydWarshallGraph.from_dict(g) for gid, g in data.get("graphs", {}).items()},
            solvers={sid: FloydWarshallSolver.from_dict(s) for sid, s in data.get("solvers", {}).items()},
            results={rid: FloydWarshallResult.from_dict(r) for rid, r in data.get("results", {}).items()},
            matrices={mid: FloydWarshallMatrix.from_dict(m) for mid, m in data.get("matrices", {}).items()},
        )

    def clone(self) -> "FloydWarshallManager":
        return FloydWarshallManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FloydWarshallManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"FloydWarshallManager({self.name}, graphs={self.graph_count()}, results={self.result_count()})"


@dataclass
class FloydWarshallConfig:
    """Floyd-Warshall engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_graphs: int = 1000
    max_results: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_graphs": self.max_graphs,
            "max_results": self.max_results,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FloydWarshallConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_graphs=data.get("max_graphs", 1000),
            max_results=data.get("max_results", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FloydWarshallConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"FloydWarshallConfig({self.name})"


__all__ = [
    "FloydWarshallNode",
    "FloydWarshallEdge",
    "FloydWarshallGraph",
    "FloydWarshallMatrix",
    "FloydWarshallResult",
    "FloydWarshallSolver",
    "FloydWarshallManager",
    "FloydWarshallConfig",
]