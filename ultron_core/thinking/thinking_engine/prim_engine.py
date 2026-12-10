"""
Prim's algorithm engine for the thinking engine.

Provides Prim definitions, Prim graphs, Prim minimum spanning trees,
Prim edges, Prim results, and Prim configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid
import heapq


@dataclass
class PrimNode:
    """A single Prim's algorithm node."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state: str = ""
    key: float = float("inf")
    parent_id: Optional[str] = None
    visited: bool = False
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "state": self.state,
            "key": self.key,
            "parent_id": self.parent_id,
            "visited": self.visited,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrimNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            key=data.get("key", float("inf")),
            parent_id=data.get("parent_id"),
            visited=data.get("visited", False),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrimNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __lt__(self, other: "PrimNode") -> bool:
        return self.key < other.key

    def __str__(self) -> str:
        return f"PrimNode(state={self.state[:20]}, key={self.key:.3f})"


@dataclass
class PrimEdge:
    """An edge in a Prim's MST."""

    edge_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    from_state: str = ""
    to_state: str = ""
    weight: float = 0.0
    in_mst: bool = False
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "weight": self.weight,
            "in_mst": self.in_mst,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrimEdge":
        return cls(
            edge_id=data.get("edge_id", str(uuid.uuid4())[:16]),
            from_state=data.get("from_state", ""),
            to_state=data.get("to_state", ""),
            weight=data.get("weight", 0.0),
            in_mst=data.get("in_mst", False),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrimEdge):
            return NotImplemented
        return self.edge_id == other.edge_id

    def __hash__(self) -> int:
        return hash(self.edge_id)

    def __str__(self) -> str:
        return f"PrimEdge({self.from_state[:8]}->{self.to_state[:8]}, w={self.weight}, mst={self.in_mst})"


@dataclass
class PrimGraph:
    """A graph for Prim's algorithm."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    nodes: dict[str, PrimNode] = field(default_factory=dict)
    edges: dict[str, list[tuple[str, float]]] = field(default_factory=dict)

    def add_node(self, node: PrimNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node

    def add_edge(self, from_state: str, to_state: str, cost: float) -> None:
        """Add an edge to the graph."""
        if from_state not in self.edges:
            self.edges[from_state] = []
        self.edges[from_state].append((to_state, cost))
        if to_state not in self.edges:
            self.edges[to_state] = []
        self.edges[to_state].append((from_state, cost))

    def get_neighbors(self, state: str) -> list[tuple[str, float]]:
        """Get neighbors of a state."""
        return self.edges.get(state, [])

    def node_count(self) -> int:
        """Return the number of nodes."""
        return len(self.nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "edges": {k: v for k, v in self.edges.items()},
            "node_count": self.node_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrimGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            nodes={nid: PrimNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            edges=data.get("edges", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrimGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"PrimGraph({self.name}, nodes={self.node_count()})"


@dataclass
class PrimResult:
    """A Prim's algorithm result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    mst_edges: list[PrimEdge] = field(default_factory=list)
    total_weight: float = 0.0
    nodes_in_mst: int = 0
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "graph_id": self.graph_id,
            "mst_edges": [e.to_dict() for e in self.mst_edges],
            "total_weight": self.total_weight,
            "nodes_in_mst": self.nodes_in_mst,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrimResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            mst_edges=[PrimEdge.from_dict(e) for e in data.get("mst_edges", [])],
            total_weight=data.get("total_weight", 0.0),
            nodes_in_mst=data.get("nodes_in_mst", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrimResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"PrimResult(total_weight={self.total_weight:.3f}, mst_edges={len(self.mst_edges)})"


@dataclass
class PrimSolver:
    """Prim's minimum spanning tree algorithm implementation."""

    solver_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""

    def solve(
        self,
        graph: PrimGraph,
        start: str,
    ) -> PrimResult:
        """Run Prim's algorithm from start node."""
        start_time = time.time()
        if start not in graph.nodes and start not in graph.edges:
            return PrimResult(
                graph_id=graph.graph_id,
                total_weight=0.0,
                nodes_in_mst=0,
                duration_ms=0.0,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                success=False,
                error="start node not found",
            )

        visited: set[str] = set()
        mst_edges: list[PrimEdge] = []
        total_weight = 0.0

        # Start from the given node
        visited.add(start)
        pq: list[tuple[float, str, str]] = []
        for neighbor, cost in graph.get_neighbors(start):
            heapq.heappush(pq, (cost, start, neighbor))

        while pq and len(visited) < len(graph.nodes):
            cost, u, v = heapq.heappop(pq)
            if v in visited:
                continue
            visited.add(v)
            total_weight += cost
            edge = PrimEdge(from_state=u, to_state=v, weight=cost, in_mst=True)
            mst_edges.append(edge)
            for neighbor, ncost in graph.get_neighbors(v):
                if neighbor not in visited:
                    heapq.heappush(pq, (ncost, v, neighbor))

        return PrimResult(
            graph_id=graph.graph_id,
            mst_edges=mst_edges,
            total_weight=total_weight,
            nodes_in_mst=len(visited),
            duration_ms=(time.time() - start_time) * 1000.0,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver_id": self.solver_id,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrimSolver":
        return cls(
            solver_id=data.get("solver_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrimSolver):
            return NotImplemented
        return self.solver_id == other.solver_id

    def __hash__(self) -> int:
        return hash(self.solver_id)

    def __str__(self) -> str:
        return f"PrimSolver({self.name})"


@dataclass
class PrimManager:
    """A manager of Prim graphs, solvers, and results."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    graphs: dict[str, PrimGraph] = field(default_factory=dict)
    solvers: dict[str, PrimSolver] = field(default_factory=dict)
    results: dict[str, PrimResult] = field(default_factory=dict)

    def add_graph(self, graph: PrimGraph) -> None:
        """Add a graph."""
        self.graphs[graph.graph_id] = graph

    def add_solver(self, solver: PrimSolver) -> None:
        """Add a solver."""
        self.solvers[solver.solver_id] = solver

    def add_result(self, result: PrimResult) -> None:
        """Add a result."""
        self.results[result.result_id] = result

    def get_graph(self, graph_id: str) -> Optional[PrimGraph]:
        """Get a graph by ID."""
        return self.graphs.get(graph_id)

    def get_solver(self, solver_id: str) -> Optional[PrimSolver]:
        """Get a solver by ID."""
        return self.solvers.get(solver_id)

    def get_result(self, result_id: str) -> Optional[PrimResult]:
        """Get a result by ID."""
        return self.results.get(result_id)

    def graph_count(self) -> int:
        """Return the number of graphs."""
        return len(self.graphs)

    def solver_count(self) -> int:
        """Return the number of solvers."""
        return len(self.solvers)

    def result_count(self) -> int:
        """Return the number of results."""
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "graphs": {gid: g.to_dict() for gid, g in self.graphs.items()},
            "solvers": {sid: s.to_dict() for sid, s in self.solvers.items()},
            "results": {rid: r.to_dict() for rid, r in self.results.items()},
            "graph_count": self.graph_count(),
            "solver_count": self.solver_count(),
            "result_count": self.result_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrimManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            graphs={gid: PrimGraph.from_dict(g) for gid, g in data.get("graphs", {}).items()},
            solvers={sid: PrimSolver.from_dict(s) for sid, s in data.get("solvers", {}).items()},
            results={rid: PrimResult.from_dict(r) for rid, r in data.get("results", {}).items()},
        )

    def clone(self) -> "PrimManager":
        return PrimManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrimManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"PrimManager({self.name}, graphs={self.graph_count()}, results={self.result_count()})"


@dataclass
class PrimConfig:
    """Prim engine configuration."""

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
    def from_dict(cls, data: dict[str, Any]) -> "PrimConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_graphs=data.get("max_graphs", 1000),
            max_results=data.get("max_results", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrimConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"PrimConfig({self.name})"


__all__ = [
    "PrimNode",
    "PrimEdge",
    "PrimGraph",
    "PrimResult",
    "PrimSolver",
    "PrimManager",
    "PrimConfig",
]