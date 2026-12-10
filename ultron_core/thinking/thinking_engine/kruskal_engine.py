"""
Kruskal's algorithm engine for the thinking engine.

Provides Kruskal definitions, Kruskal graphs, Kruskal edges, Kruskal
union-find, Kruskal minimum spanning trees, Kruskal results, and Kruskal
configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class KruskalNode:
    """A single Kruskal's algorithm node."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state: str = ""
    parent: str = ""
    rank: int = 0
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "state": self.state,
            "parent": self.parent,
            "rank": self.rank,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KruskalNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            parent=data.get("parent", ""),
            rank=data.get("rank", 0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KruskalNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"KruskalNode(state={self.state[:20]}, rank={self.rank})"


@dataclass
class KruskalEdge:
    """An edge in a Kruskal's algorithm graph."""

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
    def from_dict(cls, data: dict[str, Any]) -> "KruskalEdge":
        return cls(
            edge_id=data.get("edge_id", str(uuid.uuid4())[:16]),
            from_state=data.get("from_state", ""),
            to_state=data.get("to_state", ""),
            weight=data.get("weight", 0.0),
            in_mst=data.get("in_mst", False),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KruskalEdge):
            return NotImplemented
        return self.edge_id == other.edge_id

    def __hash__(self) -> int:
        return hash(self.edge_id)

    def __str__(self) -> str:
        return f"KruskalEdge({self.from_state[:8]}->{self.to_state[:8]}, w={self.weight}, mst={self.in_mst})"


@dataclass
class KruskalUnionFind:
    """Union-find data structure for Kruskal's algorithm."""

    uf_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    parent: dict[str, str] = field(default_factory=dict)
    rank: dict[str, int] = field(default_factory=dict)

    def make_set(self, state: str) -> None:
        """Create a new set for a state."""
        self.parent[state] = state
        self.rank[state] = 0

    def find(self, state: str) -> str:
        """Find the root of a state with path compression."""
        if self.parent[state] != state:
            self.parent[state] = self.find(self.parent[state])
        return self.parent[state]

    def union(self, state1: str, state2: str) -> bool:
        """Union two sets. Returns True if merged."""
        root1 = self.find(state1)
        root2 = self.find(state2)
        if root1 == root2:
            return False
        if self.rank[root1] < self.rank[root2]:
            root1, root2 = root2, root1
        self.parent[root2] = root1
        if self.rank[root1] == self.rank[root2]:
            self.rank[root1] += 1
        return True

    def connected(self, state1: str, state2: str) -> bool:
        """Check if two states are connected."""
        return self.find(state1) == self.find(state2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "uf_id": self.uf_id,
            "name": self.name,
            "parent": self.parent,
            "rank": self.rank,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KruskalUnionFind":
        return cls(
            uf_id=data.get("uf_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            parent=data.get("parent", {}),
            rank=data.get("rank", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KruskalUnionFind):
            return NotImplemented
        return self.uf_id == other.uf_id

    def __hash__(self) -> int:
        return hash(self.uf_id)

    def __str__(self) -> str:
        return f"KruskalUnionFind(states={len(self.parent)})"


@dataclass
class KruskalGraph:
    """A graph for Kruskal's algorithm."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    edges: list[KruskalEdge] = field(default_factory=list)
    states: list[str] = field(default_factory=list)

    def add_edge(self, edge: KruskalEdge) -> None:
        """Add an edge to the graph."""
        self.edges.append(edge)
        if edge.from_state not in self.states:
            self.states.append(edge.from_state)
        if edge.to_state not in self.states:
            self.states.append(edge.to_state)

    def edge_count(self) -> int:
        """Return the number of edges."""
        return len(self.edges)

    def state_count(self) -> int:
        """Return the number of states."""
        return len(self.states)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "edges": [e.to_dict() for e in self.edges],
            "states": self.states,
            "edge_count": self.edge_count(),
            "state_count": self.state_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KruskalGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            edges=[KruskalEdge.from_dict(e) for e in data.get("edges", [])],
            states=data.get("states", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KruskalGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"KruskalGraph({self.name}, edges={self.edge_count()}, states={self.state_count()})"


@dataclass
class KruskalResult:
    """A Kruskal's algorithm result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    mst_edges: list[KruskalEdge] = field(default_factory=list)
    total_weight: float = 0.0
    components: int = 0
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
            "components": self.components,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KruskalResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            mst_edges=[KruskalEdge.from_dict(e) for e in data.get("mst_edges", [])],
            total_weight=data.get("total_weight", 0.0),
            components=data.get("components", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KruskalResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"KruskalResult(total_weight={self.total_weight:.3f}, mst_edges={len(self.mst_edges)})"


@dataclass
class KruskalSolver:
    """Kruskal's minimum spanning tree algorithm implementation."""

    solver_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""

    def solve(self, graph: KruskalGraph) -> KruskalResult:
        """Run Kruskal's algorithm."""
        start_time = time.time()
        uf = KruskalUnionFind(name=f"uf_{graph.graph_id}")
        for state in graph.states:
            uf.make_set(state)

        # Sort edges by weight
        sorted_edges = sorted(graph.edges, key=lambda e: e.weight)
        mst_edges: list[KruskalEdge] = []
        total_weight = 0.0

        for edge in sorted_edges:
            if not edge.enabled:
                continue
            if not uf.connected(edge.from_state, edge.to_state):
                uf.union(edge.from_state, edge.to_state)
                edge.in_mst = True
                mst_edges.append(edge)
                total_weight += edge.weight

        # Count connected components
        roots = set()
        for state in graph.states:
            roots.add(uf.find(state))
        components = len(roots)

        return KruskalResult(
            graph_id=graph.graph_id,
            mst_edges=mst_edges,
            total_weight=total_weight,
            components=components,
            duration_ms=(time.time() - start_time) * 1000.0,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver_id": self.solver_id,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KruskalSolver":
        return cls(
            solver_id=data.get("solver_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KruskalSolver):
            return NotImplemented
        return self.solver_id == other.solver_id

    def __hash__(self) -> int:
        return hash(self.solver_id)

    def __str__(self) -> str:
        return f"KruskalSolver({self.name})"


@dataclass
class KruskalManager:
    """A manager of Kruskal graphs, solvers, and results."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    graphs: dict[str, KruskalGraph] = field(default_factory=dict)
    solvers: dict[str, KruskalSolver] = field(default_factory=dict)
    results: dict[str, KruskalResult] = field(default_factory=dict)

    def add_graph(self, graph: KruskalGraph) -> None:
        """Add a graph."""
        self.graphs[graph.graph_id] = graph

    def add_solver(self, solver: KruskalSolver) -> None:
        """Add a solver."""
        self.solvers[solver.solver_id] = solver

    def add_result(self, result: KruskalResult) -> None:
        """Add a result."""
        self.results[result.result_id] = result

    def get_graph(self, graph_id: str) -> Optional[KruskalGraph]:
        """Get a graph by ID."""
        return self.graphs.get(graph_id)

    def get_solver(self, solver_id: str) -> Optional[KruskalSolver]:
        """Get a solver by ID."""
        return self.solvers.get(solver_id)

    def get_result(self, result_id: str) -> Optional[KruskalResult]:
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
    def from_dict(cls, data: dict[str, Any]) -> "KruskalManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            graphs={gid: KruskalGraph.from_dict(g) for gid, g in data.get("graphs", {}).items()},
            solvers={sid: KruskalSolver.from_dict(s) for sid, s in data.get("solvers", {}).items()},
            results={rid: KruskalResult.from_dict(r) for rid, r in data.get("results", {}).items()},
        )

    def clone(self) -> "KruskalManager":
        return KruskalManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KruskalManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"KruskalManager({self.name}, graphs={self.graph_count()}, results={self.result_count()})"


@dataclass
class KruskalConfig:
    """Kruskal engine configuration."""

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
    def from_dict(cls, data: dict[str, Any]) -> "KruskalConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_graphs=data.get("max_graphs", 1000),
            max_results=data.get("max_results", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KruskalConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"KruskalConfig({self.name})"


__all__ = [
    "KruskalNode",
    "KruskalEdge",
    "KruskalUnionFind",
    "KruskalGraph",
    "KruskalResult",
    "KruskalSolver",
    "KruskalManager",
    "KruskalConfig",
]