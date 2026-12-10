"""
Bellman-Ford engine for the thinking engine.

Provides Bellman-Ford definitions, Bellman-Ford graphs, Bellman-Ford
shortest paths, Bellman-Ford distances, Bellman-Ford results, and
Bellman-Ford configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class BellmanFordNode:
    """A single Bellman-Ford search node."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state: str = ""
    parent_id: Optional[str] = None
    distance: float = float("inf")
    visited: bool = False
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "state": self.state,
            "parent_id": self.parent_id,
            "distance": self.distance,
            "visited": self.visited,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BellmanFordNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            parent_id=data.get("parent_id"),
            distance=data.get("distance", float("inf")),
            visited=data.get("visited", False),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BellmanFordNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"BellmanFordNode(state={self.state[:20]}, dist={self.distance:.3f})"


@dataclass
class BellmanFordEdge:
    """An edge in a Bellman-Ford graph."""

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
    def from_dict(cls, data: dict[str, Any]) -> "BellmanFordEdge":
        return cls(
            edge_id=data.get("edge_id", str(uuid.uuid4())[:16]),
            from_state=data.get("from_state", ""),
            to_state=data.get("to_state", ""),
            weight=data.get("weight", 0.0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BellmanFordEdge):
            return NotImplemented
        return self.edge_id == other.edge_id

    def __hash__(self) -> int:
        return hash(self.edge_id)

    def __str__(self) -> str:
        return f"BellmanFordEdge({self.from_state[:8]}->{self.to_state[:8]}, w={self.weight})"


@dataclass
class BellmanFordGraph:
    """A graph for Bellman-Ford algorithm."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    nodes: dict[str, BellmanFordNode] = field(default_factory=dict)
    edges: list[BellmanFordEdge] = field(default_factory=list)

    def add_node(self, node: BellmanFordNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node

    def add_edge(self, edge: BellmanFordEdge) -> None:
        """Add an edge to the graph."""
        self.edges.append(edge)

    def get_edges_from(self, state: str) -> list[BellmanFordEdge]:
        """Get all edges from a state."""
        return [e for e in self.edges if e.from_state == state]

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
            "node_count": self.node_count(),
            "edge_count": self.edge_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BellmanFordGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            nodes={nid: BellmanFordNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            edges=[BellmanFordEdge.from_dict(e) for e in data.get("edges", [])],
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BellmanFordGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"BellmanFordGraph({self.name}, nodes={self.node_count()}, edges={self.edge_count()})"


@dataclass
class BellmanFordResult:
    """A Bellman-Ford search result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    start_state: str = ""
    distances: dict[str, float] = field(default_factory=dict)
    predecessors: dict[str, Optional[str]] = field(default_factory=dict)
    has_negative_cycle: bool = False
    nodes_visited: int = 0
    iterations: int = 0
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def get_shortest_path(self, target: str) -> list[str]:
        """Get the shortest path to a target state."""
        path: list[str] = []
        current = target
        while current is not None:
            path.append(current)
            current = self.predecessors.get(current)
        path.reverse()
        return path

    def get_distance(self, target: str) -> float:
        """Get the distance to a target state."""
        return self.distances.get(target, float("inf"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "graph_id": self.graph_id,
            "start_state": self.start_state,
            "distances": self.distances,
            "predecessors": {k: v for k, v in self.predecessors.items()},
            "has_negative_cycle": self.has_negative_cycle,
            "nodes_visited": self.nodes_visited,
            "iterations": self.iterations,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BellmanFordResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            start_state=data.get("start_state", ""),
            distances=data.get("distances", {}),
            predecessors=data.get("predecessors", {}),
            has_negative_cycle=data.get("has_negative_cycle", False),
            nodes_visited=data.get("nodes_visited", 0),
            iterations=data.get("iterations", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BellmanFordResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"BellmanFordResult(nodes={self.nodes_visited}, neg_cycle={self.has_negative_cycle})"


@dataclass
class BellmanFordSearcher:
    """Bellman-Ford shortest path algorithm implementation."""

    searcher_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""

    def search(
        self,
        graph: BellmanFordGraph,
        start: str,
    ) -> BellmanFordResult:
        """Run Bellman-Ford algorithm from start."""
        start_time = time.time()
        distances: dict[str, float] = {start: 0.0}
        predecessors: dict[str, Optional[str]] = {start: None}

        # Initialize all nodes
        for node in graph.nodes.values():
            if node.state != start:
                distances[node.state] = float("inf")
                predecessors[node.state] = None

        # Relax edges |V|-1 times
        num_nodes = len(graph.nodes)
        iterations = 0
        for i in range(num_nodes - 1):
            iterations = i + 1
            updated = False
            for edge in graph.edges:
                if not edge.enabled:
                    continue
                if edge.from_state in distances and distances[edge.from_state] != float("inf"):
                    new_dist = distances[edge.from_state] + edge.weight
                    if new_dist < distances.get(edge.to_state, float("inf")):
                        distances[edge.to_state] = new_dist
                        predecessors[edge.to_state] = edge.from_state
                        updated = True
            if not updated:
                break

        # Check for negative cycles
        has_negative_cycle = False
        for edge in graph.edges:
            if not edge.enabled:
                continue
            if edge.from_state in distances and distances[edge.from_state] != float("inf"):
                new_dist = distances[edge.from_state] + edge.weight
                if new_dist < distances.get(edge.to_state, float("inf")):
                    has_negative_cycle = True
                    break

        nodes_visited = sum(1 for d in distances.values() if d != float("inf"))

        return BellmanFordResult(
            graph_id=graph.graph_id,
            start_state=start,
            distances=distances,
            predecessors=predecessors,
            has_negative_cycle=has_negative_cycle,
            nodes_visited=nodes_visited,
            iterations=iterations,
            duration_ms=(time.time() - start_time) * 1000.0,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "searcher_id": self.searcher_id,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BellmanFordSearcher":
        return cls(
            searcher_id=data.get("searcher_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BellmanFordSearcher):
            return NotImplemented
        return self.searcher_id == other.searcher_id

    def __hash__(self) -> int:
        return hash(self.searcher_id)

    def __str__(self) -> str:
        return f"BellmanFordSearcher({self.name})"


@dataclass
class BellmanFordManager:
    """A manager of Bellman-Ford graphs, searchers, and results."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    graphs: dict[str, BellmanFordGraph] = field(default_factory=dict)
    searchers: dict[str, BellmanFordSearcher] = field(default_factory=dict)
    results: dict[str, BellmanFordResult] = field(default_factory=dict)

    def add_graph(self, graph: BellmanFordGraph) -> None:
        """Add a graph."""
        self.graphs[graph.graph_id] = graph

    def add_searcher(self, searcher: BellmanFordSearcher) -> None:
        """Add a searcher."""
        self.searchers[searcher.searcher_id] = searcher

    def add_result(self, result: BellmanFordResult) -> None:
        """Add a result."""
        self.results[result.result_id] = result

    def get_graph(self, graph_id: str) -> Optional[BellmanFordGraph]:
        """Get a graph by ID."""
        return self.graphs.get(graph_id)

    def get_searcher(self, searcher_id: str) -> Optional[BellmanFordSearcher]:
        """Get a searcher by ID."""
        return self.searchers.get(searcher_id)

    def get_result(self, result_id: str) -> Optional[BellmanFordResult]:
        """Get a result by ID."""
        return self.results.get(result_id)

    def graph_count(self) -> int:
        """Return the number of graphs."""
        return len(self.graphs)

    def searcher_count(self) -> int:
        """Return the number of searchers."""
        return len(self.searchers)

    def result_count(self) -> int:
        """Return the number of results."""
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "graphs": {gid: g.to_dict() for gid, g in self.graphs.items()},
            "searchers": {sid: s.to_dict() for sid, s in self.searchers.items()},
            "results": {rid: r.to_dict() for rid, r in self.results.items()},
            "graph_count": self.graph_count(),
            "searcher_count": self.searcher_count(),
            "result_count": self.result_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BellmanFordManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            graphs={gid: BellmanFordGraph.from_dict(g) for gid, g in data.get("graphs", {}).items()},
            searchers={sid: BellmanFordSearcher.from_dict(s) for sid, s in data.get("searchers", {}).items()},
            results={rid: BellmanFordResult.from_dict(r) for rid, r in data.get("results", {}).items()},
        )

    def clone(self) -> "BellmanFordManager":
        return BellmanFordManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BellmanFordManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"BellmanFordManager({self.name}, graphs={self.graph_count()}, results={self.result_count()})"


@dataclass
class BellmanFordConfig:
    """Bellman-Ford engine configuration."""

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
    def from_dict(cls, data: dict[str, Any]) -> "BellmanFordConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_graphs=data.get("max_graphs", 1000),
            max_results=data.get("max_results", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BellmanFordConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"BellmanFordConfig({self.name})"


__all__ = [
    "BellmanFordNode",
    "BellmanFordEdge",
    "BellmanFordGraph",
    "BellmanFordResult",
    "BellmanFordSearcher",
    "BellmanFordManager",
    "BellmanFordConfig",
]