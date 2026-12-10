"""
Dijkstra's algorithm engine for the thinking engine.

Provides Dijkstra definitions, Dijkstra graphs, Dijkstra shortest paths,
Dijkstra distances, Dijkstra results, and Dijkstra configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid
import heapq


@dataclass
class DijkstraNode:
    """A single Dijkstra search node."""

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
    def from_dict(cls, data: dict[str, Any]) -> "DijkstraNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            parent_id=data.get("parent_id"),
            distance=data.get("distance", float("inf")),
            visited=data.get("visited", False),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DijkstraNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __lt__(self, other: "DijkstraNode") -> bool:
        return self.distance < other.distance

    def __str__(self) -> str:
        return f"DijkstraNode(state={self.state[:20]}, dist={self.distance:.3f})"


@dataclass
class DijkstraGraph:
    """A graph for Dijkstra's algorithm."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    nodes: dict[str, DijkstraNode] = field(default_factory=dict)
    edges: dict[str, list[tuple[str, float]]] = field(default_factory=dict)

    def add_node(self, node: DijkstraNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node

    def add_edge(self, from_state: str, to_state: str, cost: float) -> None:
        """Add an edge to the graph."""
        if from_state not in self.edges:
            self.edges[from_state] = []
        self.edges[from_state].append((to_state, cost))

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
    def from_dict(cls, data: dict[str, Any]) -> "DijkstraGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            nodes={nid: DijkstraNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            edges=data.get("edges", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DijkstraGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"DijkstraGraph({self.name}, nodes={self.node_count()})"


@dataclass
class DijkstraResult:
    """A Dijkstra search result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    start_state: str = ""
    distances: dict[str, float] = field(default_factory=dict)
    predecessors: dict[str, Optional[str]] = field(default_factory=dict)
    nodes_visited: int = 0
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
            "nodes_visited": self.nodes_visited,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DijkstraResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            start_state=data.get("start_state", ""),
            distances=data.get("distances", {}),
            predecessors=data.get("predecessors", {}),
            nodes_visited=data.get("nodes_visited", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DijkstraResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"DijkstraResult(nodes={self.nodes_visited}, targets={len(self.distances)})"


_unused_dijkstra = None


@dataclass
class DijkstraSearcher:
    """Dijkstra's shortest path algorithm implementation."""

    searcher_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""

    def search(
        self,
        graph: DijkstraGraph,
        start: str,
    ) -> DijkstraResult:
        """Run Dijkstra's algorithm from start."""
        start_time = time.time()
        distances: dict[str, float] = {start: 0.0}
        predecessors: dict[str, Optional[str]] = {start: None}
        visited: set[str] = set()

        pq: list[tuple[float, str]] = [(0.0, start)]
        nodes_visited = 0

        while pq:
            current_dist, current = heapq.heappop(pq)
            if current in visited:
                continue
            visited.add(current)
            nodes_visited += 1

            for neighbor, cost in graph.get_neighbors(current):
                if neighbor in visited:
                    continue
                new_dist = current_dist + cost
                if neighbor not in distances or new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    predecessors[neighbor] = current
                    heapq.heappush(pq, (new_dist, neighbor))

        return DijkstraResult(
            graph_id=graph.graph_id,
            start_state=start,
            distances=distances,
            predecessors=predecessors,
            nodes_visited=nodes_visited,
            duration_ms=(time.time() - start_time) * 1000.0,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "searcher_id": self.searcher_id,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DijkstraSearcher":
        return cls(
            searcher_id=data.get("searcher_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DijkstraSearcher):
            return NotImplemented
        return self.searcher_id == other.searcher_id

    def __hash__(self) -> int:
        return hash(self.searcher_id)

    def __str__(self) -> str:
        return f"DijkstraSearcher({self.name})"


@dataclass
class DijkstraManager:
    """A manager of Dijkstra graphs, searchers, and results."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    graphs: dict[str, DijkstraGraph] = field(default_factory=dict)
    searchers: dict[str, DijkstraSearcher] = field(default_factory=dict)
    results: dict[str, DijkstraResult] = field(default_factory=dict)

    def add_graph(self, graph: DijkstraGraph) -> None:
        """Add a graph."""
        self.graphs[graph.graph_id] = graph

    def add_searcher(self, searcher: DijkstraSearcher) -> None:
        """Add a searcher."""
        self.searchers[searcher.searcher_id] = searcher

    def add_result(self, result: DijkstraResult) -> None:
        """Add a result."""
        self.results[result.result_id] = result

    def get_graph(self, graph_id: str) -> Optional[DijkstraGraph]:
        """Get a graph by ID."""
        return self.graphs.get(graph_id)

    def get_searcher(self, searcher_id: str) -> Optional[DijkstraSearcher]:
        """Get a searcher by ID."""
        return self.searchers.get(searcher_id)

    def get_result(self, result_id: str) -> Optional[DijkstraResult]:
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
    def from_dict(cls, data: dict[str, Any]) -> "DijkstraManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            graphs={gid: DijkstraGraph.from_dict(g) for gid, g in data.get("graphs", {}).items()},
            searchers={sid: DijkstraSearcher.from_dict(s) for sid, s in data.get("searchers", {}).items()},
            results={rid: DijkstraResult.from_dict(r) for rid, r in data.get("results", {}).items()},
        )

    def clone(self) -> "DijkstraManager":
        return DijkstraManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DijkstraManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"DijkstraManager({self.name}, graphs={self.graph_count()}, results={self.result_count()})"


@dataclass
class DijkstraConfig:
    """Dijkstra engine configuration."""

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
    def from_dict(cls, data: dict[str, Any]) -> "DijkstraConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_graphs=data.get("max_graphs", 1000),
            max_results=data.get("max_results", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DijkstraConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"DijkstraConfig({self.name})"


__all__ = [
    "DijkstraNode",
    "DijkstraGraph",
    "DijkstraResult",
    "DijkstraSearcher",
    "DijkstraManager",
    "DijkstraConfig",
]