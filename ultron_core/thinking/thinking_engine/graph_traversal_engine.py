"""
Graph traversal engine for the thinking engine.

Provides graph traversal definitions, BFS and DFS traversals,
traversal results, traversal states, and graph traversal configuration
with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid
from collections import deque


@dataclass
class TraversalState:
    """A single graph traversal state."""

    state_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    node_state: str = ""
    visited: bool = False
    discovery_time: float = 0.0
    finish_time: float = 0.0
    predecessor: Optional[str] = None
    color: str = "white"  # white, gray, black
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "node_state": self.node_state,
            "visited": self.visited,
            "discovery_time": self.discovery_time,
            "finish_time": self.finish_time,
            "predecessor": self.predecessor,
            "color": self.color,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraversalState":
        return cls(
            state_id=data.get("state_id", str(uuid.uuid4())[:16]),
            node_state=data.get("node_state", ""),
            visited=data.get("visited", False),
            discovery_time=data.get("discovery_time", 0.0),
            finish_time=data.get("finish_time", 0.0),
            predecessor=data.get("predecessor"),
            color=data.get("color", "white"),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraversalState):
            return NotImplemented
        return self.state_id == other.state_id

    def __hash__(self) -> int:
        return hash(self.state_id)

    def __str__(self) -> str:
        return f"TraversalState(state={self.node_state[:20]}, color={self.color})"


@dataclass
class TraversalGraph:
    """A graph for graph traversal algorithms."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    states: dict[str, TraversalState] = field(default_factory=dict)
    adjacency: dict[str, list[str]] = field(default_factory=dict)

    def add_state(self, state: TraversalState) -> None:
        """Add a state to the graph."""
        self.states[state.state_id] = state

    def add_edge(self, from_state: str, to_state: str) -> None:
        """Add a directed edge to the graph."""
        if from_state not in self.adjacency:
            self.adjacency[from_state] = []
        if to_state not in self.adjacency[from_state]:
            self.adjacency[from_state].append(to_state)

    def get_neighbors(self, state: str) -> list[str]:
        """Get neighbors of a state."""
        return self.adjacency.get(state, [])

    def state_count(self) -> int:
        """Return the number of states."""
        return len(self.states)

    def edge_count(self) -> int:
        """Return the number of edges."""
        return sum(len(v) for v in self.adjacency.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "states": {sid: s.to_dict() for sid, s in self.states.items()},
            "adjacency": {k: v for k, v in self.adjacency.items()},
            "state_count": self.state_count(),
            "edge_count": self.edge_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraversalGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            states={sid: TraversalState.from_dict(s) for sid, s in data.get("states", {}).items()},
            adjacency=data.get("adjacency", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraversalGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"TraversalGraph({self.name}, states={self.state_count()}, edges={self.edge_count()})"


@dataclass
class BFSResult:
    """A breadth-first search result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    start_state: str = ""
    visited_order: list[str] = field(default_factory=list)
    distances: dict[str, int] = field(default_factory=dict)
    predecessors: dict[str, Optional[str]] = field(default_factory=dict)
    states_visited: int = 0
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

    def get_distance(self, target: str) -> int:
        """Get the distance to a target state."""
        return self.distances.get(target, -1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "graph_id": self.graph_id,
            "start_state": self.start_state,
            "visited_order": self.visited_order,
            "distances": self.distances,
            "predecessors": {k: v for k, v in self.predecessors.items()},
            "states_visited": self.states_visited,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BFSResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            start_state=data.get("start_state", ""),
            visited_order=data.get("visited_order", []),
            distances=data.get("distances", {}),
            predecessors=data.get("predecessors", {}),
            states_visited=data.get("states_visited", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BFSResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"BFSResult(visited={self.states_visited}, targets={len(self.distances)})"


@dataclass
class DFSResult:
    """A depth-first search result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    start_state: str = ""
    visited_order: list[str] = field(default_factory=list)
    finish_order: list[str] = field(default_factory=list)
    discovery_times: dict[str, float] = field(default_factory=dict)
    finish_times: dict[str, float] = field(default_factory=dict)
    predecessors: dict[str, Optional[str]] = field(default_factory=dict)
    states_visited: int = 0
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "graph_id": self.graph_id,
            "start_state": self.start_state,
            "visited_order": self.visited_order,
            "finish_order": self.finish_order,
            "discovery_times": self.discovery_times,
            "finish_times": self.finish_times,
            "predecessors": {k: v for k, v in self.predecessors.items()},
            "states_visited": self.states_visited,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DFSResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            start_state=data.get("start_state", ""),
            visited_order=data.get("visited_order", []),
            finish_order=data.get("finish_order", []),
            discovery_times=data.get("discovery_times", {}),
            finish_times=data.get("finish_times", {}),
            predecessors=data.get("predecessors", {}),
            states_visited=data.get("states_visited", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DFSResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"DFSResult(visited={self.states_visited}, finish_order={len(self.finish_order)})"


@dataclass
class GraphTraversal:
    """Graph traversal algorithm implementation (BFS and DFS)."""

    traversal_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""

    def bfs(self, graph: TraversalGraph, start: str) -> BFSResult:
        """Run breadth-first search from start."""
        start_time = time.time()
        visited: set[str] = set()
        queue: deque[str] = deque([start])
        visited.add(start)
        visited_order: list[str] = [start]
        distances: dict[str, int] = {start: 0}
        predecessors: dict[str, Optional[str]] = {start: None}

        while queue:
            current = queue.popleft()
            for neighbor in graph.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
                    visited_order.append(neighbor)
                    distances[neighbor] = distances[current] + 1
                    predecessors[neighbor] = current

        return BFSResult(
            graph_id=graph.graph_id,
            start_state=start,
            visited_order=visited_order,
            distances=distances,
            predecessors=predecessors,
            states_visited=len(visited),
            duration_ms=(time.time() - start_time) * 1000.0,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def dfs(self, graph: TraversalGraph, start: str) -> DFSResult:
        """Run depth-first search from start."""
        start_time = time.time()
        visited: set[str] = set()
        visited_order: list[str] = []
        finish_order: list[str] = []
        discovery_times: dict[str, float] = {}
        finish_times: dict[str, float] = {}
        predecessors: dict[str, Optional[str]] = {start: None}

        def dfs_visit(node: str, discover_time: float) -> float:
            visited.add(node)
            visited_order.append(node)
            discovery_times[node] = discover_time
            time_val = discover_time + 1.0
            for neighbor in graph.get_neighbors(node):
                if neighbor not in visited:
                    predecessors[neighbor] = node
                    time_val = dfs_visit(neighbor, time_val)
            finish_order.append(node)
            finish_times[node] = time_val + 1.0
            return time_val + 2.0

        dfs_visit(start, 0.0)

        return DFSResult(
            graph_id=graph.graph_id,
            start_state=start,
            visited_order=visited_order,
            finish_order=finish_order,
            discovery_times=discovery_times,
            finish_times=finish_times,
            predecessors=predecessors,
            states_visited=len(visited),
            duration_ms=(time.time() - start_time) * 1000.0,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "traversal_id": self.traversal_id,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphTraversal":
        return cls(
            traversal_id=data.get("traversal_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphTraversal):
            return NotImplemented
        return self.traversal_id == other.traversal_id

    def __hash__(self) -> int:
        return hash(self.traversal_id)

    def __str__(self) -> str:
        return f"GraphTraversal({self.name})"


@dataclass
class TraversalManager:
    """A manager of traversal graphs and results."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    graphs: dict[str, TraversalGraph] = field(default_factory=dict)
    bfs_results: dict[str, BFSResult] = field(default_factory=dict)
    dfs_results: dict[str, DFSResult] = field(default_factory=dict)

    def add_graph(self, graph: TraversalGraph) -> None:
        """Add a graph."""
        self.graphs[graph.graph_id] = graph

    def add_bfs_result(self, result: BFSResult) -> None:
        """Add a BFS result."""
        self.bfs_results[result.result_id] = result

    def add_dfs_result(self, result: DFSResult) -> None:
        """Add a DFS result."""
        self.dfs_results[result.result_id] = result

    def get_graph(self, graph_id: str) -> Optional[TraversalGraph]:
        """Get a graph by ID."""
        return self.graphs.get(graph_id)

    def get_bfs_result(self, result_id: str) -> Optional[BFSResult]:
        """Get a BFS result by ID."""
        return self.bfs_results.get(result_id)

    def get_dfs_result(self, result_id: str) -> Optional[DFSResult]:
        """Get a DFS result by ID."""
        return self.dfs_results.get(result_id)

    def graph_count(self) -> int:
        """Return the number of graphs."""
        return len(self.graphs)

    def bfs_result_count(self) -> int:
        """Return the number of BFS results."""
        return len(self.bfs_results)

    def dfs_result_count(self) -> int:
        """Return the number of DFS results."""
        return len(self.dfs_results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "graphs": {gid: g.to_dict() for gid, g in self.graphs.items()},
            "bfs_results": {rid: r.to_dict() for rid, r in self.bfs_results.items()},
            "dfs_results": {rid: r.to_dict() for rid, r in self.dfs_results.items()},
            "graph_count": self.graph_count(),
            "bfs_result_count": self.bfs_result_count(),
            "dfs_result_count": self.dfs_result_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraversalManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            graphs={gid: TraversalGraph.from_dict(g) for gid, g in data.get("graphs", {}).items()},
            bfs_results={rid: BFSResult.from_dict(r) for rid, r in data.get("bfs_results", {}).items()},
            dfs_results={rid: DFSResult.from_dict(r) for rid, r in data.get("dfs_results", {}).items()},
        )

    def clone(self) -> "TraversalManager":
        return TraversalManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraversalManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"TraversalManager({self.name}, graphs={self.graph_count()}, bfs={self.bfs_result_count()}, dfs={self.dfs_result_count()})"


@dataclass
class TraversalConfig:
    """Graph traversal engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_graphs: int = 1000
    max_bfs_results: int = 1000
    max_dfs_results: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_graphs": self.max_graphs,
            "max_bfs_results": self.max_bfs_results,
            "max_dfs_results": self.max_dfs_results,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraversalConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_graphs=data.get("max_graphs", 1000),
            max_bfs_results=data.get("max_bfs_results", 1000),
            max_dfs_results=data.get("max_dfs_results", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraversalConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"TraversalConfig({self.name})"


__all__ = [
    "TraversalState",
    "TraversalGraph",
    "BFSResult",
    "DFSResult",
    "GraphTraversal",
    "TraversalManager",
    "TraversalConfig",
]