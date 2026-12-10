"""
A* search engine for the thinking engine.

Provides A* definitions, A* nodes, A* graphs, A* heuristics, A* search
results, and A* configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid
import heapq


@dataclass
class AStarNode:
    """A single A* search node."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state: str = ""
    parent_id: Optional[str] = None
    action: Optional[str] = None
    g_score: float = 0.0  # Cost from start
    h_score: float = 0.0  # Heuristic estimate to goal
    f_score: float = 0.0  # g + h
    visited: bool = False
    enabled: bool = True

    @property
    def f(self) -> float:
        """Return the f-score."""
        return self.g_score + self.h_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "state": self.state,
            "parent_id": self.parent_id,
            "action": self.action,
            "g_score": self.g_score,
            "h_score": self.h_score,
            "f_score": self.f_score,
            "visited": self.visited,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AStarNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            parent_id=data.get("parent_id"),
            action=data.get("action"),
            g_score=data.get("g_score", 0.0),
            h_score=data.get("h_score", 0.0),
            f_score=data.get("f_score", 0.0),
            visited=data.get("visited", False),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AStarNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __lt__(self, other: "AStarNode") -> bool:
        return self.f_score < other.f_score

    def __str__(self) -> str:
        return f"AStarNode(state={self.state[:20]}, f={self.f_score:.3f}, g={self.g_score:.3f}, h={self.h_score:.3f})"


@dataclass
class AStarGraph:
    """A graph for A* search."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    nodes: dict[str, AStarNode] = field(default_factory=dict)
    edges: dict[str, list[tuple[str, float]]] = field(default_factory=dict)  # state -> [(neighbor, cost)]

    def add_node(self, node: AStarNode) -> None:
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
    def from_dict(cls, data: dict[str, Any]) -> "AStarGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            nodes={nid: AStarNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            edges=data.get("edges", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AStarGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"AStarGraph({self.name}, nodes={self.node_count()})"


@dataclass
class AStarHeuristic:
    """An A* heuristic function."""

    heuristic_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    heuristic_type: str = "manhattan"  # manhattan, euclidean, chebyshev, custom
    weight: float = 1.0
    enabled: bool = True

    def compute(self, state: str, goal: str) -> float:
        """Compute the heuristic value."""
        # Simple string-based heuristic as placeholder
        if state == goal:
            return 0.0
        return abs(len(state) - len(goal)) * self.weight

    def to_dict(self) -> dict[str, Any]:
        return {
            "heuristic_id": self.heuristic_id,
            "name": self.name,
            "heuristic_type": self.heuristic_type,
            "weight": self.weight,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AStarHeuristic":
        return cls(
            heuristic_id=data.get("heuristic_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            heuristic_type=data.get("heuristic_type", "manhattan"),
            weight=data.get("weight", 1.0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AStarHeuristic):
            return NotImplemented
        return self.heuristic_id == other.heuristic_id

    def __hash__(self) -> int:
        return hash(self.heuristic_id)

    def __str__(self) -> str:
        return f"AStarHeuristic({self.name}, type={self.heuristic_type}, weight={self.weight})"


@dataclass
class AStarResult:
    """An A* search result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    start_state: str = ""
    goal_state: str = ""
    path: list[str] = field(default_factory=list)
    path_cost: float = 0.0
    nodes_expanded: int = 0
    max_frontier_size: int = 0
    duration_ms: float = 0.0
    found: bool = False
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "graph_id": self.graph_id,
            "start_state": self.start_state,
            "goal_state": self.goal_state,
            "path": self.path,
            "path_cost": self.path_cost,
            "nodes_expanded": self.nodes_expanded,
            "max_frontier_size": self.max_frontier_size,
            "duration_ms": self.duration_ms,
            "found": self.found,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AStarResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            start_state=data.get("start_state", ""),
            goal_state=data.get("goal_state", ""),
            path=data.get("path", []),
            path_cost=data.get("path_cost", 0.0),
            nodes_expanded=data.get("nodes_expanded", 0),
            max_frontier_size=data.get("max_frontier_size", 0),
            duration_ms=data.get("duration_ms", 0.0),
            found=data.get("found", False),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AStarResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"AStarResult(found={self.found}, cost={self.path_cost:.3f}, expanded={self.nodes_expanded})"


@dataclass
class AStarSearcher:
    """An A* search algorithm implementation."""

    searcher_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    heuristic: Optional[AStarHeuristic] = None
    max_iterations: int = 10_000

    def search(
        self,
        graph: AStarGraph,
        start: str,
        goal: str,
    ) -> AStarResult:
        """Run A* search from start to goal."""
        start_time = time.time()
        open_set: list[AStarNode] = []
        closed_set: set[str] = set()

        start_node = AStarNode(state=start, g_score=0.0, h_score=0.0)
        if self.heuristic:
            start_node.h_score = self.heuristic.compute(start, goal)
        start_node.f_score = start_node.f

        heapq.heappush(open_set, start_node)
        node_map: dict[str, AStarNode] = {start: start_node}

        iterations = 0
        max_frontier = 0

        while open_set and iterations < self.max_iterations:
            iterations += 1
            max_frontier = max(max_frontier, len(open_set))
            current = heapq.heappop(open_set)

            if current.state in closed_set:
                continue
            closed_set.add(current.state)

            if current.state == goal:
                # Reconstruct path
                path: list[str] = []
                node: Optional[AStarNode] = current
                while node is not None:
                    path.append(node.state)
                    node = node_map.get(node.parent_id) if node.parent_id else None
                path.reverse()
                return AStarResult(
                    graph_id=graph.graph_id,
                    start_state=start,
                    goal_state=goal,
                    path=path,
                    path_cost=current.g_score,
                    nodes_expanded=len(closed_set),
                    max_frontier_size=max_frontier,
                    duration_ms=(time.time() - start_time) * 1000.0,
                    found=True,
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )

            for neighbor, cost in graph.get_neighbors(current.state):
                if neighbor in closed_set:
                    continue
                tentative_g = current.g_score + cost
                neighbor_node = node_map.get(neighbor)
                if neighbor_node is None or tentative_g < neighbor_node.g_score:
                    if self.heuristic:
                        h = self.heuristic.compute(neighbor, goal)
                    else:
                        h = 0.0
                    neighbor_node = AStarNode(
                        state=neighbor,
                        parent_id=current.node_id,
                        action=None,
                        g_score=tentative_g,
                        h_score=h,
                    )
                    neighbor_node.f_score = neighbor_node.f
                    node_map[neighbor] = neighbor_node
                    heapq.heappush(open_set, neighbor_node)

        return AStarResult(
            graph_id=graph.graph_id,
            start_state=start,
            goal_state=goal,
            path=[],
            path_cost=float("inf"),
            nodes_expanded=len(closed_set),
            max_frontier_size=max_frontier,
            duration_ms=(time.time() - start_time) * 1000.0,
            found=False,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "searcher_id": self.searcher_id,
            "name": self.name,
            "heuristic": self.heuristic.to_dict() if self.heuristic else None,
            "max_iterations": self.max_iterations,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AStarSearcher":
        return cls(
            searcher_id=data.get("searcher_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            heuristic=AStarHeuristic.from_dict(data["heuristic"]) if data.get("heuristic") else None,
            max_iterations=data.get("max_iterations", 10_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AStarSearcher):
            return NotImplemented
        return self.searcher_id == other.searcher_id

    def __hash__(self) -> int:
        return hash(self.searcher_id)

    def __str__(self) -> str:
        return f"AStarSearcher({self.name}, max_iter={self.max_iterations})"


@dataclass
class AStarManager:
    """A manager of A* graphs, heuristics, searchers, and results."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    graphs: dict[str, AStarGraph] = field(default_factory=dict)
    heuristics: dict[str, AStarHeuristic] = field(default_factory=dict)
    searchers: dict[str, AStarSearcher] = field(default_factory=dict)
    results: dict[str, AStarResult] = field(default_factory=dict)

    def add_graph(self, graph: AStarGraph) -> None:
        """Add a graph."""
        self.graphs[graph.graph_id] = graph

    def add_heuristic(self, heuristic: AStarHeuristic) -> None:
        """Add a heuristic."""
        self.heuristics[heuristic.heuristic_id] = heuristic

    def add_searcher(self, searcher: AStarSearcher) -> None:
        """Add a searcher."""
        self.searchers[searcher.searcher_id] = searcher

    def add_result(self, result: AStarResult) -> None:
        """Add a result."""
        self.results[result.result_id] = result

    def get_graph(self, graph_id: str) -> Optional[AStarGraph]:
        """Get a graph by ID."""
        return self.graphs.get(graph_id)

    def get_heuristic(self, heuristic_id: str) -> Optional[AStarHeuristic]:
        """Get a heuristic by ID."""
        return self.heuristics.get(heuristic_id)

    def get_searcher(self, searcher_id: str) -> Optional[AStarSearcher]:
        """Get a searcher by ID."""
        return self.searchers.get(searcher_id)

    def get_result(self, result_id: str) -> Optional[AStarResult]:
        """Get a result by ID."""
        return self.results.get(result_id)

    def graph_count(self) -> int:
        """Return the number of graphs."""
        return len(self.graphs)

    def heuristic_count(self) -> int:
        """Return the number of heuristics."""
        return len(self.heuristics)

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
            "heuristics": {hid: h.to_dict() for hid, h in self.heuristics.items()},
            "searchers": {sid: s.to_dict() for sid, s in self.searchers.items()},
            "results": {rid: r.to_dict() for rid, r in self.results.items()},
            "graph_count": self.graph_count(),
            "heuristic_count": self.heuristic_count(),
            "searcher_count": self.searcher_count(),
            "result_count": self.result_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AStarManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            graphs={gid: AStarGraph.from_dict(g) for gid, g in data.get("graphs", {}).items()},
            heuristics={hid: AStarHeuristic.from_dict(h) for hid, h in data.get("heuristics", {}).items()},
            searchers={sid: AStarSearcher.from_dict(s) for sid, s in data.get("searchers", {}).items()},
            results={rid: AStarResult.from_dict(r) for rid, r in data.get("results", {}).items()},
        )

    def clone(self) -> "AStarManager":
        return AStarManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AStarManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"AStarManager({self.name}, graphs={self.graph_count()}, results={self.result_count()})"


@dataclass
class AStarConfig:
    """A* engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_max_iterations: int = 10_000
    default_heuristic_type: str = "manhattan"
    max_graphs: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_max_iterations": self.default_max_iterations,
            "default_heuristic_type": self.default_heuristic_type,
            "max_graphs": self.max_graphs,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AStarConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_max_iterations=data.get("default_max_iterations", 10_000),
            default_heuristic_type=data.get("default_heuristic_type", "manhattan"),
            max_graphs=data.get("max_graphs", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AStarConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"AStarConfig({self.name}, max_iter={self.default_max_iterations})"


__all__ = [
    "AStarNode",
    "AStarGraph",
    "AStarHeuristic",
    "AStarResult",
    "AStarSearcher",
    "AStarManager",
    "AStarConfig",
]