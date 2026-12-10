"""
Topological sort engine for the thinking engine.

Provides topological sort definitions, topological sort graphs,
topological sort orderings, topological sort results, and topological
sort configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid
from collections import deque


@dataclass
class TopologicalNode:
    """A single topological sort node."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state: str = ""
    in_degree: int = 0
    out_degree: int = 0
    visited: bool = False
    order_index: int = -1
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "state": self.state,
            "in_degree": self.in_degree,
            "out_degree": self.out_degree,
            "visited": self.visited,
            "order_index": self.order_index,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TopologicalNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            in_degree=data.get("in_degree", 0),
            out_degree=data.get("out_degree", 0),
            visited=data.get("visited", False),
            order_index=data.get("order_index", -1),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TopologicalNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"TopologicalNode(state={self.state[:20]}, order={self.order_index})"


@dataclass
class TopologicalEdge:
    """An edge in a topological sort graph."""

    edge_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    from_state: str = ""
    to_state: str = ""
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TopologicalEdge":
        return cls(
            edge_id=data.get("edge_id", str(uuid.uuid4())[:16]),
            from_state=data.get("from_state", ""),
            to_state=data.get("to_state", ""),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TopologicalEdge):
            return NotImplemented
        return self.edge_id == other.edge_id

    def __hash__(self) -> int:
        return hash(self.edge_id)

    def __str__(self) -> str:
        return f"TopologicalEdge({self.from_state[:8]}->{self.to_state[:8]})"


@dataclass
class TopologicalGraph:
    """A directed graph for topological sort."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    nodes: dict[str, TopologicalNode] = field(default_factory=dict)
    edges: dict[str, list[str]] = field(default_factory=dict)  # from_state -> [to_state]

    def add_node(self, node: TopologicalNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node

    def add_edge(self, from_state: str, to_state: str) -> None:
        """Add a directed edge to the graph."""
        if from_state not in self.edges:
            self.edges[from_state] = []
        if to_state not in self.edges[from_state]:
            self.edges[from_state].append(to_state)
        # Update degrees
        if from_state in self.nodes:
            self.nodes[from_state].out_degree += 1
        if to_state in self.nodes:
            self.nodes[to_state].in_degree += 1

    def get_neighbors(self, state: str) -> list[str]:
        """Get outgoing neighbors of a state."""
        return self.edges.get(state, [])

    def get_predecessors(self, state: str) -> list[str]:
        """Get incoming predecessors of a state."""
        preds = []
        for from_state, tos in self.edges.items():
            if state in tos:
                preds.append(from_state)
        return preds

    def node_count(self) -> int:
        """Return the number of nodes."""
        return len(self.nodes)

    def edge_count(self) -> int:
        """Return the number of edges."""
        return sum(len(v) for v in self.edges.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "edges": {k: v for k, v in self.edges.items()},
            "node_count": self.node_count(),
            "edge_count": self.edge_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TopologicalGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            nodes={nid: TopologicalNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            edges=data.get("edges", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TopologicalGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"TopologicalGraph({self.name}, nodes={self.node_count()}, edges={self.edge_count()})"


@dataclass
class TopologicalOrder:
    """A topological ordering result."""

    order_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    ordering: list[str] = field(default_factory=list)
    order_index: dict[str, int] = field(default_factory=dict)
    has_cycle: bool = False
    nodes_in_order: int = 0
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def position_of(self, state: str) -> int:
        """Get the position of a state in the ordering."""
        return self.order_index.get(state, -1)

    def is_before(self, state1: str, state2: str) -> bool:
        """Check if state1 comes before state2 in the ordering."""
        p1 = self.order_index.get(state1, -1)
        p2 = self.order_index.get(state2, -1)
        return p1 >= 0 and p2 >= 0 and p1 < p2

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "graph_id": self.graph_id,
            "ordering": self.ordering,
            "order_index": self.order_index,
            "has_cycle": self.has_cycle,
            "nodes_in_order": self.nodes_in_order,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TopologicalOrder":
        return cls(
            order_id=data.get("order_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            ordering=data.get("ordering", []),
            order_index=data.get("order_index", {}),
            has_cycle=data.get("has_cycle", False),
            nodes_in_order=data.get("nodes_in_order", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TopologicalOrder):
            return NotImplemented
        return self.order_id == other.order_id

    def __hash__(self) -> int:
        return hash(self.order_id)

    def __str__(self) -> str:
        return f"TopologicalOrder(nodes={self.nodes_in_order}, cycle={self.has_cycle})"


@dataclass
class TopologicalSorter:
    """Topological sort algorithm implementation."""

    sorter_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""

    def sort(self, graph: TopologicalGraph) -> TopologicalOrder:
        """Run Kahn's algorithm for topological sort."""
        start_time = time.time()
        in_degree: dict[str, int] = {state: node.in_degree for state, node in graph.nodes.items()}

        # Kahn's algorithm
        queue: deque[str] = deque()
        for state, deg in in_degree.items():
            if deg == 0:
                queue.append(state)

        ordering: list[str] = []
        while queue:
            current = queue.popleft()
            ordering.append(current)
            for neighbor in graph.get_neighbors(current):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        has_cycle = len(ordering) < len(graph.nodes)
        order_index = {state: i for i, state in enumerate(ordering)}

        return TopologicalOrder(
            graph_id=graph.graph_id,
            ordering=ordering,
            order_index=order_index,
            has_cycle=has_cycle,
            nodes_in_order=len(ordering),
            duration_ms=(time.time() - start_time) * 1000.0,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sorter_id": self.sorter_id,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TopologicalSorter":
        return cls(
            sorter_id=data.get("sorter_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TopologicalSorter):
            return NotImplemented
        return self.sorter_id == other.sorter_id

    def __hash__(self) -> int:
        return hash(self.sorter_id)

    def __str__(self) -> str:
        return f"TopologicalSorter({self.name})"


@dataclass
class TopologicalManager:
    """A manager of topological graphs, sorters, and orders."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    graphs: dict[str, TopologicalGraph] = field(default_factory=dict)
    sorters: dict[str, TopologicalSorter] = field(default_factory=dict)
    orders: dict[str, TopologicalOrder] = field(default_factory=dict)

    def add_graph(self, graph: TopologicalGraph) -> None:
        """Add a graph."""
        self.graphs[graph.graph_id] = graph

    def add_sorter(self, sorter: TopologicalSorter) -> None:
        """Add a sorter."""
        self.sorters[sorter.sorter_id] = sorter

    def add_order(self, order: TopologicalOrder) -> None:
        """Add an order."""
        self.orders[order.order_id] = order

    def get_graph(self, graph_id: str) -> Optional[TopologicalGraph]:
        """Get a graph by ID."""
        return self.graphs.get(graph_id)

    def get_sorter(self, sorter_id: str) -> Optional[TopologicalSorter]:
        """Get a sorter by ID."""
        return self.sorters.get(sorter_id)

    def get_order(self, order_id: str) -> Optional[TopologicalOrder]:
        """Get an order by ID."""
        return self.orders.get(order_id)

    def graph_count(self) -> int:
        """Return the number of graphs."""
        return len(self.graphs)

    def sorter_count(self) -> int:
        """Return the number of sorters."""
        return len(self.sorters)

    def order_count(self) -> int:
        """Return the number of orders."""
        return len(self.orders)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "graphs": {gid: g.to_dict() for gid, g in self.graphs.items()},
            "sorters": {sid: s.to_dict() for sid, s in self.sorters.items()},
            "orders": {oid: o.to_dict() for oid, o in self.orders.items()},
            "graph_count": self.graph_count(),
            "sorter_count": self.sorter_count(),
            "order_count": self.order_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TopologicalManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            graphs={gid: TopologicalGraph.from_dict(g) for gid, g in data.get("graphs", {}).items()},
            sorters={sid: TopologicalSorter.from_dict(s) for sid, s in data.get("sorters", {}).items()},
            orders={oid: TopologicalOrder.from_dict(o) for oid, o in data.get("orders", {}).items()},
        )

    def clone(self) -> "TopologicalManager":
        return TopologicalManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TopologicalManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"TopologicalManager({self.name}, graphs={self.graph_count()}, orders={self.order_count()})"


@dataclass
class TopologicalConfig:
    """Topological sort engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_graphs: int = 1000
    max_orders: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_graphs": self.max_graphs,
            "max_orders": self.max_orders,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TopologicalConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_graphs=data.get("max_graphs", 1000),
            max_orders=data.get("max_orders", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TopologicalConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"TopologicalConfig({self.name})"


__all__ = [
    "TopologicalNode",
    "TopologicalEdge",
    "TopologicalGraph",
    "TopologicalOrder",
    "TopologicalSorter",
    "TopologicalManager",
    "TopologicalConfig",
]