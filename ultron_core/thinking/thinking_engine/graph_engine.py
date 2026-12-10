"""
Graph engine for the thinking engine.

Provides graph node definitions, graph edge definitions, graph traversal,
graph algorithms, and graph configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class GraphNode:
    """A node in a graph structure."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    label: Optional[str] = None
    properties: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "label": self.label,
            "properties": self.properties,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            label=data.get("label"),
            properties=data.get("properties", {}),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"GraphNode({self.name}, id={self.node_id[:8]}...)"


@dataclass
class GraphEdge:
    """An edge in a graph structure."""

    edge_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    source_id: str = ""
    target_id: str = ""
    label: Optional[str] = None
    weight: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)
    directed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "label": self.label,
            "weight": self.weight,
            "properties": self.properties,
            "directed": self.directed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphEdge":
        return cls(
            edge_id=data.get("edge_id", str(uuid.uuid4())[:16]),
            source_id=data.get("source_id", ""),
            target_id=data.get("target_id", ""),
            label=data.get("label"),
            weight=data.get("weight", 1.0),
            properties=data.get("properties", {}),
            directed=data.get("directed", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphEdge):
            return NotImplemented
        return self.edge_id == other.edge_id

    def __hash__(self) -> int:
        return hash(self.edge_id)

    def __str__(self) -> str:
        return f"GraphEdge({self.source_id[:8]}->{self.target_id[:8]}, weight={self.weight})"


@dataclass
class GraphStructure:
    """A graph structure containing nodes and edges."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    nodes: dict[str, GraphNode] = field(default_factory=dict)
    edges: dict[str, GraphEdge] = field(default_factory=dict)
    directed: bool = True

    def add_node(self, node: GraphNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node

    def add_edge(self, edge: GraphEdge) -> None:
        """Add an edge to the graph."""
        self.edges[edge.edge_id] = edge

    def remove_node(self, node_id: str) -> bool:
        """Remove a node and its edges. Returns True if removed."""
        if node_id not in self.nodes:
            return False
        del self.nodes[node_id]
        edges_to_remove = [
            eid for eid, e in self.edges.items()
            if e.source_id == node_id or e.target_id == node_id
        ]
        for eid in edges_to_remove:
            del self.edges[eid]
        return True

    def get_neighbors(self, node_id: str) -> list[GraphNode]:
        """Get neighboring nodes of a node."""
        neighbors: list[GraphNode] = []
        for edge in self.edges.values():
            if edge.source_id == node_id and edge.target_id in self.nodes:
                neighbors.append(self.nodes[edge.target_id])
            elif not edge.directed and edge.target_id == node_id and edge.source_id in self.nodes:
                neighbors.append(self.nodes[edge.source_id])
        return neighbors

    def get_edges(self, node_id: str) -> list[GraphEdge]:
        """Get all edges connected to a node."""
        return [
            e for e in self.edges.values()
            if e.source_id == node_id or e.target_id == node_id
        ]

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
            "edges": {eid: e.to_dict() for eid, e in self.edges.items()},
            "directed": self.directed,
            "node_count": self.node_count(),
            "edge_count": self.edge_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphStructure":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            nodes={nid: GraphNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            edges={eid: GraphEdge.from_dict(e) for eid, e in data.get("edges", {}).items()},
            directed=data.get("directed", True),
        )

    def clone(self) -> "GraphStructure":
        return GraphStructure.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphStructure):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"GraphStructure({self.name}, nodes={self.node_count()}, edges={self.edge_count()})"


@dataclass
class GraphTraversal:
    """A graph traversal result."""

    traversal_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    graph_id: str = ""
    start_node_id: str = ""
    algorithm: str = "bfs"  # bfs, dfs, dijkstra, astar
    visited_nodes: list[str] = field(default_factory=list)
    traversal_order: list[str] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "traversal_id": self.traversal_id,
            "graph_id": self.graph_id,
            "start_node_id": self.start_node_id,
            "algorithm": self.algorithm,
            "visited_nodes": self.visited_nodes,
            "traversal_order": self.traversal_order,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphTraversal":
        return cls(
            traversal_id=data.get("traversal_id", str(uuid.uuid4())[:16]),
            graph_id=data.get("graph_id", ""),
            start_node_id=data.get("start_node_id", ""),
            algorithm=data.get("algorithm", "bfs"),
            visited_nodes=data.get("visited_nodes", []),
            traversal_order=data.get("traversal_order", []),
            duration_ms=data.get("duration_ms", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphTraversal):
            return NotImplemented
        return self.traversal_id == other.traversal_id

    def __hash__(self) -> int:
        return hash(self.traversal_id)

    def __str__(self) -> str:
        return f"GraphTraversal({self.algorithm}, visited={len(self.visited_nodes)})"


@dataclass
class GraphConfig:
    """Graph engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_nodes: int = 10_000
    max_edges: int = 100_000
    allow_cycles: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_nodes": self.max_nodes,
            "max_edges": self.max_edges,
            "allow_cycles": self.allow_cycles,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_nodes=data.get("max_nodes", 10_000),
            max_edges=data.get("max_edges", 100_000),
            allow_cycles=data.get("allow_cycles", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"GraphConfig({self.name}, max_nodes={self.max_nodes}, max_edges={self.max_edges})"


__all__ = [
    "GraphNode",
    "GraphEdge",
    "GraphStructure",
    "GraphTraversal",
    "GraphConfig",
]