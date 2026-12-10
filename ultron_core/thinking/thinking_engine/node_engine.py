"""
Node engine for the thinking engine.

Provides node definitions, node properties, node connections, node
execution results, and node configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class NodeDefinition:
    """A single node definition."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    node_type: str = "compute"  # compute, input, output, control, gateway
    handler: Optional[Callable] = None
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)
    input_ports: list[str] = field(default_factory=list)
    output_ports: list[str] = field(default_factory=list)
    position_x: float = 0.0
    position_y: float = 0.0

    def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Execute this node with the given inputs."""
        if not self.enabled:
            return {"node_id": self.node_id, "skipped": True}
        if self.handler is not None:
            result = self.handler(inputs)
            return {"node_id": self.node_id, "outputs": result}
        return {"node_id": self.node_id, "outputs": inputs}

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "node_type": self.node_type,
            "enabled": self.enabled,
            "properties": self.properties,
            "input_ports": self.input_ports,
            "output_ports": self.output_ports,
            "position_x": self.position_x,
            "position_y": self.position_y,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NodeDefinition":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            node_type=data.get("node_type", "compute"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
            input_ports=data.get("input_ports", []),
            output_ports=data.get("output_ports", []),
            position_x=data.get("position_x", 0.0),
            position_y=data.get("position_y", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NodeDefinition):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"NodeDefinition({self.name}, type={self.node_type})"


@dataclass
class NodeConnection:
    """A connection between two nodes."""

    connection_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    source_node_id: str = ""
    source_port: str = ""
    target_node_id: str = ""
    target_port: str = ""
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "connection_id": self.connection_id,
            "name": self.name,
            "source_node_id": self.source_node_id,
            "source_port": self.source_port,
            "target_node_id": self.target_node_id,
            "target_port": self.target_port,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NodeConnection":
        return cls(
            connection_id=data.get("connection_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            source_node_id=data.get("source_node_id", ""),
            source_port=data.get("source_port", ""),
            target_node_id=data.get("target_node_id", ""),
            target_port=data.get("target_port", ""),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NodeConnection):
            return NotImplemented
        return self.connection_id == other.connection_id

    def __hash__(self) -> int:
        return hash(self.connection_id)

    def __str__(self) -> str:
        return f"NodeConnection({self.source_node_id[:8]}->{self.target_node_id[:8]})"


@dataclass
class NodeGraph:
    """A graph of nodes and connections."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    nodes: dict[str, NodeDefinition] = field(default_factory=dict)
    connections: dict[str, NodeConnection] = field(default_factory=dict)

    def add_node(self, node: NodeDefinition) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node

    def add_connection(self, connection: NodeConnection) -> None:
        """Add a connection to the graph."""
        self.connections[connection.connection_id] = connection

    def remove_node(self, node_id: str) -> bool:
        """Remove a node and its connections. Returns True if removed."""
        if node_id not in self.nodes:
            return False
        del self.nodes[node_id]
        conns_to_remove = [
            cid for cid, c in self.connections.items()
            if c.source_node_id == node_id or c.target_node_id == node_id
        ]
        for cid in conns_to_remove:
            del self.connections[cid]
        return True

    def get_node(self, node_id: str) -> Optional[NodeDefinition]:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_connections_from(self, node_id: str) -> list[NodeConnection]:
        """Get all connections from a node."""
        return [
            c for c in self.connections.values()
            if c.source_node_id == node_id
        ]

    def get_connections_to(self, node_id: str) -> list[NodeConnection]:
        """Get all connections to a node."""
        return [
            c for c in self.connections.values()
            if c.target_node_id == node_id
        ]

    def node_count(self) -> int:
        """Return the number of nodes."""
        return len(self.nodes)

    def connection_count(self) -> int:
        """Return the number of connections."""
        return len(self.connections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "connections": {cid: c.to_dict() for cid, c in self.connections.items()},
            "node_count": self.node_count(),
            "connection_count": self.connection_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NodeGraph":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            nodes={nid: NodeDefinition.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            connections={cid: NodeConnection.from_dict(c) for cid, c in data.get("connections", {}).items()},
        )

    def clone(self) -> "NodeGraph":
        return NodeGraph.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NodeGraph):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"NodeGraph({self.name}, nodes={self.node_count()}, connections={self.connection_count()})"


@dataclass
class NodeExecution:
    """A node execution record."""

    execution_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    node_id: str = ""
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    executed: bool = False
    success: bool = True
    duration_ms: float = 0.0
    error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "node_id": self.node_id,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "executed": self.executed,
            "success": self.success,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NodeExecution":
        return cls(
            execution_id=data.get("execution_id", str(uuid.uuid4())[:16]),
            node_id=data.get("node_id", ""),
            inputs=data.get("inputs", {}),
            outputs=data.get("outputs", {}),
            executed=data.get("executed", False),
            success=data.get("success", True),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
            timestamp=data.get("timestamp", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NodeExecution):
            return NotImplemented
        return self.execution_id == other.execution_id

    def __hash__(self) -> int:
        return hash(self.execution_id)

    def __str__(self) -> str:
        return f"NodeExecution(node={self.node_id}, success={self.success})"


@dataclass
class NodeConfig:
    """Node engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_nodes: int = 10_000
    max_connections: int = 100_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_nodes": self.max_nodes,
            "max_connections": self.max_connections,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NodeConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_nodes=data.get("max_nodes", 10_000),
            max_connections=data.get("max_connections", 100_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NodeConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"NodeConfig({self.name}, max_nodes={self.max_nodes})"


__all__ = [
    "NodeDefinition",
    "NodeConnection",
    "NodeGraph",
    "NodeExecution",
    "NodeConfig",
]