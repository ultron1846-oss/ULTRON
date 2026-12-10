"""
Port engine for the thinking engine.

Provides port definitions, port types, port connections, port
execution results, and port configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class PortDefinition:
    """A single port definition."""

    port_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    port_type: str = "input"  # input, output, input_output
    data_type: str = "any"  # any, string, int, float, bool, list, dict
    node_id: str = ""
    is_required: bool = False
    default_value: Any = None
    description: Optional[str] = None
    properties: dict[str, Any] = field(default_factory=dict)

    def validate(self, value: Any) -> tuple[bool, Optional[str]]:
        """Validate a value against this port's data type."""
        if value is None:
            if self.is_required:
                return False, f"port {self.name} is required"
            return True, None
        if self.data_type == "string" and not isinstance(value, str):
            return False, f"port {self.name} must be string"
        if self.data_type == "int" and not isinstance(value, int):
            return False, f"port {self.name} must be int"
        if self.data_type == "float" and not isinstance(value, (int, float)):
            return False, f"port {self.name} must be numeric"
        if self.data_type == "bool" and not isinstance(value, bool):
            return False, f"port {self.name} must be bool"
        if self.data_type == "list" and not isinstance(value, list):
            return False, f"port {self.name} must be list"
        if self.data_type == "dict" and not isinstance(value, dict):
            return False, f"port {self.name} must be dict"
        return True, None

    def to_dict(self) -> dict[str, Any]:
        return {
            "port_id": self.port_id,
            "name": self.name,
            "port_type": self.port_type,
            "data_type": self.data_type,
            "node_id": self.node_id,
            "is_required": self.is_required,
            "default_value": self.default_value,
            "description": self.description,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PortDefinition":
        return cls(
            port_id=data.get("port_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            port_type=data.get("port_type", "input"),
            data_type=data.get("data_type", "any"),
            node_id=data.get("node_id", ""),
            is_required=data.get("is_required", False),
            default_value=data.get("default_value"),
            description=data.get("description"),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PortDefinition):
            return NotImplemented
        return self.port_id == other.port_id

    def __hash__(self) -> int:
        return hash(self.port_id)

    def __str__(self) -> str:
        return f"PortDefinition({self.name}, {self.port_type}:{self.data_type})"


@dataclass
class PortConnection:
    """A connection between two ports."""

    connection_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    source_port_id: str = ""
    target_port_id: str = ""
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "connection_id": self.connection_id,
            "name": self.name,
            "source_port_id": self.source_port_id,
            "target_port_id": self.target_port_id,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PortConnection":
        return cls(
            connection_id=data.get("connection_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            source_port_id=data.get("source_port_id", ""),
            target_port_id=data.get("target_port_id", ""),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PortConnection):
            return NotImplemented
        return self.connection_id == other.connection_id

    def __hash__(self) -> int:
        return hash(self.connection_id)

    def __str__(self) -> str:
        return f"PortConnection({self.source_port_id[:8]}->{self.target_port_id[:8]})"


@dataclass
class PortMap:
    """A map of ports."""

    map_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    ports: dict[str, PortDefinition] = field(default_factory=dict)
    connections: dict[str, PortConnection] = field(default_factory=dict)

    def add_port(self, port: PortDefinition) -> None:
        """Add a port to the map."""
        self.ports[port.port_id] = port

    def add_connection(self, connection: PortConnection) -> None:
        """Add a connection to the map."""
        self.connections[connection.connection_id] = connection

    def remove_port(self, port_id: str) -> bool:
        """Remove a port and its connections. Returns True if removed."""
        if port_id not in self.ports:
            return False
        del self.ports[port_id]
        conns_to_remove = [
            cid for cid, c in self.connections.items()
            if c.source_port_id == port_id or c.target_port_id == port_id
        ]
        for cid in conns_to_remove:
            del self.connections[cid]
        return True

    def get_port(self, port_id: str) -> Optional[PortDefinition]:
        """Get a port by ID."""
        return self.ports.get(port_id)

    def get_connections_for(self, port_id: str) -> list[PortConnection]:
        """Get all connections for a port."""
        return [
            c for c in self.connections.values()
            if c.source_port_id == port_id or c.target_port_id == port_id
        ]

    def port_count(self) -> int:
        """Return the number of ports."""
        return len(self.ports)

    def connection_count(self) -> int:
        """Return the number of connections."""
        return len(self.connections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_id": self.map_id,
            "name": self.name,
            "ports": {pid: p.to_dict() for pid, p in self.ports.items()},
            "connections": {cid: c.to_dict() for cid, c in self.connections.items()},
            "port_count": self.port_count(),
            "connection_count": self.connection_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PortMap":
        return cls(
            map_id=data.get("map_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            ports={pid: PortDefinition.from_dict(p) for pid, p in data.get("ports", {}).items()},
            connections={cid: PortConnection.from_dict(c) for cid, c in data.get("connections", {}).items()},
        )

    def clone(self) -> "PortMap":
        return PortMap.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PortMap):
            return NotImplemented
        return self.map_id == other.map_id

    def __hash__(self) -> int:
        return hash(self.map_id)

    def __str__(self) -> str:
        return f"PortMap({self.name}, ports={self.port_count()}, connections={self.connection_count()})"


@dataclass
class PortExecution:
    """A port execution record."""

    execution_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    port_id: str = ""
    input_value: Any = None
    output_value: Any = None
    validated: bool = False
    validation_error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "port_id": self.port_id,
            "input_value": str(self.input_value) if self.input_value is not None else None,
            "output_value": str(self.output_value) if self.output_value is not None else None,
            "validated": self.validated,
            "validation_error": self.validation_error,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PortExecution":
        return cls(
            execution_id=data.get("execution_id", str(uuid.uuid4())[:16]),
            port_id=data.get("port_id", ""),
            input_value=data.get("input_value"),
            output_value=data.get("output_value"),
            validated=data.get("validated", False),
            validation_error=data.get("validation_error"),
            timestamp=data.get("timestamp", time.time()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PortExecution):
            return NotImplemented
        return self.execution_id == other.execution_id

    def __hash__(self) -> int:
        return hash(self.execution_id)

    def __str__(self) -> str:
        return f"PortExecution(port={self.port_id}, validated={self.validated})"


@dataclass
class PortConfig:
    """Port engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_ports: int = 10_000
    max_connections: int = 100_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_ports": self.max_ports,
            "max_connections": self.max_connections,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PortConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_ports=data.get("max_ports", 10_000),
            max_connections=data.get("max_connections", 100_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PortConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"PortConfig({self.name}, max_ports={self.max_ports})"


__all__ = [
    "PortDefinition",
    "PortConnection",
    "PortMap",
    "PortExecution",
    "PortConfig",
]