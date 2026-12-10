"""
Socket engine for the thinking engine.

Provides socket definitions, socket types, socket connections, socket
execution results, and socket configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class SocketDefinition:
    """A single socket definition."""

    socket_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    socket_type: str = "stream"  # stream, datagram, raw, seqpacket
    protocol: str = "tcp"  # tcp, udp, unix, pipe
    host: str = ""
    port: int = 0
    enabled: bool = True
    timeout_seconds: float = 30.0
    buffer_size: int = 4096
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "socket_id": self.socket_id,
            "name": self.name,
            "socket_type": self.socket_type,
            "protocol": self.protocol,
            "host": self.host,
            "port": self.port,
            "enabled": self.enabled,
            "timeout_seconds": self.timeout_seconds,
            "buffer_size": self.buffer_size,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SocketDefinition":
        return cls(
            socket_id=data.get("socket_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            socket_type=data.get("socket_type", "stream"),
            protocol=data.get("protocol", "tcp"),
            host=data.get("host", ""),
            port=data.get("port", 0),
            enabled=data.get("enabled", True),
            timeout_seconds=data.get("timeout_seconds", 30.0),
            buffer_size=data.get("buffer_size", 4096),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SocketDefinition):
            return NotImplemented
        return self.socket_id == other.socket_id

    def __hash__(self) -> int:
        return hash(self.socket_id)

    def __str__(self) -> str:
        return f"SocketDefinition({self.name}, {self.protocol}://{self.host}:{self.port})"


@dataclass
class SocketConnection:
    """A socket connection record."""

    connection_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    socket_id: str = ""
    remote_host: str = ""
    remote_port: int = 0
    connected_at: str = ""
    disconnected_at: Optional[str] = None
    bytes_sent: int = 0
    bytes_received: int = 0
    is_active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "connection_id": self.connection_id,
            "socket_id": self.socket_id,
            "remote_host": self.remote_host,
            "remote_port": self.remote_port,
            "connected_at": self.connected_at,
            "disconnected_at": self.disconnected_at,
            "bytes_sent": self.bytes_sent,
            "bytes_received": self.bytes_received,
            "is_active": self.is_active,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SocketConnection":
        return cls(
            connection_id=data.get("connection_id", str(uuid.uuid4())[:16]),
            socket_id=data.get("socket_id", ""),
            remote_host=data.get("remote_host", ""),
            remote_port=data.get("remote_port", 0),
            connected_at=data.get("connected_at", ""),
            disconnected_at=data.get("disconnected_at"),
            bytes_sent=data.get("bytes_sent", 0),
            bytes_received=data.get("bytes_received", 0),
            is_active=data.get("is_active", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SocketConnection):
            return NotImplemented
        return self.connection_id == other.connection_id

    def __hash__(self) -> int:
        return hash(self.connection_id)

    def __str__(self) -> str:
        return f"SocketConnection({self.remote_host}:{self.remote_port}, active={self.is_active})"


@dataclass
class SocketPool:
    """A pool of socket connections."""

    pool_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    sockets: dict[str, SocketDefinition] = field(default_factory=dict)
    connections: dict[str, SocketConnection] = field(default_factory=dict)
    max_connections: int = 100

    def add_socket(self, socket: SocketDefinition) -> None:
        """Add a socket to the pool."""
        self.sockets[socket.socket_id] = socket

    def add_connection(self, connection: SocketConnection) -> None:
        """Add a connection to the pool."""
        self.connections[connection.connection_id] = connection

    def remove_socket(self, socket_id: str) -> bool:
        """Remove a socket. Returns True if removed."""
        if socket_id in self.sockets:
            del self.sockets[socket_id]
            return True
        return False

    def get_socket(self, socket_id: str) -> Optional[SocketDefinition]:
        """Get a socket by ID."""
        return self.sockets.get(socket_id)

    def get_active_connections(self) -> list[SocketConnection]:
        """Get all active connections."""
        return [c for c in self.connections.values() if c.is_active]

    def socket_count(self) -> int:
        """Return the number of sockets."""
        return len(self.sockets)

    def connection_count(self) -> int:
        """Return the number of connections."""
        return len(self.connections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "name": self.name,
            "sockets": {sid: s.to_dict() for sid, s in self.sockets.items()},
            "connections": {cid: c.to_dict() for cid, c in self.connections.items()},
            "max_connections": self.max_connections,
            "socket_count": self.socket_count(),
            "connection_count": self.connection_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SocketPool":
        return cls(
            pool_id=data.get("pool_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            sockets={sid: SocketDefinition.from_dict(s) for sid, s in data.get("sockets", {}).items()},
            connections={cid: SocketConnection.from_dict(c) for cid, c in data.get("connections", {}).items()},
            max_connections=data.get("max_connections", 100),
        )

    def clone(self) -> "SocketPool":
        return SocketPool.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SocketPool):
            return NotImplemented
        return self.pool_id == other.pool_id

    def __hash__(self) -> int:
        return hash(self.pool_id)

    def __str__(self) -> str:
        return f"SocketPool({self.name}, sockets={self.socket_count()}, connections={self.connection_count()})"


@dataclass
class SocketResult:
    """Result of a socket operation."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    socket_id: str = ""
    operation: str = ""  # connect, send, receive, close
    success: bool = True
    bytes_transferred: int = 0
    duration_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "socket_id": self.socket_id,
            "operation": self.operation,
            "success": self.success,
            "bytes_transferred": self.bytes_transferred,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SocketResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            socket_id=data.get("socket_id", ""),
            operation=data.get("operation", ""),
            success=data.get("success", True),
            bytes_transferred=data.get("bytes_transferred", 0),
            duration_ms=data.get("duration_ms", 0.0),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SocketResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"SocketResult(op={self.operation}, success={self.success})"


@dataclass
class SocketConfig:
    """Socket engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_sockets: int = 1000
    default_timeout_seconds: float = 30.0
    default_buffer_size: int = 4096

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_sockets": self.max_sockets,
            "default_timeout_seconds": self.default_timeout_seconds,
            "default_buffer_size": self.default_buffer_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SocketConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_sockets=data.get("max_sockets", 1000),
            default_timeout_seconds=data.get("default_timeout_seconds", 30.0),
            default_buffer_size=data.get("default_buffer_size", 4096),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SocketConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SocketConfig({self.name}, max_sockets={self.max_sockets})"


__all__ = [
    "SocketDefinition",
    "SocketConnection",
    "SocketPool",
    "SocketResult",
    "SocketConfig",
]