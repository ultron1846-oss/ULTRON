"""
DQN (Deep Q-Network) engine for the thinking engine.

Provides DQN definitions, DQN networks, experience replay, DQN
training, and DQN configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class DQNNetworkDefinition:
    """A DQN network definition."""

    network_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    input_size: int = 0
    output_size: int = 0
    hidden_layers: list[int] = field(default_factory=list)
    activation: str = "relu"
    learning_rate: float = 0.001
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "network_id": self.network_id,
            "name": self.name,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "hidden_layers": self.hidden_layers,
            "activation": self.activation,
            "learning_rate": self.learning_rate,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DQNNetworkDefinition":
        return cls(
            network_id=data.get("network_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            input_size=data.get("input_size", 0),
            output_size=data.get("output_size", 0),
            hidden_layers=data.get("hidden_layers", []),
            activation=data.get("activation", "relu"),
            learning_rate=data.get("learning_rate", 0.001),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def total_parameters(self) -> int:
        """Return the total number of parameters."""
        sizes = [self.input_size] + self.hidden_layers + [self.output_size]
        total = 0
        for i in range(len(sizes) - 1):
            total += sizes[i] * sizes[i + 1] + sizes[i + 1]
        return total

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DQNNetworkDefinition):
            return NotImplemented
        return self.network_id == other.network_id

    def __hash__(self) -> int:
        return hash(self.network_id)

    def __str__(self) -> str:
        return f"DQNNetworkDefinition({self.name}, input={self.input_size}, output={self.output_size}, params={self.total_parameters()})"


@dataclass
class ExperienceReplayBuffer:
    """An experience replay buffer for DQN."""

    buffer_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    capacity: int = 10_000
    experiences: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        """Add an experience to the buffer."""
        experience = {
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": next_state,
            "done": done,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.experiences.append(experience)
        if len(self.experiences) > self.capacity:
            self.experiences.pop(0)

    def sample(self, batch_size: int) -> list[dict[str, Any]]:
        """Sample a batch of experiences."""
        import random
        batch_size = min(batch_size, len(self.experiences))
        return random.sample(self.experiences, batch_size)

    def size(self) -> int:
        """Return the current buffer size."""
        return len(self.experiences)

    def clear(self) -> None:
        """Clear the buffer."""
        self.experiences.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "buffer_id": self.buffer_id,
            "name": self.name,
            "capacity": self.capacity,
            "experiences": self.experiences,
            "size": self.size(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperienceReplayBuffer":
        return cls(
            buffer_id=data.get("buffer_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            capacity=data.get("capacity", 10_000),
            experiences=data.get("experiences", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExperienceReplayBuffer):
            return NotImplemented
        return self.buffer_id == other.buffer_id

    def __hash__(self) -> int:
        return hash(self.buffer_id)

    def __str__(self) -> str:
        return f"ExperienceReplayBuffer({self.name}, size={self.size()}/{self.capacity})"


@dataclass
class DQNSession:
    """A DQN training session."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    agent_id: str = ""
    env_id: str = ""
    network_id: str = ""
    episodes: int = 0
    total_reward: float = 0.0
    avg_reward_per_episode: float = 0.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    current_epsilon: float = 1.0
    convergence_episode: Optional[int] = None
    buffer_id: Optional[str] = None
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def decay_epsilon(self) -> None:
        """Decay the epsilon value."""
        self.current_epsilon = max(
            self.epsilon_end,
            self.current_epsilon * self.epsilon_decay,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "env_id": self.env_id,
            "network_id": self.network_id,
            "episodes": self.episodes,
            "total_reward": self.total_reward,
            "avg_reward_per_episode": self.avg_reward_per_episode,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
            "current_epsilon": self.current_epsilon,
            "convergence_episode": self.convergence_episode,
            "buffer_id": self.buffer_id,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DQNSession":
        return cls(
            session_id=data.get("session_id", str(uuid.uuid4())[:16]),
            agent_id=data.get("agent_id", ""),
            env_id=data.get("env_id", ""),
            network_id=data.get("network_id", ""),
            episodes=data.get("episodes", 0),
            total_reward=data.get("total_reward", 0.0),
            avg_reward_per_episode=data.get("avg_reward_per_episode", 0.0),
            epsilon_start=data.get("epsilon_start", 1.0),
            epsilon_end=data.get("epsilon_end", 0.01),
            epsilon_decay=data.get("epsilon_decay", 0.995),
            current_epsilon=data.get("current_epsilon", 1.0),
            convergence_episode=data.get("convergence_episode"),
            buffer_id=data.get("buffer_id"),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DQNSession):
            return NotImplemented
        return self.session_id == other.session_id

    def __hash__(self) -> int:
        return hash(self.session_id)

    def __str__(self) -> str:
        return f"DQNSession(episodes={self.episodes}, epsilon={self.current_epsilon:.3f})"


@dataclass
class DQNManager:
    """A manager of DQN networks, replay buffers, and training sessions."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    networks: dict[str, DQNNetworkDefinition] = field(default_factory=dict)
    buffers: dict[str, ExperienceReplayBuffer] = field(default_factory=dict)
    sessions: dict[str, DQNSession] = field(default_factory=dict)

    def add_network(self, network: DQNNetworkDefinition) -> None:
        """Add a network."""
        self.networks[network.network_id] = network

    def add_buffer(self, buffer: ExperienceReplayBuffer) -> None:
        """Add a replay buffer."""
        self.buffers[buffer.buffer_id] = buffer

    def add_session(self, session: DQNSession) -> None:
        """Add a session."""
        self.sessions[session.session_id] = session

    def get_network(self, network_id: str) -> Optional[DQNNetworkDefinition]:
        """Get a network by ID."""
        return self.networks.get(network_id)

    def get_buffer(self, buffer_id: str) -> Optional[ExperienceReplayBuffer]:
        """Get a buffer by ID."""
        return self.buffers.get(buffer_id)

    def get_session(self, session_id: str) -> Optional[DQNSession]:
        """Get a session by ID."""
        return self.sessions.get(session_id)

    def network_count(self) -> int:
        """Return the number of networks."""
        return len(self.networks)

    def buffer_count(self) -> int:
        """Return the number of buffers."""
        return len(self.buffers)

    def session_count(self) -> int:
        """Return the number of sessions."""
        return len(self.sessions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "networks": {nid: n.to_dict() for nid, n in self.networks.items()},
            "buffers": {bid: b.to_dict() for bid, b in self.buffers.items()},
            "sessions": {sid: s.to_dict() for sid, s in self.sessions.items()},
            "network_count": self.network_count(),
            "buffer_count": self.buffer_count(),
            "session_count": self.session_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DQNManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            networks={nid: DQNNetworkDefinition.from_dict(n) for nid, n in data.get("networks", {}).items()},
            buffers={bid: ExperienceReplayBuffer.from_dict(b) for bid, b in data.get("buffers", {}).items()},
            sessions={sid: DQNSession.from_dict(s) for sid, s in data.get("sessions", {}).items()},
        )

    def clone(self) -> "DQNManager":
        return DQNManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DQNManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"DQNManager({self.name}, nets={self.network_count()}, buffers={self.buffer_count()})"


@dataclass
class DQNConfig:
    """DQN engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_learning_rate: float = 0.001
    default_discount_factor: float = 0.99
    default_epsilon_start: float = 1.0
    default_epsilon_end: float = 0.01
    default_epsilon_decay: float = 0.995
    default_buffer_capacity: int = 10_000
    max_networks: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_learning_rate": self.default_learning_rate,
            "default_discount_factor": self.default_discount_factor,
            "default_epsilon_start": self.default_epsilon_start,
            "default_epsilon_end": self.default_epsilon_end,
            "default_epsilon_decay": self.default_epsilon_decay,
            "default_buffer_capacity": self.default_buffer_capacity,
            "max_networks": self.max_networks,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DQNConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_learning_rate=data.get("default_learning_rate", 0.001),
            default_discount_factor=data.get("default_discount_factor", 0.99),
            default_epsilon_start=data.get("default_epsilon_start", 1.0),
            default_epsilon_end=data.get("default_epsilon_end", 0.01),
            default_epsilon_decay=data.get("default_epsilon_decay", 0.995),
            default_buffer_capacity=data.get("default_buffer_capacity", 10_000),
            max_networks=data.get("max_networks", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DQNConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"DQNConfig({self.name}, lr={self.default_learning_rate})"


__all__ = [
    "DQNNetworkDefinition",
    "ExperienceReplayBuffer",
    "DQNSession",
    "DQNManager",
    "DQNConfig",
]