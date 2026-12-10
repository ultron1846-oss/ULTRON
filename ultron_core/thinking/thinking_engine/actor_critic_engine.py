"""
Actor-Critic engine for the thinking engine.

Provides actor-critic definitions, actor networks, critic networks,
advantage computation, actor-critic training, and configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class ActorNetworkDefinition:
    """An actor network definition."""

    network_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    observation_space: int = 0
    action_space: int = 0
    hidden_layers: list[int] = field(default_factory=list)
    activation: str = "relu"
    output_activation: str = "softmax"
    learning_rate: float = 0.001
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "network_id": self.network_id,
            "name": self.name,
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "hidden_layers": self.hidden_layers,
            "activation": self.activation,
            "output_activation": self.output_activation,
            "learning_rate": self.learning_rate,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActorNetworkDefinition":
        return cls(
            network_id=data.get("network_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            observation_space=data.get("observation_space", 0),
            action_space=data.get("action_space", 0),
            hidden_layers=data.get("hidden_layers", []),
            activation=data.get("activation", "relu"),
            output_activation=data.get("output_activation", "softmax"),
            learning_rate=data.get("learning_rate", 0.001),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ActorNetworkDefinition):
            return NotImplemented
        return self.network_id == other.network_id

    def __hash__(self) -> int:
        return hash(self.network_id)

    def __str__(self) -> str:
        return f"ActorNetworkDefinition({self.name}, obs={self.observation_space}, act={self.action_space})"


@dataclass
class CriticNetworkDefinition:
    """A critic network definition."""

    network_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    observation_space: int = 0
    hidden_layers: list[int] = field(default_factory=list)
    activation: str = "relu"
    output_activation: str = "linear"
    learning_rate: float = 0.001
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "network_id": self.network_id,
            "name": self.name,
            "observation_space": self.observation_space,
            "hidden_layers": self.hidden_layers,
            "activation": self.activation,
            "output_activation": self.output_activation,
            "learning_rate": self.learning_rate,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CriticNetworkDefinition":
        return cls(
            network_id=data.get("network_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            observation_space=data.get("observation_space", 0),
            hidden_layers=data.get("hidden_layers", []),
            activation=data.get("activation", "relu"),
            output_activation=data.get("output_activation", "linear"),
            learning_rate=data.get("learning_rate", 0.001),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CriticNetworkDefinition):
            return NotImplemented
        return self.network_id == other.network_id

    def __hash__(self) -> int:
        return hash(self.network_id)

    def __str__(self) -> str:
        return f"CriticNetworkDefinition({self.name}, obs={self.observation_space})"


@dataclass
class ActorCriticSession:
    """An actor-critic training session."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    agent_id: str = ""
    env_id: str = ""
    actor_network_id: str = ""
    critic_network_id: str = ""
    episodes: int = 0
    total_reward: float = 0.0
    avg_reward_per_episode: float = 0.0
    discount_factor: float = 0.99
    learning_rate: float = 0.001
    convergence_episode: Optional[int] = None
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "env_id": self.env_id,
            "actor_network_id": self.actor_network_id,
            "critic_network_id": self.critic_network_id,
            "episodes": self.episodes,
            "total_reward": self.total_reward,
            "avg_reward_per_episode": self.avg_reward_per_episode,
            "discount_factor": self.discount_factor,
            "learning_rate": self.learning_rate,
            "convergence_episode": self.convergence_episode,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActorCriticSession":
        return cls(
            session_id=data.get("session_id", str(uuid.uuid4())[:16]),
            agent_id=data.get("agent_id", ""),
            env_id=data.get("env_id", ""),
            actor_network_id=data.get("actor_network_id", ""),
            critic_network_id=data.get("critic_network_id", ""),
            episodes=data.get("episodes", 0),
            total_reward=data.get("total_reward", 0.0),
            avg_reward_per_episode=data.get("avg_reward_per_episode", 0.0),
            discount_factor=data.get("discount_factor", 0.99),
            learning_rate=data.get("learning_rate", 0.001),
            convergence_episode=data.get("convergence_episode"),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ActorCriticSession):
            return NotImplemented
        return self.session_id == other.session_id

    def __hash__(self) -> int:
        return hash(self.session_id)

    def __str__(self) -> str:
        return f"ActorCriticSession(episodes={self.episodes}, avg_reward={self.avg_reward_per_episode:.2f})"


@dataclass
class ActorCriticManager:
    """A manager of actor-critic networks and sessions."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    actor_networks: dict[str, ActorNetworkDefinition] = field(default_factory=dict)
    critic_networks: dict[str, CriticNetworkDefinition] = field(default_factory=dict)
    sessions: dict[str, ActorCriticSession] = field(default_factory=dict)

    def add_actor_network(self, network: ActorNetworkDefinition) -> None:
        """Add an actor network."""
        self.actor_networks[network.network_id] = network

    def add_critic_network(self, network: CriticNetworkDefinition) -> None:
        """Add a critic network."""
        self.critic_networks[network.network_id] = network

    def add_session(self, session: ActorCriticSession) -> None:
        """Add a session."""
        self.sessions[session.session_id] = session

    def get_actor_network(self, network_id: str) -> Optional[ActorNetworkDefinition]:
        """Get an actor network by ID."""
        return self.actor_networks.get(network_id)

    def get_critic_network(self, network_id: str) -> Optional[CriticNetworkDefinition]:
        """Get a critic network by ID."""
        return self.critic_networks.get(network_id)

    def get_session(self, session_id: str) -> Optional[ActorCriticSession]:
        """Get a session by ID."""
        return self.sessions.get(session_id)

    def actor_network_count(self) -> int:
        """Return the number of actor networks."""
        return len(self.actor_networks)

    def critic_network_count(self) -> int:
        """Return the number of critic networks."""
        return len(self.critic_networks)

    def session_count(self) -> int:
        """Return the number of sessions."""
        return len(self.sessions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "actor_networks": {nid: n.to_dict() for nid, n in self.actor_networks.items()},
            "critic_networks": {nid: n.to_dict() for nid, n in self.critic_networks.items()},
            "sessions": {sid: s.to_dict() for sid, s in self.sessions.items()},
            "actor_network_count": self.actor_network_count(),
            "critic_network_count": self.critic_network_count(),
            "session_count": self.session_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActorCriticManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            actor_networks={nid: ActorNetworkDefinition.from_dict(n) for nid, n in data.get("actor_networks", {}).items()},
            critic_networks={nid: CriticNetworkDefinition.from_dict(n) for nid, n in data.get("critic_networks", {}).items()},
            sessions={sid: ActorCriticSession.from_dict(s) for sid, s in data.get("sessions", {}).items()},
        )

    def clone(self) -> "ActorCriticManager":
        return ActorCriticManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ActorCriticManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"ActorCriticManager({self.name}, actors={self.actor_network_count()}, critics={self.critic_network_count()})"


@dataclass
class ActorCriticConfig:
    """Actor-critic engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_actor_lr: float = 0.001
    default_critic_lr: float = 0.001
    default_discount_factor: float = 0.99
    max_networks: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_actor_lr": self.default_actor_lr,
            "default_critic_lr": self.default_critic_lr,
            "default_discount_factor": self.default_discount_factor,
            "max_networks": self.max_networks,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActorCriticConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_actor_lr=data.get("default_actor_lr", 0.001),
            default_critic_lr=data.get("default_critic_lr", 0.001),
            default_discount_factor=data.get("default_discount_factor", 0.99),
            max_networks=data.get("max_networks", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ActorCriticConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ActorCriticConfig({self.name}, actor_lr={self.default_actor_lr})"


__all__ = [
    "ActorNetworkDefinition",
    "CriticNetworkDefinition",
    "ActorCriticSession",
    "ActorCriticManager",
    "ActorCriticConfig",
]