"""
PPO (Proximal Policy Optimization) engine for the thinking engine.

Provides PPO definitions, PPO policies, PPO advantages, PPO
clipping, PPO training, and PPO configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class PPONetworkDefinition:
    """A PPO network definition."""

    network_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    observation_space: int = 0
    action_space: int = 0
    hidden_layers: list[int] = field(default_factory=list)
    activation: str = "relu"
    learning_rate: float = 0.0003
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
            "learning_rate": self.learning_rate,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PPONetworkDefinition":
        return cls(
            network_id=data.get("network_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            observation_space=data.get("observation_space", 0),
            action_space=data.get("action_space", 0),
            hidden_layers=data.get("hidden_layers", []),
            activation=data.get("activation", "relu"),
            learning_rate=data.get("learning_rate", 0.0003),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PPONetworkDefinition):
            return NotImplemented
        return self.network_id == other.network_id

    def __hash__(self) -> int:
        return hash(self.network_id)

    def __str__(self) -> str:
        return f"PPONetworkDefinition({self.name}, obs={self.observation_space}, act={self.action_space})"


@dataclass
class PPOPolicy:
    """A PPO policy definition."""

    policy_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    policy_type: str = "actor_critic"  # actor_critic, categorical, gaussian
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    enabled: bool = True

    def compute_ratio(self, new_prob: float, old_prob: float) -> float:
        """Compute the probability ratio."""
        if old_prob == 0:
            return 0.0
        return new_prob / old_prob

    def compute_clipped_ratio(
        self,
        new_prob: float,
        old_prob: float,
        epsilon: Optional[float] = None,
    ) -> float:
        """Compute the clipped probability ratio."""
        eps = epsilon if epsilon is not None else self.clip_epsilon
        ratio = self.compute_ratio(new_prob, old_prob)
        return max(1 - eps, min(1 + eps, ratio))

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "name": self.name,
            "policy_type": self.policy_type,
            "clip_epsilon": self.clip_epsilon,
            "entropy_coefficient": self.entropy_coefficient,
            "value_coefficient": self.value_coefficient,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PPOPolicy":
        return cls(
            policy_id=data.get("policy_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            policy_type=data.get("policy_type", "actor_critic"),
            clip_epsilon=data.get("clip_epsilon", 0.2),
            entropy_coefficient=data.get("entropy_coefficient", 0.01),
            value_coefficient=data.get("value_coefficient", 0.5),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PPOPolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"PPOPolicy({self.name}, type={self.policy_type}, clip={self.clip_epsilon})"


@dataclass
class PPOAdvantage:
    """A PPO advantage estimate."""

    advantage_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state: str = ""
    action: str = ""
    reward: float = 0.0
    value_estimate: float = 0.0
    next_value_estimate: float = 0.0
    discount_factor: float = 0.99
    gae_lambda: float = 0.95
    advantage: float = 0.0
    computed: bool = False

    def compute(self) -> float:
        """Compute the advantage using TD error."""
        td_error = self.reward + self.discount_factor * self.next_value_estimate - self.value_estimate
        self.advantage = td_error
        self.computed = True
        return self.advantage

    def compute_gae(
        self,
        rewards: list[float],
        values: list[float],
        next_value: float,
    ) -> list[float]:
        """Compute Generalized Advantage Estimation."""
        advantages: list[float] = []
        gae = 0.0
        for i in reversed(range(len(rewards))):
            delta = rewards[i] + self.discount_factor * (next_value if i == len(rewards) - 1 else values[i + 1]) - values[i]
            gae = delta + self.discount_factor * self.gae_lambda * gae
            advantages.insert(0, gae)
        return advantages

    def to_dict(self) -> dict[str, Any]:
        return {
            "advantage_id": self.advantage_id,
            "state": self.state,
            "action": self.action,
            "reward": self.reward,
            "value_estimate": self.value_estimate,
            "next_value_estimate": self.next_value_estimate,
            "discount_factor": self.discount_factor,
            "gae_lambda": self.gae_lambda,
            "advantage": self.advantage,
            "computed": self.computed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PPOAdvantage":
        return cls(
            advantage_id=data.get("advantage_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            action=data.get("action", ""),
            reward=data.get("reward", 0.0),
            value_estimate=data.get("value_estimate", 0.0),
            next_value_estimate=data.get("next_value_estimate", 0.0),
            discount_factor=data.get("discount_factor", 0.99),
            gae_lambda=data.get("gae_lambda", 0.95),
            advantage=data.get("advantage", 0.0),
            computed=data.get("computed", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PPOAdvantage):
            return NotImplemented
        return self.advantage_id == other.advantage_id

    def __hash__(self) -> int:
        return hash(self.advantage_id)

    def __str__(self) -> str:
        return f"PPOAdvantage(advantage={self.advantage:.4f}, computed={self.computed})"


_unused_ppo = None


@dataclass
class PPOSession:
    """A PPO training session."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    agent_id: str = ""
    env_id: str = ""
    network_id: str = ""
    episodes: int = 0
    total_reward: float = 0.0
    avg_reward_per_episode: float = 0.0
    clip_epsilon: float = 0.2
    epochs_per_update: int = 4
    batch_size: int = 64
    convergence_episode: Optional[int] = None
    policy_id: Optional[str] = None
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "env_id": self.env_id,
            "network_id": self.network_id,
            "episodes": self.episodes,
            "total_reward": self.total_reward,
            "avg_reward_per_episode": self.avg_reward_per_episode,
            "clip_epsilon": self.clip_epsilon,
            "epochs_per_update": self.epochs_per_update,
            "batch_size": self.batch_size,
            "convergence_episode": self.convergence_episode,
            "policy_id": self.policy_id,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PPOSession":
        return cls(
            session_id=data.get("session_id", str(uuid.uuid4())[:16]),
            agent_id=data.get("agent_id", ""),
            env_id=data.get("env_id", ""),
            network_id=data.get("network_id", ""),
            episodes=data.get("episodes", 0),
            total_reward=data.get("total_reward", 0.0),
            avg_reward_per_episode=data.get("avg_reward_per_episode", 0.0),
            clip_epsilon=data.get("clip_epsilon", 0.2),
            epochs_per_update=data.get("epochs_per_update", 4),
            batch_size=data.get("batch_size", 64),
            convergence_episode=data.get("convergence_episode"),
            policy_id=data.get("policy_id"),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PPOSession):
            return NotImplemented
        return self.session_id == other.session_id

    def __hash__(self) -> int:
        return hash(self.session_id)

    def __str__(self) -> str:
        return f"PPOSession(episodes={self.episodes}, clip={self.clip_epsilon})"


@dataclass
class PPOManager:
    """A manager of PPO networks, policies, advantages, and sessions."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    networks: dict[str, PPONetworkDefinition] = field(default_factory=dict)
    policies: dict[str, PPOPolicy] = field(default_factory=dict)
    advantages: dict[str, PPOAdvantage] = field(default_factory=dict)
    sessions: dict[str, PPOSession] = field(default_factory=dict)

    def add_network(self, network: PPONetworkDefinition) -> None:
        """Add a network."""
        self.networks[network.network_id] = network

    def add_policy(self, policy: PPOPolicy) -> None:
        """Add a policy."""
        self.policies[policy.policy_id] = policy

    def add_advantage(self, advantage: PPOAdvantage) -> None:
        """Add an advantage."""
        self.advantages[advantage.advantage_id] = advantage

    def add_session(self, session: PPOSession) -> None:
        """Add a session."""
        self.sessions[session.session_id] = session

    def get_network(self, network_id: str) -> Optional[PPONetworkDefinition]:
        """Get a network by ID."""
        return self.networks.get(network_id)

    def get_policy(self, policy_id: str) -> Optional[PPOPolicy]:
        """Get a policy by ID."""
        return self.policies.get(policy_id)

    def get_advantage(self, advantage_id: str) -> Optional[PPOAdvantage]:
        """Get an advantage by ID."""
        return self.advantages.get(advantage_id)

    def get_session(self, session_id: str) -> Optional[PPOSession]:
        """Get a session by ID."""
        return self.sessions.get(session_id)

    def network_count(self) -> int:
        """Return the number of networks."""
        return len(self.networks)

    def policy_count(self) -> int:
        """Return the number of policies."""
        return len(self.policies)

    def advantage_count(self) -> int:
        """Return the number of advantages."""
        return len(self.advantages)

    def session_count(self) -> int:
        """Return the number of sessions."""
        return len(self.sessions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "networks": {nid: n.to_dict() for nid, n in self.networks.items()},
            "policies": {pid: p.to_dict() for pid, p in self.policies.items()},
            "advantages": {aid: a.to_dict() for aid, a in self.advantages.items()},
            "sessions": {sid: s.to_dict() for sid, s in self.sessions.items()},
            "network_count": self.network_count(),
            "policy_count": self.policy_count(),
            "advantage_count": self.advantage_count(),
            "session_count": self.session_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PPOManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            networks={nid: PPONetworkDefinition.from_dict(n) for nid, n in data.get("networks", {}).items()},
            policies={pid: PPOPolicy.from_dict(p) for pid, p in data.get("policies", {}).items()},
            advantages={aid: PPOAdvantage.from_dict(a) for aid, a in data.get("advantages", {}).items()},
            sessions={sid: PPOSession.from_dict(s) for sid, s in data.get("sessions", {}).items()},
        )

    def clone(self) -> "PPOManager":
        return PPOManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PPOManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"PPOManager({self.name}, nets={self.network_count()}, policies={self.policy_count()})"


@dataclass
class PPOConfig:
    """PPO engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_learning_rate: float = 0.0003
    default_clip_epsilon: float = 0.2
    default_entropy_coefficient: float = 0.01
    default_value_coefficient: float = 0.5
    default_epochs_per_update: int = 4
    default_batch_size: int = 64
    max_networks: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_learning_rate": self.default_learning_rate,
            "default_clip_epsilon": self.default_clip_epsilon,
            "default_entropy_coefficient": self.default_entropy_coefficient,
            "default_value_coefficient": self.default_value_coefficient,
            "default_epochs_per_update": self.default_epochs_per_update,
            "default_batch_size": self.default_batch_size,
            "max_networks": self.max_networks,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PPOConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_learning_rate=data.get("default_learning_rate", 0.0003),
            default_clip_epsilon=data.get("default_clip_epsilon", 0.2),
            default_entropy_coefficient=data.get("default_entropy_coefficient", 0.01),
            default_value_coefficient=data.get("default_value_coefficient", 0.5),
            default_epochs_per_update=data.get("default_epochs_per_update", 4),
            default_batch_size=data.get("default_batch_size", 64),
            max_networks=data.get("max_networks", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PPOConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"PPOConfig({self.name}, lr={self.default_learning_rate}, clip={self.default_clip_epsilon})"


__all__ = [
    "PPONetworkDefinition",
    "PPOPolicy",
    "PPOAdvantage",
    "PPOSession",
    "PPOManager",
    "PPOConfig",
]