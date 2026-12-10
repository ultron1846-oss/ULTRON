"""
Reinforcement learning engine for the thinking engine.

Provides RL definitions, environments, agents, policies, rewards,
training episodes, and RL configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class EnvironmentDefinition:
    """A single RL environment definition."""

    env_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    env_type: str = "discrete"  # discrete, continuous, hybrid
    state_space: dict[str, Any] = field(default_factory=dict)
    action_space: dict[str, Any] = field(default_factory=dict)
    reward_range: tuple[float, float] = (-1.0, 1.0)
    discount_factor: float = 0.99
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "env_id": self.env_id,
            "name": self.name,
            "env_type": self.env_type,
            "state_space": self.state_space,
            "action_space": self.action_space,
            "reward_range": list(self.reward_range),
            "discount_factor": self.discount_factor,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnvironmentDefinition":
        return cls(
            env_id=data.get("env_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            env_type=data.get("env_type", "discrete"),
            state_space=data.get("state_space", {}),
            action_space=data.get("action_space", {}),
            reward_range=tuple(data.get("reward_range", [-1.0, 1.0])),
            discount_factor=data.get("discount_factor", 0.99),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EnvironmentDefinition):
            return NotImplemented
        return self.env_id == other.env_id

    def __hash__(self) -> int:
        return hash(self.env_id)

    def __str__(self) -> str:
        return f"EnvironmentDefinition({self.name}, type={self.env_type})"


@dataclass
class AgentDefinition:
    """A single RL agent definition."""

    agent_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    agent_type: str = "q_learning"  # q_learning, sarsa, dqn, ppo, actor_critic
    learning_rate: float = 0.01
    discount_factor: float = 0.99
    exploration_rate: float = 0.1
    exploration_decay: float = 0.995
    min_exploration_rate: float = 0.01
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "agent_type": self.agent_type,
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "exploration_rate": self.exploration_rate,
            "exploration_decay": self.exploration_decay,
            "min_exploration_rate": self.min_exploration_rate,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentDefinition":
        return cls(
            agent_id=data.get("agent_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            agent_type=data.get("agent_type", "q_learning"),
            learning_rate=data.get("learning_rate", 0.01),
            discount_factor=data.get("discount_factor", 0.99),
            exploration_rate=data.get("exploration_rate", 0.1),
            exploration_decay=data.get("exploration_decay", 0.995),
            min_exploration_rate=data.get("min_exploration_rate", 0.01),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def decay_exploration(self) -> None:
        """Decay the exploration rate."""
        self.exploration_rate = max(
            self.min_exploration_rate,
            self.exploration_rate * self.exploration_decay,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentDefinition):
            return NotImplemented
        return self.agent_id == other.agent_id

    def __hash__(self) -> int:
        return hash(self.agent_id)

    def __str__(self) -> str:
        return f"AgentDefinition({self.name}, type={self.agent_type}, lr={self.learning_rate})"


@dataclass
class PolicyDefinition:
    """A single policy definition."""

    policy_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    policy_type: str = "epsilon_greedy"  # epsilon_greedy, softmax, deterministic, random
    parameters: dict[str, float] = field(default_factory=dict)
    enabled: bool = True

    def select_action(self, action_values: dict[Any, float]) -> Any:
        """Select an action based on the policy."""
        if not action_values:
            return None
        if self.policy_type == "random":
            import random
            return random.choice(list(action_values.keys()))
        elif self.policy_type == "deterministic":
            return max(action_values, key=action_values.get)
        elif self.policy_type == "epsilon_greedy":
            import random
            epsilon = self.parameters.get("epsilon", 0.1)
            if random.random() < epsilon:
                return random.choice(list(action_values.keys()))
            return max(action_values, key=action_values.get)
        elif self.policy_type == "softmax":
            import random
            import math
            temperature = self.parameters.get("temperature", 1.0)
            values = list(action_values.values())
            max_val = max(values)
            exp_vals = [math.exp((v - max_val) / temperature) for v in values]
            total = sum(exp_vals)
            probs = [e / total for e in exp_vals]
            actions = list(action_values.keys())
            r = random.random()
            cumulative = 0.0
            for action, prob in zip(actions, probs):
                cumulative += prob
                if r < cumulative:
                    return action
            return actions[-1]
        return max(action_values, key=action_values.get)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "name": self.name,
            "policy_type": self.policy_type,
            "parameters": self.parameters,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolicyDefinition":
        return cls(
            policy_id=data.get("policy_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            policy_type=data.get("policy_type", "epsilon_greedy"),
            parameters=data.get("parameters", {}),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PolicyDefinition):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"PolicyDefinition({self.name}, type={self.policy_type})"


@dataclass
class RewardDefinition:
    """A single reward definition."""

    reward_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    reward_type: str = "scalar"  # scalar, vector, shaped
    value: float = 0.0
    discount_factor: float = 0.99
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward_id": self.reward_id,
            "name": self.name,
            "reward_type": self.reward_type,
            "value": self.value,
            "discount_factor": self.discount_factor,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RewardDefinition":
        return cls(
            reward_id=data.get("reward_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            reward_type=data.get("reward_type", "scalar"),
            value=data.get("value", 0.0),
            discount_factor=data.get("discount_factor", 0.99),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RewardDefinition):
            return NotImplemented
        return self.reward_id == other.reward_id

    def __hash__(self) -> int:
        return hash(self.reward_id)

    def __str__(self) -> str:
        return f"RewardDefinition({self.name}, value={self.value})"


@dataclass
class EpisodeResult:
    """A single RL episode result."""

    episode_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    agent_id: str = ""
    env_id: str = ""
    episode_number: int = 0
    total_reward: float = 0.0
    steps: int = 0
    duration_ms: float = 0.0
    terminated: bool = False
    truncated: bool = False
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "agent_id": self.agent_id,
            "env_id": self.env_id,
            "episode_number": self.episode_number,
            "total_reward": self.total_reward,
            "steps": self.steps,
            "duration_ms": self.duration_ms,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodeResult":
        return cls(
            episode_id=data.get("episode_id", str(uuid.uuid4())[:16]),
            agent_id=data.get("agent_id", ""),
            env_id=data.get("env_id", ""),
            episode_number=data.get("episode_number", 0),
            total_reward=data.get("total_reward", 0.0),
            steps=data.get("steps", 0),
            duration_ms=data.get("duration_ms", 0.0),
            terminated=data.get("terminated", False),
            truncated=data.get("truncated", False),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EpisodeResult):
            return NotImplemented
        return self.episode_id == other.episode_id

    def __hash__(self) -> int:
        return hash(self.episode_id)

    def __str__(self) -> str:
        return f"EpisodeResult(ep={self.episode_number}, reward={self.total_reward:.2f}, steps={self.steps})"


@dataclass
class RLTrainingResult:
    """An RL training result."""

    training_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    agent_id: str = ""
    env_id: str = ""
    episodes: int = 0
    total_steps: int = 0
    avg_reward: float = 0.0
    max_reward: float = 0.0
    min_reward: float = 0.0
    convergence_episode: Optional[int] = None
    final_policy: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "training_id": self.training_id,
            "agent_id": self.agent_id,
            "env_id": self.env_id,
            "episodes": self.episodes,
            "total_steps": self.total_steps,
            "avg_reward": self.avg_reward,
            "max_reward": self.max_reward,
            "min_reward": self.min_reward,
            "convergence_episode": self.convergence_episode,
            "final_policy": self.final_policy,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RLTrainingResult":
        return cls(
            training_id=data.get("training_id", str(uuid.uuid4())[:16]),
            agent_id=data.get("agent_id", ""),
            env_id=data.get("env_id", ""),
            episodes=data.get("episodes", 0),
            total_steps=data.get("total_steps", 0),
            avg_reward=data.get("avg_reward", 0.0),
            max_reward=data.get("max_reward", 0.0),
            min_reward=data.get("min_reward", 0.0),
            convergence_episode=data.get("convergence_episode"),
            final_policy=data.get("final_policy", {}),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RLTrainingResult):
            return NotImplemented
        return self.training_id == other.training_id

    def __hash__(self) -> int:
        return hash(self.training_id)

    def __str__(self) -> str:
        return f"RLTrainingResult(episodes={self.episodes}, avg_reward={self.avg_reward:.2f})"


@dataclass
class RLManager:
    """A manager of RL environments, agents, policies, rewards, and training."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    environments: dict[str, EnvironmentDefinition] = field(default_factory=dict)
    agents: dict[str, AgentDefinition] = field(default_factory=dict)
    policies: dict[str, PolicyDefinition] = field(default_factory=dict)
    rewards: dict[str, RewardDefinition] = field(default_factory=dict)
    episodes: dict[str, EpisodeResult] = field(default_factory=dict)
    training_results: dict[str, RLTrainingResult] = field(default_factory=dict)

    def add_environment(self, env: EnvironmentDefinition) -> None:
        """Add an environment."""
        self.environments[env.env_id] = env

    def add_agent(self, agent: AgentDefinition) -> None:
        """Add an agent."""
        self.agents[agent.agent_id] = agent

    def add_policy(self, policy: PolicyDefinition) -> None:
        """Add a policy."""
        self.policies[policy.policy_id] = policy

    def add_reward(self, reward: RewardDefinition) -> None:
        """Add a reward."""
        self.rewards[reward.reward_id] = reward

    def add_episode(self, episode: EpisodeResult) -> None:
        """Add an episode result."""
        self.episodes[episode.episode_id] = episode

    def add_training_result(self, result: RLTrainingResult) -> None:
        """Add a training result."""
        self.training_results[result.training_id] = result

    def get_environment(self, env_id: str) -> Optional[EnvironmentDefinition]:
        """Get an environment by ID."""
        return self.environments.get(env_id)

    def get_agent(self, agent_id: str) -> Optional[AgentDefinition]:
        """Get an agent by ID."""
        return self.agents.get(agent_id)

    def get_policy(self, policy_id: str) -> Optional[PolicyDefinition]:
        """Get a policy by ID."""
        return self.policies.get(policy_id)

    def get_reward(self, reward_id: str) -> Optional[RewardDefinition]:
        """Get a reward by ID."""
        return self.rewards.get(reward_id)

    def get_episode(self, episode_id: str) -> Optional[EpisodeResult]:
        """Get an episode by ID."""
        return self.episodes.get(episode_id)

    def get_training_result(self, training_id: str) -> Optional[RLTrainingResult]:
        """Get a training result by ID."""
        return self.training_results.get(training_id)

    def environment_count(self) -> int:
        """Return the number of environments."""
        return len(self.environments)

    def agent_count(self) -> int:
        """Return the number of agents."""
        return len(self.agents)

    def policy_count(self) -> int:
        """Return the number of policies."""
        return len(self.policies)

    def reward_count(self) -> int:
        """Return the number of rewards."""
        return len(self.rewards)

    def episode_count(self) -> int:
        """Return the number of episodes."""
        return len(self.episodes)

    def training_result_count(self) -> int:
        """Return the number of training results."""
        return len(self.training_results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "environments": {eid: e.to_dict() for eid, e in self.environments.items()},
            "agents": {aid: a.to_dict() for aid, a in self.agents.items()},
            "policies": {pid: p.to_dict() for pid, p in self.policies.items()},
            "rewards": {rid: r.to_dict() for rid, r in self.rewards.items()},
            "episodes": {eid: e.to_dict() for eid, e in self.episodes.items()},
            "training_results": {tid: r.to_dict() for tid, r in self.training_results.items()},
            "environment_count": self.environment_count(),
            "agent_count": self.agent_count(),
            "policy_count": self.policy_count(),
            "reward_count": self.reward_count(),
            "episode_count": self.episode_count(),
            "training_result_count": self.training_result_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RLManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            environments={eid: EnvironmentDefinition.from_dict(e) for eid, e in data.get("environments", {}).items()},
            agents={aid: AgentDefinition.from_dict(a) for aid, a in data.get("agents", {}).items()},
            policies={pid: PolicyDefinition.from_dict(p) for pid, p in data.get("policies", {}).items()},
            rewards={rid: RewardDefinition.from_dict(r) for rid, r in data.get("rewards", {}).items()},
            episodes={eid: EpisodeResult.from_dict(e) for eid, e in data.get("episodes", {}).items()},
            training_results={tid: RLTrainingResult.from_dict(r) for tid, r in data.get("training_results", {}).items()},
        )

    def clone(self) -> "RLManager":
        return RLManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RLManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"RLManager({self.name}, envs={self.environment_count()}, agents={self.agent_count()})"


@dataclass
class RLConfig:
    """RL engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_learning_rate: float = 0.01
    default_discount_factor: float = 0.99
    default_exploration_rate: float = 0.1
    max_environments: int = 1000
    max_agents: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_learning_rate": self.default_learning_rate,
            "default_discount_factor": self.default_discount_factor,
            "default_exploration_rate": self.default_exploration_rate,
            "max_environments": self.max_environments,
            "max_agents": self.max_agents,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RLConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_learning_rate=data.get("default_learning_rate", 0.01),
            default_discount_factor=data.get("default_discount_factor", 0.99),
            default_exploration_rate=data.get("default_exploration_rate", 0.1),
            max_environments=data.get("max_environments", 1000),
            max_agents=data.get("max_agents", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RLConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"RLConfig({self.name}, lr={self.default_learning_rate})"


__all__ = [
    "EnvironmentDefinition",
    "AgentDefinition",
    "PolicyDefinition",
    "RewardDefinition",
    "EpisodeResult",
    "RLTrainingResult",
    "RLManager",
    "RLConfig",
]