"""
Q-learning engine for the thinking engine.

Provides Q-learning definitions, Q-tables, Q-value updates, Q-learning
sessions, and Q-learning configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class QTableEntry:
    """A single entry in a Q-table."""

    entry_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state: str = ""
    action: str = ""
    q_value: float = 0.0
    visit_count: int = 0
    last_updated: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "state": self.state,
            "action": self.action,
            "q_value": self.q_value,
            "visit_count": self.visit_count,
            "last_updated": self.last_updated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QTableEntry":
        return cls(
            entry_id=data.get("entry_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            action=data.get("action", ""),
            q_value=data.get("q_value", 0.0),
            visit_count=data.get("visit_count", 0),
            last_updated=data.get("last_updated", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QTableEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"QTableEntry(state={self.state[:20]}, action={self.action[:20]}, q={self.q_value:.3f})"


@dataclass
class QTable:
    """A Q-table for Q-learning."""

    table_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    entries: dict[str, QTableEntry] = field(default_factory=dict)
    learning_rate: float = 0.1
    discount_factor: float = 0.99

    def get_key(self, state: str, action: str) -> str:
        """Get the key for a state-action pair."""
        return f"{state}::{action}"

    def get_q_value(self, state: str, action: str) -> float:
        """Get the Q-value for a state-action pair."""
        key = self.get_key(state, action)
        entry = self.entries.get(key)
        return entry.q_value if entry else 0.0

    def set_q_value(self, state: str, action: str, value: float) -> None:
        """Set the Q-value for a state-action pair."""
        key = self.get_key(state, action)
        if key in self.entries:
            self.entries[key].q_value = value
            self.entries[key].visit_count += 1
            self.entries[key].last_updated = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        else:
            self.entries[key] = QTableEntry(
                state=state,
                action=action,
                q_value=value,
                visit_count=1,
                last_updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )

    def update_q_value(
        self,
        state: str,
        action: str,
        reward: float,
        next_state: str,
        next_action: Optional[str] = None,
    ) -> float:
        """Update Q-value using the Q-learning update rule."""
        current_q = self.get_q_value(state, action)
        if next_action is not None:
            next_q = self.get_q_value(next_state, next_action)
        else:
            # Max Q-value for next state
            next_q = 0.0
            for entry in self.entries.values():
                if entry.state == next_state:
                    next_q = max(next_q, entry.q_value)
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * next_q - current_q
        )
        self.set_q_value(state, action, new_q)
        return new_q

    def entry_count(self) -> int:
        """Return the number of entries."""
        return len(self.entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_id": self.table_id,
            "name": self.name,
            "entries": {k: e.to_dict() for k, e in self.entries.items()},
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "entry_count": self.entry_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QTable":
        return cls(
            table_id=data.get("table_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            entries={k: QTableEntry.from_dict(e) for k, e in data.get("entries", {}).items()},
            learning_rate=data.get("learning_rate", 0.1),
            discount_factor=data.get("discount_factor", 0.99),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QTable):
            return NotImplemented
        return self.table_id == other.table_id

    def __hash__(self) -> int:
        return hash(self.table_id)

    def __str__(self) -> str:
        return f"QTable({self.name}, entries={self.entry_count()})"


@dataclass
class QLearningSession:
    """A Q-learning training session."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    agent_id: str = ""
    env_id: str = ""
    episodes: int = 0
    total_reward: float = 0.0
    avg_reward_per_episode: float = 0.0
    convergence_episode: Optional[int] = None
    q_table_id: Optional[str] = None
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "env_id": self.env_id,
            "episodes": self.episodes,
            "total_reward": self.total_reward,
            "avg_reward_per_episode": self.avg_reward_per_episode,
            "convergence_episode": self.convergence_episode,
            "q_table_id": self.q_table_id,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QLearningSession":
        return cls(
            session_id=data.get("session_id", str(uuid.uuid4())[:16]),
            agent_id=data.get("agent_id", ""),
            env_id=data.get("env_id", ""),
            episodes=data.get("episodes", 0),
            total_reward=data.get("total_reward", 0.0),
            avg_reward_per_episode=data.get("avg_reward_per_episode", 0.0),
            convergence_episode=data.get("convergence_episode"),
            q_table_id=data.get("q_table_id"),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QLearningSession):
            return NotImplemented
        return self.session_id == other.session_id

    def __hash__(self) -> int:
        return hash(self.session_id)

    def __str__(self) -> str:
        return f"QLearningSession(episodes={self.episodes}, avg_reward={self.avg_reward_per_episode:.2f})"


@dataclass
class QLearningManager:
    """A manager of Q-tables, Q-learning sessions, and Q-learning state."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    q_tables: dict[str, QTable] = field(default_factory=dict)
    sessions: dict[str, QLearningSession] = field(default_factory=dict)

    def add_q_table(self, table: QTable) -> None:
        """Add a Q-table."""
        self.q_tables[table.table_id] = table

    def add_session(self, session: QLearningSession) -> None:
        """Add a session."""
        self.sessions[session.session_id] = session

    def get_q_table(self, table_id: str) -> Optional[QTable]:
        """Get a Q-table by ID."""
        return self.q_tables.get(table_id)

    def get_session(self, session_id: str) -> Optional[QLearningSession]:
        """Get a session by ID."""
        return self.sessions.get(session_id)

    def q_table_count(self) -> int:
        """Return the number of Q-tables."""
        return len(self.q_tables)

    def session_count(self) -> int:
        """Return the number of sessions."""
        return len(self.sessions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "q_tables": {tid: t.to_dict() for tid, t in self.q_tables.items()},
            "sessions": {sid: s.to_dict() for sid, s in self.sessions.items()},
            "q_table_count": self.q_table_count(),
            "session_count": self.session_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QLearningManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            q_tables={tid: QTable.from_dict(t) for tid, t in data.get("q_tables", {}).items()},
            sessions={sid: QLearningSession.from_dict(s) for sid, s in data.get("sessions", {}).items()},
        )

    def clone(self) -> "QLearningManager":
        return QLearningManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QLearningManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"QLearningManager({self.name}, tables={self.q_table_count()}, sessions={self.session_count()})"


@dataclass
class QLearningConfig:
    """Q-learning engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_learning_rate: float = 0.1
    default_discount_factor: float = 0.99
    default_exploration_rate: float = 0.1
    max_q_tables: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_learning_rate": self.default_learning_rate,
            "default_discount_factor": self.default_discount_factor,
            "default_exploration_rate": self.default_exploration_rate,
            "max_q_tables": self.max_q_tables,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QLearningConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_learning_rate=data.get("default_learning_rate", 0.1),
            default_discount_factor=data.get("default_discount_factor", 0.99),
            default_exploration_rate=data.get("default_exploration_rate", 0.1),
            max_q_tables=data.get("max_q_tables", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QLearningConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"QLearningConfig({self.name}, lr={self.default_learning_rate})"


__all__ = [
    "QTableEntry",
    "QTable",
    "QLearningSession",
    "QLearningManager",
    "QLearningConfig",
]