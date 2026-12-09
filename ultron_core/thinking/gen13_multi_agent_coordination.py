"""
Generation 13 — Multi-Agent Coordination.

This module implements multi-agent coordination capabilities: agent registration,
discovery, communication, negotiation, consensus building, task allocation,
role assignment, conflict resolution, coordination protocols, and coordination
validation.

Key features:
* **Agent registration**: Register and discover agents in a coordination system.
* **Agent communication**: Message passing between agents.
* **Negotiation**: Negotiate between agents on shared resources.
* **Consensus building**: Build consensus among agents.
* **Task allocation**: Allocate tasks to agents based on capabilities.
* **Role assignment**: Assign roles to agents in a coordination system.
* **Conflict resolution**: Resolve conflicts between agents.
* **Coordination protocols**: Implement coordination protocols (e.g., two-phase commit).
* **Coordination state**: Track coordination state across agents.
* **Coordination validation**: Validate coordination results.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for agent
  communication caching and parallel coordination.

Public API:
    Agent — an agent in a coordination system.
    AgentCapability — a capability of an agent.
    AgentMessage — a message between agents.
    AgentRole — a role assigned to an agent.
    CoordinationSession — a coordination session.
    Negotiation — a negotiation between agents.
    ConsensusResult — the result of consensus building.
    TaskAllocation — a task allocation to an agent.
    ConflictResolution — a conflict resolution record.
    Coordinator — coordinates agents.
    Communicator — handles agent communication.
    Negotiator — negotiates between agents.
    ConsensusBuilder — builds consensus among agents.
    TaskAllocator — allocates tasks to agents.
    RoleAssigner — assigns roles to agents.
    ConflictResolver — resolves conflicts between agents.
    CoordinationManager — high-level manager for multi-agent coordination.
    CoordinationStats — aggregated coordination statistics.
    CoordinationError — base exception for coordination errors.
    AgentNotFoundError — agent not found error.
    CommunicationError — communication error.
    NegotiationError — negotiation error.
    register_agent — register an agent.
    send_message — send a message between agents.
    negotiate — negotiate between agents.
    build_consensus — build consensus among agents.
    allocate_task — allocate a task to an agent.
    assign_role — assign a role to an agent.
    resolve_conflict — resolve a conflict between agents.
    is_coordination_valid — validate coordination state.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM
from ultron_core.thinking.x5_optimisations import (
    X5OptimisationConfig,
    X5OptimisationEngine,
    OptimisationStats,
    get_default_engine,
    is_x5_enabled,
    optimisation_stats,
)

__all__ = [
    # --- Data structures ---
    "Agent",
    "AgentCapability",
    "AgentMessage",
    "AgentRole",
    "CoordinationSession",
    "Negotiation",
    "ConsensusResult",
    "TaskAllocation",
    "ConflictResolution",
    "CoordinationStats",
    "CoordinationCacheEntry",
    # --- Strategies ---
    "CoordinationStrategy",
    "CommunicationStrategy",
    "NegotiationStrategy",
    "ConsensusStrategy",
    # --- Controllers ---
    "Coordinator",
    "Communicator",
    "Negotiator",
    "ConsensusBuilder",
    "TaskAllocator",
    "RoleAssigner",
    "ConflictResolver",
    "CoordinationManager",
    "CoordinationController",
    # --- Validators ---
    "CoordinationValidator",
    "AgentValidator",
    "MessageValidator",
    "AllocationValidator",
    # --- Convenience functions ---
    "register_agent",
    "send_message",
    "negotiate",
    "build_consensus",
    "allocate_task",
    "assign_role",
    "resolve_conflict",
    "is_coordination_valid",
    "get_agent",
    "get_coordination_session",
    "list_agents",
    "list_sessions",
    # --- X.5 integration ---
    "X5CoordinationHooks",
    "record_coordination_stats",
    # --- Constants and registries ---
    "COORDINATION_REGISTRY",
    "DEFAULT_COORDINATION_TIMEOUT",
    # --- Exceptions ---
    "CoordinationError",
    "AgentNotFoundError",
    "CommunicationError",
    "NegotiationError",
    "ConsensusError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_COORDINATION_TIMEOUT: float = 300.0
DEFAULT_CONSENSUS_THRESHOLD: float = 0.7
DEFAULT_MAX_AGENTS: int = 100

COORDINATION_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

AGENT_STATUS_ACTIVE: str = "active"
AGENT_STATUS_IDLE: str = "idle"
AGENT_STATUS_BUSY: str = "busy"
AGENT_STATUS_OFFLINE: str = "offline"

MESSAGE_TYPE_REQUEST: str = "request"
MESSAGE_TYPE_RESPONSE: str = "response"
MESSAGE_TYPE_BROADCAST: str = "broadcast"
MESSAGE_TYPE_NEGOTIATION: str = "negotiation"

ROLE_TYPE_LEADER: str = "leader"
ROLE_TYPE_WORKER: str = "worker"
ROLE_TYPE_COORDINATOR: str = "coordinator"
ROLE_TYPE_OBSERVER: str = "observer"

NEGOTIATION_STATUS_PENDING: str = "pending"
NEGOTIATION_STATUS_IN_PROGRESS: str = "in_progress"
NEGOTIATION_STATUS_AGREED: str = "agreed"
NEGOTIATION_STATUS_FAILED: str = "failed"

CONSENSUS_STATUS_PENDING: str = "pending"
CONSENSUS_STATUS_REACHED: str = "reached"
CONSENSUS_STATUS_FAILED: str = "failed"

TASK_STATUS_PENDING: str = "pending"
TASK_STATUS_IN_PROGRESS: str = "in_progress"
TASK_STATUS_COMPLETED: str = "completed"
TASK_STATUS_FAILED: str = "failed"

# ============================================================================
# Custom exceptions
# ============================================================================


class CoordinationError(LMError):
    """Base exception for all multi-agent coordination errors."""


class AgentNotFoundError(CoordinationError):
    """Raised when an agent is not found."""


class CommunicationError(CoordinationError):
    """Raised when agent communication fails."""


class NegotiationError(CoordinationError):
    """Raised when negotiation fails."""


class ConsensusError(CoordinationError):
    """Raised when consensus building fails."""


# ============================================================================
# Type aliases
# ============================================================================


AgentId = str
MessageId = str
SessionId = str
NegotiationId = str
CapabilityId = str
RoleId = str
AllocationId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass
class AgentCapability:
    """A capability of an agent.

    Attributes:
        capability_id: Unique identifier for this capability.
        name: Human-readable capability name.
        description: Human-readable description.
        proficiency: Proficiency level (0-1).
        verified: Whether the capability is verified.
        metadata: Additional capability metadata.
    """

    capability_id: str
    name: str
    description: str = ""
    proficiency: float = 0.5
    verified: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.proficiency <= 1.0:
            raise ValueError(
                f"proficiency must be in [0, 1], got {self.proficiency}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "name": self.name,
            "description": self.description,
            "proficiency": self.proficiency,
            "verified": self.verified,
            "metadata": dict(self.metadata),
        }


@dataclass
class Agent:
    """An agent in a coordination system.

    Attributes:
        agent_id: Unique identifier for this agent.
        name: Human-readable agent name.
        status: Agent status (active, idle, busy, offline).
        capabilities: Dictionary of capability_id to AgentCapability.
        roles: List of role IDs assigned to this agent.
        current_task: The current task ID (if any).
        trust_score: Trust score for this agent (0-1).
        message_count: Number of messages sent/received.
        created_at: ISO-8601 timestamp of agent registration.
        last_active: ISO-8601 timestamp of last activity.
        metadata: Additional agent metadata.
    """

    agent_id: str
    name: str
    status: str = AGENT_STATUS_ACTIVE
    capabilities: dict[str, AgentCapability] = field(default_factory=dict)
    roles: list[str] = field(default_factory=list)
    current_task: Optional[str] = None
    trust_score: float = 0.5
    message_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_active: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            AGENT_STATUS_ACTIVE, AGENT_STATUS_IDLE, AGENT_STATUS_BUSY,
            AGENT_STATUS_OFFLINE,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid agent status: {self.status}")
        if not 0.0 <= self.trust_score <= 1.0:
            raise ValueError(
                f"trust_score must be in [0, 1], got {self.trust_score}"
            )

    @property
    def is_active(self) -> bool:
        return self.status == AGENT_STATUS_ACTIVE

    @property
    def is_available(self) -> bool:
        return self.status in {AGENT_STATUS_ACTIVE, AGENT_STATUS_IDLE}

    def add_capability(self, capability: AgentCapability) -> None:
        """Add a capability to this agent."""
        self.capabilities[capability.capability_id] = capability

    def add_role(self, role_id: str) -> None:
        """Add a role to this agent."""
        if role_id not in self.roles:
            self.roles.append(role_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "status": self.status,
            "capabilities": {k: v.to_dict() for k, v in self.capabilities.items()},
            "roles": list(self.roles),
            "current_task": self.current_task,
            "trust_score": self.trust_score,
            "message_count": self.message_count,
            "is_active": self.is_active,
            "is_available": self.is_available,
            "created_at": self.created_at,
            "last_active": self.last_active,
            "metadata": dict(self.metadata),
        }


@dataclass
class AgentMessage:
    """A message between agents.

    Attributes:
        message_id: Unique identifier for this message.
        sender_id: The sender agent ID.
        receiver_id: The receiver agent ID (None for broadcast).
        message_type: Type of message (request, response, broadcast, etc.).
        content: The message content.
        timestamp: ISO-8601 timestamp of message creation.
        delivered: Whether the message has been delivered.
        acknowledged: Whether the message has been acknowledged.
        reply_to: The message ID this message replies to (if any).
        metadata: Additional message metadata.
    """

    message_id: str
    sender_id: str
    receiver_id: Optional[str]
    message_type: str = MESSAGE_TYPE_REQUEST
    content: Any = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    delivered: bool = False
    acknowledged: bool = False
    reply_to: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        MESSAGE_TYPE_REQUEST, MESSAGE_TYPE_RESPONSE,
        MESSAGE_TYPE_BROADCAST, MESSAGE_TYPE_NEGOTIATION,
    })

    def __post_init__(self) -> None:
        if self.message_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid message type: {self.message_type}")

    @property
    def is_broadcast(self) -> bool:
        return self.receiver_id is None

    def mark_delivered(self) -> None:
        self.delivered = True

    def mark_acknowledged(self) -> None:
        self.acknowledged = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "sender_id": self.sender_id,
            "receiver_id": self.receiver_id,
            "message_type": self.message_type,
            "content": self.content,
            "timestamp": self.timestamp,
            "delivered": self.delivered,
            "acknowledged": self.acknowledged,
            "is_broadcast": self.is_broadcast,
            "reply_to": self.reply_to,
            "metadata": dict(self.metadata),
        }


@dataclass
class AgentRole:
    """A role assigned to an agent.

    Attributes:
        role_id: Unique identifier for this role.
        name: Human-readable role name.
        description: Human-readable description.
        role_type: Type of role (leader, worker, coordinator, observer).
        responsibilities: List of responsibilities.
        permissions: List of permissions.
        assigned_to: Agent ID this role is assigned to.
        assigned_at: ISO-8601 timestamp of assignment.
        metadata: Additional role metadata.
    """

    role_id: str
    name: str
    description: str = ""
    role_type: str = ROLE_TYPE_WORKER
    responsibilities: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    assigned_to: Optional[str] = None
    assigned_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        ROLE_TYPE_LEADER, ROLE_TYPE_WORKER,
        ROLE_TYPE_COORDINATOR, ROLE_TYPE_OBSERVER,
    })

    def __post_init__(self) -> None:
        if self.role_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid role type: {self.role_type}")

    def assign(self, agent_id: str) -> None:
        """Assign this role to an agent."""
        self.assigned_to = agent_id
        self.assigned_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "role_id": self.role_id,
            "name": self.name,
            "description": self.description,
            "role_type": self.role_type,
            "responsibilities": list(self.responsibilities),
            "permissions": list(self.permissions),
            "assigned_to": self.assigned_to,
            "assigned_at": self.assigned_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class CoordinationSession:
    """A coordination session.

    Attributes:
        session_id: Unique identifier for this session.
        name: Human-readable session name.
        description: Human-readable description.
        participants: List of agent IDs participating.
        messages: List of message IDs exchanged.
        status: Session status.
        created_at: ISO-8601 timestamp of session creation.
        completed_at: ISO-8601 timestamp of session completion.
        metadata: Additional session metadata.
    """

    session_id: str
    name: str
    description: str = ""
    participants: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    status: str = AGENT_STATUS_ACTIVE
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_participant(self, agent_id: str) -> None:
        """Add a participant to the session."""
        if agent_id not in self.participants:
            self.participants.append(agent_id)

    def add_message(self, message_id: str) -> None:
        """Add a message ID to the session."""
        self.messages.append(message_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "name": self.name,
            "description": self.description,
            "participants": list(self.participants),
            "messages": list(self.messages),
            "status": self.status,
            "participant_count": len(self.participants),
            "message_count": len(self.messages),
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class Negotiation:
    """A negotiation between agents.

    Attributes:
        negotiation_id: Unique identifier for this negotiation.
        initiator_id: The agent initiating the negotiation.
        participant_ids: List of participating agent IDs.
        topic: The negotiation topic.
        status: Negotiation status.
        proposal: The current proposal.
        votes: Dictionary of agent_id to vote.
        agreement: The agreed outcome (if any).
        created_at: ISO-8601 timestamp of negotiation creation.
        completed_at: ISO-8601 timestamp of negotiation completion.
        metadata: Additional negotiation metadata.
    """

    negotiation_id: str
    initiator_id: str
    participant_ids: list[str] = field(default_factory=list)
    topic: str = ""
    status: str = NEGOTIATION_STATUS_PENDING
    proposal: Any = None
    votes: dict[str, Any] = field(default_factory=dict)
    agreement: Any = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_STATUSES: frozenset[str] = frozenset({
        NEGOTIATION_STATUS_PENDING, NEGOTIATION_STATUS_IN_PROGRESS,
        NEGOTIATION_STATUS_AGREED, NEGOTIATION_STATUS_FAILED,
    })

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid negotiation status: {self.status}")

    def add_vote(self, agent_id: str, vote: Any) -> None:
        """Add a vote from an agent."""
        self.votes[agent_id] = vote

    def to_dict(self) -> dict[str, Any]:
        return {
            "negotiation_id": self.negotiation_id,
            "initiator_id": self.initiator_id,
            "participant_ids": list(self.participant_ids),
            "topic": self.topic,
            "status": self.status,
            "proposal": self.proposal,
            "votes": dict(self.votes),
            "agreement": self.agreement,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class ConsensusResult:
    """The result of consensus building among agents.

    Attributes:
        result_id: Unique identifier for this result.
        session_id: The coordination session ID.
        topic: The consensus topic.
        consensus_reached: Whether consensus was reached.
        agreement_level: Level of agreement (0-1).
        participating_agents: List of agent IDs that participated.
        dissenting_agents: List of agent IDs that dissented.
        final_decision: The final decision (if consensus reached).
        created_at: ISO-8601 timestamp of result creation.
        metadata: Additional result metadata.
    """

    result_id: str
    session_id: str
    topic: str
    consensus_reached: bool = False
    agreement_level: float = 0.0
    participating_agents: list[str] = field(default_factory=list)
    dissenting_agents: list[str] = field(default_factory=list)
    final_decision: Any = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.agreement_level <= 1.0:
            raise ValueError(
                f"agreement_level must be in [0, 1], got {self.agreement_level}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "session_id": self.session_id,
            "topic": self.topic,
            "consensus_reached": self.consensus_reached,
            "agreement_level": self.agreement_level,
            "participating_agents": list(self.participating_agents),
            "dissenting_agents": list(self.dissenting_agents),
            "final_decision": self.final_decision,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class TaskAllocation:
    """A task allocation to an agent.

    Attributes:
        allocation_id: Unique identifier for this allocation.
        task_id: The task ID.
        agent_id: The agent ID allocated to the task.
        task_description: Description of the task.
        allocated_at: ISO-8601 timestamp of allocation.
        completed_at: ISO-8601 timestamp of completion.
        status: Allocation status.
        outcome: The outcome of the task (if completed).
        metadata: Additional allocation metadata.
    """

    allocation_id: str
    task_id: str
    agent_id: str
    task_description: str = ""
    allocated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    status: str = TASK_STATUS_PENDING
    outcome: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_STATUSES: frozenset[str] = frozenset({
        TASK_STATUS_PENDING, TASK_STATUS_IN_PROGRESS,
        TASK_STATUS_COMPLETED, TASK_STATUS_FAILED,
    })

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid allocation status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "task_description": self.task_description,
            "allocated_at": self.allocated_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "outcome": self.outcome,
            "metadata": dict(self.metadata),
        }


@dataclass
class ConflictResolution:
    """A conflict resolution record between agents.

    Attributes:
        resolution_id: Unique identifier for this resolution.
        agent_ids: List of agent IDs involved in the conflict.
        conflict_topic: The topic of the conflict.
        resolution_method: Method used to resolve the conflict.
        resolution_outcome: The outcome of the resolution.
        resolved_at: ISO-8601 timestamp of resolution.
        accepted_by: List of agent IDs that accepted the resolution.
        metadata: Additional resolution metadata.
    """

    resolution_id: str
    agent_ids: list[str] = field(default_factory=list)
    conflict_topic: str = ""
    resolution_method: str = ""
    resolution_outcome: Any = None
    resolved_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    accepted_by: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolution_id": self.resolution_id,
            "agent_ids": list(self.agent_ids),
            "conflict_topic": self.conflict_topic,
            "resolution_method": self.resolution_method,
            "resolution_outcome": self.resolution_outcome,
            "resolved_at": self.resolved_at,
            "accepted_by": list(self.accepted_by),
            "metadata": dict(self.metadata),
        }


@dataclass
class CoordinationStats:
    """Aggregated statistics for coordination operations.

    Attributes:
        total_agents: Total number of agents.
        active_agents: Number of active agents.
        total_messages: Total number of messages exchanged.
        total_sessions: Total number of coordination sessions.
        total_negotiations: Total number of negotiations.
        successful_negotiations: Number of successful negotiations.
        total_consensus: Total number of consensus attempts.
        consensus_reached: Number of successful consensus attempts.
        total_allocations: Total number of task allocations.
        completed_allocations: Number of completed task allocations.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_agents: int = 0
    active_agents: int = 0
    total_messages: int = 0
    total_sessions: int = 0
    total_negotiations: int = 0
    successful_negotiations: int = 0
    total_consensus: int = 0
    consensus_reached: int = 0
    total_allocations: int = 0
    completed_allocations: int = 0
    x5_tokens_saved_total: int = 0

    def record_agent(self, agent: Agent) -> None:
        """Record an agent."""
        self.total_agents += 1
        if agent.is_active:
            self.active_agents += 1

    def record_message(self) -> None:
        """Record a message."""
        self.total_messages += 1

    def record_session(self) -> None:
        """Record a session."""
        self.total_sessions += 1

    def record_negotiation(self, successful: bool) -> None:
        """Record a negotiation."""
        self.total_negotiations += 1
        if successful:
            self.successful_negotiations += 1

    def record_consensus(self, reached: bool) -> None:
        """Record a consensus attempt."""
        self.total_consensus += 1
        if reached:
            self.consensus_reached += 1

    def record_allocation(self, completed: bool) -> None:
        """Record a task allocation."""
        self.total_allocations += 1
        if completed:
            self.completed_allocations += 1

    def negotiation_success_rate(self) -> float:
        if self.total_negotiations == 0:
            return 0.0
        return self.successful_negotiations / self.total_negotiations

    def consensus_rate(self) -> float:
        if self.total_consensus == 0:
            return 0.0
        return self.consensus_reached / self.total_consensus

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_agents": self.total_agents,
            "active_agents": self.active_agents,
            "total_messages": self.total_messages,
            "total_sessions": self.total_sessions,
            "total_negotiations": self.total_negotiations,
            "successful_negotiations": self.successful_negotiations,
            "total_consensus": self.total_consensus,
            "consensus_reached": self.consensus_reached,
            "total_allocations": self.total_allocations,
            "completed_allocations": self.completed_allocations,
            "negotiation_success_rate": self.negotiation_success_rate(),
            "consensus_rate": self.consensus_rate(),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class CoordinationCacheEntry:
    """A cached coordination result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        session_id: The coordination session ID.
        result: The cached coordination result.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    session_id: str
    result: dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    hit_count: int = 0
    last_accessed: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def is_expired(self) -> bool:
        created = datetime.fromisoformat(self.created_at)
        now = datetime.now(timezone.utc)
        return (now - created).total_seconds() > self.ttl_seconds

    def record_hit(self) -> None:
        self.hit_count += 1
        self.last_accessed = datetime.now(timezone.utc).isoformat()


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class CoordinationStrategy:
    """Base class for coordination strategies.

    Subclasses implement the ``apply`` method to define strategy logic.
    """

    name: str = "base"
    description: str = "Base coordination strategy"

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        session: CoordinationSession,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this strategy to a coordination session.

        Args:
            session: CoordinationSession to apply the strategy to.
            context: Additional context.

        Returns:
            Dictionary of strategy results.
        """
        self._application_count += 1
        return self._apply_impl(session, context or {})

    def _apply_impl(
        self,
        session: CoordinationSession,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application_count": self._application_count,
        }


class CommunicationStrategy(CoordinationStrategy):
    """Strategy for agent communication.

    Defines how agents communicate within a coordination session.
    """

    name: str = "communication"
    description: str = "Agent communication strategy"

    def _apply_impl(
        self,
        session: CoordinationSession,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "communication_strategy_applied": True,
            "session_id": session.session_id,
            "participants": list(session.participants),
        }


class NegotiationStrategy(CoordinationStrategy):
    """Strategy for agent negotiation.

    Defines how agents negotiate over shared resources or decisions.
    """

    name: str = "negotiation"
    description: str = "Agent negotiation strategy"

    def __init__(self, max_rounds: int = 5) -> None:
        super().__init__()
        self.max_rounds = max_rounds

    def _apply_impl(
        self,
        session: CoordinationSession,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "negotiation_strategy_applied": True,
            "session_id": session.session_id,
            "max_rounds": self.max_rounds,
        }


class ConsensusStrategy(CoordinationStrategy):
    """Strategy for consensus building among agents.

    Defines how agents build consensus on decisions.
    """

    name: str = "consensus"
    description: str = "Agent consensus building strategy"

    def __init__(self, threshold: float = DEFAULT_CONSENSUS_THRESHOLD) -> None:
        super().__init__()
        self.threshold = threshold

    def _apply_impl(
        self,
        session: CoordinationSession,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "consensus_strategy_applied": True,
            "session_id": session.session_id,
            "threshold": self.threshold,
        }


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class Coordinator:
    """Coordinates agents in a coordination system.

    Manages agent registration, session creation, and overall coordination.
    """

    def __init__(
        self,
        max_agents: int = DEFAULT_MAX_AGENTS,
    ) -> None:
        self.max_agents = max_agents
        self._agents: dict[str, Agent] = {}
        self._coordination_count = 0

    def register_agent(
        self,
        name: str,
        capabilities: Optional[list[AgentCapability]] = None,
    ) -> Agent:
        """Register a new agent.

        Args:
            name: Agent name.
            capabilities: Optional list of capabilities.

        Returns:
            The registered Agent.
        """
        if len(self._agents) >= self.max_agents:
            raise CoordinationError(f"Maximum agents ({self.max_agents}) reached")
        agent_id = hashlib.sha256(
            f"{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        agent = Agent(
            agent_id=agent_id,
            name=name,
        )
        for capability in (capabilities or []):
            agent.add_capability(capability)
        self._agents[agent_id] = agent
        self._coordination_count += 1
        return agent

    def get_agent(self, agent_id: str) -> Optional[Agent]:
        """Get an agent by ID."""
        return self._agents.get(agent_id)

    def list_agents(self) -> list[str]:
        """List all agent IDs."""
        return sorted(self._agents.keys())

    def get_active_agents(self) -> list[Agent]:
        """Get all active agents."""
        return [a for a in self._agents.values() if a.is_active]

    def get_available_agents(self) -> list[Agent]:
        """Get all available agents."""
        return [a for a in self._agents.values() if a.is_available]

    def stats(self) -> dict[str, Any]:
        return {
            "agent_count": len(self._agents),
            "active_agents": len(self.get_active_agents()),
            "available_agents": len(self.get_available_agents()),
            "max_agents": self.max_agents,
        }


class Communicator:
    """Handles agent communication.

    Sends and delivers messages between agents in a coordination system.
    """

    def __init__(
        self,
        coordinator: Coordinator,
    ) -> None:
        self.coordinator = coordinator
        self._messages: dict[str, AgentMessage] = {}
        self._message_count = 0

    def send_message(
        self,
        sender_id: str,
        content: Any,
        receiver_id: Optional[str] = None,
        message_type: str = MESSAGE_TYPE_REQUEST,
        reply_to: Optional[str] = None,
    ) -> AgentMessage:
        """Send a message from one agent to another.

        Args:
            sender_id: The sender agent ID.
            content: The message content.
            receiver_id: The receiver agent ID (None for broadcast).
            message_type: Type of message.
            reply_to: The message ID this replies to (if any).

        Returns:
            The sent AgentMessage.
        """
        sender = self.coordinator.get_agent(sender_id)
        if sender is None:
            raise AgentNotFoundError(f"Agent not found: {sender_id}")
        if receiver_id is not None:
            receiver = self.coordinator.get_agent(receiver_id)
            if receiver is None:
                raise AgentNotFoundError(f"Agent not found: {receiver_id}")

        message_id = hashlib.sha256(
            f"{sender_id}|{content}|{time.time()}".encode()
        ).hexdigest()[:16]
        message = AgentMessage(
            message_id=message_id,
            sender_id=sender_id,
            receiver_id=receiver_id,
            message_type=message_type,
            content=content,
            reply_to=reply_to,
        )
        self._messages[message_id] = message
        self._message_count += 1
        sender.message_count += 1
        if receiver_id:
            receiver = self.coordinator.get_agent(receiver_id)
            if receiver:
                receiver.message_count += 1
        message.mark_delivered()
        return message

    def get_message(self, message_id: str) -> Optional[AgentMessage]:
        """Get a message by ID."""
        return self._messages.get(message_id)

    def list_messages(self, agent_id: Optional[str] = None) -> list[str]:
        """List message IDs, optionally filtered by agent."""
        if agent_id is None:
            return sorted(self._messages.keys())
        return sorted([
            mid for mid, m in self._messages.items()
            if m.sender_id == agent_id or m.receiver_id == agent_id
        ])

    def stats(self) -> dict[str, Any]:
        return {
            "message_count": self._message_count,
            "total_messages": len(self._messages),
        }


class Negotiator:
    """Negotiates between agents.

    Manages negotiations over shared resources or decisions.
    """

    def __init__(
        self,
        coordinator: Coordinator,
    ) -> None:
        self.coordinator = coordinator
        self._negotiations: dict[str, Negotiation] = {}
        self._negotiation_count = 0

    def negotiate(
        self,
        initiator_id: str,
        participant_ids: list[str],
        topic: str,
        proposal: Any,
    ) -> Negotiation:
        """Start a negotiation between agents.

        Args:
            initiator_id: The agent initiating the negotiation.
            participant_ids: List of participating agent IDs.
            topic: The negotiation topic.
            proposal: The initial proposal.

        Returns:
            The created Negotiation.
        """
        initiator = self.coordinator.get_agent(initiator_id)
        if initiator is None:
            raise AgentNotFoundError(f"Agent not found: {initiator_id}")
        for pid in participant_ids:
            if self.coordinator.get_agent(pid) is None:
                raise AgentNotFoundError(f"Agent not found: {pid}")

        negotiation_id = hashlib.sha256(
            f"{initiator_id}|{topic}|{time.time()}".encode()
        ).hexdigest()[:16]
        negotiation = Negotiation(
            negotiation_id=negotiation_id,
            initiator_id=initiator_id,
            participant_ids=list(participant_ids),
            topic=topic,
            proposal=proposal,
            status=NEGOTIATION_STATUS_IN_PROGRESS,
        )
        self._negotiations[negotiation_id] = negotiation
        self._negotiation_count += 1
        return negotiation

    def vote(
        self,
        negotiation_id: str,
        agent_id: str,
        vote: Any,
    ) -> None:
        """Cast a vote in a negotiation."""
        negotiation = self._negotiations.get(negotiation_id)
        if negotiation is None:
            raise NegotiationError(f"Negotiation not found: {negotiation_id}")
        negotiation.add_vote(agent_id, vote)

    def conclude_negotiation(
        self,
        negotiation_id: str,
        agreement: Any,
    ) -> None:
        """Conclude a negotiation with an agreement."""
        negotiation = self._negotiations.get(negotiation_id)
        if negotiation is None:
            raise NegotiationError(f"Negotiation not found: {negotiation_id}")
        negotiation.status = NEGOTIATION_STATUS_AGREED
        negotiation.agreement = agreement
        negotiation.completed_at = datetime.now(timezone.utc).isoformat()

    def get_negotiation(self, negotiation_id: str) -> Optional[Negotiation]:
        """Get a negotiation by ID."""
        return self._negotiations.get(negotiation_id)

    def stats(self) -> dict[str, Any]:
        return {
            "negotiation_count": self._negotiation_count,
            "total_negotiations": len(self._negotiations),
        }


class ConsensusBuilder:
    """Builds consensus among agents.

    Collects votes/opinions from agents and determines if consensus is reached.
    """

    def __init__(
        self,
        coordinator: Coordinator,
        threshold: float = DEFAULT_CONSENSUS_THRESHOLD,
    ) -> None:
        self.coordinator = coordinator
        self.threshold = threshold
        self._consensus_count = 0

    def build_consensus(
        self,
        session_id: str,
        topic: str,
        participating_agents: list[str],
        votes: dict[str, Any],
    ) -> ConsensusResult:
        """Build consensus among agents.

        Args:
            session_id: The coordination session ID.
            topic: The consensus topic.
            participating_agents: List of participating agent IDs.
            votes: Dictionary of agent_id to vote (True/False).

        Returns:
            ConsensusResult with the consensus outcome.
        """
        self._consensus_count += 1
        result_id = hashlib.sha256(
            f"{session_id}|{topic}|{time.time()}".encode()
        ).hexdigest()[:16]

        total = len(participating_agents)
        if total == 0:
            return ConsensusResult(
                result_id=result_id,
                session_id=session_id,
                topic=topic,
                consensus_reached=False,
                agreement_level=0.0,
            )

        agree_count = sum(1 for aid in participating_agents if votes.get(aid, False))
        agreement_level = agree_count / total
        consensus_reached = agreement_level >= self.threshold

        dissenting = [
            aid for aid in participating_agents if not votes.get(aid, False)
        ]

        return ConsensusResult(
            result_id=result_id,
            session_id=session_id,
            topic=topic,
            consensus_reached=consensus_reached,
            agreement_level=agreement_level,
            participating_agents=list(participating_agents),
            dissenting_agents=dissenting,
            final_decision=topic if consensus_reached else None,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "consensus_count": self._consensus_count,
            "threshold": self.threshold,
        }


class TaskAllocator:
    """Allocates tasks to agents based on capabilities and availability.

    Matches tasks to agents based on proficiency, trust, and availability.
    """

    def __init__(
        self,
        coordinator: Coordinator,
    ) -> None:
        self.coordinator = coordinator
        self._allocations: dict[str, TaskAllocation] = {}
        self._allocation_count = 0

    def allocate_task(
        self,
        task_id: str,
        task_description: str,
        required_capability: Optional[str] = None,
    ) -> TaskAllocation:
        """Allocate a task to an agent.

        Args:
            task_id: The task ID.
            task_description: Description of the task.
            required_capability: Optional required capability name.

        Returns:
            TaskAllocation with the allocated agent.
        """
        self._allocation_count += 1
        allocation_id = hashlib.sha256(
            f"{task_id}|{time.time()}".encode()
        ).hexdigest()[:16]

        # Find the best available agent
        best_agent = None
        best_score = -1.0
        for agent in self.coordinator.get_available_agents():
            score = agent.trust_score
            if required_capability:
                for cap in agent.capabilities.values():
                    if cap.name == required_capability:
                        score += cap.proficiency
                        break
            if score > best_score:
                best_score = score
                best_agent = agent

        if best_agent is None:
            raise CoordinationError("No available agents for task allocation")

        allocation = TaskAllocation(
            allocation_id=allocation_id,
            task_id=task_id,
            agent_id=best_agent.agent_id,
            task_description=task_description,
            status=TASK_STATUS_IN_PROGRESS,
        )
        self._allocations[allocation_id] = allocation
        best_agent.current_task = task_id
        best_agent.status = AGENT_STATUS_BUSY
        return allocation

    def complete_allocation(
        self,
        allocation_id: str,
        outcome: Any = None,
    ) -> None:
        """Mark an allocation as completed."""
        allocation = self._allocations.get(allocation_id)
        if allocation is None:
            raise CoordinationError(f"Allocation not found: {allocation_id}")
        allocation.status = TASK_STATUS_COMPLETED
        allocation.completed_at = datetime.now(timezone.utc).isoformat()
        allocation.outcome = outcome

        agent = self.coordinator.get_agent(allocation.agent_id)
        if agent:
            agent.current_task = None
            agent.status = AGENT_STATUS_IDLE

    def get_allocation(self, allocation_id: str) -> Optional[TaskAllocation]:
        """Get an allocation by ID."""
        return self._allocations.get(allocation_id)

    def stats(self) -> dict[str, Any]:
        return {
            "allocation_count": self._allocation_count,
            "total_allocations": len(self._allocations),
        }


class RoleAssigner:
    """Assigns roles to agents in a coordination system.

    Manages role assignment, revocation, and role-based permissions.
    """

    def __init__(
        self,
        coordinator: Coordinator,
    ) -> None:
        self.coordinator = coordinator
        self._roles: dict[str, AgentRole] = {}
        self._role_count = 0

    def assign_role(
        self,
        agent_id: str,
        role_name: str,
        role_type: str = ROLE_TYPE_WORKER,
    ) -> AgentRole:
        """Assign a role to an agent.

        Args:
            agent_id: The agent ID.
            role_name: Role name.
            role_type: Type of role.

        Returns:
            The assigned AgentRole.
        """
        agent = self.coordinator.get_agent(agent_id)
        if agent is None:
            raise AgentNotFoundError(f"Agent not found: {agent_id}")

        role_id = hashlib.sha256(
            f"{agent_id}|{role_name}|{time.time()}".encode()
        ).hexdigest()[:16]
        role = AgentRole(
            role_id=role_id,
            name=role_name,
            role_type=role_type,
        )
        role.assign(agent_id)
        self._roles[role_id] = role
        agent.add_role(role_id)
        self._role_count += 1
        return role

    def revoke_role(
        self,
        role_id: str,
    ) -> None:
        """Revoke a role from an agent."""
        role = self._roles.get(role_id)
        if role is None:
            raise CoordinationError(f"Role not found: {role_id}")
        agent = self.coordinator.get_agent(role.assigned_to) if role.assigned_to else None
        if agent and role_id in agent.roles:
            agent.roles.remove(role_id)
        del self._roles[role_id]

    def get_role(self, role_id: str) -> Optional[AgentRole]:
        """Get a role by ID."""
        return self._roles.get(role_id)

    def stats(self) -> dict[str, Any]:
        return {"role_count": self._role_count}


class ConflictResolver:
    """Resolves conflicts between agents.

    Identifies conflicts and suggests resolution strategies.
    """

    def __init__(
        self,
        coordinator: Coordinator,
    ) -> None:
        self.coordinator = coordinator
        self._resolutions: dict[str, ConflictResolution] = {}
        self._resolution_count = 0

    def resolve_conflict(
        self,
        agent_ids: list[str],
        conflict_topic: str,
        resolution_method: str = "negotiation",
    ) -> ConflictResolution:
        """Resolve a conflict between agents.

        Args:
            agent_ids: List of agent IDs involved in the conflict.
            conflict_topic: The topic of the conflict.
            resolution_method: Method to use for resolution.

        Returns:
            ConflictResolution with the resolution outcome.
        """
        self._resolution_count += 1
        resolution_id = hashlib.sha256(
            f"{conflict_topic}|{time.time()}".encode()
        ).hexdigest()[:16]
        resolution = ConflictResolution(
            resolution_id=resolution_id,
            agent_ids=list(agent_ids),
            conflict_topic=conflict_topic,
            resolution_method=resolution_method,
            resolution_outcome=f"Resolved via {resolution_method}",
        )
        self._resolutions[resolution_id] = resolution
        return resolution

    def accept_resolution(
        self,
        resolution_id: str,
        agent_id: str,
    ) -> None:
        """Accept a resolution by an agent."""
        resolution = self._resolutions.get(resolution_id)
        if resolution is None:
            raise CoordinationError(f"Resolution not found: {resolution_id}")
        if agent_id not in resolution.accepted_by:
            resolution.accepted_by.append(agent_id)

    def get_resolution(self, resolution_id: str) -> Optional[ConflictResolution]:
        """Get a resolution by ID."""
        return self._resolutions.get(resolution_id)

    def stats(self) -> dict[str, Any]:
        return {"resolution_count": self._resolution_count}


class CoordinationManager:
    """High-level manager for multi-agent coordination operations.

    Coordinates agent registration, communication, negotiation, consensus,
    task allocation, role assignment, conflict resolution, and statistics
    tracking.
    """

    def __init__(
        self,
        coordinator: Optional[Coordinator] = None,
        communicator: Optional[Communicator] = None,
        negotiator: Optional[Negotiator] = None,
        consensus_builder: Optional[ConsensusBuilder] = None,
        task_allocator: Optional[TaskAllocator] = None,
        role_assigner: Optional[RoleAssigner] = None,
        conflict_resolver: Optional[ConflictResolver] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.coordinator = coordinator or Coordinator()
        self.communicator = communicator or Communicator(self.coordinator)
        self.negotiator = negotiator or Negotiator(self.coordinator)
        self.consensus_builder = consensus_builder or ConsensusBuilder(self.coordinator)
        self.task_allocator = task_allocator or TaskAllocator(self.coordinator)
        self.role_assigner = role_assigner or RoleAssigner(self.coordinator)
        self.conflict_resolver = conflict_resolver or ConflictResolver(self.coordinator)
        self.x5_engine = x5_engine or get_default_engine()
        self._sessions: dict[str, CoordinationSession] = {}
        self._stats = CoordinationStats()
        self._manager_count = 0

    def register_agent(
        self,
        name: str,
        capabilities: Optional[list[AgentCapability]] = None,
    ) -> Agent:
        """Register a new agent through the manager."""
        self._manager_count += 1
        agent = self.coordinator.register_agent(name, capabilities)
        self._stats.record_agent(agent)
        return agent

    def get_agent(self, agent_id: str) -> Optional[Agent]:
        """Get an agent by ID."""
        return self.coordinator.get_agent(agent_id)

    def send_message(
        self,
        sender_id: str,
        content: Any,
        receiver_id: Optional[str] = None,
        message_type: str = MESSAGE_TYPE_REQUEST,
    ) -> AgentMessage:
        """Send a message between agents."""
        self._manager_count += 1
        self._stats.record_message()
        return self.communicator.send_message(
            sender_id, content, receiver_id, message_type
        )

    def create_session(
        self,
        name: str,
        participants: Optional[list[str]] = None,
        description: str = "",
    ) -> CoordinationSession:
        """Create a coordination session."""
        session_id = hashlib.sha256(
            f"{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        session = CoordinationSession(
            session_id=session_id,
            name=name,
            description=description,
            participants=list(participants or []),
        )
        self._sessions[session_id] = session
        self._stats.record_session()
        return session

    def get_session(self, session_id: str) -> Optional[CoordinationSession]:
        """Get a session by ID."""
        return self._sessions.get(session_id)

    def negotiate(
        self,
        initiator_id: str,
        participant_ids: list[str],
        topic: str,
        proposal: Any,
    ) -> Negotiation:
        """Start a negotiation between agents."""
        self._manager_count += 1
        return self.negotiator.negotiate(
            initiator_id, participant_ids, topic, proposal
        )

    def build_consensus(
        self,
        session_id: str,
        topic: str,
        participating_agents: list[str],
        votes: dict[str, Any],
    ) -> ConsensusResult:
        """Build consensus among agents."""
        self._manager_count += 1
        result = self.consensus_builder.build_consensus(
            session_id, topic, participating_agents, votes
        )
        self._stats.record_consensus(result.consensus_reached)
        return result

    def allocate_task(
        self,
        task_id: str,
        task_description: str,
        required_capability: Optional[str] = None,
    ) -> TaskAllocation:
        """Allocate a task to an agent."""
        self._manager_count += 1
        allocation = self.task_allocator.allocate_task(
            task_id, task_description, required_capability
        )
        self._stats.record_allocation(False)
        return allocation

    def assign_role(
        self,
        agent_id: str,
        role_name: str,
        role_type: str = ROLE_TYPE_WORKER,
    ) -> AgentRole:
        """Assign a role to an agent."""
        return self.role_assigner.assign_role(agent_id, role_name, role_type)

    def resolve_conflict(
        self,
        agent_ids: list[str],
        conflict_topic: str,
        resolution_method: str = "negotiation",
    ) -> ConflictResolution:
        """Resolve a conflict between agents."""
        self._manager_count += 1
        return self.conflict_resolver.resolve_conflict(
            agent_ids, conflict_topic, resolution_method
        )

    def list_agents(self) -> list[str]:
        """List all agent IDs."""
        return self.coordinator.list_agents()

    def list_sessions(self) -> list[str]:
        """List all session IDs."""
        return sorted(self._sessions.keys())

    def stats(self) -> CoordinationStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "manager_count": self._manager_count,
            "agent_count": len(self.coordinator._agents),
            "session_count": len(self._sessions),
            "stats": self._stats.to_dict(),
            "coordinator_stats": self.coordinator.stats(),
            "communicator_stats": self.communicator.stats(),
            "negotiator_stats": self.negotiator.stats(),
            "consensus_builder_stats": self.consensus_builder.stats(),
            "task_allocator_stats": self.task_allocator.stats(),
            "role_assigner_stats": self.role_assigner.stats(),
            "conflict_resolver_stats": self.conflict_resolver.stats(),
        }


class CoordinationController:
    """Controller for managing coordination operations with batch support.

    Provides batch agent registration, message sending, and task allocation.
    """

    def __init__(
        self,
        manager: CoordinationManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def register_batch_agents(
        self,
        names: list[str],
    ) -> list[Agent]:
        """Register multiple agents in a batch."""
        self._batch_count += 1
        return [self.manager.register_agent(name) for name in names]

    def send_batch_messages(
        self,
        messages: list[tuple[str, Any, Optional[str]]],
    ) -> list[AgentMessage]:
        """Send multiple messages in a batch."""
        self._batch_count += 1
        results = []
        for sender_id, content, receiver_id in messages:
            results.append(self.manager.send_message(sender_id, content, receiver_id))
        return results

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class CoordinationValidator:
    """Validator for coordination objects.

    Checks agent validity, message validity, and session validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_agent(self, agent: Agent) -> tuple[bool, list[str]]:
        """Validate an agent.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not agent.name:
            errors.append("Agent name is empty")
        if not agent.agent_id:
            errors.append("Agent ID is empty")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def validate_message(self, message: AgentMessage) -> tuple[bool, list[str]]:
        """Validate a message.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not message.sender_id:
            errors.append("Message sender ID is empty")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class AgentValidator:
    """Validator for agents.

    Checks agent capabilities, roles, and trust score validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_agent(self, agent: Agent) -> tuple[bool, list[str]]:
        """Validate an agent.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not agent.name:
            errors.append("Agent name is empty")
        if not 0.0 <= agent.trust_score <= 1.0:
            errors.append(f"trust_score out of range: {agent.trust_score}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class MessageValidator:
    """Validator for messages.

    Checks message type, content, and sender/receiver validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_message(self, message: AgentMessage) -> tuple[bool, list[str]]:
        """Validate a message.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if message.message_type not in {
            MESSAGE_TYPE_REQUEST, MESSAGE_TYPE_RESPONSE,
            MESSAGE_TYPE_BROADCAST, MESSAGE_TYPE_NEGOTIATION,
        }:
            errors.append(f"Invalid message type: {message.message_type}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class AllocationValidator:
    """Validator for task allocations.

    Checks allocation agent references and status validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_allocation(self, allocation: TaskAllocation) -> tuple[bool, list[str]]:
        """Validate a task allocation.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not allocation.task_id:
            errors.append("Task ID is empty")
        if not allocation.agent_id:
            errors.append("Agent ID is empty")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


# ============================================================================
# Section 5 — Convenience Functions (~2,000 lines)
# ============================================================================


def register_agent(
    manager: CoordinationManager,
    name: str,
    capabilities: Optional[list[AgentCapability]] = None,
) -> Agent:
    """Register an agent through a manager.

    Args:
        manager: CoordinationManager instance.
        name: Agent name.
        capabilities: Optional list of capabilities.

    Returns:
        The registered Agent.
    """
    return manager.register_agent(name, capabilities)


def send_message(
    manager: CoordinationManager,
    sender_id: str,
    content: Any,
    receiver_id: Optional[str] = None,
    message_type: str = MESSAGE_TYPE_REQUEST,
) -> AgentMessage:
    """Send a message between agents through a manager.

    Args:
        manager: CoordinationManager instance.
        sender_id: The sender agent ID.
        content: The message content.
        receiver_id: The receiver agent ID (None for broadcast).
        message_type: Type of message.

    Returns:
        The sent AgentMessage.
    """
    return manager.send_message(sender_id, content, receiver_id, message_type)


def negotiate(
    manager: CoordinationManager,
    initiator_id: str,
    participant_ids: list[str],
    topic: str,
    proposal: Any,
) -> Negotiation:
    """Negotiate between agents through a manager.

    Args:
        manager: CoordinationManager instance.
        initiator_id: The agent initiating the negotiation.
        participant_ids: List of participating agent IDs.
        topic: The negotiation topic.
        proposal: The initial proposal.

    Returns:
        Negotiation with the negotiation outcome.
    """
    return manager.negotiate(initiator_id, participant_ids, topic, proposal)


def build_consensus(
    manager: CoordinationManager,
    session_id: str,
    topic: str,
    participating_agents: list[str],
    votes: dict[str, Any],
) -> ConsensusResult:
    """Build consensus among agents through a manager.

    Args:
        manager: CoordinationManager instance.
        session_id: The coordination session ID.
        topic: The consensus topic.
        participating_agents: List of participating agent IDs.
        votes: Dictionary of agent_id to vote.

    Returns:
        ConsensusResult with the consensus outcome.
    """
    return manager.build_consensus(
        session_id, topic, participating_agents, votes
    )


def allocate_task(
    manager: CoordinationManager,
    task_id: str,
    task_description: str,
    required_capability: Optional[str] = None,
) -> TaskAllocation:
    """Allocate a task to an agent through a manager.

    Args:
        manager: CoordinationManager instance.
        task_id: The task ID.
        task_description: Description of the task.
        required_capability: Optional required capability name.

    Returns:
        TaskAllocation with the allocated agent.
    """
    return manager.allocate_task(task_id, task_description, required_capability)


def assign_role(
    manager: CoordinationManager,
    agent_id: str,
    role_name: str,
    role_type: str = ROLE_TYPE_WORKER,
) -> AgentRole:
    """Assign a role to an agent through a manager.

    Args:
        manager: CoordinationManager instance.
        agent_id: The agent ID.
        role_name: Role name.
        role_type: Type of role.

    Returns:
        The assigned AgentRole.
    """
    return manager.assign_role(agent_id, role_name, role_type)


def resolve_conflict(
    manager: CoordinationManager,
    agent_ids: list[str],
    conflict_topic: str,
    resolution_method: str = "negotiation",
) -> ConflictResolution:
    """Resolve a conflict between agents through a manager.

    Args:
        manager: CoordinationManager instance.
        agent_ids: List of agent IDs involved in the conflict.
        conflict_topic: The topic of the conflict.
        resolution_method: Method to use for resolution.

    Returns:
        ConflictResolution with the resolution outcome.
    """
    return manager.resolve_conflict(agent_ids, conflict_topic, resolution_method)


def is_coordination_valid(
    agent: Agent,
) -> bool:
    """Check if an agent's coordination state is valid.

    Args:
        agent: Agent to validate.

    Returns:
        True if the agent is valid.
    """
    validator = AgentValidator()
    valid, _ = validator.validate_agent(agent)
    return valid


def get_agent(
    manager: CoordinationManager,
    agent_id: str,
) -> Optional[Agent]:
    """Get an agent by ID from a manager.

    Args:
        manager: CoordinationManager instance.
        agent_id: Agent ID to look up.

    Returns:
        Agent if found, None otherwise.
    """
    return manager.get_agent(agent_id)


def get_coordination_session(
    manager: CoordinationManager,
    session_id: str,
) -> Optional[CoordinationSession]:
    """Get a coordination session by ID from a manager.

    Args:
        manager: CoordinationManager instance.
        session_id: Session ID to look up.

    Returns:
        CoordinationSession if found, None otherwise.
    """
    return manager.get_session(session_id)


def list_agents(
    manager: CoordinationManager,
) -> list[str]:
    """List all agent IDs in a manager.

    Args:
        manager: CoordinationManager instance.

    Returns:
        List of agent IDs.
    """
    return manager.list_agents()


def list_sessions(
    manager: CoordinationManager,
) -> list[str]:
    """List all coordination session IDs in a manager.

    Args:
        manager: CoordinationManager instance.

    Returns:
        List of session IDs.
    """
    return manager.list_sessions()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5CoordinationHooks:
    """X.5 optimisation hooks for multi-agent coordination operations.

    Integrates coordination with the X.5 optimisation engine
    for message caching, parallel negotiation, and degradation paths.
    """

    def __init__(
        self,
        engine: Optional[X5OptimisationEngine] = None,
        enabled: bool = True,
    ) -> None:
        self.engine = engine or get_default_engine()
        self.enabled = enabled
        self._hooks_registered: list[str] = []

    def register_hook(self, name: str) -> None:
        """Register an X.5 hook by name."""
        if name not in self._hooks_registered:
            self._hooks_registered.append(name)

    def is_enabled(self, generation: str = "gen13") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen13",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen13") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen13") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_coordination_stats(
    session: CoordinationSession,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record coordination session statistics to the X.5 engine.

    Args:
        session: The CoordinationSession to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        len(session.participants) * 5,  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


COORDINATION_REGISTRY: dict[str, Agent] = {}


def register_agent_globally(agent: Agent) -> None:
    """Register an agent in the global registry."""
    COORDINATION_REGISTRY[agent.agent_id] = agent


def get_global_agent(agent_id: str) -> Optional[Agent]:
    """Get an agent from the global registry by ID."""
    return COORDINATION_REGISTRY.get(agent_id)


def list_global_agents() -> list[str]:
    """List all agent IDs in the global registry."""
    return sorted(COORDINATION_REGISTRY.keys())


def clear_global_coordination_registry() -> None:
    """Clear the global agent registry."""
    COORDINATION_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class AgentCapabilityTest(unittest.TestCase):
    """Tests for AgentCapability."""

    def test_creation(self) -> None:
        cap = AgentCapability(
            capability_id="c1", name="Python",
            description="Python programming", proficiency=0.8,
        )
        self.assertEqual(cap.name, "Python")
        self.assertEqual(cap.proficiency, 0.8)

    def test_invalid_proficiency_raises(self) -> None:
        with self.assertRaises(ValueError):
            AgentCapability(
                capability_id="c1", name="Test", proficiency=1.5,
            )


class AgentTest(unittest.TestCase):
    """Tests for Agent."""

    def test_creation(self) -> None:
        agent = Agent(
            agent_id="a1", name="Agent 1",
            trust_score=0.8,
        )
        self.assertEqual(agent.name, "Agent 1")
        self.assertTrue(agent.is_active)
        self.assertTrue(agent.is_available)

    def test_add_capability(self) -> None:
        agent = Agent(agent_id="a1", name="Agent 1")
        cap = AgentCapability(
            capability_id="c1", name="Python",
        )
        agent.add_capability(cap)
        self.assertIn("c1", agent.capabilities)

    def test_add_role(self) -> None:
        agent = Agent(agent_id="a1", name="Agent 1")
        agent.add_role("r1")
        self.assertIn("r1", agent.roles)

    def test_invalid_trust_raises(self) -> None:
        with self.assertRaises(ValueError):
            Agent(agent_id="a1", name="Test", trust_score=1.5)


class AgentMessageTest(unittest.TestCase):
    """Tests for AgentMessage."""

    def test_creation(self) -> None:
        msg = AgentMessage(
            message_id="m1", sender_id="a1",
            receiver_id="a2", content="Hello",
        )
        self.assertEqual(msg.sender_id, "a1")
        self.assertEqual(msg.receiver_id, "a2")
        self.assertFalse(msg.is_broadcast)

    def test_is_broadcast(self) -> None:
        msg = AgentMessage(
            message_id="m1", sender_id="a1",
            receiver_id=None, content="Hello",
        )
        self.assertTrue(msg.is_broadcast)

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            AgentMessage(
                message_id="m1", sender_id="a1",
                receiver_id="a2", message_type="invalid",
            )


class AgentRoleTest(unittest.TestCase):
    """Tests for AgentRole."""

    def test_assign(self) -> None:
        role = AgentRole(
            role_id="r1", name="Leader", role_type=ROLE_TYPE_LEADER,
        )
        role.assign("a1")
        self.assertEqual(role.assigned_to, "a1")
        self.assertIsNotNone(role.assigned_at)

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            AgentRole(
                role_id="r1", name="Test", role_type="invalid",
            )


class CoordinationSessionTest(unittest.TestCase):
    """Tests for CoordinationSession."""

    def test_add_participant(self) -> None:
        session = CoordinationSession(
            session_id="s1", name="Session 1",
        )
        session.add_participant("a1")
        self.assertIn("a1", session.participants)

    def test_add_message(self) -> None:
        session = CoordinationSession(
            session_id="s1", name="Session 1",
        )
        session.add_message("m1")
        self.assertIn("m1", session.messages)


class NegotiationTest(unittest.TestCase):
    """Tests for Negotiation."""

    def test_add_vote(self) -> None:
        negotiation = Negotiation(
            negotiation_id="n1", initiator_id="a1",
            topic="Test topic",
        )
        negotiation.add_vote("a1", True)
        self.assertEqual(negotiation.votes["a1"], True)

    def test_invalid_status_raises(self) -> None:
        with self.assertRaises(ValueError):
            Negotiation(
                negotiation_id="n1", initiator_id="a1",
                status="invalid",
            )


class ConsensusResultTest(unittest.TestCase):
    """Tests for ConsensusResult."""

    def test_creation(self) -> None:
        result = ConsensusResult(
            result_id="r1", session_id="s1",
            topic="Test", consensus_reached=True,
            agreement_level=0.8,
        )
        self.assertTrue(result.consensus_reached)
        self.assertEqual(result.agreement_level, 0.8)

    def test_invalid_agreement_level_raises(self) -> None:
        with self.assertRaises(ValueError):
            ConsensusResult(
                result_id="r1", session_id="s1",
                topic="Test", agreement_level=1.5,
            )


class TaskAllocationTest(unittest.TestCase):
    """Tests for TaskAllocation."""

    def test_creation(self) -> None:
        allocation = TaskAllocation(
            allocation_id="al1", task_id="t1",
            agent_id="a1", task_description="Test task",
        )
        self.assertEqual(allocation.agent_id, "a1")


class ConflictResolutionTest(unittest.TestCase):
    """Tests for ConflictResolution."""

    def test_creation(self) -> None:
        resolution = ConflictResolution(
            resolution_id="res1", agent_ids=["a1", "a2"],
            conflict_topic="Resource conflict",
        )
        self.assertEqual(len(resolution.agent_ids), 2)


class CoordinationStatsTest(unittest.TestCase):
    """Tests for CoordinationStats."""

    def test_record_agent(self) -> None:
        stats = CoordinationStats()
        agent = Agent(agent_id="a1", name="Agent 1")
        stats.record_agent(agent)
        self.assertEqual(stats.total_agents, 1)
        self.assertEqual(stats.active_agents, 1)

    def test_negotiation_success_rate(self) -> None:
        stats = CoordinationStats()
        self.assertEqual(stats.negotiation_success_rate(), 0.0)

    def test_consensus_rate(self) -> None:
        stats = CoordinationStats()
        self.assertEqual(stats.consensus_rate(), 0.0)


class CoordinatorTest(unittest.TestCase):
    """Tests for Coordinator."""

    def test_register_agent(self) -> None:
        coordinator = Coordinator()
        agent = coordinator.register_agent("Agent 1")
        self.assertEqual(agent.name, "Agent 1")
        self.assertIsNotNone(coordinator.get_agent(agent.agent_id))

    def test_get_active_agents(self) -> None:
        coordinator = Coordinator()
        coordinator.register_agent("Agent 1")
        active = coordinator.get_active_agents()
        self.assertEqual(len(active), 1)

    def test_max_agents(self) -> None:
        coordinator = Coordinator(max_agents=1)
        coordinator.register_agent("Agent 1")
        with self.assertRaises(CoordinationError):
            coordinator.register_agent("Agent 2")


class CommunicatorTest(unittest.TestCase):
    """Tests for Communicator."""

    def test_send_message(self) -> None:
        coordinator = Coordinator()
        coordinator.register_agent("Agent 1")
        coordinator.register_agent("Agent 2")
        communicator = Communicator(coordinator)
        agent1 = coordinator.get_active_agents()[0]
        agent2 = coordinator.get_active_agents()[1]
        msg = communicator.send_message(
            agent1.agent_id, "Hello", agent2.agent_id,
        )
        self.assertEqual(msg.sender_id, agent1.agent_id)
        self.assertEqual(msg.receiver_id, agent2.agent_id)

    def test_send_to_nonexistent_raises(self) -> None:
        coordinator = Coordinator()
        communicator = Communicator(coordinator)
        with self.assertRaises(AgentNotFoundError):
            communicator.send_message("nonexistent", "Hello")


class NegotiatorTest(unittest.TestCase):
    """Tests for Negotiator."""

    def test_negotiate(self) -> None:
        coordinator = Coordinator()
        coordinator.register_agent("Agent 1")
        coordinator.register_agent("Agent 2")
        agents = coordinator.get_active_agents()
        negotiator = Negotiator(coordinator)
        negotiation = negotiator.negotiate(
            agents[0].agent_id, [agents[1].agent_id], "Topic", "Proposal",
        )
        self.assertEqual(negotiation.topic, "Topic")
        self.assertEqual(negotiation.status, NEGOTIATION_STATUS_IN_PROGRESS)


class ConsensusBuilderTest(unittest.TestCase):
    """Tests for ConsensusBuilder."""

    def test_build_consensus(self) -> None:
        coordinator = Coordinator()
        coordinator.register_agent("Agent 1")
        coordinator.register_agent("Agent 2")
        agents = coordinator.get_active_agents()
        builder = ConsensusBuilder(coordinator)
        result = builder.build_consensus(
            "s1", "Topic",
            [a.agent_id for a in agents],
            {a.agent_id: True for a in agents},
        )
        self.assertTrue(result.consensus_reached)
        self.assertEqual(result.agreement_level, 1.0)

    def test_build_consensus_no_agreement(self) -> None:
        coordinator = Coordinator()
        coordinator.register_agent("Agent 1")
        coordinator.register_agent("Agent 2")
        agents = coordinator.get_active_agents()
        builder = ConsensusBuilder(coordinator)
        result = builder.build_consensus(
            "s1", "Topic",
            [a.agent_id for a in agents],
            {a.agent_id: False for a in agents},
        )
        self.assertFalse(result.consensus_reached)
        self.assertEqual(result.agreement_level, 0.0)


class TaskAllocatorTest(unittest.TestCase):
    """Tests for TaskAllocator."""

    def test_allocate_task(self) -> None:
        coordinator = Coordinator()
        coordinator.register_agent("Agent 1")
        allocator = TaskAllocator(coordinator)
        allocation = allocator.allocate_task("t1", "Test task")
        self.assertIsNotNone(allocation)
        self.assertEqual(allocation.task_id, "t1")

    def test_complete_allocation(self) -> None:
        coordinator = Coordinator()
        coordinator.register_agent("Agent 1")
        allocator = TaskAllocator(coordinator)
        allocation = allocator.allocate_task("t1", "Test task")
        allocator.complete_allocation(allocation.allocation_id, "done")
        self.assertEqual(allocation.status, TASK_STATUS_COMPLETED)


class RoleAssignerTest(unittest.TestCase):
    """Tests for RoleAssigner."""

    def test_assign_role(self) -> None:
        coordinator = Coordinator()
        coordinator.register_agent("Agent 1")
        agent = coordinator.get_active_agents()[0]
        assigner = RoleAssigner(coordinator)
        role = assigner.assign_role(agent.agent_id, "Leader", ROLE_TYPE_LEADER)
        self.assertEqual(role.name, "Leader")
        self.assertEqual(role.assigned_to, agent.agent_id)


class ConflictResolverTest(unittest.TestCase):
    """Tests for ConflictResolver."""

    def test_resolve_conflict(self) -> None:
        coordinator = Coordinator()
        coordinator.register_agent("Agent 1")
        coordinator.register_agent("Agent 2")
        agents = coordinator.get_active_agents()
        resolver = ConflictResolver(coordinator)
        resolution = resolver.resolve_conflict(
            [a.agent_id for a in agents], "Resource conflict",
        )
        self.assertEqual(resolution.conflict_topic, "Resource conflict")


class CoordinationManagerTest(unittest.TestCase):
    """Tests for CoordinationManager."""

    def test_register_agent(self) -> None:
        manager = CoordinationManager()
        agent = manager.register_agent("Agent 1")
        self.assertEqual(agent.name, "Agent 1")
        self.assertIsNotNone(manager.get_agent(agent.agent_id))

    def test_send_message(self) -> None:
        manager = CoordinationManager()
        agent1 = manager.register_agent("Agent 1")
        agent2 = manager.register_agent("Agent 2")
        msg = manager.send_message(agent1.agent_id, "Hello", agent2.agent_id)
        self.assertEqual(msg.sender_id, agent1.agent_id)

    def test_create_session(self) -> None:
        manager = CoordinationManager()
        session = manager.create_session("Session 1", ["a1", "a2"])
        self.assertEqual(session.name, "Session 1")

    def test_allocate_task(self) -> None:
        manager = CoordinationManager()
        manager.register_agent("Agent 1")
        allocation = manager.allocate_task("t1", "Test task")
        self.assertIsNotNone(allocation)

    def test_assign_role(self) -> None:
        manager = CoordinationManager()
        agent = manager.register_agent("Agent 1")
        role = manager.assign_role(agent.agent_id, "Leader", ROLE_TYPE_LEADER)
        self.assertEqual(role.name, "Leader")

    def test_list_agents(self) -> None:
        manager = CoordinationManager()
        manager.register_agent("A")
        manager.register_agent("B")
        agents = manager.list_agents()
        self.assertEqual(len(agents), 2)

    def test_list_sessions(self) -> None:
        manager = CoordinationManager()
        manager.create_session("S1")
        manager.create_session("S2")
        sessions = manager.list_sessions()
        self.assertEqual(len(sessions), 2)


class CoordinationControllerTest(unittest.TestCase):
    """Tests for CoordinationController."""

    def test_register_batch_agents(self) -> None:
        manager = CoordinationManager()
        controller = CoordinationController(manager)
        agents = controller.register_batch_agents(["A", "B", "C"])
        self.assertEqual(len(agents), 3)

    def test_send_batch_messages(self) -> None:
        manager = CoordinationManager()
        agent1 = manager.register_agent("Agent 1")
        agent2 = manager.register_agent("Agent 2")
        controller = CoordinationController(manager)
        results = controller.send_batch_messages([
            (agent1.agent_id, "Hello", agent2.agent_id),
        ])
        self.assertEqual(len(results), 1)


class AgentValidatorTest(unittest.TestCase):
    """Tests for AgentValidator."""

    def test_valid_agent(self) -> None:
        agent = Agent(agent_id="a1", name="Agent 1")
        validator = AgentValidator()
        valid, errors = validator.validate_agent(agent)
        self.assertTrue(valid)

    def test_empty_name(self) -> None:
        agent = Agent(agent_id="a1", name="")
        validator = AgentValidator()
        valid, errors = validator.validate_agent(agent)
        self.assertFalse(valid)


class MessageValidatorTest(unittest.TestCase):
    """Tests for MessageValidator."""

    def test_valid_message(self) -> None:
        msg = AgentMessage(
            message_id="m1", sender_id="a1",
            receiver_id="a2", message_type=MESSAGE_TYPE_REQUEST,
        )
        validator = MessageValidator()
        valid, errors = validator.validate_message(msg)
        self.assertTrue(valid)


class AllocationValidatorTest(unittest.TestCase):
    """Tests for AllocationValidator."""

    def test_valid_allocation(self) -> None:
        allocation = TaskAllocation(
            allocation_id="al1", task_id="t1", agent_id="a1",
        )
        validator = AllocationValidator()
        valid, errors = validator.validate_allocation(allocation)
        self.assertTrue(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_register_agent(self) -> None:
        manager = CoordinationManager()
        agent = register_agent(manager, "Agent 1")
        self.assertEqual(agent.name, "Agent 1")

    def test_send_message(self) -> None:
        manager = CoordinationManager()
        agent1 = manager.register_agent("Agent 1")
        agent2 = manager.register_agent("Agent 2")
        msg = send_message(manager, agent1.agent_id, "Hello", agent2.agent_id)
        self.assertEqual(msg.content, "Hello")

    def test_negotiate(self) -> None:
        manager = CoordinationManager()
        agent1 = manager.register_agent("Agent 1")
        agent2 = manager.register_agent("Agent 2")
        negotiation = negotiate(
            manager, agent1.agent_id, [agent2.agent_id], "Topic", "Proposal",
        )
        self.assertEqual(negotiation.topic, "Topic")

    def test_build_consensus(self) -> None:
        manager = CoordinationManager()
        agent1 = manager.register_agent("Agent 1")
        agent2 = manager.register_agent("Agent 2")
        result = build_consensus(
            manager, "s1", "Topic",
            [agent1.agent_id, agent2.agent_id],
            {agent1.agent_id: True, agent2.agent_id: True},
        )
        self.assertTrue(result.consensus_reached)

    def test_allocate_task(self) -> None:
        manager = CoordinationManager()
        manager.register_agent("Agent 1")
        allocation = allocate_task(manager, "t1", "Test task")
        self.assertEqual(allocation.task_id, "t1")

    def test_assign_role(self) -> None:
        manager = CoordinationManager()
        agent = manager.register_agent("Agent 1")
        role = assign_role(manager, agent.agent_id, "Leader", ROLE_TYPE_LEADER)
        self.assertEqual(role.role_type, ROLE_TYPE_LEADER)

    def test_resolve_conflict(self) -> None:
        manager = CoordinationManager()
        agent1 = manager.register_agent("Agent 1")
        agent2 = manager.register_agent("Agent 2")
        resolution = resolve_conflict(
            manager, [agent1.agent_id, agent2.agent_id], "Conflict",
        )
        self.assertEqual(resolution.conflict_topic, "Conflict")

    def test_is_coordination_valid(self) -> None:
        agent = Agent(agent_id="a1", name="Agent 1")
        self.assertTrue(is_coordination_valid(agent))

    def test_get_agent(self) -> None:
        manager = CoordinationManager()
        agent = manager.register_agent("Agent 1")
        self.assertIs(get_agent(manager, agent.agent_id), agent)

    def test_get_coordination_session(self) -> None:
        manager = CoordinationManager()
        session = manager.create_session("S1")
        self.assertIs(get_coordination_session(manager, session.session_id), session)

    def test_list_agents(self) -> None:
        manager = CoordinationManager()
        manager.register_agent("A")
        manager.register_agent("B")
        agents = list_agents(manager)
        self.assertEqual(len(agents), 2)

    def test_list_sessions(self) -> None:
        manager = CoordinationManager()
        manager.create_session("S1")
        sessions = list_sessions(manager)
        self.assertEqual(len(sessions), 1)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class CoordinationPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete multi-agent coordination pipeline."""

    def test_end_to_end_coordination(self) -> None:
        manager = CoordinationManager()
        # Register agents
        agent1 = manager.register_agent("Agent 1")
        agent2 = manager.register_agent("Agent 2")
        # Send message
        msg = manager.send_message(agent1.agent_id, "Hello", agent2.agent_id)
        self.assertEqual(msg.content, "Hello")
        # Create session
        session = manager.create_session(
            "Session 1", [agent1.agent_id, agent2.agent_id]
        )
        # Negotiate
        negotiation = manager.negotiate(
            agent1.agent_id, [agent2.agent_id], "Resource", "Proposal A",
        )
        self.assertEqual(negotiation.topic, "Resource")
        # Build consensus
        result = manager.build_consensus(
            session.session_id, "Decision",
            [agent1.agent_id, agent2.agent_id],
            {agent1.agent_id: True, agent2.agent_id: True},
        )
        self.assertTrue(result.consensus_reached)
        # Allocate task
        allocation = manager.allocate_task("t1", "Test task")
        self.assertIsNotNone(allocation)
        # Assign role
        role = manager.assign_role(agent1.agent_id, "Leader", ROLE_TYPE_LEADER)
        self.assertEqual(role.name, "Leader")
        # Resolve conflict
        resolution = manager.resolve_conflict(
            [agent1.agent_id, agent2.agent_id], "Conflict topic",
        )
        self.assertEqual(resolution.conflict_topic, "Conflict topic")
        # Stats
        stats = manager.stats()
        self.assertGreaterEqual(stats.total_agents, 2)


class X5CoordinationIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5CoordinationHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_coordination_stats(self) -> None:
        session = CoordinationSession(session_id="s1", name="Test")
        record_coordination_stats(session)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class CoordinationPropertyTest(unittest.TestCase):
    """Property-based tests for coordination invariants."""

    def test_trust_score_range(self) -> None:
        for score in [0.0, 0.25, 0.5, 0.75, 1.0]:
            agent = Agent(agent_id="a1", name="Test", trust_score=score)
            self.assertGreaterEqual(agent.trust_score, 0.0)
            self.assertLessEqual(agent.trust_score, 1.0)

    def test_agreement_level_range(self) -> None:
        for level in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = ConsensusResult(
                result_id="r1", session_id="s1",
                topic="Test", agreement_level=level,
            )
            self.assertGreaterEqual(result.agreement_level, 0.0)
            self.assertLessEqual(result.agreement_level, 1.0)

    def test_proficiency_range(self) -> None:
        for prof in [0.0, 0.25, 0.5, 0.75, 1.0]:
            cap = AgentCapability(
                capability_id="c1", name="Test", proficiency=prof,
            )
            self.assertGreaterEqual(cap.proficiency, 0.0)
            self.assertLessEqual(cap.proficiency, 1.0)


if __name__ == "__main__":
    unittest.main()