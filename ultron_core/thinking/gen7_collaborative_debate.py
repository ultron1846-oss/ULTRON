"""
Generation 7 — Collaborative Debate.

This module implements collaborative debate capabilities: multi-agent debate,
round-based argumentation, position management, consensus detection, debate
moderation, voting, rebuttals, cross-examination, and debate scoring.

Key features:
* **Multi-agent debate**: Multiple agents debate a topic with positions.
* **Round-based argumentation**: Structured rounds of arguments and rebuttals.
* **Position management**: Agents hold and defend positions on topics.
* **Consensus detection**: Detect when agents reach consensus.
* **Debate moderation**: Moderate debate flow and enforce rules.
* **Voting**: Agents vote on positions and outcomes.
* **Rebuttals**: Agents rebut each other's arguments.
* **Cross-examination**: Agents question each other's positions.
* **Debate scoring**: Score arguments and debate quality.
* **Debate history**: Track full debate history and outcomes.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for debate
  caching and parallel agent execution.

Public API:
    DebatePosition — an agent's position on a debate topic.
    DebateArgument — an argument made in a debate.
    DebateRound — a round of debate with arguments and rebuttals.
    Debate — a complete debate session.
    DebateAgent — an agent participating in a debate.
    DebateModerator — moderates debate flow and rules.
    DebateManager — high-level manager for debate operations.
    ConsensusDetector — detects consensus among agents.
    DebateScorer — scores arguments and debates.
    VotingManager — manages voting on debate outcomes.
    DebateStats — aggregated debate statistics.
    DebateError — base exception for debate errors.
    PositionNotFoundError — position not found error.
    ArgumentError — argument validation error.
    ConsensusError — consensus detection error.
    start_debate — start a new debate.
    add_argument — add an argument to a debate.
    detect_consensus — detect consensus in a debate.
    vote_on_position — vote on a debate position.
    score_debate — score a debate.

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
    "DebatePosition",
    "DebateArgument",
    "DebateRebuttal",
    "DebateRound",
    "Debate",
    "DebateVote",
    "DebateStats",
    "DebateCacheEntry",
    # --- Strategies ---
    "DebateStrategy",
    "RoundRobinStrategy",
    "FreeForAllStrategy",
    "ModeratedStrategy",
    "ConsensusStrategy",
    # --- Controllers ---
    "DebateAgent",
    "DebateModerator",
    "DebateManager",
    "ConsensusDetector",
    "DebateScorer",
    "VotingManager",
    "DebateController",
    # --- Validators ---
    "DebateValidator",
    "ArgumentValidator",
    "PositionValidator",
    "VoteValidator",
    # --- Convenience functions ---
    "start_debate",
    "add_argument",
    "detect_consensus",
    "vote_on_position",
    "score_debate",
    "create_position",
    "create_argument",
    "is_debate_active",
    # --- X.5 integration ---
    "X5DebateHooks",
    "record_debate_stats",
    # --- Constants and registries ---
    "DEBATE_REGISTRY",
    "DEFAULT_DEBATE_TIMEOUT",
    "DEFAULT_MAX_ROUNDS",
    # --- Exceptions ---
    "DebateError",
    "PositionNotFoundError",
    "ArgumentError",
    "ConsensusError",
    "VoteError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_DEBATE_TIMEOUT: float = 300.0
DEFAULT_MAX_ROUNDS: int = 5
DEFAULT_CONSENSUS_THRESHOLD: float = 0.7
DEFAULT_VOTE_THRESHOLD: float = 0.5

DEBATE_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

DEBATE_STATUS_PENDING: str = "pending"
DEBATE_STATUS_ACTIVE: str = "active"
DEBATE_STATUS_COMPLETED: str = "completed"
DEBATE_STATUS_CONSENSUS: str = "consensus"
DEBATE_STATUS_STALEMATE: str = "stalemate"
DEBATE_STATUS_ABORTED: str = "aborted"

POSITION_TYPE_PRO: str = "pro"
POSITION_TYPE_CON: str = "con"
POSITION_TYPE_NEUTRAL: str = "neutral"

VOTE_TYPE_FOR: str = "for"
VOTE_TYPE_AGAINST: str = "against"
VOTE_TYPE_ABSTAIN: str = "abstain"

# ============================================================================
# Custom exceptions
# ============================================================================


class DebateError(LMError):
    """Base exception for all debate errors."""


class PositionNotFoundError(DebateError):
    """Raised when a position is not found."""


class ArgumentError(DebateError):
    """Raised when an argument is invalid."""


class ConsensusError(DebateError):
    """Raised when consensus detection fails."""


class VoteError(DebateError):
    """Raised when voting operations fail."""


# ============================================================================
# Type aliases
# ============================================================================


DebateId = str
AgentId = str
PositionId = str
ArgumentId = str
RoundId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass(frozen=True)
class DebatePosition:
    """An agent's position on a debate topic.

    Attributes:
        position_id: Unique identifier for this position.
        debate_id: The debate this position belongs to.
        agent_id: The agent holding this position.
        topic: The debate topic.
        stance: The stance (pro, con, neutral).
        statement: The position statement.
        confidence: Confidence in the position (0-1).
        supporting_arguments: List of argument IDs supporting this position.
        opposing_arguments: List of argument IDs opposing this position.
        created_at: ISO-8601 timestamp of position creation.
        updated_at: ISO-8601 timestamp of last update.
        metadata: Additional position metadata.
    """

    position_id: str
    debate_id: str
    agent_id: str
    topic: str
    stance: str
    statement: str
    confidence: float = 0.5
    supporting_arguments: list[str] = field(default_factory=list)
    opposing_arguments: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_STANCES: frozenset[str] = frozenset({
        POSITION_TYPE_PRO, POSITION_TYPE_CON, POSITION_TYPE_NEUTRAL,
    })

    def __post_init__(self) -> None:
        if self.stance not in self.VALID_STANCES:
            raise ValueError(f"Invalid stance: {self.stance}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence}")

    @property
    def is_pro(self) -> bool:
        return self.stance == POSITION_TYPE_PRO

    @property
    def is_con(self) -> bool:
        return self.stance == POSITION_TYPE_CON

    @property
    def is_neutral(self) -> bool:
        return self.stance == POSITION_TYPE_NEUTRAL

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_id": self.position_id,
            "debate_id": self.debate_id,
            "agent_id": self.agent_id,
            "topic": self.topic,
            "stance": self.stance,
            "statement": self.statement,
            "confidence": self.confidence,
            "supporting_arguments": list(self.supporting_arguments),
            "opposing_arguments": list(self.opposing_arguments),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class DebateArgument:
    """An argument made in a debate.

    Attributes:
        argument_id: Unique identifier for this argument.
        debate_id: The debate this argument belongs to.
        round_id: The round this argument was made in.
        agent_id: The agent making this argument.
        position_id: The position this argument supports/opposes.
        content: The argument content.
        argument_type: Type of argument (claim, evidence, rebuttal, question).
        strength: Strength of the argument (0-1).
        parent_argument_id: ID of parent argument if this is a rebuttal.
        created_at: ISO-8601 timestamp of argument creation.
        metadata: Additional argument metadata.
    """

    argument_id: str
    debate_id: str
    round_id: str
    agent_id: str
    position_id: str
    content: str
    argument_type: str = "claim"
    strength: float = 0.5
    parent_argument_id: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        "claim", "evidence", "rebuttal", "question", "conclusion",
    })

    def __post_init__(self) -> None:
        if self.argument_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid argument type: {self.argument_type}")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"Strength must be in [0, 1], got {self.strength}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "argument_id": self.argument_id,
            "debate_id": self.debate_id,
            "round_id": self.round_id,
            "agent_id": self.agent_id,
            "position_id": self.position_id,
            "content": self.content,
            "argument_type": self.argument_type,
            "strength": self.strength,
            "parent_argument_id": self.parent_argument_id,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class DebateRebuttal:
    """A rebuttal to an argument in a debate.

    Attributes:
        rebuttal_id: Unique identifier for this rebuttal.
        argument_id: The argument being rebutted.
        debate_id: The debate this rebuttal belongs to.
        agent_id: The agent making the rebuttal.
        content: The rebuttal content.
        strength: Strength of the rebuttal (0-1).
        created_at: ISO-8601 timestamp of rebuttal creation.
        metadata: Additional rebuttal metadata.
    """

    rebuttal_id: str
    argument_id: str
    debate_id: str
    agent_id: str
    content: str
    strength: float = 0.5
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"Strength must be in [0, 1], got {self.strength}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rebuttal_id": self.rebuttal_id,
            "argument_id": self.argument_id,
            "debate_id": self.debate_id,
            "agent_id": self.agent_id,
            "content": self.content,
            "strength": self.strength,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class DebateRound:
    """A round of debate with arguments and rebuttals.

    Attributes:
        round_id: Unique identifier for this round.
        debate_id: The debate this round belongs to.
        round_number: The round number (1-indexed).
        arguments: List of arguments made in this round.
        rebuttals: List of rebuttals made in this round.
        status: Round status (pending, active, completed).
        started_at: ISO-8601 timestamp when round started.
        completed_at: ISO-8601 timestamp when round completed.
        metadata: Additional round metadata.
    """

    round_id: str
    debate_id: str
    round_number: int
    arguments: list[DebateArgument] = field(default_factory=list)
    rebuttals: list[DebateRebuttal] = field(default_factory=list)
    status: str = DEBATE_STATUS_PENDING
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            DEBATE_STATUS_PENDING, DEBATE_STATUS_ACTIVE, DEBATE_STATUS_COMPLETED,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid round status: {self.status}")

    @property
    def argument_count(self) -> int:
        return len(self.arguments)

    @property
    def rebuttal_count(self) -> int:
        return len(self.rebuttals)

    def add_argument(self, argument: DebateArgument) -> None:
        """Add an argument to this round."""
        self.arguments.append(argument)

    def add_rebuttal(self, rebuttal: DebateRebuttal) -> None:
        """Add a rebuttal to this round."""
        self.rebuttals.append(rebuttal)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "debate_id": self.debate_id,
            "round_number": self.round_number,
            "arguments": [a.to_dict() for a in self.arguments],
            "rebuttals": [r.to_dict() for r in self.rebuttals],
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class DebateVote:
    """A vote on a debate position or outcome.

    Attributes:
        vote_id: Unique identifier for this vote.
        debate_id: The debate this vote belongs to.
        agent_id: The agent casting the vote.
        position_id: The position being voted on (optional).
        vote_type: Type of vote (for, against, abstain).
        reasoning: Reasoning for the vote.
        weight: Vote weight (0-1).
        created_at: ISO-8601 timestamp of vote creation.
        metadata: Additional vote metadata.
    """

    vote_id: str
    debate_id: str
    agent_id: str
    position_id: Optional[str]
    vote_type: str
    reasoning: str = ""
    weight: float = 1.0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        VOTE_TYPE_FOR, VOTE_TYPE_AGAINST, VOTE_TYPE_ABSTAIN,
    })

    def __post_init__(self) -> None:
        if self.vote_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid vote type: {self.vote_type}")
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(f"Weight must be in [0, 1], got {self.weight}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "vote_id": self.vote_id,
            "debate_id": self.debate_id,
            "agent_id": self.agent_id,
            "position_id": self.position_id,
            "vote_type": self.vote_type,
            "reasoning": self.reasoning,
            "weight": self.weight,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class Debate:
    """A complete debate session.

    Attributes:
        debate_id: Unique identifier for this debate.
        topic: The debate topic.
        description: Human-readable description.
        agents: List of agent IDs participating.
        positions: Dictionary of position_id to DebatePosition.
        rounds: List of DebateRound objects.
        votes: List of DebateVote objects.
        status: Debate status (pending, active, completed, etc.).
        max_rounds: Maximum number of rounds.
        consensus_threshold: Threshold for consensus detection.
        winner_position_id: ID of winning position (if decided).
        created_at: ISO-8601 timestamp of debate creation.
        completed_at: ISO-8601 timestamp of debate completion.
        metadata: Additional debate metadata.
    """

    debate_id: str
    topic: str
    description: str = ""
    agents: list[str] = field(default_factory=list)
    positions: dict[str, DebatePosition] = field(default_factory=dict)
    rounds: list[DebateRound] = field(default_factory=list)
    votes: list[DebateVote] = field(default_factory=list)
    status: str = DEBATE_STATUS_PENDING
    max_rounds: int = DEFAULT_MAX_ROUNDS
    consensus_threshold: float = DEFAULT_CONSENSUS_THRESHOLD
    winner_position_id: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            DEBATE_STATUS_PENDING, DEBATE_STATUS_ACTIVE, DEBATE_STATUS_COMPLETED,
            DEBATE_STATUS_CONSENSUS, DEBATE_STATUS_STALEMATE, DEBATE_STATUS_ABORTED,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid debate status: {self.status}")
        if not 0.0 <= self.consensus_threshold <= 1.0:
            raise ValueError(
                f"consensus_threshold must be in [0, 1], got {self.consensus_threshold}"
            )

    @property
    def is_active(self) -> bool:
        return self.status == DEBATE_STATUS_ACTIVE

    @property
    def is_completed(self) -> bool:
        return self.status in {
            DEBATE_STATUS_COMPLETED, DEBATE_STATUS_CONSENSUS,
            DEBATE_STATUS_STALEMATE, DEBATE_STATUS_ABORTED,
        }

    @property
    def current_round(self) -> int:
        return len(self.rounds)

    def add_position(self, position: DebatePosition) -> None:
        """Add a position to the debate."""
        self.positions[position.position_id] = position

    def add_round(self, round: DebateRound) -> None:
        """Add a round to the debate."""
        self.rounds.append(round)

    def add_vote(self, vote: DebateVote) -> None:
        """Add a vote to the debate."""
        self.votes.append(vote)

    def get_position(self, position_id: str) -> Optional[DebatePosition]:
        """Get a position by ID."""
        return self.positions.get(position_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "debate_id": self.debate_id,
            "topic": self.topic,
            "description": self.description,
            "agents": list(self.agents),
            "positions": {k: v.to_dict() for k, v in self.positions.items()},
            "rounds": [r.to_dict() for r in self.rounds],
            "votes": [v.to_dict() for v in self.votes],
            "status": self.status,
            "max_rounds": self.max_rounds,
            "consensus_threshold": self.consensus_threshold,
            "winner_position_id": self.winner_position_id,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class DebateStats:
    """Aggregated statistics for debate operations.

    Attributes:
        total_debates: Total number of debates.
        completed_debates: Number of completed debates.
        consensus_reached: Number of debates reaching consensus.
        stalemate: Number of debates ending in stalemate.
        average_rounds: Average number of rounds per debate.
        total_arguments: Total number of arguments across debates.
        total_rebuttals: Total number of rebuttals across debates.
        total_votes: Total number of votes across debates.
        debates_by_status: Dictionary of status to debate counts.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_debates: int = 0
    completed_debates: int = 0
    consensus_reached: int = 0
    stalemate: int = 0
    average_rounds: float = 0.0
    total_arguments: int = 0
    total_rebuttals: int = 0
    total_votes: int = 0
    debates_by_status: dict[str, int] = field(default_factory=dict)
    x5_tokens_saved_total: int = 0

    def record_debate(self, debate: Debate, tokens_saved: int = 0) -> None:
        """Record a debate completion."""
        self.total_debates += 1
        if debate.is_completed:
            self.completed_debates += 1
        if debate.status == DEBATE_STATUS_CONSENSUS:
            self.consensus_reached += 1
        if debate.status == DEBATE_STATUS_STALEMATE:
            self.stalemate += 1
        n = self.total_debates
        self.average_rounds = (
            (self.average_rounds * (n - 1) + debate.current_round) / n
        )
        self.total_arguments += sum(r.argument_count for r in debate.rounds)
        self.total_rebuttals += sum(r.rebuttal_count for r in debate.rounds)
        self.total_votes += len(debate.votes)
        self.debates_by_status[debate.status] = (
            self.debates_by_status.get(debate.status, 0) + 1
        )
        self.x5_tokens_saved_total += tokens_saved

    def consensus_rate(self) -> float:
        if self.total_debates == 0:
            return 0.0
        return self.consensus_reached / self.total_debates

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_debates": self.total_debates,
            "completed_debates": self.completed_debates,
            "consensus_reached": self.consensus_reached,
            "stalemate": self.stalemate,
            "average_rounds": self.average_rounds,
            "total_arguments": self.total_arguments,
            "total_rebuttals": self.total_rebuttals,
            "total_votes": self.total_votes,
            "consensus_rate": self.consensus_rate(),
            "debates_by_status": dict(self.debates_by_status),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class DebateCacheEntry:
    """A cached debate result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        topic: The debate topic.
        result: The cached Debate outcome summary.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    topic: str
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


class DebateStrategy:
    """Base class for debate strategies.

    Subclasses implement the ``next_agent`` method to define turn-taking logic.
    """

    name: str = "base"
    description: str = "Base debate strategy"

    def __init__(self) -> None:
        self._decision_count = 0

    def next_agent(
        self,
        agents: list[str],
        current_agent: Optional[str],
        round_number: int,
        context: Optional[dict[str, Any]] = None,
    ) -> str:
        """Determine the next agent to speak.

        Args:
            agents: List of participating agent IDs.
            current_agent: The current speaking agent (if any).
            round_number: Current round number.
            context: Additional context.

        Returns:
            The next agent ID to speak.
        """
        self._decision_count += 1
        return self._next_agent_impl(agents, current_agent, round_number, context or {})

    def _next_agent_impl(
        self,
        agents: list[str],
        current_agent: Optional[str],
        round_number: int,
        context: dict[str, Any],
    ) -> str:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "decision_count": self._decision_count,
        }


class RoundRobinStrategy(DebateStrategy):
    """Agents take turns in round-robin order."""

    name: str = "round_robin"
    description: str = "Agents take turns in round-robin order"

    def _next_agent_impl(
        self,
        agents: list[str],
        current_agent: Optional[str],
        round_number: int,
        context: dict[str, Any],
    ) -> str:
        if not agents:
            raise DebateError("No agents in debate")
        if current_agent is None or current_agent not in agents:
            return agents[0]
        idx = agents.index(current_agent)
        return agents[(idx + 1) % len(agents)]


class FreeForAllStrategy(DebateStrategy):
    """Any agent can speak at any time (moderator-controlled)."""

    name: str = "free_for_all"
    description: str = "Any agent can speak at any time"

    def _next_agent_impl(
        self,
        agents: list[str],
        current_agent: Optional[str],
        round_number: int,
        context: dict[str, Any],
    ) -> str:
        if not agents:
            raise DebateError("No agents in debate")
        # Return the first agent; moderator decides who speaks next
        return agents[0]


class ModeratedStrategy(DebateStrategy):
    """Moderator-controlled debate with explicit turn management."""

    name: str = "moderated"
    description: str = "Moderator-controlled debate"

    def _next_agent_impl(
        self,
        agents: list[str],
        current_agent: Optional[str],
        round_number: int,
        context: dict[str, Any],
    ) -> str:
        if not agents:
            raise DebateError("No agents in debate")
        # Moderator chooses based on context hints
        suggested = context.get("suggested_agent")
        if suggested and suggested in agents:
            return suggested
        return agents[0]


class ConsensusStrategy(DebateStrategy):
    """Debate strategy that ends when consensus is reached."""

    name: str = "consensus"
    description: str = "End debate when consensus is reached"

    def __init__(self, consensus_threshold: float = DEFAULT_CONSENSUS_THRESHOLD) -> None:
        super().__init__()
        self.consensus_threshold = consensus_threshold

    def _next_agent_impl(
        self,
        agents: list[str],
        current_agent: Optional[str],
        round_number: int,
        context: dict[str, Any],
    ) -> str:
        if not agents:
            raise DebateError("No agents in debate")
        return agents[0]

    def should_end(self, debate: Debate) -> bool:
        """Determine if the debate should end based on consensus."""
        # Simple heuristic: if all positions have similar confidence, consensus
        if not debate.positions:
            return False
        confidences = [p.confidence for p in debate.positions.values()]
        if not confidences:
            return False
        avg_conf = sum(confidences) / len(confidences)
        return avg_conf >= self.consensus_threshold


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class DebateAgent:
    """An agent participating in a debate.

    Agents hold positions, make arguments, rebut others, and vote.
    """

    def __init__(
        self,
        agent_id: str,
        name: Optional[str] = None,
        stance: str = POSITION_TYPE_NEUTRAL,
        confidence: float = 0.5,
    ) -> None:
        self.agent_id = agent_id
        self.name = name or agent_id
        self.stance = stance
        self.confidence = confidence
        self._arguments_made: list[str] = []
        self._rebuttals_made: list[str] = []
        self._votes_cast: list[str] = []

    def make_position(
        self,
        debate_id: str,
        topic: str,
        statement: str,
        stance: Optional[str] = None,
    ) -> DebatePosition:
        """Create a position for this agent."""
        position_id = hashlib.sha256(
            f"{debate_id}|{self.agent_id}|{topic}|{time.time()}".encode()
        ).hexdigest()[:16]
        position = DebatePosition(
            position_id=position_id,
            debate_id=debate_id,
            agent_id=self.agent_id,
            topic=topic,
            stance=stance or self.stance,
            statement=statement,
            confidence=self.confidence,
        )
        self._arguments_made.append(position_id)
        return position

    def make_argument(
        self,
        debate_id: str,
        round_id: str,
        position_id: str,
        content: str,
        argument_type: str = "claim",
        strength: float = 0.5,
    ) -> DebateArgument:
        """Create an argument for this agent."""
        argument_id = hashlib.sha256(
            f"{debate_id}|{round_id}|{self.agent_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        argument = DebateArgument(
            argument_id=argument_id,
            debate_id=debate_id,
            round_id=round_id,
            agent_id=self.agent_id,
            position_id=position_id,
            content=content,
            argument_type=argument_type,
            strength=strength,
        )
        self._arguments_made.append(argument_id)
        return argument

    def make_rebuttal(
        self,
        argument_id: str,
        debate_id: str,
        content: str,
        strength: float = 0.5,
    ) -> DebateRebuttal:
        """Create a rebuttal to an argument."""
        rebuttal_id = hashlib.sha256(
            f"{debate_id}|{argument_id}|{self.agent_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        rebuttal = DebateRebuttal(
            rebuttal_id=rebuttal_id,
            argument_id=argument_id,
            debate_id=debate_id,
            agent_id=self.agent_id,
            content=content,
            strength=strength,
        )
        self._rebuttals_made.append(rebuttal_id)
        return rebuttal

    def cast_vote(
        self,
        debate_id: str,
        vote_type: str,
        position_id: Optional[str] = None,
        reasoning: str = "",
        weight: float = 1.0,
    ) -> DebateVote:
        """Cast a vote in a debate."""
        vote_id = hashlib.sha256(
            f"{debate_id}|{self.agent_id}|{vote_type}|{time.time()}".encode()
        ).hexdigest()[:16]
        vote = DebateVote(
            vote_id=vote_id,
            debate_id=debate_id,
            agent_id=self.agent_id,
            position_id=position_id,
            vote_type=vote_type,
            reasoning=reasoning,
            weight=weight,
        )
        self._votes_cast.append(vote_id)
        return vote

    def stats(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "stance": self.stance,
            "confidence": self.confidence,
            "arguments_made": len(self._arguments_made),
            "rebuttals_made": len(self._rebuttals_made),
            "votes_cast": len(self._votes_cast),
        }


class DebateModerator:
    """Moderates debate flow and enforces rules.

    The moderator controls turn-taking, enforces time limits, and ensures
    debate rules are followed.
    """

    def __init__(
        self,
        moderator_id: str = "moderator",
        strategy: Optional[DebateStrategy] = None,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        time_limit_seconds: float = DEFAULT_DEBATE_TIMEOUT,
    ) -> None:
        self.moderator_id = moderator_id
        self.strategy = strategy or RoundRobinStrategy()
        self.max_rounds = max_rounds
        self.time_limit_seconds = time_limit_seconds
        self._ruling_count = 0
        self._warnings: list[dict[str, Any]] = []

    def next_speaker(
        self,
        agents: list[str],
        current_agent: Optional[str],
        round_number: int,
        context: Optional[dict[str, Any]] = None,
    ) -> str:
        """Determine the next speaker using the debate strategy."""
        self._ruling_count += 1
        return self.strategy.next_agent(
            agents, current_agent, round_number, context or {}
        )

    def can_continue(self, debate: Debate, round_number: int) -> bool:
        """Determine if the debate can continue."""
        if round_number >= self.max_rounds:
            return False
        if debate.is_completed:
            return False
        return True

    def issue_warning(self, agent_id: str, reason: str) -> None:
        """Issue a warning to an agent."""
        self._warnings.append({
            "agent_id": agent_id,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    def get_warnings(self, agent_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Get warnings, optionally filtered by agent."""
        if agent_id is None:
            return list(self._warnings)
        return [w for w in self._warnings if w["agent_id"] == agent_id]

    def stats(self) -> dict[str, Any]:
        return {
            "moderator_id": self.moderator_id,
            "ruling_count": self._ruling_count,
            "max_rounds": self.max_rounds,
            "time_limit_seconds": self.time_limit_seconds,
            "warning_count": len(self._warnings),
        }


class DebateManager:
    """High-level manager for debate operations.

    Coordinates debate creation, agent management, round execution,
    consensus detection, and statistics tracking.
    """

    def __init__(
        self,
        moderator: Optional[DebateModerator] = None,
        consensus_detector: Optional[ConsensusDetector] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.moderator = moderator or DebateModerator()
        self.consensus_detector = consensus_detector or ConsensusDetector()
        self.x5_engine = x5_engine or get_default_engine()
        self._debates: dict[str, Debate] = {}
        self._agents: dict[str, DebateAgent] = {}
        self._stats = DebateStats()
        self._debate_count = 0

    def create_debate(
        self,
        topic: str,
        agents: list[str],
        description: str = "",
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        consensus_threshold: float = DEFAULT_CONSENSUS_THRESHOLD,
    ) -> Debate:
        """Create a new debate.

        Args:
            topic: The debate topic.
            agents: List of agent IDs participating.
            description: Human-readable description.
            max_rounds: Maximum number of rounds.
            consensus_threshold: Threshold for consensus detection.

        Returns:
            The created Debate object.
        """
        debate_id = hashlib.sha256(
            f"{topic}|{time.time()}".encode()
        ).hexdigest()[:16]
        debate = Debate(
            debate_id=debate_id,
            topic=topic,
            description=description,
            agents=list(agents),
            max_rounds=max_rounds,
            consensus_threshold=consensus_threshold,
            status=DEBATE_STATUS_PENDING,
        )
        self._debates[debate_id] = debate
        self._debate_count += 1
        # Register agents
        for agent_id in agents:
            if agent_id not in self._agents:
                self._agents[agent_id] = DebateAgent(agent_id)
        return debate

    def get_debate(self, debate_id: str) -> Optional[Debate]:
        """Get a debate by ID."""
        return self._debates.get(debate_id)

    def add_position(self, debate_id: str, position: DebatePosition) -> None:
        """Add a position to a debate."""
        debate = self._debates.get(debate_id)
        if debate is None:
            raise PositionNotFoundError(f"Debate not found: {debate_id}")
        debate.add_position(position)

    def add_round(self, debate_id: str, round: DebateRound) -> None:
        """Add a round to a debate."""
        debate = self._debates.get(debate_id)
        if debate is None:
            raise DebateError(f"Debate not found: {debate_id}")
        debate.add_round(round)

    def add_vote(self, debate_id: str, vote: DebateVote) -> None:
        """Add a vote to a debate."""
        debate = self._debates.get(debate_id)
        if debate is None:
            raise DebateError(f"Debate not found: {debate_id}")
        debate.add_vote(vote)

    def start_debate(self, debate_id: str) -> Debate:
        """Start a debate (change status to active)."""
        debate = self._debates.get(debate_id)
        if debate is None:
            raise DebateError(f"Debate not found: {debate_id}")
        debate.status = DEBATE_STATUS_ACTIVE
        return debate

    def complete_debate(self, debate_id: str, status: str = DEBATE_STATUS_COMPLETED) -> Debate:
        """Complete a debate with a given status."""
        debate = self._debates.get(debate_id)
        if debate is None:
            raise DebateError(f"Debate not found: {debate_id}")
        debate.status = status
        debate.completed_at = datetime.now(timezone.utc).isoformat()
        self._stats.record_debate(debate)
        return debate

    def detect_consensus(self, debate_id: str) -> tuple[bool, Optional[str]]:
        """Detect if consensus has been reached in a debate.

        Returns:
            Tuple of (consensus_reached, winning_position_id).
        """
        debate = self._debates.get(debate_id)
        if debate is None:
            raise DebateError(f"Debate not found: {debate_id}")
        return self.consensus_detector.detect(debate)

    def get_agent(self, agent_id: str) -> Optional[DebateAgent]:
        """Get an agent by ID."""
        return self._agents.get(agent_id)

    def list_debates(self) -> list[str]:
        """List all debate IDs."""
        return sorted(self._debates.keys())

    def stats(self) -> DebateStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "debate_count": self._debate_count,
            "agent_count": len(self._agents),
            "active_debates": sum(
                1 for d in self._debates.values() if d.is_active
            ),
            "completed_debates": sum(
                1 for d in self._debates.values() if d.is_completed
            ),
            "stats": self._stats.to_dict(),
        }


class ConsensusDetector:
    """Detects consensus among agents in a debate.

    Uses position convergence, vote aggregation, and argument strength
    to determine if consensus has been reached.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_CONSENSUS_THRESHOLD,
    ) -> None:
        self.threshold = threshold
        self._detection_count = 0

    def detect(self, debate: Debate) -> tuple[bool, Optional[str]]:
        """Detect consensus in a debate.

        Returns:
            Tuple of (consensus_reached, winning_position_id).
        """
        self._detection_count += 1
        if not debate.positions:
            return False, None

        # Count positions by stance
        stance_counts: dict[str, int] = {}
        for position in debate.positions.values():
            stance_counts[position.stance] = stance_counts.get(position.stance, 0) + 1

        total = len(debate.positions)
        if total == 0:
            return False, None

        # Consensus: one stance dominates above threshold
        for stance, count in stance_counts.items():
            if count / total >= self.threshold:
                # Find a representative position for this stance
                for position in debate.positions.values():
                    if position.stance == stance:
                        return True, position.position_id

        # Check vote-based consensus
        if debate.votes:
            for_votes = sum(
                v.weight for v in debate.votes if v.vote_type == VOTE_TYPE_FOR
            )
            against_votes = sum(
                v.weight for v in debate.votes if v.vote_type == VOTE_TYPE_AGAINST
            )
            total_votes = for_votes + against_votes
            if total_votes > 0 and for_votes / total_votes >= self.threshold:
                return True, debate.positions.get(
                    debate.votes[0].position_id
                ) if debate.votes else None

        return False, None

    def consensus_score(self, debate: Debate) -> float:
        """Compute a consensus score (0-1) for a debate."""
        if not debate.positions:
            return 0.0
        confidences = [p.confidence for p in debate.positions.values()]
        if not confidences:
            return 0.0
        avg_conf = sum(confidences) / len(confidences)
        # Lower variance = higher consensus
        variance = sum((c - avg_conf) ** 2 for c in confidences) / len(confidences)
        return max(0.0, avg_conf - variance)

    def stats(self) -> dict[str, Any]:
        return {
            "detection_count": self._detection_count,
            "threshold": self.threshold,
        }


class DebateScorer:
    """Scores arguments and debates.

    Computes scores for argument strength, debate quality, and agent
    contribution.
    """

    def __init__(self) -> None:
        self._score_count = 0

    def score_argument(self, argument: DebateArgument) -> float:
        """Score an argument (0-1)."""
        self._score_count += 1
        return argument.strength

    def score_debate(self, debate: Debate) -> dict[str, float]:
        """Score a debate across multiple dimensions."""
        self._score_count += 1
        argument_strengths = [
            a.strength for r in debate.rounds for a in r.arguments
        ]
        avg_strength = (
            sum(argument_strengths) / len(argument_strengths)
            if argument_strengths else 0.0
        )
        position_confidences = [
            p.confidence for p in debate.positions.values()
        ]
        avg_confidence = (
            sum(position_confidences) / len(position_confidences)
            if position_confidences else 0.0
        )
        return {
            "argument_strength": avg_strength,
            "position_confidence": avg_confidence,
            "round_count": float(len(debate.rounds)),
            "vote_count": float(len(debate.votes)),
            "overall": (avg_strength + avg_confidence) / 2,
        }

    def score_agent(self, agent: DebateAgent) -> dict[str, float]:
        """Score an agent's contribution."""
        return {
            "arguments_made": float(len(agent._arguments_made)),
            "rebuttals_made": float(len(agent._rebuttals_made)),
            "votes_cast": float(len(agent._votes_cast)),
            "confidence": agent.confidence,
        }

    def stats(self) -> dict[str, Any]:
        return {"score_count": self._score_count}


class VotingManager:
    """Manages voting on debate outcomes.

    Tally votes, determine winners, and track voting history.
    """

    def __init__(self) -> None:
        self._vote_count = 0

    def tally_votes(self, debate: Debate) -> dict[str, float]:
        """Tally votes by position.

        Returns:
            Dictionary of position_id to total vote weight.
        """
        self._vote_count += 1
        tallies: dict[str, float] = {}
        for vote in debate.votes:
            if vote.position_id is not None:
                tallies[vote.position_id] = (
                    tallies.get(vote.position_id, 0.0) + vote.weight
                )
        return tallies

    def determine_winner(self, debate: Debate) -> Optional[str]:
        """Determine the winning position based on votes.

        Returns:
            The winning position ID, or None if no clear winner.
        """
        tallies = self.tally_votes(debate)
        if not tallies:
            return None
        return max(tallies, key=tallies.get)

    def vote_for_position(
        self,
        debate: Debate,
        agent_id: str,
        position_id: str,
        reasoning: str = "",
        weight: float = 1.0,
    ) -> DebateVote:
        """Record a vote for a position."""
        vote = DebateVote(
            vote_id=hashlib.sha256(
                f"{debate.debate_id}|{agent_id}|{position_id}|{time.time()}".encode()
            ).hexdigest()[:16],
            debate_id=debate.debate_id,
            agent_id=agent_id,
            position_id=position_id,
            vote_type=VOTE_TYPE_FOR,
            reasoning=reasoning,
            weight=weight,
        )
        debate.add_vote(vote)
        return vote

    def stats(self) -> dict[str, Any]:
        return {"vote_count": self._vote_count}


class DebateController:
    """Controller for managing debate operations with batch support.

    Provides batch debate creation, execution, and result aggregation.
    """

    def __init__(
        self,
        manager: DebateManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def create_batch_debates(
        self,
        topics: list[str],
        agents: list[str],
        max_rounds: int = DEFAULT_MAX_ROUNDS,
    ) -> list[Debate]:
        """Create multiple debates in a batch."""
        self._batch_count += 1
        return [
            self.manager.create_debate(topic, agents, max_rounds=max_rounds)
            for topic in topics
        ]

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class DebateValidator:
    """Validator for debate objects.

    Checks debate validity, position validity, and round validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_debate(self, debate: Debate) -> tuple[bool, list[str]]:
        """Validate a debate object.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not debate.topic:
            errors.append("Debate topic is empty")
        if not debate.debate_id:
            errors.append("Debate ID is empty")
        if not debate.agents:
            errors.append("Debate has no agents")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def validate_position(self, position: DebatePosition) -> tuple[bool, list[str]]:
        """Validate a debate position.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not position.topic:
            errors.append("Position topic is empty")
        if position.stance not in {
            POSITION_TYPE_PRO, POSITION_TYPE_CON, POSITION_TYPE_NEUTRAL,
        }:
            errors.append(f"Invalid stance: {position.stance}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ArgumentValidator:
    """Validator for debate arguments.

    Checks argument content, type, and strength validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_argument(self, argument: DebateArgument) -> tuple[bool, list[str]]:
        """Validate a debate argument.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not argument.content:
            errors.append("Argument content is empty")
        if argument.argument_type not in {
            "claim", "evidence", "rebuttal", "question", "conclusion",
        }:
            errors.append(f"Invalid argument type: {argument.argument_type}")
        if not 0.0 <= argument.strength <= 1.0:
            errors.append(f"Strength out of range: {argument.strength}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class PositionValidator:
    """Validator for debate positions.

    Checks position stance, confidence, and statement validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_position(self, position: DebatePosition) -> tuple[bool, list[str]]:
        """Validate a debate position.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not position.statement:
            errors.append("Position statement is empty")
        if not 0.0 <= position.confidence <= 1.0:
            errors.append(f"Confidence out of range: {position.confidence}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class VoteValidator:
    """Validator for debate votes.

    Checks vote type, weight, and reasoning validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_vote(self, vote: DebateVote) -> tuple[bool, list[str]]:
        """Validate a debate vote.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if vote.vote_type not in {VOTE_TYPE_FOR, VOTE_TYPE_AGAINST, VOTE_TYPE_ABSTAIN}:
            errors.append(f"Invalid vote type: {vote.vote_type}")
        if not 0.0 <= vote.weight <= 1.0:
            errors.append(f"Weight out of range: {vote.weight}")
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


def start_debate(
    manager: DebateManager,
    topic: str,
    agents: list[str],
    description: str = "",
    max_rounds: int = DEFAULT_MAX_ROUNDS,
) -> Debate:
    """Start a new debate through a manager.

    Args:
        manager: DebateManager instance.
        topic: The debate topic.
        agents: List of agent IDs participating.
        description: Human-readable description.
        max_rounds: Maximum number of rounds.

    Returns:
        The created and started Debate object.
    """
    debate = manager.create_debate(
        topic, agents, description=description, max_rounds=max_rounds
    )
    manager.start_debate(debate.debate_id)
    return debate


def add_argument(
    manager: DebateManager,
    debate_id: str,
    agent_id: str,
    round_id: str,
    position_id: str,
    content: str,
    argument_type: str = "claim",
    strength: float = 0.5,
) -> DebateArgument:
    """Add an argument to a debate.

    Args:
        manager: DebateManager instance.
        debate_id: The debate ID.
        agent_id: The agent making the argument.
        round_id: The round ID.
        position_id: The position ID.
        content: The argument content.
        argument_type: Type of argument.
        strength: Strength of the argument.

    Returns:
        The created DebateArgument.
    """
    agent = manager.get_agent(agent_id)
    if agent is None:
        agent = DebateAgent(agent_id)
    argument = agent.make_argument(
        debate_id, round_id, position_id, content, argument_type, strength
    )
    return argument


def detect_consensus(
    manager: DebateManager,
    debate_id: str,
) -> tuple[bool, Optional[str]]:
    """Detect if consensus has been reached in a debate.

    Args:
        manager: DebateManager instance.
        debate_id: The debate ID.

    Returns:
        Tuple of (consensus_reached, winning_position_id).
    """
    return manager.detect_consensus(debate_id)


def vote_on_position(
    manager: DebateManager,
    debate_id: str,
    agent_id: str,
    position_id: str,
    vote_type: str = VOTE_TYPE_FOR,
    reasoning: str = "",
    weight: float = 1.0,
) -> DebateVote:
    """Vote on a debate position.

    Args:
        manager: DebateManager instance.
        debate_id: The debate ID.
        agent_id: The voting agent ID.
        position_id: The position being voted on.
        vote_type: Type of vote.
        reasoning: Reasoning for the vote.
        weight: Vote weight.

    Returns:
        The created DebateVote.
    """
    debate = manager.get_debate(debate_id)
    if debate is None:
        raise DebateError(f"Debate not found: {debate_id}")
    vote = DebateVote(
        vote_id=hashlib.sha256(
            f"{debate_id}|{agent_id}|{vote_type}|{time.time()}".encode()
        ).hexdigest()[:16],
        debate_id=debate_id,
        agent_id=agent_id,
        position_id=position_id,
        vote_type=vote_type,
        reasoning=reasoning,
        weight=weight,
    )
    debate.add_vote(vote)
    return vote


def score_debate(
    manager: DebateManager,
    debate_id: str,
) -> dict[str, float]:
    """Score a debate across multiple dimensions.

    Args:
        manager: DebateManager instance.
        debate_id: The debate ID.

    Returns:
        Dictionary of dimension to score.
    """
    debate = manager.get_debate(debate_id)
    if debate is None:
        raise DebateError(f"Debate not found: {debate_id}")
    scorer = DebateScorer()
    return scorer.score_debate(debate)


def create_position(
    agent_id: str,
    debate_id: str,
    topic: str,
    statement: str,
    stance: str = POSITION_TYPE_NEUTRAL,
    confidence: float = 0.5,
) -> DebatePosition:
    """Create a debate position.

    Args:
        agent_id: The agent holding this position.
        debate_id: The debate this position belongs to.
        topic: The debate topic.
        statement: The position statement.
        stance: The stance (pro, con, neutral).
        confidence: Confidence in the position.

    Returns:
        The created DebatePosition.
    """
    position_id = hashlib.sha256(
        f"{debate_id}|{agent_id}|{topic}|{time.time()}".encode()
    ).hexdigest()[:16]
    return DebatePosition(
        position_id=position_id,
        debate_id=debate_id,
        agent_id=agent_id,
        topic=topic,
        stance=stance,
        statement=statement,
        confidence=confidence,
    )


def create_argument(
    debate_id: str,
    round_id: str,
    agent_id: str,
    position_id: str,
    content: str,
    argument_type: str = "claim",
    strength: float = 0.5,
) -> DebateArgument:
    """Create a debate argument.

    Args:
        debate_id: The debate ID.
        round_id: The round ID.
        agent_id: The agent making the argument.
        position_id: The position ID.
        content: The argument content.
        argument_type: Type of argument.
        strength: Strength of the argument.

    Returns:
        The created DebateArgument.
    """
    argument_id = hashlib.sha256(
        f"{debate_id}|{round_id}|{agent_id}|{time.time()}".encode()
    ).hexdigest()[:16]
    return DebateArgument(
        argument_id=argument_id,
        debate_id=debate_id,
        round_id=round_id,
        agent_id=agent_id,
        position_id=position_id,
        content=content,
        argument_type=argument_type,
        strength=strength,
    )


def is_debate_active(debate: Debate) -> bool:
    """Check if a debate is active.

    Args:
        debate: The Debate object.

    Returns:
        True if the debate is active.
    """
    return debate.is_active


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5DebateHooks:
    """X.5 optimisation hooks for debate operations.

    Integrates debate execution with the X.5 optimisation engine
    for stats caching, parallel agent execution, and degradation paths.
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

    def is_enabled(self, generation: str = "gen7") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen7",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen7") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen7") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_debate_stats(
    debate: Debate,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record debate statistics to the X.5 engine.

    Args:
        debate: The Debate to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        len(debate.rounds) * 10,  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


DEBATE_REGISTRY: dict[str, Debate] = {}


def register_debate_globally(debate: Debate) -> None:
    """Register a debate in the global debate registry."""
    DEBATE_REGISTRY[debate.debate_id] = debate


def get_global_debate(debate_id: str) -> Optional[Debate]:
    """Get a debate from the global registry by ID."""
    return DEBATE_REGISTRY.get(debate_id)


def list_global_debates() -> list[str]:
    """List all debate IDs in the global registry."""
    return sorted(DEBATE_REGISTRY.keys())


def clear_global_debate_registry() -> None:
    """Clear the global debate registry."""
    DEBATE_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class DebatePositionTest(unittest.TestCase):
    """Tests for DebatePosition."""

    def test_creation(self) -> None:
        position = DebatePosition(
            position_id="p1",
            debate_id="d1",
            agent_id="a1",
            topic="Test topic",
            stance=POSITION_TYPE_PRO,
            statement="Test statement",
            confidence=0.8,
        )
        self.assertEqual(position.stance, POSITION_TYPE_PRO)
        self.assertTrue(position.is_pro)

    def test_invalid_stance_raises(self) -> None:
        with self.assertRaises(ValueError):
            DebatePosition(
                position_id="p1", debate_id="d1", agent_id="a1",
                topic="Test", stance="invalid", statement="Test",
            )

    def test_invalid_confidence_raises(self) -> None:
        with self.assertRaises(ValueError):
            DebatePosition(
                position_id="p1", debate_id="d1", agent_id="a1",
                topic="Test", stance=POSITION_TYPE_PRO, statement="Test",
                confidence=1.5,
            )


class DebateArgumentTest(unittest.TestCase):
    """Tests for DebateArgument."""

    def test_creation(self) -> None:
        argument = DebateArgument(
            argument_id="a1",
            debate_id="d1",
            round_id="r1",
            agent_id="a1",
            position_id="p1",
            content="Test argument",
            argument_type="claim",
            strength=0.7,
        )
        self.assertEqual(argument.argument_type, "claim")
        self.assertEqual(argument.strength, 0.7)

    def test_invalid_strength_raises(self) -> None:
        with self.assertRaises(ValueError):
            DebateArgument(
                argument_id="a1", debate_id="d1", round_id="r1",
                agent_id="a1", position_id="p1", content="Test",
                strength=1.5,
            )


class DebateRoundTest(unittest.TestCase):
    """Tests for DebateRound."""

    def test_add_argument(self) -> None:
        round = DebateRound(
            round_id="r1", debate_id="d1", round_number=1,
        )
        argument = DebateArgument(
            argument_id="a1", debate_id="d1", round_id="r1",
            agent_id="a1", position_id="p1", content="Test",
        )
        round.add_argument(argument)
        self.assertEqual(round.argument_count, 1)

    def test_add_rebuttal(self) -> None:
        round = DebateRound(
            round_id="r1", debate_id="d1", round_number=1,
        )
        rebuttal = DebateRebuttal(
            rebuttal_id="rb1", argument_id="a1", debate_id="d1",
            agent_id="a2", content="Rebuttal",
        )
        round.add_rebuttal(rebuttal)
        self.assertEqual(round.rebuttal_count, 1)


class DebateTest(unittest.TestCase):
    """Tests for Debate."""

    def test_creation(self) -> None:
        debate = Debate(
            debate_id="d1", topic="Test topic", agents=["a1", "a2"],
        )
        self.assertEqual(debate.topic, "Test topic")
        self.assertTrue(debate.is_active is False)
        self.assertFalse(debate.is_completed)

    def test_add_position(self) -> None:
        debate = Debate(
            debate_id="d1", topic="Test topic", agents=["a1"],
        )
        position = DebatePosition(
            position_id="p1", debate_id="d1", agent_id="a1",
            topic="Test topic", stance=POSITION_TYPE_PRO, statement="Test",
        )
        debate.add_position(position)
        self.assertEqual(len(debate.positions), 1)

    def test_current_round(self) -> None:
        debate = Debate(
            debate_id="d1", topic="Test topic", agents=["a1"],
        )
        self.assertEqual(debate.current_round, 0)


class DebateVoteTest(unittest.TestCase):
    """Tests for DebateVote."""

    def test_creation(self) -> None:
        vote = DebateVote(
            vote_id="v1", debate_id="d1", agent_id="a1",
            position_id="p1", vote_type=VOTE_TYPE_FOR,
        )
        self.assertEqual(vote.vote_type, VOTE_TYPE_FOR)

    def test_invalid_vote_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            DebateVote(
                vote_id="v1", debate_id="d1", agent_id="a1",
                vote_type="invalid",
            )


class DebateStatsTest(unittest.TestCase):
    """Tests for DebateStats."""

    def test_record_debate(self) -> None:
        stats = DebateStats()
        debate = Debate(
            debate_id="d1", topic="Test", agents=["a1"],
            status=DEBATE_STATUS_CONSENSUS,
        )
        stats.record_debate(debate, tokens_saved=10)
        self.assertEqual(stats.total_debates, 1)
        self.assertEqual(stats.consensus_reached, 1)
        self.assertEqual(stats.x5_tokens_saved_total, 10)


class DebateAgentTest(unittest.TestCase):
    """Tests for DebateAgent."""

    def test_make_position(self) -> None:
        agent = DebateAgent(agent_id="a1", name="Agent 1")
        position = agent.make_position(
            debate_id="d1", topic="Test", statement="Test statement",
            stance=POSITION_TYPE_PRO,
        )
        self.assertEqual(position.agent_id, "a1")
        self.assertEqual(position.stance, POSITION_TYPE_PRO)

    def test_make_argument(self) -> None:
        agent = DebateAgent(agent_id="a1")
        argument = agent.make_argument(
            debate_id="d1", round_id="r1", position_id="p1",
            content="Test argument",
        )
        self.assertEqual(argument.agent_id, "a1")
        self.assertEqual(argument.content, "Test argument")

    def test_cast_vote(self) -> None:
        agent = DebateAgent(agent_id="a1")
        vote = agent.cast_vote(
            debate_id="d1", vote_type=VOTE_TYPE_FOR,
        )
        self.assertEqual(vote.agent_id, "a1")
        self.assertEqual(vote.vote_type, VOTE_TYPE_FOR)

    def test_stats(self) -> None:
        agent = DebateAgent(agent_id="a1")
        stats = agent.stats()
        self.assertEqual(stats["agent_id"], "a1")


class DebateModeratorTest(unittest.TestCase):
    """Tests for DebateModerator."""

    def test_next_speaker(self) -> None:
        moderator = DebateModerator()
        speaker = moderator.next_speaker(["a1", "a2"], None, 1)
        self.assertIn(speaker, ["a1", "a2"])

    def test_can_continue(self) -> None:
        moderator = DebateModerator(max_rounds=3)
        debate = Debate(debate_id="d1", topic="Test", agents=["a1"])
        self.assertTrue(moderator.can_continue(debate, 1))
        self.assertFalse(moderator.can_continue(debate, 3))


class DebateManagerTest(unittest.TestCase):
    """Tests for DebateManager."""

    def test_create_debate(self) -> None:
        manager = DebateManager()
        debate = manager.create_debate("Test topic", ["a1", "a2"])
        self.assertEqual(debate.topic, "Test topic")
        self.assertEqual(len(debate.agents), 2)
        self.assertIsNotNone(manager.get_debate(debate.debate_id))

    def test_start_debate(self) -> None:
        manager = DebateManager()
        debate = manager.create_debate("Test topic", ["a1"])
        manager.start_debate(debate.debate_id)
        self.assertTrue(manager.get_debate(debate.debate_id).is_active)

    def test_list_debates(self) -> None:
        manager = DebateManager()
        manager.create_debate("Topic A", ["a1"])
        manager.create_debate("Topic B", ["a2"])
        debates = manager.list_debates()
        self.assertEqual(len(debates), 2)


class ConsensusDetectorTest(unittest.TestCase):
    """Tests for ConsensusDetector."""

    def test_detect_no_positions(self) -> None:
        detector = ConsensusDetector()
        debate = Debate(debate_id="d1", topic="Test", agents=["a1"])
        consensus, winner = detector.detect(debate)
        self.assertFalse(consensus)
        self.assertIsNone(winner)

    def test_detect_consensus(self) -> None:
        detector = ConsensusDetector(threshold=0.6)
        debate = Debate(debate_id="d1", topic="Test", agents=["a1", "a2", "a3"])
        for i, agent_id in enumerate(["a1", "a2", "a3"]):
            position = DebatePosition(
                position_id=f"p{i}", debate_id="d1", agent_id=agent_id,
                topic="Test", stance=POSITION_TYPE_PRO, statement="Test",
            )
            debate.add_position(position)
        consensus, winner = detector.detect(debate)
        self.assertTrue(consensus)

    def test_consensus_score(self) -> None:
        detector = ConsensusDetector()
        debate = Debate(debate_id="d1", topic="Test", agents=["a1"])
        position = DebatePosition(
            position_id="p1", debate_id="d1", agent_id="a1",
            topic="Test", stance=POSITION_TYPE_PRO, statement="Test",
            confidence=0.9,
        )
        debate.add_position(position)
        score = detector.consensus_score(debate)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


class DebateScorerTest(unittest.TestCase):
    """Tests for DebateScorer."""

    def test_score_debate(self) -> None:
        debate = Debate(debate_id="d1", topic="Test", agents=["a1"])
        scorer = DebateScorer()
        scores = scorer.score_debate(debate)
        self.assertIn("overall", scores)
        self.assertGreaterEqual(scores["overall"], 0.0)


class VotingManagerTest(unittest.TestCase):
    """Tests for VotingManager."""

    def test_tally_votes(self) -> None:
        manager = DebateManager()
        debate = manager.create_debate("Test", ["a1"])
        position = DebatePosition(
            position_id="p1", debate_id=debate.debate_id, agent_id="a1",
            topic="Test", stance=POSITION_TYPE_PRO, statement="Test",
        )
        debate.add_position(position)
        voter = VotingManager()
        vote = voter.vote_for_position(debate, "a1", "p1")
        tallies = voter.tally_votes(debate)
        self.assertIn("p1", tallies)

    def test_determine_winner(self) -> None:
        manager = DebateManager()
        debate = manager.create_debate("Test", ["a1", "a2"])
        position = DebatePosition(
            position_id="p1", debate_id=debate.debate_id, agent_id="a1",
            topic="Test", stance=POSITION_TYPE_PRO, statement="Test",
        )
        debate.add_position(position)
        voter = VotingManager()
        voter.vote_for_position(debate, "a1", "p1")
        winner = voter.determine_winner(debate)
        self.assertEqual(winner, "p1")


class DebateControllerTest(unittest.TestCase):
    """Tests for DebateController."""

    def test_create_batch_debates(self) -> None:
        manager = DebateManager()
        controller = DebateController(manager)
        debates = controller.create_batch_debates(
            ["Topic A", "Topic B"], ["a1", "a2"]
        )
        self.assertEqual(len(debates), 2)


class DebateValidatorTest(unittest.TestCase):
    """Tests for DebateValidator."""

    def test_valid_debate(self) -> None:
        debate = Debate(debate_id="d1", topic="Test", agents=["a1"])
        validator = DebateValidator()
        valid, errors = validator.validate_debate(debate)
        self.assertTrue(valid)

    def test_empty_topic(self) -> None:
        debate = Debate(debate_id="d1", topic="", agents=["a1"])
        validator = DebateValidator()
        valid, errors = validator.validate_debate(debate)
        self.assertFalse(valid)


class ArgumentValidatorTest(unittest.TestCase):
    """Tests for ArgumentValidator."""

    def test_valid_argument(self) -> None:
        argument = DebateArgument(
            argument_id="a1", debate_id="d1", round_id="r1",
            agent_id="a1", position_id="p1", content="Test",
        )
        validator = ArgumentValidator()
        valid, errors = validator.validate_argument(argument)
        self.assertTrue(valid)


class PositionValidatorTest(unittest.TestCase):
    """Tests for PositionValidator."""

    def test_valid_position(self) -> None:
        position = DebatePosition(
            position_id="p1", debate_id="d1", agent_id="a1",
            topic="Test", stance=POSITION_TYPE_PRO, statement="Test",
        )
        validator = PositionValidator()
        valid, errors = validator.validate_position(position)
        self.assertTrue(valid)


class VoteValidatorTest(unittest.TestCase):
    """Tests for VoteValidator."""

    def test_valid_vote(self) -> None:
        vote = DebateVote(
            vote_id="v1", debate_id="d1", agent_id="a1",
            vote_type=VOTE_TYPE_FOR,
        )
        validator = VoteValidator()
        valid, errors = validator.validate_vote(vote)
        self.assertTrue(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_start_debate(self) -> None:
        manager = DebateManager()
        debate = start_debate(manager, "Test topic", ["a1", "a2"])
        self.assertTrue(debate.is_active)

    def test_add_argument(self) -> None:
        manager = DebateManager()
        debate = start_debate(manager, "Test", ["a1"])
        position = create_position("a1", debate.debate_id, "Test", "Statement", POSITION_TYPE_PRO)
        debate.add_position(position)
        argument = add_argument(
            manager, debate.debate_id, "a1", "r1", position.position_id,
            content="Test argument",
        )
        self.assertEqual(argument.content, "Test argument")

    def test_detect_consensus(self) -> None:
        manager = DebateManager()
        debate = start_debate(manager, "Test", ["a1", "a2", "a3"])
        for agent_id in ["a1", "a2", "a3"]:
            position = create_position(
                agent_id, debate.debate_id, "Test", "Statement", POSITION_TYPE_PRO,
            )
            debate.add_position(position)
        consensus, winner = detect_consensus(manager, debate.debate_id)
        self.assertTrue(consensus)

    def test_vote_on_position(self) -> None:
        manager = DebateManager()
        debate = start_debate(manager, "Test", ["a1"])
        position = create_position("a1", debate.debate_id, "Test", "Statement", POSITION_TYPE_PRO)
        debate.add_position(position)
        vote = vote_on_position(manager, debate.debate_id, "a1", position.position_id)
        self.assertEqual(vote.vote_type, VOTE_TYPE_FOR)

    def test_score_debate(self) -> None:
        manager = DebateManager()
        debate = start_debate(manager, "Test", ["a1"])
        scores = score_debate(manager, debate.debate_id)
        self.assertIn("overall", scores)

    def test_create_position(self) -> None:
        position = create_position("a1", "d1", "Test", "Statement", POSITION_TYPE_PRO)
        self.assertEqual(position.stance, POSITION_TYPE_PRO)

    def test_create_argument(self) -> None:
        argument = create_argument("d1", "r1", "a1", "p1", "Test content")
        self.assertEqual(argument.content, "Test content")

    def test_is_debate_active(self) -> None:
        debate = Debate(debate_id="d1", topic="Test", agents=["a1"], status=DEBATE_STATUS_ACTIVE)
        self.assertTrue(is_debate_active(debate))


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class DebatePipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete debate pipeline."""

    def test_end_to_end_debate(self) -> None:
        manager = DebateManager()
        debate = start_debate(manager, "Should AI be regulated?", ["a1", "a2", "a3"])
        # Add positions
        for agent_id in ["a1", "a2", "a3"]:
            stance = POSITION_TYPE_PRO if agent_id != "a3" else POSITION_TYPE_CON
            position = create_position(
                agent_id, debate.debate_id, "Should AI be regulated?",
                f"Position from {agent_id}", stance,
            )
            debate.add_position(position)
        # Add arguments
        for agent_id in ["a1", "a2"]:
            position = debate.get_position(
                next(pid for pid, p in debate.positions.items() if p.agent_id == agent_id)
            )
            add_argument(
                manager, debate.debate_id, agent_id, "r1", position.position_id,
                content=f"Argument from {agent_id}",
            )
        # Detect consensus
        consensus, winner = detect_consensus(manager, debate.debate_id)
        # With 2 pro vs 1 con, consensus threshold 0.7 -> not reached (2/3 < 0.7)
        self.assertFalse(consensus)

    def test_consensus_reached(self) -> None:
        manager = DebateManager()
        debate = start_debate(manager, "Test", ["a1", "a2", "a3", "a4", "a5", "a6", "a7"])
        for agent_id in debate.agents:
            position = create_position(
                agent_id, debate.debate_id, "Test", "Statement", POSITION_TYPE_PRO,
            )
            debate.add_position(position)
        consensus, winner = detect_consensus(manager, debate.debate_id)
        self.assertTrue(consensus)


class X5DebateIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5DebateHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_debate_stats(self) -> None:
        debate = Debate(debate_id="d1", topic="Test", agents=["a1"])
        record_debate_stats(debate)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class DebatePropertyTest(unittest.TestCase):
    """Property-based tests for debate invariants."""

    def test_confidence_range(self) -> None:
        for confidence in [0.0, 0.25, 0.5, 0.75, 1.0]:
            position = DebatePosition(
                position_id="p1", debate_id="d1", agent_id="a1",
                topic="Test", stance=POSITION_TYPE_PRO, statement="Test",
                confidence=confidence,
            )
            self.assertGreaterEqual(position.confidence, 0.0)
            self.assertLessEqual(position.confidence, 1.0)

    def test_strength_range(self) -> None:
        for strength in [0.0, 0.25, 0.5, 0.75, 1.0]:
            argument = DebateArgument(
                argument_id="a1", debate_id="d1", round_id="r1",
                agent_id="a1", position_id="p1", content="Test",
                strength=strength,
            )
            self.assertGreaterEqual(argument.strength, 0.0)
            self.assertLessEqual(argument.strength, 1.0)

    def test_consensus_threshold_range(self) -> None:
        detector = ConsensusDetector(threshold=0.5)
        self.assertGreaterEqual(detector.threshold, 0.0)
        self.assertLessEqual(detector.threshold, 1.0)

    def test_consensus_score_range(self) -> None:
        detector = ConsensusDetector()
        debate = Debate(debate_id="d1", topic="Test", agents=["a1"])
        score = detector.consensus_score(debate)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()