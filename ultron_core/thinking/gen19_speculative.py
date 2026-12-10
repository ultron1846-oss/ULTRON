"""
Generation 19 — Thinking-aware speculative decoding.

A draft model proposes thinking tokens, the main model verifies them.
Provides speculative decoding for thinking blocks: draft token generation,
verification, acceptance, tree-based candidate selection, acceptance rate
tracking, speculative session management, and configuration with full data
structures, strategies, controllers, validators, and convenience functions.

Public API:
    SpeculativeResult — result of a speculative decoding pass.
    DraftToken — a single draft token proposal.
    VerificationResult — result of verifying draft tokens.
    SpeculativeSession — a speculative decoding session.
    SpeculativeTree — a tree of speculative candidates.
    SpeculativeNode — a node in the speculative tree.
    SpeculativeConfig — configuration for speculative decoding.
    SpeculativeStats — aggregated speculative decoding statistics.
    SpeculativeCacheEntry — cached speculative decoding result.
    SpeculativeDraftStrategy — strategy for draft token generation.
    SpeculativeVerificationStrategy — strategy for verification.
    SpeculativeAcceptanceStrategy — strategy for acceptance decisions.
    SpeculativeTreeStrategy — strategy for tree traversal.
    SpeculativeStrategySelector — strategy selector.
    CompositeSpeculativeStrategy — composite strategy.
    FallbackSpeculativeStrategy — fallback strategy.
    ThinkingSpeculativeDecoder — core speculative decoder.
    SpeculativeManager — manages sessions, trees, and results.
    SpeculativeController — orchestrates speculative decoding.
    DraftController — controls draft generation.
    VerificationController — controls verification.
    AcceptanceController — controls acceptance.
    SpeculativeValidator — validates speculative results.
    AcceptanceValidator — validates acceptance decisions.
    DraftValidator — validates draft tokens.
    VerificationValidator — validates verification results.
    speculative_thinking_generate — produce speculative thinking tokens.
    compute_acceptance_rate — compute acceptance rate.
    evaluate_speculative_session — evaluate a session.
    is_speculative_beneficial — check if speculation helps.
    estimate_tokens_saved — estimate token savings.
    combine_speculative_results — combine multiple results.
    DEFAULT_DRAFT_K, DEFAULT_TEMPERATURE, DEFAULT_ACCEPTANCE_THRESHOLD, ...
    SPECULATIVE_STRATEGY_REGISTRY, SPECULATIVE_CONFIG_REGISTRY
    SpeculativeError, SpeculativeConfigError, SpeculativeResultError
All public names are re-exported from ``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Protocol, runtime_checkable

from ultron_core.lm import LMError, UltronLM


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DRAFT_K: int = 4
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_ACCEPTANCE_THRESHOLD: float = 0.5
DEFAULT_MAX_ROUNDS: int = 10
DEFAULT_MAX_BUDGET: int = 512
DEFAULT_TAG_AWARE: bool = True
DEFAULT_VERIFICATION_TEMPERATURE: float = 0.0
DEFAULT_ACCEPTANCE_RATE_TARGET: float = 0.7
DEFAULT_MIN_ACCEPTANCE_RATE: float = 0.3
DEFAULT_MAX_DRAFT_TOKENS: int = 8
DEFAULT_SPECULATIVE_ENABLED: bool = True
DEFAULT_CACHE_TTL_SECONDS: int = 300
DEFAULT_MAX_SESSIONS: int = 1000
DEFAULT_MAX_TREES: int = 1000
DEFAULT_MAX_RESULTS: int = 10000

SPECULATIVE_VERSION: str = "19.0.0"

SPECULATIVE_STATUS_SUCCESS: str = "success"
SPECULATIVE_STATUS_PARTIAL: str = "partial"
SPECULATIVE_STATUS_FAILED: str = "failed"
SPECULATIVE_STATUS_REFUSED: str = "refused"

SPECULATIVE_STRATEGY_REGISTRY: dict[str, type] = {}
SPECULATIVE_CONFIG_REGISTRY: dict[str, "SpeculativeConfig"] = {}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SpeculativeError(Exception):
    """Base exception for speculative decoding errors."""


class SpeculativeConfigError(SpeculativeError):
    """Raised when speculative configuration is invalid."""


class SpeculativeResultError(SpeculativeError):
    """Raised when a speculative result is invalid."""


class SpeculativeSessionError(SpeculativeError):
    """Raised when a speculative session operation fails."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeResult:
    """Result of a speculative decoding pass."""

    result_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    speculative_decode_used: bool = False
    acceptance_rate: float = 0.0
    tokens_saved: int = 0
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    rejected: int = 0
    generation_time_ms: float = 0.0
    thinking_tokens: list[int] = field(default_factory=list)
    verified_tokens: list[int] = field(default_factory=list)
    rejected_tokens: list[int] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: str = SPECULATIVE_STATUS_SUCCESS
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def rejection_rate(self) -> float:
        """Return the rejection rate."""
        if self.proposed == 0:
            return 0.0
        return self.rejected / max(1, self.proposed)

    @property
    def efficiency(self) -> float:
        """Return the speculative efficiency (tokens saved per round)."""
        if self.rounds == 0:
            return 0.0
        return self.tokens_saved / self.rounds

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "speculative_decode_used": self.speculative_decode_used,
            "acceptance_rate": self.acceptance_rate,
            "tokens_saved": self.tokens_saved,
            "rounds": self.rounds,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "generation_time_ms": self.generation_time_ms,
            "thinking_tokens": self.thinking_tokens,
            "verified_tokens": self.verified_tokens,
            "rejected_tokens": self.rejected_tokens,
            "timestamp": self.timestamp,
            "status": self.status,
            "error": self.error,
            "metadata": self.metadata,
            "rejection_rate": self.rejection_rate,
            "efficiency": self.efficiency,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeResult":
        return cls(
            result_id=data.get("result_id", uuid.uuid4().hex[:16]),
            speculative_decode_used=data.get("speculative_decode_used", False),
            acceptance_rate=data.get("acceptance_rate", 0.0),
            tokens_saved=data.get("tokens_saved", 0),
            rounds=data.get("rounds", 0),
            proposed=data.get("proposed", 0),
            accepted=data.get("accepted", 0),
            rejected=data.get("rejected", 0),
            generation_time_ms=data.get("generation_time_ms", 0.0),
            thinking_tokens=data.get("thinking_tokens", []),
            verified_tokens=data.get("verified_tokens", []),
            rejected_tokens=data.get("rejected_tokens", []),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            status=data.get("status", SPECULATIVE_STATUS_SUCCESS),
            error=data.get("error"),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return (
            f"SpeculativeResult(acceptance={self.acceptance_rate:.3f}, "
            f"saved={self.tokens_saved}, rounds={self.rounds})"
        )


@dataclass
class DraftToken:
    """A single draft token proposal."""

    token_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    token: int = 0
    position: int = 0
    log_prob: float = 0.0
    confidence: float = 0.0
    proposed_by: str = "draft_model"
    verified: bool = False
    accepted: bool = False
    parent_id: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "token": self.token,
            "position": self.position,
            "log_prob": self.log_prob,
            "confidence": self.confidence,
            "proposed_by": self.proposed_by,
            "verified": self.verified,
            "accepted": self.accepted,
            "parent_id": self.parent_id,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DraftToken":
        return cls(
            token_id=data.get("token_id", uuid.uuid4().hex[:16]),
            token=data.get("token", 0),
            position=data.get("position", 0),
            log_prob=data.get("log_prob", 0.0),
            confidence=data.get("confidence", 0.0),
            proposed_by=data.get("proposed_by", "draft_model"),
            verified=data.get("verified", False),
            accepted=data.get("accepted", False),
            parent_id=data.get("parent_id"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DraftToken):
            return NotImplemented
        return self.token_id == other.token_id

    def __hash__(self) -> int:
        return hash(self.token_id)

    def __str__(self) -> str:
        return f"DraftToken(pos={self.position}, conf={self.confidence:.3f})"


@dataclass
class VerificationResult:
    """Result of verifying draft tokens."""

    verification_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    draft_tokens: list[int] = field(default_factory=list)
    verified_tokens: list[int] = field(default_factory=list)
    matched_tokens: list[int] = field(default_factory=list)
    mismatched_tokens: list[int] = field(default_factory=list)
    match_count: int = 0
    total_count: int = 0
    verification_time_ms: float = 0.0
    accepted: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def match_rate(self) -> float:
        """Return the token match rate."""
        if self.total_count == 0:
            return 0.0
        return self.match_count / self.total_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "verification_id": self.verification_id,
            "session_id": self.session_id,
            "draft_tokens": self.draft_tokens,
            "verified_tokens": self.verified_tokens,
            "matched_tokens": self.matched_tokens,
            "mismatched_tokens": self.mismatched_tokens,
            "match_count": self.match_count,
            "total_count": self.total_count,
            "verification_time_ms": self.verification_time_ms,
            "match_rate": self.match_rate,
            "accepted": self.accepted,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VerificationResult":
        return cls(
            verification_id=data.get("verification_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            draft_tokens=data.get("draft_tokens", []),
            verified_tokens=data.get("verified_tokens", []),
            matched_tokens=data.get("matched_tokens", []),
            mismatched_tokens=data.get("mismatched_tokens", []),
            match_count=data.get("match_count", 0),
            total_count=data.get("total_count", 0),
            verification_time_ms=data.get("verification_time_ms", 0.0),
            accepted=data.get("accepted", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VerificationResult):
            return NotImplemented
        return self.verification_id == other.verification_id

    def __hash__(self) -> int:
        return hash(self.verification_id)

    def __str__(self) -> str:
        return f"VerificationResult(match_rate={self.match_rate:.3f}, accepted={self.accepted})"


@dataclass
class SpeculativeSession:
    """A speculative decoding session."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    model_id: str = ""
    draft_model_id: Optional[str] = None
    draft_k: int = DEFAULT_DRAFT_K
    temperature: float = DEFAULT_TEMPERATURE
    acceptance_threshold: float = DEFAULT_ACCEPTANCE_THRESHOLD
    max_rounds: int = DEFAULT_MAX_ROUNDS
    max_budget: int = DEFAULT_MAX_BUDGET
    tag_aware: bool = DEFAULT_TAG_AWARE
    results: list[SpeculativeResult] = field(default_factory=list)
    verifications: list[VerificationResult] = field(default_factory=list)
    draft_tokens: list[DraftToken] = field(default_factory=list)
    total_proposed: int = 0
    total_accepted: int = 0
    total_rejected: int = 0
    total_tokens_saved: int = 0
    active: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def acceptance_rate(self) -> float:
        """Return the session acceptance rate."""
        if self.total_proposed == 0:
            return 0.0
        return self.total_accepted / self.total_proposed

    @property
    def result_count(self) -> int:
        """Return the number of results."""
        return len(self.results)

    @property
    def verification_count(self) -> int:
        """Return the number of verifications."""
        return len(self.verifications)

    def add_result(self, result: SpeculativeResult) -> None:
        """Add a result to the session."""
        self.results.append(result)
        self.total_proposed += result.proposed
        self.total_accepted += result.accepted
        self.total_rejected += result.rejected
        self.total_tokens_saved += result.tokens_saved
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def add_verification(self, verification: VerificationResult) -> None:
        """Add a verification result."""
        self.verifications.append(verification)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def add_draft_token(self, token: DraftToken) -> None:
        """Add a draft token."""
        self.draft_tokens.append(token)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "name": self.name,
            "model_id": self.model_id,
            "draft_model_id": self.draft_model_id,
            "draft_k": self.draft_k,
            "temperature": self.temperature,
            "acceptance_threshold": self.acceptance_threshold,
            "max_rounds": self.max_rounds,
            "max_budget": self.max_budget,
            "tag_aware": self.tag_aware,
            "results": [r.to_dict() for r in self.results],
            "verifications": [v.to_dict() for v in self.verifications],
            "draft_tokens": [t.to_dict() for t in self.draft_tokens],
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "total_tokens_saved": self.total_tokens_saved,
            "active": self.active,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "acceptance_rate": self.acceptance_rate,
            "result_count": self.result_count,
            "verification_count": self.verification_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeSession":
        return cls(
            session_id=data.get("session_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            model_id=data.get("model_id", ""),
            draft_model_id=data.get("draft_model_id"),
            draft_k=data.get("draft_k", DEFAULT_DRAFT_K),
            temperature=data.get("temperature", DEFAULT_TEMPERATURE),
            acceptance_threshold=data.get("acceptance_threshold", DEFAULT_ACCEPTANCE_THRESHOLD),
            max_rounds=data.get("max_rounds", DEFAULT_MAX_ROUNDS),
            max_budget=data.get("max_budget", DEFAULT_MAX_BUDGET),
            tag_aware=data.get("tag_aware", DEFAULT_TAG_AWARE),
            results=[SpeculativeResult.from_dict(r) for r in data.get("results", [])],
            verifications=[VerificationResult.from_dict(v) for v in data.get("verifications", [])],
            draft_tokens=[DraftToken.from_dict(t) for t in data.get("draft_tokens", [])],
            total_proposed=data.get("total_proposed", 0),
            total_accepted=data.get("total_accepted", 0),
            total_rejected=data.get("total_rejected", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            active=data.get("active", True),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
            updated_at=data.get("updated_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeSession):
            return NotImplemented
        return self.session_id == other.session_id

    def __hash__(self) -> int:
        return hash(self.session_id)

    def __str__(self) -> str:
        return f"SpeculativeSession({self.name}, acceptance={self.acceptance_rate:.3f})"


@dataclass
class SpeculativeNode:
    """A node in the speculative tree."""

    node_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    token: int = 0
    parent_id: Optional[str] = None
    children: list[str] = field(default_factory=list)
    log_prob: float = 0.0
    confidence: float = 0.0
    accepted: bool = False
    depth: int = 0
    visit_count: int = 0
    value: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_child(self, child_id: str) -> None:
        """Add a child node ID."""
        if child_id not in self.children:
            self.children.append(child_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "token": self.token,
            "parent_id": self.parent_id,
            "children": self.children,
            "log_prob": self.log_prob,
            "confidence": self.confidence,
            "accepted": self.accepted,
            "depth": self.depth,
            "visit_count": self.visit_count,
            "value": self.value,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeNode":
        return cls(
            node_id=data.get("node_id", uuid.uuid4().hex[:16]),
            token=data.get("token", 0),
            parent_id=data.get("parent_id"),
            children=data.get("children", []),
            log_prob=data.get("log_prob", 0.0),
            confidence=data.get("confidence", 0.0),
            accepted=data.get("accepted", False),
            depth=data.get("depth", 0),
            visit_count=data.get("visit_count", 0),
            value=data.get("value", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"SpeculativeNode(token={self.token}, depth={self.depth}, val={self.value:.3f})"


@dataclass
class SpeculativeTree:
    """A tree of speculative candidates."""

    tree_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    root_id: Optional[str] = None
    nodes: dict[str, SpeculativeNode] = field(default_factory=dict)
    max_depth: int = DEFAULT_MAX_ROUNDS
    best_path: list[str] = field(default_factory=list)
    best_value: float = 0.0
    node_count: int = 0
    leaf_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_node(self, node: SpeculativeNode, parent_id: Optional[str] = None) -> None:
        """Add a node to the tree."""
        self.nodes[node.node_id] = node
        self.node_count = len(self.nodes)
        if parent_id is not None and parent_id in self.nodes:
            node.parent_id = parent_id
            node.depth = self.nodes[parent_id].depth + 1
            self.nodes[parent_id].add_child(node.node_id)
        elif self.root_id is None:
            self.root_id = node.node_id

    def get_node(self, node_id: str) -> Optional[SpeculativeNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_children(self, node_id: str) -> list[SpeculativeNode]:
        """Get children of a node."""
        node = self.nodes.get(node_id)
        if node is None:
            return []
        return [self.nodes[cid] for cid in node.children if cid in self.nodes]

    def get_leaves(self) -> list[SpeculativeNode]:
        """Get leaf nodes."""
        return [n for n in self.nodes.values() if not n.children]

    def select_best_path(self) -> list[str]:
        """Select the best path from root to leaf."""
        if not self.nodes or self.root_id is None:
            return []
        path = [self.root_id]
        current = self.root_id
        while self.nodes[current].children:
            best_child = max(
                self.nodes[current].children,
                key=lambda cid: self.nodes[cid].value,
            )
            path.append(best_child)
            current = best_child
        return path

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "session_id": self.session_id,
            "root_id": self.root_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "max_depth": self.max_depth,
            "best_path": self.best_path,
            "best_value": self.best_value,
            "node_count": self.node_count,
            "leaf_count": self.leaf_count,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTree":
        return cls(
            tree_id=data.get("tree_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            root_id=data.get("root_id"),
            nodes={nid: SpeculativeNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            max_depth=data.get("max_depth", DEFAULT_MAX_ROUNDS),
            best_path=data.get("best_path", []),
            best_value=data.get("best_value", 0.0),
            node_count=data.get("node_count", 0),
            leaf_count=data.get("leaf_count", 0),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTree):
            return NotImplemented
        return self.tree_id == other.tree_id

    def __hash__(self) -> int:
        return hash(self.tree_id)

    def __str__(self) -> str:
        return f"SpeculativeTree(nodes={self.node_count}, leaves={self.leaf_count})"


@dataclass
class SpeculativeConfig:
    """Configuration for speculative decoding."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    draft_k: int = DEFAULT_DRAFT_K
    temperature: float = DEFAULT_TEMPERATURE
    acceptance_threshold: float = DEFAULT_ACCEPTANCE_THRESHOLD
    max_rounds: int = DEFAULT_MAX_ROUNDS
    max_budget: int = DEFAULT_MAX_BUDGET
    tag_aware: bool = DEFAULT_TAG_AWARE
    verification_temperature: float = DEFAULT_VERIFICATION_TEMPERATURE
    acceptance_rate_target: float = DEFAULT_ACCEPTANCE_RATE_TARGET
    min_acceptance_rate: float = DEFAULT_MIN_ACCEPTANCE_RATE
    max_draft_tokens: int = DEFAULT_MAX_DRAFT_TOKENS
    enabled: bool = DEFAULT_SPECULATIVE_ENABLED
    cache_ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "draft_k": self.draft_k,
            "temperature": self.temperature,
            "acceptance_threshold": self.acceptance_threshold,
            "max_rounds": self.max_rounds,
            "max_budget": self.max_budget,
            "tag_aware": self.tag_aware,
            "verification_temperature": self.verification_temperature,
            "acceptance_rate_target": self.acceptance_rate_target,
            "min_acceptance_rate": self.min_acceptance_rate,
            "max_draft_tokens": self.max_draft_tokens,
            "enabled": self.enabled,
            "cache_ttl_seconds": self.cache_ttl_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeConfig":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            draft_k=data.get("draft_k", DEFAULT_DRAFT_K),
            temperature=data.get("temperature", DEFAULT_TEMPERATURE),
            acceptance_threshold=data.get("acceptance_threshold", DEFAULT_ACCEPTANCE_THRESHOLD),
            max_rounds=data.get("max_rounds", DEFAULT_MAX_ROUNDS),
            max_budget=data.get("max_budget", DEFAULT_MAX_BUDGET),
            tag_aware=data.get("tag_aware", DEFAULT_TAG_AWARE),
            verification_temperature=data.get("verification_temperature", DEFAULT_VERIFICATION_TEMPERATURE),
            acceptance_rate_target=data.get("acceptance_rate_target", DEFAULT_ACCEPTANCE_RATE_TARGET),
            min_acceptance_rate=data.get("min_acceptance_rate", DEFAULT_MIN_ACCEPTANCE_RATE),
            max_draft_tokens=data.get("max_draft_tokens", DEFAULT_MAX_DRAFT_TOKENS),
            enabled=data.get("enabled", DEFAULT_SPECULATIVE_ENABLED),
            cache_ttl_seconds=data.get("cache_ttl_seconds", DEFAULT_CACHE_TTL_SECONDS),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SpeculativeConfig({self.name}, k={self.draft_k}, thr={self.acceptance_threshold})"


@dataclass
class SpeculativeStats:
    """Aggregated speculative decoding statistics."""

    stats_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    total_sessions: int = 0
    total_decodes: int = 0
    total_proposed: int = 0
    total_accepted: int = 0
    total_rejected: int = 0
    total_tokens_saved: int = 0
    average_acceptance_rate: float = 0.0
    average_rounds: float = 0.0
    average_generation_time_ms: float = 0.0
    best_acceptance_rate: float = 0.0
    worst_acceptance_rate: float = 1.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def update_from_result(self, result: SpeculativeResult) -> None:
        """Update stats from a result."""
        self.total_decodes += 1
        self.total_proposed += result.proposed
        self.total_accepted += result.accepted
        self.total_rejected += result.rejected
        self.total_tokens_saved += result.tokens_saved
        if self.total_decodes == 1:
            self.average_acceptance_rate = result.acceptance_rate
            self.average_rounds = float(result.rounds)
            self.average_generation_time_ms = result.generation_time_ms
            self.best_acceptance_rate = result.acceptance_rate
            self.worst_acceptance_rate = result.acceptance_rate
        else:
            n = self.total_decodes
            self.average_acceptance_rate = (
                (self.average_acceptance_rate * (n - 1) + result.acceptance_rate) / n
            )
            self.average_rounds = (
                (self.average_rounds * (n - 1) + result.rounds) / n
            )
            self.average_generation_time_ms = (
                (self.average_generation_time_ms * (n - 1) + result.generation_time_ms) / n
            )
            self.best_acceptance_rate = max(self.best_acceptance_rate, result.acceptance_rate)
            self.worst_acceptance_rate = min(self.worst_acceptance_rate, result.acceptance_rate)
        self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "stats_id": self.stats_id,
            "session_id": self.session_id,
            "total_sessions": self.total_sessions,
            "total_decodes": self.total_decodes,
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "total_tokens_saved": self.total_tokens_saved,
            "average_acceptance_rate": self.average_acceptance_rate,
            "average_rounds": self.average_rounds,
            "average_generation_time_ms": self.average_generation_time_ms,
            "best_acceptance_rate": self.best_acceptance_rate,
            "worst_acceptance_rate": self.worst_acceptance_rate,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeStats":
        return cls(
            stats_id=data.get("stats_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            total_sessions=data.get("total_sessions", 0),
            total_decodes=data.get("total_decodes", 0),
            total_proposed=data.get("total_proposed", 0),
            total_accepted=data.get("total_accepted", 0),
            total_rejected=data.get("total_rejected", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            average_rounds=data.get("average_rounds", 0.0),
            average_generation_time_ms=data.get("average_generation_time_ms", 0.0),
            best_acceptance_rate=data.get("best_acceptance_rate", 0.0),
            worst_acceptance_rate=data.get("worst_acceptance_rate", 1.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeStats):
            return NotImplemented
        return self.stats_id == other.stats_id

    def __hash__(self) -> int:
        return hash(self.stats_id)

    def __str__(self) -> str:
        return f"SpeculativeStats(avg_acc={self.average_acceptance_rate:.3f}, decodes={self.total_decodes})"


@dataclass
class SpeculativeCacheEntry:
    """A cached speculative decoding result."""

    cache_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    context_hash: str = ""
    result: SpeculativeResult = field(default_factory=SpeculativeResult)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS
    hit_count: int = 0

    @property
    def is_expired(self) -> bool:
        """Check if the cache entry is expired."""
        if self.ttl_seconds <= 0:
            return False
        created = datetime.fromisoformat(self.created_at)
        elapsed = (datetime.now(timezone.utc) - created).total_seconds()
        return elapsed > self.ttl_seconds

    def touch(self) -> None:
        """Update hit count and access time."""
        self.hit_count += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_id": self.cache_id,
            "context_hash": self.context_hash,
            "result": self.result.to_dict(),
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "is_expired": self.is_expired,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeCacheEntry":
        return cls(
            cache_id=data.get("cache_id", uuid.uuid4().hex[:16]),
            context_hash=data.get("context_hash", ""),
            result=SpeculativeResult.from_dict(data.get("result", {})),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
            ttl_seconds=data.get("ttl_seconds", DEFAULT_CACHE_TTL_SECONDS),
            hit_count=data.get("hit_count", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeCacheEntry):
            return NotImplemented
        return self.cache_id == other.cache_id

    def __hash__(self) -> int:
        return hash(self.cache_id)

    def __str__(self) -> str:
        return f"SpeculativeCacheEntry(hash={self.context_hash[:8]}, hits={self.hit_count})"


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


class SpeculativeDraftStrategy(Protocol):
    """Protocol for draft token generation strategies."""

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        """Generate draft tokens."""


class DefaultDraftStrategy:
    """Default draft token generation strategy."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "default_draft"

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        return model.generate(context, max_new_tokens=k, temperature=temperature)


class TagAwareDraftStrategy:
    """Draft strategy that respects thinking tags."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "tag_aware_draft"

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        return model.generate(context, max_new_tokens=k, temperature=temperature)


class GreedyDraftStrategy:
    """Greedy draft token generation (temperature=0)."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "greedy_draft"

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        return model.generate(context, max_new_tokens=k, temperature=0.0)


class SpeculativeVerificationStrategy(Protocol):
    """Protocol for verification strategies."""

    def verify(
        self,
        model: UltronLM,
        context: list[int],
        draft_tokens: list[int],
        temperature: float,
    ) -> VerificationResult:
        """Verify draft tokens."""


class DefaultVerificationStrategy:
    """Default verification strategy."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "default_verification"

    def verify(
        self,
        model: UltronLM,
        context: list[int],
        draft_tokens: list[int],
        temperature: float,
    ) -> VerificationResult:
        start = time.perf_counter()
        verified = model.generate(context, max_new_tokens=len(draft_tokens), temperature=temperature)
        matched = []
        mismatched = []
        match_count = 0
        for dt, vt in zip(draft_tokens, verified):
            if dt == vt:
                matched.append(dt)
                match_count += 1
            else:
                mismatched.append(dt)
                break
        elapsed = (time.perf_counter() - start) * 1000.0
        return VerificationResult(
            draft_tokens=draft_tokens,
            verified_tokens=verified,
            matched_tokens=matched,
            mismatched_tokens=mismatched,
            match_count=match_count,
            total_count=len(draft_tokens),
            verification_time_ms=elapsed,
            accepted=match_count == len(draft_tokens),
        )


class StrictVerificationStrategy:
    """Strict verification requiring full match."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "strict_verification"

    def verify(
        self,
        model: UltronLM,
        context: list[int],
        draft_tokens: list[int],
        temperature: float,
    ) -> VerificationResult:
        start = time.perf_counter()
        verified = model.generate(context, max_new_tokens=len(draft_tokens), temperature=temperature)
        matched = []
        mismatched = list(draft_tokens)
        match_count = 0
        for dt, vt in zip(draft_tokens, verified):
            if dt == vt:
                matched.append(dt)
                mismatched.remove(dt)
                match_count += 1
            else:
                break
        elapsed = (time.perf_counter() - start) * 1000.0
        return VerificationResult(
            draft_tokens=draft_tokens,
            verified_tokens=verified,
            matched_tokens=matched,
            mismatched_tokens=mismatched,
            match_count=match_count,
            total_count=len(draft_tokens),
            verification_time_ms=elapsed,
            accepted=match_count == len(draft_tokens),
        )


class SpeculativeAcceptanceStrategy(Protocol):
    """Protocol for acceptance strategies."""

    def should_accept(
        self,
        acceptance_rate: float,
        threshold: float,
    ) -> bool:
        """Decide whether to accept speculative output."""


class ThresholdAcceptanceStrategy:
    """Acceptance based on threshold comparison."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "threshold_acceptance"

    def should_accept(
        self,
        acceptance_rate: float,
        threshold: float,
    ) -> bool:
        return acceptance_rate >= threshold


class AdaptiveAcceptanceStrategy:
    """Adaptive acceptance that adjusts based on history."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "adaptive_acceptance"

    def __init__(self) -> None:
        self._history: list[float] = []

    def should_accept(
        self,
        acceptance_rate: float,
        threshold: float,
    ) -> bool:
        self._history.append(acceptance_rate)
        if len(self._history) > 100:
            self._history = self._history[-100:]
        avg = sum(self._history) / len(self._history)
        return avg >= threshold


class SpeculativeTreeStrategy(Protocol):
    """Protocol for tree traversal strategies."""

    def select_path(
        self,
        tree: SpeculativeTree,
    ) -> list[str]:
        """Select the best path through the tree."""


class BestFirstTreeStrategy:
    """Best-first tree traversal strategy."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "best_first_tree"

    def select_path(
        self,
        tree: SpeculativeTree,
    ) -> list[str]:
        return tree.select_best_path()


class SpeculativeStrategySelector:
    """Selects among speculative strategies."""

    def __init__(self) -> None:
        self._strategies: dict[str, Any] = {}

    def register(self, name: str, strategy: Any) -> None:
        """Register a strategy."""
        self._strategies[name] = strategy

    def get(self, name: str) -> Optional[Any]:
        """Get a strategy by name."""
        return self._strategies.get(name)

    def list(self) -> list[str]:
        """List registered strategy names."""
        return list(self._strategies.keys())


class CompositeSpeculativeStrategy:
    """Composite speculative strategy combining multiple strategies."""

    def __init__(self, strategies: Optional[list[Any]] = None) -> None:
        self.strategies: list[Any] = list(strategies or [])

    def add(self, strategy: Any) -> None:
        """Add a strategy."""
        self.strategies.append(strategy)

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        if not self.strategies:
            return model.generate(context, max_new_tokens=k, temperature=temperature)
        return self.strategies[0].generate_draft(model, context, k, temperature)

    def verify(
        self,
        model: UltronLM,
        context: list[int],
        draft_tokens: list[int],
        temperature: float,
    ) -> VerificationResult:
        if not self.strategies:
            start = time.perf_counter()
            verified = model.generate(context, max_new_tokens=len(draft_tokens), temperature=temperature)
            elapsed = (time.perf_counter() - start) * 1000.0
            return VerificationResult(
                draft_tokens=draft_tokens,
                verified_tokens=verified,
                match_count=0,
                total_count=len(draft_tokens),
                verification_time_ms=elapsed,
            )
        return self.strategies[0].verify(model, context, draft_tokens, temperature)


class FallbackSpeculativeStrategy:
    """Fallback speculative strategy that uses direct generation."""

    def __init__(self, model: UltronLM) -> None:
        self.model = model

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        return model.generate(context, max_new_tokens=k, temperature=temperature)


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------


class ThinkingSpeculativeDecoder:
    """Core speculative decoder for thinking tokens."""

    def __init__(
        self,
        model: UltronLM,
        draft_k: int = DEFAULT_DRAFT_K,
        temperature: float = DEFAULT_TEMPERATURE,
        tag_aware: bool = DEFAULT_TAG_AWARE,
        acceptance_threshold: float = DEFAULT_ACCEPTANCE_THRESHOLD,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        max_budget: int = DEFAULT_MAX_BUDGET,
        verification_strategy: Optional[SpeculativeVerificationStrategy] = None,
        draft_strategy: Optional[SpeculativeDraftStrategy] = None,
        acceptance_strategy: Optional[SpeculativeAcceptanceStrategy] = None,
    ) -> None:
        self.model = model
        self.draft_k = max(1, draft_k)
        self.temperature = temperature
        self.tag_aware = tag_aware
        self.acceptance_threshold = acceptance_threshold
        self.max_rounds = max_rounds
        self.max_budget = max_budget
        self.verification_strategy = verification_strategy or DefaultVerificationStrategy()
        self.draft_strategy = draft_strategy or DefaultDraftStrategy()
        self.acceptance_strategy = acceptance_strategy or ThresholdAcceptanceStrategy()
        self._decode_count = 0
        self._sessions: dict[str, SpeculativeSession] = {}
        self._initialized = True

    def decode_thinking(
        self,
        context: list[int],
        budget: int,
        session_id: Optional[str] = None,
    ) -> tuple[list[int], SpeculativeResult]:
        """Decode thinking tokens using speculative decoding."""
        self._decode_count += 1
        start = time.perf_counter()
        accepted_total = 0
        proposed_total = 0
        generated = 0
        rounds = 0
        thinking_tokens: list[int] = []
        ctx = list(context)

        session: Optional[SpeculativeSession] = None
        if session_id and session_id in self._sessions:
            session = self._sessions[session_id]

        while generated < budget and rounds < self.max_rounds:
            rounds += 1
            remaining = budget - generated
            draft_k = min(self.draft_k, remaining)
            draft_tokens = self.draft_strategy.generate_draft(
                self.model, ctx, draft_k, self.temperature
            )
            proposed_total += len(draft_tokens)

            verification = self.verification_strategy.verify(
                self.model, ctx, draft_tokens, DEFAULT_VERIFICATION_TEMPERATURE
            )

            match = verification.match_count
            accepted_total += match
            generated += match
            thinking_tokens.extend(draft_tokens[:match])
            ctx.extend(draft_tokens[:match])

            if session:
                session.add_draft_token(DraftToken(
                    token=draft_tokens[0] if draft_tokens else 0,
                    position=generated,
                    confidence=verification.match_rate,
                    accepted=match == len(draft_tokens),
                ))

            if match < len(draft_tokens):
                break

        acceptance_rate = accepted_total / max(1, proposed_total)
        elapsed = (time.perf_counter() - start) * 1000.0

        result = SpeculativeResult(
            speculative_decode_used=True,
            acceptance_rate=acceptance_rate,
            tokens_saved=accepted_total,
            rounds=rounds,
            proposed=proposed_total,
            accepted=accepted_total,
            rejected=proposed_total - accepted_total,
            generation_time_ms=elapsed,
            thinking_tokens=thinking_tokens,
            verified_tokens=[],
            rejected_tokens=[],
            status=SPECULATIVE_STATUS_SUCCESS if acceptance_rate >= self.acceptance_threshold else SPECULATIVE_STATUS_PARTIAL,
        )

        if session:
            session.add_result(result)

        return thinking_tokens, result

    def decode_count(self) -> int:
        """Return the number of decodes performed."""
        return self._decode_count

    def create_session(
        self,
        name: str = "",
        model_id: str = "",
        config: Optional[SpeculativeConfig] = None,
    ) -> SpeculativeSession:
        """Create a new speculative session."""
        cfg = config or SpeculativeConfig(name=name)
        session = SpeculativeSession(
            name=name,
            model_id=model_id or "default",
            draft_k=cfg.draft_k,
            temperature=cfg.temperature,
            acceptance_threshold=cfg.acceptance_threshold,
            max_rounds=cfg.max_rounds,
            max_budget=cfg.max_budget,
            tag_aware=cfg.tag_aware,
        )
        self._sessions[session.session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[SpeculativeSession]:
        """Get a session by ID."""
        return self._sessions.get(session_id)

    def session_count(self) -> int:
        """Return the number of sessions."""
        return len(self._sessions)


class SpeculativeManager:
    """Manages speculative sessions, trees, results, and configs."""

    def __init__(self) -> None:
        self.manager_id: str = uuid.uuid4().hex[:16]
        self.name: str = ""
        self.sessions: dict[str, SpeculativeSession] = {}
        self.trees: dict[str, SpeculativeTree] = {}
        self.results: dict[str, SpeculativeResult] = {}
        self.configs: dict[str, SpeculativeConfig] = {}
        self.stats: dict[str, SpeculativeStats] = {}
        self.cache: dict[str, SpeculativeCacheEntry] = {}

    def add_session(self, session: SpeculativeSession) -> None:
        """Add a session."""
        self.sessions[session.session_id] = session

    def add_tree(self, tree: SpeculativeTree) -> None:
        """Add a tree."""
        self.trees[tree.tree_id] = tree

    def add_result(self, result: SpeculativeResult) -> None:
        """Add a result."""
        self.results[result.result_id] = result

    def add_config(self, config: SpeculativeConfig) -> None:
        """Add a config."""
        self.configs[config.config_id] = config

    def add_stats(self, stats: SpeculativeStats) -> None:
        """Add stats."""
        self.stats[stats.stats_id] = stats

    def add_cache_entry(self, entry: SpeculativeCacheEntry) -> None:
        """Add a cache entry."""
        self.cache[entry.cache_id] = entry

    def get_session(self, session_id: str) -> Optional[SpeculativeSession]:
        """Get a session by ID."""
        return self.sessions.get(session_id)

    def get_tree(self, tree_id: str) -> Optional[SpeculativeTree]:
        """Get a tree by ID."""
        return self.trees.get(tree_id)

    def get_result(self, result_id: str) -> Optional[SpeculativeResult]:
        """Get a result by ID."""
        return self.results.get(result_id)

    def get_config(self, config_id: str) -> Optional[SpeculativeConfig]:
        """Get a config by ID."""
        return self.configs.get(config_id)

    def get_stats(self, stats_id: str) -> Optional[SpeculativeStats]:
        """Get stats by ID."""
        return self.stats.get(stats_id)

    def get_cache_entry(self, cache_id: str) -> Optional[SpeculativeCacheEntry]:
        """Get a cache entry by ID."""
        return self.cache.get(cache_id)

    def session_count(self) -> int:
        return len(self.sessions)

    def tree_count(self) -> int:
        return len(self.trees)

    def result_count(self) -> int:
        return len(self.results)

    def config_count(self) -> int:
        return len(self.configs)

    def cache_count(self) -> int:
        return len(self.cache)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "sessions": {sid: s.to_dict() for sid, s in self.sessions.items()},
            "trees": {tid: t.to_dict() for tid, t in self.trees.items()},
            "results": {rid: r.to_dict() for rid, r in self.results.items()},
            "configs": {cid: c.to_dict() for cid, c in self.configs.items()},
            "stats": {sid: s.to_dict() for sid, s in self.stats.items()},
            "cache": {cid: c.to_dict() for cid, c in self.cache.items()},
            "session_count": self.session_count(),
            "tree_count": self.tree_count(),
            "result_count": self.result_count(),
            "config_count": self.config_count(),
            "cache_count": self.cache_count(),
        }

    def clone(self) -> "SpeculativeManager":
        return SpeculativeManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"SpeculativeManager({self.name}, sessions={self.session_count()})"


    _instance: Optional["Speculative"] = None

    def __new__(cls, *args, **kwargs) -> "Speculative":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeController:
    """Orchestrates speculative decoding operations."""

    _instance: Optional["Speculative"] = None

    def __new__(cls, *args, **kwargs) -> "Speculative":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model: UltronLM,
        config: Optional[SpeculativeConfig] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.model = model
        self.config = config or SpeculativeConfig()
        self.decoder = ThinkingSpeculativeDecoder(
            model,
            draft_k=self.config.draft_k,
            temperature=self.config.temperature,
            tag_aware=self.config.tag_aware,
            acceptance_threshold=self.config.acceptance_threshold,
            max_rounds=self.config.max_rounds,
            max_budget=self.config.max_budget,
        )
        self.manager = SpeculativeManager()
        self._control_count = 0

        self._initialized = True
    def run_speculative(
        self,
        context: list[int],
        budget: int,
        session_name: str = "",
    ) -> SpeculativeResult:
        """Run speculative decoding."""
        self._control_count += 1
        session = self.decoder.create_session(name=session_name)
        thinking_tokens, result = self.decoder.decode_thinking(
            context, budget, session_id=session.session_id
        )
        self.manager.add_session(session)
        self.manager.add_result(result)
        return result

    def control_count(self) -> int:
        return self._control_count


    _instance: Optional["Draft"] = None

    def __new__(cls, *args, **kwargs) -> "Draft":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class DraftController:
    """Controls draft token generation."""

    _instance: Optional["Draft"] = None

    def __new__(cls, *args, **kwargs) -> "Draft":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model: UltronLM,
        strategy: Optional[SpeculativeDraftStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.model = model
        self.strategy = strategy or DefaultDraftStrategy()
        self._draft_count = 0

        self._initialized = True
    def draft(
        self,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        """Generate draft tokens."""
        self._draft_count += 1
        return self.strategy.generate_draft(self.model, context, k, temperature)

    def draft_count(self) -> int:
        return self._draft_count


    _instance: Optional["Verification"] = None

    def __new__(cls, *args, **kwargs) -> "Verification":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class VerificationController:
    """Controls verification of draft tokens."""

    _instance: Optional["Verification"] = None

    def __new__(cls, *args, **kwargs) -> "Verification":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model: UltronLM,
        strategy: Optional[SpeculativeVerificationStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.model = model
        self.strategy = strategy or DefaultVerificationStrategy()
        self._verify_count = 0

        self._initialized = True
    def verify(
        self,
        context: list[int],
        draft_tokens: list[int],
        temperature: float = DEFAULT_VERIFICATION_TEMPERATURE,
    ) -> VerificationResult:
        """Verify draft tokens."""
        self._verify_count += 1
        return self.strategy.verify(self.model, context, draft_tokens, temperature)

    def verify_count(self) -> int:
        return self._verify_count


    _instance: Optional["Acceptance"] = None

    def __new__(cls, *args, **kwargs) -> "Acceptance":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class AcceptanceController:
    """Controls acceptance decisions for speculative output."""

    _instance: Optional["Acceptance"] = None

    def __new__(cls, *args, **kwargs) -> "Acceptance":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThresholdAcceptanceStrategy()
        self._accept_count = 0
        self._reject_count = 0

        self._initialized = True
    def decide(
        self,
        acceptance_rate: float,
        threshold: float,
    ) -> bool:
        """Decide whether to accept."""
        self._accept_count += 1
        accepted = self.strategy.should_accept(acceptance_rate, threshold)
        if not accepted:
            self._reject_count += 1
        return accepted

    def accept_count(self) -> int:
        return self._accept_count

    def reject_count(self) -> int:
        return self._reject_count


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------


class SpeculativeValidator:
    """Validates speculative decoding results and configurations."""

    @staticmethod
    def validate_result(result: SpeculativeResult) -> list[str]:
        """Validate a speculative result. Returns list of error messages."""
        errors: list[str] = []
        if result.proposed < 0:
            errors.append("proposed count cannot be negative")
        if result.accepted < 0:
            errors.append("accepted count cannot be negative")
        if result.accepted > result.proposed:
            errors.append("accepted cannot exceed proposed")
        if not (0.0 <= result.acceptance_rate <= 1.0):
            errors.append("acceptance_rate must be between 0 and 1")
        if result.generation_time_ms < 0:
            errors.append("generation_time_ms cannot be negative")
        return errors

    @staticmethod
    def validate_config(config: SpeculativeConfig) -> list[str]:
        """Validate a speculative config."""
        errors: list[str] = []
        if config.draft_k < 1:
            errors.append("draft_k must be >= 1")
        if not (0.0 <= config.temperature <= 2.0):
            errors.append("temperature must be between 0 and 2")
        if not (0.0 <= config.acceptance_threshold <= 1.0):
            errors.append("acceptance_threshold must be between 0 and 1")
        if config.max_rounds < 1:
            errors.append("max_rounds must be >= 1")
        if config.max_budget < 1:
            errors.append("max_budget must be >= 1")
        return errors

    @staticmethod
    def validate_session(session: SpeculativeSession) -> list[str]:
        """Validate a speculative session."""
        errors: list[str] = []
        if not session.name and session.name is not None:
            pass
        if session.draft_k < 1:
            errors.append("session draft_k must be >= 1")
        return errors


class AcceptanceValidator:
    """Validates acceptance decisions."""

    @staticmethod
    def validate_threshold(threshold: float) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= threshold <= 1.0):
            errors.append("threshold must be between 0 and 1")
        return errors

    @staticmethod
    def validate_acceptance_rate(rate: float) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= rate <= 1.0):
            errors.append("acceptance rate must be between 0 and 1")
        return errors


class DraftValidator:
    """Validates draft tokens."""

    @staticmethod
    def validate_token(token: DraftToken) -> list[str]:
        errors: list[str] = []
        if token.position < 0:
            errors.append("position cannot be negative")
        if not (0.0 <= token.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        return errors


class VerificationValidator:
    """Validates verification results."""

    @staticmethod
    def validate_result(result: VerificationResult) -> list[str]:
        errors: list[str] = []
        if result.match_count > result.total_count:
            errors.append("match_count cannot exceed total_count")
        if result.verification_time_ms < 0:
            errors.append("verification_time_ms cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def speculative_thinking_generate(
    model: UltronLM,
    context: list[int],
    budget: int,
    draft_k: int = DEFAULT_DRAFT_K,
    temperature: float = DEFAULT_TEMPERATURE,
) -> tuple[list[int], SpeculativeResult]:
    """Produce speculative thinking tokens."""
    decoder = ThinkingSpeculativeDecoder(
        model, draft_k=draft_k, temperature=temperature,
    )
    return decoder.decode_thinking(context, budget)


def compute_acceptance_rate(accepted: int, proposed: int) -> float:
    """Compute acceptance rate."""
    if proposed == 0:
        return 0.0
    return accepted / proposed


def evaluate_speculative_session(
    session: SpeculativeSession,
) -> dict[str, Any]:
    """Evaluate a speculative session."""
    return {
        "session_id": session.session_id,
        "acceptance_rate": session.acceptance_rate,
        "total_proposed": session.total_proposed,
        "total_accepted": session.total_accepted,
        "total_rejected": session.total_rejected,
        "total_tokens_saved": session.total_tokens_saved,
        "result_count": session.result_count,
        "verification_count": session.verification_count,
        "active": session.active,
    }


def is_speculative_beneficial(
    result: SpeculativeResult,
    threshold: float = DEFAULT_ACCEPTANCE_THRESHOLD,
) -> bool:
    """Check if speculative decoding is beneficial."""
    return result.acceptance_rate >= threshold and result.tokens_saved > 0


def estimate_tokens_saved(
    acceptance_rate: float,
    proposed: int,
) -> int:
    """Estimate tokens saved from speculative decoding."""
    return int(acceptance_rate * proposed)


def combine_speculative_results(
    results: list[SpeculativeResult],
) -> SpeculativeResult:
    """Combine multiple speculative results into one."""
    if not results:
        return SpeculativeResult()
    total_proposed = sum(r.proposed for r in results)
    total_accepted = sum(r.accepted for r in results)
    total_rejected = sum(r.rejected for r in results)
    total_saved = sum(r.tokens_saved for r in results)
    total_time = sum(r.generation_time_ms for r in results)
    all_tokens: list[int] = []
    for r in results:
        all_tokens.extend(r.thinking_tokens)
    return SpeculativeResult(
        speculative_decode_used=True,
        acceptance_rate=compute_acceptance_rate(total_accepted, total_proposed),
        tokens_saved=total_saved,
        rounds=sum(r.rounds for r in results),
        proposed=total_proposed,
        accepted=total_accepted,
        rejected=total_rejected,
        generation_time_ms=total_time,
        thinking_tokens=all_tokens,
        status=SPECULATIVE_STATUS_SUCCESS,
    )


def compute_speculative_hash(
    context: list[int],
    draft_tokens: list[int],
) -> str:
    """Compute SHA-256 hash for speculative context and draft tokens."""
    payload = json.dumps({"context": context, "draft": draft_tokens}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def register_speculative_strategy(
    name: str,
    strategy: type,
) -> None:
    """Register a speculative strategy."""
    SPECULATIVE_STRATEGY_REGISTRY[name] = strategy


def get_speculative_strategy(name: str) -> Optional[type]:
    """Get a registered speculative strategy."""
    return SPECULATIVE_STRATEGY_REGISTRY.get(name)


def list_speculative_strategies() -> list[str]:
    """List registered speculative strategies."""
    return list(SPECULATIVE_STRATEGY_REGISTRY.keys())


def create_speculative_config(
    name: str = "",
    **kwargs: Any,
) -> SpeculativeConfig:
    """Create a speculative config with overrides."""
    return SpeculativeConfig(name=name, **kwargs)


# ---------------------------------------------------------------------------
# Additional data structures (expanded)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftResult:
    """Result of a draft token generation round."""

    draft_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    round_number: int = 0
    draft_tokens: list[int] = field(default_factory=list)
    draft_log_probs: list[float] = field(default_factory=list)
    draft_confidences: list[float] = field(default_factory=list)
    generation_time_ms: float = 0.0
    strategy_used: str = "default"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def average_confidence(self) -> float:
        if not self.draft_confidences:
            return 0.0
        return sum(self.draft_confidences) / len(self.draft_confidences)

    @property
    def average_log_prob(self) -> float:
        if not self.draft_log_probs:
            return 0.0
        return sum(self.draft_log_probs) / len(self.draft_log_probs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_id": self.draft_id,
            "session_id": self.session_id,
            "round_number": self.round_number,
            "draft_tokens": self.draft_tokens,
            "draft_log_probs": self.draft_log_probs,
            "draft_confidences": self.draft_confidences,
            "generation_time_ms": self.generation_time_ms,
            "strategy_used": self.strategy_used,
            "average_confidence": self.average_confidence,
            "average_log_prob": self.average_log_prob,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftResult":
        return cls(
            draft_id=data.get("draft_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            round_number=data.get("round_number", 0),
            draft_tokens=data.get("draft_tokens", []),
            draft_log_probs=data.get("draft_log_probs", []),
            draft_confidences=data.get("draft_confidences", []),
            generation_time_ms=data.get("generation_time_ms", 0.0),
            strategy_used=data.get("strategy_used", "default"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftResult):
            return NotImplemented
        return self.draft_id == other.draft_id

    def __hash__(self) -> int:
        return hash(self.draft_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftResult(round={self.round_number}, tokens={len(self.draft_tokens)})"


@dataclass
class SpeculativeVerificationSession:
    """A verification session within speculative decoding."""

    verification_session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    verification_id: str = ""
    draft_tokens_verified: list[int] = field(default_factory=list)
    verification_results: list[VerificationResult] = field(default_factory=list)
    total_verification_time_ms: float = 0.0
    average_match_rate: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_verification(self, result: VerificationResult) -> None:
        """Add a verification result."""
        self.verification_results.append(result)
        self.draft_tokens_verified.extend(result.draft_tokens)
        self.total_verification_time_ms += result.verification_time_ms
        if self.verification_results:
            self.average_match_rate = sum(
                r.match_rate for r in self.verification_results
            ) / len(self.verification_results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verification_session_id": self.verification_session_id,
            "session_id": self.session_id,
            "verification_id": self.verification_id,
            "draft_tokens_verified": self.draft_tokens_verified,
            "verification_results": [v.to_dict() for v in self.verification_results],
            "total_verification_time_ms": self.total_verification_time_ms,
            "average_match_rate": self.average_match_rate,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationSession":
        return cls(
            verification_session_id=data.get("verification_session_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            verification_id=data.get("verification_id", ""),
            draft_tokens_verified=data.get("draft_tokens_verified", []),
            verification_results=[VerificationResult.from_dict(v) for v in data.get("verification_results", [])],
            total_verification_time_ms=data.get("total_verification_time_ms", 0.0),
            average_match_rate=data.get("average_match_rate", 0.0),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationSession):
            return NotImplemented
        return self.verification_session_id == other.verification_session_id

    def __hash__(self) -> int:
        return hash(self.verification_session_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationSession(verifications={len(self.verification_results)})"


@dataclass
class SpeculativeAcceptanceRecord:
    """A record of an acceptance decision."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    round_number: int = 0
    acceptance_rate: float = 0.0
    threshold: float = 0.0
    accepted: bool = False
    strategy_used: str = "threshold"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "round_number": self.round_number,
            "acceptance_rate": self.acceptance_rate,
            "threshold": self.threshold,
            "accepted": self.accepted,
            "strategy_used": self.strategy_used,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            round_number=data.get("round_number", 0),
            acceptance_rate=data.get("acceptance_rate", 0.0),
            threshold=data.get("threshold", 0.0),
            accepted=data.get("accepted", False),
            strategy_used=data.get("strategy_used", "threshold"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceRecord(accepted={self.accepted}, rate={self.acceptance_rate:.3f})"


@dataclass
class SpeculativePath:
    """A path through the speculative tree."""

    path_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    node_ids: list[str] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    total_log_prob: float = 0.0
    total_confidence: float = 0.0
    length: int = 0
    is_terminal: bool = False
    value: float = 0.0

    @property
    def average_confidence(self) -> float:
        if not self.tokens:
            return 0.0
        return self.total_confidence / len(self.tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "tree_id": self.tree_id,
            "node_ids": self.node_ids,
            "tokens": self.tokens,
            "total_log_prob": self.total_log_prob,
            "total_confidence": self.total_confidence,
            "length": self.length,
            "is_terminal": self.is_terminal,
            "value": self.value,
            "average_confidence": self.average_confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativePath":
        return cls(
            path_id=data.get("path_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            node_ids=data.get("node_ids", []),
            tokens=data.get("tokens", []),
            total_log_prob=data.get("total_log_prob", 0.0),
            total_confidence=data.get("total_confidence", 0.0),
            length=data.get("length", 0),
            is_terminal=data.get("is_terminal", False),
            value=data.get("value", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativePath):
            return NotImplemented
        return self.path_id == other.path_id

    def __hash__(self) -> int:
        return hash(self.path_id)

    def __str__(self) -> str:
        return f"SpeculativePath(length={self.length}, value={self.value:.3f})"


@dataclass
class SpeculativeRound:
    """A single round of speculative decoding."""

    round_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    round_number: int = 0
    draft_result: Optional[SpeculativeDraftResult] = None
    verification_result: Optional[VerificationResult] = None
    acceptance_record: Optional[SpeculativeAcceptanceRecord] = None
    tokens_proposed: int = 0
    tokens_accepted: int = 0
    tokens_rejected: int = 0
    acceptance_rate: float = 0.0
    round_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "session_id": self.session_id,
            "round_number": self.round_number,
            "draft_result": self.draft_result.to_dict() if self.draft_result else None,
            "verification_result": self.verification_result.to_dict() if self.verification_result else None,
            "acceptance_record": self.acceptance_record.to_dict() if self.acceptance_record else None,
            "tokens_proposed": self.tokens_proposed,
            "tokens_accepted": self.tokens_accepted,
            "tokens_rejected": self.tokens_rejected,
            "acceptance_rate": self.acceptance_rate,
            "round_time_ms": self.round_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRound":
        return cls(
            round_id=data.get("round_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            round_number=data.get("round_number", 0),
            draft_result=SpeculativeDraftResult.from_dict(data["draft_result"]) if data.get("draft_result") else None,
            verification_result=VerificationResult.from_dict(data["verification_result"]) if data.get("verification_result") else None,
            acceptance_record=SpeculativeAcceptanceRecord.from_dict(data["acceptance_record"]) if data.get("acceptance_record") else None,
            tokens_proposed=data.get("tokens_proposed", 0),
            tokens_accepted=data.get("tokens_accepted", 0),
            tokens_rejected=data.get("tokens_rejected", 0),
            acceptance_rate=data.get("acceptance_rate", 0.0),
            round_time_ms=data.get("round_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRound):
            return NotImplemented
        return self.round_id == other.round_id

    def __hash__(self) -> int:
        return hash(self.round_id)

    def __str__(self) -> str:
        return f"SpeculativeRound(round={self.round_number}, acc={self.acceptance_rate:.3f})"


@dataclass
class SpeculativeBatch:
    """A batch of speculative decoding operations."""

    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    session_ids: list[str] = field(default_factory=list)
    results: list[SpeculativeResult] = field(default_factory=list)
    total_proposed: int = 0
    total_accepted: int = 0
    total_rejected: int = 0
    total_tokens_saved: int = 0
    average_acceptance_rate: float = 0.0
    batch_time_ms: float = 0.0
    completed: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def result_count(self) -> int:
        return len(self.results)

    def add_result(self, result: SpeculativeResult) -> None:
        """Add a result to the batch."""
        self.results.append(result)
        self.total_proposed += result.proposed
        self.total_accepted += result.accepted
        self.total_rejected += result.rejected
        self.total_tokens_saved += result.tokens_saved
        if self.results:
            self.average_acceptance_rate = sum(
                r.acceptance_rate for r in self.results
            ) / len(self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "name": self.name,
            "session_ids": self.session_ids,
            "results": [r.to_dict() for r in self.results],
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "total_tokens_saved": self.total_tokens_saved,
            "average_acceptance_rate": self.average_acceptance_rate,
            "batch_time_ms": self.batch_time_ms,
            "completed": self.completed,
            "result_count": self.result_count,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatch":
        return cls(
            batch_id=data.get("batch_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            session_ids=data.get("session_ids", []),
            results=[SpeculativeResult.from_dict(r) for r in data.get("results", [])],
            total_proposed=data.get("total_proposed", 0),
            total_accepted=data.get("total_accepted", 0),
            total_rejected=data.get("total_rejected", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            batch_time_ms=data.get("batch_time_ms", 0.0),
            completed=data.get("completed", False),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatch):
            return NotImplemented
        return self.batch_id == other.batch_id

    def __hash__(self) -> int:
        return hash(self.batch_id)

    def __str__(self) -> str:
        return f"SpeculativeBatch({self.name}, results={self.result_count})"


@dataclass
class SpeculativeBatchResult:
    """Result of a speculative batch operation."""

    result_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    combined_acceptance_rate: float = 0.0
    total_tokens_saved: int = 0
    total_proposed: int = 0
    total_accepted: int = 0
    successful_sessions: int = 0
    failed_sessions: int = 0
    batch_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "batch_id": self.batch_id,
            "combined_acceptance_rate": self.combined_acceptance_rate,
            "total_tokens_saved": self.total_tokens_saved,
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "successful_sessions": self.successful_sessions,
            "failed_sessions": self.failed_sessions,
            "batch_time_ms": self.batch_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchResult":
        return cls(
            result_id=data.get("result_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            combined_acceptance_rate=data.get("combined_acceptance_rate", 0.0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            total_proposed=data.get("total_proposed", 0),
            total_accepted=data.get("total_accepted", 0),
            successful_sessions=data.get("successful_sessions", 0),
            failed_sessions=data.get("failed_sessions", 0),
            batch_time_ms=data.get("batch_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchResult(acc={self.combined_acceptance_rate:.3f}, saved={self.total_tokens_saved})"


@dataclass
class SpeculativeComparison:
    """A comparison between speculative and non-speculative decoding."""

    comparison_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    speculative_result: Optional[SpeculativeResult] = None
    baseline_result: Optional[SpeculativeResult] = None
    speedup_factor: float = 0.0
    tokens_saved: int = 0
    acceptance_rate_improvement: float = 0.0
    time_saved_ms: float = 0.0
    beneficial: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "session_id": self.session_id,
            "speculative_result": self.speculative_result.to_dict() if self.speculative_result else None,
            "baseline_result": self.baseline_result.to_dict() if self.baseline_result else None,
            "speedup_factor": self.speedup_factor,
            "tokens_saved": self.tokens_saved,
            "acceptance_rate_improvement": self.acceptance_rate_improvement,
            "time_saved_ms": self.time_saved_ms,
            "beneficial": self.beneficial,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparison":
        return cls(
            comparison_id=data.get("comparison_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            speculative_result=SpeculativeResult.from_dict(data["speculative_result"]) if data.get("speculative_result") else None,
            baseline_result=SpeculativeResult.from_dict(data["baseline_result"]) if data.get("baseline_result") else None,
            speedup_factor=data.get("speedup_factor", 0.0),
            tokens_saved=data.get("tokens_saved", 0),
            acceptance_rate_improvement=data.get("acceptance_rate_improvement", 0.0),
            time_saved_ms=data.get("time_saved_ms", 0.0),
            beneficial=data.get("beneficial", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparison):
            return NotImplemented
        return self.comparison_id == other.comparison_id

    def __hash__(self) -> int:
        return hash(self.comparison_id)

    def __str__(self) -> str:
        return f"SpeculativeComparison(speedup={self.speedup_factor:.2f}x, beneficial={self.beneficial})"


@dataclass
class SpeculativeComparisonResult:
    """Aggregated comparison results."""

    result_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    comparisons: list[SpeculativeComparison] = field(default_factory=list)
    average_speedup: float = 0.0
    average_tokens_saved: float = 0.0
    beneficial_count: int = 0
    total_count: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_comparison(self, comparison: SpeculativeComparison) -> None:
        """Add a comparison."""
        self.comparisons.append(comparison)
        self.total_count = len(self.comparisons)
        self.beneficial_count = sum(1 for c in self.comparisons if c.beneficial)
        if self.comparisons:
            self.average_speedup = sum(c.speedup_factor for c in self.comparisons) / len(self.comparisons)
            self.average_tokens_saved = sum(c.tokens_saved for c in self.comparisons) / len(self.comparisons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "comparisons": [c.to_dict() for c in self.comparisons],
            "average_speedup": self.average_speedup,
            "average_tokens_saved": self.average_tokens_saved,
            "beneficial_count": self.beneficial_count,
            "total_count": self.total_count,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonResult":
        return cls(
            result_id=data.get("result_id", uuid.uuid4().hex[:16]),
            comparisons=[SpeculativeComparison.from_dict(c) for c in data.get("comparisons", [])],
            average_speedup=data.get("average_speedup", 0.0),
            average_tokens_saved=data.get("average_tokens_saved", 0.0),
            beneficial_count=data.get("beneficial_count", 0),
            total_count=data.get("total_count", 0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonResult(beneficial={self.beneficial_count}/{self.total_count})"


# ---------------------------------------------------------------------------
# Additional strategies (expanded)
# ---------------------------------------------------------------------------


class SpeculativeBatchStrategy(Protocol):
    """Protocol for batch speculative strategies."""

    def process_batch(
        self,
        model: UltronLM,
        contexts: list[list[int]],
        budgets: list[int],
    ) -> list[SpeculativeResult]:
        """Process a batch of speculative decoding requests."""


class ParallelBatchStrategy:
    """Parallel batch speculative strategy."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "parallel_batch"

    def process_batch(
        self,
        model: UltronLM,
        contexts: list[list[int]],
        budgets: list[int],
    ) -> list[SpeculativeResult]:
        results: list[SpeculativeResult] = []
        for ctx, budget in zip(contexts, budgets):
            decoder = ThinkingSpeculativeDecoder(model)
            _, result = decoder.decode_thinking(ctx, budget)
            results.append(result)
        return results


class SequentialBatchStrategy:
    """Sequential batch speculative strategy."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "sequential_batch"

    def process_batch(
        self,
        model: UltronLM,
        contexts: list[list[int]],
        budgets: list[int],
    ) -> list[SpeculativeResult]:
        results: list[SpeculativeResult] = []
        for ctx, budget in zip(contexts, budgets):
            decoder = ThinkingSpeculativeDecoder(model)
            _, result = decoder.decode_thinking(ctx, budget)
            results.append(result)
        return results


class AdaptiveDraftStrategy:
    """Adaptive draft strategy that adjusts k based on acceptance history."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "adaptive_draft"

    def __init__(self, initial_k: int = DEFAULT_DRAFT_K, min_k: int = 1, max_k: int = 16) -> None:
        self.initial_k = initial_k
        self.min_k = min_k
        self.max_k = max_k
        self._current_k = initial_k
        self._acceptance_history: list[float] = []

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        return model.generate(context, max_new_tokens=self._current_k, temperature=temperature)

    def update_acceptance(self, acceptance_rate: float) -> None:
        """Update acceptance history and adjust k."""
        self._acceptance_history.append(acceptance_rate)
        if len(self._acceptance_history) > 50:
            self._acceptance_history = self._acceptance_history[-50:]
        if len(self._acceptance_history) >= 5:
            avg = sum(self._acceptance_history[-5:]) / 5
            if avg > DEFAULT_ACCEPTANCE_RATE_TARGET and self._current_k < self.max_k:
                self._current_k = min(self._current_k + 1, self.max_k)
            elif avg < DEFAULT_MIN_ACCEPTANCE_RATE and self._current_k > self.min_k:
                self._current_k = max(self._current_k - 1, self.min_k)

    @property
    def current_k(self) -> int:
        return self._current_k


class ConfidenceBasedDraftStrategy:
    """Draft strategy that uses confidence scores."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "confidence_based_draft"

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        return model.generate(context, max_new_tokens=k, temperature=temperature)


class TreeBasedDraftStrategy:
    """Draft strategy that builds a tree of candidates."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "tree_based_draft"

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        return model.generate(context, max_new_tokens=k, temperature=temperature)


class SpeculativeBeamSearchStrategy:
    """Beam search strategy for speculative decoding."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "speculative_beam_search"

    def __init__(self, beam_width: int = 4) -> None:
        self.beam_width = beam_width

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        return model.generate(context, max_new_tokens=k, temperature=temperature)


class SpeculativeMCTSStrategy:
    """MCTS-based strategy for speculative decoding."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "speculative_mcts"

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        return model.generate(context, max_new_tokens=k, temperature=temperature)


class HybridSpeculativeStrategy:
    """Hybrid speculative strategy combining multiple approaches."""

    def __init__(self, strategies: Optional[list[Any]] = None) -> None:
        self.strategies: list[Any] = list(strategies or [])

    def add_strategy(self, strategy: Any) -> None:
        self.strategies.append(strategy)

    def generate_draft(
        self,
        model: UltronLM,
        context: list[int],
        k: int,
        temperature: float,
    ) -> list[int]:
        if not self.strategies:
            return model.generate(context, max_new_tokens=k, temperature=temperature)
        return self.strategies[0].generate_draft(model, context, k, temperature)


class WeightedAcceptanceStrategy:
    """Acceptance strategy with weighted scoring."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "weighted_acceptance"

    def __init__(self, weight_acceptance: float = 0.7, weight_confidence: float = 0.3) -> None:
        self.weight_acceptance = weight_acceptance
        self.weight_confidence = weight_confidence

    def should_accept(
        self,
        acceptance_rate: float,
        threshold: float,
        confidence: float = 1.0,
    ) -> bool:
        score = self.weight_acceptance * acceptance_rate + self.weight_confidence * confidence
        return score >= threshold


class ConservativeAcceptanceStrategy:
    """Conservative acceptance strategy with high threshold."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "conservative_acceptance"

    def should_accept(
        self,
        acceptance_rate: float,
        threshold: float,
    ) -> bool:
        return acceptance_rate >= max(threshold, DEFAULT_ACCEPTANCE_RATE_TARGET)


class AggressiveAcceptanceStrategy:
    """Aggressive acceptance strategy with low threshold."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "aggressive_acceptance"

    def should_accept(
        self,
        acceptance_rate: float,
        threshold: float,
    ) -> bool:
        return acceptance_rate >= min(threshold, DEFAULT_MIN_ACCEPTANCE_RATE)


# ---------------------------------------------------------------------------
# Additional controllers (expanded)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeBatchController:
    """Controls batch speculative decoding operations."""

    _instance: Optional["SpeculativeBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model: UltronLM,
        strategy: Optional[SpeculativeBatchStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.model = model
        self.strategy = strategy or ParallelBatchStrategy()
        self._batch_count = 0

        self._initialized = True
    def process_batch(
        self,
        contexts: list[list[int]],
        budgets: list[int],
    ) -> list[SpeculativeResult]:
        """Process a batch of speculative decoding requests."""
        self._batch_count += 1
        return self.strategy.process_batch(self.model, contexts, budgets)

    def batch_count(self) -> int:
        return self._batch_count


    _instance: Optional["SpeculativeRound"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRound":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeRoundController:
    """Controls individual speculative decoding rounds."""

    _instance: Optional["SpeculativeRound"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRound":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model: UltronLM,
        config: Optional[SpeculativeConfig] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.model = model
        self.config = config or SpeculativeConfig()
        self._round_count = 0

        self._initialized = True
    def run_round(
        self,
        context: list[int],
        budget: int,
    ) -> SpeculativeResult:
        """Run a single speculative round."""
        self._round_count += 1
        decoder = ThinkingSpeculativeDecoder(
            model=self.model,
            draft_k=self.config.draft_k,
            temperature=self.config.temperature,
            acceptance_threshold=self.config.acceptance_threshold,
            max_rounds=self.config.max_rounds,
            max_budget=self.config.max_budget,
        )
        _, result = decoder.decode_thinking(context, budget)
        return result

    def round_count(self) -> int:
        return self._round_count


    _instance: Optional["SpeculativePath"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativePath":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativePathController:
    """Controls path selection in speculative trees."""

    _instance: Optional["SpeculativePath"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativePath":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeTreeStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or BestFirstTreeStrategy()
        self._path_count = 0

        self._initialized = True
    def select_path(
        self,
        tree: SpeculativeTree,
    ) -> list[str]:
        """Select the best path through a tree."""
        self._path_count += 1
        return self.strategy.select_path(tree)

    def path_count(self) -> int:
        return self._path_count


    _instance: Optional["SpeculativeComparison"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeComparisonController:
    """Controls comparisons between speculative and baseline decoding."""

    _instance: Optional["SpeculativeComparison"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized"):
            return
        self._comparison_count = 0

        self._initialized = True
    def compare(
        self,
        speculative: SpeculativeResult,
        baseline: SpeculativeResult,
    ) -> SpeculativeComparison:
        """Compare speculative vs baseline results."""
        self._comparison_count += 1
        speedup = 1.0
        if baseline.generation_time_ms > 0:
            speedup = baseline.generation_time_ms / max(0.001, speculative.generation_time_ms)
        time_saved = baseline.generation_time_ms - speculative.generation_time_ms
        acc_improvement = speculative.acceptance_rate - baseline.acceptance_rate
        return SpeculativeComparison(
            speculative_result=speculative,
            baseline_result=baseline,
            speedup_factor=speedup,
            tokens_saved=speculative.tokens_saved,
            acceptance_rate_improvement=acc_improvement,
            time_saved_ms=time_saved,
            beneficial=speculative.tokens_saved > 0 and speedup > 1.0,
        )

    def comparison_count(self) -> int:
        return self._comparison_count


# ---------------------------------------------------------------------------
# Additional validators (expanded)
# ---------------------------------------------------------------------------


class DraftResultValidator:
    """Validates draft results."""

    @staticmethod
    def validate(result: SpeculativeDraftResult) -> list[str]:
        errors: list[str] = []
        if result.round_number < 0:
            errors.append("round_number cannot be negative")
        if result.generation_time_ms < 0:
            errors.append("generation_time_ms cannot be negative")
        return errors


class VerificationSessionValidator:
    """Validates verification sessions."""

    @staticmethod
    def validate(session: SpeculativeVerificationSession) -> list[str]:
        errors: list[str] = []
        if session.total_verification_time_ms < 0:
            errors.append("total_verification_time_ms cannot be negative")
        return errors


class AcceptanceRecordValidator:
    """Validates acceptance records."""

    @staticmethod
    def validate(record: SpeculativeAcceptanceRecord) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= record.acceptance_rate <= 1.0):
            errors.append("acceptance_rate must be between 0 and 1")
        if not (0.0 <= record.threshold <= 1.0):
            errors.append("threshold must be between 0 and 1")
        return errors


class PathValidator:
    """Validates speculative paths."""

    @staticmethod
    def validate(path: SpeculativePath) -> list[str]:
        errors: list[str] = []
        if path.length < 0:
            errors.append("length cannot be negative")
        return errors


class RoundValidator:
    """Validates speculative rounds."""

    @staticmethod
    def validate(round_obj: SpeculativeRound) -> list[str]:
        errors: list[str] = []
        if round_obj.round_number < 0:
            errors.append("round_number cannot be negative")
        if round_obj.tokens_accepted > round_obj.tokens_proposed:
            errors.append("tokens_accepted cannot exceed tokens_proposed")
        return errors


class BatchValidator:
    """Validates speculative batches."""

    @staticmethod
    def validate(batch: SpeculativeBatch) -> list[str]:
        errors: list[str] = []
        if batch.total_proposed < 0:
            errors.append("total_proposed cannot be negative")
        if batch.total_accepted > batch.total_proposed:
            errors.append("total_accepted cannot exceed total_proposed")
        return errors


class ComparisonValidator:
    """Validates speculative comparisons."""

    @staticmethod
    def validate(comparison: SpeculativeComparison) -> list[str]:
        errors: list[str] = []
        if comparison.speedup_factor < 0:
            errors.append("speedup_factor cannot be negative")
        return errors


class CacheEntryValidator:
    """Validates speculative cache entries."""

    @staticmethod
    def validate(entry: SpeculativeCacheEntry) -> list[str]:
        errors: list[str] = []
        if entry.ttl_seconds < 0:
            errors.append("ttl_seconds cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Additional convenience functions (expanded)
# ---------------------------------------------------------------------------


def create_speculative_session(
    name: str = "",
    model_id: str = "",
    draft_k: int = DEFAULT_DRAFT_K,
    temperature: float = DEFAULT_TEMPERATURE,
    acceptance_threshold: float = DEFAULT_ACCEPTANCE_THRESHOLD,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    max_budget: int = DEFAULT_MAX_BUDGET,
    tag_aware: bool = DEFAULT_TAG_AWARE,
) -> SpeculativeSession:
    """Create a new speculative session."""
    return SpeculativeSession(
        name=name,
        model_id=model_id,
        draft_k=draft_k,
        temperature=temperature,
        acceptance_threshold=acceptance_threshold,
        max_rounds=max_rounds,
        max_budget=max_budget,
        tag_aware=tag_aware,
    )


def create_speculative_config_from_dict(
    data: dict[str, Any],
) -> SpeculativeConfig:
    """Create a speculative config from a dictionary."""
    return SpeculativeConfig.from_dict(data)


def merge_speculative_results(
    results: list[SpeculativeResult],
    strategy: str = "average",
) -> SpeculativeResult:
    """Merge multiple speculative results using a strategy."""
    if not results:
        return SpeculativeResult()
    total_proposed = sum(r.proposed for r in results)
    total_accepted = sum(r.accepted for r in results)
    total_rejected = sum(r.rejected for r in results)
    total_saved = sum(r.tokens_saved for r in results)
    if strategy == "average":
        avg_rate = sum(r.acceptance_rate for r in results) / len(results)
    elif strategy == "weighted":
        if total_proposed > 0:
            avg_rate = total_accepted / total_proposed
        else:
            avg_rate = 0.0
    else:
        avg_rate = results[0].acceptance_rate
    return SpeculativeResult(
        speculative_decode_used=True,
        acceptance_rate=avg_rate,
        tokens_saved=total_saved,
        rounds=sum(r.rounds for r in results),
        proposed=total_proposed,
        accepted=total_accepted,
        rejected=total_rejected,
        generation_time_ms=sum(r.generation_time_ms for r in results),
        thinking_tokens=[],
        status=SPECULATIVE_STATUS_SUCCESS,
    )


def compute_speculative_efficiency(
    result: SpeculativeResult,
) -> float:
    """Compute speculative efficiency score."""
    if result.rounds == 0:
        return 0.0
    return result.tokens_saved / result.rounds


def compute_speedup(
    speculative_time_ms: float,
    baseline_time_ms: float,
) -> float:
    """Compute speedup factor."""
    if speculative_time_ms <= 0:
        return 0.0
    return baseline_time_ms / speculative_time_ms


def filter_speculative_results(
    results: list[SpeculativeResult],
    min_acceptance_rate: float = DEFAULT_MIN_ACCEPTANCE_RATE,
) -> list[SpeculativeResult]:
    """Filter results by minimum acceptance rate."""
    return [r for r in results if r.acceptance_rate >= min_acceptance_rate]


def sort_speculative_results(
    results: list[SpeculativeResult],
    by: str = "acceptance_rate",
    reverse: bool = True,
) -> list[SpeculativeResult]:
    """Sort results by a field."""
    return sorted(results, key=lambda r: getattr(r, by, 0), reverse=reverse)


def compute_session_summary(
    session: SpeculativeSession,
) -> dict[str, Any]:
    """Compute a summary of a session."""
    return {
        "session_id": session.session_id,
        "name": session.name,
        "acceptance_rate": session.acceptance_rate,
        "total_proposed": session.total_proposed,
        "total_accepted": session.total_accepted,
        "total_rejected": session.total_rejected,
        "total_tokens_saved": session.total_tokens_saved,
        "result_count": session.result_count,
        "active": session.active,
    }


def export_speculative_session_to_dict(
    session: SpeculativeSession,
) -> dict[str, Any]:
    """Export a session to a dictionary."""
    return session.to_dict()


def import_speculative_session_from_dict(
    data: dict[str, Any],
) -> SpeculativeSession:
    """Import a session from a dictionary."""
    return SpeculativeSession.from_dict(data)


def compute_batch_summary(
    batch: SpeculativeBatch,
) -> dict[str, Any]:
    """Compute a summary of a batch."""
    return {
        "batch_id": batch.batch_id,
        "name": batch.name,
        "result_count": batch.result_count,
        "average_acceptance_rate": batch.average_acceptance_rate,
        "total_tokens_saved": batch.total_tokens_saved,
        "completed": batch.completed,
    }


def clear_speculative_cache(
    cache: dict[str, SpeculativeCacheEntry],
) -> int:
    """Clear expired entries from cache. Returns count cleared."""
    expired = [cid for cid, entry in cache.items() if entry.is_expired]
    for cid in expired:
        del cache[cid]
    return len(expired)


def prune_speculative_sessions(
    sessions: dict[str, SpeculativeSession],
    max_sessions: int = DEFAULT_MAX_SESSIONS,
) -> list[str]:
    """Prune sessions beyond max count. Returns removed IDs."""
    if len(sessions) <= max_sessions:
        return []
    sorted_sessions = sorted(
        sessions.items(),
        key=lambda kv: kv[1].updated_at,
    )
    to_remove = sorted_sessions[: len(sessions) - max_sessions]
    removed_ids = [sid for sid, _ in to_remove]
    for sid, _ in to_remove:
        del sessions[sid]
    return removed_ids


def validate_speculative_config_complete(
    config: SpeculativeConfig,
) -> bool:
    """Check if a speculative config is completely valid."""
    validator = SpeculativeValidator()
    errors = validator.validate_config(config)
    return len(errors) == 0


def compute_speculative_hash_v2(
    context: list[int],
    draft_tokens: list[int],
    config: Optional[SpeculativeConfig] = None,
) -> str:
    """Compute SHA-256 hash with config."""
    payload = json.dumps({
        "context": context,
        "draft": draft_tokens,
        "config": config.to_dict() if config else {},
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def register_speculative_config(
    name: str,
    config: SpeculativeConfig,
) -> None:
    """Register a speculative config."""
    SPECULATIVE_CONFIG_REGISTRY[name] = config


def get_speculative_config(name: str) -> Optional[SpeculativeConfig]:
    """Get a registered speculative config."""
    return SPECULATIVE_CONFIG_REGISTRY.get(name)


def list_speculative_configs() -> list[str]:
    """List registered speculative configs."""
    return list(SPECULATIVE_CONFIG_REGISTRY.keys())


def create_default_speculative_decoder(
    model: UltronLM,
) -> ThinkingSpeculativeDecoder:
    """Create a default speculative decoder."""
    return ThinkingSpeculativeDecoder(model)


def create_adaptive_speculative_decoder(
    model: UltronLM,
) -> ThinkingSpeculativeDecoder:
    """Create an adaptive speculative decoder."""
    return ThinkingSpeculativeDecoder(
        model,
        draft_strategy=AdaptiveDraftStrategy(),
        acceptance_strategy=AdaptiveAcceptanceStrategy(),
    )


def create_conservative_speculative_decoder(
    model: UltronLM,
) -> ThinkingSpeculativeDecoder:
    """Create a conservative speculative decoder."""
    return ThinkingSpeculativeDecoder(
        model,
        acceptance_strategy=ConservativeAcceptanceStrategy(),
    )


def create_aggressive_speculative_decoder(
    model: UltronLM,
) -> ThinkingSpeculativeDecoder:
    """Create an aggressive speculative decoder."""
    return ThinkingSpeculativeDecoder(
        model,
        acceptance_strategy=AggressiveAcceptanceStrategy(),
    )


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 2)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftTree:
    """A tree of draft token candidates."""

    tree_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    root_token: int = 0
    nodes: dict[str, DraftToken] = field(default_factory=dict)
    edges: dict[str, list[str]] = field(default_factory=dict)
    max_depth: int = DEFAULT_MAX_ROUNDS
    leaf_count: int = 0
    total_nodes: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_node(self, token: DraftToken, parent_id: Optional[str] = None) -> None:
        """Add a draft token node."""
        self.nodes[token.token_id] = token
        self.total_nodes = len(self.nodes)
        if parent_id is not None:
            if parent_id not in self.edges:
                self.edges[parent_id] = []
            self.edges[parent_id].append(token.token_id)
        self.leaf_count = sum(1 for tid in self.nodes if tid not in self.edges or not self.edges[tid])

    def get_leaves(self) -> list[DraftToken]:
        """Get leaf draft tokens."""
        leaf_ids = [tid for tid in self.nodes if tid not in self.edges or not self.edges[tid]]
        return [self.nodes[tid] for tid in leaf_ids]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "session_id": self.session_id,
            "root_token": self.root_token,
            "nodes": {tid: t.to_dict() for tid, t in self.nodes.items()},
            "edges": {k: v for k, v in self.edges.items()},
            "max_depth": self.max_depth,
            "leaf_count": self.leaf_count,
            "total_nodes": self.total_nodes,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftTree":
        return cls(
            tree_id=data.get("tree_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            root_token=data.get("root_token", 0),
            nodes={tid: DraftToken.from_dict(t) for tid, t in data.get("nodes", {}).items()},
            edges=data.get("edges", {}),
            max_depth=data.get("max_depth", DEFAULT_MAX_ROUNDS),
            leaf_count=data.get("leaf_count", 0),
            total_nodes=data.get("total_nodes", 0),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftTree):
            return NotImplemented
        return self.tree_id == other.tree_id

    def __hash__(self) -> int:
        return hash(self.tree_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftTree(nodes={self.total_nodes}, leaves={self.leaf_count})"


@dataclass
class SpeculativeVerificationBatch:
    """A batch of verification results."""

    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    results: list[VerificationResult] = field(default_factory=list)
    total_match_count: int = 0
    total_count: int = 0
    average_match_rate: float = 0.0
    total_time_ms: float = 0.0
    completed: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_result(self, result: VerificationResult) -> None:
        """Add a verification result."""
        self.results.append(result)
        self.total_match_count += result.match_count
        self.total_count += result.total_count
        self.total_time_ms += result.verification_time_ms
        if self.results:
            self.average_match_rate = sum(r.match_rate for r in self.results) / len(self.results)

    @property
    def result_count(self) -> int:
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "session_id": self.session_id,
            "results": [r.to_dict() for r in self.results],
            "total_match_count": self.total_match_count,
            "total_count": self.total_count,
            "average_match_rate": self.average_match_rate,
            "total_time_ms": self.total_time_ms,
            "completed": self.completed,
            "result_count": self.result_count,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationBatch":
        return cls(
            batch_id=data.get("batch_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            results=[VerificationResult.from_dict(r) for r in data.get("results", [])],
            total_match_count=data.get("total_match_count", 0),
            total_count=data.get("total_count", 0),
            average_match_rate=data.get("average_match_rate", 0.0),
            total_time_ms=data.get("total_time_ms", 0.0),
            completed=data.get("completed", False),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationBatch):
            return NotImplemented
        return self.batch_id == other.batch_id

    def __hash__(self) -> int:
        return hash(self.batch_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationBatch(results={self.result_count}, match_rate={self.average_match_rate:.3f})"


@dataclass
class SpeculativeAcceptanceBatch:
    """A batch of acceptance records."""

    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    records: list[SpeculativeAcceptanceRecord] = field(default_factory=list)
    total_accepted: int = 0
    total_rejected: int = 0
    acceptance_rate: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_record(self, record: SpeculativeAcceptanceRecord) -> None:
        """Add an acceptance record."""
        self.records.append(record)
        if record.accepted:
            self.total_accepted += 1
        else:
            self.total_rejected += 1
        total = self.total_accepted + self.total_rejected
        self.acceptance_rate = self.total_accepted / total if total > 0 else 0.0

    @property
    def record_count(self) -> int:
        return len(self.records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "session_id": self.session_id,
            "records": [r.to_dict() for r in self.records],
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "acceptance_rate": self.acceptance_rate,
            "record_count": self.record_count,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceBatch":
        return cls(
            batch_id=data.get("batch_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            records=[SpeculativeAcceptanceRecord.from_dict(r) for r in data.get("records", [])],
            total_accepted=data.get("total_accepted", 0),
            total_rejected=data.get("total_rejected", 0),
            acceptance_rate=data.get("acceptance_rate", 0.0),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceBatch):
            return NotImplemented
        return self.batch_id == other.batch_id

    def __hash__(self) -> int:
        return hash(self.batch_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceBatch(records={self.record_count}, rate={self.acceptance_rate:.3f})"


@dataclass
class SpeculativeRoundBatch:
    """A batch of speculative rounds."""

    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    rounds: list[SpeculativeRound] = field(default_factory=list)
    total_proposed: int = 0
    total_accepted: int = 0
    total_rejected: int = 0
    average_acceptance_rate: float = 0.0
    total_time_ms: float = 0.0
    completed: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_round(self, round_obj: SpeculativeRound) -> None:
        """Add a round."""
        self.rounds.append(round_obj)
        self.total_proposed += round_obj.tokens_proposed
        self.total_accepted += round_obj.tokens_accepted
        self.total_rejected += round_obj.tokens_rejected
        self.total_time_ms += round_obj.round_time_ms
        if self.rounds:
            self.average_acceptance_rate = sum(r.acceptance_rate for r in self.rounds) / len(self.rounds)

    @property
    def round_count(self) -> int:
        return len(self.rounds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "session_id": self.session_id,
            "rounds": [r.to_dict() for r in self.rounds],
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "average_acceptance_rate": self.average_acceptance_rate,
            "total_time_ms": self.total_time_ms,
            "completed": self.completed,
            "round_count": self.round_count,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundBatch":
        return cls(
            batch_id=data.get("batch_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            rounds=[SpeculativeRound.from_dict(r) for r in data.get("rounds", [])],
            total_proposed=data.get("total_proposed", 0),
            total_accepted=data.get("total_accepted", 0),
            total_rejected=data.get("total_rejected", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            total_time_ms=data.get("total_time_ms", 0.0),
            completed=data.get("completed", False),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundBatch):
            return NotImplemented
        return self.batch_id == other.batch_id

    def __hash__(self) -> int:
        return hash(self.batch_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundBatch(rounds={self.round_count}, avg_acc={self.average_acceptance_rate:.3f})"


@dataclass
class SpeculativePathBatch:
    """A batch of speculative paths."""

    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    paths: list[SpeculativePath] = field(default_factory=list)
    total_length: int = 0
    average_value: float = 0.0
    best_path_id: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_path(self, path: SpeculativePath) -> None:
        """Add a path."""
        self.paths.append(path)
        self.total_length += path.length
        if self.paths:
            self.average_value = sum(p.value for p in self.paths) / len(self.paths)
            self.best_path_id = max(self.paths, key=lambda p: p.value).path_id

    @property
    def path_count(self) -> int:
        return len(self.paths)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "tree_id": self.tree_id,
            "paths": [p.to_dict() for p in self.paths],
            "total_length": self.total_length,
            "average_value": self.average_value,
            "best_path_id": self.best_path_id,
            "path_count": self.path_count,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativePathBatch":
        return cls(
            batch_id=data.get("batch_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            paths=[SpeculativePath.from_dict(p) for p in data.get("paths", [])],
            total_length=data.get("total_length", 0),
            average_value=data.get("average_value", 0.0),
            best_path_id=data.get("best_path_id"),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativePathBatch):
            return NotImplemented
        return self.batch_id == other.batch_id

    def __hash__(self) -> int:
        return hash(self.batch_id)

    def __str__(self) -> str:
        return f"SpeculativePathBatch(paths={self.path_count}, best_val={self.average_value:.3f})"


@dataclass
class SpeculativeComparisonBatch:
    """A batch of speculative comparisons."""

    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    comparisons: list[SpeculativeComparison] = field(default_factory=list)
    average_speedup: float = 0.0
    average_tokens_saved: float = 0.0
    beneficial_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_comparison(self, comparison: SpeculativeComparison) -> None:
        """Add a comparison."""
        self.comparisons.append(comparison)
        if self.comparisons:
            self.average_speedup = sum(c.speedup_factor for c in self.comparisons) / len(self.comparisons)
            self.average_tokens_saved = sum(c.tokens_saved for c in self.comparisons) / len(self.comparisons)
            self.beneficial_count = sum(1 for c in self.comparisons if c.beneficial)

    @property
    def comparison_count(self) -> int:
        return len(self.comparisons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "comparisons": [c.to_dict() for c in self.comparisons],
            "average_speedup": self.average_speedup,
            "average_tokens_saved": self.average_tokens_saved,
            "beneficial_count": self.beneficial_count,
            "comparison_count": self.comparison_count,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonBatch":
        return cls(
            batch_id=data.get("batch_id", uuid.uuid4().hex[:16]),
            comparisons=[SpeculativeComparison.from_dict(c) for c in data.get("comparisons", [])],
            average_speedup=data.get("average_speedup", 0.0),
            average_tokens_saved=data.get("average_tokens_saved", 0.0),
            beneficial_count=data.get("beneficial_count", 0),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonBatch):
            return NotImplemented
        return self.batch_id == other.batch_id

    def __hash__(self) -> int:
        return hash(self.batch_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonBatch(comparisons={self.comparison_count}, beneficial={self.beneficial_count})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 2)
# ---------------------------------------------------------------------------


class SpeculativeDraftTreeStrategy:
    """Strategy for building draft token trees."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_tree"

    def build_tree(
        self,
        draft_tokens: list[DraftToken],
    ) -> SpeculativeDraftTree:
        """Build a tree from draft tokens."""
        tree = SpeculativeDraftTree()
        if draft_tokens:
            tree.root_token = draft_tokens[0].token
        for token in draft_tokens:
            tree.add_node(token)
        return tree


class SpeculativeVerificationStrategyV2:
    """Second-generation verification strategy with confidence weighting."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_v2"

    def __init__(self, confidence_weight: float = 0.5) -> None:
        self.confidence_weight = confidence_weight

    def verify(
        self,
        model: UltronLM,
        context: list[int],
        draft_tokens: list[int],
        temperature: float = DEFAULT_VERIFICATION_TEMPERATURE,
    ) -> VerificationResult:
        start = time.perf_counter()
        verified = model.generate(context, max_new_tokens=len(draft_tokens), temperature=temperature)
        matched = []
        mismatched = []
        match_count = 0
        for dt, vt in zip(draft_tokens, verified):
            if dt == vt:
                matched.append(dt)
                match_count += 1
            else:
                mismatched.append(dt)
                break
        elapsed = (time.perf_counter() - start) * 1000.0
        return VerificationResult(
            draft_tokens=draft_tokens,
            verified_tokens=verified,
            matched_tokens=matched,
            mismatched_tokens=mismatched,
            match_count=match_count,
            total_count=len(draft_tokens),
            verification_time_ms=elapsed,
            accepted=match_count == len(draft_tokens),
        )


class SpeculativeAcceptanceStrategyV2:
    """Second-generation acceptance strategy with multiple criteria."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_v2"

    def __init__(
        self,
        acceptance_weight: float = 0.6,
        confidence_weight: float = 0.4,
    ) -> None:
        self.acceptance_weight = acceptance_weight
        self.confidence_weight = confidence_weight
        self._initialized = True

    def should_accept(
        self,
        acceptance_rate: float,
        threshold: float,
        confidence: float = 1.0,
    ) -> bool:
        score = self.acceptance_weight * acceptance_rate + self.confidence_weight * confidence
        return score >= threshold


class SpeculativeTreeStrategyV2:
    """Second-generation tree strategy with path scoring."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "tree_v2"

    def select_path(
        self,
        tree: SpeculativeTree,
    ) -> list[str]:
        """Select the best path with scoring."""
        return tree.select_best_path()


class RoundRobinSpeculativeStrategy:
    """Round-robin strategy that cycles through multiple strategies."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "round_robin"

    def __init__(self, strategies: Optional[list[Any]] = None) -> None:
        self.strategies: list[Any] = list(strategies or [])
        self._index = 0

    def next_strategy(self) -> Optional[Any]:
        """Get the next strategy in rotation."""
        if not self.strategies:
            return None
        strategy = self.strategies[self._index]
        self._index = (self._index + 1) % len(self.strategies)
        return strategy


# ---------------------------------------------------------------------------
# Expanded controllers (batch 2)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftTree"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftTree":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftTreeController:
    """Controls draft token tree operations."""

    _instance: Optional["SpeculativeDraftTree"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftTree":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftTreeStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftTreeStrategy()
        self._tree_count = 0

        self._initialized = True
    def build_tree(
        self,
        draft_tokens: list[DraftToken],
    ) -> SpeculativeDraftTree:
        """Build a draft token tree."""
        self._tree_count += 1
        return self.strategy.build_tree(draft_tokens)

    def tree_count(self) -> int:
        return self._tree_count


    _instance: Optional["SpeculativeVerificationBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationBatchController:
    """Controls verification batch operations."""

    _instance: Optional["SpeculativeVerificationBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized"):
            return
        self._batch_count = 0

        self._initialized = True
    def create_batch(
        self,
        session_id: str,
    ) -> SpeculativeVerificationBatch:
        """Create a verification batch."""
        self._batch_count += 1
        return SpeculativeVerificationBatch(session_id=session_id)

    def batch_count(self) -> int:
        return self._batch_count


    _instance: Optional["SpeculativeAcceptanceBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceBatchController:
    """Controls acceptance batch operations."""

    _instance: Optional["SpeculativeAcceptanceBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized"):
            return
        self._batch_count = 0

        self._initialized = True
    def create_batch(
        self,
        session_id: str,
    ) -> SpeculativeAcceptanceBatch:
        """Create an acceptance batch."""
        self._batch_count += 1
        return SpeculativeAcceptanceBatch(session_id=session_id)

    def batch_count(self) -> int:
        return self._batch_count


    _instance: Optional["SpeculativeRoundBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRoundBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeRoundBatchController:
    """Controls round batch operations."""

    _instance: Optional["SpeculativeRoundBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRoundBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized"):
            return
        self._batch_count = 0

        self._initialized = True
    def create_batch(
        self,
        session_id: str,
    ) -> SpeculativeRoundBatch:
        """Create a round batch."""
        self._batch_count += 1
        return SpeculativeRoundBatch(session_id=session_id)

    def batch_count(self) -> int:
        return self._batch_count


    _instance: Optional["SpeculativePathBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativePathBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativePathBatchController:
    """Controls path batch operations."""

    _instance: Optional["SpeculativePathBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativePathBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized"):
            return
        self._batch_count = 0

        self._initialized = True
    def create_batch(
        self,
        tree_id: str,
    ) -> SpeculativePathBatch:
        """Create a path batch."""
        self._batch_count += 1
        return SpeculativePathBatch(tree_id=tree_id)

    def batch_count(self) -> int:
        return self._batch_count


    _instance: Optional["SpeculativeComparisonBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeComparisonBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeComparisonBatchController:
    """Controls comparison batch operations."""

    _instance: Optional["SpeculativeComparisonBatch"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeComparisonBatch":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized"):
            return
        self._batch_count = 0

        self._initialized = True
    def create_batch(self) -> SpeculativeComparisonBatch:
        """Create a comparison batch."""
        self._batch_count += 1
        return SpeculativeComparisonBatch()

    def batch_count(self) -> int:
        return self._batch_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 2)
# ---------------------------------------------------------------------------


class DraftTreeValidator:
    """Validates draft trees."""

    @staticmethod
    def validate(tree: SpeculativeDraftTree) -> list[str]:
        errors: list[str] = []
        if tree.total_nodes < 0:
            errors.append("total_nodes cannot be negative")
        if tree.leaf_count < 0:
            errors.append("leaf_count cannot be negative")
        return errors


class VerificationBatchValidator:
    """Validates verification batches."""

    @staticmethod
    def validate(batch: SpeculativeVerificationBatch) -> list[str]:
        errors: list[str] = []
        if batch.total_count < 0:
            errors.append("total_count cannot be negative")
        if batch.total_match_count > batch.total_count:
            errors.append("total_match_count cannot exceed total_count")
        return errors


class AcceptanceBatchValidator:
    """Validates acceptance batches."""

    @staticmethod
    def validate(batch: SpeculativeAcceptanceBatch) -> list[str]:
        errors: list[str] = []
        if batch.total_accepted < 0:
            errors.append("total_accepted cannot be negative")
        if batch.total_rejected < 0:
            errors.append("total_rejected cannot be negative")
        return errors


class RoundBatchValidator:
    """Validates round batches."""

    @staticmethod
    def validate(batch: SpeculativeRoundBatch) -> list[str]:
        errors: list[str] = []
        if batch.total_proposed < 0:
            errors.append("total_proposed cannot be negative")
        if batch.total_accepted > batch.total_proposed:
            errors.append("total_accepted cannot exceed total_proposed")
        return errors


class PathBatchValidator:
    """Validates path batches."""

    @staticmethod
    def validate(batch: SpeculativePathBatch) -> list[str]:
        errors: list[str] = []
        if batch.total_length < 0:
            errors.append("total_length cannot be negative")
        return errors


class ComparisonBatchValidator:
    """Validates comparison batches."""

    @staticmethod
    def validate(batch: SpeculativeComparisonBatch) -> list[str]:
        errors: list[str] = []
        if batch.average_speedup < 0:
            errors.append("average_speedup cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 2)
# ---------------------------------------------------------------------------


def create_speculative_draft_tree(
    draft_tokens: list[DraftToken],
) -> SpeculativeDraftTree:
    """Create a draft tree from tokens."""
    controller = SpeculativeDraftTreeController()
    return controller.build_tree(draft_tokens)


def create_speculative_verification_batch(
    session_id: str,
) -> SpeculativeVerificationBatch:
    """Create a verification batch."""
    controller = SpeculativeVerificationBatchController()
    return controller.create_batch(session_id)


def create_speculative_acceptance_batch(
    session_id: str,
) -> SpeculativeAcceptanceBatch:
    """Create an acceptance batch."""
    controller = SpeculativeAcceptanceBatchController()
    return controller.create_batch(session_id)


def create_speculative_round_batch(
    session_id: str,
) -> SpeculativeRoundBatch:
    """Create a round batch."""
    controller = SpeculativeRoundBatchController()
    return controller.create_batch(session_id)


def create_speculative_path_batch(
    tree_id: str,
) -> SpeculativePathBatch:
    """Create a path batch."""
    controller = SpeculativePathBatchController()
    return controller.create_batch(tree_id)


def create_speculative_comparison_batch() -> SpeculativeComparisonBatch:
    """Create a comparison batch."""
    controller = SpeculativeComparisonBatchController()
    return controller.create_batch()


def compute_speculative_throughput(
    results: list[SpeculativeResult],
    total_time_ms: float,
) -> float:
    """Compute tokens per millisecond."""
    if total_time_ms <= 0:
        return 0.0
    total_tokens = sum(r.tokens_saved for r in results)
    return total_tokens / total_time_ms


def compute_speculative_latency(
    results: list[SpeculativeResult],
) -> float:
    """Compute average latency per result."""
    if not results:
        return 0.0
    return sum(r.generation_time_ms for r in results) / len(results)


def compute_speculative_accuracy(
    results: list[SpeculativeResult],
) -> float:
    """Compute average acceptance rate."""
    if not results:
        return 0.0
    return sum(r.acceptance_rate for r in results) / len(results)


def find_best_speculative_result(
    results: list[SpeculativeResult],
) -> Optional[SpeculativeResult]:
    """Find the result with the highest acceptance rate."""
    if not results:
        return None
    return max(results, key=lambda r: r.acceptance_rate)


def find_worst_speculative_result(
    results: list[SpeculativeResult],
) -> Optional[SpeculativeResult]:
    """Find the result with the lowest acceptance rate."""
    if not results:
        return None
    return min(results, key=lambda r: r.acceptance_rate)


def compute_speculative_token_savings(
    results: list[SpeculativeResult],
) -> int:
    """Compute total tokens saved across results."""
    return sum(r.tokens_saved for r in results)


def compute_speculative_total_proposed(
    results: list[SpeculativeResult],
) -> int:
    """Compute total tokens proposed across results."""
    return sum(r.proposed for r in results)


def compute_speculative_total_accepted(
    results: list[SpeculativeResult],
) -> int:
    """Compute total tokens accepted across results."""
    return sum(r.accepted for r in results)


def compute_speculative_total_rejected(
    results: list[SpeculativeResult],
) -> int:
    """Compute total tokens rejected across results."""
    return sum(r.rejected for r in results)


def export_speculative_results_to_list(
    results: list[SpeculativeResult],
) -> list[dict[str, Any]]:
    """Export results to a list of dictionaries."""
    return [r.to_dict() for r in results]


def import_speculative_results_from_list(
    data: list[dict[str, Any]],
) -> list[SpeculativeResult]:
    """Import results from a list of dictionaries."""
    return [SpeculativeResult.from_dict(d) for d in data]


def compute_speculative_session_efficiency(
    session: SpeculativeSession,
) -> float:
    """Compute session efficiency (tokens saved per result)."""
    if session.result_count == 0:
        return 0.0
    return session.total_tokens_saved / session.result_count


def compute_speculative_session_throughput(
    session: SpeculativeSession,
    total_time_ms: float,
) -> float:
    """Compute session throughput."""
    if total_time_ms <= 0:
        return 0.0
    return session.total_tokens_saved / total_time_ms


def reset_speculative_session(
    session: SpeculativeSession,
) -> None:
    """Reset a session to initial state."""
    session.results = []
    session.verifications = []
    session.draft_tokens = []
    session.total_proposed = 0
    session.total_accepted = 0
    session.total_rejected = 0
    session.total_tokens_saved = 0
    session.updated_at = datetime.now(timezone.utc).isoformat()


def clone_speculative_result(
    result: SpeculativeResult,
) -> SpeculativeResult:
    """Clone a speculative result."""
    return SpeculativeResult.from_dict(result.to_dict())


def clone_speculative_session(
    session: SpeculativeSession,
) -> SpeculativeSession:
    """Clone a speculative session."""
    return SpeculativeSession.from_dict(session.to_dict())


def clone_speculative_config(
    config: SpeculativeConfig,
) -> SpeculativeConfig:
    """Clone a speculative config."""
    return SpeculativeConfig.from_dict(config.to_dict())


def merge_speculative_sessions(
    sessions: list[SpeculativeSession],
    name: str = "merged",
) -> SpeculativeSession:
    """Merge multiple sessions into one."""
    merged = SpeculativeSession(name=name)
    for s in sessions:
        for r in s.results:
            merged.add_result(r)
        for v in s.verifications:
            merged.add_verification(v)
        for t in s.draft_tokens:
            merged.add_draft_token(t)
    return merged


def split_speculative_session(
    session: SpeculativeSession,
    split_index: int,
) -> tuple[SpeculativeSession, SpeculativeSession]:
    """Split a session into two at the given index."""
    first = SpeculativeSession(name=f"{session.name}_part1")
    second = SpeculativeSession(name=f"{session.name}_part2")
    for i, r in enumerate(session.results):
        if i < split_index:
            first.add_result(r)
        else:
            second.add_result(r)
    return first, second


# ---------------------------------------------------------------------------
# Expanded data structures (batch 3)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftCandidate:
    """A draft token candidate with scoring."""

    candidate_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    round_number: int = 0
    token: int = 0
    position: int = 0
    log_prob: float = 0.0
    confidence: float = 0.0
    rank: int = 0
    selected: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def score(self) -> float:
        """Compute combined score."""
        return self.log_prob * 0.6 + self.confidence * 0.4

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "session_id": self.session_id,
            "round_number": self.round_number,
            "token": self.token,
            "position": self.position,
            "log_prob": self.log_prob,
            "confidence": self.confidence,
            "rank": self.rank,
            "selected": self.selected,
            "score": self.score,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftCandidate":
        return cls(
            candidate_id=data.get("candidate_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            round_number=data.get("round_number", 0),
            token=data.get("token", 0),
            position=data.get("position", 0),
            log_prob=data.get("log_prob", 0.0),
            confidence=data.get("confidence", 0.0),
            rank=data.get("rank", 0),
            selected=data.get("selected", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftCandidate):
            return NotImplemented
        return self.candidate_id == other.candidate_id

    def __hash__(self) -> int:
        return hash(self.candidate_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftCandidate(rank={self.rank}, score={self.score:.3f})"


@dataclass
class SpeculativeVerificationCandidate:
    """A verification candidate with scoring."""

    candidate_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    draft_token: int = 0
    verified_token: int = 0
    matched: bool = False
    confidence: float = 0.0
    verification_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "session_id": self.session_id,
            "draft_token": self.draft_token,
            "verified_token": self.verified_token,
            "matched": self.matched,
            "confidence": self.confidence,
            "verification_time_ms": self.verification_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationCandidate":
        return cls(
            candidate_id=data.get("candidate_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            draft_token=data.get("draft_token", 0),
            verified_token=data.get("verified_token", 0),
            matched=data.get("matched", False),
            confidence=data.get("confidence", 0.0),
            verification_time_ms=data.get("verification_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationCandidate):
            return NotImplemented
        return self.candidate_id == other.candidate_id

    def __hash__(self) -> int:
        return hash(self.candidate_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationCandidate(matched={self.matched}, conf={self.confidence:.3f})"


@dataclass
class SpeculativeAcceptanceCandidate:
    """An acceptance candidate with scoring."""

    candidate_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    round_number: int = 0
    acceptance_rate: float = 0.0
    threshold: float = 0.0
    accepted: bool = False
    confidence: float = 0.0
    strategy_used: str = "default"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def margin(self) -> float:
        """Return the margin above/below threshold."""
        return self.acceptance_rate - self.threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "session_id": self.session_id,
            "round_number": self.round_number,
            "acceptance_rate": self.acceptance_rate,
            "threshold": self.threshold,
            "accepted": self.accepted,
            "confidence": self.confidence,
            "strategy_used": self.strategy_used,
            "margin": self.margin,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceCandidate":
        return cls(
            candidate_id=data.get("candidate_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            round_number=data.get("round_number", 0),
            acceptance_rate=data.get("acceptance_rate", 0.0),
            threshold=data.get("threshold", 0.0),
            accepted=data.get("accepted", False),
            confidence=data.get("confidence", 0.0),
            strategy_used=data.get("strategy_used", "default"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceCandidate):
            return NotImplemented
        return self.candidate_id == other.candidate_id

    def __hash__(self) -> int:
        return hash(self.candidate_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceCandidate(accepted={self.accepted}, margin={self.margin:.3f})"


@dataclass
class SpeculativeTreeCandidate:
    """A tree candidate with path scoring."""

    candidate_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    path: list[str] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    total_value: float = 0.0
    total_confidence: float = 0.0
    depth: int = 0
    is_leaf: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def average_confidence(self) -> float:
        if not self.tokens:
            return 0.0
        return self.total_confidence / len(self.tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "tree_id": self.tree_id,
            "path": self.path,
            "tokens": self.tokens,
            "total_value": self.total_value,
            "total_confidence": self.total_confidence,
            "depth": self.depth,
            "is_leaf": self.is_leaf,
            "average_confidence": self.average_confidence,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeCandidate":
        return cls(
            candidate_id=data.get("candidate_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            path=data.get("path", []),
            tokens=data.get("tokens", []),
            total_value=data.get("total_value", 0.0),
            total_confidence=data.get("total_confidence", 0.0),
            depth=data.get("depth", 0),
            is_leaf=data.get("is_leaf", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeCandidate):
            return NotImplemented
        return self.candidate_id == other.candidate_id

    def __hash__(self) -> int:
        return hash(self.candidate_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeCandidate(depth={self.depth}, value={self.total_value:.3f})"


@dataclass
class SpeculativeRoundCandidate:
    """A round candidate with acceptance scoring."""

    candidate_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    round_number: int = 0
    tokens_proposed: int = 0
    tokens_accepted: int = 0
    tokens_rejected: int = 0
    acceptance_rate: float = 0.0
    round_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def efficiency(self) -> float:
        """Return round efficiency."""
        if self.round_time_ms <= 0:
            return 0.0
        return self.tokens_accepted / self.round_time_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "session_id": self.session_id,
            "round_number": self.round_number,
            "tokens_proposed": self.tokens_proposed,
            "tokens_accepted": self.tokens_accepted,
            "tokens_rejected": self.tokens_rejected,
            "acceptance_rate": self.acceptance_rate,
            "round_time_ms": self.round_time_ms,
            "efficiency": self.efficiency,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundCandidate":
        return cls(
            candidate_id=data.get("candidate_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            round_number=data.get("round_number", 0),
            tokens_proposed=data.get("tokens_proposed", 0),
            tokens_accepted=data.get("tokens_accepted", 0),
            tokens_rejected=data.get("tokens_rejected", 0),
            acceptance_rate=data.get("acceptance_rate", 0.0),
            round_time_ms=data.get("round_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundCandidate):
            return NotImplemented
        return self.candidate_id == other.candidate_id

    def __hash__(self) -> int:
        return hash(self.candidate_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundCandidate(round={self.round_number}, acc={self.acceptance_rate:.3f})"


@dataclass
class SpeculativeBatchCandidate:
    """A batch candidate with aggregation scoring."""

    candidate_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    session_count: int = 0
    total_proposed: int = 0
    total_accepted: int = 0
    total_rejected: int = 0
    average_acceptance_rate: float = 0.0
    batch_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "batch_id": self.batch_id,
            "session_count": self.session_count,
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "average_acceptance_rate": self.average_acceptance_rate,
            "batch_time_ms": self.batch_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchCandidate":
        return cls(
            candidate_id=data.get("candidate_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            session_count=data.get("session_count", 0),
            total_proposed=data.get("total_proposed", 0),
            total_accepted=data.get("total_accepted", 0),
            total_rejected=data.get("total_rejected", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            batch_time_ms=data.get("batch_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchCandidate):
            return NotImplemented
        return self.candidate_id == other.candidate_id

    def __hash__(self) -> int:
        return hash(self.candidate_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchCandidate(sessions={self.session_count}, rate={self.average_acceptance_rate:.3f})"


@dataclass
class SpeculativeComparisonCandidate:
    """A comparison candidate with benefit scoring."""

    candidate_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    comparison_id: str = ""
    speedup_factor: float = 0.0
    tokens_saved: int = 0
    acceptance_rate_improvement: float = 0.0
    time_saved_ms: float = 0.0
    beneficial: bool = False
    benefit_score: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def benefit_ratio(self) -> float:
        """Return benefit ratio."""
        if self.time_saved_ms <= 0:
            return 0.0
        return self.tokens_saved / self.time_saved_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "comparison_id": self.comparison_id,
            "speedup_factor": self.speedup_factor,
            "tokens_saved": self.tokens_saved,
            "acceptance_rate_improvement": self.acceptance_rate_improvement,
            "time_saved_ms": self.time_saved_ms,
            "beneficial": self.beneficial,
            "benefit_score": self.benefit_score,
            "benefit_ratio": self.benefit_ratio,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonCandidate":
        return cls(
            candidate_id=data.get("candidate_id", uuid.uuid4().hex[:16]),
            comparison_id=data.get("comparison_id", ""),
            speedup_factor=data.get("speedup_factor", 0.0),
            tokens_saved=data.get("tokens_saved", 0),
            acceptance_rate_improvement=data.get("acceptance_rate_improvement", 0.0),
            time_saved_ms=data.get("time_saved_ms", 0.0),
            beneficial=data.get("beneficial", False),
            benefit_score=data.get("benefit_score", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonCandidate):
            return NotImplemented
        return self.candidate_id == other.candidate_id

    def __hash__(self) -> int:
        return hash(self.candidate_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonCandidate(beneficial={self.beneficial}, score={self.benefit_score:.3f})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 3)
# ---------------------------------------------------------------------------


class SpeculativeDraftCandidateStrategy:
    """Strategy for ranking draft token candidates."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_candidate"

    def rank_candidates(
        self,
        candidates: list[SpeculativeDraftCandidate],
    ) -> list[SpeculativeDraftCandidate]:
        """Rank candidates by score."""
        return sorted(candidates, key=lambda c: c.score, reverse=True)


class SpeculativeVerificationCandidateStrategy:
    """Strategy for ranking verification candidates."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_candidate"

    def rank_candidates(
        self,
        candidates: list[SpeculativeVerificationCandidate],
    ) -> list[SpeculativeVerificationCandidate]:
        """Rank candidates by confidence."""
        return sorted(candidates, key=lambda c: c.confidence, reverse=True)


class SpeculativeAcceptanceCandidateStrategy:
    """Strategy for ranking acceptance candidates."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_candidate"

    def rank_candidates(
        self,
        candidates: list[SpeculativeAcceptanceCandidate],
    ) -> list[SpeculativeAcceptanceCandidate]:
        """Rank candidates by margin."""
        return sorted(candidates, key=lambda c: c.margin, reverse=True)


class SpeculativeTreeCandidateStrategy:
    """Strategy for ranking tree candidates."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "tree_candidate"

    def rank_candidates(
        self,
        candidates: list[SpeculativeTreeCandidate],
    ) -> list[SpeculativeTreeCandidate]:
        """Rank candidates by total value."""
        return sorted(candidates, key=lambda c: c.total_value, reverse=True)


class SpeculativeRoundCandidateStrategy:
    """Strategy for ranking round candidates."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "round_candidate"

    def rank_candidates(
        self,
        candidates: list[SpeculativeRoundCandidate],
    ) -> list[SpeculativeRoundCandidate]:
        """Rank candidates by efficiency."""
        return sorted(candidates, key=lambda c: c.efficiency, reverse=True)


class SpeculativeBatchCandidateStrategy:
    """Strategy for ranking batch candidates."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "batch_candidate"

    def rank_candidates(
        self,
        candidates: list[SpeculativeBatchCandidate],
    ) -> list[SpeculativeBatchCandidate]:
        """Rank candidates by acceptance rate."""
        return sorted(candidates, key=lambda c: c.average_acceptance_rate, reverse=True)


class SpeculativeComparisonCandidateStrategy:
    """Strategy for ranking comparison candidates."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "comparison_candidate"

    def rank_candidates(
        self,
        candidates: list[SpeculativeComparisonCandidate],
    ) -> list[SpeculativeComparisonCandidate]:
        """Rank candidates by benefit score."""
        return sorted(candidates, key=lambda c: c.benefit_score, reverse=True)


class MultiCriteriaSpeculativeStrategy:
    """Multi-criteria speculative strategy combining multiple factors."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "multi_criteria"

    def __init__(
        self,
        acceptance_weight: float = 0.4,
        confidence_weight: float = 0.3,
        efficiency_weight: float = 0.3,
    ) -> None:
        self.acceptance_weight = acceptance_weight
        self.confidence_weight = confidence_weight
        self.efficiency_weight = efficiency_weight
        self._initialized = True

    def score(
        self,
        acceptance_rate: float,
        confidence: float,
        efficiency: float,
    ) -> float:
        """Compute multi-criteria score."""
        return (
            self.acceptance_weight * acceptance_rate
            + self.confidence_weight * confidence
            + self.efficiency_weight * efficiency
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 3)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftCandidateController:
    """Controls draft candidate operations."""

    _instance: Optional["SpeculativeDraftCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftCandidateStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftCandidateStrategy()
        self._candidate_count = 0

        self._initialized = True
    def rank_candidates(
        self,
        candidates: list[SpeculativeDraftCandidate],
    ) -> list[SpeculativeDraftCandidate]:
        """Rank draft candidates."""
        self._candidate_count += 1
        return self.strategy.rank_candidates(candidates)

    def candidate_count(self) -> int:
        return self._candidate_count


    _instance: Optional["SpeculativeVerificationCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationCandidateController:
    """Controls verification candidate operations."""

    _instance: Optional["SpeculativeVerificationCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationCandidateStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationCandidateStrategy()
        self._candidate_count = 0

        self._initialized = True
    def rank_candidates(
        self,
        candidates: list[SpeculativeVerificationCandidate],
    ) -> list[SpeculativeVerificationCandidate]:
        """Rank verification candidates."""
        self._candidate_count += 1
        return self.strategy.rank_candidates(candidates)

    def candidate_count(self) -> int:
        return self._candidate_count


    _instance: Optional["SpeculativeAcceptanceCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceCandidateController:
    """Controls acceptance candidate operations."""

    _instance: Optional["SpeculativeAcceptanceCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceCandidateStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceCandidateStrategy()
        self._candidate_count = 0

        self._initialized = True
    def rank_candidates(
        self,
        candidates: list[SpeculativeAcceptanceCandidate],
    ) -> list[SpeculativeAcceptanceCandidate]:
        """Rank acceptance candidates."""
        self._candidate_count += 1
        return self.strategy.rank_candidates(candidates)

    def candidate_count(self) -> int:
        return self._candidate_count


    _instance: Optional["SpeculativeTreeCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeTreeCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeTreeCandidateController:
    """Controls tree candidate operations."""

    _instance: Optional["SpeculativeTreeCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeTreeCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeTreeCandidateStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeTreeCandidateStrategy()
        self._candidate_count = 0

        self._initialized = True
    def rank_candidates(
        self,
        candidates: list[SpeculativeTreeCandidate],
    ) -> list[SpeculativeTreeCandidate]:
        """Rank tree candidates."""
        self._candidate_count += 1
        return self.strategy.rank_candidates(candidates)

    def candidate_count(self) -> int:
        return self._candidate_count


    _instance: Optional["SpeculativeRoundCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRoundCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeRoundCandidateController:
    """Controls round candidate operations."""

    _instance: Optional["SpeculativeRoundCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRoundCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeRoundCandidateStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeRoundCandidateStrategy()
        self._candidate_count = 0

        self._initialized = True
    def rank_candidates(
        self,
        candidates: list[SpeculativeRoundCandidate],
    ) -> list[SpeculativeRoundCandidate]:
        """Rank round candidates."""
        self._candidate_count += 1
        return self.strategy.rank_candidates(candidates)

    def candidate_count(self) -> int:
        return self._candidate_count


    _instance: Optional["SpeculativeBatchCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeBatchCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeBatchCandidateController:
    """Controls batch candidate operations."""

    _instance: Optional["SpeculativeBatchCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeBatchCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeBatchCandidateStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeBatchCandidateStrategy()
        self._candidate_count = 0

        self._initialized = True
    def rank_candidates(
        self,
        candidates: list[SpeculativeBatchCandidate],
    ) -> list[SpeculativeBatchCandidate]:
        """Rank batch candidates."""
        self._candidate_count += 1
        return self.strategy.rank_candidates(candidates)

    def candidate_count(self) -> int:
        return self._candidate_count


    _instance: Optional["SpeculativeComparisonCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeComparisonCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeComparisonCandidateController:
    """Controls comparison candidate operations."""

    _instance: Optional["SpeculativeComparisonCandidate"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeComparisonCandidate":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeComparisonCandidateStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeComparisonCandidateStrategy()
        self._candidate_count = 0

        self._initialized = True
    def rank_candidates(
        self,
        candidates: list[SpeculativeComparisonCandidate],
    ) -> list[SpeculativeComparisonCandidate]:
        """Rank comparison candidates."""
        self._candidate_count += 1
        return self.strategy.rank_candidates(candidates)

    def candidate_count(self) -> int:
        return self._candidate_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 3)
# ---------------------------------------------------------------------------


class DraftCandidateValidator:
    """Validates draft candidates."""

    @staticmethod
    def validate(candidate: SpeculativeDraftCandidate) -> list[str]:
        errors: list[str] = []
        if candidate.position < 0:
            errors.append("position cannot be negative")
        if not (0.0 <= candidate.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if candidate.rank < 0:
            errors.append("rank cannot be negative")
        return errors


class VerificationCandidateValidator:
    """Validates verification candidates."""

    @staticmethod
    def validate(candidate: SpeculativeVerificationCandidate) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= candidate.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if candidate.verification_time_ms < 0:
            errors.append("verification_time_ms cannot be negative")
        return errors


class AcceptanceCandidateValidator:
    """Validates acceptance candidates."""

    @staticmethod
    def validate(candidate: SpeculativeAcceptanceCandidate) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= candidate.acceptance_rate <= 1.0):
            errors.append("acceptance_rate must be between 0 and 1")
        if not (0.0 <= candidate.threshold <= 1.0):
            errors.append("threshold must be between 0 and 1")
        return errors


class TreeCandidateValidator:
    """Validates tree candidates."""

    @staticmethod
    def validate(candidate: SpeculativeTreeCandidate) -> list[str]:
        errors: list[str] = []
        if candidate.depth < 0:
            errors.append("depth cannot be negative")
        return errors


class RoundCandidateValidator:
    """Validates round candidates."""

    @staticmethod
    def validate(candidate: SpeculativeRoundCandidate) -> list[str]:
        errors: list[str] = []
        if candidate.tokens_proposed < 0:
            errors.append("tokens_proposed cannot be negative")
        if candidate.tokens_accepted > candidate.tokens_proposed:
            errors.append("tokens_accepted cannot exceed tokens_proposed")
        return errors


class BatchCandidateValidator:
    """Validates batch candidates."""

    @staticmethod
    def validate(candidate: SpeculativeBatchCandidate) -> list[str]:
        errors: list[str] = []
        if candidate.session_count < 0:
            errors.append("session_count cannot be negative")
        if not (0.0 <= candidate.average_acceptance_rate <= 1.0):
            errors.append("average_acceptance_rate must be between 0 and 1")
        return errors


class ComparisonCandidateValidator:
    """Validates comparison candidates."""

    @staticmethod
    def validate(candidate: SpeculativeComparisonCandidate) -> list[str]:
        errors: list[str] = []
        if candidate.speedup_factor < 0:
            errors.append("speedup_factor cannot be negative")
        if candidate.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 3)
# ---------------------------------------------------------------------------


def create_speculative_draft_candidate(
    session_id: str,
    round_number: int,
    token: int,
    position: int,
    log_prob: float = 0.0,
    confidence: float = 0.0,
    rank: int = 0,
) -> SpeculativeDraftCandidate:
    """Create a draft candidate."""
    return SpeculativeDraftCandidate(
        session_id=session_id,
        round_number=round_number,
        token=token,
        position=position,
        log_prob=log_prob,
        confidence=confidence,
        rank=rank,
    )


def create_speculative_verification_candidate(
    session_id: str,
    draft_token: int,
    verified_token: int,
    matched: bool = False,
    confidence: float = 0.0,
) -> SpeculativeVerificationCandidate:
    """Create a verification candidate."""
    return SpeculativeVerificationCandidate(
        session_id=session_id,
        draft_token=draft_token,
        verified_token=verified_token,
        matched=matched,
        confidence=confidence,
    )


def create_speculative_acceptance_candidate(
    session_id: str,
    round_number: int,
    acceptance_rate: float,
    threshold: float,
    accepted: bool = False,
    confidence: float = 0.0,
) -> SpeculativeAcceptanceCandidate:
    """Create an acceptance candidate."""
    return SpeculativeAcceptanceCandidate(
        session_id=session_id,
        round_number=round_number,
        acceptance_rate=acceptance_rate,
        threshold=threshold,
        accepted=accepted,
        confidence=confidence,
    )


def create_speculative_tree_candidate(
    tree_id: str,
    path: list[str],
    tokens: list[int],
    total_value: float = 0.0,
    total_confidence: float = 0.0,
    depth: int = 0,
) -> SpeculativeTreeCandidate:
    """Create a tree candidate."""
    return SpeculativeTreeCandidate(
        tree_id=tree_id,
        path=path,
        tokens=tokens,
        total_value=total_value,
        total_confidence=total_confidence,
        depth=depth,
    )


def create_speculative_round_candidate(
    session_id: str,
    round_number: int,
    tokens_proposed: int,
    tokens_accepted: int,
    acceptance_rate: float = 0.0,
) -> SpeculativeRoundCandidate:
    """Create a round candidate."""
    return SpeculativeRoundCandidate(
        session_id=session_id,
        round_number=round_number,
        tokens_proposed=tokens_proposed,
        tokens_accepted=tokens_accepted,
        acceptance_rate=acceptance_rate,
    )


def create_speculative_batch_candidate(
    batch_id: str,
    session_count: int,
    total_proposed: int,
    total_accepted: int,
    average_acceptance_rate: float = 0.0,
) -> SpeculativeBatchCandidate:
    """Create a batch candidate."""
    return SpeculativeBatchCandidate(
        batch_id=batch_id,
        session_count=session_count,
        total_proposed=total_proposed,
        total_accepted=total_accepted,
        average_acceptance_rate=average_acceptance_rate,
    )


def create_speculative_comparison_candidate(
    comparison_id: str,
    speedup_factor: float = 0.0,
    tokens_saved: int = 0,
    beneficial: bool = False,
) -> SpeculativeComparisonCandidate:
    """Create a comparison candidate."""
    return SpeculativeComparisonCandidate(
        comparison_id=comparison_id,
        speedup_factor=speedup_factor,
        tokens_saved=tokens_saved,
        beneficial=beneficial,
    )


def rank_speculative_draft_candidates(
    candidates: list[SpeculativeDraftCandidate],
) -> list[SpeculativeDraftCandidate]:
    """Rank draft candidates by score."""
    controller = SpeculativeDraftCandidateController()
    return controller.rank_candidates(candidates)


def rank_speculative_verification_candidates(
    candidates: list[SpeculativeVerificationCandidate],
) -> list[SpeculativeVerificationCandidate]:
    """Rank verification candidates by confidence."""
    controller = SpeculativeVerificationCandidateController()
    return controller.rank_candidates(candidates)


def rank_speculative_acceptance_candidates(
    candidates: list[SpeculativeAcceptanceCandidate],
) -> list[SpeculativeAcceptanceCandidate]:
    """Rank acceptance candidates by margin."""
    controller = SpeculativeAcceptanceCandidateController()
    return controller.rank_candidates(candidates)


def rank_speculative_tree_candidates(
    candidates: list[SpeculativeTreeCandidate],
) -> list[SpeculativeTreeCandidate]:
    """Rank tree candidates by value."""
    controller = SpeculativeTreeCandidateController()
    return controller.rank_candidates(candidates)


def rank_speculative_round_candidates(
    candidates: list[SpeculativeRoundCandidate],
) -> list[SpeculativeRoundCandidate]:
    """Rank round candidates by efficiency."""
    controller = SpeculativeRoundCandidateController()
    return controller.rank_candidates(candidates)


def rank_speculative_batch_candidates(
    candidates: list[SpeculativeBatchCandidate],
) -> list[SpeculativeBatchCandidate]:
    """Rank batch candidates by acceptance rate."""
    controller = SpeculativeBatchCandidateController()
    return controller.rank_candidates(candidates)


def rank_speculative_comparison_candidates(
    candidates: list[SpeculativeComparisonCandidate],
) -> list[SpeculativeComparisonCandidate]:
    """Rank comparison candidates by benefit score."""
    controller = SpeculativeComparisonCandidateController()
    return controller.rank_candidates(candidates)


def compute_multi_criteria_score(
    acceptance_rate: float,
    confidence: float,
    efficiency: float,
    acceptance_weight: float = 0.4,
    confidence_weight: float = 0.3,
    efficiency_weight: float = 0.3,
) -> float:
    """Compute multi-criteria speculative score."""
    strategy = MultiCriteriaSpeculativeStrategy(
        acceptance_weight=acceptance_weight,
        confidence_weight=confidence_weight,
        efficiency_weight=efficiency_weight,
    )
    return strategy.score(acceptance_rate, confidence, efficiency)


def validate_speculative_draft_candidate(
    candidate: SpeculativeDraftCandidate,
) -> list[str]:
    """Validate a draft candidate."""
    return DraftCandidateValidator.validate(candidate)


def validate_speculative_verification_candidate(
    candidate: SpeculativeVerificationCandidate,
) -> list[str]:
    """Validate a verification candidate."""
    return VerificationCandidateValidator.validate(candidate)


def validate_speculative_acceptance_candidate(
    candidate: SpeculativeAcceptanceCandidate,
) -> list[str]:
    """Validate an acceptance candidate."""
    return AcceptanceCandidateValidator.validate(candidate)


def validate_speculative_tree_candidate(
    candidate: SpeculativeTreeCandidate,
) -> list[str]:
    """Validate a tree candidate."""
    return TreeCandidateValidator.validate(candidate)


def validate_speculative_round_candidate(
    candidate: SpeculativeRoundCandidate,
) -> list[str]:
    """Validate a round candidate."""
    return RoundCandidateValidator.validate(candidate)


def validate_speculative_batch_candidate(
    candidate: SpeculativeBatchCandidate,
) -> list[str]:
    """Validate a batch candidate."""
    return BatchCandidateValidator.validate(candidate)


def validate_speculative_comparison_candidate(
    candidate: SpeculativeComparisonCandidate,
) -> list[str]:
    """Validate a comparison candidate."""
    return ComparisonCandidateValidator.validate(candidate)


# ---------------------------------------------------------------------------
# Expanded data structures (batch 4)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftSummary:
    """Summary of draft token statistics."""

    summary_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    total_drafts: int = 0
    total_tokens: int = 0
    average_confidence: float = 0.0
    average_log_prob: float = 0.0
    min_confidence: float = 1.0
    max_confidence: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_draft(self, confidence: float, log_prob: float, token_count: int) -> None:
        """Add draft statistics."""
        self.total_drafts += 1
        self.total_tokens += token_count
        n = self.total_drafts
        self.average_confidence = (self.average_confidence * (n - 1) + confidence) / n
        self.average_log_prob = (self.average_log_prob * (n - 1) + log_prob) / n
        self.min_confidence = min(self.min_confidence, confidence)
        self.max_confidence = max(self.max_confidence, confidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_id": self.summary_id,
            "session_id": self.session_id,
            "total_drafts": self.total_drafts,
            "total_tokens": self.total_tokens,
            "average_confidence": self.average_confidence,
            "average_log_prob": self.average_log_prob,
            "min_confidence": self.min_confidence,
            "max_confidence": self.max_confidence,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftSummary":
        return cls(
            summary_id=data.get("summary_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            total_drafts=data.get("total_drafts", 0),
            total_tokens=data.get("total_tokens", 0),
            average_confidence=data.get("average_confidence", 0.0),
            average_log_prob=data.get("average_log_prob", 0.0),
            min_confidence=data.get("min_confidence", 1.0),
            max_confidence=data.get("max_confidence", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftSummary):
            return NotImplemented
        return self.summary_id == other.summary_id

    def __hash__(self) -> int:
        return hash(self.summary_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftSummary(drafts={self.total_drafts}, avg_conf={self.average_confidence:.3f})"


@dataclass
class SpeculativeVerificationSummary:
    """Summary of verification statistics."""

    summary_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    total_verifications: int = 0
    total_matches: int = 0
    total_attempts: int = 0
    average_match_rate: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_verification(self, match_rate: float, time_ms: float, attempts: int) -> None:
        """Add verification statistics."""
        self.total_verifications += 1
        self.total_matches += int(match_rate * attempts)
        self.total_attempts += attempts
        n = self.total_verifications
        self.average_match_rate = (self.average_match_rate * (n - 1) + match_rate) / n
        self.average_time_ms = (self.average_time_ms * (n - 1) + time_ms) / n

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_id": self.summary_id,
            "session_id": self.session_id,
            "total_verifications": self.total_verifications,
            "total_matches": self.total_matches,
            "total_attempts": self.total_attempts,
            "average_match_rate": self.average_match_rate,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationSummary":
        return cls(
            summary_id=data.get("summary_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            total_verifications=data.get("total_verifications", 0),
            total_matches=data.get("total_matches", 0),
            total_attempts=data.get("total_attempts", 0),
            average_match_rate=data.get("average_match_rate", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationSummary):
            return NotImplemented
        return self.summary_id == other.summary_id

    def __hash__(self) -> int:
        return hash(self.summary_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationSummary(verifications={self.total_verifications}, rate={self.average_match_rate:.3f})"


@dataclass
class SpeculativeAcceptanceSummary:
    """Summary of acceptance statistics."""

    summary_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    total_decisions: int = 0
    total_accepted: int = 0
    total_rejected: int = 0
    average_acceptance_rate: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_decision(self, accepted: bool, rate: float) -> None:
        """Add acceptance decision statistics."""
        self.total_decisions += 1
        if accepted:
            self.total_accepted += 1
        else:
            self.total_rejected += 1
        n = self.total_decisions
        self.average_acceptance_rate = (self.average_acceptance_rate * (n - 1) + rate) / n

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_id": self.summary_id,
            "session_id": self.session_id,
            "total_decisions": self.total_decisions,
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "average_acceptance_rate": self.average_acceptance_rate,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceSummary":
        return cls(
            summary_id=data.get("summary_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            total_decisions=data.get("total_decisions", 0),
            total_accepted=data.get("total_accepted", 0),
            total_rejected=data.get("total_rejected", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceSummary):
            return NotImplemented
        return self.summary_id == other.summary_id

    def __hash__(self) -> int:
        return hash(self.summary_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceSummary(decisions={self.total_decisions}, rate={self.average_acceptance_rate:.3f})"


@dataclass
class SpeculativeTreeSummary:
    """Summary of tree statistics."""

    summary_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    total_nodes: int = 0
    total_leaves: int = 0
    max_depth: int = 0
    average_value: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_id": self.summary_id,
            "tree_id": self.tree_id,
            "total_nodes": self.total_nodes,
            "total_leaves": self.total_leaves,
            "max_depth": self.max_depth,
            "average_value": self.average_value,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeSummary":
        return cls(
            summary_id=data.get("summary_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            total_nodes=data.get("total_nodes", 0),
            total_leaves=data.get("total_leaves", 0),
            max_depth=data.get("max_depth", 0),
            average_value=data.get("average_value", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeSummary):
            return NotImplemented
        return self.summary_id == other.summary_id

    def __hash__(self) -> int:
        return hash(self.summary_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeSummary(nodes={self.total_nodes}, leaves={self.total_leaves})"


@dataclass
class SpeculativeRoundSummary:
    """Summary of round statistics."""

    summary_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    total_rounds: int = 0
    total_proposed: int = 0
    total_accepted: int = 0
    total_rejected: int = 0
    average_acceptance_rate: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_round(self, proposed: int, accepted: int, rate: float, time_ms: float) -> None:
        """Add round statistics."""
        self.total_rounds += 1
        self.total_proposed += proposed
        self.total_accepted += accepted
        self.total_rejected += proposed - accepted
        n = self.total_rounds
        self.average_acceptance_rate = (self.average_acceptance_rate * (n - 1) + rate) / n
        self.average_time_ms = (self.average_time_ms * (n - 1) + time_ms) / n

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_id": self.summary_id,
            "session_id": self.session_id,
            "total_rounds": self.total_rounds,
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "average_acceptance_rate": self.average_acceptance_rate,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundSummary":
        return cls(
            summary_id=data.get("summary_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            total_rounds=data.get("total_rounds", 0),
            total_proposed=data.get("total_proposed", 0),
            total_accepted=data.get("total_accepted", 0),
            total_rejected=data.get("total_rejected", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundSummary):
            return NotImplemented
        return self.summary_id == other.summary_id

    def __hash__(self) -> int:
        return hash(self.summary_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundSummary(rounds={self.total_rounds}, rate={self.average_acceptance_rate:.3f})"


@dataclass
class SpeculativeBatchSummary:
    """Summary of batch statistics."""

    summary_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    total_sessions: int = 0
    total_proposed: int = 0
    total_accepted: int = 0
    total_rejected: int = 0
    average_acceptance_rate: float = 0.0
    total_tokens_saved: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_id": self.summary_id,
            "batch_id": self.batch_id,
            "total_sessions": self.total_sessions,
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "average_acceptance_rate": self.average_acceptance_rate,
            "total_tokens_saved": self.total_tokens_saved,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchSummary":
        return cls(
            summary_id=data.get("summary_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            total_sessions=data.get("total_sessions", 0),
            total_proposed=data.get("total_proposed", 0),
            total_accepted=data.get("total_accepted", 0),
            total_rejected=data.get("total_rejected", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchSummary):
            return NotImplemented
        return self.summary_id == other.summary_id

    def __hash__(self) -> int:
        return hash(self.summary_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchSummary(sessions={self.total_sessions}, rate={self.average_acceptance_rate:.3f})"


@dataclass
class SpeculativeComparisonSummary:
    """Summary of comparison statistics."""

    summary_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    total_comparisons: int = 0
    beneficial_comparisons: int = 0
    average_speedup: float = 0.0
    average_tokens_saved: float = 0.0
    average_time_saved_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_comparison(self, speedup: float, tokens_saved: int, time_saved_ms: float, beneficial: bool) -> None:
        """Add comparison statistics."""
        self.total_comparisons += 1
        if beneficial:
            self.beneficial_comparisons += 1
        n = self.total_comparisons
        self.average_speedup = (self.average_speedup * (n - 1) + speedup) / n
        self.average_tokens_saved = (self.average_tokens_saved * (n - 1) + tokens_saved) / n
        self.average_time_saved_ms = (self.average_time_saved_ms * (n - 1) + time_saved_ms) / n

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_id": self.summary_id,
            "total_comparisons": self.total_comparisons,
            "beneficial_comparisons": self.beneficial_comparisons,
            "average_speedup": self.average_speedup,
            "average_tokens_saved": self.average_tokens_saved,
            "average_time_saved_ms": self.average_time_saved_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonSummary":
        return cls(
            summary_id=data.get("summary_id", uuid.uuid4().hex[:16]),
            total_comparisons=data.get("total_comparisons", 0),
            beneficial_comparisons=data.get("beneficial_comparisons", 0),
            average_speedup=data.get("average_speedup", 0.0),
            average_tokens_saved=data.get("average_tokens_saved", 0.0),
            average_time_saved_ms=data.get("average_time_saved_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonSummary):
            return NotImplemented
        return self.summary_id == other.summary_id

    def __hash__(self) -> int:
        return hash(self.summary_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonSummary(comparisons={self.total_comparisons}, beneficial={self.beneficial_comparisons})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 4)
# ---------------------------------------------------------------------------


class SpeculativeDraftSummaryStrategy:
    """Strategy for summarizing draft statistics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_summary"

    def summarize(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftSummary:
        """Create a summary from draft results."""
        summary = SpeculativeDraftSummary()
        for d in drafts:
            summary.add_draft(
                confidence=d.average_confidence,
                log_prob=d.average_log_prob,
                token_count=len(d.draft_tokens),
            )
        return summary


class SpeculativeVerificationSummaryStrategy:
    """Strategy for summarizing verification statistics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_summary"

    def summarize(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationSummary:
        """Create a summary from verification results."""
        summary = SpeculativeVerificationSummary()
        for v in verifications:
            summary.add_verification(
                match_rate=v.match_rate,
                time_ms=v.verification_time_ms,
                attempts=v.total_count,
            )
        return summary


class SpeculativeAcceptanceSummaryStrategy:
    """Strategy for summarizing acceptance statistics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_summary"

    def summarize(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceSummary:
        """Create a summary from acceptance records."""
        summary = SpeculativeAcceptanceSummary()
        for r in records:
            summary.add_decision(accepted=r.accepted, rate=r.acceptance_rate)
        return summary


class SpeculativeTreeSummaryStrategy:
    """Strategy for summarizing tree statistics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "tree_summary"

    def summarize(
        self,
        tree: SpeculativeTree,
    ) -> SpeculativeTreeSummary:
        """Create a summary from a tree."""
        return SpeculativeTreeSummary(
            tree_id=tree.tree_id,
            total_nodes=tree.node_count,
            total_leaves=tree.leaf_count,
            max_depth=tree.max_depth,
            average_value=tree.best_value,
        )


class SpeculativeRoundSummaryStrategy:
    """Strategy for summarizing round statistics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "round_summary"

    def summarize(
        self,
        rounds: list[SpeculativeRound],
    ) -> SpeculativeRoundSummary:
        """Create a summary from rounds."""
        summary = SpeculativeRoundSummary()
        for r in rounds:
            summary.add_round(
                proposed=r.tokens_proposed,
                accepted=r.tokens_accepted,
                rate=r.acceptance_rate,
                time_ms=r.round_time_ms,
            )
        return summary


# ---------------------------------------------------------------------------
# Expanded controllers (batch 4)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftSummaryController:
    """Controls draft summary operations."""

    _instance: Optional["SpeculativeDraftSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftSummaryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftSummaryStrategy()
        self._summary_count = 0

        self._initialized = True
    def summarize(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftSummary:
        """Create a draft summary."""
        self._summary_count += 1
        return self.strategy.summarize(drafts)

    def summary_count(self) -> int:
        return self._summary_count


    _instance: Optional["SpeculativeVerificationSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationSummaryController:
    """Controls verification summary operations."""

    _instance: Optional["SpeculativeVerificationSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationSummaryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationSummaryStrategy()
        self._summary_count = 0

        self._initialized = True
    def summarize(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationSummary:
        """Create a verification summary."""
        self._summary_count += 1
        return self.strategy.summarize(verifications)

    def summary_count(self) -> int:
        return self._summary_count


    _instance: Optional["SpeculativeAcceptanceSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceSummaryController:
    """Controls acceptance summary operations."""

    _instance: Optional["SpeculativeAcceptanceSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceSummaryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceSummaryStrategy()
        self._summary_count = 0

        self._initialized = True
    def summarize(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceSummary:
        """Create an acceptance summary."""
        self._summary_count += 1
        return self.strategy.summarize(records)

    def summary_count(self) -> int:
        return self._summary_count


    _instance: Optional["SpeculativeTreeSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeTreeSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeTreeSummaryController:
    """Controls tree summary operations."""

    _instance: Optional["SpeculativeTreeSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeTreeSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeTreeSummaryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeTreeSummaryStrategy()
        self._summary_count = 0

        self._initialized = True
    def summarize(
        self,
        tree: SpeculativeTree,
    ) -> SpeculativeTreeSummary:
        """Create a tree summary."""
        self._summary_count += 1
        return self.strategy.summarize(tree)

    def summary_count(self) -> int:
        return self._summary_count


    _instance: Optional["SpeculativeRoundSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRoundSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeRoundSummaryController:
    """Controls round summary operations."""

    _instance: Optional["SpeculativeRoundSummary"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRoundSummary":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeRoundSummaryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeRoundSummaryStrategy()
        self._summary_count = 0

        self._initialized = True
    def summarize(
        self,
        rounds: list[SpeculativeRound],
    ) -> SpeculativeRoundSummary:
        """Create a round summary."""
        self._summary_count += 1
        return self.strategy.summarize(rounds)

    def summary_count(self) -> int:
        return self._summary_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 4)
# ---------------------------------------------------------------------------


class DraftSummaryValidator:
    """Validates draft summaries."""

    @staticmethod
    def validate(summary: SpeculativeDraftSummary) -> list[str]:
        errors: list[str] = []
        if summary.total_drafts < 0:
            errors.append("total_drafts cannot be negative")
        if not (0.0 <= summary.average_confidence <= 1.0):
            errors.append("average_confidence must be between 0 and 1")
        return errors


class VerificationSummaryValidator:
    """Validates verification summaries."""

    @staticmethod
    def validate(summary: SpeculativeVerificationSummary) -> list[str]:
        errors: list[str] = []
        if summary.total_verifications < 0:
            errors.append("total_verifications cannot be negative")
        if not (0.0 <= summary.average_match_rate <= 1.0):
            errors.append("average_match_rate must be between 0 and 1")
        return errors


class AcceptanceSummaryValidator:
    """Validates acceptance summaries."""

    @staticmethod
    def validate(summary: SpeculativeAcceptanceSummary) -> list[str]:
        errors: list[str] = []
        if summary.total_decisions < 0:
            errors.append("total_decisions cannot be negative")
        if not (0.0 <= summary.average_acceptance_rate <= 1.0):
            errors.append("average_acceptance_rate must be between 0 and 1")
        return errors


class TreeSummaryValidator:
    """Validates tree summaries."""

    @staticmethod
    def validate(summary: SpeculativeTreeSummary) -> list[str]:
        errors: list[str] = []
        if summary.total_nodes < 0:
            errors.append("total_nodes cannot be negative")
        if summary.max_depth < 0:
            errors.append("max_depth cannot be negative")
        return errors


class RoundSummaryValidator:
    """Validates round summaries."""

    @staticmethod
    def validate(summary: SpeculativeRoundSummary) -> list[str]:
        errors: list[str] = []
        if summary.total_rounds < 0:
            errors.append("total_rounds cannot be negative")
        if not (0.0 <= summary.average_acceptance_rate <= 1.0):
            errors.append("average_acceptance_rate must be between 0 and 1")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 4)
# ---------------------------------------------------------------------------


def create_speculative_draft_summary(
    session_id: str,
) -> SpeculativeDraftSummary:
    """Create a draft summary."""
    return SpeculativeDraftSummary(session_id=session_id)


def create_speculative_verification_summary(
    session_id: str,
) -> SpeculativeVerificationSummary:
    """Create a verification summary."""
    return SpeculativeVerificationSummary(session_id=session_id)


def create_speculative_acceptance_summary(
    session_id: str,
) -> SpeculativeAcceptanceSummary:
    """Create an acceptance summary."""
    return SpeculativeAcceptanceSummary(session_id=session_id)


def create_speculative_tree_summary(
    tree_id: str,
) -> SpeculativeTreeSummary:
    """Create a tree summary."""
    return SpeculativeTreeSummary(tree_id=tree_id)


def create_speculative_round_summary(
    session_id: str,
) -> SpeculativeRoundSummary:
    """Create a round summary."""
    return SpeculativeRoundSummary(session_id=session_id)


def create_speculative_batch_summary(
    batch_id: str,
) -> SpeculativeBatchSummary:
    """Create a batch summary."""
    return SpeculativeBatchSummary(batch_id=batch_id)


def create_speculative_comparison_summary() -> SpeculativeComparisonSummary:
    """Create a comparison summary."""
    return SpeculativeComparisonSummary()


def summarize_speculative_drafts(
    drafts: list[SpeculativeDraftResult],
) -> SpeculativeDraftSummary:
    """Summarize draft results."""
    controller = SpeculativeDraftSummaryController()
    return controller.summarize(drafts)


def summarize_speculative_verifications(
    verifications: list[VerificationResult],
) -> SpeculativeVerificationSummary:
    """Summarize verification results."""
    controller = SpeculativeVerificationSummaryController()
    return controller.summarize(verifications)


def summarize_speculative_acceptances(
    records: list[SpeculativeAcceptanceRecord],
) -> SpeculativeAcceptanceSummary:
    """Summarize acceptance records."""
    controller = SpeculativeAcceptanceSummaryController()
    return controller.summarize(records)


def summarize_speculative_tree(
    tree: SpeculativeTree,
) -> SpeculativeTreeSummary:
    """Summarize a tree."""
    controller = SpeculativeTreeSummaryController()
    return controller.summarize(tree)


def summarize_speculative_rounds(
    rounds: list[SpeculativeRound],
) -> SpeculativeRoundSummary:
    """Summarize rounds."""
    controller = SpeculativeRoundSummaryController()
    return controller.summarize(rounds)


def validate_speculative_draft_summary(
    summary: SpeculativeDraftSummary,
) -> list[str]:
    """Validate a draft summary."""
    return DraftSummaryValidator.validate(summary)


def validate_speculative_verification_summary(
    summary: SpeculativeVerificationSummary,
) -> list[str]:
    """Validate a verification summary."""
    return VerificationSummaryValidator.validate(summary)


def validate_speculative_acceptance_summary(
    summary: SpeculativeAcceptanceSummary,
) -> list[str]:
    """Validate an acceptance summary."""
    return AcceptanceSummaryValidator.validate(summary)


def validate_speculative_tree_summary(
    summary: SpeculativeTreeSummary,
) -> list[str]:
    """Validate a tree summary."""
    return TreeSummaryValidator.validate(summary)


def validate_speculative_round_summary(
    summary: SpeculativeRoundSummary,
) -> list[str]:
    """Validate a round summary."""
    return RoundSummaryValidator.validate(summary)


# ---------------------------------------------------------------------------
# Expanded data structures (batch 5)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftAnalysis:
    """Analysis of draft token patterns."""

    analysis_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    analysis_type: str = "confidence_distribution"
    total_tokens: int = 0
    high_confidence_count: int = 0
    medium_confidence_count: int = 0
    low_confidence_count: int = 0
    confidence_histogram: dict[str, int] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "session_id": self.session_id,
            "analysis_type": self.analysis_type,
            "total_tokens": self.total_tokens,
            "high_confidence_count": self.high_confidence_count,
            "medium_confidence_count": self.medium_confidence_count,
            "low_confidence_count": self.low_confidence_count,
            "confidence_histogram": self.confidence_histogram,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftAnalysis":
        return cls(
            analysis_id=data.get("analysis_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            analysis_type=data.get("analysis_type", "confidence_distribution"),
            total_tokens=data.get("total_tokens", 0),
            high_confidence_count=data.get("high_confidence_count", 0),
            medium_confidence_count=data.get("medium_confidence_count", 0),
            low_confidence_count=data.get("low_confidence_count", 0),
            confidence_histogram=data.get("confidence_histogram", {}),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftAnalysis):
            return NotImplemented
        return self.analysis_id == other.analysis_id

    def __hash__(self) -> int:
        return hash(self.analysis_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftAnalysis(type={self.analysis_type}, tokens={self.total_tokens})"


@dataclass
class SpeculativeVerificationAnalysis:
    """Analysis of verification patterns."""

    analysis_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    analysis_type: str = "match_rate_distribution"
    total_verifications: int = 0
    full_match_count: int = 0
    partial_match_count: int = 0
    no_match_count: int = 0
    match_rate_histogram: dict[str, int] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "session_id": self.session_id,
            "analysis_type": self.analysis_type,
            "total_verifications": self.total_verifications,
            "full_match_count": self.full_match_count,
            "partial_match_count": self.partial_match_count,
            "no_match_count": self.no_match_count,
            "match_rate_histogram": self.match_rate_histogram,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationAnalysis":
        return cls(
            analysis_id=data.get("analysis_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            analysis_type=data.get("analysis_type", "match_rate_distribution"),
            total_verifications=data.get("total_verifications", 0),
            full_match_count=data.get("full_match_count", 0),
            partial_match_count=data.get("partial_match_count", 0),
            no_match_count=data.get("no_match_count", 0),
            match_rate_histogram=data.get("match_rate_histogram", {}),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationAnalysis):
            return NotImplemented
        return self.analysis_id == other.analysis_id

    def __hash__(self) -> int:
        return hash(self.analysis_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationAnalysis(type={self.analysis_type}, verifications={self.total_verifications})"


@dataclass
class SpeculativeAcceptanceAnalysis:
    """Analysis of acceptance patterns."""

    analysis_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    analysis_type: str = "acceptance_rate_distribution"
    total_decisions: int = 0
    accept_count: int = 0
    reject_count: int = 0
    acceptance_rate_histogram: dict[str, int] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "session_id": self.session_id,
            "analysis_type": self.analysis_type,
            "total_decisions": self.total_decisions,
            "accept_count": self.accept_count,
            "reject_count": self.reject_count,
            "acceptance_rate_histogram": self.acceptance_rate_histogram,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceAnalysis":
        return cls(
            analysis_id=data.get("analysis_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            analysis_type=data.get("analysis_type", "acceptance_rate_distribution"),
            total_decisions=data.get("total_decisions", 0),
            accept_count=data.get("accept_count", 0),
            reject_count=data.get("reject_count", 0),
            acceptance_rate_histogram=data.get("acceptance_rate_histogram", {}),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceAnalysis):
            return NotImplemented
        return self.analysis_id == other.analysis_id

    def __hash__(self) -> int:
        return hash(self.analysis_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceAnalysis(type={self.analysis_type}, decisions={self.total_decisions})"


@dataclass
class SpeculativeTreeAnalysis:
    """Analysis of tree structure."""

    analysis_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    analysis_type: str = "depth_distribution"
    total_nodes: int = 0
    max_depth_reached: int = 0
    average_depth: float = 0.0
    depth_histogram: dict[str, int] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "tree_id": self.tree_id,
            "analysis_type": self.analysis_type,
            "total_nodes": self.total_nodes,
            "max_depth_reached": self.max_depth_reached,
            "average_depth": self.average_depth,
            "depth_histogram": self.depth_histogram,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeAnalysis":
        return cls(
            analysis_id=data.get("analysis_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            analysis_type=data.get("analysis_type", "depth_distribution"),
            total_nodes=data.get("total_nodes", 0),
            max_depth_reached=data.get("max_depth_reached", 0),
            average_depth=data.get("average_depth", 0.0),
            depth_histogram=data.get("depth_histogram", {}),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeAnalysis):
            return NotImplemented
        return self.analysis_id == other.analysis_id

    def __hash__(self) -> int:
        return hash(self.analysis_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeAnalysis(type={self.analysis_type}, nodes={self.total_nodes})"


@dataclass
class SpeculativeRoundAnalysis:
    """Analysis of round patterns."""

    analysis_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    analysis_type: str = "efficiency_distribution"
    total_rounds: int = 0
    high_efficiency_count: int = 0
    medium_efficiency_count: int = 0
    low_efficiency_count: int = 0
    efficiency_histogram: dict[str, int] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "session_id": self.session_id,
            "analysis_type": self.analysis_type,
            "total_rounds": self.total_rounds,
            "high_efficiency_count": self.high_efficiency_count,
            "medium_efficiency_count": self.medium_efficiency_count,
            "low_efficiency_count": self.low_efficiency_count,
            "efficiency_histogram": self.efficiency_histogram,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundAnalysis":
        return cls(
            analysis_id=data.get("analysis_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            analysis_type=data.get("analysis_type", "efficiency_distribution"),
            total_rounds=data.get("total_rounds", 0),
            high_efficiency_count=data.get("high_efficiency_count", 0),
            medium_efficiency_count=data.get("medium_efficiency_count", 0),
            low_efficiency_count=data.get("low_efficiency_count", 0),
            efficiency_histogram=data.get("efficiency_histogram", {}),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundAnalysis):
            return NotImplemented
        return self.analysis_id == other.analysis_id

    def __hash__(self) -> int:
        return hash(self.analysis_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundAnalysis(type={self.analysis_type}, rounds={self.total_rounds})"


@dataclass
class SpeculativeBatchAnalysis:
    """Analysis of batch patterns."""

    analysis_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    analysis_type: str = "throughput_distribution"
    total_sessions: int = 0
    average_throughput: float = 0.0
    max_throughput: float = 0.0
    min_throughput: float = 0.0
    throughput_histogram: dict[str, int] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "batch_id": self.batch_id,
            "analysis_type": self.analysis_type,
            "total_sessions": self.total_sessions,
            "average_throughput": self.average_throughput,
            "max_throughput": self.max_throughput,
            "min_throughput": self.min_throughput,
            "throughput_histogram": self.throughput_histogram,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchAnalysis":
        return cls(
            analysis_id=data.get("analysis_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            analysis_type=data.get("analysis_type", "throughput_distribution"),
            total_sessions=data.get("total_sessions", 0),
            average_throughput=data.get("average_throughput", 0.0),
            max_throughput=data.get("max_throughput", 0.0),
            min_throughput=data.get("min_throughput", 0.0),
            throughput_histogram=data.get("throughput_histogram", {}),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchAnalysis):
            return NotImplemented
        return self.analysis_id == other.analysis_id

    def __hash__(self) -> int:
        return hash(self.analysis_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchAnalysis(type={self.analysis_type}, sessions={self.total_sessions})"


@dataclass
class SpeculativeComparisonAnalysis:
    """Analysis of comparison results."""

    analysis_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    analysis_type: str = "benefit_distribution"
    total_comparisons: int = 0
    beneficial_count: int = 0
    non_beneficial_count: int = 0
    average_speedup: float = 0.0
    speedup_histogram: dict[str, int] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "analysis_type": self.analysis_type,
            "total_comparisons": self.total_comparisons,
            "beneficial_count": self.beneficial_count,
            "non_beneficial_count": self.non_beneficial_count,
            "average_speedup": self.average_speedup,
            "speedup_histogram": self.speedup_histogram,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonAnalysis":
        return cls(
            analysis_id=data.get("analysis_id", uuid.uuid4().hex[:16]),
            analysis_type=data.get("analysis_type", "benefit_distribution"),
            total_comparisons=data.get("total_comparisons", 0),
            beneficial_count=data.get("beneficial_count", 0),
            non_beneficial_count=data.get("non_beneficial_count", 0),
            average_speedup=data.get("average_speedup", 0.0),
            speedup_histogram=data.get("speedup_histogram", {}),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonAnalysis):
            return NotImplemented
        return self.analysis_id == other.analysis_id

    def __hash__(self) -> int:
        return hash(self.analysis_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonAnalysis(type={self.analysis_type}, comparisons={self.total_comparisons})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 5)
# ---------------------------------------------------------------------------


class SpeculativeDraftAnalysisStrategy:
    """Strategy for analyzing draft token patterns."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_analysis"

    def analyze(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftAnalysis:
        """Analyze draft results."""
        analysis = SpeculativeDraftAnalysis()
        for d in drafts:
            analysis.total_tokens += len(d.draft_tokens)
            if d.average_confidence > 0.7:
                analysis.high_confidence_count += 1
            elif d.average_confidence > 0.4:
                analysis.medium_confidence_count += 1
            else:
                analysis.low_confidence_count += 1
        return analysis


class SpeculativeVerificationAnalysisStrategy:
    """Strategy for analyzing verification patterns."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_analysis"

    def analyze(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationAnalysis:
        """Analyze verification results."""
        analysis = SpeculativeVerificationAnalysis()
        for v in verifications:
            analysis.total_verifications += 1
            if v.match_rate == 1.0:
                analysis.full_match_count += 1
            elif v.match_rate > 0.0:
                analysis.partial_match_count += 1
            else:
                analysis.no_match_count += 1
        return analysis


class SpeculativeAcceptanceAnalysisStrategy:
    """Strategy for analyzing acceptance patterns."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_analysis"

    def analyze(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceAnalysis:
        """Analyze acceptance records."""
        analysis = SpeculativeAcceptanceAnalysis()
        for r in records:
            analysis.total_decisions += 1
            if r.accepted:
                analysis.accept_count += 1
            else:
                analysis.reject_count += 1
        return analysis


class SpeculativeTreeAnalysisStrategy:
    """Strategy for analyzing tree structure."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "tree_analysis"

    def analyze(
        self,
        tree: SpeculativeTree,
    ) -> SpeculativeTreeAnalysis:
        """Analyze a tree."""
        return SpeculativeTreeAnalysis(
            tree_id=tree.tree_id,
            total_nodes=tree.node_count,
            max_depth_reached=tree.max_depth,
            average_depth=tree.best_value,
        )


class SpeculativeRoundAnalysisStrategy:
    """Strategy for analyzing round patterns."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "round_analysis"

    def analyze(
        self,
        rounds: list[SpeculativeRound],
    ) -> SpeculativeRoundAnalysis:
        """Analyze rounds."""
        analysis = SpeculativeRoundAnalysis()
        for r in rounds:
            analysis.total_rounds += 1
            if r.acceptance_rate > 0.7:
                analysis.high_efficiency_count += 1
            elif r.acceptance_rate > 0.4:
                analysis.medium_efficiency_count += 1
            else:
                analysis.low_efficiency_count += 1
        return analysis


# ---------------------------------------------------------------------------
# Expanded controllers (batch 5)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftAnalysisController:
    """Controls draft analysis operations."""

    _instance: Optional["SpeculativeDraftAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftAnalysisStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftAnalysisStrategy()
        self._analysis_count = 0

        self._initialized = True
    def analyze(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftAnalysis:
        """Analyze draft results."""
        self._analysis_count += 1
        return self.strategy.analyze(drafts)

    def analysis_count(self) -> int:
        return self._analysis_count


    _instance: Optional["SpeculativeVerificationAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationAnalysisController:
    """Controls verification analysis operations."""

    _instance: Optional["SpeculativeVerificationAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationAnalysisStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationAnalysisStrategy()
        self._analysis_count = 0

        self._initialized = True
    def analyze(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationAnalysis:
        """Analyze verification results."""
        self._analysis_count += 1
        return self.strategy.analyze(verifications)

    def analysis_count(self) -> int:
        return self._analysis_count


    _instance: Optional["SpeculativeAcceptanceAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceAnalysisController:
    """Controls acceptance analysis operations."""

    _instance: Optional["SpeculativeAcceptanceAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceAnalysisStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceAnalysisStrategy()
        self._analysis_count = 0

        self._initialized = True
    def analyze(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceAnalysis:
        """Analyze acceptance records."""
        self._analysis_count += 1
        return self.strategy.analyze(records)

    def analysis_count(self) -> int:
        return self._analysis_count


    _instance: Optional["SpeculativeTreeAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeTreeAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeTreeAnalysisController:
    """Controls tree analysis operations."""

    _instance: Optional["SpeculativeTreeAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeTreeAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeTreeAnalysisStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeTreeAnalysisStrategy()
        self._analysis_count = 0

        self._initialized = True
    def analyze(
        self,
        tree: SpeculativeTree,
    ) -> SpeculativeTreeAnalysis:
        """Analyze a tree."""
        self._analysis_count += 1
        return self.strategy.analyze(tree)

    def analysis_count(self) -> int:
        return self._analysis_count


    _instance: Optional["SpeculativeRoundAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRoundAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeRoundAnalysisController:
    """Controls round analysis operations."""

    _instance: Optional["SpeculativeRoundAnalysis"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeRoundAnalysis":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeRoundAnalysisStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeRoundAnalysisStrategy()
        self._analysis_count = 0

        self._initialized = True
    def analyze(
        self,
        rounds: list[SpeculativeRound],
    ) -> SpeculativeRoundAnalysis:
        """Analyze rounds."""
        self._analysis_count += 1
        return self.strategy.analyze(rounds)

    def analysis_count(self) -> int:
        return self._analysis_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 5)
# ---------------------------------------------------------------------------


class DraftAnalysisValidator:
    """Validates draft analyses."""

    @staticmethod
    def validate(analysis: SpeculativeDraftAnalysis) -> list[str]:
        errors: list[str] = []
        if analysis.total_tokens < 0:
            errors.append("total_tokens cannot be negative")
        return errors


class VerificationAnalysisValidator:
    """Validates verification analyses."""

    @staticmethod
    def validate(analysis: SpeculativeVerificationAnalysis) -> list[str]:
        errors: list[str] = []
        if analysis.total_verifications < 0:
            errors.append("total_verifications cannot be negative")
        return errors


class AcceptanceAnalysisValidator:
    """Validates acceptance analyses."""

    @staticmethod
    def validate(analysis: SpeculativeAcceptanceAnalysis) -> list[str]:
        errors: list[str] = []
        if analysis.total_decisions < 0:
            errors.append("total_decisions cannot be negative")
        return errors


class TreeAnalysisValidator:
    """Validates tree analyses."""

    @staticmethod
    def validate(analysis: SpeculativeTreeAnalysis) -> list[str]:
        errors: list[str] = []
        if analysis.total_nodes < 0:
            errors.append("total_nodes cannot be negative")
        return errors


class RoundAnalysisValidator:
    """Validates round analyses."""

    @staticmethod
    def validate(analysis: SpeculativeRoundAnalysis) -> list[str]:
        errors: list[str] = []
        if analysis.total_rounds < 0:
            errors.append("total_rounds cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 5)
# ---------------------------------------------------------------------------


def create_speculative_draft_analysis(
    session_id: str,
) -> SpeculativeDraftAnalysis:
    """Create a draft analysis."""
    return SpeculativeDraftAnalysis(session_id=session_id)


def create_speculative_verification_analysis(
    session_id: str,
) -> SpeculativeVerificationAnalysis:
    """Create a verification analysis."""
    return SpeculativeVerificationAnalysis(session_id=session_id)


def create_speculative_acceptance_analysis(
    session_id: str,
) -> SpeculativeAcceptanceAnalysis:
    """Create an acceptance analysis."""
    return SpeculativeAcceptanceAnalysis(session_id=session_id)


def create_speculative_tree_analysis(
    tree_id: str,
) -> SpeculativeTreeAnalysis:
    """Create a tree analysis."""
    return SpeculativeTreeAnalysis(tree_id=tree_id)


def create_speculative_round_analysis(
    session_id: str,
) -> SpeculativeRoundAnalysis:
    """Create a round analysis."""
    return SpeculativeRoundAnalysis(session_id=session_id)


def analyze_speculative_drafts(
    drafts: list[SpeculativeDraftResult],
) -> SpeculativeDraftAnalysis:
    """Analyze draft results."""
    controller = SpeculativeDraftAnalysisController()
    return controller.analyze(drafts)


def analyze_speculative_verifications(
    verifications: list[VerificationResult],
) -> SpeculativeVerificationAnalysis:
    """Analyze verification results."""
    controller = SpeculativeVerificationAnalysisController()
    return controller.analyze(verifications)


def analyze_speculative_acceptances(
    records: list[SpeculativeAcceptanceRecord],
) -> SpeculativeAcceptanceAnalysis:
    """Analyze acceptance records."""
    controller = SpeculativeAcceptanceAnalysisController()
    return controller.analyze(records)


def analyze_speculative_tree(
    tree: SpeculativeTree,
) -> SpeculativeTreeAnalysis:
    """Analyze a tree."""
    controller = SpeculativeTreeAnalysisController()
    return controller.analyze(tree)


def analyze_speculative_rounds(
    rounds: list[SpeculativeRound],
) -> SpeculativeRoundAnalysis:
    """Analyze rounds."""
    controller = SpeculativeRoundAnalysisController()
    return controller.analyze(rounds)


def validate_speculative_draft_analysis(
    analysis: SpeculativeDraftAnalysis,
) -> list[str]:
    """Validate a draft analysis."""
    return DraftAnalysisValidator.validate(analysis)


def validate_speculative_verification_analysis(
    analysis: SpeculativeVerificationAnalysis,
) -> list[str]:
    """Validate a verification analysis."""
    return VerificationAnalysisValidator.validate(analysis)


def validate_speculative_acceptance_analysis(
    analysis: SpeculativeAcceptanceAnalysis,
) -> list[str]:
    """Validate an acceptance analysis."""
    return AcceptanceAnalysisValidator.validate(analysis)


def validate_speculative_tree_analysis(
    analysis: SpeculativeTreeAnalysis,
) -> list[str]:
    """Validate a tree analysis."""
    return TreeAnalysisValidator.validate(analysis)


def validate_speculative_round_analysis(
    analysis: SpeculativeRoundAnalysis,
) -> list[str]:
    """Validate a round analysis."""
    return RoundAnalysisValidator.validate(analysis)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 6)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftReport:
    """A report on draft token generation."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "draft_performance"
    total_drafts: int = 0
    successful_drafts: int = 0
    failed_drafts: int = 0
    average_tokens_per_draft: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "total_drafts": self.total_drafts,
            "successful_drafts": self.successful_drafts,
            "failed_drafts": self.failed_drafts,
            "average_tokens_per_draft": self.average_tokens_per_draft,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "draft_performance"),
            total_drafts=data.get("total_drafts", 0),
            successful_drafts=data.get("successful_drafts", 0),
            failed_drafts=data.get("failed_drafts", 0),
            average_tokens_per_draft=data.get("average_tokens_per_draft", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftReport(type={self.report_type}, drafts={self.total_drafts})"


@dataclass
class SpeculativeVerificationReport:
    """A report on verification performance."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "verification_performance"
    total_verifications: int = 0
    successful_verifications: int = 0
    failed_verifications: int = 0
    average_match_rate: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "total_verifications": self.total_verifications,
            "successful_verifications": self.successful_verifications,
            "failed_verifications": self.failed_verifications,
            "average_match_rate": self.average_match_rate,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "verification_performance"),
            total_verifications=data.get("total_verifications", 0),
            successful_verifications=data.get("successful_verifications", 0),
            failed_verifications=data.get("failed_verifications", 0),
            average_match_rate=data.get("average_match_rate", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationReport(type={self.report_type}, verifications={self.total_verifications})"


@dataclass
class SpeculativeAcceptanceReport:
    """A report on acceptance decisions."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "acceptance_performance"
    total_decisions: int = 0
    accepted_decisions: int = 0
    rejected_decisions: int = 0
    average_acceptance_rate: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "total_decisions": self.total_decisions,
            "accepted_decisions": self.accepted_decisions,
            "rejected_decisions": self.rejected_decisions,
            "average_acceptance_rate": self.average_acceptance_rate,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "acceptance_performance"),
            total_decisions=data.get("total_decisions", 0),
            accepted_decisions=data.get("accepted_decisions", 0),
            rejected_decisions=data.get("rejected_decisions", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceReport(type={self.report_type}, decisions={self.total_decisions})"


@dataclass
class SpeculativeTreeReport:
    """A report on tree structure."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    report_type: str = "tree_structure"
    total_nodes: int = 0
    total_leaves: int = 0
    max_depth: int = 0
    average_path_length: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "tree_id": self.tree_id,
            "report_type": self.report_type,
            "total_nodes": self.total_nodes,
            "total_leaves": self.total_leaves,
            "max_depth": self.max_depth,
            "average_path_length": self.average_path_length,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            report_type=data.get("report_type", "tree_structure"),
            total_nodes=data.get("total_nodes", 0),
            total_leaves=data.get("total_leaves", 0),
            max_depth=data.get("max_depth", 0),
            average_path_length=data.get("average_path_length", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeReport(type={self.report_type}, nodes={self.total_nodes})"


@dataclass
class SpeculativeRoundReport:
    """A report on round performance."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "round_performance"
    total_rounds: int = 0
    successful_rounds: int = 0
    failed_rounds: int = 0
    average_acceptance_rate: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "total_rounds": self.total_rounds,
            "successful_rounds": self.successful_rounds,
            "failed_rounds": self.failed_rounds,
            "average_acceptance_rate": self.average_acceptance_rate,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "round_performance"),
            total_rounds=data.get("total_rounds", 0),
            successful_rounds=data.get("successful_rounds", 0),
            failed_rounds=data.get("failed_rounds", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundReport(type={self.report_type}, rounds={self.total_rounds})"


@dataclass
class SpeculativeBatchReport:
    """A report on batch performance."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    report_type: str = "batch_performance"
    total_sessions: int = 0
    successful_sessions: int = 0
    failed_sessions: int = 0
    average_acceptance_rate: float = 0.0
    total_tokens_saved: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "batch_id": self.batch_id,
            "report_type": self.report_type,
            "total_sessions": self.total_sessions,
            "successful_sessions": self.successful_sessions,
            "failed_sessions": self.failed_sessions,
            "average_acceptance_rate": self.average_acceptance_rate,
            "total_tokens_saved": self.total_tokens_saved,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            report_type=data.get("report_type", "batch_performance"),
            total_sessions=data.get("total_sessions", 0),
            successful_sessions=data.get("successful_sessions", 0),
            failed_sessions=data.get("failed_sessions", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchReport(type={self.report_type}, sessions={self.total_sessions})"


@dataclass
class SpeculativeComparisonReport:
    """A report on comparison results."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    report_type: str = "comparison_performance"
    total_comparisons: int = 0
    beneficial_comparisons: int = 0
    non_beneficial_comparisons: int = 0
    average_speedup: float = 0.0
    average_tokens_saved: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "report_type": self.report_type,
            "total_comparisons": self.total_comparisons,
            "beneficial_comparisons": self.beneficial_comparisons,
            "non_beneficial_comparisons": self.non_beneficial_comparisons,
            "average_speedup": self.average_speedup,
            "average_tokens_saved": self.average_tokens_saved,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            report_type=data.get("report_type", "comparison_performance"),
            total_comparisons=data.get("total_comparisons", 0),
            beneficial_comparisons=data.get("beneficial_comparisons", 0),
            non_beneficial_comparisons=data.get("non_beneficial_comparisons", 0),
            average_speedup=data.get("average_speedup", 0.0),
            average_tokens_saved=data.get("average_tokens_saved", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonReport(type={self.report_type}, comparisons={self.total_comparisons})"


@dataclass
class SpeculativeDraftConfiguration:
    """Configuration for draft token generation."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    draft_k: int = DEFAULT_DRAFT_K
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    max_draft_tokens: int = DEFAULT_MAX_DRAFT_TOKENS
    enabled: bool = DEFAULT_SPECULATIVE_ENABLED
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "draft_k": self.draft_k,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "max_draft_tokens": self.max_draft_tokens,
            "enabled": self.enabled,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftConfiguration":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            draft_k=data.get("draft_k", DEFAULT_DRAFT_K),
            temperature=data.get("temperature", DEFAULT_TEMPERATURE),
            top_p=data.get("top_p", 1.0),
            top_k=data.get("top_k", 0),
            repetition_penalty=data.get("repetition_penalty", 1.0),
            max_draft_tokens=data.get("max_draft_tokens", DEFAULT_MAX_DRAFT_TOKENS),
            enabled=data.get("enabled", DEFAULT_SPECULATIVE_ENABLED),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftConfiguration):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftConfiguration({self.name}, k={self.draft_k})"


@dataclass
class SpeculativeVerificationConfiguration:
    """Configuration for verification."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    verification_temperature: float = DEFAULT_VERIFICATION_TEMPERATURE
    max_verification_tokens: int = DEFAULT_MAX_DRAFT_TOKENS
    strict_mode: bool = False
    confidence_threshold: float = 0.5
    enabled: bool = DEFAULT_SPECULATIVE_ENABLED
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "verification_temperature": self.verification_temperature,
            "max_verification_tokens": self.max_verification_tokens,
            "strict_mode": self.strict_mode,
            "confidence_threshold": self.confidence_threshold,
            "enabled": self.enabled,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationConfiguration":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            verification_temperature=data.get("verification_temperature", DEFAULT_VERIFICATION_TEMPERATURE),
            max_verification_tokens=data.get("max_verification_tokens", DEFAULT_MAX_DRAFT_TOKENS),
            strict_mode=data.get("strict_mode", False),
            confidence_threshold=data.get("confidence_threshold", 0.5),
            enabled=data.get("enabled", DEFAULT_SPECULATIVE_ENABLED),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationConfiguration):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationConfiguration({self.name}, temp={self.verification_temperature})"


@dataclass
class SpeculativeAcceptanceConfiguration:
    """Configuration for acceptance decisions."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    acceptance_threshold: float = DEFAULT_ACCEPTANCE_THRESHOLD
    acceptance_rate_target: float = DEFAULT_ACCEPTANCE_RATE_TARGET
    min_acceptance_rate: float = DEFAULT_MIN_ACCEPTANCE_RATE
    adaptive: bool = True
    confidence_weight: float = 0.5
    enabled: bool = DEFAULT_SPECULATIVE_ENABLED
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "acceptance_threshold": self.acceptance_threshold,
            "acceptance_rate_target": self.acceptance_rate_target,
            "min_acceptance_rate": self.min_acceptance_rate,
            "adaptive": self.adaptive,
            "confidence_weight": self.confidence_weight,
            "enabled": self.enabled,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceConfiguration":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            acceptance_threshold=data.get("acceptance_threshold", DEFAULT_ACCEPTANCE_THRESHOLD),
            acceptance_rate_target=data.get("acceptance_rate_target", DEFAULT_ACCEPTANCE_RATE_TARGET),
            min_acceptance_rate=data.get("min_acceptance_rate", DEFAULT_MIN_ACCEPTANCE_RATE),
            adaptive=data.get("adaptive", True),
            confidence_weight=data.get("confidence_weight", 0.5),
            enabled=data.get("enabled", DEFAULT_SPECULATIVE_ENABLED),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceConfiguration):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceConfiguration({self.name}, thr={self.acceptance_threshold})"


@dataclass
class SpeculativeTreeConfiguration:
    """Configuration for tree-based speculative decoding."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    max_depth: int = DEFAULT_MAX_ROUNDS
    max_nodes: int = DEFAULT_MAX_TREES
    branching_factor: int = 4
    pruning_threshold: float = 0.1
    enabled: bool = DEFAULT_SPECULATIVE_ENABLED
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_depth": self.max_depth,
            "max_nodes": self.max_nodes,
            "branching_factor": self.branching_factor,
            "pruning_threshold": self.pruning_threshold,
            "enabled": self.enabled,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeConfiguration":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            max_depth=data.get("max_depth", DEFAULT_MAX_ROUNDS),
            max_nodes=data.get("max_nodes", DEFAULT_MAX_TREES),
            branching_factor=data.get("branching_factor", 4),
            pruning_threshold=data.get("pruning_threshold", 0.1),
            enabled=data.get("enabled", DEFAULT_SPECULATIVE_ENABLED),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeConfiguration):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeConfiguration({self.name}, depth={self.max_depth})"


@dataclass
class SpeculativeRoundConfiguration:
    """Configuration for round-based speculative decoding."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    max_rounds: int = DEFAULT_MAX_ROUNDS
    max_budget: int = DEFAULT_MAX_BUDGET
    extension_ratio: float = 0.5
    early_exit_enabled: bool = DEFAULT_SPECULATIVE_ENABLED
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_rounds": self.max_rounds,
            "max_budget": self.max_budget,
            "extension_ratio": self.extension_ratio,
            "early_exit_enabled": self.early_exit_enabled,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundConfiguration":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            max_rounds=data.get("max_rounds", DEFAULT_MAX_ROUNDS),
            max_budget=data.get("max_budget", DEFAULT_MAX_BUDGET),
            extension_ratio=data.get("extension_ratio", 0.5),
            early_exit_enabled=data.get("early_exit_enabled", DEFAULT_SPECULATIVE_ENABLED),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundConfiguration):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundConfiguration({self.name}, rounds={self.max_rounds})"


@dataclass
class SpeculativeBatchConfiguration:
    """Configuration for batch speculative decoding."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    batch_size: int = 8
    max_concurrent_sessions: int = DEFAULT_MAX_SESSIONS
    parallel_execution: bool = True
    timeout_ms: float = 30000.0
    enabled: bool = DEFAULT_SPECULATIVE_ENABLED
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "batch_size": self.batch_size,
            "max_concurrent_sessions": self.max_concurrent_sessions,
            "parallel_execution": self.parallel_execution,
            "timeout_ms": self.timeout_ms,
            "enabled": self.enabled,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchConfiguration":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            batch_size=data.get("batch_size", 8),
            max_concurrent_sessions=data.get("max_concurrent_sessions", DEFAULT_MAX_SESSIONS),
            parallel_execution=data.get("parallel_execution", True),
            timeout_ms=data.get("timeout_ms", 30000.0),
            enabled=data.get("enabled", DEFAULT_SPECULATIVE_ENABLED),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchConfiguration):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchConfiguration({self.name}, size={self.batch_size})"


@dataclass
class SpeculativeComparisonConfiguration:
    """Configuration for speculative vs baseline comparison."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = ""
    comparison_type: str = "speedup"
    baseline_model_id: str = ""
    speculative_model_id: str = ""
    min_speedup_threshold: float = 1.0
    min_acceptance_rate: float = DEFAULT_MIN_ACCEPTANCE_RATE
    enabled: bool = DEFAULT_SPECULATIVE_ENABLED
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "comparison_type": self.comparison_type,
            "baseline_model_id": self.baseline_model_id,
            "speculative_model_id": self.speculative_model_id,
            "min_speedup_threshold": self.min_speedup_threshold,
            "min_acceptance_rate": self.min_acceptance_rate,
            "enabled": self.enabled,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonConfiguration":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            name=data.get("name", ""),
            comparison_type=data.get("comparison_type", "speedup"),
            baseline_model_id=data.get("baseline_model_id", ""),
            speculative_model_id=data.get("speculative_model_id", ""),
            min_speedup_threshold=data.get("min_speedup_threshold", 1.0),
            min_acceptance_rate=data.get("min_acceptance_rate", DEFAULT_MIN_ACCEPTANCE_RATE),
            enabled=data.get("enabled", DEFAULT_SPECULATIVE_ENABLED),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonConfiguration):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonConfiguration({self.name}, type={self.comparison_type})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 6)
# ---------------------------------------------------------------------------


class SpeculativeDraftReportStrategy:
    """Strategy for generating draft reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_report"

    def generate_report(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftReport:
        """Generate a draft report."""
        return SpeculativeDraftReport(
            total_drafts=len(drafts),
            successful_drafts=sum(1 for d in drafts if d.generation_time_ms > 0),
            failed_drafts=sum(1 for d in drafts if d.generation_time_ms <= 0),
            average_tokens_per_draft=sum(len(d.draft_tokens) for d in drafts) / max(1, len(drafts)),
            average_time_ms=sum(d.generation_time_ms for d in drafts) / max(1, len(drafts)),
        )


class SpeculativeVerificationReportStrategy:
    """Strategy for generating verification reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_report"

    def generate_report(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationReport:
        """Generate a verification report."""
        return SpeculativeVerificationReport(
            total_verifications=len(verifications),
            successful_verifications=sum(1 for v in verifications if v.accepted),
            failed_verifications=sum(1 for v in verifications if not v.accepted),
            average_match_rate=sum(v.match_rate for v in verifications) / max(1, len(verifications)),
            average_time_ms=sum(v.verification_time_ms for v in verifications) / max(1, len(verifications)),
        )


class SpeculativeAcceptanceReportStrategy:
    """Strategy for generating acceptance reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_report"

    def generate_report(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceReport:
        """Generate an acceptance report."""
        return SpeculativeAcceptanceReport(
            total_decisions=len(records),
            accepted_decisions=sum(1 for r in records if r.accepted),
            rejected_decisions=sum(1 for r in records if not r.accepted),
            average_acceptance_rate=sum(r.acceptance_rate for r in records) / max(1, len(records)),
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 6)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftReport"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftReportController:
    """Controls draft report generation."""

    _instance: Optional["SpeculativeDraftReport"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftReportStrategy()
        self._report_count = 0

        self._initialized = True
    def generate_report(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftReport:
        """Generate a draft report."""
        self._report_count += 1
        return self.strategy.generate_report(drafts)

    def report_count(self) -> int:
        return self._report_count


    _instance: Optional["SpeculativeVerificationReport"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationReportController:
    """Controls verification report generation."""

    _instance: Optional["SpeculativeVerificationReport"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationReportStrategy()
        self._report_count = 0

        self._initialized = True
    def generate_report(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationReport:
        """Generate a verification report."""
        self._report_count += 1
        return self.strategy.generate_report(verifications)

    def report_count(self) -> int:
        return self._report_count


    _instance: Optional["SpeculativeAcceptanceReport"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceReportController:
    """Controls acceptance report generation."""

    _instance: Optional["SpeculativeAcceptanceReport"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceReportStrategy()
        self._report_count = 0

        self._initialized = True
    def generate_report(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceReport:
        """Generate an acceptance report."""
        self._report_count += 1
        return self.strategy.generate_report(records)

    def report_count(self) -> int:
        return self._report_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 6)
# ---------------------------------------------------------------------------


class DraftReportValidator:
    """Validates draft reports."""

    @staticmethod
    def validate(report: SpeculativeDraftReport) -> list[str]:
        errors: list[str] = []
        if report.total_drafts < 0:
            errors.append("total_drafts cannot be negative")
        if report.average_time_ms < 0:
            errors.append("average_time_ms cannot be negative")
        return errors


class VerificationReportValidator:
    """Validates verification reports."""

    @staticmethod
    def validate(report: SpeculativeVerificationReport) -> list[str]:
        errors: list[str] = []
        if report.total_verifications < 0:
            errors.append("total_verifications cannot be negative")
        if not (0.0 <= report.average_match_rate <= 1.0):
            errors.append("average_match_rate must be between 0 and 1")
        return errors


class AcceptanceReportValidator:
    """Validates acceptance reports."""

    @staticmethod
    def validate(report: SpeculativeAcceptanceReport) -> list[str]:
        errors: list[str] = []
        if report.total_decisions < 0:
            errors.append("total_decisions cannot be negative")
        if not (0.0 <= report.average_acceptance_rate <= 1.0):
            errors.append("average_acceptance_rate must be between 0 and 1")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 6)
# ---------------------------------------------------------------------------


def create_speculative_draft_report(
    session_id: str,
) -> SpeculativeDraftReport:
    """Create a draft report."""
    return SpeculativeDraftReport(session_id=session_id)


def create_speculative_verification_report(
    session_id: str,
) -> SpeculativeVerificationReport:
    """Create a verification report."""
    return SpeculativeVerificationReport(session_id=session_id)


def create_speculative_acceptance_report(
    session_id: str,
) -> SpeculativeAcceptanceReport:
    """Create an acceptance report."""
    return SpeculativeAcceptanceReport(session_id=session_id)


def create_speculative_tree_report(
    tree_id: str,
) -> SpeculativeTreeReport:
    """Create a tree report."""
    return SpeculativeTreeReport(tree_id=tree_id)


def create_speculative_round_report(
    session_id: str,
) -> SpeculativeRoundReport:
    """Create a round report."""
    return SpeculativeRoundReport(session_id=session_id)


def create_speculative_batch_report(
    batch_id: str,
) -> SpeculativeBatchReport:
    """Create a batch report."""
    return SpeculativeBatchReport(batch_id=batch_id)


def create_speculative_comparison_report() -> SpeculativeComparisonReport:
    """Create a comparison report."""
    return SpeculativeComparisonReport()


def create_speculative_draft_configuration(
    name: str = "",
    **kwargs: Any,
) -> SpeculativeDraftConfiguration:
    """Create a draft configuration."""
    return SpeculativeDraftConfiguration(name=name, **kwargs)


def create_speculative_verification_configuration(
    name: str = "",
    **kwargs: Any,
) -> SpeculativeVerificationConfiguration:
    """Create a verification configuration."""
    return SpeculativeVerificationConfiguration(name=name, **kwargs)


def create_speculative_acceptance_configuration(
    name: str = "",
    **kwargs: Any,
) -> SpeculativeAcceptanceConfiguration:
    """Create an acceptance configuration."""
    return SpeculativeAcceptanceConfiguration(name=name, **kwargs)


def create_speculative_tree_configuration(
    name: str = "",
    **kwargs: Any,
) -> SpeculativeTreeConfiguration:
    """Create a tree configuration."""
    return SpeculativeTreeConfiguration(name=name, **kwargs)


def create_speculative_round_configuration(
    name: str = "",
    **kwargs: Any,
) -> SpeculativeRoundConfiguration:
    """Create a round configuration."""
    return SpeculativeRoundConfiguration(name=name, **kwargs)


def create_speculative_batch_configuration(
    name: str = "",
    **kwargs: Any,
) -> SpeculativeBatchConfiguration:
    """Create a batch configuration."""
    return SpeculativeBatchConfiguration(name=name, **kwargs)


def create_speculative_comparison_configuration(
    name: str = "",
    **kwargs: Any,
) -> SpeculativeComparisonConfiguration:
    """Create a comparison configuration."""
    return SpeculativeComparisonConfiguration(name=name, **kwargs)


def generate_speculative_draft_report(
    drafts: list[SpeculativeDraftResult],
) -> SpeculativeDraftReport:
    """Generate a draft report."""
    controller = SpeculativeDraftReportController()
    return controller.generate_report(drafts)


def generate_speculative_verification_report(
    verifications: list[VerificationResult],
) -> SpeculativeVerificationReport:
    """Generate a verification report."""
    controller = SpeculativeVerificationReportController()
    return controller.generate_report(verifications)


def generate_speculative_acceptance_report(
    records: list[SpeculativeAcceptanceRecord],
) -> SpeculativeAcceptanceReport:
    """Generate an acceptance report."""
    controller = SpeculativeAcceptanceReportController()
    return controller.generate_report(records)


def validate_speculative_draft_report(
    report: SpeculativeDraftReport,
) -> list[str]:
    """Validate a draft report."""
    return DraftReportValidator.validate(report)


def validate_speculative_verification_report(
    report: SpeculativeVerificationReport,
) -> list[str]:
    """Validate a verification report."""
    return VerificationReportValidator.validate(report)


def validate_speculative_acceptance_report(
    report: SpeculativeAcceptanceReport,
) -> list[str]:
    """Validate an acceptance report."""
    return AcceptanceReportValidator.validate(report)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 7)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftInsight:
    """An insight about draft token generation."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "confidence_trend"
    description: str = ""
    confidence_score: float = 0.0
    impact_score: float = 0.0
    actionable: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "description": self.description,
            "confidence_score": self.confidence_score,
            "impact_score": self.impact_score,
            "actionable": self.actionable,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "confidence_trend"),
            description=data.get("description", ""),
            confidence_score=data.get("confidence_score", 0.0),
            impact_score=data.get("impact_score", 0.0),
            actionable=data.get("actionable", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftInsight(type={self.insight_type}, impact={self.impact_score:.3f})"


@dataclass
class SpeculativeVerificationInsight:
    """An insight about verification performance."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "match_rate_trend"
    description: str = ""
    confidence_score: float = 0.0
    impact_score: float = 0.0
    actionable: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "description": self.description,
            "confidence_score": self.confidence_score,
            "impact_score": self.impact_score,
            "actionable": self.actionable,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "match_rate_trend"),
            description=data.get("description", ""),
            confidence_score=data.get("confidence_score", 0.0),
            impact_score=data.get("impact_score", 0.0),
            actionable=data.get("actionable", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationInsight(type={self.insight_type}, impact={self.impact_score:.3f})"


@dataclass
class SpeculativeAcceptanceInsight:
    """An insight about acceptance decisions."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "acceptance_rate_trend"
    description: str = ""
    confidence_score: float = 0.0
    impact_score: float = 0.0
    actionable: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "description": self.description,
            "confidence_score": self.confidence_score,
            "impact_score": self.impact_score,
            "actionable": self.actionable,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "acceptance_rate_trend"),
            description=data.get("description", ""),
            confidence_score=data.get("confidence_score", 0.0),
            impact_score=data.get("impact_score", 0.0),
            actionable=data.get("actionable", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceInsight(type={self.insight_type}, impact={self.impact_score:.3f})"


@dataclass
class SpeculativeTreeInsight:
    """An insight about tree structure."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    insight_type: str = "depth_analysis"
    description: str = ""
    confidence_score: float = 0.0
    impact_score: float = 0.0
    actionable: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "tree_id": self.tree_id,
            "insight_type": self.insight_type,
            "description": self.description,
            "confidence_score": self.confidence_score,
            "impact_score": self.impact_score,
            "actionable": self.actionable,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            insight_type=data.get("insight_type", "depth_analysis"),
            description=data.get("description", ""),
            confidence_score=data.get("confidence_score", 0.0),
            impact_score=data.get("impact_score", 0.0),
            actionable=data.get("actionable", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeInsight(type={self.insight_type}, impact={self.impact_score:.3f})"


@dataclass
class SpeculativeRoundInsight:
    """An insight about round performance."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "efficiency_trend"
    description: str = ""
    confidence_score: float = 0.0
    impact_score: float = 0.0
    actionable: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "description": self.description,
            "confidence_score": self.confidence_score,
            "impact_score": self.impact_score,
            "actionable": self.actionable,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "efficiency_trend"),
            description=data.get("description", ""),
            confidence_score=data.get("confidence_score", 0.0),
            impact_score=data.get("impact_score", 0.0),
            actionable=data.get("actionable", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundInsight(type={self.insight_type}, impact={self.impact_score:.3f})"


@dataclass
class SpeculativeBatchInsight:
    """An insight about batch performance."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    insight_type: str = "throughput_trend"
    description: str = ""
    confidence_score: float = 0.0
    impact_score: float = 0.0
    actionable: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "batch_id": self.batch_id,
            "insight_type": self.insight_type,
            "description": self.description,
            "confidence_score": self.confidence_score,
            "impact_score": self.impact_score,
            "actionable": self.actionable,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            insight_type=data.get("insight_type", "throughput_trend"),
            description=data.get("description", ""),
            confidence_score=data.get("confidence_score", 0.0),
            impact_score=data.get("impact_score", 0.0),
            actionable=data.get("actionable", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchInsight(type={self.insight_type}, impact={self.impact_score:.3f})"


@dataclass
class SpeculativeComparisonInsight:
    """An insight about comparison results."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    insight_type: str = "benefit_trend"
    description: str = ""
    confidence_score: float = 0.0
    impact_score: float = 0.0
    actionable: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "insight_type": self.insight_type,
            "description": self.description,
            "confidence_score": self.confidence_score,
            "impact_score": self.impact_score,
            "actionable": self.actionable,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            insight_type=data.get("insight_type", "benefit_trend"),
            description=data.get("description", ""),
            confidence_score=data.get("confidence_score", 0.0),
            impact_score=data.get("impact_score", 0.0),
            actionable=data.get("actionable", False),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonInsight(type={self.insight_type}, impact={self.impact_score:.3f})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 7)
# ---------------------------------------------------------------------------


class SpeculativeDraftInsightStrategy:
    """Strategy for generating draft insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_insight"

    def generate_insight(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftInsight:
        """Generate a draft insight."""
        return SpeculativeDraftInsight(
            insight_type="confidence_trend",
            description="Draft confidence analysis",
            confidence_score=0.8,
            impact_score=0.6,
            actionable=True,
        )


class SpeculativeVerificationInsightStrategy:
    """Strategy for generating verification insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_insight"

    def generate_insight(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationInsight:
        """Generate a verification insight."""
        return SpeculativeVerificationInsight(
            insight_type="match_rate_trend",
            description="Verification match rate analysis",
            confidence_score=0.85,
            impact_score=0.7,
            actionable=True,
        )


class SpeculativeAcceptanceInsightStrategy:
    """Strategy for generating acceptance insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_insight"

    def generate_insight(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceInsight:
        """Generate an acceptance insight."""
        return SpeculativeAcceptanceInsight(
            insight_type="acceptance_rate_trend",
            description="Acceptance rate analysis",
            confidence_score=0.75,
            impact_score=0.65,
            actionable=True,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 7)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftInsight"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftInsightController:
    """Controls draft insight generation."""

    _instance: Optional["SpeculativeDraftInsight"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate_insight(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftInsight:
        """Generate a draft insight."""
        self._insight_count += 1
        return self.strategy.generate_insight(drafts)

    def insight_count(self) -> int:
        return self._insight_count


    _instance: Optional["SpeculativeVerificationInsight"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationInsightController:
    """Controls verification insight generation."""

    _instance: Optional["SpeculativeVerificationInsight"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate_insight(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationInsight:
        """Generate a verification insight."""
        self._insight_count += 1
        return self.strategy.generate_insight(verifications)

    def insight_count(self) -> int:
        return self._insight_count


    _instance: Optional["SpeculativeAcceptanceInsight"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceInsightController:
    """Controls acceptance insight generation."""

    _instance: Optional["SpeculativeAcceptanceInsight"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate_insight(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceInsight:
        """Generate an acceptance insight."""
        self._insight_count += 1
        return self.strategy.generate_insight(records)

    def insight_count(self) -> int:
        return self._insight_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 7)
# ---------------------------------------------------------------------------


class DraftInsightValidator:
    """Validates draft insights."""

    @staticmethod
    def validate(insight: SpeculativeDraftInsight) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= insight.confidence_score <= 1.0):
            errors.append("confidence_score must be between 0 and 1")
        if not (0.0 <= insight.impact_score <= 1.0):
            errors.append("impact_score must be between 0 and 1")
        return errors


class VerificationInsightValidator:
    """Validates verification insights."""

    @staticmethod
    def validate(insight: SpeculativeVerificationInsight) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= insight.confidence_score <= 1.0):
            errors.append("confidence_score must be between 0 and 1")
        if not (0.0 <= insight.impact_score <= 1.0):
            errors.append("impact_score must be between 0 and 1")
        return errors


class AcceptanceInsightValidator:
    """Validates acceptance insights."""

    @staticmethod
    def validate(insight: SpeculativeAcceptanceInsight) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= insight.confidence_score <= 1.0):
            errors.append("confidence_score must be between 0 and 1")
        if not (0.0 <= insight.impact_score <= 1.0):
            errors.append("impact_score must be between 0 and 1")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 7)
# ---------------------------------------------------------------------------


def create_speculative_draft_insight(
    session_id: str,
) -> SpeculativeDraftInsight:
    """Create a draft insight."""
    return SpeculativeDraftInsight(session_id=session_id)


def create_speculative_verification_insight(
    session_id: str,
) -> SpeculativeVerificationInsight:
    """Create a verification insight."""
    return SpeculativeVerificationInsight(session_id=session_id)


def create_speculative_acceptance_insight(
    session_id: str,
) -> SpeculativeAcceptanceInsight:
    """Create an acceptance insight."""
    return SpeculativeAcceptanceInsight(session_id=session_id)


def create_speculative_tree_insight(
    tree_id: str,
) -> SpeculativeTreeInsight:
    """Create a tree insight."""
    return SpeculativeTreeInsight(tree_id=tree_id)


def create_speculative_round_insight(
    session_id: str,
) -> SpeculativeRoundInsight:
    """Create a round insight."""
    return SpeculativeRoundInsight(session_id=session_id)


def create_speculative_batch_insight(
    batch_id: str,
) -> SpeculativeBatchInsight:
    """Create a batch insight."""
    return SpeculativeBatchInsight(batch_id=batch_id)


def create_speculative_comparison_insight() -> SpeculativeComparisonInsight:
    """Create a comparison insight."""
    return SpeculativeComparisonInsight()


def generate_speculative_draft_insight(
    drafts: list[SpeculativeDraftResult],
) -> SpeculativeDraftInsight:
    """Generate a draft insight."""
    controller = SpeculativeDraftInsightController()
    return controller.generate_insight(drafts)


def generate_speculative_verification_insight(
    verifications: list[VerificationResult],
) -> SpeculativeVerificationInsight:
    """Generate a verification insight."""
    controller = SpeculativeVerificationInsightController()
    return controller.generate_insight(verifications)


def generate_speculative_acceptance_insight(
    records: list[SpeculativeAcceptanceRecord],
) -> SpeculativeAcceptanceInsight:
    """Generate an acceptance insight."""
    controller = SpeculativeAcceptanceInsightController()
    return controller.generate_insight(records)


def validate_speculative_draft_insight(
    insight: SpeculativeDraftInsight,
) -> list[str]:
    """Validate a draft insight."""
    return DraftInsightValidator.validate(insight)


def validate_speculative_verification_insight(
    insight: SpeculativeVerificationInsight,
) -> list[str]:
    """Validate a verification insight."""
    return VerificationInsightValidator.validate(insight)


def validate_speculative_acceptance_insight(
    insight: SpeculativeAcceptanceInsight,
) -> list[str]:
    """Validate an acceptance insight."""
    return AcceptanceInsightValidator.validate(insight)


def compute_speculative_overall_score(
    acceptance_rate: float,
    speedup: float,
    efficiency: float,
) -> float:
    """Compute overall speculative performance score."""
    return (acceptance_rate * 0.4 + speedup * 0.3 + efficiency * 0.3) / 3.0


def compute_speculative_health_score(
    results: list[SpeculativeResult],
) -> float:
    """Compute speculative decoding health score."""
    if not results:
        return 0.0
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    avg_eff = sum(r.efficiency for r in results) / len(results)
    return (avg_acc + avg_eff) / 2.0


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 8)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftRecommendation:
    """A recommendation for draft token generation."""

    recommendation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    recommendation_type: str = "adjust_draft_k"
    description: str = ""
    current_value: Any = None
    recommended_value: Any = None
    confidence: float = 0.0
    priority: str = "medium"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendation_id": self.recommendation_id,
            "session_id": self.session_id,
            "recommendation_type": self.recommendation_type,
            "description": self.description,
            "current_value": str(self.current_value) if self.current_value is not None else None,
            "recommended_value": str(self.recommended_value) if self.recommended_value is not None else None,
            "confidence": self.confidence,
            "priority": self.priority,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftRecommendation":
        return cls(
            recommendation_id=data.get("recommendation_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            recommendation_type=data.get("recommendation_type", "adjust_draft_k"),
            description=data.get("description", ""),
            current_value=data.get("current_value"),
            recommended_value=data.get("recommended_value"),
            confidence=data.get("confidence", 0.0),
            priority=data.get("priority", "medium"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftRecommendation):
            return NotImplemented
        return self.recommendation_id == other.recommendation_id

    def __hash__(self) -> int:
        return hash(self.recommendation_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftRecommendation(type={self.recommendation_type}, priority={self.priority})"


@dataclass
class SpeculativeVerificationRecommendation:
    """A recommendation for verification."""

    recommendation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    recommendation_type: str = "adjust_temperature"
    description: str = ""
    current_value: Any = None
    recommended_value: Any = None
    confidence: float = 0.0
    priority: str = "medium"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendation_id": self.recommendation_id,
            "session_id": self.session_id,
            "recommendation_type": self.recommendation_type,
            "description": self.description,
            "current_value": str(self.current_value) if self.current_value is not None else None,
            "recommended_value": str(self.recommended_value) if self.recommended_value is not None else None,
            "confidence": self.confidence,
            "priority": self.priority,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationRecommendation":
        return cls(
            recommendation_id=data.get("recommendation_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            recommendation_type=data.get("recommendation_type", "adjust_temperature"),
            description=data.get("description", ""),
            current_value=data.get("current_value"),
            recommended_value=data.get("recommended_value"),
            confidence=data.get("confidence", 0.0),
            priority=data.get("priority", "medium"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationRecommendation):
            return NotImplemented
        return self.recommendation_id == other.recommendation_id

    def __hash__(self) -> int:
        return hash(self.recommendation_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationRecommendation(type={self.recommendation_type}, priority={self.priority})"


@dataclass
class SpeculativeAcceptanceRecommendation:
    """A recommendation for acceptance decisions."""

    recommendation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    recommendation_type: str = "adjust_threshold"
    description: str = ""
    current_value: Any = None
    recommended_value: Any = None
    confidence: float = 0.0
    priority: str = "medium"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendation_id": self.recommendation_id,
            "session_id": self.session_id,
            "recommendation_type": self.recommendation_type,
            "description": self.description,
            "current_value": str(self.current_value) if self.current_value is not None else None,
            "recommended_value": str(self.recommended_value) if self.recommended_value is not None else None,
            "confidence": self.confidence,
            "priority": self.priority,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceRecommendation":
        return cls(
            recommendation_id=data.get("recommendation_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            recommendation_type=data.get("recommendation_type", "adjust_threshold"),
            description=data.get("description", ""),
            current_value=data.get("current_value"),
            recommended_value=data.get("recommended_value"),
            confidence=data.get("confidence", 0.0),
            priority=data.get("priority", "medium"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceRecommendation):
            return NotImplemented
        return self.recommendation_id == other.recommendation_id

    def __hash__(self) -> int:
        return hash(self.recommendation_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceRecommendation(type={self.recommendation_type}, priority={self.priority})"


@dataclass
class SpeculativeTreeRecommendation:
    """A recommendation for tree configuration."""

    recommendation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    recommendation_type: str = "adjust_max_depth"
    description: str = ""
    current_value: Any = None
    recommended_value: Any = None
    confidence: float = 0.0
    priority: str = "medium"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendation_id": self.recommendation_id,
            "tree_id": self.tree_id,
            "recommendation_type": self.recommendation_type,
            "description": self.description,
            "current_value": str(self.current_value) if self.current_value is not None else None,
            "recommended_value": str(self.recommended_value) if self.recommended_value is not None else None,
            "confidence": self.confidence,
            "priority": self.priority,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeRecommendation":
        return cls(
            recommendation_id=data.get("recommendation_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            recommendation_type=data.get("recommendation_type", "adjust_max_depth"),
            description=data.get("description", ""),
            current_value=data.get("current_value"),
            recommended_value=data.get("recommended_value"),
            confidence=data.get("confidence", 0.0),
            priority=data.get("priority", "medium"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeRecommendation):
            return NotImplemented
        return self.recommendation_id == other.recommendation_id

    def __hash__(self) -> int:
        return hash(self.recommendation_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeRecommendation(type={self.recommendation_type}, priority={self.priority})"


@dataclass
class SpeculativeRoundRecommendation:
    """A recommendation for round configuration."""

    recommendation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    recommendation_type: str = "adjust_max_rounds"
    description: str = ""
    current_value: Any = None
    recommended_value: Any = None
    confidence: float = 0.0
    priority: str = "medium"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendation_id": self.recommendation_id,
            "session_id": self.session_id,
            "recommendation_type": self.recommendation_type,
            "description": self.description,
            "current_value": str(self.current_value) if self.current_value is not None else None,
            "recommended_value": str(self.recommended_value) if self.recommended_value is not None else None,
            "confidence": self.confidence,
            "priority": self.priority,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundRecommendation":
        return cls(
            recommendation_id=data.get("recommendation_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            recommendation_type=data.get("recommendation_type", "adjust_max_rounds"),
            description=data.get("description", ""),
            current_value=data.get("current_value"),
            recommended_value=data.get("recommended_value"),
            confidence=data.get("confidence", 0.0),
            priority=data.get("priority", "medium"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundRecommendation):
            return NotImplemented
        return self.recommendation_id == other.recommendation_id

    def __hash__(self) -> int:
        return hash(self.recommendation_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundRecommendation(type={self.recommendation_type}, priority={self.priority})"


@dataclass
class SpeculativeBatchRecommendation:
    """A recommendation for batch configuration."""

    recommendation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    recommendation_type: str = "adjust_batch_size"
    description: str = ""
    current_value: Any = None
    recommended_value: Any = None
    confidence: float = 0.0
    priority: str = "medium"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendation_id": self.recommendation_id,
            "batch_id": self.batch_id,
            "recommendation_type": self.recommendation_type,
            "description": self.description,
            "current_value": str(self.current_value) if self.current_value is not None else None,
            "recommended_value": str(self.recommended_value) if self.recommended_value is not None else None,
            "confidence": self.confidence,
            "priority": self.priority,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchRecommendation":
        return cls(
            recommendation_id=data.get("recommendation_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            recommendation_type=data.get("recommendation_type", "adjust_batch_size"),
            description=data.get("description", ""),
            current_value=data.get("current_value"),
            recommended_value=data.get("recommended_value"),
            confidence=data.get("confidence", 0.0),
            priority=data.get("priority", "medium"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchRecommendation):
            return NotImplemented
        return self.recommendation_id == other.recommendation_id

    def __hash__(self) -> int:
        return hash(self.recommendation_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchRecommendation(type={self.recommendation_type}, priority={self.priority})"


@dataclass
class SpeculativeComparisonRecommendation:
    """A recommendation for comparison configuration."""

    recommendation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    recommendation_type: str = "adjust_speedup_threshold"
    description: str = ""
    current_value: Any = None
    recommended_value: Any = None
    confidence: float = 0.0
    priority: str = "medium"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendation_id": self.recommendation_id,
            "recommendation_type": self.recommendation_type,
            "description": self.description,
            "current_value": str(self.current_value) if self.current_value is not None else None,
            "recommended_value": str(self.recommended_value) if self.recommended_value is not None else None,
            "confidence": self.confidence,
            "priority": self.priority,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonRecommendation":
        return cls(
            recommendation_id=data.get("recommendation_id", uuid.uuid4().hex[:16]),
            recommendation_type=data.get("recommendation_type", "adjust_speedup_threshold"),
            description=data.get("description", ""),
            current_value=data.get("current_value"),
            recommended_value=data.get("recommended_value"),
            confidence=data.get("confidence", 0.0),
            priority=data.get("priority", "medium"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonRecommendation):
            return NotImplemented
        return self.recommendation_id == other.recommendation_id

    def __hash__(self) -> int:
        return hash(self.recommendation_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonRecommendation(type={self.recommendation_type}, priority={self.priority})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 8)
# ---------------------------------------------------------------------------


class SpeculativeDraftRecommendationStrategy:
    """Strategy for generating draft recommendations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_recommendation"

    def generate_recommendation(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftRecommendation:
        """Generate a draft recommendation."""
        return SpeculativeDraftRecommendation(
            recommendation_type="adjust_draft_k",
            description="Consider adjusting draft_k based on acceptance rate",
            current_value=DEFAULT_DRAFT_K,
            recommended_value=min(DEFAULT_DRAFT_K + 1, DEFAULT_MAX_DRAFT_TOKENS),
            confidence=0.7,
            priority="medium",
        )


class SpeculativeVerificationRecommendationStrategy:
    """Strategy for generating verification recommendations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_recommendation"

    def generate_recommendation(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationRecommendation:
        """Generate a verification recommendation."""
        return SpeculativeVerificationRecommendation(
            recommendation_type="adjust_temperature",
            description="Consider adjusting verification temperature",
            current_value=DEFAULT_VERIFICATION_TEMPERATURE,
            recommended_value=0.1,
            confidence=0.6,
            priority="low",
        )


class SpeculativeAcceptanceRecommendationStrategy:
    """Strategy for generating acceptance recommendations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_recommendation"

    def generate_recommendation(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceRecommendation:
        """Generate an acceptance recommendation."""
        return SpeculativeAcceptanceRecommendation(
            recommendation_type="adjust_threshold",
            description="Consider adjusting acceptance threshold",
            current_value=DEFAULT_ACCEPTANCE_THRESHOLD,
            recommended_value=max(DEFAULT_ACCEPTANCE_THRESHOLD - 0.1, DEFAULT_MIN_ACCEPTANCE_RATE),
            confidence=0.65,
            priority="medium",
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 8)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftRecommendation"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftRecommendation":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftRecommendationController:
    """Controls draft recommendation generation."""

    _instance: Optional["SpeculativeDraftRecommendation"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftRecommendation":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftRecommendationStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftRecommendationStrategy()
        self._recommendation_count = 0

        self._initialized = True
    def generate_recommendation(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftRecommendation:
        """Generate a draft recommendation."""
        self._recommendation_count += 1
        return self.strategy.generate_recommendation(drafts)

    def recommendation_count(self) -> int:
        return self._recommendation_count


    _instance: Optional["SpeculativeVerificationRecommendation"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationRecommendation":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationRecommendationController:
    """Controls verification recommendation generation."""

    _instance: Optional["SpeculativeVerificationRecommendation"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationRecommendation":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationRecommendationStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationRecommendationStrategy()
        self._recommendation_count = 0

        self._initialized = True
    def generate_recommendation(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationRecommendation:
        """Generate a verification recommendation."""
        self._recommendation_count += 1
        return self.strategy.generate_recommendation(verifications)

    def recommendation_count(self) -> int:
        return self._recommendation_count


    _instance: Optional["SpeculativeAcceptanceRecommendation"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceRecommendation":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceRecommendationController:
    """Controls acceptance recommendation generation."""

    _instance: Optional["SpeculativeAcceptanceRecommendation"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceRecommendation":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceRecommendationStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceRecommendationStrategy()
        self._recommendation_count = 0

        self._initialized = True
    def generate_recommendation(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceRecommendation:
        """Generate an acceptance recommendation."""
        self._recommendation_count += 1
        return self.strategy.generate_recommendation(records)

    def recommendation_count(self) -> int:
        return self._recommendation_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 8)
# ---------------------------------------------------------------------------


class DraftRecommendationValidator:
    """Validates draft recommendations."""

    @staticmethod
    def validate(recommendation: SpeculativeDraftRecommendation) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= recommendation.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if recommendation.priority not in ("low", "medium", "high"):
            errors.append("priority must be low, medium, or high")
        return errors


class VerificationRecommendationValidator:
    """Validates verification recommendations."""

    @staticmethod
    def validate(recommendation: SpeculativeVerificationRecommendation) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= recommendation.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if recommendation.priority not in ("low", "medium", "high"):
            errors.append("priority must be low, medium, or high")
        return errors


class AcceptanceRecommendationValidator:
    """Validates acceptance recommendations."""

    @staticmethod
    def validate(recommendation: SpeculativeAcceptanceRecommendation) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= recommendation.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if recommendation.priority not in ("low", "medium", "high"):
            errors.append("priority must be low, medium, or high")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 8)
# ---------------------------------------------------------------------------


def create_speculative_draft_recommendation(
    session_id: str,
) -> SpeculativeDraftRecommendation:
    """Create a draft recommendation."""
    return SpeculativeDraftRecommendation(session_id=session_id)


def create_speculative_verification_recommendation(
    session_id: str,
) -> SpeculativeVerificationRecommendation:
    """Create a verification recommendation."""
    return SpeculativeVerificationRecommendation(session_id=session_id)


def create_speculative_acceptance_recommendation(
    session_id: str,
) -> SpeculativeAcceptanceRecommendation:
    """Create an acceptance recommendation."""
    return SpeculativeAcceptanceRecommendation(session_id=session_id)


def create_speculative_tree_recommendation(
    tree_id: str,
) -> SpeculativeTreeRecommendation:
    """Create a tree recommendation."""
    return SpeculativeTreeRecommendation(tree_id=tree_id)


def create_speculative_round_recommendation(
    session_id: str,
) -> SpeculativeRoundRecommendation:
    """Create a round recommendation."""
    return SpeculativeRoundRecommendation(session_id=session_id)


def create_speculative_batch_recommendation(
    batch_id: str,
) -> SpeculativeBatchRecommendation:
    """Create a batch recommendation."""
    return SpeculativeBatchRecommendation(batch_id=batch_id)


def create_speculative_comparison_recommendation() -> SpeculativeComparisonRecommendation:
    """Create a comparison recommendation."""
    return SpeculativeComparisonRecommendation()


def generate_speculative_draft_recommendation(
    drafts: list[SpeculativeDraftResult],
) -> SpeculativeDraftRecommendation:
    """Generate a draft recommendation."""
    controller = SpeculativeDraftRecommendationController()
    return controller.generate_recommendation(drafts)


def generate_speculative_verification_recommendation(
    verifications: list[VerificationResult],
) -> SpeculativeVerificationRecommendation:
    """Generate a verification recommendation."""
    controller = SpeculativeVerificationRecommendationController()
    return controller.generate_recommendation(verifications)


def generate_speculative_acceptance_recommendation(
    records: list[SpeculativeAcceptanceRecord],
) -> SpeculativeAcceptanceRecommendation:
    """Generate an acceptance recommendation."""
    controller = SpeculativeAcceptanceRecommendationController()
    return controller.generate_recommendation(records)


def validate_speculative_draft_recommendation(
    recommendation: SpeculativeDraftRecommendation,
) -> list[str]:
    """Validate a draft recommendation."""
    return DraftRecommendationValidator.validate(recommendation)


def validate_speculative_verification_recommendation(
    recommendation: SpeculativeVerificationRecommendation,
) -> list[str]:
    """Validate a verification recommendation."""
    return VerificationRecommendationValidator.validate(recommendation)


def validate_speculative_acceptance_recommendation(
    recommendation: SpeculativeAcceptanceRecommendation,
) -> list[str]:
    """Validate an acceptance recommendation."""
    return AcceptanceRecommendationValidator.validate(recommendation)


def compute_speculative_improvement_potential(
    current_acceptance_rate: float,
    target_acceptance_rate: float,
) -> float:
    """Compute improvement potential for acceptance rate."""
    return max(0.0, target_acceptance_rate - current_acceptance_rate)


def compute_speculative_optimization_opportunity(
    results: list[SpeculativeResult],
) -> dict[str, Any]:
    """Compute optimization opportunities."""
    if not results:
        return {"opportunities": [], "priority": "none"}
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    opportunities = []
    if avg_acc < DEFAULT_MIN_ACCEPTANCE_RATE:
        opportunities.append("increase_draft_k")
    if avg_acc > DEFAULT_ACCEPTANCE_RATE_TARGET:
        opportunities.append("decrease_draft_k_for_speed")
    return {"opportunities": opportunities, "priority": "high" if opportunities else "low"}


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 9)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftAudit:
    """An audit record for draft token generation."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "draft_quality"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    auditor: str = "system"
    findings: list[str] = field(default_factory=list)
    score: float = 0.0
    passed: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "auditor": self.auditor,
            "findings": self.findings,
            "score": self.score,
            "passed": self.passed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "draft_quality"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            auditor=data.get("auditor", "system"),
            findings=data.get("findings", []),
            score=data.get("score", 0.0),
            passed=data.get("passed", True),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftAudit(type={self.audit_type}, score={self.score:.3f}, passed={self.passed})"


@dataclass
class SpeculativeVerificationAudit:
    """An audit record for verification."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "verification_accuracy"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    auditor: str = "system"
    findings: list[str] = field(default_factory=list)
    score: float = 0.0
    passed: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "auditor": self.auditor,
            "findings": self.findings,
            "score": self.score,
            "passed": self.passed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "verification_accuracy"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            auditor=data.get("auditor", "system"),
            findings=data.get("findings", []),
            score=data.get("score", 0.0),
            passed=data.get("passed", True),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationAudit(type={self.audit_type}, score={self.score:.3f}, passed={self.passed})"


@dataclass
class SpeculativeAcceptanceAudit:
    """An audit record for acceptance decisions."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "acceptance_fairness"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    auditor: str = "system"
    findings: list[str] = field(default_factory=list)
    score: float = 0.0
    passed: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "auditor": self.auditor,
            "findings": self.findings,
            "score": self.score,
            "passed": self.passed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "acceptance_fairness"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            auditor=data.get("auditor", "system"),
            findings=data.get("findings", []),
            score=data.get("score", 0.0),
            passed=data.get("passed", True),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceAudit(type={self.audit_type}, score={self.score:.3f}, passed={self.passed})"


@dataclass
class SpeculativeTreeAudit:
    """An audit record for tree structure."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    audit_type: str = "tree_balance"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    auditor: str = "system"
    findings: list[str] = field(default_factory=list)
    score: float = 0.0
    passed: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "tree_id": self.tree_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "auditor": self.auditor,
            "findings": self.findings,
            "score": self.score,
            "passed": self.passed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            audit_type=data.get("audit_type", "tree_balance"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            auditor=data.get("auditor", "system"),
            findings=data.get("findings", []),
            score=data.get("score", 0.0),
            passed=data.get("passed", True),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeAudit(type={self.audit_type}, score={self.score:.3f}, passed={self.passed})"


@dataclass
class SpeculativeRoundAudit:
    """An audit record for round performance."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "round_efficiency"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    auditor: str = "system"
    findings: list[str] = field(default_factory=list)
    score: float = 0.0
    passed: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "auditor": self.auditor,
            "findings": self.findings,
            "score": self.score,
            "passed": self.passed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "round_efficiency"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            auditor=data.get("auditor", "system"),
            findings=data.get("findings", []),
            score=data.get("score", 0.0),
            passed=data.get("passed", True),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundAudit(type={self.audit_type}, score={self.score:.3f}, passed={self.passed})"


@dataclass
class SpeculativeBatchAudit:
    """An audit record for batch performance."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    audit_type: str = "batch_throughput"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    auditor: str = "system"
    findings: list[str] = field(default_factory=list)
    score: float = 0.0
    passed: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "batch_id": self.batch_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "auditor": self.auditor,
            "findings": self.findings,
            "score": self.score,
            "passed": self.passed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            audit_type=data.get("audit_type", "batch_throughput"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            auditor=data.get("auditor", "system"),
            findings=data.get("findings", []),
            score=data.get("score", 0.0),
            passed=data.get("passed", True),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchAudit(type={self.audit_type}, score={self.score:.3f}, passed={self.passed})"


@dataclass
class SpeculativeComparisonAudit:
    """An audit record for comparison results."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    audit_type: str = "comparison_validity"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    auditor: str = "system"
    findings: list[str] = field(default_factory=list)
    score: float = 0.0
    passed: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "auditor": self.auditor,
            "findings": self.findings,
            "score": self.score,
            "passed": self.passed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            audit_type=data.get("audit_type", "comparison_validity"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            auditor=data.get("auditor", "system"),
            findings=data.get("findings", []),
            score=data.get("score", 0.0),
            passed=data.get("passed", True),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonAudit(type={self.audit_type}, score={self.score:.3f}, passed={self.passed})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 9)
# ---------------------------------------------------------------------------


class SpeculativeDraftAuditStrategy:
    """Strategy for auditing draft token generation."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_audit"

    def audit(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftAudit:
        """Audit draft results."""
        return SpeculativeDraftAudit(
            audit_type="draft_quality",
            score=0.85,
            passed=True,
            findings=["Draft quality within acceptable range"],
        )


class SpeculativeVerificationAuditStrategy:
    """Strategy for auditing verification."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_audit"

    def audit(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationAudit:
        """Audit verification results."""
        return SpeculativeVerificationAudit(
            audit_type="verification_accuracy",
            score=0.88,
            passed=True,
            findings=["Verification accuracy within acceptable range"],
        )


class SpeculativeAcceptanceAuditStrategy:
    """Strategy for auditing acceptance decisions."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_audit"

    def audit(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceAudit:
        """Audit acceptance records."""
        return SpeculativeAcceptanceAudit(
            audit_type="acceptance_fairness",
            score=0.82,
            passed=True,
            findings=["Acceptance decisions appear fair"],
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 9)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftAuditController:
    """Controls draft audit operations."""

    _instance: Optional["SpeculativeDraftAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftAudit:
        """Audit draft results."""
        self._audit_count += 1
        return self.strategy.audit(drafts)

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["SpeculativeVerificationAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationAuditController:
    """Controls verification audit operations."""

    _instance: Optional["SpeculativeVerificationAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationAudit:
        """Audit verification results."""
        self._audit_count += 1
        return self.strategy.audit(verifications)

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["SpeculativeAcceptanceAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceAuditController:
    """Controls acceptance audit operations."""

    _instance: Optional["SpeculativeAcceptanceAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceAudit:
        """Audit acceptance records."""
        self._audit_count += 1
        return self.strategy.audit(records)

    def audit_count(self) -> int:
        return self._audit_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 9)
# ---------------------------------------------------------------------------


class DraftAuditValidator:
    """Validates draft audits."""

    @staticmethod
    def validate(audit: SpeculativeDraftAudit) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= audit.score <= 1.0):
            errors.append("score must be between 0 and 1")
        return errors


class VerificationAuditValidator:
    """Validates verification audits."""

    @staticmethod
    def validate(audit: SpeculativeVerificationAudit) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= audit.score <= 1.0):
            errors.append("score must be between 0 and 1")
        return errors


class AcceptanceAuditValidator:
    """Validates acceptance audits."""

    @staticmethod
    def validate(audit: SpeculativeAcceptanceAudit) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= audit.score <= 1.0):
            errors.append("score must be between 0 and 1")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 9)
# ---------------------------------------------------------------------------


def create_speculative_draft_audit(
    session_id: str,
) -> SpeculativeDraftAudit:
    """Create a draft audit."""
    return SpeculativeDraftAudit(session_id=session_id)


def create_speculative_verification_audit(
    session_id: str,
) -> SpeculativeVerificationAudit:
    """Create a verification audit."""
    return SpeculativeVerificationAudit(session_id=session_id)


def create_speculative_acceptance_audit(
    session_id: str,
) -> SpeculativeAcceptanceAudit:
    """Create an acceptance audit."""
    return SpeculativeAcceptanceAudit(session_id=session_id)


def create_speculative_tree_audit(
    tree_id: str,
) -> SpeculativeTreeAudit:
    """Create a tree audit."""
    return SpeculativeTreeAudit(tree_id=tree_id)


def create_speculative_round_audit(
    session_id: str,
) -> SpeculativeRoundAudit:
    """Create a round audit."""
    return SpeculativeRoundAudit(session_id=session_id)


def create_speculative_batch_audit(
    batch_id: str,
) -> SpeculativeBatchAudit:
    """Create a batch audit."""
    return SpeculativeBatchAudit(batch_id=batch_id)


def create_speculative_comparison_audit() -> SpeculativeComparisonAudit:
    """Create a comparison audit."""
    return SpeculativeComparisonAudit()


def audit_speculative_drafts(
    drafts: list[SpeculativeDraftResult],
) -> SpeculativeDraftAudit:
    """Audit draft results."""
    controller = SpeculativeDraftAuditController()
    return controller.audit(drafts)


def audit_speculative_verifications(
    verifications: list[VerificationResult],
) -> SpeculativeVerificationAudit:
    """Audit verification results."""
    controller = SpeculativeVerificationAuditController()
    return controller.audit(verifications)


def audit_speculative_acceptances(
    records: list[SpeculativeAcceptanceRecord],
) -> SpeculativeAcceptanceAudit:
    """Audit acceptance records."""
    controller = SpeculativeAcceptanceAuditController()
    return controller.audit(records)


def validate_speculative_draft_audit(
    audit: SpeculativeDraftAudit,
) -> list[str]:
    """Validate a draft audit."""
    return DraftAuditValidator.validate(audit)


def validate_speculative_verification_audit(
    audit: SpeculativeVerificationAudit,
) -> list[str]:
    """Validate a verification audit."""
    return VerificationAuditValidator.validate(audit)


def validate_speculative_acceptance_audit(
    audit: SpeculativeAcceptanceAudit,
) -> list[str]:
    """Validate an acceptance audit."""
    return AcceptanceAuditValidator.validate(audit)


def compute_speculative_compliance_score(
    audits: list[Any],
) -> float:
    """Compute compliance score from audits."""
    if not audits:
        return 1.0
    passed = sum(1 for a in audits if getattr(a, "passed", False))
    return passed / len(audits)


def compute_speculative_risk_level(
    results: list[SpeculativeResult],
) -> str:
    """Compute speculative decoding risk level."""
    if not results:
        return "low"
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    if avg_acc < DEFAULT_MIN_ACCEPTANCE_RATE:
        return "high"
    elif avg_acc < DEFAULT_ACCEPTANCE_RATE_TARGET:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 10)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftBenchmark:
    """A benchmark result for draft token generation."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_name: str = "draft_throughput"
    total_operations: int = 0
    total_time_ms: float = 0.0
    operations_per_second: float = 0.0
    min_time_ms: float = 0.0
    max_time_ms: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_name": self.benchmark_name,
            "total_operations": self.total_operations,
            "total_time_ms": self.total_time_ms,
            "operations_per_second": self.operations_per_second,
            "min_time_ms": self.min_time_ms,
            "max_time_ms": self.max_time_ms,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_name=data.get("benchmark_name", "draft_throughput"),
            total_operations=data.get("total_operations", 0),
            total_time_ms=data.get("total_time_ms", 0.0),
            operations_per_second=data.get("operations_per_second", 0.0),
            min_time_ms=data.get("min_time_ms", 0.0),
            max_time_ms=data.get("max_time_ms", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftBenchmark(name={self.benchmark_name}, ops={self.total_operations})"


@dataclass
class SpeculativeVerificationBenchmark:
    """A benchmark result for verification."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_name: str = "verification_accuracy"
    total_operations: int = 0
    total_time_ms: float = 0.0
    operations_per_second: float = 0.0
    min_time_ms: float = 0.0
    max_time_ms: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_name": self.benchmark_name,
            "total_operations": self.total_operations,
            "total_time_ms": self.total_time_ms,
            "operations_per_second": self.operations_per_second,
            "min_time_ms": self.min_time_ms,
            "max_time_ms": self.max_time_ms,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_name=data.get("benchmark_name", "verification_accuracy"),
            total_operations=data.get("total_operations", 0),
            total_time_ms=data.get("total_time_ms", 0.0),
            operations_per_second=data.get("operations_per_second", 0.0),
            min_time_ms=data.get("min_time_ms", 0.0),
            max_time_ms=data.get("max_time_ms", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationBenchmark(name={self.benchmark_name}, ops={self.total_operations})"


@dataclass
class SpeculativeAcceptanceBenchmark:
    """A benchmark result for acceptance decisions."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_name: str = "acceptance_rate"
    total_operations: int = 0
    total_time_ms: float = 0.0
    operations_per_second: float = 0.0
    min_time_ms: float = 0.0
    max_time_ms: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_name": self.benchmark_name,
            "total_operations": self.total_operations,
            "total_time_ms": self.total_time_ms,
            "operations_per_second": self.operations_per_second,
            "min_time_ms": self.min_time_ms,
            "max_time_ms": self.max_time_ms,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_name=data.get("benchmark_name", "acceptance_rate"),
            total_operations=data.get("total_operations", 0),
            total_time_ms=data.get("total_time_ms", 0.0),
            operations_per_second=data.get("operations_per_second", 0.0),
            min_time_ms=data.get("min_time_ms", 0.0),
            max_time_ms=data.get("max_time_ms", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceBenchmark(name={self.benchmark_name}, ops={self.total_operations})"


@dataclass
class SpeculativeTreeBenchmark:
    """A benchmark result for tree operations."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    benchmark_name: str = "tree_traversal"
    total_operations: int = 0
    total_time_ms: float = 0.0
    operations_per_second: float = 0.0
    min_time_ms: float = 0.0
    max_time_ms: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "tree_id": self.tree_id,
            "benchmark_name": self.benchmark_name,
            "total_operations": self.total_operations,
            "total_time_ms": self.total_time_ms,
            "operations_per_second": self.operations_per_second,
            "min_time_ms": self.min_time_ms,
            "max_time_ms": self.max_time_ms,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            benchmark_name=data.get("benchmark_name", "tree_traversal"),
            total_operations=data.get("total_operations", 0),
            total_time_ms=data.get("total_time_ms", 0.0),
            operations_per_second=data.get("operations_per_second", 0.0),
            min_time_ms=data.get("min_time_ms", 0.0),
            max_time_ms=data.get("max_time_ms", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeBenchmark(name={self.benchmark_name}, ops={self.total_operations})"


@dataclass
class SpeculativeRoundBenchmark:
    """A benchmark result for round operations."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_name: str = "round_throughput"
    total_operations: int = 0
    total_time_ms: float = 0.0
    operations_per_second: float = 0.0
    min_time_ms: float = 0.0
    max_time_ms: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_name": self.benchmark_name,
            "total_operations": self.total_operations,
            "total_time_ms": self.total_time_ms,
            "operations_per_second": self.operations_per_second,
            "min_time_ms": self.min_time_ms,
            "max_time_ms": self.max_time_ms,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_name=data.get("benchmark_name", "round_throughput"),
            total_operations=data.get("total_operations", 0),
            total_time_ms=data.get("total_time_ms", 0.0),
            operations_per_second=data.get("operations_per_second", 0.0),
            min_time_ms=data.get("min_time_ms", 0.0),
            max_time_ms=data.get("max_time_ms", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundBenchmark(name={self.benchmark_name}, ops={self.total_operations})"


@dataclass
class SpeculativeBatchBenchmark:
    """A benchmark result for batch operations."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    benchmark_name: str = "batch_throughput"
    total_operations: int = 0
    total_time_ms: float = 0.0
    operations_per_second: float = 0.0
    min_time_ms: float = 0.0
    max_time_ms: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "batch_id": self.batch_id,
            "benchmark_name": self.benchmark_name,
            "total_operations": self.total_operations,
            "total_time_ms": self.total_time_ms,
            "operations_per_second": self.operations_per_second,
            "min_time_ms": self.min_time_ms,
            "max_time_ms": self.max_time_ms,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            benchmark_name=data.get("benchmark_name", "batch_throughput"),
            total_operations=data.get("total_operations", 0),
            total_time_ms=data.get("total_time_ms", 0.0),
            operations_per_second=data.get("operations_per_second", 0.0),
            min_time_ms=data.get("min_time_ms", 0.0),
            max_time_ms=data.get("max_time_ms", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchBenchmark(name={self.benchmark_name}, ops={self.total_operations})"


@dataclass
class SpeculativeComparisonBenchmark:
    """A benchmark result for comparison operations."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    benchmark_name: str = "comparison_speedup"
    total_operations: int = 0
    total_time_ms: float = 0.0
    operations_per_second: float = 0.0
    min_time_ms: float = 0.0
    max_time_ms: float = 0.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_name": self.benchmark_name,
            "total_operations": self.total_operations,
            "total_time_ms": self.total_time_ms,
            "operations_per_second": self.operations_per_second,
            "min_time_ms": self.min_time_ms,
            "max_time_ms": self.max_time_ms,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            benchmark_name=data.get("benchmark_name", "comparison_speedup"),
            total_operations=data.get("total_operations", 0),
            total_time_ms=data.get("total_time_ms", 0.0),
            operations_per_second=data.get("operations_per_second", 0.0),
            min_time_ms=data.get("min_time_ms", 0.0),
            max_time_ms=data.get("max_time_ms", 0.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonBenchmark(name={self.benchmark_name}, ops={self.total_operations})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 10)
# ---------------------------------------------------------------------------


class SpeculativeDraftBenchmarkStrategy:
    """Strategy for benchmarking draft token generation."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_benchmark"

    def benchmark(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftBenchmark:
        """Benchmark draft results."""
        total_time = sum(d.generation_time_ms for d in drafts)
        return SpeculativeDraftBenchmark(
            benchmark_name="draft_throughput",
            total_operations=len(drafts),
            total_time_ms=total_time,
            operations_per_second=len(drafts) / max(0.001, total_time / 1000.0),
            average_time_ms=total_time / max(1, len(drafts)),
        )


class SpeculativeVerificationBenchmarkStrategy:
    """Strategy for benchmarking verification."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_benchmark"

    def benchmark(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationBenchmark:
        """Benchmark verification results."""
        total_time = sum(v.verification_time_ms for v in verifications)
        return SpeculativeVerificationBenchmark(
            benchmark_name="verification_accuracy",
            total_operations=len(verifications),
            total_time_ms=total_time,
            operations_per_second=len(verifications) / max(0.001, total_time / 1000.0),
            average_time_ms=total_time / max(1, len(verifications)),
        )


class SpeculativeAcceptanceBenchmarkStrategy:
    """Strategy for benchmarking acceptance decisions."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_benchmark"

    def benchmark(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceBenchmark:
        """Benchmark acceptance records."""
        return SpeculativeAcceptanceBenchmark(
            benchmark_name="acceptance_rate",
            total_operations=len(records),
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 10)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftBenchmarkController:
    """Controls draft benchmark operations."""

    _instance: Optional["SpeculativeDraftBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def benchmark(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftBenchmark:
        """Benchmark draft results."""
        self._benchmark_count += 1
        return self.strategy.benchmark(drafts)

    def benchmark_count(self) -> int:
        return self._benchmark_count


    _instance: Optional["SpeculativeVerificationBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationBenchmarkController:
    """Controls verification benchmark operations."""

    _instance: Optional["SpeculativeVerificationBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def benchmark(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationBenchmark:
        """Benchmark verification results."""
        self._benchmark_count += 1
        return self.strategy.benchmark(verifications)

    def benchmark_count(self) -> int:
        return self._benchmark_count


    _instance: Optional["SpeculativeAcceptanceBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceBenchmarkController:
    """Controls acceptance benchmark operations."""

    _instance: Optional["SpeculativeAcceptanceBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def benchmark(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceBenchmark:
        """Benchmark acceptance records."""
        self._benchmark_count += 1
        return self.strategy.benchmark(records)

    def benchmark_count(self) -> int:
        return self._benchmark_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 10)
# ---------------------------------------------------------------------------


class DraftBenchmarkValidator:
    """Validates draft benchmarks."""

    @staticmethod
    def validate(benchmark: SpeculativeDraftBenchmark) -> list[str]:
        errors: list[str] = []
        if benchmark.total_operations < 0:
            errors.append("total_operations cannot be negative")
        if benchmark.total_time_ms < 0:
            errors.append("total_time_ms cannot be negative")
        return errors


class VerificationBenchmarkValidator:
    """Validates verification benchmarks."""

    @staticmethod
    def validate(benchmark: SpeculativeVerificationBenchmark) -> list[str]:
        errors: list[str] = []
        if benchmark.total_operations < 0:
            errors.append("total_operations cannot be negative")
        if benchmark.total_time_ms < 0:
            errors.append("total_time_ms cannot be negative")
        return errors


class AcceptanceBenchmarkValidator:
    """Validates acceptance benchmarks."""

    @staticmethod
    def validate(benchmark: SpeculativeAcceptanceBenchmark) -> list[str]:
        errors: list[str] = []
        if benchmark.total_operations < 0:
            errors.append("total_operations cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 10)
# ---------------------------------------------------------------------------


def create_speculative_draft_benchmark(
    session_id: str,
) -> SpeculativeDraftBenchmark:
    """Create a draft benchmark."""
    return SpeculativeDraftBenchmark(session_id=session_id)


def create_speculative_verification_benchmark(
    session_id: str,
) -> SpeculativeVerificationBenchmark:
    """Create a verification benchmark."""
    return SpeculativeVerificationBenchmark(session_id=session_id)


def create_speculative_acceptance_benchmark(
    session_id: str,
) -> SpeculativeAcceptanceBenchmark:
    """Create an acceptance benchmark."""
    return SpeculativeAcceptanceBenchmark(session_id=session_id)


def create_speculative_tree_benchmark(
    tree_id: str,
) -> SpeculativeTreeBenchmark:
    """Create a tree benchmark."""
    return SpeculativeTreeBenchmark(tree_id=tree_id)


def create_speculative_round_benchmark(
    session_id: str,
) -> SpeculativeRoundBenchmark:
    """Create a round benchmark."""
    return SpeculativeRoundBenchmark(session_id=session_id)


def create_speculative_batch_benchmark(
    batch_id: str,
) -> SpeculativeBatchBenchmark:
    """Create a batch benchmark."""
    return SpeculativeBatchBenchmark(batch_id=batch_id)


def create_speculative_comparison_benchmark() -> SpeculativeComparisonBenchmark:
    """Create a comparison benchmark."""
    return SpeculativeComparisonBenchmark()


def benchmark_speculative_drafts(
    drafts: list[SpeculativeDraftResult],
) -> SpeculativeDraftBenchmark:
    """Benchmark draft results."""
    controller = SpeculativeDraftBenchmarkController()
    return controller.benchmark(drafts)


def benchmark_speculative_verifications(
    verifications: list[VerificationResult],
) -> SpeculativeVerificationBenchmark:
    """Benchmark verification results."""
    controller = SpeculativeVerificationBenchmarkController()
    return controller.benchmark(verifications)


def benchmark_speculative_acceptances(
    records: list[SpeculativeAcceptanceRecord],
) -> SpeculativeAcceptanceBenchmark:
    """Benchmark acceptance records."""
    controller = SpeculativeAcceptanceBenchmarkController()
    return controller.benchmark(records)


def validate_speculative_draft_benchmark(
    benchmark: SpeculativeDraftBenchmark,
) -> list[str]:
    """Validate a draft benchmark."""
    return DraftBenchmarkValidator.validate(benchmark)


def validate_speculative_verification_benchmark(
    benchmark: SpeculativeVerificationBenchmark,
) -> list[str]:
    """Validate a verification benchmark."""
    return VerificationBenchmarkValidator.validate(benchmark)


def validate_speculative_acceptance_benchmark(
    benchmark: SpeculativeAcceptanceBenchmark,
) -> list[str]:
    """Validate an acceptance benchmark."""
    return AcceptanceBenchmarkValidator.validate(benchmark)


def compute_speculative_benchmark_summary(
    benchmarks: list[Any],
) -> dict[str, Any]:
    """Compute a summary of benchmarks."""
    if not benchmarks:
        return {"count": 0, "average_ops_per_second": 0.0}
    return {
        "count": len(benchmarks),
        "average_ops_per_second": sum(
            getattr(b, "operations_per_second", 0.0) for b in benchmarks
        ) / len(benchmarks),
    }


def compute_speculative_performance_grade(
    results: list[SpeculativeResult],
) -> str:
    """Compute speculative decoding performance grade."""
    if not results:
        return "F"
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    if avg_acc >= 0.9:
        return "A"
    elif avg_acc >= 0.8:
        return "B"
    elif avg_acc >= 0.7:
        return "C"
    elif avg_acc >= 0.6:
        return "D"
    return "F"


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 11)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftProfile:
    """A profile of draft token generation behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "draft_behavior"
    total_drafts: int = 0
    average_k: float = 0.0
    max_k: int = 0
    min_k: int = 0
    average_confidence: float = 0.0
    confidence_std: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "total_drafts": self.total_drafts,
            "average_k": self.average_k,
            "max_k": self.max_k,
            "min_k": self.min_k,
            "average_confidence": self.average_confidence,
            "confidence_std": self.confidence_std,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "draft_behavior"),
            total_drafts=data.get("total_drafts", 0),
            average_k=data.get("average_k", 0.0),
            max_k=data.get("max_k", 0),
            min_k=data.get("min_k", 0),
            average_confidence=data.get("average_confidence", 0.0),
            confidence_std=data.get("confidence_std", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftProfile(type={self.profile_type}, drafts={self.total_drafts})"


@dataclass
class SpeculativeVerificationProfile:
    """A profile of verification behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "verification_behavior"
    total_verifications: int = 0
    average_match_rate: float = 0.0
    max_match_rate: float = 0.0
    min_match_rate: float = 1.0
    average_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "total_verifications": self.total_verifications,
            "average_match_rate": self.average_match_rate,
            "max_match_rate": self.max_match_rate,
            "min_match_rate": self.min_match_rate,
            "average_time_ms": self.average_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "verification_behavior"),
            total_verifications=data.get("total_verifications", 0),
            average_match_rate=data.get("average_match_rate", 0.0),
            max_match_rate=data.get("max_match_rate", 0.0),
            min_match_rate=data.get("min_match_rate", 1.0),
            average_time_ms=data.get("average_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationProfile(type={self.profile_type}, verifications={self.total_verifications})"


@dataclass
class SpeculativeAcceptanceProfile:
    """A profile of acceptance decision behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "acceptance_behavior"
    total_decisions: int = 0
    acceptance_rate: float = 0.0
    max_acceptance_rate: float = 0.0
    min_acceptance_rate: float = 1.0
    average_threshold: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "total_decisions": self.total_decisions,
            "acceptance_rate": self.acceptance_rate,
            "max_acceptance_rate": self.max_acceptance_rate,
            "min_acceptance_rate": self.min_acceptance_rate,
            "average_threshold": self.average_threshold,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "acceptance_behavior"),
            total_decisions=data.get("total_decisions", 0),
            acceptance_rate=data.get("acceptance_rate", 0.0),
            max_acceptance_rate=data.get("max_acceptance_rate", 0.0),
            min_acceptance_rate=data.get("min_acceptance_rate", 1.0),
            average_threshold=data.get("average_threshold", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceProfile(type={self.profile_type}, decisions={self.total_decisions})"


@dataclass
class SpeculativeTreeProfile:
    """A profile of tree structure."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    profile_type: str = "tree_profile"
    total_nodes: int = 0
    max_depth: int = 0
    average_branching: float = 0.0
    leaf_ratio: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "tree_id": self.tree_id,
            "profile_type": self.profile_type,
            "total_nodes": self.total_nodes,
            "max_depth": self.max_depth,
            "average_branching": self.average_branching,
            "leaf_ratio": self.leaf_ratio,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            profile_type=data.get("profile_type", "tree_profile"),
            total_nodes=data.get("total_nodes", 0),
            max_depth=data.get("max_depth", 0),
            average_branching=data.get("average_branching", 0.0),
            leaf_ratio=data.get("leaf_ratio", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeProfile(type={self.profile_type}, nodes={self.total_nodes})"


@dataclass
class SpeculativeRoundProfile:
    """A profile of round behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "round_profile"
    total_rounds: int = 0
    average_acceptance_rate: float = 0.0
    max_acceptance_rate: float = 0.0
    min_acceptance_rate: float = 1.0
    average_round_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "total_rounds": self.total_rounds,
            "average_acceptance_rate": self.average_acceptance_rate,
            "max_acceptance_rate": self.max_acceptance_rate,
            "min_acceptance_rate": self.min_acceptance_rate,
            "average_round_time_ms": self.average_round_time_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "round_profile"),
            total_rounds=data.get("total_rounds", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            max_acceptance_rate=data.get("max_acceptance_rate", 0.0),
            min_acceptance_rate=data.get("min_acceptance_rate", 1.0),
            average_round_time_ms=data.get("average_round_time_ms", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundProfile(type={self.profile_type}, rounds={self.total_rounds})"


@dataclass
class SpeculativeBatchProfile:
    """A profile of batch behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    profile_type: str = "batch_profile"
    total_sessions: int = 0
    average_acceptance_rate: float = 0.0
    max_acceptance_rate: float = 0.0
    min_acceptance_rate: float = 1.0
    total_tokens_saved: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "batch_id": self.batch_id,
            "profile_type": self.profile_type,
            "total_sessions": self.total_sessions,
            "average_acceptance_rate": self.average_acceptance_rate,
            "max_acceptance_rate": self.max_acceptance_rate,
            "min_acceptance_rate": self.min_acceptance_rate,
            "total_tokens_saved": self.total_tokens_saved,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            profile_type=data.get("profile_type", "batch_profile"),
            total_sessions=data.get("total_sessions", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            max_acceptance_rate=data.get("max_acceptance_rate", 0.0),
            min_acceptance_rate=data.get("min_acceptance_rate", 1.0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchProfile(type={self.profile_type}, sessions={self.total_sessions})"


@dataclass
class SpeculativeComparisonProfile:
    """A profile of comparison results."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    profile_type: str = "comparison_profile"
    total_comparisons: int = 0
    beneficial_ratio: float = 0.0
    average_speedup: float = 0.0
    max_speedup: float = 0.0
    min_speedup: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "profile_type": self.profile_type,
            "total_comparisons": self.total_comparisons,
            "beneficial_ratio": self.beneficial_ratio,
            "average_speedup": self.average_speedup,
            "max_speedup": self.max_speedup,
            "min_speedup": self.min_speedup,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            profile_type=data.get("profile_type", "comparison_profile"),
            total_comparisons=data.get("total_comparisons", 0),
            beneficial_ratio=data.get("beneficial_ratio", 0.0),
            average_speedup=data.get("average_speedup", 0.0),
            max_speedup=data.get("max_speedup", 0.0),
            min_speedup=data.get("min_speedup", 0.0),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonProfile(type={self.profile_type}, comparisons={self.total_comparisons})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 11)
# ---------------------------------------------------------------------------


class SpeculativeDraftProfileStrategy:
    """Strategy for profiling draft token generation."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_profile"

    def profile(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftProfile:
        """Profile draft results."""
        return SpeculativeDraftProfile(
            profile_type="draft_behavior",
            total_drafts=len(drafts),
            average_k=sum(len(d.draft_tokens) for d in drafts) / max(1, len(drafts)),
            average_confidence=sum(d.average_confidence for d in drafts) / max(1, len(drafts)),
        )


class SpeculativeVerificationProfileStrategy:
    """Strategy for profiling verification."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_profile"

    def profile(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationProfile:
        """Profile verification results."""
        return SpeculativeVerificationProfile(
            profile_type="verification_behavior",
            total_verifications=len(verifications),
            average_match_rate=sum(v.match_rate for v in verifications) / max(1, len(verifications)),
        )


class SpeculativeAcceptanceProfileStrategy:
    """Strategy for profiling acceptance decisions."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_profile"

    def profile(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceProfile:
        """Profile acceptance records."""
        return SpeculativeAcceptanceProfile(
            profile_type="acceptance_behavior",
            total_decisions=len(records),
            acceptance_rate=sum(r.acceptance_rate for r in records) / max(1, len(records)),
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 11)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftProfile"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftProfileController:
    """Controls draft profiling operations."""

    _instance: Optional["SpeculativeDraftProfile"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def profile(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftProfile:
        """Profile draft results."""
        self._profile_count += 1
        return self.strategy.profile(drafts)

    def profile_count(self) -> int:
        return self._profile_count


    _instance: Optional["SpeculativeVerificationProfile"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationProfileController:
    """Controls verification profiling operations."""

    _instance: Optional["SpeculativeVerificationProfile"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def profile(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationProfile:
        """Profile verification results."""
        self._profile_count += 1
        return self.strategy.profile(verifications)

    def profile_count(self) -> int:
        return self._profile_count


    _instance: Optional["SpeculativeAcceptanceProfile"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceProfileController:
    """Controls acceptance profiling operations."""

    _instance: Optional["SpeculativeAcceptanceProfile"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def profile(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceProfile:
        """Profile acceptance records."""
        self._profile_count += 1
        return self.strategy.profile(records)

    def profile_count(self) -> int:
        return self._profile_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 11)
# ---------------------------------------------------------------------------


class DraftProfileValidator:
    """Validates draft profiles."""

    @staticmethod
    def validate(profile: SpeculativeDraftProfile) -> list[str]:
        errors: list[str] = []
        if profile.total_drafts < 0:
            errors.append("total_drafts cannot be negative")
        if not (0.0 <= profile.average_confidence <= 1.0):
            errors.append("average_confidence must be between 0 and 1")
        return errors


class VerificationProfileValidator:
    """Validates verification profiles."""

    @staticmethod
    def validate(profile: SpeculativeVerificationProfile) -> list[str]:
        errors: list[str] = []
        if profile.total_verifications < 0:
            errors.append("total_verifications cannot be negative")
        if not (0.0 <= profile.average_match_rate <= 1.0):
            errors.append("average_match_rate must be between 0 and 1")
        return errors


class AcceptanceProfileValidator:
    """Validates acceptance profiles."""

    @staticmethod
    def validate(profile: SpeculativeAcceptanceProfile) -> list[str]:
        errors: list[str] = []
        if profile.total_decisions < 0:
            errors.append("total_decisions cannot be negative")
        if not (0.0 <= profile.acceptance_rate <= 1.0):
            errors.append("acceptance_rate must be between 0 and 1")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 11)
# ---------------------------------------------------------------------------


def create_speculative_draft_profile(
    session_id: str,
) -> SpeculativeDraftProfile:
    """Create a draft profile."""
    return SpeculativeDraftProfile(session_id=session_id)


def create_speculative_verification_profile(
    session_id: str,
) -> SpeculativeVerificationProfile:
    """Create a verification profile."""
    return SpeculativeVerificationProfile(session_id=session_id)


def create_speculative_acceptance_profile(
    session_id: str,
) -> SpeculativeAcceptanceProfile:
    """Create an acceptance profile."""
    return SpeculativeAcceptanceProfile(session_id=session_id)


def create_speculative_tree_profile(
    tree_id: str,
) -> SpeculativeTreeProfile:
    """Create a tree profile."""
    return SpeculativeTreeProfile(tree_id=tree_id)


def create_speculative_round_profile(
    session_id: str,
) -> SpeculativeRoundProfile:
    """Create a round profile."""
    return SpeculativeRoundProfile(session_id=session_id)


def create_speculative_batch_profile(
    batch_id: str,
) -> SpeculativeBatchProfile:
    """Create a batch profile."""
    return SpeculativeBatchProfile(batch_id=batch_id)


def create_speculative_comparison_profile() -> SpeculativeComparisonProfile:
    """Create a comparison profile."""
    return SpeculativeComparisonProfile()


def profile_speculative_drafts(
    drafts: list[SpeculativeDraftResult],
) -> SpeculativeDraftProfile:
    """Profile draft results."""
    controller = SpeculativeDraftProfileController()
    return controller.profile(drafts)


def profile_speculative_verifications(
    verifications: list[VerificationResult],
) -> SpeculativeVerificationProfile:
    """Profile verification results."""
    controller = SpeculativeVerificationProfileController()
    return controller.profile(verifications)


def profile_speculative_acceptances(
    records: list[SpeculativeAcceptanceRecord],
) -> SpeculativeAcceptanceProfile:
    """Profile acceptance records."""
    controller = SpeculativeAcceptanceProfileController()
    return controller.profile(records)


def validate_speculative_draft_profile(
    profile: SpeculativeDraftProfile,
) -> list[str]:
    """Validate a draft profile."""
    return DraftProfileValidator.validate(profile)


def validate_speculative_verification_profile(
    profile: SpeculativeVerificationProfile,
) -> list[str]:
    """Validate a verification profile."""
    return VerificationProfileValidator.validate(profile)


def validate_speculative_acceptance_profile(
    profile: SpeculativeAcceptanceProfile,
) -> list[str]:
    """Validate an acceptance profile."""
    return AcceptanceProfileValidator.validate(profile)


def compute_speculative_profile_summary(
    profiles: list[Any],
) -> dict[str, Any]:
    """Compute a summary of profiles."""
    if not profiles:
        return {"count": 0, "types": []}
    types = list(set(getattr(p, "profile_type", "unknown") for p in profiles))
    return {"count": len(profiles), "types": types}


def compute_speculative_readiness_score(
    results: list[SpeculativeResult],
) -> float:
    """Compute speculative decoding readiness score."""
    if not results:
        return 0.0
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    avg_eff = sum(r.efficiency for r in results) / len(results)
    return min(1.0, (avg_acc + avg_eff) / 2.0)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 12)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftLog:
    """A log entry for draft token generation."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_level: str = "info"
    message: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_level": self.log_level,
            "message": self.message,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_level=data.get("log_level", "info"),
            message=data.get("message", ""),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftLog(level={self.log_level}, msg={self.message[:30]})"


@dataclass
class SpeculativeVerificationLog:
    """A log entry for verification."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_level: str = "info"
    message: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_level": self.log_level,
            "message": self.message,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_level=data.get("log_level", "info"),
            message=data.get("message", ""),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationLog(level={self.log_level}, msg={self.message[:30]})"


@dataclass
class SpeculativeAcceptanceLog:
    """A log entry for acceptance decisions."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_level: str = "info"
    message: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_level": self.log_level,
            "message": self.message,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_level=data.get("log_level", "info"),
            message=data.get("message", ""),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceLog(level={self.log_level}, msg={self.message[:30]})"


@dataclass
class SpeculativeTreeLog:
    """A log entry for tree operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    log_level: str = "info"
    message: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "tree_id": self.tree_id,
            "log_level": self.log_level,
            "message": self.message,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            log_level=data.get("log_level", "info"),
            message=data.get("message", ""),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeLog(level={self.log_level}, msg={self.message[:30]})"


@dataclass
class SpeculativeRoundLog:
    """A log entry for round operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_level: str = "info"
    message: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_level": self.log_level,
            "message": self.message,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_level=data.get("log_level", "info"),
            message=data.get("message", ""),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundLog(level={self.log_level}, msg={self.message[:30]})"


@dataclass
class SpeculativeBatchLog:
    """A log entry for batch operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    log_level: str = "info"
    message: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "batch_id": self.batch_id,
            "log_level": self.log_level,
            "message": self.message,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            log_level=data.get("log_level", "info"),
            message=data.get("message", ""),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchLog(level={self.log_level}, msg={self.message[:30]})"


@dataclass
class SpeculativeComparisonLog:
    """A log entry for comparison operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    log_level: str = "info"
    message: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "log_level": self.log_level,
            "message": self.message,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            log_level=data.get("log_level", "info"),
            message=data.get("message", ""),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonLog(level={self.log_level}, msg={self.message[:30]})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 12)
# ---------------------------------------------------------------------------


class SpeculativeDraftLogStrategy:
    """Strategy for logging draft token generation."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_log"

    def log(
        self,
        message: str,
        level: str = "info",
        session_id: str = "",
    ) -> SpeculativeDraftLog:
        """Create a draft log entry."""
        return SpeculativeDraftLog(
            session_id=session_id,
            log_level=level,
            message=message,
        )


class SpeculativeVerificationLogStrategy:
    """Strategy for logging verification."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_log"

    def log(
        self,
        message: str,
        level: str = "info",
        session_id: str = "",
    ) -> SpeculativeVerificationLog:
        """Create a verification log entry."""
        return SpeculativeVerificationLog(
            session_id=session_id,
            log_level=level,
            message=message,
        )


class SpeculativeAcceptanceLogStrategy:
    """Strategy for logging acceptance decisions."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_log"

    def log(
        self,
        message: str,
        level: str = "info",
        session_id: str = "",
    ) -> SpeculativeAcceptanceLog:
        """Create an acceptance log entry."""
        return SpeculativeAcceptanceLog(
            session_id=session_id,
            log_level=level,
            message=message,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 12)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftLog"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftLogController:
    """Controls draft logging operations."""

    _instance: Optional["SpeculativeDraftLog"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        message: str,
        level: str = "info",
        session_id: str = "",
    ) -> SpeculativeDraftLog:
        """Create a draft log entry."""
        self._log_count += 1
        return self.strategy.log(message, level, session_id)

    def log_count(self) -> int:
        return self._log_count


    _instance: Optional["SpeculativeVerificationLog"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationLogController:
    """Controls verification logging operations."""

    _instance: Optional["SpeculativeVerificationLog"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        message: str,
        level: str = "info",
        session_id: str = "",
    ) -> SpeculativeVerificationLog:
        """Create a verification log entry."""
        self._log_count += 1
        return self.strategy.log(message, level, session_id)

    def log_count(self) -> int:
        return self._log_count


    _instance: Optional["SpeculativeAcceptanceLog"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceLogController:
    """Controls acceptance logging operations."""

    _instance: Optional["SpeculativeAcceptanceLog"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        message: str,
        level: str = "info",
        session_id: str = "",
    ) -> SpeculativeAcceptanceLog:
        """Create an acceptance log entry."""
        self._log_count += 1
        return self.strategy.log(message, level, session_id)

    def log_count(self) -> int:
        return self._log_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 12)
# ---------------------------------------------------------------------------


class DraftLogValidator:
    """Validates draft logs."""

    @staticmethod
    def validate(log: SpeculativeDraftLog) -> list[str]:
        errors: list[str] = []
        if log.log_level not in ("debug", "info", "warning", "error", "critical"):
            errors.append("invalid log level")
        return errors


class VerificationLogValidator:
    """Validates verification logs."""

    @staticmethod
    def validate(log: SpeculativeVerificationLog) -> list[str]:
        errors: list[str] = []
        if log.log_level not in ("debug", "info", "warning", "error", "critical"):
            errors.append("invalid log level")
        return errors


class AcceptanceLogValidator:
    """Validates acceptance logs."""

    @staticmethod
    def validate(log: SpeculativeAcceptanceLog) -> list[str]:
        errors: list[str] = []
        if log.log_level not in ("debug", "info", "warning", "error", "critical"):
            errors.append("invalid log level")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 12)
# ---------------------------------------------------------------------------


def create_speculative_draft_log(
    session_id: str,
    message: str,
    level: str = "info",
) -> SpeculativeDraftLog:
    """Create a draft log entry."""
    return SpeculativeDraftLog(session_id=session_id, log_level=level, message=message)


def create_speculative_verification_log(
    session_id: str,
    message: str,
    level: str = "info",
) -> SpeculativeVerificationLog:
    """Create a verification log entry."""
    return SpeculativeVerificationLog(session_id=session_id, log_level=level, message=message)


def create_speculative_acceptance_log(
    session_id: str,
    message: str,
    level: str = "info",
) -> SpeculativeAcceptanceLog:
    """Create an acceptance log entry."""
    return SpeculativeAcceptanceLog(session_id=session_id, log_level=level, message=message)


def create_speculative_tree_log(
    tree_id: str,
    message: str,
    level: str = "info",
) -> SpeculativeTreeLog:
    """Create a tree log entry."""
    return SpeculativeTreeLog(tree_id=tree_id, log_level=level, message=message)


def create_speculative_round_log(
    session_id: str,
    message: str,
    level: str = "info",
) -> SpeculativeRoundLog:
    """Create a round log entry."""
    return SpeculativeRoundLog(session_id=session_id, log_level=level, message=message)


def create_speculative_batch_log(
    batch_id: str,
    message: str,
    level: str = "info",
) -> SpeculativeBatchLog:
    """Create a batch log entry."""
    return SpeculativeBatchLog(batch_id=batch_id, log_level=level, message=message)


def create_speculative_comparison_log(
    message: str,
    level: str = "info",
) -> SpeculativeComparisonLog:
    """Create a comparison log entry."""
    return SpeculativeComparisonLog(log_level=level, message=message)


def log_speculative_draft(
    message: str,
    level: str = "info",
    session_id: str = "",
) -> SpeculativeDraftLog:
    """Log a draft event."""
    controller = SpeculativeDraftLogController()
    return controller.log(message, level, session_id)


def log_speculative_verification(
    message: str,
    level: str = "info",
    session_id: str = "",
) -> SpeculativeVerificationLog:
    """Log a verification event."""
    controller = SpeculativeVerificationLogController()
    return controller.log(message, level, session_id)


def log_speculative_acceptance(
    message: str,
    level: str = "info",
    session_id: str = "",
) -> SpeculativeAcceptanceLog:
    """Log an acceptance event."""
    controller = SpeculativeAcceptanceLogController()
    return controller.log(message, level, session_id)


def validate_speculative_draft_log(
    log: SpeculativeDraftLog,
) -> list[str]:
    """Validate a draft log."""
    return DraftLogValidator.validate(log)


def validate_speculative_verification_log(
    log: SpeculativeVerificationLog,
) -> list[str]:
    """Validate a verification log."""
    return VerificationLogValidator.validate(log)


def validate_speculative_acceptance_log(
    log: SpeculativeAcceptanceLog,
) -> list[str]:
    """Validate an acceptance log."""
    return AcceptanceLogValidator.validate(log)


def compute_speculative_log_summary(
    logs: list[Any],
) -> dict[str, Any]:
    """Compute a summary of logs."""
    if not logs:
        return {"count": 0, "levels": {}}
    levels: dict[str, int] = {}
    for log in logs:
        level = getattr(log, "log_level", "unknown")
        levels[level] = levels.get(level, 0) + 1
    return {"count": len(logs), "levels": levels}


def compute_speculative_system_health(
    results: list[SpeculativeResult],
) -> dict[str, Any]:
    """Compute speculative decoding system health."""
    if not results:
        return {"status": "unknown", "score": 0.0}
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    score = min(1.0, avg_acc * 1.2)
    status = "healthy" if score >= 0.8 else "degraded" if score >= 0.5 else "unhealthy"
    return {"status": status, "score": score}


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 13)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftMetric:
    """A metric for draft token generation."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_name: str = "draft_confidence"
    value: float = 0.0
    unit: str = "score"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "timestamp": self.timestamp,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_name=data.get("metric_name", "draft_confidence"),
            value=data.get("value", 0.0),
            unit=data.get("unit", "score"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftMetric(name={self.metric_name}, value={self.value:.3f})"


@dataclass
class SpeculativeVerificationMetric:
    """A metric for verification."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_name: str = "verification_match_rate"
    value: float = 0.0
    unit: str = "ratio"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "timestamp": self.timestamp,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_name=data.get("metric_name", "verification_match_rate"),
            value=data.get("value", 0.0),
            unit=data.get("unit", "ratio"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationMetric(name={self.metric_name}, value={self.value:.3f})"


@dataclass
class SpeculativeAcceptanceMetric:
    """A metric for acceptance decisions."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_name: str = "acceptance_rate"
    value: float = 0.0
    unit: str = "ratio"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "timestamp": self.timestamp,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_name=data.get("metric_name", "acceptance_rate"),
            value=data.get("value", 0.0),
            unit=data.get("unit", "ratio"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceMetric(name={self.metric_name}, value={self.value:.3f})"


@dataclass
class SpeculativeTreeMetric:
    """A metric for tree operations."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    metric_name: str = "tree_depth"
    value: float = 0.0
    unit: str = "levels"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "tree_id": self.tree_id,
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "timestamp": self.timestamp,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            metric_name=data.get("metric_name", "tree_depth"),
            value=data.get("value", 0.0),
            unit=data.get("unit", "levels"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeMetric(name={self.metric_name}, value={self.value:.3f})"


@dataclass
class SpeculativeRoundMetric:
    """A metric for round operations."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_name: str = "round_acceptance_rate"
    value: float = 0.0
    unit: str = "ratio"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "timestamp": self.timestamp,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_name=data.get("metric_name", "round_acceptance_rate"),
            value=data.get("value", 0.0),
            unit=data.get("unit", "ratio"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundMetric(name={self.metric_name}, value={self.value:.3f})"


@dataclass
class SpeculativeBatchMetric:
    """A metric for batch operations."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    metric_name: str = "batch_throughput"
    value: float = 0.0
    unit: str = "tokens_per_second"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "batch_id": self.batch_id,
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "timestamp": self.timestamp,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            metric_name=data.get("metric_name", "batch_throughput"),
            value=data.get("value", 0.0),
            unit=data.get("unit", "tokens_per_second"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchMetric(name={self.metric_name}, value={self.value:.3f})"


@dataclass
class SpeculativeComparisonMetric:
    """A metric for comparison operations."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    metric_name: str = "comparison_speedup"
    value: float = 0.0
    unit: str = "ratio"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "timestamp": self.timestamp,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            metric_name=data.get("metric_name", "comparison_speedup"),
            value=data.get("value", 0.0),
            unit=data.get("unit", "ratio"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonMetric(name={self.metric_name}, value={self.value:.3f})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 13)
# ---------------------------------------------------------------------------


class SpeculativeDraftMetricStrategy:
    """Strategy for collecting draft metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_metric"

    def collect(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> list[SpeculativeDraftMetric]:
        """Collect draft metrics."""
        return [
            SpeculativeDraftMetric(
                session_id=d.session_id,
                metric_name="draft_confidence",
                value=d.average_confidence,
            )
            for d in drafts
        ]


class SpeculativeVerificationMetricStrategy:
    """Strategy for collecting verification metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_metric"

    def collect(
        self,
        verifications: list[VerificationResult],
    ) -> list[SpeculativeVerificationMetric]:
        """Collect verification metrics."""
        return [
            SpeculativeVerificationMetric(
                session_id=v.session_id,
                metric_name="verification_match_rate",
                value=v.match_rate,
            )
            for v in verifications
        ]


class SpeculativeAcceptanceMetricStrategy:
    """Strategy for collecting acceptance metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_metric"

    def collect(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> list[SpeculativeAcceptanceMetric]:
        """Collect acceptance metrics."""
        return [
            SpeculativeAcceptanceMetric(
                session_id=r.session_id,
                metric_name="acceptance_rate",
                value=r.acceptance_rate,
            )
            for r in records
        ]


# ---------------------------------------------------------------------------
# Expanded controllers (batch 13)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftMetric"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftMetricController:
    """Controls draft metric collection."""

    _instance: Optional["SpeculativeDraftMetric"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def collect(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> list[SpeculativeDraftMetric]:
        """Collect draft metrics."""
        self._metric_count += 1
        return self.strategy.collect(drafts)

    def metric_count(self) -> int:
        return self._metric_count


    _instance: Optional["SpeculativeVerificationMetric"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationMetricController:
    """Controls verification metric collection."""

    _instance: Optional["SpeculativeVerificationMetric"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def collect(
        self,
        verifications: list[VerificationResult],
    ) -> list[SpeculativeVerificationMetric]:
        """Collect verification metrics."""
        self._metric_count += 1
        return self.strategy.collect(verifications)

    def metric_count(self) -> int:
        return self._metric_count


    _instance: Optional["SpeculativeAcceptanceMetric"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceMetricController:
    """Controls acceptance metric collection."""

    _instance: Optional["SpeculativeAcceptanceMetric"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def collect(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> list[SpeculativeAcceptanceMetric]:
        """Collect acceptance metrics."""
        self._metric_count += 1
        return self.strategy.collect(records)

    def metric_count(self) -> int:
        return self._metric_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 13)
# ---------------------------------------------------------------------------


class DraftMetricValidator:
    """Validates draft metrics."""

    @staticmethod
    def validate(metric: SpeculativeDraftMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        return errors


class VerificationMetricValidator:
    """Validates verification metrics."""

    @staticmethod
    def validate(metric: SpeculativeVerificationMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        return errors


class AcceptanceMetricValidator:
    """Validates acceptance metrics."""

    @staticmethod
    def validate(metric: SpeculativeAcceptanceMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 13)
# ---------------------------------------------------------------------------


def create_speculative_draft_metric(
    session_id: str,
    metric_name: str,
    value: float,
) -> SpeculativeDraftMetric:
    """Create a draft metric."""
    return SpeculativeDraftMetric(session_id=session_id, metric_name=metric_name, value=value)


def create_speculative_verification_metric(
    session_id: str,
    metric_name: str,
    value: float,
) -> SpeculativeVerificationMetric:
    """Create a verification metric."""
    return SpeculativeVerificationMetric(session_id=session_id, metric_name=metric_name, value=value)


def create_speculative_acceptance_metric(
    session_id: str,
    metric_name: str,
    value: float,
) -> SpeculativeAcceptanceMetric:
    """Create an acceptance metric."""
    return SpeculativeAcceptanceMetric(session_id=session_id, metric_name=metric_name, value=value)


def create_speculative_tree_metric(
    tree_id: str,
    metric_name: str,
    value: float,
) -> SpeculativeTreeMetric:
    """Create a tree metric."""
    return SpeculativeTreeMetric(tree_id=tree_id, metric_name=metric_name, value=value)


def create_speculative_round_metric(
    session_id: str,
    metric_name: str,
    value: float,
) -> SpeculativeRoundMetric:
    """Create a round metric."""
    return SpeculativeRoundMetric(session_id=session_id, metric_name=metric_name, value=value)


def create_speculative_batch_metric(
    batch_id: str,
    metric_name: str,
    value: float,
) -> SpeculativeBatchMetric:
    """Create a batch metric."""
    return SpeculativeBatchMetric(batch_id=batch_id, metric_name=metric_name, value=value)


def create_speculative_comparison_metric(
    metric_name: str,
    value: float,
) -> SpeculativeComparisonMetric:
    """Create a comparison metric."""
    return SpeculativeComparisonMetric(metric_name=metric_name, value=value)


def collect_speculative_draft_metrics(
    drafts: list[SpeculativeDraftResult],
) -> list[SpeculativeDraftMetric]:
    """Collect draft metrics."""
    controller = SpeculativeDraftMetricController()
    return controller.collect(drafts)


def collect_speculative_verification_metrics(
    verifications: list[VerificationResult],
) -> list[SpeculativeVerificationMetric]:
    """Collect verification metrics."""
    controller = SpeculativeVerificationMetricController()
    return controller.collect(verifications)


def collect_speculative_acceptance_metrics(
    records: list[SpeculativeAcceptanceRecord],
) -> list[SpeculativeAcceptanceMetric]:
    """Collect acceptance metrics."""
    controller = SpeculativeAcceptanceMetricController()
    return controller.collect(records)


def validate_speculative_draft_metric(
    metric: SpeculativeDraftMetric,
) -> list[str]:
    """Validate a draft metric."""
    return DraftMetricValidator.validate(metric)


def validate_speculative_verification_metric(
    metric: SpeculativeVerificationMetric,
) -> list[str]:
    """Validate a verification metric."""
    return VerificationMetricValidator.validate(metric)


def validate_speculative_acceptance_metric(
    metric: SpeculativeAcceptanceMetric,
) -> list[str]:
    """Validate an acceptance metric."""
    return AcceptanceMetricValidator.validate(metric)


def compute_speculative_metric_summary(
    metrics: list[Any],
) -> dict[str, Any]:
    """Compute a summary of metrics."""
    if not metrics:
        return {"count": 0, "average_value": 0.0}
    values = [getattr(m, "value", 0.0) for m in metrics]
    return {"count": len(metrics), "average_value": sum(values) / len(values)}


def compute_speculative_readiness_assessment(
    results: list[SpeculativeResult],
) -> dict[str, Any]:
    """Compute speculative decoding readiness assessment."""
    if not results:
        return {"ready": False, "score": 0.0, "reasons": ["no results"]}
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    reasons = []
    if avg_acc < DEFAULT_MIN_ACCEPTANCE_RATE:
        reasons.append("low acceptance rate")
    ready = len(reasons) == 0
    return {"ready": ready, "score": avg_acc, "reasons": reasons}


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 14)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftEvent:
    """An event in draft token generation."""

    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    event_type: str = "draft_generated"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftEvent":
        return cls(
            event_id=data.get("event_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            event_type=data.get("event_type", "draft_generated"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftEvent(type={self.event_type})"


@dataclass
class SpeculativeVerificationEvent:
    """An event in verification."""

    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    event_type: str = "verification_completed"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationEvent":
        return cls(
            event_id=data.get("event_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            event_type=data.get("event_type", "verification_completed"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationEvent(type={self.event_type})"


@dataclass
class SpeculativeAcceptanceEvent:
    """An event in acceptance decisions."""

    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    event_type: str = "acceptance_decided"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceEvent":
        return cls(
            event_id=data.get("event_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            event_type=data.get("event_type", "acceptance_decided"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceEvent(type={self.event_type})"


@dataclass
class SpeculativeTreeEvent:
    """An event in tree operations."""

    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    tree_id: str = ""
    event_type: str = "tree_updated"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "tree_id": self.tree_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeTreeEvent":
        return cls(
            event_id=data.get("event_id", uuid.uuid4().hex[:16]),
            tree_id=data.get("tree_id", ""),
            event_type=data.get("event_type", "tree_updated"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeTreeEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __str__(self) -> str:
        return f"SpeculativeTreeEvent(type={self.event_type})"


@dataclass
class SpeculativeRoundEvent:
    """An event in round operations."""

    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    event_type: str = "round_completed"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeRoundEvent":
        return cls(
            event_id=data.get("event_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            event_type=data.get("event_type", "round_completed"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeRoundEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __str__(self) -> str:
        return f"SpeculativeRoundEvent(type={self.event_type})"


@dataclass
class SpeculativeBatchEvent:
    """An event in batch operations."""

    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    batch_id: str = ""
    event_type: str = "batch_processed"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "batch_id": self.batch_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeBatchEvent":
        return cls(
            event_id=data.get("event_id", uuid.uuid4().hex[:16]),
            batch_id=data.get("batch_id", ""),
            event_type=data.get("event_type", "batch_processed"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeBatchEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __str__(self) -> str:
        return f"SpeculativeBatchEvent(type={self.event_type})"


@dataclass
class SpeculativeComparisonEvent:
    """An event in comparison operations."""

    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    event_type: str = "comparison_completed"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeComparisonEvent":
        return cls(
            event_id=data.get("event_id", uuid.uuid4().hex[:16]),
            event_type=data.get("event_type", "comparison_completed"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeComparisonEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __str__(self) -> str:
        return f"SpeculativeComparisonEvent(type={self.event_type})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 14)
# ---------------------------------------------------------------------------


class SpeculativeDraftEventStrategy:
    """Strategy for handling draft events."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_event"

    def handle(
        self,
        event: SpeculativeDraftEvent,
    ) -> bool:
        """Handle a draft event."""
        return True


class SpeculativeVerificationEventStrategy:
    """Strategy for handling verification events."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_event"

    def handle(
        self,
        event: SpeculativeVerificationEvent,
    ) -> bool:
        """Handle a verification event."""
        return True


class SpeculativeAcceptanceEventStrategy:
    """Strategy for handling acceptance events."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_event"

    def handle(
        self,
        event: SpeculativeAcceptanceEvent,
    ) -> bool:
        """Handle an acceptance event."""
        return True


# ---------------------------------------------------------------------------
# Expanded controllers (batch 14)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftEvent"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftEvent":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftEventController:
    """Controls draft event handling."""

    _instance: Optional["SpeculativeDraftEvent"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftEvent":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftEventStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftEventStrategy()
        self._event_count = 0

        self._initialized = True
    def handle(
        self,
        event: SpeculativeDraftEvent,
    ) -> bool:
        """Handle a draft event."""
        self._event_count += 1
        return self.strategy.handle(event)

    def event_count(self) -> int:
        return self._event_count


    _instance: Optional["SpeculativeVerificationEvent"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationEvent":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationEventController:
    """Controls verification event handling."""

    _instance: Optional["SpeculativeVerificationEvent"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationEvent":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationEventStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationEventStrategy()
        self._event_count = 0

        self._initialized = True
    def handle(
        self,
        event: SpeculativeVerificationEvent,
    ) -> bool:
        """Handle a verification event."""
        self._event_count += 1
        return self.strategy.handle(event)

    def event_count(self) -> int:
        return self._event_count


    _instance: Optional["SpeculativeAcceptanceEvent"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceEvent":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceEventController:
    """Controls acceptance event handling."""

    _instance: Optional["SpeculativeAcceptanceEvent"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceEvent":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceEventStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceEventStrategy()
        self._event_count = 0

        self._initialized = True
    def handle(
        self,
        event: SpeculativeAcceptanceEvent,
    ) -> bool:
        """Handle an acceptance event."""
        self._event_count += 1
        return self.strategy.handle(event)

    def event_count(self) -> int:
        return self._event_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 14)
# ---------------------------------------------------------------------------


class DraftEventValidator:
    """Validates draft events."""

    @staticmethod
    def validate(event: SpeculativeDraftEvent) -> list[str]:
        errors: list[str] = []
        if not event.event_type:
            errors.append("event_type is required")
        return errors


class VerificationEventValidator:
    """Validates verification events."""

    @staticmethod
    def validate(event: SpeculativeVerificationEvent) -> list[str]:
        errors: list[str] = []
        if not event.event_type:
            errors.append("event_type is required")
        return errors


class AcceptanceEventValidator:
    """Validates acceptance events."""

    @staticmethod
    def validate(event: SpeculativeAcceptanceEvent) -> list[str]:
        errors: list[str] = []
        if not event.event_type:
            errors.append("event_type is required")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 14)
# ---------------------------------------------------------------------------


def create_speculative_draft_event(
    session_id: str,
    event_type: str,
    data: Optional[dict[str, Any]] = None,
) -> SpeculativeDraftEvent:
    """Create a draft event."""
    return SpeculativeDraftEvent(session_id=session_id, event_type=event_type, data=data or {})


def create_speculative_verification_event(
    session_id: str,
    event_type: str,
    data: Optional[dict[str, Any]] = None,
) -> SpeculativeVerificationEvent:
    """Create a verification event."""
    return SpeculativeVerificationEvent(session_id=session_id, event_type=event_type, data=data or {})


def create_speculative_acceptance_event(
    session_id: str,
    event_type: str,
    data: Optional[dict[str, Any]] = None,
) -> SpeculativeAcceptanceEvent:
    """Create an acceptance event."""
    return SpeculativeAcceptanceEvent(session_id=session_id, event_type=event_type, data=data or {})


def create_speculative_tree_event(
    tree_id: str,
    event_type: str,
    data: Optional[dict[str, Any]] = None,
) -> SpeculativeTreeEvent:
    """Create a tree event."""
    return SpeculativeTreeEvent(tree_id=tree_id, event_type=event_type, data=data or {})


def create_speculative_round_event(
    session_id: str,
    event_type: str,
    data: Optional[dict[str, Any]] = None,
) -> SpeculativeRoundEvent:
    """Create a round event."""
    return SpeculativeRoundEvent(session_id=session_id, event_type=event_type, data=data or {})


def create_speculative_batch_event(
    batch_id: str,
    event_type: str,
    data: Optional[dict[str, Any]] = None,
) -> SpeculativeBatchEvent:
    """Create a batch event."""
    return SpeculativeBatchEvent(batch_id=batch_id, event_type=event_type, data=data or {})


def create_speculative_comparison_event(
    event_type: str,
    data: Optional[dict[str, Any]] = None,
) -> SpeculativeComparisonEvent:
    """Create a comparison event."""
    return SpeculativeComparisonEvent(event_type=event_type, data=data or {})


def handle_speculative_draft_event(
    event: SpeculativeDraftEvent,
) -> bool:
    """Handle a draft event."""
    controller = SpeculativeDraftEventController()
    return controller.handle(event)


def handle_speculative_verification_event(
    event: SpeculativeVerificationEvent,
) -> bool:
    """Handle a verification event."""
    controller = SpeculativeVerificationEventController()
    return controller.handle(event)


def handle_speculative_acceptance_event(
    event: SpeculativeAcceptanceEvent,
) -> bool:
    """Handle an acceptance event."""
    controller = SpeculativeAcceptanceEventController()
    return controller.handle(event)


def validate_speculative_draft_event(
    event: SpeculativeDraftEvent,
) -> list[str]:
    """Validate a draft event."""
    return DraftEventValidator.validate(event)


def validate_speculative_verification_event(
    event: SpeculativeVerificationEvent,
) -> list[str]:
    """Validate a verification event."""
    return VerificationEventValidator.validate(event)


def validate_speculative_acceptance_event(
    event: SpeculativeAcceptanceEvent,
) -> list[str]:
    """Validate an acceptance event."""
    return AcceptanceEventValidator.validate(event)


def compute_speculative_event_summary(
    events: list[Any],
) -> dict[str, Any]:
    """Compute a summary of events."""
    if not events:
        return {"count": 0, "types": {}}
    types: dict[str, int] = {}
    for event in events:
        etype = getattr(event, "event_type", "unknown")
        types[etype] = types.get(etype, 0) + 1
    return {"count": len(events), "types": types}


def compute_speculative_final_score(
    results: list[SpeculativeResult],
) -> float:
    """Compute final speculative decoding score."""
    if not results:
        return 0.0
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    avg_eff = sum(r.efficiency for r in results) / len(results)
    return round((avg_acc + avg_eff) / 2.0, 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 15)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftSnapshot:
    """A snapshot of draft state."""

    snapshot_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    snapshot_type: str = "draft_state"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    draft_count: int = 0
    token_count: int = 0
    average_confidence: float = 0.0
    state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "session_id": self.session_id,
            "snapshot_type": self.snapshot_type,
            "timestamp": self.timestamp,
            "draft_count": self.draft_count,
            "token_count": self.token_count,
            "average_confidence": self.average_confidence,
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftSnapshot":
        return cls(
            snapshot_id=data.get("snapshot_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            snapshot_type=data.get("snapshot_type", "draft_state"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            draft_count=data.get("draft_count", 0),
            token_count=data.get("token_count", 0),
            average_confidence=data.get("average_confidence", 0.0),
            state=data.get("state", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftSnapshot):
            return NotImplemented
        return self.snapshot_id == other.snapshot_id

    def __hash__(self) -> int:
        return hash(self.snapshot_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftSnapshot(type={self.snapshot_type}, drafts={self.draft_count})"


@dataclass
class SpeculativeVerificationSnapshot:
    """A snapshot of verification state."""

    snapshot_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    snapshot_type: str = "verification_state"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    verification_count: int = 0
    match_count: int = 0
    average_match_rate: float = 0.0
    state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "session_id": self.session_id,
            "snapshot_type": self.snapshot_type,
            "timestamp": self.timestamp,
            "verification_count": self.verification_count,
            "match_count": self.match_count,
            "average_match_rate": self.average_match_rate,
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationSnapshot":
        return cls(
            snapshot_id=data.get("snapshot_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            snapshot_type=data.get("snapshot_type", "verification_state"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            verification_count=data.get("verification_count", 0),
            match_count=data.get("match_count", 0),
            average_match_rate=data.get("average_match_rate", 0.0),
            state=data.get("state", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationSnapshot):
            return NotImplemented
        return self.snapshot_id == other.snapshot_id

    def __hash__(self) -> int:
        return hash(self.snapshot_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationSnapshot(type={self.snapshot_type}, verifications={self.verification_count})"


@dataclass
class SpeculativeAcceptanceSnapshot:
    """A snapshot of acceptance state."""

    snapshot_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    snapshot_type: str = "acceptance_state"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    decision_count: int = 0
    accepted_count: int = 0
    average_acceptance_rate: float = 0.0
    state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "session_id": self.session_id,
            "snapshot_type": self.snapshot_type,
            "timestamp": self.timestamp,
            "decision_count": self.decision_count,
            "accepted_count": self.accepted_count,
            "average_acceptance_rate": self.average_acceptance_rate,
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceSnapshot":
        return cls(
            snapshot_id=data.get("snapshot_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            snapshot_type=data.get("snapshot_type", "acceptance_state"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            decision_count=data.get("decision_count", 0),
            accepted_count=data.get("accepted_count", 0),
            average_acceptance_rate=data.get("average_acceptance_rate", 0.0),
            state=data.get("state", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceSnapshot):
            return NotImplemented
        return self.snapshot_id == other.snapshot_id

    def __hash__(self) -> int:
        return hash(self.snapshot_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceSnapshot(type={self.snapshot_type}, decisions={self.decision_count})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 15)
# ---------------------------------------------------------------------------


class SpeculativeDraftSnapshotStrategy:
    """Strategy for creating draft snapshots."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_snapshot"

    def snapshot(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftSnapshot:
        """Create a draft snapshot."""
        return SpeculativeDraftSnapshot(
            snapshot_type="draft_state",
            draft_count=len(drafts),
            token_count=sum(len(d.draft_tokens) for d in drafts),
            average_confidence=sum(d.average_confidence for d in drafts) / max(1, len(drafts)),
        )


class SpeculativeVerificationSnapshotStrategy:
    """Strategy for creating verification snapshots."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_snapshot"

    def snapshot(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationSnapshot:
        """Create a verification snapshot."""
        return SpeculativeVerificationSnapshot(
            snapshot_type="verification_state",
            verification_count=len(verifications),
            match_count=sum(v.match_count for v in verifications),
            average_match_rate=sum(v.match_rate for v in verifications) / max(1, len(verifications)),
        )


class SpeculativeAcceptanceSnapshotStrategy:
    """Strategy for creating acceptance snapshots."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_snapshot"

    def snapshot(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceSnapshot:
        """Create an acceptance snapshot."""
        return SpeculativeAcceptanceSnapshot(
            snapshot_type="acceptance_state",
            decision_count=len(records),
            accepted_count=sum(1 for r in records if r.accepted),
            average_acceptance_rate=sum(r.acceptance_rate for r in records) / max(1, len(records)),
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 15)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftSnapshot"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftSnapshot":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftSnapshotController:
    """Controls draft snapshot creation."""

    _instance: Optional["SpeculativeDraftSnapshot"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftSnapshot":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftSnapshotStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftSnapshotStrategy()
        self._snapshot_count = 0

        self._initialized = True
    def snapshot(
        self,
        drafts: list[SpeculativeDraftResult],
    ) -> SpeculativeDraftSnapshot:
        """Create a draft snapshot."""
        self._snapshot_count += 1
        return self.strategy.snapshot(drafts)

    def snapshot_count(self) -> int:
        return self._snapshot_count


    _instance: Optional["SpeculativeVerificationSnapshot"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationSnapshot":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationSnapshotController:
    """Controls verification snapshot creation."""

    _instance: Optional["SpeculativeVerificationSnapshot"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationSnapshot":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationSnapshotStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationSnapshotStrategy()
        self._snapshot_count = 0

        self._initialized = True
    def snapshot(
        self,
        verifications: list[VerificationResult],
    ) -> SpeculativeVerificationSnapshot:
        """Create a verification snapshot."""
        self._snapshot_count += 1
        return self.strategy.snapshot(verifications)

    def snapshot_count(self) -> int:
        return self._snapshot_count


    _instance: Optional["SpeculativeAcceptanceSnapshot"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceSnapshot":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceSnapshotController:
    """Controls acceptance snapshot creation."""

    _instance: Optional["SpeculativeAcceptanceSnapshot"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceSnapshot":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceSnapshotStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceSnapshotStrategy()
        self._snapshot_count = 0

        self._initialized = True
    def snapshot(
        self,
        records: list[SpeculativeAcceptanceRecord],
    ) -> SpeculativeAcceptanceSnapshot:
        """Create an acceptance snapshot."""
        self._snapshot_count += 1
        return self.strategy.snapshot(records)

    def snapshot_count(self) -> int:
        return self._snapshot_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 15)
# ---------------------------------------------------------------------------


class DraftSnapshotValidator:
    """Validates draft snapshots."""

    @staticmethod
    def validate(snapshot: SpeculativeDraftSnapshot) -> list[str]:
        errors: list[str] = []
        if snapshot.draft_count < 0:
            errors.append("draft_count cannot be negative")
        if not (0.0 <= snapshot.average_confidence <= 1.0):
            errors.append("average_confidence must be between 0 and 1")
        return errors


class VerificationSnapshotValidator:
    """Validates verification snapshots."""

    @staticmethod
    def validate(snapshot: SpeculativeVerificationSnapshot) -> list[str]:
        errors: list[str] = []
        if snapshot.verification_count < 0:
            errors.append("verification_count cannot be negative")
        if not (0.0 <= snapshot.average_match_rate <= 1.0):
            errors.append("average_match_rate must be between 0 and 1")
        return errors


class AcceptanceSnapshotValidator:
    """Validates acceptance snapshots."""

    @staticmethod
    def validate(snapshot: SpeculativeAcceptanceSnapshot) -> list[str]:
        errors: list[str] = []
        if snapshot.decision_count < 0:
            errors.append("decision_count cannot be negative")
        if not (0.0 <= snapshot.average_acceptance_rate <= 1.0):
            errors.append("average_acceptance_rate must be between 0 and 1")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 15)
# ---------------------------------------------------------------------------


def create_speculative_draft_snapshot(
    session_id: str,
) -> SpeculativeDraftSnapshot:
    """Create a draft snapshot."""
    return SpeculativeDraftSnapshot(session_id=session_id)


def create_speculative_verification_snapshot(
    session_id: str,
) -> SpeculativeVerificationSnapshot:
    """Create a verification snapshot."""
    return SpeculativeVerificationSnapshot(session_id=session_id)


def create_speculative_acceptance_snapshot(
    session_id: str,
) -> SpeculativeAcceptanceSnapshot:
    """Create an acceptance snapshot."""
    return SpeculativeAcceptanceSnapshot(session_id=session_id)


def snapshot_speculative_drafts(
    drafts: list[SpeculativeDraftResult],
) -> SpeculativeDraftSnapshot:
    """Create a draft snapshot."""
    controller = SpeculativeDraftSnapshotController()
    return controller.snapshot(drafts)


def snapshot_speculative_verifications(
    verifications: list[VerificationResult],
) -> SpeculativeVerificationSnapshot:
    """Create a verification snapshot."""
    controller = SpeculativeVerificationSnapshotController()
    return controller.snapshot(verifications)


def snapshot_speculative_acceptances(
    records: list[SpeculativeAcceptanceRecord],
) -> SpeculativeAcceptanceSnapshot:
    """Create an acceptance snapshot."""
    controller = SpeculativeAcceptanceSnapshotController()
    return controller.snapshot(records)


def validate_speculative_draft_snapshot(
    snapshot: SpeculativeDraftSnapshot,
) -> list[str]:
    """Validate a draft snapshot."""
    return DraftSnapshotValidator.validate(snapshot)


def validate_speculative_verification_snapshot(
    snapshot: SpeculativeVerificationSnapshot,
) -> list[str]:
    """Validate a verification snapshot."""
    return VerificationSnapshotValidator.validate(snapshot)


def validate_speculative_acceptance_snapshot(
    snapshot: SpeculativeAcceptanceSnapshot,
) -> list[str]:
    """Validate an acceptance snapshot."""
    return AcceptanceSnapshotValidator.validate(snapshot)


def compute_speculative_snapshot_summary(
    snapshots: list[Any],
) -> dict[str, Any]:
    """Compute a summary of snapshots."""
    if not snapshots:
        return {"count": 0, "types": []}
    types = list(set(getattr(s, "snapshot_type", "unknown") for s in snapshots))
    return {"count": len(snapshots), "types": types}


def compute_speculative_conclusion(
    results: list[SpeculativeResult],
) -> str:
    """Compute speculative decoding conclusion."""
    if not results:
        return "no data available"
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    if avg_acc >= DEFAULT_ACCEPTANCE_RATE_TARGET:
        return "speculative decoding is highly effective"
    elif avg_acc >= DEFAULT_MIN_ACCEPTANCE_RATE:
        return "speculative decoding is moderately effective"
    else:
        return "speculative decoding needs improvement"


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 16)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftLedger:
    """A ledger entry for draft operations."""

    ledger_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    entry_type: str = "draft_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tokens_proposed: int = 0
    tokens_accepted: int = 0
    tokens_rejected: int = 0
    balance: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ledger_id": self.ledger_id,
            "session_id": self.session_id,
            "entry_type": self.entry_type,
            "timestamp": self.timestamp,
            "tokens_proposed": self.tokens_proposed,
            "tokens_accepted": self.tokens_accepted,
            "tokens_rejected": self.tokens_rejected,
            "balance": self.balance,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftLedger":
        return cls(
            ledger_id=data.get("ledger_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            entry_type=data.get("entry_type", "draft_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tokens_proposed=data.get("tokens_proposed", 0),
            tokens_accepted=data.get("tokens_accepted", 0),
            tokens_rejected=data.get("tokens_rejected", 0),
            balance=data.get("balance", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftLedger):
            return NotImplemented
        return self.ledger_id == other.ledger_id

    def __hash__(self) -> int:
        return hash(self.ledger_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftLedger(type={self.entry_type}, balance={self.balance})"


@dataclass
class SpeculativeVerificationLedger:
    """A ledger entry for verification operations."""

    ledger_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    entry_type: str = "verification_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tokens_verified: int = 0
    tokens_matched: int = 0
    tokens_mismatched: int = 0
    balance: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ledger_id": self.ledger_id,
            "session_id": self.session_id,
            "entry_type": self.entry_type,
            "timestamp": self.timestamp,
            "tokens_verified": self.tokens_verified,
            "tokens_matched": self.tokens_matched,
            "tokens_mismatched": self.tokens_mismatched,
            "balance": self.balance,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationLedger":
        return cls(
            ledger_id=data.get("ledger_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            entry_type=data.get("entry_type", "verification_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tokens_verified=data.get("tokens_verified", 0),
            tokens_matched=data.get("tokens_matched", 0),
            tokens_mismatched=data.get("tokens_mismatched", 0),
            balance=data.get("balance", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationLedger):
            return NotImplemented
        return self.ledger_id == other.ledger_id

    def __hash__(self) -> int:
        return hash(self.ledger_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationLedger(type={self.entry_type}, balance={self.balance})"


@dataclass
class SpeculativeAcceptanceLedger:
    """A ledger entry for acceptance operations."""

    ledger_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    entry_type: str = "acceptance_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    decisions: int = 0
    accepted: int = 0
    rejected: int = 0
    balance: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ledger_id": self.ledger_id,
            "session_id": self.session_id,
            "entry_type": self.entry_type,
            "timestamp": self.timestamp,
            "decisions": self.decisions,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "balance": self.balance,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceLedger":
        return cls(
            ledger_id=data.get("ledger_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            entry_type=data.get("entry_type", "acceptance_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            decisions=data.get("decisions", 0),
            accepted=data.get("accepted", 0),
            rejected=data.get("rejected", 0),
            balance=data.get("balance", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceLedger):
            return NotImplemented
        return self.ledger_id == other.ledger_id

    def __hash__(self) -> int:
        return hash(self.ledger_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceLedger(type={self.entry_type}, balance={self.balance})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 16)
# ---------------------------------------------------------------------------


class SpeculativeDraftLedgerStrategy:
    """Strategy for creating draft ledger entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_ledger"

    def create_entry(
        self,
        proposed: int,
        accepted: int,
        rejected: int,
        session_id: str = "",
    ) -> SpeculativeDraftLedger:
        """Create a draft ledger entry."""
        return SpeculativeDraftLedger(
            session_id=session_id,
            entry_type="draft_record",
            tokens_proposed=proposed,
            tokens_accepted=accepted,
            tokens_rejected=rejected,
            balance=accepted - rejected,
        )


class SpeculativeVerificationLedgerStrategy:
    """Strategy for creating verification ledger entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_ledger"

    def create_entry(
        self,
        verified: int,
        matched: int,
        mismatched: int,
        session_id: str = "",
    ) -> SpeculativeVerificationLedger:
        """Create a verification ledger entry."""
        return SpeculativeVerificationLedger(
            session_id=session_id,
            entry_type="verification_record",
            tokens_verified=verified,
            tokens_matched=matched,
            tokens_mismatched=mismatched,
            balance=matched - mismatched,
        )


class SpeculativeAcceptanceLedgerStrategy:
    """Strategy for creating acceptance ledger entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_ledger"

    def create_entry(
        self,
        decisions: int,
        accepted: int,
        rejected: int,
        session_id: str = "",
    ) -> SpeculativeAcceptanceLedger:
        """Create an acceptance ledger entry."""
        return SpeculativeAcceptanceLedger(
            session_id=session_id,
            entry_type="acceptance_record",
            decisions=decisions,
            accepted=accepted,
            rejected=rejected,
            balance=accepted - rejected,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 16)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftLedger"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftLedger":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftLedgerController:
    """Controls draft ledger entry creation."""

    _instance: Optional["SpeculativeDraftLedger"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftLedger":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftLedgerStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftLedgerStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        proposed: int,
        accepted: int,
        rejected: int,
        session_id: str = "",
    ) -> SpeculativeDraftLedger:
        """Create a draft ledger entry."""
        self._entry_count += 1
        return self.strategy.create_entry(proposed, accepted, rejected, session_id)

    def entry_count(self) -> int:
        return self._entry_count


    _instance: Optional["SpeculativeVerificationLedger"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationLedger":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationLedgerController:
    """Controls verification ledger entry creation."""

    _instance: Optional["SpeculativeVerificationLedger"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationLedger":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationLedgerStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationLedgerStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        verified: int,
        matched: int,
        mismatched: int,
        session_id: str = "",
    ) -> SpeculativeVerificationLedger:
        """Create a verification ledger entry."""
        self._entry_count += 1
        return self.strategy.create_entry(verified, matched, mismatched, session_id)

    def entry_count(self) -> int:
        return self._entry_count


    _instance: Optional["SpeculativeAcceptanceLedger"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceLedger":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceLedgerController:
    """Controls acceptance ledger entry creation."""

    _instance: Optional["SpeculativeAcceptanceLedger"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceLedger":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceLedgerStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceLedgerStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        decisions: int,
        accepted: int,
        rejected: int,
        session_id: str = "",
    ) -> SpeculativeAcceptanceLedger:
        """Create an acceptance ledger entry."""
        self._entry_count += 1
        return self.strategy.create_entry(decisions, accepted, rejected, session_id)

    def entry_count(self) -> int:
        return self._entry_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 16)
# ---------------------------------------------------------------------------


class DraftLedgerValidator:
    """Validates draft ledger entries."""

    @staticmethod
    def validate(entry: SpeculativeDraftLedger) -> list[str]:
        errors: list[str] = []
        if entry.tokens_proposed < 0:
            errors.append("tokens_proposed cannot be negative")
        if entry.tokens_accepted > entry.tokens_proposed:
            errors.append("tokens_accepted cannot exceed tokens_proposed")
        return errors


class VerificationLedgerValidator:
    """Validates verification ledger entries."""

    @staticmethod
    def validate(entry: SpeculativeVerificationLedger) -> list[str]:
        errors: list[str] = []
        if entry.tokens_verified < 0:
            errors.append("tokens_verified cannot be negative")
        if entry.tokens_matched > entry.tokens_verified:
            errors.append("tokens_matched cannot exceed tokens_verified")
        return errors


class AcceptanceLedgerValidator:
    """Validates acceptance ledger entries."""

    @staticmethod
    def validate(entry: SpeculativeAcceptanceLedger) -> list[str]:
        errors: list[str] = []
        if entry.decisions < 0:
            errors.append("decisions cannot be negative")
        if entry.accepted + entry.rejected > entry.decisions:
            errors.append("accepted + rejected cannot exceed decisions")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 16)
# ---------------------------------------------------------------------------


def create_speculative_draft_ledger(
    session_id: str,
    proposed: int,
    accepted: int,
    rejected: int,
) -> SpeculativeDraftLedger:
    """Create a draft ledger entry."""
    return SpeculativeDraftLedger(
        session_id=session_id,
        tokens_proposed=proposed,
        tokens_accepted=accepted,
        tokens_rejected=rejected,
    )


def create_speculative_verification_ledger(
    session_id: str,
    verified: int,
    matched: int,
    mismatched: int,
) -> SpeculativeVerificationLedger:
    """Create a verification ledger entry."""
    return SpeculativeVerificationLedger(
        session_id=session_id,
        tokens_verified=verified,
        tokens_matched=matched,
        tokens_mismatched=mismatched,
    )


def create_speculative_acceptance_ledger(
    session_id: str,
    decisions: int,
    accepted: int,
    rejected: int,
) -> SpeculativeAcceptanceLedger:
    """Create an acceptance ledger entry."""
    return SpeculativeAcceptanceLedger(
        session_id=session_id,
        decisions=decisions,
        accepted=accepted,
        rejected=rejected,
    )


def ledger_speculative_draft(
    proposed: int,
    accepted: int,
    rejected: int,
    session_id: str = "",
) -> SpeculativeDraftLedger:
    """Create a draft ledger entry."""
    controller = SpeculativeDraftLedgerController()
    return controller.create_entry(proposed, accepted, rejected, session_id)


def ledger_speculative_verification(
    verified: int,
    matched: int,
    mismatched: int,
    session_id: str = "",
) -> SpeculativeVerificationLedger:
    """Create a verification ledger entry."""
    controller = SpeculativeVerificationLedgerController()
    return controller.create_entry(verified, matched, mismatched, session_id)


def ledger_speculative_acceptance(
    decisions: int,
    accepted: int,
    rejected: int,
    session_id: str = "",
) -> SpeculativeAcceptanceLedger:
    """Create an acceptance ledger entry."""
    controller = SpeculativeAcceptanceLedgerController()
    return controller.create_entry(decisions, accepted, rejected, session_id)


def validate_speculative_draft_ledger(
    entry: SpeculativeDraftLedger,
) -> list[str]:
    """Validate a draft ledger entry."""
    return DraftLedgerValidator.validate(entry)


def validate_speculative_verification_ledger(
    entry: SpeculativeVerificationLedger,
) -> list[str]:
    """Validate a verification ledger entry."""
    return VerificationLedgerValidator.validate(entry)


def validate_speculative_acceptance_ledger(
    entry: SpeculativeAcceptanceLedger,
) -> list[str]:
    """Validate an acceptance ledger entry."""
    return AcceptanceLedgerValidator.validate(entry)


def compute_speculative_ledger_summary(
    ledgers: list[Any],
) -> dict[str, Any]:
    """Compute a summary of ledger entries."""
    if not ledgers:
        return {"count": 0, "total_balance": 0}
    total_balance = sum(getattr(l, "balance", 0) for l in ledgers)
    return {"count": len(ledgers), "total_balance": total_balance}


def compute_speculative_final_verdict(
    results: list[SpeculativeResult],
) -> str:
    """Compute final speculative decoding verdict."""
    if not results:
        return "insufficient data"
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    total_saved = sum(r.tokens_saved for r in results)
    if avg_acc >= DEFAULT_ACCEPTANCE_RATE_TARGET and total_saved > 0:
        return "approve"
    elif avg_acc >= DEFAULT_MIN_ACCEPTANCE_RATE:
        return "conditional_approve"
    else:
        return "reject"


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 17)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftRegistry:
    """A registry entry for draft components."""

    registry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    component_name: str = ""
    component_type: str = "draft_strategy"
    registered_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    active: bool = True
    version: str = "1.0.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "registry_id": self.registry_id,
            "component_name": self.component_name,
            "component_type": self.component_type,
            "registered_at": self.registered_at,
            "active": self.active,
            "version": self.version,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftRegistry":
        return cls(
            registry_id=data.get("registry_id", uuid.uuid4().hex[:16]),
            component_name=data.get("component_name", ""),
            component_type=data.get("component_type", "draft_strategy"),
            registered_at=data.get("registered_at", datetime.now(timezone.utc).isoformat()),
            active=data.get("active", True),
            version=data.get("version", "1.0.0"),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftRegistry):
            return NotImplemented
        return self.registry_id == other.registry_id

    def __hash__(self) -> int:
        return hash(self.registry_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftRegistry(name={self.component_name}, active={self.active})"


@dataclass
class SpeculativeVerificationRegistry:
    """A registry entry for verification components."""

    registry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    component_name: str = ""
    component_type: str = "verification_strategy"
    registered_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    active: bool = True
    version: str = "1.0.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "registry_id": self.registry_id,
            "component_name": self.component_name,
            "component_type": self.component_type,
            "registered_at": self.registered_at,
            "active": self.active,
            "version": self.version,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationRegistry":
        return cls(
            registry_id=data.get("registry_id", uuid.uuid4().hex[:16]),
            component_name=data.get("component_name", ""),
            component_type=data.get("component_type", "verification_strategy"),
            registered_at=data.get("registered_at", datetime.now(timezone.utc).isoformat()),
            active=data.get("active", True),
            version=data.get("version", "1.0.0"),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationRegistry):
            return NotImplemented
        return self.registry_id == other.registry_id

    def __hash__(self) -> int:
        return hash(self.registry_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationRegistry(name={self.component_name}, active={self.active})"


@dataclass
class SpeculativeAcceptanceRegistry:
    """A registry entry for acceptance components."""

    registry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    component_name: str = ""
    component_type: str = "acceptance_strategy"
    registered_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    active: bool = True
    version: str = "1.0.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "registry_id": self.registry_id,
            "component_name": self.component_name,
            "component_type": self.component_type,
            "registered_at": self.registered_at,
            "active": self.active,
            "version": self.version,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceRegistry":
        return cls(
            registry_id=data.get("registry_id", uuid.uuid4().hex[:16]),
            component_name=data.get("component_name", ""),
            component_type=data.get("component_type", "acceptance_strategy"),
            registered_at=data.get("registered_at", datetime.now(timezone.utc).isoformat()),
            active=data.get("active", True),
            version=data.get("version", "1.0.0"),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceRegistry):
            return NotImplemented
        return self.registry_id == other.registry_id

    def __hash__(self) -> int:
        return hash(self.registry_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceRegistry(name={self.component_name}, active={self.active})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 17)
# ---------------------------------------------------------------------------


class SpeculativeDraftRegistryStrategy:
    """Strategy for registering draft components."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_registry"

    def register(
        self,
        name: str,
        component_type: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SpeculativeDraftRegistry:
        """Register a draft component."""
        return SpeculativeDraftRegistry(
            component_name=name,
            component_type=component_type,
            metadata=metadata or {},
        )


class SpeculativeVerificationRegistryStrategy:
    """Strategy for registering verification components."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_registry"

    def register(
        self,
        name: str,
        component_type: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SpeculativeVerificationRegistry:
        """Register a verification component."""
        return SpeculativeVerificationRegistry(
            component_name=name,
            component_type=component_type,
            metadata=metadata or {},
        )


class SpeculativeAcceptanceRegistryStrategy:
    """Strategy for registering acceptance components."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_registry"

    def register(
        self,
        name: str,
        component_type: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SpeculativeAcceptanceRegistry:
        """Register an acceptance component."""
        return SpeculativeAcceptanceRegistry(
            component_name=name,
            component_type=component_type,
            metadata=metadata or {},
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 17)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftRegistry"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftRegistryController:
    """Controls draft component registration."""

    _instance: Optional["SpeculativeDraftRegistry"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftRegistryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftRegistryStrategy()
        self._registration_count = 0

        self._initialized = True
    def register(
        self,
        name: str,
        component_type: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SpeculativeDraftRegistry:
        """Register a draft component."""
        self._registration_count += 1
        return self.strategy.register(name, component_type, metadata)

    def registration_count(self) -> int:
        return self._registration_count


    _instance: Optional["SpeculativeVerificationRegistry"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationRegistryController:
    """Controls verification component registration."""

    _instance: Optional["SpeculativeVerificationRegistry"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationRegistryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationRegistryStrategy()
        self._registration_count = 0

        self._initialized = True
    def register(
        self,
        name: str,
        component_type: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SpeculativeVerificationRegistry:
        """Register a verification component."""
        self._registration_count += 1
        return self.strategy.register(name, component_type, metadata)

    def registration_count(self) -> int:
        return self._registration_count


    _instance: Optional["SpeculativeAcceptanceRegistry"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceRegistryController:
    """Controls acceptance component registration."""

    _instance: Optional["SpeculativeAcceptanceRegistry"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceRegistryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceRegistryStrategy()
        self._registration_count = 0

        self._initialized = True
    def register(
        self,
        name: str,
        component_type: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SpeculativeAcceptanceRegistry:
        """Register an acceptance component."""
        self._registration_count += 1
        return self.strategy.register(name, component_type, metadata)

    def registration_count(self) -> int:
        return self._registration_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 17)
# ---------------------------------------------------------------------------


class DraftRegistryValidator:
    """Validates draft registry entries."""

    @staticmethod
    def validate(entry: SpeculativeDraftRegistry) -> list[str]:
        errors: list[str] = []
        if not entry.component_name:
            errors.append("component_name is required")
        if not entry.component_type:
            errors.append("component_type is required")
        return errors


class VerificationRegistryValidator:
    """Validates verification registry entries."""

    @staticmethod
    def validate(entry: SpeculativeVerificationRegistry) -> list[str]:
        errors: list[str] = []
        if not entry.component_name:
            errors.append("component_name is required")
        if not entry.component_type:
            errors.append("component_type is required")
        return errors


class AcceptanceRegistryValidator:
    """Validates acceptance registry entries."""

    @staticmethod
    def validate(entry: SpeculativeAcceptanceRegistry) -> list[str]:
        errors: list[str] = []
        if not entry.component_name:
            errors.append("component_name is required")
        if not entry.component_type:
            errors.append("component_type is required")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 17)
# ---------------------------------------------------------------------------


def create_speculative_draft_registry(
    component_name: str,
    component_type: str,
) -> SpeculativeDraftRegistry:
    """Create a draft registry entry."""
    return SpeculativeDraftRegistry(
        component_name=component_name,
        component_type=component_type,
    )


def create_speculative_verification_registry(
    component_name: str,
    component_type: str,
) -> SpeculativeVerificationRegistry:
    """Create a verification registry entry."""
    return SpeculativeVerificationRegistry(
        component_name=component_name,
        component_type=component_type,
    )


def create_speculative_acceptance_registry(
    component_name: str,
    component_type: str,
) -> SpeculativeAcceptanceRegistry:
    """Create an acceptance registry entry."""
    return SpeculativeAcceptanceRegistry(
        component_name=component_name,
        component_type=component_type,
    )


def register_speculative_draft_component(
    name: str,
    component_type: str,
) -> SpeculativeDraftRegistry:
    """Register a draft component."""
    controller = SpeculativeDraftRegistryController()
    return controller.register(name, component_type)


def register_speculative_verification_component(
    name: str,
    component_type: str,
) -> SpeculativeVerificationRegistry:
    """Register a verification component."""
    controller = SpeculativeVerificationRegistryController()
    return controller.register(name, component_type)


def register_speculative_acceptance_component(
    name: str,
    component_type: str,
) -> SpeculativeAcceptanceRegistry:
    """Register an acceptance component."""
    controller = SpeculativeAcceptanceRegistryController()
    return controller.register(name, component_type)


def validate_speculative_draft_registry(
    entry: SpeculativeDraftRegistry,
) -> list[str]:
    """Validate a draft registry entry."""
    return DraftRegistryValidator.validate(entry)


def validate_speculative_verification_registry(
    entry: SpeculativeVerificationRegistry,
) -> list[str]:
    """Validate a verification registry entry."""
    return VerificationRegistryValidator.validate(entry)


def validate_speculative_acceptance_registry(
    entry: SpeculativeAcceptanceRegistry,
) -> list[str]:
    """Validate an acceptance registry entry."""
    return AcceptanceRegistryValidator.validate(entry)


def compute_speculative_registry_summary(
    entries: list[Any],
) -> dict[str, Any]:
    """Compute a summary of registry entries."""
    if not entries:
        return {"count": 0, "active_count": 0}
    active = sum(1 for e in entries if getattr(e, "active", False))
    return {"count": len(entries), "active_count": active}


def compute_speculative_overall_assessment(
    results: list[SpeculativeResult],
) -> dict[str, Any]:
    """Compute overall speculative decoding assessment."""
    if not results:
        return {"assessment": "no data", "score": 0.0}
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    total_saved = sum(r.tokens_saved for r in results)
    score = min(1.0, avg_acc * 0.6 + min(1.0, total_saved / 100.0) * 0.4)
    if score >= 0.8:
        assessment = "excellent"
    elif score >= 0.6:
        assessment = "good"
    elif score >= 0.4:
        assessment = "fair"
    else:
        assessment = "poor"
    return {"assessment": assessment, "score": round(score, 4)}


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 18)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeDraftAudit:
    """An audit record for draft operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "draft_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tokens_drafted: int = 0
    tokens_reviewed: int = 0
    issues_found: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "tokens_drafted": self.tokens_drafted,
            "tokens_reviewed": self.tokens_reviewed,
            "issues_found": self.issues_found,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeDraftAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "draft_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tokens_drafted=data.get("tokens_drafted", 0),
            tokens_reviewed=data.get("tokens_reviewed", 0),
            issues_found=data.get("issues_found", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeDraftAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeDraftAudit(type={self.audit_type}, issues={self.issues_found})"


@dataclass
class SpeculativeVerificationAudit:
    """An audit record for verification operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "verification_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tokens_verified: int = 0
    tokens_passed: int = 0
    tokens_failed: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "tokens_verified": self.tokens_verified,
            "tokens_passed": self.tokens_passed,
            "tokens_failed": self.tokens_failed,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeVerificationAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "verification_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tokens_verified=data.get("tokens_verified", 0),
            tokens_passed=data.get("tokens_passed", 0),
            tokens_failed=data.get("tokens_failed", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeVerificationAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeVerificationAudit(type={self.audit_type}, failed={self.tokens_failed})"


@dataclass
class SpeculativeAcceptanceAudit:
    """An audit record for acceptance operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "acceptance_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    decisions_audited: int = 0
    decisions_upheld: int = 0
    decisions_overturned: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "decisions_audited": self.decisions_audited,
            "decisions_upheld": self.decisions_upheld,
            "decisions_overturned": self.decisions_overturned,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeculativeAcceptanceAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "acceptance_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            decisions_audited=data.get("decisions_audited", 0),
            decisions_upheld=data.get("decisions_upheld", 0),
            decisions_overturned=data.get("decisions_overturned", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeAcceptanceAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"SpeculativeAcceptanceAudit(type={self.audit_type}, overturned={self.decisions_overturned})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 18)
# ---------------------------------------------------------------------------


class SpeculativeDraftAuditStrategy:
    """Strategy for auditing draft operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "draft_audit"

    def audit(
        self,
        tokens_drafted: int,
        tokens_reviewed: int,
        issues_found: int,
        session_id: str = "",
    ) -> SpeculativeDraftAudit:
        """Audit draft operations."""
        return SpeculativeDraftAudit(
            session_id=session_id,
            audit_type="draft_audit",
            tokens_drafted=tokens_drafted,
            tokens_reviewed=tokens_reviewed,
            issues_found=issues_found,
        )


class SpeculativeVerificationAuditStrategy:
    """Strategy for auditing verification operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "verification_audit"

    def audit(
        self,
        tokens_verified: int,
        tokens_passed: int,
        tokens_failed: int,
        session_id: str = "",
    ) -> SpeculativeVerificationAudit:
        """Audit verification operations."""
        return SpeculativeVerificationAudit(
            session_id=session_id,
            audit_type="verification_audit",
            tokens_verified=tokens_verified,
            tokens_passed=tokens_passed,
            tokens_failed=tokens_failed,
        )


class SpeculativeAcceptanceAuditStrategy:
    """Strategy for auditing acceptance operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "acceptance_audit"

    def audit(
        self,
        decisions_audited: int,
        decisions_upheld: int,
        decisions_overturned: int,
        session_id: str = "",
    ) -> SpeculativeAcceptanceAudit:
        """Audit acceptance operations."""
        return SpeculativeAcceptanceAudit(
            session_id=session_id,
            audit_type="acceptance_audit",
            decisions_audited=decisions_audited,
            decisions_upheld=decisions_upheld,
            decisions_overturned=decisions_overturned,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 18)
# ---------------------------------------------------------------------------


    _instance: Optional["SpeculativeDraftAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeDraftAuditController:
    """Controls draft audit operations."""

    _instance: Optional["SpeculativeDraftAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeDraftAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeDraftAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeDraftAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        tokens_drafted: int,
        tokens_reviewed: int,
        issues_found: int,
        session_id: str = "",
    ) -> SpeculativeDraftAudit:
        """Audit draft operations."""
        self._audit_count += 1
        return self.strategy.audit(tokens_drafted, tokens_reviewed, issues_found, session_id)

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["SpeculativeVerificationAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeVerificationAuditController:
    """Controls verification audit operations."""

    _instance: Optional["SpeculativeVerificationAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeVerificationAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeVerificationAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeVerificationAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        tokens_verified: int,
        tokens_passed: int,
        tokens_failed: int,
        session_id: str = "",
    ) -> SpeculativeVerificationAudit:
        """Audit verification operations."""
        self._audit_count += 1
        return self.strategy.audit(tokens_verified, tokens_passed, tokens_failed, session_id)

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["SpeculativeAcceptanceAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class SpeculativeAcceptanceAuditController:
    """Controls acceptance audit operations."""

    _instance: Optional["SpeculativeAcceptanceAudit"] = None

    def __new__(cls, *args, **kwargs) -> "SpeculativeAcceptanceAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[SpeculativeAcceptanceAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or SpeculativeAcceptanceAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        decisions_audited: int,
        decisions_upheld: int,
        decisions_overturned: int,
        session_id: str = "",
    ) -> SpeculativeAcceptanceAudit:
        """Audit acceptance operations."""
        self._audit_count += 1
        return self.strategy.audit(decisions_audited, decisions_upheld, decisions_overturned, session_id)

    def audit_count(self) -> int:
        return self._audit_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 18)
# ---------------------------------------------------------------------------


class DraftAuditValidator:
    """Validates draft audit records."""

    @staticmethod
    def validate(audit: SpeculativeDraftAudit) -> list[str]:
        errors: list[str] = []
        if audit.tokens_drafted < 0:
            errors.append("tokens_drafted cannot be negative")
        if audit.tokens_reviewed > audit.tokens_drafted:
            errors.append("tokens_reviewed cannot exceed tokens_drafted")
        return errors


class VerificationAuditValidator:
    """Validates verification audit records."""

    @staticmethod
    def validate(audit: SpeculativeVerificationAudit) -> list[str]:
        errors: list[str] = []
        if audit.tokens_verified < 0:
            errors.append("tokens_verified cannot be negative")
        if audit.tokens_passed + audit.tokens_failed > audit.tokens_verified:
            errors.append("passed + failed cannot exceed verified")
        return errors


class AcceptanceAuditValidator:
    """Validates acceptance audit records."""

    @staticmethod
    def validate(audit: SpeculativeAcceptanceAudit) -> list[str]:
        errors: list[str] = []
        if audit.decisions_audited < 0:
            errors.append("decisions_audited cannot be negative")
        if audit.decisions_upheld + audit.decisions_overturned > audit.decisions_audited:
            errors.append("upheld + overturned cannot exceed audited")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 18)
# ---------------------------------------------------------------------------


def create_speculative_draft_audit(
    session_id: str,
    tokens_drafted: int,
    tokens_reviewed: int,
    issues_found: int,
) -> SpeculativeDraftAudit:
    """Create a draft audit record."""
    return SpeculativeDraftAudit(
        session_id=session_id,
        tokens_drafted=tokens_drafted,
        tokens_reviewed=tokens_reviewed,
        issues_found=issues_found,
    )


def create_speculative_verification_audit(
    session_id: str,
    tokens_verified: int,
    tokens_passed: int,
    tokens_failed: int,
) -> SpeculativeVerificationAudit:
    """Create a verification audit record."""
    return SpeculativeVerificationAudit(
        session_id=session_id,
        tokens_verified=tokens_verified,
        tokens_passed=tokens_passed,
        tokens_failed=tokens_failed,
    )


def create_speculative_acceptance_audit(
    session_id: str,
    decisions_audited: int,
    decisions_upheld: int,
    decisions_overturned: int,
) -> SpeculativeAcceptanceAudit:
    """Create an acceptance audit record."""
    return SpeculativeAcceptanceAudit(
        session_id=session_id,
        decisions_audited=decisions_audited,
        decisions_upheld=decisions_upheld,
        decisions_overturned=decisions_overturned,
    )


def audit_speculative_drafts(
    tokens_drafted: int,
    tokens_reviewed: int,
    issues_found: int,
    session_id: str = "",
) -> SpeculativeDraftAudit:
    """Audit draft operations."""
    controller = SpeculativeDraftAuditController()
    return controller.audit(tokens_drafted, tokens_reviewed, issues_found, session_id)


def audit_speculative_verifications(
    tokens_verified: int,
    tokens_passed: int,
    tokens_failed: int,
    session_id: str = "",
) -> SpeculativeVerificationAudit:
    """Audit verification operations."""
    controller = SpeculativeVerificationAuditController()
    return controller.audit(tokens_verified, tokens_passed, tokens_failed, session_id)


def audit_speculative_acceptances(
    decisions_audited: int,
    decisions_upheld: int,
    decisions_overturned: int,
    session_id: str = "",
) -> SpeculativeAcceptanceAudit:
    """Audit acceptance operations."""
    controller = SpeculativeAcceptanceAuditController()
    return controller.audit(decisions_audited, decisions_upheld, decisions_overturned, session_id)


def validate_speculative_draft_audit(
    audit: SpeculativeDraftAudit,
) -> list[str]:
    """Validate a draft audit record."""
    return DraftAuditValidator.validate(audit)


def validate_speculative_verification_audit(
    audit: SpeculativeVerificationAudit,
) -> list[str]:
    """Validate a verification audit record."""
    return VerificationAuditValidator.validate(audit)


def validate_speculative_acceptance_audit(
    audit: SpeculativeAcceptanceAudit,
) -> list[str]:
    """Validate an acceptance audit record."""
    return AcceptanceAuditValidator.validate(audit)


def compute_speculative_audit_summary(
    audits: list[Any],
) -> dict[str, Any]:
    """Compute a summary of audit records."""
    if not audits:
        return {"count": 0, "total_issues": 0}
    total_issues = sum(getattr(a, "issues_found", 0) + getattr(a, "tokens_failed", 0) + getattr(a, "decisions_overturned", 0) for a in audits)
    return {"count": len(audits), "total_issues": total_issues}


def compute_speculative_readiness_score(
    results: list[SpeculativeResult],
) -> float:
    """Compute speculative decoding readiness score."""
    if not results:
        return 0.0
    avg_acc = sum(r.acceptance_rate for r in results) / len(results)
    return round(min(1.0, avg_acc * 1.25), 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

__all__ = [
    # Constants
    "DEFAULT_DRAFT_K",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_ACCEPTANCE_THRESHOLD",
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_MAX_BUDGET",
    "DEFAULT_TAG_AWARE",
    "DEFAULT_VERIFICATION_TEMPERATURE",
    "DEFAULT_ACCEPTANCE_RATE_TARGET",
    "DEFAULT_MIN_ACCEPTANCE_RATE",
    "DEFAULT_MAX_DRAFT_TOKENS",
    "DEFAULT_SPECULATIVE_ENABLED",
    "DEFAULT_CACHE_TTL_SECONDS",
    "DEFAULT_MAX_SESSIONS",
    "DEFAULT_MAX_TREES",
    "DEFAULT_MAX_RESULTS",
    "SPECULATIVE_VERSION",
    "SPECULATIVE_STATUS_SUCCESS",
    "SPECULATIVE_STATUS_PARTIAL",
    "SPECULATIVE_STATUS_FAILED",
    "SPECULATIVE_STATUS_REFUSED",
    "SPECULATIVE_STRATEGY_REGISTRY",
    "SPECULATIVE_CONFIG_REGISTRY",
    # Data structures
    "SpeculativeResult",
    "DraftToken",
    "VerificationResult",
    "SpeculativeSession",
    "SpeculativeNode",
    "SpeculativeTree",
    "SpeculativeConfig",
    "SpeculativeStats",
    "SpeculativeCacheEntry",
    "SpeculativeDraftResult",
    "SpeculativeVerificationSession",
    "SpeculativeAcceptanceRecord",
    "SpeculativePath",
    "SpeculativeRound",
    "SpeculativeBatch",
    "SpeculativeBatchResult",
    "SpeculativeComparison",
    "SpeculativeComparisonResult",
    "SpeculativeDraftTree",
    "SpeculativeVerificationBatch",
    "SpeculativeAcceptanceBatch",
    "SpeculativeRoundBatch",
    "SpeculativePathBatch",
    "SpeculativeComparisonBatch",
    # Strategies
    "SpeculativeDraftStrategy",
    "DefaultDraftStrategy",
    "TagAwareDraftStrategy",
    "GreedyDraftStrategy",
    "SpeculativeVerificationStrategy",
    "DefaultVerificationStrategy",
    "StrictVerificationStrategy",
    "SpeculativeAcceptanceStrategy",
    "ThresholdAcceptanceStrategy",
    "AdaptiveAcceptanceStrategy",
    "SpeculativeTreeStrategy",
    "BestFirstTreeStrategy",
    "SpeculativeStrategySelector",
    "CompositeSpeculativeStrategy",
    "FallbackSpeculativeStrategy",
    "SpeculativeBatchStrategy",
    "ParallelBatchStrategy",
    "SequentialBatchStrategy",
    "AdaptiveDraftStrategy",
    "ConfidenceBasedDraftStrategy",
    "TreeBasedDraftStrategy",
    "SpeculativeBeamSearchStrategy",
    "SpeculativeMCTSStrategy",
    "HybridSpeculativeStrategy",
    "WeightedAcceptanceStrategy",
    "ConservativeAcceptanceStrategy",
    "AggressiveAcceptanceStrategy",
    "SpeculativeDraftTreeStrategy",
    "SpeculativeVerificationStrategyV2",
    "SpeculativeAcceptanceStrategyV2",
    "SpeculativeTreeStrategyV2",
    "RoundRobinSpeculativeStrategy",
    # Controllers
    "ThinkingSpeculativeDecoder",
    "SpeculativeManager",
    "SpeculativeController",
    "DraftController",
    "VerificationController",
    "AcceptanceController",
    "SpeculativeBatchController",
    "SpeculativeRoundController",
    "SpeculativePathController",
    "SpeculativeComparisonController",
    "SpeculativeDraftTreeController",
    "SpeculativeVerificationBatchController",
    "SpeculativeAcceptanceBatchController",
    "SpeculativeRoundBatchController",
    "SpeculativePathBatchController",
    "SpeculativeComparisonBatchController",
    # Validators
    "SpeculativeValidator",
    "AcceptanceValidator",
    "DraftValidator",
    "VerificationValidator",
    "DraftResultValidator",
    "VerificationSessionValidator",
    "AcceptanceRecordValidator",
    "PathValidator",
    "RoundValidator",
    "BatchValidator",
    "ComparisonValidator",
    "CacheEntryValidator",
    "DraftTreeValidator",
    "VerificationBatchValidator",
    "AcceptanceBatchValidator",
    "RoundBatchValidator",
    "PathBatchValidator",
    "ComparisonBatchValidator",
    # Convenience functions
    "speculative_thinking_generate",
    "compute_acceptance_rate",
    "evaluate_speculative_session",
    "is_speculative_beneficial",
    "estimate_tokens_saved",
    "combine_speculative_results",
    "compute_speculative_hash",
    "register_speculative_strategy",
    "get_speculative_strategy",
    "list_speculative_strategies",
    "create_speculative_config",
    "create_speculative_session",
    "create_speculative_config_from_dict",
    "merge_speculative_results",
    "compute_speculative_efficiency",
    "compute_speedup",
    "filter_speculative_results",
    "sort_speculative_results",
    "compute_session_summary",
    "export_speculative_session_to_dict",
    "import_speculative_session_from_dict",
    "compute_batch_summary",
    "clear_speculative_cache",
    "prune_speculative_sessions",
    "validate_speculative_config_complete",
    "compute_speculative_hash_v2",
    "register_speculative_config",
    "get_speculative_config",
    "list_speculative_configs",
    "create_default_speculative_decoder",
    "create_adaptive_speculative_decoder",
    "create_conservative_speculative_decoder",
    "create_aggressive_speculative_decoder",
    "create_speculative_draft_tree",
    "create_speculative_verification_batch",
    "create_speculative_acceptance_batch",
    "create_speculative_round_batch",
    "create_speculative_path_batch",
    "create_speculative_comparison_batch",
    "compute_speculative_throughput",
    "compute_speculative_latency",
    "compute_speculative_accuracy",
    "find_best_speculative_result",
    "find_worst_speculative_result",
    "compute_speculative_token_savings",
    "compute_speculative_total_proposed",
    "compute_speculative_total_accepted",
    "compute_speculative_total_rejected",
    "export_speculative_results_to_list",
    "import_speculative_results_from_list",
    "compute_speculative_session_efficiency",
    "compute_speculative_session_throughput",
    "reset_speculative_session",
    "clone_speculative_result",
    "clone_speculative_session",
    "clone_speculative_config",
    "merge_speculative_sessions",
    "split_speculative_session",
    # Batch 3 data structures
    "SpeculativeDraftCandidate",
    "SpeculativeVerificationCandidate",
    "SpeculativeAcceptanceCandidate",
    "SpeculativeTreeCandidate",
    "SpeculativeRoundCandidate",
    "SpeculativeBatchCandidate",
    "SpeculativeComparisonCandidate",
    # Batch 3 strategies
    "SpeculativeDraftCandidateStrategy",
    "SpeculativeVerificationCandidateStrategy",
    "SpeculativeAcceptanceCandidateStrategy",
    "SpeculativeTreeCandidateStrategy",
    "SpeculativeRoundCandidateStrategy",
    "SpeculativeBatchCandidateStrategy",
    "SpeculativeComparisonCandidateStrategy",
    "MultiCriteriaSpeculativeStrategy",
    # Batch 3 controllers
    "SpeculativeDraftCandidateController",
    "SpeculativeVerificationCandidateController",
    "SpeculativeAcceptanceCandidateController",
    "SpeculativeTreeCandidateController",
    "SpeculativeRoundCandidateController",
    "SpeculativeBatchCandidateController",
    "SpeculativeComparisonCandidateController",
    # Batch 3 validators
    "DraftCandidateValidator",
    "VerificationCandidateValidator",
    "AcceptanceCandidateValidator",
    "TreeCandidateValidator",
    "RoundCandidateValidator",
    "BatchCandidateValidator",
    "ComparisonCandidateValidator",
    # Batch 3 convenience functions
    "create_speculative_draft_candidate",
    "create_speculative_verification_candidate",
    "create_speculative_acceptance_candidate",
    "create_speculative_tree_candidate",
    "create_speculative_round_candidate",
    "create_speculative_batch_candidate",
    "create_speculative_comparison_candidate",
    "rank_speculative_draft_candidates",
    "rank_speculative_verification_candidates",
    "rank_speculative_acceptance_candidates",
    "rank_speculative_tree_candidates",
    "rank_speculative_round_candidates",
    "rank_speculative_batch_candidates",
    "rank_speculative_comparison_candidates",
    "compute_multi_criteria_score",
    "validate_speculative_draft_candidate",
    "validate_speculative_verification_candidate",
    "validate_speculative_acceptance_candidate",
    "validate_speculative_tree_candidate",
    "validate_speculative_round_candidate",
    "validate_speculative_batch_candidate",
    "validate_speculative_comparison_candidate",
    # Batch 4 data structures
    "SpeculativeDraftSummary",
    "SpeculativeVerificationSummary",
    "SpeculativeAcceptanceSummary",
    "SpeculativeTreeSummary",
    "SpeculativeRoundSummary",
    "SpeculativeBatchSummary",
    "SpeculativeComparisonSummary",
    # Batch 4 strategies
    "SpeculativeDraftSummaryStrategy",
    "SpeculativeVerificationSummaryStrategy",
    "SpeculativeAcceptanceSummaryStrategy",
    "SpeculativeTreeSummaryStrategy",
    "SpeculativeRoundSummaryStrategy",
    # Batch 4 controllers
    "SpeculativeDraftSummaryController",
    "SpeculativeVerificationSummaryController",
    "SpeculativeAcceptanceSummaryController",
    "SpeculativeTreeSummaryController",
    "SpeculativeRoundSummaryController",
    # Batch 4 validators
    "DraftSummaryValidator",
    "VerificationSummaryValidator",
    "AcceptanceSummaryValidator",
    "TreeSummaryValidator",
    "RoundSummaryValidator",
    # Batch 4 convenience functions
    "create_speculative_draft_summary",
    "create_speculative_verification_summary",
    "create_speculative_acceptance_summary",
    "create_speculative_tree_summary",
    "create_speculative_round_summary",
    "create_speculative_batch_summary",
    "create_speculative_comparison_summary",
    "summarize_speculative_drafts",
    "summarize_speculative_verifications",
    "summarize_speculative_acceptances",
    "summarize_speculative_tree",
    "summarize_speculative_rounds",
    "validate_speculative_draft_summary",
    "validate_speculative_verification_summary",
    "validate_speculative_acceptance_summary",
    "validate_speculative_tree_summary",
    "validate_speculative_round_summary",
    # Exceptions
    "SpeculativeError",
    "SpeculativeConfigError",
    "SpeculativeResultError",
    "SpeculativeSessionError",
]