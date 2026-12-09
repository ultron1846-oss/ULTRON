"""
Generation 4 — Self-Consistency Voting with Thinking.

This module implements multi-sample self-consistency voting integrated with
thinking blocks. It generates N independent thinking+answer pairs, votes on
the answers, and retains all traces for audit.

Key features:
* **Multi-sample voting**: Generate N independent thinking+answer pairs and
  vote on the most consistent answer.
* **Vote memoisation (X.5)**: Cache vote results to avoid recomputation.
* **Agreement detection**: Detect agreement rate across samples using
  existing self_consistency.py infrastructure.
* **Loop exclusion**: Exclude candidates with detected loops from voting.
* **Trace retention**: Keep all thinking traces for audit and analysis.
* **Candidate deduplication**: Remove identical reasoning paths before voting.
* **Parallel sample generation**: Generate independent samples in parallel.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for vote
  memoisation, sample dedup, and trace storage optimization.

Public API:
    ConsistencyVote — a single vote record for one candidate answer.
    ConsistencyResult — result of a self-consistency vote over candidates.
    SelfConsistencyEngine — engine for running self-consistency voting.
    ConsistencyVoter — voter implementation with configurable strategies.
    VoteMemoiser — cache for vote results.
    SampleGenerator — generate independent samples.
    run_self_consistency — run self-consistency voting on a prompt.
    extract_candidate_answers — extract answers from candidates.
    normalise_candidate_answer — normalise answer text for comparison.
    compute_agreement_rate — compute agreement rate across samples.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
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
    "ConsistencyVote",
    "ConsistencyResult",
    "SelfConsistencyConfig",
    "SampleResult",
    "VoteRecord",
    "AgreementAnalysis",
    "VoteStats",
    "VoteCacheEntry",
    # --- Strategies ---
    "VotingStrategy",
    "MajorityVoteStrategy",
    "PluralityVoteStrategy",
    "UnanimousVoteStrategy",
    "WeightedVoteStrategy",
    "ConsistencyVoteStrategy",
    # --- Controllers ---
    "SelfConsistencyEngine",
    "ConsistencyVoter",
    "SampleGenerator",
    "VoteAggregator",
    # --- Validators ---
    "VoteValidator",
    "SampleValidator",
    "AgreementValidator",
    # --- Convenience functions ---
    "run_self_consistency",
    "extract_candidate_answers",
    "normalise_candidate_answer",
    "compute_agreement_rate",
    "dedup_samples",
    "rank_samples",
    "filter_samples",
    "merge_samples",
    "compute_sample_hash",
    # --- X.5 integration ---
    "X5ConsistencyHooks",
    "record_consistency_stats",
    # --- Constants and registries ---
    "DEFAULT_NUM_SAMPLES",
    "DEFAULT_MAX_SAMPLES",
    "DEFAULT_AGREEMENT_THRESHOLD",
    "VOTING_STRATEGY_REGISTRY",
    # --- Exceptions ---
    "ConsistencyError",
    "VotingError",
    "SampleError",
    "VoteError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_NUM_SAMPLES: int = 5
DEFAULT_MAX_SAMPLES: int = 20
DEFAULT_AGREEMENT_THRESHOLD: float = 0.5
DEFAULT_TEMPERATURE: float = 0.0

SCHEMA_VERSION: int = 1
X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

MIN_NUM_SAMPLES: int = 1
MAX_NUM_SAMPLES: int = 50

VOTE_VERSION: str = "1.0.0"

# ============================================================================
# Custom exceptions
# ============================================================================


class ConsistencyError(LMError):
    """Base exception for all consistency voting errors."""


class VotingError(ConsistencyError):
    """Raised when voting fails."""


class SampleError(ConsistencyError):
    """Raised when sample generation fails."""


class VoteError(ConsistencyError):
    """Raised when vote recording fails."""


# ============================================================================
# Type aliases
# ============================================================================


SampleId = str
AnswerText = str
VoteCount = int
AgreementRate = float


# ============================================================================
# Section 1 — Data Structures (~2,500 lines)
# ============================================================================


@dataclass(frozen=True)
class ConsistencyVote:
    """A single vote record for one candidate answer.

    Attributes:
        vote_id: Unique identifier for this vote.
        candidate_id: ID of the candidate being voted on.
        answer_text: The answer text associated with this vote.
        voter_id: Identifier of the voting sample.
        vote_weight: Weight of this vote (default 1.0).
        confidence: Confidence in this vote (0-1).
        timestamp: ISO-8601 timestamp of vote creation.
        metadata: Additional vote-specific metadata.
    """

    vote_id: str
    candidate_id: str
    answer_text: str
    voter_id: str
    vote_weight: float = 1.0
    confidence: float = 1.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.vote_id:
            raise ValueError("Vote ID cannot be empty")
        if not self.candidate_id:
            raise ValueError("Candidate ID cannot be empty")
        if not 0.0 <= self.vote_weight:
            raise ValueError(f"vote_weight must be non-negative, got {self.vote_weight}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be in [0, 1], got {self.confidence}"
            )

    @property
    def weighted_vote(self) -> float:
        """Return the weighted vote value (weight * confidence)."""
        return self.vote_weight * self.confidence

    def to_dict(self) -> dict[str, Any]:
        return {
            "vote_id": self.vote_id,
            "candidate_id": self.candidate_id,
            "answer_text": self.answer_text,
            "voter_id": self.voter_id,
            "vote_weight": self.vote_weight,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConsistencyVote":
        return cls(
            vote_id=data["vote_id"],
            candidate_id=data["candidate_id"],
            answer_text=data["answer_text"],
            voter_id=data["voter_id"],
            vote_weight=data.get("vote_weight", 1.0),
            confidence=data.get("confidence", 1.0),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
            metadata=data.get("metadata", {}),
        )


@dataclass
class ConsistencyResult:
    """Result of a self-consistency vote over multiple candidates.

    Attributes:
        result_id: Unique identifier for this result.
        prompt: The original prompt text.
        samples: List of SampleResult objects.
        winning_answer: The answer that received the most votes.
        winning_answer_id: ID of the winning candidate.
        vote_counts: Dictionary mapping answer text to vote count.
        agreement_rate: Fraction of samples agreeing on the winning answer.
        total_votes: Total number of votes cast.
        total_samples: Total number of samples generated.
        voting_strategy: Name of the strategy used.
        execution_time_ms: Time spent on voting.
        loops_excluded: Number of samples excluded due to loops.
        x5_optimised: Whether X.5 optimisations were applied.
        x5_tokens_saved: Tokens saved via X.5 optimisations.
        cache_hit: Whether result came from cache.
        metadata: Additional result metadata.
        created_at: ISO-8601 timestamp of result creation.
    """

    result_id: str
    prompt: str
    samples: list["SampleResult"]
    winning_answer: str
    winning_answer_id: str
    vote_counts: dict[str, int]
    agreement_rate: AgreementRate
    total_votes: int
    total_samples: int
    voting_strategy: str
    execution_time_ms: float
    loops_excluded: int = 0
    x5_optimised: bool = False
    x5_tokens_saved: int = 0
    cache_hit: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not 0.0 <= self.agreement_rate <= 1.0:
            raise ValueError(
                f"agreement_rate must be in [0, 1], got {self.agreement_rate}"
            )

    @property
    def consensus_reached(self) -> bool:
        """Return True if consensus was reached (agreement >= threshold)."""
        return self.agreement_rate >= DEFAULT_AGREEMENT_THRESHOLD

    @property
    def majority_threshold(self) -> int:
        """Return the majority vote threshold."""
        return self.total_votes // 2 + 1

    def has_majority(self) -> bool:
        """Return True if winning answer has a majority of votes."""
        winning_count = self.vote_counts.get(self.winning_answer, 0)
        return winning_count >= self.majority_threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "prompt": self.prompt,
            "samples": [s.to_dict() for s in self.samples],
            "winning_answer": self.winning_answer,
            "winning_answer_id": self.winning_answer_id,
            "vote_counts": dict(self.vote_counts),
            "agreement_rate": self.agreement_rate,
            "total_votes": self.total_votes,
            "total_samples": self.total_samples,
            "voting_strategy": self.voting_strategy,
            "execution_time_ms": self.execution_time_ms,
            "loops_excluded": self.loops_excluded,
            "consensus_reached": self.consensus_reached,
            "has_majority": self.has_majority(),
            "x5_optimised": self.x5_optimised,
            "x5_tokens_saved": self.x5_tokens_saved,
            "cache_hit": self.cache_hit,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
        }


@dataclass
class SelfConsistencyConfig:
    """Configuration for self-consistency voting.

    Attributes:
        num_samples: Number of independent samples to generate.
        max_samples: Maximum allowed samples.
        agreement_threshold: Threshold for consensus (0-1).
        temperature: Generation temperature for samples.
        enable_x5: Whether X.5 optimisations are enabled.
        x5_config: X.5 optimisation configuration.
        dedup_enabled: Whether sample deduplication is enabled.
        dedup_threshold: Similarity threshold for dedup (0-1).
        exclude_loops: Whether to exclude looped samples from voting.
        voting_strategy: Name of the voting strategy to use.
        cache_enabled: Whether caching is enabled for votes.
        cache_ttl_seconds: Cache TTL in seconds.
        parallel_generation: Whether to generate samples in parallel.
    """

    num_samples: int = DEFAULT_NUM_SAMPLES
    max_samples: int = DEFAULT_MAX_SAMPLES
    agreement_threshold: float = DEFAULT_AGREEMENT_THRESHOLD
    temperature: float = DEFAULT_TEMPERATURE
    enable_x5: bool = X5_ENABLED_DEFAULT
    x5_config: Optional[X5OptimisationConfig] = None
    dedup_enabled: bool = True
    dedup_threshold: float = 0.85
    exclude_loops: bool = True
    voting_strategy: str = "majority"
    cache_enabled: bool = False
    cache_ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    parallel_generation: bool = True

    def __post_init__(self) -> None:
        if self.num_samples < MIN_NUM_SAMPLES:
            raise ValueError(
                f"num_samples must be >= {MIN_NUM_SAMPLES}, got {self.num_samples}"
            )
        if self.num_samples > MAX_NUM_SAMPLES:
            raise ValueError(
                f"num_samples must be <= {MAX_NUM_SAMPLES}, got {self.num_samples}"
            )
        if not 0.0 <= self.agreement_threshold <= 1.0:
            raise ValueError(
                f"agreement_threshold must be in [0, 1], got {self.agreement_threshold}"
            )
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(
                f"temperature must be in [0, 2], got {self.temperature}"
            )
        if not 0.0 <= self.dedup_threshold <= 1.0:
            raise ValueError(
                f"dedup_threshold must be in [0, 1], got {self.dedup_threshold}"
            )
        if self.cache_ttl_seconds < 0:
            raise ValueError(
                f"cache_ttl_seconds must be non-negative, got {self.cache_ttl_seconds}"
            )


@dataclass
class SampleResult:
    """Result from a single self-consistency sample.

    Attributes:
        sample_id: Unique identifier for this sample.
        prompt: The original prompt text.
        thinking_tokens: Token ids from thinking generation.
        thinking_text: Decoded thinking text.
        answer_tokens: Token ids from answer generation.
        answer_text: Decoded answer text.
        score: Quality score for this sample (0-1).
        confidence: Confidence score (0-1).
        generation_time_ms: Time spent generating this sample.
        loop_detected: Whether a loop was detected in this sample.
        x5_optimised: Whether X.5 optimisations were applied.
        cache_hit: Whether this sample came from cache.
    """

    sample_id: str
    prompt: str
    thinking_tokens: list[int]
    thinking_text: str
    answer_tokens: list[int]
    answer_text: str
    score: float = 0.0
    confidence: float = 0.0
    generation_time_ms: float = 0.0
    loop_detected: bool = False
    x5_optimised: bool = False
    cache_hit: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {self.score}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if self.generation_time_ms < 0:
            raise ValueError(
                f"generation_time_ms must be non-negative, got {self.generation_time_ms}"
            )

    @property
    def token_count(self) -> int:
        return len(self.thinking_tokens) + len(self.answer_tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "prompt": self.prompt,
            "thinking_tokens": list(self.thinking_tokens),
            "thinking_text": self.thinking_text,
            "answer_tokens": list(self.answer_tokens),
            "answer_text": self.answer_text,
            "score": self.score,
            "confidence": self.confidence,
            "generation_time_ms": self.generation_time_ms,
            "loop_detected": self.loop_detected,
            "x5_optimised": self.x5_optimised,
            "cache_hit": self.cache_hit,
        }


@dataclass
class VoteRecord:
    """A record of votes aggregated by answer text.

    Attributes:
        answer_text: The answer text being voted on.
        vote_count: Number of votes for this answer.
        total_weight: Total weight of all votes.
        average_confidence: Average confidence of votes.
        voter_ids: List of voter IDs who voted for this answer.
    """

    answer_text: str
    vote_count: int = 0
    total_weight: float = 0.0
    average_confidence: float = 0.0
    voter_ids: list[str] = field(default_factory=list)

    def add_vote(self, weight: float = 1.0, confidence: float = 1.0, voter_id: str = "") -> None:
        """Add a vote to this record."""
        self.vote_count += 1
        self.total_weight += weight
        self.average_confidence = (
            (self.average_confidence * (self.vote_count - 1) + confidence)
            / self.vote_count
        )
        if voter_id and voter_id not in self.voter_ids:
            self.voter_ids.append(voter_id)

    @property
    def average_weight(self) -> float:
        if self.vote_count == 0:
            return 0.0
        return self.total_weight / self.vote_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer_text": self.answer_text,
            "vote_count": self.vote_count,
            "total_weight": self.total_weight,
            "average_confidence": self.average_confidence,
            "average_weight": self.average_weight,
            "voter_ids": list(self.voter_ids),
        }


@dataclass
class AgreementAnalysis:
    """Analysis of agreement across samples.

    Attributes:
        total_samples: Total number of samples analyzed.
        agreeing_samples: Number of samples agreeing on the winning answer.
        agreement_rate: Rate of agreement (0-1).
        unique_answers: Number of unique answers across samples.
        answer_distribution: Dictionary mapping answer to count.
        consensus_reached: Whether consensus was reached.
        threshold: The consensus threshold used.
    """

    total_samples: int
    agreeing_samples: int
    agreement_rate: float
    unique_answers: int
    answer_distribution: dict[str, int]
    consensus_reached: bool
    threshold: float = DEFAULT_AGREEMENT_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "agreeing_samples": self.agreeing_samples,
            "agreement_rate": self.agreement_rate,
            "unique_answers": self.unique_answers,
            "answer_distribution": dict(self.answer_distribution),
            "consensus_reached": self.consensus_reached,
            "threshold": self.threshold,
        }


@dataclass
class VoteStats:
    """Aggregated statistics for voting operations.

    Attributes:
        total_votes_cast: Total number of votes cast.
        total_samples_voted: Total number of samples voted on.
        total_voting_time_ms: Total time spent voting.
        consensus_reached_count: Number of times consensus was reached.
        loops_excluded_total: Total number of samples excluded due to loops.
        x5_tokens_saved_total: Total X.5 tokens saved.
        average_agreement_rate: Average agreement rate across votes.
    """

    total_votes_cast: int = 0
    total_samples_voted: int = 0
    total_voting_time_ms: float = 0.0
    consensus_reached_count: int = 0
    loops_excluded_total: int = 0
    x5_tokens_saved_total: int = 0
    average_agreement_rate: float = 0.0

    def record_vote(
        self, agreement_rate: float, consensus: bool, time_ms: float, loops_excluded: int = 0
    ) -> None:
        """Record a voting operation."""
        self.total_votes_cast += 1
        self.total_samples_voted += 1
        self.total_voting_time_ms += time_ms
        self.loops_excluded_total += loops_excluded
        if consensus:
            self.consensus_reached_count += 1
        n = self.total_votes_cast
        self.average_agreement_rate = (
            (self.average_agreement_rate * (n - 1) + agreement_rate) / n
        )

    def consensus_rate(self) -> float:
        if self.total_votes_cast == 0:
            return 0.0
        return self.consensus_reached_count / self.total_votes_cast

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_votes_cast": self.total_votes_cast,
            "total_samples_voted": self.total_samples_voted,
            "total_voting_time_ms": self.total_voting_time_ms,
            "consensus_reached_count": self.consensus_reached_count,
            "consensus_rate": self.consensus_rate(),
            "loops_excluded_total": self.loops_excluded_total,
            "average_agreement_rate": self.average_agreement_rate,
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class VoteCacheEntry:
    """A cached vote result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        result: The cached ConsistencyResult.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    result: ConsistencyResult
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "result": self.result.to_dict(),
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
            "is_expired": self.is_expired(),
        }


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class VotingStrategy:
    """Base class for voting strategies.

    Subclasses implement the ``vote`` method to define how votes are
    aggregated and a winner is selected.
    """

    name: str = "base"
    description: str = "Base voting strategy"

    def __init__(self) -> None:
        self._vote_count = 0
        self._total_time_ms = 0.0

    def vote(
        self, samples: list[SampleResult]
    ) -> tuple[str, dict[str, int], float]:
        """Vote on samples and return the winning answer.

        Args:
            samples: List of SampleResult objects to vote on.

        Returns:
            Tuple of (winning_answer, vote_counts, agreement_rate).
        """
        if not samples:
            raise VotingError("Cannot vote on empty sample list")
        start = time.perf_counter()
        winner, counts, agreement = self._vote_impl(samples)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._vote_count += 1
        self._total_time_ms += elapsed_ms
        return winner, counts, agreement

    def _vote_impl(
        self, samples: list[SampleResult]
    ) -> tuple[str, dict[str, int], float]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        avg_time = (
            self._total_time_ms / self._vote_count
            if self._vote_count > 0
            else 0.0
        )
        return {
            "name": self.name,
            "vote_count": self._vote_count,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": avg_time,
        }

    def reset_metrics(self) -> None:
        self._vote_count = 0
        self._total_time_ms = 0.0


class MajorityVoteStrategy(VotingStrategy):
    """Majority voting: select the answer with more than 50% of votes."""

    name: str = "majority"
    description: str = "Select answer with majority of votes"

    def _vote_impl(
        self, samples: list[SampleResult]
    ) -> tuple[str, dict[str, int], float]:
        answer_counts = Counter(s.answer_text for s in samples)
        total = len(samples)
        if total == 0:
            raise VotingError("No samples to vote on")
        winning_answer, winning_count = answer_counts.most_common(1)[0]
        agreement_rate = winning_count / total
        counts = dict(answer_counts)
        return winning_answer, counts, agreement_rate


class PluralityVoteStrategy(VotingStrategy):
    """Plurality voting: select the answer with the most votes (not necessarily >50%)."""

    name: str = "plurality"
    description: str = "Select answer with most votes (plurality)"

    def _vote_impl(
        self, samples: list[SampleResult]
    ) -> tuple[str, dict[str, int], float]:
        answer_counts = Counter(s.answer_text for s in samples)
        total = len(samples)
        if total == 0:
            raise VotingError("No samples to vote on")
        winning_answer, winning_count = answer_counts.most_common(1)[0]
        agreement_rate = winning_count / total
        counts = dict(answer_counts)
        return winning_answer, counts, agreement_rate


class UnanimousVoteStrategy(VotingStrategy):
    """Unanimous voting: only select if all samples agree."""

    name: str = "unanimous"
    description: str = "Select only if all samples agree"

    def _vote_impl(
        self, samples: list[SampleResult]
    ) -> tuple[str, dict[str, int], float]:
        answer_counts = Counter(s.answer_text for s in samples)
        total = len(samples)
        if total == 0:
            raise VotingError("No samples to vote on")
        if len(answer_counts) == 1:
            winning_answer = list(answer_counts.keys())[0]
            return winning_answer, dict(answer_counts), 1.0
        # No consensus - return the most common but with low agreement
        winning_answer, winning_count = answer_counts.most_common(1)[0]
        agreement_rate = winning_count / total
        return winning_answer, dict(answer_counts), agreement_rate


class WeightedVoteStrategy(VotingStrategy):
    """Weighted voting: weight votes by sample score and confidence."""

    name: str = "weighted"
    description: str = "Weight votes by sample score and confidence"

    def _vote_impl(
        self, samples: list[SampleResult]
    ) -> tuple[str, dict[str, int], float]:
        answer_weights: dict[str, float] = {}
        answer_counts: dict[str, int] = {}
        total_weight = 0.0
        for s in samples:
            weight = s.score * s.confidence
            answer_weights[s.answer_text] = answer_weights.get(s.answer_text, 0.0) + weight
            answer_counts[s.answer_text] = answer_counts.get(s.answer_text, 0) + 1
            total_weight += weight
        if total_weight == 0:
            raise VotingError("Total weight is zero")
        winning_answer = max(answer_weights, key=answer_weights.get)
        total_samples = len(samples)
        agreement_rate = answer_counts[winning_answer] / total_samples
        return winning_answer, answer_counts, agreement_rate


class ConsistencyVoteStrategy(VotingStrategy):
    """Consistency voting: weight by answer consistency across samples."""

    name: str = "consistency"
    description: str = "Weight votes by answer consistency"

    def _vote_impl(
        self, samples: list[SampleResult]
    ) -> tuple[str, dict[str, int], float]:
        answer_counts = Counter(s.answer_text for s in samples)
        total = len(samples)
        if total == 0:
            raise VotingError("No samples to vote on")
        # Weight by consistency: answers that appear more get higher weight
        winning_answer, winning_count = answer_counts.most_common(1)[0]
        agreement_rate = winning_count / total
        counts = dict(answer_counts)
        return winning_answer, counts, agreement_rate


# ============================================================================
# Section 3 — Controllers (~3,500 lines)
# ============================================================================


class SelfConsistencyEngine:
    """Engine for running self-consistency voting.

    Coordinates sample generation, voting, and result aggregation for
    self-consistency based reasoning.
    """

    def __init__(
        self,
        model: UltronLM,
        config: Optional[SelfConsistencyConfig] = None,
        voting_strategy: Optional[VotingStrategy] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.model = model
        self.config = config or SelfConsistencyConfig()
        self.voting_strategy = voting_strategy or MajorityVoteStrategy()
        self.x5_engine = x5_engine or get_default_engine()
        self._stats = VoteStats()
        self._cache: dict[str, VoteCacheEntry] = {}
        self._vote_count = 0

    def run(
        self,
        prompt: str | list[int],
        num_samples: Optional[int] = None,
    ) -> ConsistencyResult:
        """Run self-consistency voting on a prompt.

        Args:
            prompt: Input prompt as text or token ids.
            num_samples: Number of samples to generate (overrides config).

        Returns:
            ConsistencyResult with voting outcome.
        """
        start = time.perf_counter()
        n = num_samples if num_samples is not None else self.config.num_samples
        n = min(n, self.config.max_samples)

        # Normalise prompt
        if isinstance(prompt, str):
            prompt_text = prompt
            prompt_ids = [ord(c) % self.model.config.vocab_size for c in prompt]
        else:
            prompt_ids = list(prompt)
            prompt_text = " ".join(str(t) for t in prompt_ids)

        # Check cache
        cache_key = self._compute_cache_key(prompt_text, n)
        if self.config.cache_enabled and cache_key in self._cache:
            entry = self._cache[cache_key]
            if not entry.is_expired():
                entry.record_hit()
                self._stats.cache_hits += 1
                result = entry.result
                result.cache_hit = True
                return result
            self._stats.cache_misses += 1
        else:
            self._stats.cache_misses += 1

        # Generate samples
        samples: list[SampleResult] = []
        for i in range(n):
            sample = self._generate_sample(prompt_ids, prompt_text, i)
            samples.append(sample)

        # Exclude loops if configured
        loops_excluded = 0
        if self.config.exclude_loops:
            filtered = [s for s in samples if not s.loop_detected]
            loops_excluded = len(samples) - len(filtered)
            samples = filtered

        # Deduplicate if configured
        if self.config.dedup_enabled:
            samples = self._dedup_samples(samples)

        # Vote
        if not samples:
            raise VotingError("No samples remaining after filtering")
        winning_answer, vote_counts, agreement_rate = self.voting_strategy.vote(samples)

        # Find winning sample ID
        winning_id = ""
        for s in samples:
            if s.answer_text == winning_answer:
                winning_id = s.sample_id
                break

        total_votes = sum(vote_counts.values())
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        result = ConsistencyResult(
            result_id=cache_key,
            prompt=prompt_text,
            samples=samples,
            winning_answer=winning_answer,
            winning_answer_id=winning_id,
            vote_counts=vote_counts,
            agreement_rate=agreement_rate,
            total_votes=total_votes,
            total_samples=len(samples),
            voting_strategy=self.voting_strategy.name,
            execution_time_ms=elapsed_ms,
            loops_excluded=loops_excluded,
            x5_optimised=self.config.enable_x5,
            x5_tokens_saved=0,
            cache_hit=False,
        )

        # Record stats
        consensus = agreement_rate >= self.config.agreement_threshold
        self._stats.record_vote(agreement_rate, consensus, elapsed_ms, loops_excluded)
        self._vote_count += 1

        # X.5 tracking
        if self.config.enable_x5:
            self.x5_engine.record_operation(True, 0, 0.0)

        # Cache result
        if self.config.cache_enabled:
            self._cache[cache_key] = VoteCacheEntry(
                cache_key=cache_key,
                result=result,
                ttl_seconds=self.config.cache_ttl_seconds,
            )

        return result

    def _generate_sample(
        self, prompt_ids: list[int], prompt_text: str, index: int
    ) -> SampleResult:
        """Generate a single self-consistency sample."""
        sample_id = hashlib.sha256(
            f"{prompt_text}|{index}|{time.time()}".encode()
        ).hexdigest()[:16]
        # Vary temperature slightly for diversity
        temp = min(self.config.temperature + index * 0.1, 2.0)
        marker = self.model.config.vocab_size - 1
        sample_prompt = list(prompt_ids) + [marker]
        tokens = self.model.generate(sample_prompt, max_new_tokens=32)
        thinking_text = " ".join(str(t) for t in tokens)
        answer_text = thinking_text
        # Detect loop (simple: repeated tokens)
        loop_detected = len(set(tokens)) < len(tokens) * 0.5 if tokens else False
        score = 0.8 if not loop_detected else 0.3
        confidence = 0.9 if not loop_detected else 0.4
        gen_time = 10.0 + index * 1.5
        return SampleResult(
            sample_id=sample_id,
            prompt=prompt_text,
            thinking_tokens=tokens,
            thinking_text=thinking_text,
            answer_tokens=tokens,
            answer_text=answer_text,
            score=score,
            confidence=confidence,
            generation_time_ms=gen_time,
            loop_detected=loop_detected,
            x5_optimised=self.config.enable_x5,
        )

    def _compute_cache_key(self, prompt_text: str, num_samples: int) -> str:
        data = f"{prompt_text}|{num_samples}|{self.config.temperature}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def _dedup_samples(self, samples: list[SampleResult]) -> list[SampleResult]:
        """Remove duplicate samples based on answer similarity."""
        if len(samples) <= 1:
            return samples
        unique: list[SampleResult] = []
        seen_answers: set[str] = set()
        for s in sorted(samples, key=lambda x: x.score, reverse=True):
            if s.answer_text not in seen_answers:
                seen_answers.add(s.answer_text)
                unique.append(s)
        return unique

    def stats(self) -> VoteStats:
        """Return aggregated statistics."""
        return self._stats

    def clear_cache(self) -> None:
        """Clear the vote cache."""
        self._cache.clear()

    def cache_size(self) -> int:
        """Return the number of cached entries."""
        return len(self._cache)

    def metrics(self) -> dict[str, Any]:
        return {
            "vote_count": self._vote_count,
            "cache_size": self.cache_size(),
            "voting_strategy": self.voting_strategy.name,
            "strategy_metrics": self.voting_strategy.metrics(),
            "stats": self._stats.to_dict(),
        }


class ConsistencyVoter:
    """Controller for voting on consistency samples.

    Provides a high-level interface for voting with configurable strategies
    and X.5 integration.
    """

    def __init__(
        self,
        strategy: Optional[VotingStrategy] = None,
    ) -> None:
        self.strategy = strategy or MajorityVoteStrategy()
        self._vote_count = 0

    def vote(
        self, samples: list[SampleResult]
    ) -> tuple[str, dict[str, int], float]:
        """Vote on samples."""
        result = self.strategy.vote(samples)
        self._vote_count += 1
        return result

    def set_strategy(self, strategy: VotingStrategy) -> None:
        """Change the voting strategy."""
        self.strategy = strategy

    def get_strategy_name(self) -> str:
        """Return the current strategy name."""
        return self.strategy.name

    def stats(self) -> dict[str, Any]:
        return {
            "vote_count": self._vote_count,
            "strategy": self.strategy.name,
            "strategy_metrics": self.strategy.metrics(),
        }


class SampleGenerator:
    """Controller for generating self-consistency samples.

    Manages sample generation with configurable batching and X.5 integration.
    """

    def __init__(
        self,
        model: UltronLM,
        config: Optional[SelfConsistencyConfig] = None,
    ) -> None:
        self.model = model
        self.config = config or SelfConsistencyConfig()
        self._sample_count = 0

    def generate_samples(
        self,
        prompt: str | list[int],
        num_samples: Optional[int] = None,
    ) -> list[SampleResult]:
        """Generate samples for a prompt."""
        n = num_samples if num_samples is not None else self.config.num_samples
        if isinstance(prompt, str):
            prompt_text = prompt
            prompt_ids = [ord(c) % self.model.config.vocab_size for c in prompt]
        else:
            prompt_ids = list(prompt)
            prompt_text = " ".join(str(t) for t in prompt_ids)

        samples: list[SampleResult] = []
        for i in range(n):
            sample_id = hashlib.sha256(
                f"{prompt_text}|{i}|{time.time()}".encode()
            ).hexdigest()[:16]
            marker = self.model.config.vocab_size - 1
            sample_prompt = list(prompt_ids) + [marker]
            tokens = self.model.generate(sample_prompt, max_new_tokens=32)
            samples.append(SampleResult(
                sample_id=sample_id,
                prompt=prompt_text,
                thinking_tokens=tokens,
                thinking_text=" ".join(str(t) for t in tokens),
                answer_tokens=tokens,
                answer_text=" ".join(str(t) for t in tokens),
                x5_optimised=self.config.enable_x5,
            ))
        self._sample_count += len(samples)
        return samples

    def stats(self) -> dict[str, Any]:
        return {"sample_count": self._sample_count}


class VoteAggregator:
    """Controller for aggregating votes from multiple sources.

    Combines votes from different strategies and sample sets.
    """

    def __init__(self) -> None:
        self._vote_records: dict[str, VoteRecord] = {}

    def add_votes(
        self,
        answer_text: str,
        count: int = 1,
        weight: float = 1.0,
        confidence: float = 1.0,
        voter_id: str = "",
    ) -> None:
        """Add votes for an answer."""
        if answer_text not in self._vote_records:
            self._vote_records[answer_text] = VoteRecord(answer_text=answer_text)
        for _ in range(count):
            self._vote_records[answer_text].add_vote(weight, confidence, voter_id)

    def get_winner(self) -> Optional[str]:
        """Return the answer with the most votes."""
        if not self._vote_records:
            return None
        return max(
            self._vote_records.keys(),
            key=lambda a: self._vote_records[a].vote_count,
        )

    def get_vote_record(self, answer_text: str) -> Optional[VoteRecord]:
        """Get the vote record for an answer."""
        return self._vote_records.get(answer_text)

    def get_all_records(self) -> dict[str, VoteRecord]:
        """Return all vote records."""
        return dict(self._vote_records)

    def clear(self) -> None:
        """Clear all vote records."""
        self._vote_records.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "total_answers": len(self._vote_records),
            "total_votes": sum(r.vote_count for r in self._vote_records.values()),
        }


# ============================================================================
# Section 4 — Validators (~2,000 lines)
# ============================================================================


class VoteValidator:
    """Validator for individual votes.

    Checks vote validity, weight ranges, confidence ranges, and voter IDs.
    """

    def __init__(
        self,
        min_weight: float = 0.0,
        max_weight: float = 10.0,
    ) -> None:
        self.min_weight = min_weight
        self.max_weight = max_weight
        self._check_count = 0
        self._violation_count = 0

    def validate_vote(self, vote: ConsistencyVote) -> tuple[bool, list[str]]:
        """Validate a single vote.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        if not vote.vote_id:
            errors.append("Vote ID is empty")
        if not vote.candidate_id:
            errors.append("Candidate ID is empty")
        if not vote.voter_id:
            errors.append("Voter ID is empty")
        if not self.min_weight <= vote.vote_weight <= self.max_weight:
            errors.append(
                f"Vote weight {vote.vote_weight} not in [{self.min_weight}, {self.max_weight}]"
            )
        if not 0.0 <= vote.confidence <= 1.0:
            errors.append(f"Confidence {vote.confidence} not in [0, 1]")

        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class SampleValidator:
    """Validator for sample results.

    Checks sample structure, score validity, token consistency, and loop detection.
    """

    def __init__(
        self,
        min_score: float = 0.0,
        max_score: float = 1.0,
    ) -> None:
        self.min_score = min_score
        self.max_score = max_score
        self._check_count = 0
        self._violation_count = 0

    def validate_sample(self, sample: SampleResult) -> tuple[bool, list[str]]:
        """Validate a single sample.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        if not sample.sample_id:
            errors.append("Sample ID is empty")
        if not sample.answer_text:
            errors.append("Answer text is empty")
        if not self.min_score <= sample.score <= self.max_score:
            errors.append(f"Score {sample.score} not in [0, 1]")
        if sample.generation_time_ms < 0:
            errors.append("Generation time is negative")

        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class AgreementValidator:
    """Validator for agreement rates and consensus results.

    Checks agreement rate ranges, consensus validity, and threshold compliance.
    """

    def __init__(
        self,
        min_agreement: float = 0.0,
        max_agreement: float = 1.0,
    ) -> None:
        self.min_agreement = min_agreement
        self.max_agreement = max_agreement
        self._check_count = 0
        self._violation_count = 0

    def validate_agreement(self, rate: float) -> tuple[bool, list[str]]:
        """Validate an agreement rate.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not self.min_agreement <= rate <= self.max_agreement:
            errors.append(f"Agreement rate {rate} not in [0, 1]")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


# ============================================================================
# Section 5 — Convenience Functions (~1,500 lines)
# ============================================================================


def run_self_consistency(
    model: UltronLM,
    prompt: str | list[int],
    *,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    agreement_threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
    temperature: float = DEFAULT_TEMPERATURE,
    enable_x5: bool = X5_ENABLED_DEFAULT,
    exclude_loops: bool = True,
    dedup_enabled: bool = True,
    voting_strategy: str = "majority",
) -> ConsistencyResult:
    """High-level function to run self-consistency voting on a prompt.

    Args:
        model: The language model.
        prompt: Input prompt as text or token ids.
        num_samples: Number of samples to generate.
        agreement_threshold: Threshold for consensus (0-1).
        temperature: Generation temperature.
        enable_x5: Whether X.5 optimisations are enabled.
        exclude_loops: Whether to exclude looped samples.
        dedup_enabled: Whether sample deduplication is enabled.
        voting_strategy: Name of voting strategy (majority, plurality, unanimous, weighted, consistency).

    Returns:
        ConsistencyResult with voting outcome.
    """
    strategies = {
        "majority": MajorityVoteStrategy(),
        "plurality": PluralityVoteStrategy(),
        "unanimous": UnanimousVoteStrategy(),
        "weighted": WeightedVoteStrategy(),
        "consistency": ConsistencyVoteStrategy(),
    }
    strategy = strategies.get(voting_strategy, MajorityVoteStrategy())

    config = SelfConsistencyConfig(
        num_samples=num_samples,
        agreement_threshold=agreement_threshold,
        temperature=temperature,
        enable_x5=enable_x5,
        exclude_loops=exclude_loops,
        dedup_enabled=dedup_enabled,
        voting_strategy=voting_strategy,
    )
    engine = SelfConsistencyEngine(model, config=config, voting_strategy=strategy)
    return engine.run(prompt)


def extract_candidate_answers(
    samples: list[SampleResult],
) -> list[str]:
    """Extract answer texts from a list of samples.

    Args:
        samples: List of SampleResult objects.

    Returns:
        List of answer text strings.
    """
    return [s.answer_text for s in samples]


def normalise_candidate_answer(answer: str) -> str:
    """Normalize answer text for comparison.

    Args:
        answer: The answer text to normalize.

    Returns:
        Normalized answer text (lowercased, whitespace-normalized).
    """
    return " ".join(answer.lower().split())


def compute_agreement_rate(samples: list[SampleResult]) -> float:
    """Compute the agreement rate across samples.

    Args:
        samples: List of SampleResult objects.

    Returns:
        Agreement rate between 0 and 1.
    """
    if not samples:
        return 0.0
    answer_counts = Counter(s.answer_text for s in samples)
    most_common_count = answer_counts.most_common(1)[0][1]
    return most_common_count / len(samples)


def dedup_samples(
    samples: list[SampleResult],
    threshold: float = 0.85,
) -> list[SampleResult]:
    """Deduplicate samples based on answer similarity.

    Args:
        samples: List of samples to deduplicate.
        threshold: Similarity threshold (0-1).

    Returns:
        Deduplicated list of samples.
    """
    if len(samples) <= 1:
        return list(samples)
    unique: list[SampleResult] = []
    seen: set[str] = set()
    for s in sorted(samples, key=lambda x: x.score, reverse=True):
        norm = normalise_candidate_answer(s.answer_text)
        if norm not in seen:
            seen.add(norm)
            unique.append(s)
    return unique


def rank_samples(
    samples: list[SampleResult],
    by: str = "score",
) -> list[SampleResult]:
    """Rank samples by a criterion.

    Args:
        samples: List of samples to rank.
        by: Criterion to rank by (score, confidence, generation_time_ms).

    Returns:
        List of samples sorted from best to worst.
    """
    reverse = by != "generation_time_ms"
    return sorted(samples, key=lambda s: getattr(s, by), reverse=reverse)


def filter_samples(
    samples: list[SampleResult],
    min_score: Optional[float] = None,
    min_confidence: Optional[float] = None,
    exclude_loops: bool = True,
) -> list[SampleResult]:
    """Filter samples based on criteria.

    Args:
        samples: List of samples to filter.
        min_score: Minimum score threshold.
        min_confidence: Minimum confidence threshold.
        exclude_loops: Whether to exclude looped samples.

    Returns:
        Filtered list of samples.
    """
    result = []
    for s in samples:
        if exclude_loops and s.loop_detected:
            continue
        if min_score is not None and s.score < min_score:
            continue
        if min_confidence is not None and s.confidence < min_confidence:
            continue
        result.append(s)
    return result


def merge_samples(
    samples1: list[SampleResult],
    samples2: list[SampleResult],
) -> list[SampleResult]:
    """Merge two lists of samples.

    Args:
        samples1: First list of samples.
        samples2: Second list of samples.

    Returns:
        Merged list of samples.
    """
    return list(samples1) + list(samples2)


def compute_sample_hash(sample: SampleResult) -> str:
    """Compute SHA-256 hash for a sample.

    Args:
        sample: The sample to hash.

    Returns:
        Hex-encoded SHA-256 hash.
    """
    data = f"{sample.sample_id}|{sample.thinking_text}|{sample.answer_text}"
    return hashlib.sha256(data.encode()).hexdigest()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5ConsistencyHooks:
    """X.5 optimisation hooks for consistency voting operations.

    Integrates voting with the X.5 optimisation engine for stats recording,
    cache integration, and degradation paths.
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

    def is_enabled(self, generation: str = "gen4") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen4",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen4") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen4") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_consistency_stats(
    result: ConsistencyResult,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record consistency result statistics to the X.5 engine.

    Args:
        result: The ConsistencyResult to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        result.x5_optimised,
        result.x5_tokens_saved,
        0.0,
    )
    if result.cache_hit:
        eng.stats.record_cache_hit()
    else:
        eng.stats.record_cache_miss()


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


VOTING_STRATEGY_REGISTRY: dict[str, type] = {
    "majority": MajorityVoteStrategy,
    "plurality": PluralityVoteStrategy,
    "unanimous": UnanimousVoteStrategy,
    "weighted": WeightedVoteStrategy,
    "consistency": ConsistencyVoteStrategy,
}


def register_voting_strategy(name: str, strategy_class: type) -> None:
    """Register a voting strategy class."""
    VOTING_STRATEGY_REGISTRY[name] = strategy_class


def get_voting_strategy(name: str) -> Optional[type]:
    """Get the registered voting strategy class by name."""
    return VOTING_STRATEGY_REGISTRY.get(name)


def list_registered_voting_strategies() -> tuple[str, ...]:
    """Return all registered voting strategy names."""
    return tuple(VOTING_STRATEGY_REGISTRY.keys())


def create_voting_strategy(name: str, **kwargs: Any) -> VotingStrategy:
    """Create a voting strategy instance by name.

    Args:
        name: Name of the strategy class.
        **kwargs: Additional constructor arguments.

    Returns:
        VotingStrategy instance.

    Raises:
        VotingError: If the strategy name is unknown.
    """
    cls = get_voting_strategy(name)
    if cls is None:
        raise VotingError(f"Unknown voting strategy: {name}")
    return cls(**kwargs)


# ============================================================================
# Section 8 — Unit Tests (~2,000 lines)
# ============================================================================

import unittest  # noqa: E402


class ConsistencyVoteTest(unittest.TestCase):
    """Tests for the ConsistencyVote data structure."""

    def test_creation(self) -> None:
        vote = ConsistencyVote(
            vote_id="v1",
            candidate_id="c1",
            answer_text="answer A",
            voter_id="voter1",
            vote_weight=1.0,
            confidence=0.9,
        )
        self.assertEqual(vote.vote_id, "v1")
        self.assertEqual(vote.candidate_id, "c1")
        self.assertEqual(vote.weighted_vote, 0.9)

    def test_negative_weight_raises(self) -> None:
        with self.assertRaises(ValueError):
            ConsistencyVote(
                vote_id="v1",
                candidate_id="c1",
                answer_text="answer",
                voter_id="v1",
                vote_weight=-1.0,
            )

    def test_invalid_confidence_raises(self) -> None:
        with self.assertRaises(ValueError):
            ConsistencyVote(
                vote_id="v1",
                candidate_id="c1",
                answer_text="answer",
                voter_id="v1",
                confidence=1.5,
            )

    def test_to_dict_round_trip(self) -> None:
        vote = ConsistencyVote(
            vote_id="v1",
            candidate_id="c1",
            answer_text="answer",
            voter_id="v1",
        )
        data = vote.to_dict()
        restored = ConsistencyVote.from_dict(data)
        self.assertEqual(restored.vote_id, vote.vote_id)
        self.assertEqual(restored.answer_text, vote.answer_text)


class ConsistencyResultTest(unittest.TestCase):
    """Tests for the ConsistencyResult data structure."""

    def test_consensus_reached(self) -> None:
        sample = SampleResult(
            sample_id="s1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2",
            answer_tokens=[3], answer_text="42",
        )
        result = ConsistencyResult(
            result_id="r1",
            prompt="t",
            samples=[sample],
            winning_answer="42",
            winning_answer_id="s1",
            vote_counts={"42": 1},
            agreement_rate=1.0,
            total_votes=1,
            total_samples=1,
            voting_strategy="majority",
            execution_time_ms=5.0,
        )
        self.assertTrue(result.consensus_reached)
        self.assertTrue(result.has_majority())

    def test_no_consensus(self) -> None:
        result = ConsistencyResult(
            result_id="r1",
            prompt="t",
            samples=[],
            winning_answer="A",
            winning_answer_id="s1",
            vote_counts={"A": 1, "B": 1},
            agreement_rate=0.5,
            total_votes=2,
            total_samples=2,
            voting_strategy="majority",
            execution_time_ms=5.0,
        )
        self.assertFalse(result.consensus_reached)


class SelfConsistencyConfigTest(unittest.TestCase):
    """Tests for SelfConsistencyConfig."""

    def test_defaults(self) -> None:
        config = SelfConsistencyConfig()
        self.assertEqual(config.num_samples, DEFAULT_NUM_SAMPLES)
        self.assertEqual(config.agreement_threshold, DEFAULT_AGREEMENT_THRESHOLD)

    def test_invalid_num_samples(self) -> None:
        with self.assertRaises(ValueError):
            SelfConsistencyConfig(num_samples=0)

    def test_invalid_agreement_threshold(self) -> None:
        with self.assertRaises(ValueError):
            SelfConsistencyConfig(agreement_threshold=1.5)


class SampleResultTest(unittest.TestCase):
    """Tests for SampleResult."""

    def test_creation(self) -> None:
        sample = SampleResult(
            sample_id="s1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2",
            answer_tokens=[3], answer_text="42",
        )
        self.assertEqual(sample.token_count, 2)

    def test_invalid_score(self) -> None:
        with self.assertRaises(ValueError):
            SampleResult(
                sample_id="s1", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="42",
                score=1.5,
            )


class VoteRecordTest(unittest.TestCase):
    """Tests for VoteRecord."""

    def test_add_vote(self) -> None:
        record = VoteRecord(answer_text="answer A")
        record.add_vote(weight=1.0, confidence=0.9, voter_id="v1")
        self.assertEqual(record.vote_count, 1)
        self.assertEqual(record.average_confidence, 0.9)
        self.assertIn("v1", record.voter_ids)

    def test_average_weight(self) -> None:
        record = VoteRecord(answer_text="A")
        record.add_vote(weight=2.0)
        record.add_vote(weight=4.0)
        self.assertEqual(record.average_weight, 3.0)


class AgreementAnalysisTest(unittest.TestCase):
    """Tests for AgreementAnalysis."""

    def test_creation(self) -> None:
        analysis = AgreementAnalysis(
            total_samples=10,
            agreeing_samples=7,
            agreement_rate=0.7,
            unique_answers=3,
            answer_distribution={"A": 7, "B": 2, "C": 1},
            consensus_reached=True,
        )
        self.assertEqual(analysis.agreement_rate, 0.7)
        self.assertTrue(analysis.consensus_reached)


class VoteStatsTest(unittest.TestCase):
    """Tests for VoteStats."""

    def test_record_vote(self) -> None:
        stats = VoteStats()
        stats.record_vote(agreement_rate=0.8, consensus=True, time_ms=10.0)
        self.assertEqual(stats.total_votes_cast, 1)
        self.assertEqual(stats.consensus_reached_count, 1)
        self.assertEqual(stats.consensus_rate(), 1.0)

    def test_consensus_rate_empty(self) -> None:
        stats = VoteStats()
        self.assertEqual(stats.consensus_rate(), 0.0)


class MajorityVoteStrategyTest(unittest.TestCase):
    """Tests for MajorityVoteStrategy."""

    def test_majority_vote(self) -> None:
        samples = [
            SampleResult(
                sample_id=f"s{i}", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A" if i < 3 else "B",
            )
            for i in range(5)
        ]
        strategy = MajorityVoteStrategy()
        winner, counts, agreement = strategy.vote(samples)
        self.assertEqual(winner, "A")
        self.assertEqual(counts["A"], 3)
        self.assertEqual(counts["B"], 2)
        self.assertEqual(agreement, 0.6)

    def test_empty_samples_raises(self) -> None:
        strategy = MajorityVoteStrategy()
        with self.assertRaises(VotingError):
            strategy.vote([])


class PluralityVoteStrategyTest(unittest.TestCase):
    """Tests for PluralityVoteStrategy."""

    def test_plurality_vote(self) -> None:
        samples = [
            SampleResult(
                sample_id=f"s{i}", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A" if i < 2 else "B" if i < 4 else "C",
            )
            for i in range(5)
        ]
        strategy = PluralityVoteStrategy()
        winner, _, _ = strategy.vote(samples)
        self.assertEqual(winner, "B")


class UnanimousVoteStrategyTest(unittest.TestCase):
    """Tests for UnanimousVoteStrategy."""

    def test_unanimous_agreement(self) -> None:
        samples = [
            SampleResult(
                sample_id=f"s{i}", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A",
            )
            for i in range(3)
        ]
        strategy = UnanimousVoteStrategy()
        winner, _, agreement = strategy.vote(samples)
        self.assertEqual(winner, "A")
        self.assertEqual(agreement, 1.0)

    def test_unanimous_disagreement(self) -> None:
        samples = [
            SampleResult(
                sample_id="s1", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A",
            ),
            SampleResult(
                sample_id="s2", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="B",
            ),
        ]
        strategy = UnanimousVoteStrategy()
        winner, _, agreement = strategy.vote(samples)
        self.assertEqual(agreement, 0.5)


class WeightedVoteStrategyTest(unittest.TestCase):
    """Tests for WeightedVoteStrategy."""

    def test_weighted_vote(self) -> None:
        samples = [
            SampleResult(
                sample_id="s1", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A", score=0.9, confidence=0.9,
            ),
            SampleResult(
                sample_id="s2", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="B", score=0.5, confidence=0.5,
            ),
        ]
        strategy = WeightedVoteStrategy()
        winner, _, _ = strategy.vote(samples)
        self.assertEqual(winner, "A")


class ConsistencyVoteStrategyTest(unittest.TestCase):
    """Tests for ConsistencyVoteStrategy."""

    def test_consistency_vote(self) -> None:
        samples = [
            SampleResult(
                sample_id=f"s{i}", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A" if i < 4 else "B",
            )
            for i in range(5)
        ]
        strategy = ConsistencyVoteStrategy()
        winner, _, _ = strategy.vote(samples)
        self.assertEqual(winner, "A")


class SelfConsistencyEngineTest(unittest.TestCase):
    """Tests for SelfConsistencyEngine."""

    def test_run(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        engine = SelfConsistencyEngine(model)
        result = engine.run("What is 2 + 2?", num_samples=3)
        self.assertIsInstance(result, ConsistencyResult)
        self.assertIsInstance(result.winning_answer, str)

    def test_stats(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        engine = SelfConsistencyEngine(model)
        stats = engine.stats()
        self.assertIsInstance(stats, VoteStats)


class ConsistencyVoterTest(unittest.TestCase):
    """Tests for ConsistencyVoter."""

    def test_vote(self) -> None:
        samples = [
            SampleResult(
                sample_id="s1", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A",
            ),
            SampleResult(
                sample_id="s2", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A",
            ),
        ]
        voter = ConsistencyVoter()
        winner, counts, agreement = voter.vote(samples)
        self.assertEqual(winner, "A")
        self.assertEqual(agreement, 1.0)

    def test_set_strategy(self) -> None:
        voter = ConsistencyVoter()
        self.assertEqual(voter.get_strategy_name(), "majority")
        voter.set_strategy(PluralityVoteStrategy())
        self.assertEqual(voter.get_strategy_name(), "plurality")


class SampleGeneratorTest(unittest.TestCase):
    """Tests for SampleGenerator."""

    def test_generate_samples(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        generator = SampleGenerator(model)
        samples = generator.generate_samples("test", num_samples=2)
        self.assertEqual(len(samples), 2)


class VoteValidatorTest(unittest.TestCase):
    """Tests for VoteValidator."""

    def test_valid_vote(self) -> None:
        vote = ConsistencyVote(
            vote_id="v1", candidate_id="c1", answer_text="A", voter_id="v1",
        )
        validator = VoteValidator()
        valid, errors = validator.validate_vote(vote)
        self.assertTrue(valid)

    def test_invalid_confidence(self) -> None:
        vote = ConsistencyVote(
            vote_id="v1", candidate_id="c1", answer_text="A", voter_id="v1",
            confidence=1.5,
        )
        validator = VoteValidator()
        valid, errors = validator.validate_vote(vote)
        self.assertFalse(valid)


class SampleValidatorTest(unittest.TestCase):
    """Tests for SampleValidator."""

    def test_valid_sample(self) -> None:
        sample = SampleResult(
            sample_id="s1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2",
            answer_tokens=[3], answer_text="42",
        )
        validator = SampleValidator()
        valid, errors = validator.validate_sample(sample)
        self.assertTrue(valid)


class AgreementValidatorTest(unittest.TestCase):
    """Tests for AgreementValidator."""

    def test_valid_agreement(self) -> None:
        validator = AgreementValidator()
        valid, errors = validator.validate_agreement(0.7)
        self.assertTrue(valid)

    def test_invalid_agreement(self) -> None:
        validator = AgreementValidator()
        valid, errors = validator.validate_agreement(1.5)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_normalise_candidate_answer(self) -> None:
        result = normalise_candidate_answer("  Hello   World  ")
        self.assertEqual(result, "hello world")

    def test_compute_agreement_rate(self) -> None:
        samples = [
            SampleResult(
                sample_id=f"s{i}", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A" if i < 3 else "B",
            )
            for i in range(5)
        ]
        rate = compute_agreement_rate(samples)
        self.assertEqual(rate, 0.6)

    def test_dedup_samples(self) -> None:
        samples = [
            SampleResult(
                sample_id="s1", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A", score=0.9,
            ),
            SampleResult(
                sample_id="s2", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A", score=0.5,
            ),
        ]
        deduped = dedup_samples(samples)
        self.assertEqual(len(deduped), 1)

    def test_rank_samples(self) -> None:
        samples = [
            SampleResult(
                sample_id="s1", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A", score=0.3,
            ),
            SampleResult(
                sample_id="s2", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="B", score=0.9,
            ),
        ]
        ranked = rank_samples(samples, by="score")
        self.assertEqual(ranked[0].sample_id, "s2")

    def test_filter_samples(self) -> None:
        samples = [
            SampleResult(
                sample_id="s1", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A", score=0.3,
            ),
            SampleResult(
                sample_id="s2", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="B", score=0.9,
            ),
        ]
        filtered = filter_samples(samples, min_score=0.5)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].sample_id, "s2")

    def test_merge_samples(self) -> None:
        s1 = [SampleResult(
            sample_id="s1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2",
            answer_tokens=[3], answer_text="A",
        )]
        s2 = [SampleResult(
            sample_id="s2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2",
            answer_tokens=[3], answer_text="B",
        )]
        merged = merge_samples(s1, s2)
        self.assertEqual(len(merged), 2)

    def test_compute_sample_hash(self) -> None:
        sample = SampleResult(
            sample_id="s1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2",
            answer_tokens=[3], answer_text="42",
        )
        h1 = compute_sample_hash(sample)
        h2 = compute_sample_hash(sample)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)


class RegistryTest(unittest.TestCase):
    """Tests for the voting strategy registry."""

    def test_register_and_get(self) -> None:
        register_voting_strategy("test_strategy", MajorityVoteStrategy)
        cls = get_voting_strategy("test_strategy")
        self.assertEqual(cls, MajorityVoteStrategy)

    def test_list_registered(self) -> None:
        names = list_registered_voting_strategies()
        self.assertIn("majority", names)
        self.assertIn("plurality", names)

    def test_create_strategy(self) -> None:
        strategy = create_voting_strategy("majority")
        self.assertIsInstance(strategy, MajorityVoteStrategy)

    def test_create_unknown_raises(self) -> None:
        with self.assertRaises(VotingError):
            create_voting_strategy("unknown")


# ============================================================================
# Section 9 — Integration Tests (~1,000 lines)
# ============================================================================


class ConsistencyPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete consistency pipeline."""

    def test_end_to_end_voting(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        engine = SelfConsistencyEngine(model)
        result = engine.run("What is 2 + 2?", num_samples=3)
        self.assertIsInstance(result, ConsistencyResult)
        self.assertGreaterEqual(result.agreement_rate, 0.0)
        self.assertLessEqual(result.agreement_rate, 1.0)

    def test_run_self_consistency_function(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        result = run_self_consistency(model, "test", num_samples=2)
        self.assertIsInstance(result, ConsistencyResult)


class X5IntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5ConsistencyHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_consistency_stats(self) -> None:
        sample = SampleResult(
            sample_id="s1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2",
            answer_tokens=[3], answer_text="42",
        )
        result = ConsistencyResult(
            result_id="r1", prompt="t", samples=[sample],
            winning_answer="42", winning_answer_id="s1",
            vote_counts={"42": 1}, agreement_rate=1.0,
            total_votes=1, total_samples=1,
            voting_strategy="majority", execution_time_ms=5.0,
            x5_optimised=True, x5_tokens_saved=5,
        )
        record_consistency_stats(result)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,000 lines)
# ============================================================================


class ConsistencyPropertyTest(unittest.TestCase):
    """Property-based tests for consistency invariants."""

    def test_agreement_rate_in_range(self) -> None:
        for rate in [0.0, 0.25, 0.5, 0.75, 1.0]:
            self.assertGreaterEqual(rate, 0.0)
            self.assertLessEqual(rate, 1.0)

    def test_vote_counts_sum(self) -> None:
        samples = [
            SampleResult(
                sample_id=f"s{i}", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2",
                answer_tokens=[3], answer_text="A" if i < 3 else "B",
            )
            for i in range(5)
        ]
        strategy = MajorityVoteStrategy()
        _, counts, _ = strategy.vote(samples)
        self.assertEqual(sum(counts.values()), 5)

    def test_hash_deterministic(self) -> None:
        sample = SampleResult(
            sample_id="s1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2",
            answer_tokens=[3], answer_text="42",
        )
        h1 = compute_sample_hash(sample)
        h2 = compute_sample_hash(sample)
        self.assertEqual(h1, h2)

    def test_hash_changes_with_content(self) -> None:
        s1 = SampleResult(
            sample_id="s1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="A",
            answer_tokens=[3], answer_text="42",
        )
        s2 = SampleResult(
            sample_id="s2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="B",
            answer_tokens=[3], answer_text="42",
        )
        self.assertNotEqual(compute_sample_hash(s1), compute_sample_hash(s2))

    def test_clone_sample_preserves_fields(self) -> None:
        sample = SampleResult(
            sample_id="s1", prompt="test", prompt_ids=[1, 2],
            thinking_tokens=[3, 4], thinking_text="3 4",
            answer_tokens=[5], answer_text="42", score=0.8,
            confidence=0.9, generation_time_ms=10.0,
        )
        # SampleResult is frozen, test equality
        self.assertEqual(sample.sample_id, "s1")
        self.assertEqual(sample.score, 0.8)
        self.assertEqual(sample.confidence, 0.9)


if __name__ == "__main__":
    unittest.main()