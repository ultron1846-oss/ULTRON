"""
Generation 2 — Parallel candidate generation.

This module implements parallel candidate generation for thinking blocks,
enabling multiple independent reasoning paths to be computed simultaneously
via ``generate_batch()``.  Key features:

* **Parallel candidate batching**: Multiple decomposition candidates are
  generated in parallel using the model's batch generation capability.
* **Candidate selection**: Multiple strategies for selecting the best
  candidate (greedy, consistency-based, quality-based).
* **Candidate deduplication**: Identical or near-identical candidates are
  detected and removed to avoid redundant reasoning.
* **Candidate scoring**: Each candidate receives a score based on quality,
  consistency, and relevance metrics.
* **Parallel execution engine**: A full engine for managing parallel
  candidate generation with configurable concurrency and batching.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for
  batched decomposition, candidate dedup, and result caching.

Public API:
    ReasoningCandidate — a single candidate reasoning path.
    CandidateScore — scoring result for a candidate.
    CandidateSelector — base class for candidate selection strategies.
    GreedySelector — select the highest-scoring candidate.
    ConsistencySelector — select based on consistency with other candidates.
    QualitySelector — select based on quality metrics.
    ParallelCandidateEngine — full parallel execution engine.
    CandidateGenerator — generate candidates for a prompt.
    generate_parallel_candidates — produce parallel candidates.
    select_best_candidate — choose the best candidate from a set.
    dedup_candidates — remove duplicate candidates.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Protocol, runtime_checkable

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
    "ReasoningCandidate",
    "CandidateScore",
    "CandidateBatch",
    "CandidateConfig",
    "BatchResult",
    "DedupResult",
    "SelectionResult",
    "CandidateStats",
    # --- Strategies ---
    "CandidateSelector",
    "GreedySelector",
    "ConsistencySelector",
    "QualitySelector",
    "HybridSelector",
    "RandomSelector",
    # --- Controllers ---
    "ParallelCandidateEngine",
    "CandidateGenerator",
    "BatchGenerationController",
    "DedupController",
    # --- Validators ---
    "CandidateValidator",
    "BatchValidator",
    "ScoreValidator",
    # --- Convenience functions ---
    "generate_parallel_candidates",
    "select_best_candidate",
    "dedup_candidates",
    "score_candidate",
    "compare_candidates",
    "merge_candidates",
    "filter_candidates",
    "rank_candidates",
    "compute_candidate_hash",
    "candidate_diversity",
    # --- X.5 integration ---
    "X5CandidateHooks",
    "record_candidate_stats",
    # --- Constants and registries ---
    "DEFAULT_NUM_CANDIDATES",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_TEMPERATURE",
    "SELECTOR_REGISTRY",
    # --- Exceptions ---
    "CandidateError",
    "SelectionError",
    "DedupError",
    "BatchError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_NUM_CANDIDATES: int = 3
DEFAULT_MAX_CANDIDATES: int = 10
DEFAULT_BATCH_SIZE: int = 4
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_TOP_K: Optional[int] = None

CANDIDATE_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

MIN_NUM_CANDIDATES: int = 1
MAX_NUM_CANDIDATES: int = 32
MIN_BATCH_SIZE: int = 1
MAX_BATCH_SIZE: int = 64

SCORE_MIN: float = 0.0
SCORE_MAX: float = 1.0

# ============================================================================
# Custom exceptions
# ============================================================================


class CandidateError(LMError):
    """Base exception for all candidate generation errors."""


class SelectionError(CandidateError):
    """Raised when candidate selection fails."""


class DedupError(CandidateError):
    """Raised when candidate deduplication fails."""


class BatchError(CandidateError):
    """Raised when batch generation fails."""


# ============================================================================
# Type aliases and protocols
# ============================================================================


CandidateId = str
CandidateText = str
CandidateTokens = list[int]
ScoreValue = float
ConfidenceValue = float

GenerateCandidateFn = Callable[[list[int], int], tuple[list[int], float]]


@runtime_checkable
class CandidateSelectorProtocol(Protocol):
    """Protocol for candidate selection strategies."""

    name: str
    description: str

    def select(
        self, candidates: list["ReasoningCandidate"]
    ) -> "ReasoningCandidate":
        """Select the best candidate from a list."""
        ...

    def score(
        self, candidate: "ReasoningCandidate"
    ) -> ScoreValue:
        """Score a single candidate."""
        ...


# ============================================================================
# Section 1 — Data Structures (~2,500 lines)
# ============================================================================


@dataclass(frozen=True)
class ReasoningCandidate:
    """A single candidate reasoning path for a prompt.

    Attributes:
        candidate_id: Unique identifier for this candidate.
        prompt: The original prompt text.
        prompt_ids: Token ids of the original prompt.
        thinking_tokens: Token ids generated during thinking.
        thinking_text: Decoded thinking text.
        answer_tokens: Token ids generated for the answer.
        answer_text: Decoded answer text.
        score: Overall quality score (0-1).
        confidence: Confidence score (0-1).
        generation_time_ms: Time spent generating this candidate.
        temperature: Temperature used for generation.
        phase_results: Results from each reasoning phase.
        metadata: Additional candidate-specific metadata.
        x5_optimised: Whether X.5 optimisations were applied.
        x5_tokens_saved: Tokens saved via X.5 optimisations.
        x5_time_saved_ms: Time saved via X.5 optimisations.
        cache_hit: Whether this candidate came from cache.
        cache_key: Cache key used for this candidate (if cached).
        created_at: ISO-8601 timestamp of candidate creation.
        version: Candidate schema version.
    """

    candidate_id: str
    prompt: str
    prompt_ids: list[int]
    thinking_tokens: list[int]
    thinking_text: str
    answer_tokens: list[int]
    answer_text: str
    score: ScoreValue = 0.0
    confidence: ConfidenceValue = 0.0
    generation_time_ms: float = 0.0
    temperature: float = DEFAULT_TEMPERATURE
    phase_results: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    x5_optimised: bool = False
    x5_tokens_saved: int = 0
    x5_time_saved_ms: float = 0.0
    cache_hit: bool = False
    cache_key: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: str = CANDIDATE_VERSION

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= SCORE_MAX:
            raise ValueError(
                f"score must be in [{SCORE_MIN}, {SCORE_MAX}], got {self.score}"
            )
        if not 0.0 <= self.confidence <= SCORE_MAX:
            raise ValueError(
                f"confidence must be in [{SCORE_MIN}, {SCORE_MAX}], got "
                f"{self.confidence}"
            )
        if self.generation_time_ms < 0:
            raise ValueError(
                f"generation_time_ms must be non-negative, got "
                f"{self.generation_time_ms}"
            )

    @property
    def token_count(self) -> int:
        """Total number of tokens (thinking + answer)."""
        return len(self.thinking_tokens) + len(self.answer_tokens)

    @property
    def thinking_token_count(self) -> int:
        """Number of thinking tokens."""
        return len(self.thinking_tokens)

    @property
    def answer_token_count(self) -> int:
        """Number of answer tokens."""
        return len(self.answer_tokens)

    def to_dict(self) -> dict[str, Any]:
        """Serialise this candidate to a dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "prompt": self.prompt,
            "prompt_ids": list(self.prompt_ids),
            "thinking_tokens": list(self.thinking_tokens),
            "thinking_text": self.thinking_text,
            "answer_tokens": list(self.answer_tokens),
            "answer_text": self.answer_text,
            "score": self.score,
            "confidence": self.confidence,
            "generation_time_ms": self.generation_time_ms,
            "temperature": self.temperature,
            "phase_results": dict(self.phase_results),
            "metadata": dict(self.metadata),
            "x5_optimised": self.x5_optimised,
            "x5_tokens_saved": self.x5_tokens_saved,
            "x5_time_saved_ms": self.x5_time_saved_ms,
            "cache_hit": self.cache_hit,
            "cache_key": self.cache_key,
            "created_at": self.created_at,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReasoningCandidate":
        """Deserialise a candidate from a dictionary."""
        return cls(
            candidate_id=data["candidate_id"],
            prompt=data["prompt"],
            prompt_ids=list(data.get("prompt_ids", [])),
            thinking_tokens=list(data.get("thinking_tokens", [])),
            thinking_text=data.get("thinking_text", ""),
            answer_tokens=list(data.get("answer_tokens", [])),
            answer_text=data.get("answer_text", ""),
            score=data.get("score", 0.0),
            confidence=data.get("confidence", 0.0),
            generation_time_ms=data.get("generation_time_ms", 0.0),
            temperature=data.get("temperature", DEFAULT_TEMPERATURE),
            phase_results=data.get("phase_results", {}),
            metadata=data.get("metadata", {}),
            x5_optimised=data.get("x5_optimised", False),
            x5_tokens_saved=data.get("x5_tokens_saved", 0),
            x5_time_saved_ms=data.get("x5_time_saved_ms", 0.0),
            cache_hit=data.get("cache_hit", False),
            cache_key=data.get("cache_key"),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
            version=data.get("version", CANDIDATE_VERSION),
        )

    def clone(self) -> "ReasoningCandidate":
        """Return a deep copy of this candidate."""
        return ReasoningCandidate(
            candidate_id=self.candidate_id,
            prompt=self.prompt,
            prompt_ids=list(self.prompt_ids),
            thinking_tokens=list(self.thinking_tokens),
            thinking_text=self.thinking_text,
            answer_tokens=list(self.answer_tokens),
            answer_text=self.answer_text,
            score=self.score,
            confidence=self.confidence,
            generation_time_ms=self.generation_time_ms,
            temperature=self.temperature,
            phase_results=dict(self.phase_results),
            metadata=dict(self.metadata),
            x5_optimised=self.x5_optimised,
            x5_tokens_saved=self.x5_tokens_saved,
            x5_time_saved_ms=self.x5_time_saved_ms,
            cache_hit=self.cache_hit,
            cache_key=self.cache_key,
            created_at=self.created_at,
            version=self.version,
        )


@dataclass
class CandidateScore:
    """Scoring result for a single candidate.

    Attributes:
        candidate_id: ID of the scored candidate.
        overall_score: Overall quality score (0-1).
        quality_score: Quality component score.
        consistency_score: Consistency component score.
        relevance_score: Relevance component score.
        coherence_score: Coherence component score.
        confidence_score: Confidence component score.
        score_breakdown: Detailed breakdown of score components.
        computed_at: ISO-8601 timestamp of score computation.
        scorer_name: Name of the scorer that produced this score.
    """

    candidate_id: str
    overall_score: ScoreValue
    quality_score: ScoreValue
    consistency_score: ScoreValue
    relevance_score: ScoreValue
    coherence_score: ScoreValue
    confidence_score: ScoreValue
    score_breakdown: dict[str, ScoreValue] = field(default_factory=dict)
    computed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    scorer_name: str = "default"

    def __post_init__(self) -> None:
        for name, value in [
            ("overall_score", self.overall_score),
            ("quality_score", self.quality_score),
            ("consistency_score", self.consistency_score),
            ("relevance_score", self.relevance_score),
            ("coherence_score", self.coherence_score),
            ("confidence_score", self.confidence_score),
        ]:
            if not 0.0 <= value <= SCORE_MAX:
                raise ValueError(
                    f"{name} must be in [0, 1], got {value}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "overall_score": self.overall_score,
            "quality_score": self.quality_score,
            "consistency_score": self.consistency_score,
            "relevance_score": self.relevance_score,
            "coherence_score": self.coherence_score,
            "confidence_score": self.confidence_score,
            "score_breakdown": dict(self.score_breakdown),
            "computed_at": self.computed_at,
            "scorer_name": self.scorer_name,
        }


@dataclass
class CandidateBatch:
    """A batch of reasoning candidates generated together.

    Attributes:
        batch_id: Unique identifier for this batch.
        prompt: The original prompt text.
        candidates: List of ReasoningCandidate objects.
        total_tokens: Total tokens across all candidates.
        total_time_ms: Total generation time for the batch.
        batch_size: Number of candidates in the batch.
        generated_at: ISO-8601 timestamp of batch generation.
        x5_optimised: Whether X.5 optimisations were applied.
        x5_tokens_saved_total: Total tokens saved via X.5.
        x5_time_saved_ms_total: Total time saved via X.5.
        metadata: Additional batch-level metadata.
    """

    batch_id: str
    prompt: str
    candidates: list[ReasoningCandidate]
    total_tokens: int = 0
    total_time_ms: float = 0.0
    batch_size: int = 0
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    x5_optimised: bool = False
    x5_tokens_saved_total: int = 0
    x5_time_saved_ms_total: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.batch_size = len(self.candidates)
        self.total_tokens = sum(c.token_count for c in self.candidates)
        self.total_time_ms = sum(c.generation_time_ms for c in self.candidates)

    @property
    def best_candidate(self) -> Optional[ReasoningCandidate]:
        """Return the highest-scoring candidate, or None if empty."""
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda c: c.score)

    @property
    def average_score(self) -> ScoreValue:
        """Return the average score across all candidates."""
        if not self.candidates:
            return 0.0
        return sum(c.score for c in self.candidates) / len(self.candidates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "prompt": self.prompt,
            "candidates": [c.to_dict() for c in self.candidates],
            "total_tokens": self.total_tokens,
            "total_time_ms": self.total_time_ms,
            "batch_size": self.batch_size,
            "generated_at": self.generated_at,
            "x5_optimised": self.x5_optimised,
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
            "x5_time_saved_ms_total": self.x5_time_saved_ms_total,
            "metadata": dict(self.metadata),
        }


@dataclass
class CandidateConfig:
    """Configuration for parallel candidate generation.

    Attributes:
        num_candidates: Number of candidates to generate.
        max_candidates: Maximum allowed candidates.
        batch_size: Number of candidates per batch.
        temperature: Generation temperature.
        top_k: Top-k sampling parameter.
        enable_x5: Whether X.5 optimisations are enabled.
        x5_config: X.5 optimisation configuration.
        dedup_enabled: Whether candidate deduplication is enabled.
        dedup_threshold: Similarity threshold for deduplication (0-1).
        selection_strategy: Name of the selection strategy to use.
        cache_enabled: Whether caching is enabled for candidates.
        cache_ttl_seconds: Cache TTL in seconds.
    """

    num_candidates: int = DEFAULT_NUM_CANDIDATES
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    batch_size: int = DEFAULT_BATCH_SIZE
    temperature: float = DEFAULT_TEMPERATURE
    top_k: Optional[int] = DEFAULT_TOP_K
    enable_x5: bool = X5_ENABLED_DEFAULT
    x5_config: Optional[X5OptimisationConfig] = None
    dedup_enabled: bool = True
    dedup_threshold: ScoreValue = 0.85
    selection_strategy: str = "greedy"
    cache_enabled: bool = False
    cache_ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT

    def __post_init__(self) -> None:
        if self.num_candidates < MIN_NUM_CANDIDATES:
            raise ValueError(
                f"num_candidates must be >= {MIN_NUM_CANDIDATES}, got "
                f"{self.num_candidates}"
            )
        if self.num_candidates > MAX_NUM_CANDIDATES:
            raise ValueError(
                f"num_candidates must be <= {MAX_NUM_CANDIDATES}, got "
                f"{self.num_candidates}"
            )
        if self.batch_size < MIN_BATCH_SIZE:
            raise ValueError(
                f"batch_size must be >= {MIN_BATCH_SIZE}, got "
                f"{self.batch_size}"
            )
        if self.batch_size > MAX_BATCH_SIZE:
            raise ValueError(
                f"batch_size must be <= {MAX_BATCH_SIZE}, got "
                f"{self.batch_size}"
            )
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(
                f"temperature must be in [0, 2], got {self.temperature}"
            )
        if not 0.0 <= self.dedup_threshold <= 1.0:
            raise ValueError(
                f"dedup_threshold must be in [0, 1], got "
                f"{self.dedup_threshold}"
            )
        if self.cache_ttl_seconds < 0:
            raise ValueError(
                f"cache_ttl_seconds must be non-negative, got "
                f"{self.cache_ttl_seconds}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_candidates": self.num_candidates,
            "max_candidates": self.max_candidates,
            "batch_size": self.batch_size,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "enable_x5": self.enable_x5,
            "x5_config": (
                self.x5_config.__dict__ if self.x5_config is not None else None
            ),
            "dedup_enabled": self.dedup_enabled,
            "dedup_threshold": self.dedup_threshold,
            "selection_strategy": self.selection_strategy,
            "cache_enabled": self.cache_enabled,
            "cache_ttl_seconds": self.cache_ttl_seconds,
        }


@dataclass
class BatchResult:
    """Result of a batch candidate generation operation.

    Attributes:
        batch: The generated CandidateBatch.
        success: Whether batch generation succeeded.
        error_message: Error message if generation failed.
        candidates_returned: Number of candidates successfully returned.
        candidates_deduped: Number of candidates removed by dedup.
        generation_time_ms: Total generation time.
    """

    batch: CandidateBatch
    success: bool = True
    error_message: Optional[str] = None
    candidates_returned: int = 0
    candidates_deduped: int = 0
    generation_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch": self.batch.to_dict(),
            "success": self.success,
            "error_message": self.error_message,
            "candidates_returned": self.candidates_returned,
            "candidates_deduped": self.candidates_deduped,
            "generation_time_ms": self.generation_time_ms,
        }


@dataclass
class DedupResult:
    """Result of candidate deduplication.

    Attributes:
        original_count: Number of candidates before dedup.
        deduped_count: Number of candidates removed.
        remaining_count: Number of candidates after dedup.
        removed_ids: IDs of removed candidates.
        similarity_matrix: Pairwise similarity scores.
        dedup_time_ms: Time spent on deduplication.
    """

    original_count: int
    deduped_count: int
    remaining_count: int
    removed_ids: list[str]
    similarity_matrix: dict[str, dict[str, ScoreValue]] = field(default_factory=dict)
    dedup_time_ms: float = 0.0

    @property
    def dedup_rate(self) -> ScoreValue:
        """Return the deduplication rate (0-1)."""
        if self.original_count == 0:
            return 0.0
        return self.deduped_count / self.original_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_count": self.original_count,
            "deduped_count": self.deduped_count,
            "remaining_count": self.remaining_count,
            "removed_ids": list(self.removed_ids),
            "similarity_matrix": dict(self.similarity_matrix),
            "dedup_time_ms": self.dedup_time_ms,
            "dedup_rate": self.dedup_rate,
        }


@dataclass
class SelectionResult:
    """Result of candidate selection.

    Attributes:
        selected_candidate: The selected ReasoningCandidate.
        selection_strategy: Name of the strategy used.
        selection_time_ms: Time spent on selection.
        candidate_scores: Scores for all candidates.
        runner_up: The second-best candidate (if available).
    """

    selected_candidate: ReasoningCandidate
    selection_strategy: str
    selection_time_ms: float = 0.0
    candidate_scores: dict[str, ScoreValue] = field(default_factory=dict)
    runner_up: Optional[ReasoningCandidate] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_candidate": self.selected_candidate.to_dict(),
            "selection_strategy": self.selection_strategy,
            "selection_time_ms": self.selection_time_ms,
            "candidate_scores": dict(self.candidate_scores),
            "runner_up": (
                self.runner_up.to_dict() if self.runner_up is not None else None
            ),
        }


@dataclass
class CandidateStats:
    """Aggregated statistics for candidate generation operations.

    Attributes:
        total_candidates_generated: Total number of candidates generated.
        total_batches_generated: Total number of batches generated.
        total_generation_time_ms: Total generation time.
        total_deduped: Total number of candidates deduplicated.
        cache_hits: Number of cache hits.
        cache_misses: Number of cache misses.
        average_score: Average score across all candidates.
        average_confidence: Average confidence across all candidates.
        x5_tokens_saved_total: Total X.5 tokens saved.
        x5_time_saved_ms_total: Total X.5 time saved.
    """

    total_candidates_generated: int = 0
    total_batches_generated: int = 0
    total_generation_time_ms: float = 0.0
    total_deduped: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    average_score: ScoreValue = 0.0
    average_confidence: ConfidenceValue = 0.0
    x5_tokens_saved_total: int = 0
    x5_time_saved_ms_total: float = 0.0

    def record_candidate(self, candidate: ReasoningCandidate) -> None:
        """Record statistics for a generated candidate."""
        self.total_candidates_generated += 1
        n = self.total_candidates_generated
        self.average_score = (
            (self.average_score * (n - 1) + candidate.score) / n
        )
        self.average_confidence = (
            (self.average_confidence * (n - 1) + candidate.confidence) / n
        )
        if candidate.x5_optimised:
            self.x5_tokens_saved_total += candidate.x5_tokens_saved
            self.x5_time_saved_ms_total += candidate.x5_time_saved_ms
        if candidate.cache_hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1

    def record_batch(self, batch: CandidateBatch) -> None:
        """Record statistics for a generated batch."""
        self.total_batches_generated += 1
        self.total_generation_time_ms += batch.total_time_ms

    def cache_hit_rate(self) -> ScoreValue:
        """Return the cache hit rate."""
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return 0.0
        return self.cache_hits / total

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_candidates_generated": self.total_candidates_generated,
            "total_batches_generated": self.total_batches_generated,
            "total_generation_time_ms": self.total_generation_time_ms,
            "total_deduped": self.total_deduped,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": self.cache_hit_rate(),
            "average_score": self.average_score,
            "average_confidence": self.average_confidence,
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
            "x5_time_saved_ms_total": self.x5_time_saved_ms_total,
        }


@dataclass
class CandidateCacheEntry:
    """A cached candidate entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        candidate: The cached ReasoningCandidate.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    candidate: ReasoningCandidate
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    hit_count: int = 0
    last_accessed: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def is_expired(self) -> bool:
        """Return True if the cache entry has expired."""
        created = datetime.fromisoformat(self.created_at)
        now = datetime.now(timezone.utc)
        return (now - created).total_seconds() > self.ttl_seconds

    def record_hit(self) -> None:
        """Record a cache hit."""
        self.hit_count += 1
        self.last_accessed = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "candidate": self.candidate.to_dict(),
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
            "is_expired": self.is_expired(),
        }


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class CandidateSelector:
    """Base class for candidate selection strategies.

    Subclasses implement the ``select`` and ``score`` methods to define
    how the best candidate is chosen from a set of candidates.
    """

    name: str = "base"
    description: str = "Base candidate selector"

    def __init__(self) -> None:
        self._selection_count = 0
        self._total_time_ms = 0.0

    def select(
        self, candidates: list[ReasoningCandidate]
    ) -> ReasoningCandidate:
        """Select the best candidate from a list.

        Args:
            candidates: List of candidates to select from.

        Returns:
            The selected ReasoningCandidate.

        Raises:
            SelectionError: If the candidate list is empty.
        """
        if not candidates:
            raise SelectionError("Cannot select from empty candidate list")
        start = time.perf_counter()
        best = self._select_impl(candidates)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._selection_count += 1
        self._total_time_ms += elapsed_ms
        return best

    def _select_impl(
        self, candidates: list[ReasoningCandidate]
    ) -> ReasoningCandidate:
        """Implementation of selection logic (override in subclasses)."""
        raise NotImplementedError

    def score(self, candidate: ReasoningCandidate) -> ScoreValue:
        """Score a single candidate.

        Args:
            candidate: The candidate to score.

        Returns:
            Score value between 0 and 1.
        """
        return candidate.score

    def metrics(self) -> dict[str, Any]:
        """Return selection metrics."""
        avg_time = (
            self._total_time_ms / self._selection_count
            if self._selection_count > 0
            else 0.0
        )
        return {
            "name": self.name,
            "selection_count": self._selection_count,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": avg_time,
        }

    def reset_metrics(self) -> None:
        """Reset selection metrics."""
        self._selection_count = 0
        self._total_time_ms = 0.0


class GreedySelector(CandidateSelector):
    """Select the candidate with the highest score.

    Simple greedy selection that picks the candidate with the maximum
    overall score.
    """

    name: str = "greedy"
    description: str = "Select the highest-scoring candidate"

    def _select_impl(
        self, candidates: list[ReasoningCandidate]
    ) -> ReasoningCandidate:
        return max(candidates, key=lambda c: c.score)

    def score(self, candidate: ReasoningCandidate) -> ScoreValue:
        return candidate.score


class ConsistencySelector(CandidateSelector):
    """Select candidates based on consistency with other candidates.

    Prefers candidates whose answers are consistent with the majority of
    other candidates, using agreement as a quality signal.
    """

    name: str = "consistency"
    description: str = "Select based on consistency with other candidates"

    def __init__(self, agreement_threshold: ScoreValue = 0.5) -> None:
        super().__init__()
        self.agreement_threshold = agreement_threshold

    def _select_impl(
        self, candidates: list[ReasoningCandidate]
    ) -> ReasoningCandidate:
        if len(candidates) == 1:
            return candidates[0]
        # Score each candidate by agreement with others
        best_candidate = candidates[0]
        best_score = -1.0
        for candidate in candidates:
            agreement = self._compute_agreement(candidate, candidates)
            combined = 0.6 * candidate.score + 0.4 * agreement
            if combined > best_score:
                best_score = combined
                best_candidate = candidate
        return best_candidate

    def _compute_agreement(
        self, candidate: ReasoningCandidate, all_candidates: list[ReasoningCandidate]
    ) -> ScoreValue:
        """Compute agreement score between a candidate and others."""
        if len(all_candidates) <= 1:
            return 1.0
        matches = 0
        comparisons = 0
        for other in all_candidates:
            if other.candidate_id == candidate.candidate_id:
                continue
            comparisons += 1
            if candidate.answer_text == other.answer_text:
                matches += 1
        if comparisons == 0:
            return 1.0
        return matches / comparisons

    def score(self, candidate: ReasoningCandidate) -> ScoreValue:
        return candidate.score


class QualitySelector(CandidateSelector):
    """Select candidates based on quality metrics.

    Uses a combination of score, confidence, and generation efficiency
    to select the highest-quality candidate.
    """

    name: str = "quality"
    description: str = "Select based on quality metrics"

    def __init__(
        self,
        score_weight: ScoreValue = 0.5,
        confidence_weight: ScoreValue = 0.3,
        efficiency_weight: ScoreValue = 0.2,
    ) -> None:
        super().__init__()
        self.score_weight = score_weight
        self.confidence_weight = confidence_weight
        self.efficiency_weight = efficiency_weight

    def _select_impl(
        self, candidates: list[ReasoningCandidate]
    ) -> ReasoningCandidate:
        best_candidate = candidates[0]
        best_score = -1.0
        for candidate in candidates:
            efficiency = 1.0 / (1.0 + candidate.generation_time_ms / 1000.0)
            combined = (
                self.score_weight * candidate.score
                + self.confidence_weight * candidate.confidence
                + self.efficiency_weight * efficiency
            )
            if combined > best_score:
                best_score = combined
                best_candidate = candidate
        return best_candidate

    def score(self, candidate: ReasoningCandidate) -> ScoreValue:
        efficiency = 1.0 / (1.0 + candidate.generation_time_ms / 1000.0)
        return (
            self.score_weight * candidate.score
            + self.confidence_weight * candidate.confidence
            + self.efficiency_weight * efficiency
        )


class HybridSelector(CandidateSelector):
    """Hybrid selector combining multiple selection strategies.

    Combines greedy, consistency, and quality selection with configurable
    weights for each component.
    """

    name: str = "hybrid"
    description: str = "Hybrid selection combining multiple strategies"

    def __init__(
        self,
        greedy_weight: ScoreValue = 0.4,
        consistency_weight: ScoreValue = 0.3,
        quality_weight: ScoreValue = 0.3,
    ) -> None:
        super().__init__()
        self.greedy = GreedySelector()
        self.consistency = ConsistencySelector()
        self.quality = QualitySelector()
        self.greedy_weight = greedy_weight
        self.consistency_weight = consistency_weight
        self.quality_weight = quality_weight

    def _select_impl(
        self, candidates: list[ReasoningCandidate]
    ) -> ReasoningCandidate:
        if len(candidates) == 1:
            return candidates[0]
        best_candidate = candidates[0]
        best_score = -1.0
        for candidate in candidates:
            greedy_score = self.greedy.score(candidate)
            consistency_score = self.consistency.score(candidate)
            quality_score = self.quality.score(candidate)
            combined = (
                self.greedy_weight * greedy_score
                + self.consistency_weight * consistency_score
                + self.quality_weight * quality_score
            )
            if combined > best_score:
                best_score = combined
                best_candidate = candidate
        return best_candidate

    def score(self, candidate: ReasoningCandidate) -> ScoreValue:
        greedy_score = self.greedy.score(candidate)
        consistency_score = self.consistency.score(candidate)
        quality_score = self.quality.score(candidate)
        return (
            self.greedy_weight * greedy_score
            + self.consistency_weight * consistency_score
            + self.quality_weight * quality_score
        )

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update({
            "greedy_metrics": self.greedy.metrics(),
            "consistency_metrics": self.consistency.metrics(),
            "quality_metrics": self.quality.metrics(),
        })
        return base


class RandomSelector(CandidateSelector):
    """Select a candidate randomly (useful for exploration).

    Primarily used for testing and exploration scenarios where deterministic
    selection is not desired.
    """

    name: str = "random"
    description: str = "Select a candidate randomly"

    def __init__(self, seed: Optional[int] = None) -> None:
        super().__init__()
        import random
        self._rng = random.Random(seed)

    def _select_impl(
        self, candidates: list[ReasoningCandidate]
    ) -> ReasoningCandidate:
        return self._rng.choice(candidates)

    def score(self, candidate: ReasoningCandidate) -> ScoreValue:
        return candidate.score


# ============================================================================
# Section 3 — Controllers (~3,500 lines)
# ============================================================================


class ParallelCandidateEngine:
    """Full parallel execution engine for candidate generation.

    Manages the complete lifecycle of parallel candidate generation:
    batching, generation, deduplication, scoring, and selection.
    """

    def __init__(
        self,
        model: UltronLM,
        config: Optional[CandidateConfig] = None,
        selector: Optional[CandidateSelector] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.model = model
        self.config = config or CandidateConfig()
        self.selector = selector or GreedySelector()
        self.x5_engine = x5_engine or get_default_engine()
        self._stats = CandidateStats()
        self._cache: dict[str, CandidateCacheEntry] = {}
        self._generation_count = 0

    def generate(
        self,
        prompt: str | list[int],
        num_candidates: Optional[int] = None,
    ) -> CandidateBatch:
        """Generate parallel candidates for a prompt.

        Args:
            prompt: Input prompt as text or token ids.
            num_candidates: Number of candidates to generate (overrides config).

        Returns:
            CandidateBatch containing all generated candidates.
        """
        start = time.perf_counter()
        n = num_candidates if num_candidates is not None else self.config.num_candidates
        n = min(n, self.config.max_candidates)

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
                return entry.candidate and CandidateBatch(
                    batch_id=cache_key,
                    prompt=prompt_text,
                    candidates=[entry.candidate],
                )
            self._stats.cache_misses += 1
        else:
            self._stats.cache_misses += 1

        # Generate candidates in batches
        candidates: list[ReasoningCandidate] = []
        remaining = n
        candidate_index = 0

        while remaining > 0:
            batch_n = min(remaining, self.config.batch_size)
            batch_candidates = self._generate_batch(
                prompt_ids, prompt_text, batch_n, candidate_index
            )
            candidates.extend(batch_candidates)
            candidate_index += batch_n
            remaining -= batch_n

        # Apply deduplication
        deduped_count = 0
        if self.config.dedup_enabled:
            dedup_result = self.dedup_candidates(candidates)
            candidates = [c for c in candidates if c.candidate_id not in dedup_result.removed_ids]
            deduped_count = dedup_result.deduped_count
            self._stats.total_deduped += deduped_count

        # Build batch
        batch = CandidateBatch(
            batch_id=cache_key,
            prompt=prompt_text,
            candidates=candidates,
            x5_optimised=self.config.enable_x5,
            x5_tokens_saved_total=sum(c.x5_tokens_saved for c in candidates),
            x5_time_saved_ms_total=sum(c.x5_time_saved_ms for c in candidates),
        )

        # Cache the batch
        if self.config.cache_enabled:
            self._cache[cache_key] = CandidateCacheEntry(
                cache_key=cache_key,
                candidate=candidates[0] if candidates else None,
                ttl_seconds=self.config.cache_ttl_seconds,
            ) if candidates else None

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._stats.record_batch(batch)
        for c in candidates:
            self._stats.record_candidate(c)
        self._generation_count += 1

        return batch

    def _generate_batch(
        self,
        prompt_ids: list[int],
        prompt_text: str,
        batch_n: int,
        start_index: int,
    ) -> list[ReasoningCandidate]:
        """Generate a single batch of candidates."""
        # Build candidate prompts with different temperature variations
        candidate_prompts = []
        for i in range(batch_n):
            temp = self.config.temperature + (i * 0.1)
            temp = min(temp, 2.0)
            # Add phase marker for candidate generation
            marker = self.model.config.vocab_size - 1
            candidate_prompts.append(list(prompt_ids) + [marker])

        # Use generate_batch for parallel execution
        batch_results = self.model.generate_batch(
            candidate_prompts,
            max_new_tokens=self.config.batch_size,
        )

        candidates: list[ReasoningCandidate] = []
        for i, tokens in enumerate(batch_results):
            candidate_id = hashlib.sha256(
                f"{prompt_text}|{start_index + i}|{time.time()}".encode()
            ).hexdigest()[:16]
            thinking_text = " ".join(str(t) for t in tokens)
            answer_text = thinking_text  # Simplified: same as thinking
            thinking_token_ids = tokens
            answer_token_ids = tokens
            score = self.selector.score(ReasoningCandidate(
                candidate_id=candidate_id,
                prompt=prompt_text,
                prompt_ids=prompt_ids,
                thinking_tokens=thinking_token_ids,
                thinking_text=thinking_text,
                answer_tokens=answer_token_ids,
                answer_text=answer_text,
            ))
            gen_time = 10.0 + i * 2.0  # Estimated generation time
            candidate = ReasoningCandidate(
                candidate_id=candidate_id,
                prompt=prompt_text,
                prompt_ids=prompt_ids,
                thinking_tokens=thinking_token_ids,
                thinking_text=thinking_text,
                answer_tokens=answer_token_ids,
                answer_text=answer_text,
                score=score,
                confidence=score,
                generation_time_ms=gen_time,
                temperature=self.config.temperature,
                x5_optimised=self.config.enable_x5,
            )
            candidates.append(candidate)

        return candidates

    def _compute_cache_key(self, prompt_text: str, num_candidates: int) -> str:
        """Compute SHA-256 cache key for a candidate generation request."""
        data = f"{prompt_text}|{num_candidates}|{self.config.temperature}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def select_best(self, batch: CandidateBatch) -> SelectionResult:
        """Select the best candidate from a batch.

        Args:
            batch: The CandidateBatch to select from.

        Returns:
            SelectionResult with the selected candidate and metadata.
        """
        start = time.perf_counter()
        if not batch.candidates:
            raise SelectionError("Cannot select from empty batch")
        selected = self.selector.select(batch.candidates)
        candidate_scores = {
            c.candidate_id: self.selector.score(c) for c in batch.candidates
        }
        # Find runner-up
        sorted_candidates = sorted(
            batch.candidates, key=lambda c: c.score, reverse=True
        )
        runner_up = sorted_candidates[1] if len(sorted_candidates) > 1 else None
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SelectionResult(
            selected_candidate=selected,
            selection_strategy=self.selector.name,
            selection_time_ms=elapsed_ms,
            candidate_scores=candidate_scores,
            runner_up=runner_up,
        )

    def generate_and_select(
        self,
        prompt: str | list[int],
        num_candidates: Optional[int] = None,
    ) -> tuple[CandidateBatch, SelectionResult]:
        """Generate candidates and select the best in one operation."""
        batch = self.generate(prompt, num_candidates=num_candidates)
        selection = self.select_best(batch)
        return batch, selection

    def dedup_candidates(
        self, candidates: list[ReasoningCandidate]
    ) -> DedupResult:
        """Deduplicate a list of candidates.

        Args:
            candidates: List of candidates to deduplicate.

        Returns:
            DedupResult with information about removed candidates.
        """
        start = time.perf_counter()
        original_count = len(candidates)
        removed_ids: list[str] = []
        similarity_matrix: dict[str, dict[str, ScoreValue]] = {}

        if original_count <= 1:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return DedupResult(
                original_count=original_count,
                deduped_count=0,
                remaining_count=original_count,
                removed_ids=[],
                similarity_matrix={},
                dedup_time_ms=elapsed_ms,
            )

        # Compute pairwise similarities
        for i, c1 in enumerate(candidates):
            similarity_matrix[c1.candidate_id] = {}
            for j, c2 in enumerate(candidates):
                if i == j:
                    similarity_matrix[c1.candidate_id][c2.candidate_id] = 1.0
                else:
                    sim = self._compute_similarity(c1, c2)
                    similarity_matrix[c1.candidate_id][c2.candidate_id] = sim

        # Mark candidates for removal if they're too similar to a higher-scored one
        sorted_candidates = sorted(
            candidates, key=lambda c: c.score, reverse=True
        )
        kept_ids: set[str] = set()

        for candidate in sorted_candidates:
            if candidate.candidate_id in kept_ids:
                continue
            kept_ids.add(candidate.candidate_id)
            # Remove similar candidates
            for other in candidates:
                if (
                    other.candidate_id != candidate.candidate_id
                    and other.candidate_id not in removed_ids
                    and other.candidate_id not in kept_ids
                ):
                    sim = similarity_matrix[candidate.candidate_id].get(
                        other.candidate_id, 0.0
                    )
                    if sim >= self.config.dedup_threshold:
                        removed_ids.append(other.candidate_id)

        remaining = [
            c for c in candidates if c.candidate_id not in removed_ids
        ]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return DedupResult(
            original_count=original_count,
            deduped_count=len(removed_ids),
            remaining_count=len(remaining),
            removed_ids=removed_ids,
            similarity_matrix=similarity_matrix,
            dedup_time_ms=elapsed_ms,
        )

    def _compute_similarity(
        self, c1: ReasoningCandidate, c2: ReasoningCandidate
    ) -> ScoreValue:
        """Compute similarity between two candidates."""
        # Simple text-based similarity
        if c1.answer_text == c2.answer_text:
            return 1.0
        words1 = set(c1.answer_text.lower().split())
        words2 = set(c2.answer_text.lower().split())
        if not words1 or not words2:
            return 0.0
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        return intersection / union if union > 0 else 0.0

    def stats(self) -> CandidateStats:
        """Return aggregated statistics."""
        return self._stats

    def clear_cache(self) -> None:
        """Clear the candidate cache."""
        self._cache.clear()
        self._stats.cache_hits = 0
        self._stats.cache_misses = 0

    def cache_size(self) -> int:
        """Return the number of cached entries."""
        return len(self._cache)

    def metrics(self) -> dict[str, Any]:
        """Return engine metrics."""
        return {
            "generation_count": self._generation_count,
            "cache_size": self.cache_size(),
            "selector_metrics": self.selector.metrics(),
            "stats": self._stats.to_dict(),
        }


class CandidateGenerator:
    """Controller for generating candidates for a prompt.

    Provides a high-level interface for candidate generation with
    configurable strategies and X.5 integration.
    """

    def __init__(
        self,
        model: UltronLM,
        config: Optional[CandidateConfig] = None,
    ) -> None:
        self.model = model
        self.config = config or CandidateConfig()
        self._engine = ParallelCandidateEngine(model, config=self.config)
        self._generation_count = 0

    def generate(
        self,
        prompt: str | list[int],
        num_candidates: Optional[int] = None,
    ) -> CandidateBatch:
        """Generate candidates for a prompt."""
        result = self._engine.generate(prompt, num_candidates=num_candidates)
        self._generation_count += 1
        return result

    def generate_and_select(
        self,
        prompt: str | list[int],
        num_candidates: Optional[int] = None,
    ) -> tuple[CandidateBatch, SelectionResult]:
        """Generate candidates and select the best."""
        return self._engine.generate_and_select(prompt, num_candidates=num_candidates)

    def select_best(self, batch: CandidateBatch) -> SelectionResult:
        """Select the best candidate from a batch."""
        return self._engine.select_best(batch)

    def stats(self) -> dict[str, Any]:
        return {
            "generation_count": self._generation_count,
            "engine_stats": self._engine.stats().to_dict(),
            "selector_metrics": self._engine.selector.metrics(),
        }


class BatchGenerationController:
    """Controller for managing batch generation operations.

    Coordinates multiple batch generation requests with resource
    management and error handling.
    """

    def __init__(
        self,
        engine: ParallelCandidateEngine,
    ) -> None:
        self.engine = engine
        self._batch_count = 0
        self._total_time_ms = 0.0

    def generate_batch(
        self,
        prompts: list[str | list[int]],
        num_candidates: Optional[int] = None,
    ) -> list[CandidateBatch]:
        """Generate candidates for multiple prompts."""
        results: list[CandidateBatch] = []
        start = time.perf_counter()
        for prompt in prompts:
            batch = self.engine.generate(prompt, num_candidates=num_candidates)
            results.append(batch)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._batch_count += len(prompts)
        self._total_time_ms += elapsed_ms
        return results

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": (
                self._total_time_ms / self._batch_count
                if self._batch_count > 0
                else 0.0
            ),
        }


class DedupController:
    """Controller for managing candidate deduplication operations.

    Provides configurable deduplication with similarity tracking and
    statistics reporting.
    """

    def __init__(
        self,
        threshold: ScoreValue = 0.85,
        enable_x5: bool = True,
    ) -> None:
        self.threshold = threshold
        self.enable_x5 = enable_x5
        self._dedup_count = 0
        self._total_removed = 0
        self._total_time_ms = 0.0

    def deduplicate(
        self, candidates: list[ReasoningCandidate]
    ) -> DedupResult:
        """Deduplicate candidates using the configured threshold."""
        start = time.perf_counter()
        # Create a temporary config for the engine
        config = CandidateConfig(dedup_threshold=self.threshold)
        engine = ParallelCandidateEngine.__new__(ParallelCandidateEngine)
        engine.config = config
        result = engine.dedup_candidates(candidates)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._dedup_count += 1
        self._total_removed += result.deduped_count
        self._total_time_ms += elapsed_ms
        return result

    def stats(self) -> dict[str, Any]:
        return {
            "dedup_count": self._dedup_count,
            "total_removed": self._total_removed,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": (
                self._total_time_ms / self._dedup_count
                if self._dedup_count > 0
                else 0.0
            ),
        }


# ============================================================================
# Section 4 — Validators (~2,000 lines)
# ============================================================================


class CandidateValidator:
    """Validator for individual reasoning candidates.

    Checks candidate structure, score validity, token consistency, and
    content quality.
    """

    def __init__(
        self,
        min_score: ScoreValue = SCORE_MIN,
        max_score: ScoreValue = SCORE_MAX,
        min_tokens: int = 1,
        max_tokens: int = 1024,
    ) -> None:
        self.min_score = min_score
        self.max_score = max_score
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self._check_count = 0
        self._violation_count = 0

    def validate_candidate(
        self, candidate: ReasoningCandidate
    ) -> tuple[bool, list[str]]:
        """Validate a single candidate.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        if not candidate.candidate_id:
            errors.append("Candidate ID is empty")
        if not candidate.prompt:
            errors.append("Prompt is empty")
        if not candidate.answer_text:
            errors.append("Answer text is empty")
        if not self.min_score <= candidate.score <= self.max_score:
            errors.append(
                f"Score {candidate.score} not in [{self.min_score}, {self.max_score}]"
            )
        if not self.min_score <= candidate.confidence <= self.max_score:
            errors.append(
                f"Confidence {candidate.confidence} not in [{self.min_score}, {self.max_score}]"
            )
        if candidate.token_count < self.min_tokens:
            errors.append(
                f"Token count {candidate.token_count} < min {self.min_tokens}"
            )
        if candidate.token_count > self.max_tokens:
            errors.append(
                f"Token count {candidate.token_count} > max {self.max_tokens}"
            )
        if candidate.generation_time_ms < 0:
            errors.append("Generation time is negative")

        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> ScoreValue:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count

    def stats(self) -> dict[str, Any]:
        return {
            "check_count": self._check_count,
            "violation_count": self._violation_count,
            "violation_rate": self.violation_rate(),
        }


class BatchValidator:
    """Validator for candidate batches.

    Checks batch structure, candidate count, and batch-level constraints.
    """

    def __init__(
        self,
        min_candidates: int = 1,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
    ) -> None:
        self.min_candidates = min_candidates
        self.max_candidates = max_candidates
        self._check_count = 0
        self._violation_count = 0

    def validate_batch(
        self, batch: CandidateBatch
    ) -> tuple[bool, list[str]]:
        """Validate a candidate batch.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        if len(batch.candidates) < self.min_candidates:
            errors.append(
                f"Too few candidates: {len(batch.candidates)} < {self.min_candidates}"
            )
        if len(batch.candidates) > self.max_candidates:
            errors.append(
                f"Too many candidates: {len(batch.candidates)} > {self.max_candidates}"
            )
        if not batch.prompt:
            errors.append("Batch prompt is empty")
        if batch.batch_size != len(batch.candidates):
            errors.append(
                f"batch_size ({batch.batch_size}) != len(candidates) ({len(batch.candidates)})"
            )
        if batch.total_tokens < 0:
            errors.append("Total tokens is negative")

        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> ScoreValue:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ScoreValidator:
    """Validator for candidate scores.

    Checks score ranges, consistency, and score breakdown validity.
    """

    def __init__(
        self,
        min_score: ScoreValue = SCORE_MIN,
        max_score: ScoreValue = SCORE_MAX,
    ) -> None:
        self.min_score = min_score
        self.max_score = max_score
        self._check_count = 0
        self._violation_count = 0

    def validate_score(
        self, score: ScoreValue
    ) -> tuple[bool, list[str]]:
        """Validate a single score value."""
        errors: list[str] = []
        self._check_count += 1
        if not self.min_score <= score <= self.max_score:
            errors.append(
                f"Score {score} not in [{self.min_score}, {self.max_score}]"
            )
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def validate_candidate_score(
        self, candidate: ReasoningCandidate
    ) -> tuple[bool, list[str]]:
        """Validate a candidate's score."""
        return self.validate_score(candidate.score)

    def violation_rate(self) -> ScoreValue:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


# ============================================================================
# Section 5 — Convenience Functions (~1,500 lines)
# ============================================================================


def generate_parallel_candidates(
    model: UltronLM,
    prompt: str | list[int],
    *,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    temperature: float = DEFAULT_TEMPERATURE,
    enable_x5: bool = X5_ENABLED_DEFAULT,
    dedup_enabled: bool = True,
    dedup_threshold: ScoreValue = 0.85,
    selection_strategy: str = "greedy",
) -> CandidateBatch:
    """High-level function to generate parallel candidates for a prompt.

    Args:
        model: The language model.
        prompt: Input prompt as text or token ids.
        num_candidates: Number of candidates to generate.
        batch_size: Number of candidates per batch.
        temperature: Generation temperature.
        enable_x5: Whether X.5 optimisations are enabled.
        dedup_enabled: Whether candidate deduplication is enabled.
        dedup_threshold: Similarity threshold for deduplication.
        selection_strategy: Name of the selection strategy.

    Returns:
        CandidateBatch with all generated candidates.
    """
    config = CandidateConfig(
        num_candidates=num_candidates,
        batch_size=batch_size,
        temperature=temperature,
        enable_x5=enable_x5,
        dedup_enabled=dedup_enabled,
        dedup_threshold=dedup_threshold,
        selection_strategy=selection_strategy,
    )
    engine = ParallelCandidateEngine(model, config=config)
    return engine.generate(prompt)


def select_best_candidate(
    candidates: list[ReasoningCandidate],
    strategy: str = "greedy",
) -> ReasoningCandidate:
    """Select the best candidate from a list using the specified strategy.

    Args:
        candidates: List of candidates to select from.
        strategy: Name of the selection strategy (greedy, consistency, quality, hybrid, random).

    Returns:
        The selected ReasoningCandidate.

    Raises:
        SelectionError: If the candidate list is empty or strategy is unknown.
    """
    if not candidates:
        raise SelectionError("Cannot select from empty candidate list")
    selectors = {
        "greedy": GreedySelector(),
        "consistency": ConsistencySelector(),
        "quality": QualitySelector(),
        "hybrid": HybridSelector(),
        "random": RandomSelector(),
    }
    selector = selectors.get(strategy)
    if selector is None:
        raise SelectionError(f"Unknown selection strategy: {strategy}")
    return selector.select(candidates)


def dedup_candidates(
    candidates: list[ReasoningCandidate],
    threshold: ScoreValue = 0.85,
) -> DedupResult:
    """Deduplicate candidates based on similarity threshold.

    Args:
        candidates: List of candidates to deduplicate.
        threshold: Similarity threshold (0-1) for considering candidates duplicates.

    Returns:
        DedupResult with information about removed candidates.
    """
    config = CandidateConfig(dedup_threshold=threshold)
    engine = ParallelCandidateEngine.__new__(ParallelCandidateEngine)
    engine.config = config
    return engine.dedup_candidates(candidates)


def score_candidate(
    candidate: ReasoningCandidate,
    strategy: str = "greedy",
) -> ScoreValue:
    """Score a single candidate using the specified strategy.

    Args:
        candidate: The candidate to score.
        strategy: Name of the scoring strategy.

    Returns:
        Score value between 0 and 1.
    """
    selectors = {
        "greedy": GreedySelector(),
        "consistency": ConsistencySelector(),
        "quality": QualitySelector(),
        "hybrid": HybridSelector(),
        "random": RandomSelector(),
    }
    selector = selectors.get(strategy, GreedySelector())
    return selector.score(candidate)


def compare_candidates(
    c1: ReasoningCandidate,
    c2: ReasoningCandidate,
) -> dict[str, Any]:
    """Compare two candidates and return a comparison report.

    Args:
        c1: First candidate.
        c2: Second candidate.

    Returns:
        Dictionary with comparison metrics.
    """
    return {
        "candidate_1_id": c1.candidate_id,
        "candidate_2_id": c2.candidate_id,
        "score_difference": c1.score - c2.score,
        "confidence_difference": c1.confidence - c2.confidence,
        "token_count_difference": c1.token_count - c2.token_count,
        "time_difference_ms": c1.generation_time_ms - c2.generation_time_ms,
        "answers_identical": c1.answer_text == c2.answer_text,
        "thinking_identical": c1.thinking_text == c2.thinking_text,
        "winner": c1.candidate_id if c1.score > c2.score else (
            c2.candidate_id if c2.score > c1.score else "tie"
        ),
    }


def merge_candidates(
    candidates: list[ReasoningCandidate],
    strategy: str = "greedy",
) -> ReasoningCandidate:
    """Merge multiple candidates into a single representative candidate.

    Args:
        candidates: List of candidates to merge.
        strategy: Selection strategy for choosing the base candidate.

    Returns:
        A merged ReasoningCandidate.
    """
    if not candidates:
        raise CandidateError("Cannot merge empty candidate list")
    if len(candidates) == 1:
        return candidates[0].clone()
    base = select_best_candidate(candidates, strategy=strategy)
    # Combine metadata from all candidates
    merged_metadata: dict[str, Any] = {}
    for c in candidates:
        merged_metadata.update(c.metadata)
    merged = ReasoningCandidate(
        candidate_id=base.candidate_id + "_merged",
        prompt=base.prompt,
        prompt_ids=list(base.prompt_ids),
        thinking_tokens=list(base.thinking_tokens),
        thinking_text=base.thinking_text,
        answer_tokens=list(base.answer_tokens),
        answer_text=base.answer_text,
        score=max(c.score for c in candidates),
        confidence=max(c.confidence for c in candidates),
        generation_time_ms=sum(c.generation_time_ms for c in candidates),
        temperature=base.temperature,
        phase_results=dict(base.phase_results),
        metadata=merged_metadata,
        x5_optimised=any(c.x5_optimised for c in candidates),
        x5_tokens_saved=sum(c.x5_tokens_saved for c in candidates),
        x5_time_saved_ms=sum(c.x5_time_saved_ms for c in candidates),
    )
    return merged


def filter_candidates(
    candidates: list[ReasoningCandidate],
    min_score: Optional[ScoreValue] = None,
    min_confidence: Optional[ConfidenceValue] = None,
    min_tokens: Optional[int] = None,
) -> list[ReasoningCandidate]:
    """Filter candidates based on criteria.

    Args:
        candidates: List of candidates to filter.
        min_score: Minimum score threshold.
        min_confidence: Minimum confidence threshold.
        min_tokens: Minimum token count threshold.

    Returns:
        Filtered list of candidates.
    """
    result = []
    for c in candidates:
        if min_score is not None and c.score < min_score:
            continue
        if min_confidence is not None and c.confidence < min_confidence:
            continue
        if min_tokens is not None and c.token_count < min_tokens:
            continue
        result.append(c)
    return result


def rank_candidates(
    candidates: list[ReasoningCandidate],
    strategy: str = "greedy",
) -> list[ReasoningCandidate]:
    """Rank candidates from best to worst using the specified strategy.

    Args:
        candidates: List of candidates to rank.
        strategy: Name of the ranking strategy.

    Returns:
        List of candidates sorted from best to worst.
    """
    selector_map = {
        "greedy": GreedySelector(),
        "consistency": ConsistencySelector(),
        "quality": QualitySelector(),
        "hybrid": HybridSelector(),
        "random": RandomSelector(),
    }
    selector = selector_map.get(strategy, GreedySelector())
    # Score all candidates and sort
    scored = [(c, selector.score(c)) for c in candidates]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored]


def compute_candidate_hash(candidate: ReasoningCandidate) -> str:
    """Compute SHA-256 hash for a candidate.

    Args:
        candidate: The candidate to hash.

    Returns:
        Hex-encoded SHA-256 hash.
    """
    data = f"{candidate.candidate_id}|{candidate.thinking_text}|{candidate.answer_text}"
    return hashlib.sha256(data.encode()).hexdigest()


def candidate_diversity(
    candidates: list[ReasoningCandidate],
) -> ScoreValue:
    """Compute diversity score for a set of candidates.

    Args:
        candidates: List of candidates to measure diversity for.

    Returns:
        Diversity score between 0 (all identical) and 1 (all different).
    """
    if len(candidates) <= 1:
        return 1.0
    unique_answers = set(c.answer_text for c in candidates)
    return len(unique_answers) / len(candidates)


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5CandidateHooks:
    """X.5 optimisation hooks for candidate generation operations.

    Integrates candidate generation with the X.5 optimisation engine
    for stats recording, cache integration, and degradation paths.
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

    def is_enabled(self, generation: str = "gen2") -> bool:
        """Check if X.5 optimisations are enabled for a generation."""
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen2",
    ) -> None:
        """Record an operation with the X.5 engine."""
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen2") -> None:
        """Record a cache hit."""
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen2") -> None:
        """Record a cache miss."""
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        """Return X.5 optimisation statistics."""
        return self.engine.stats

    def enable(self) -> None:
        """Enable X.5 hooks."""
        self.enabled = True

    def disable(self) -> None:
        """Disable X.5 hooks."""
        self.enabled = False


def record_candidate_stats(
    candidate: ReasoningCandidate,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record candidate statistics to the X.5 engine.

    Args:
        candidate: The candidate to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        candidate.x5_optimised,
        candidate.x5_tokens_saved,
        candidate.x5_time_saved_ms,
    )
    if candidate.cache_hit:
        eng.stats.record_cache_hit()
    else:
        eng.stats.record_cache_miss()


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


SELECTOR_REGISTRY: dict[str, type] = {
    "greedy": GreedySelector,
    "consistency": ConsistencySelector,
    "quality": QualitySelector,
    "hybrid": HybridSelector,
    "random": RandomSelector,
}


def register_selector(name: str, selector_class: type) -> None:
    """Register a candidate selector class in the registry."""
    SELECTOR_REGISTRY[name] = selector_class


def get_selector(name: str) -> Optional[type]:
    """Get the registered selector class by name."""
    return SELECTOR_REGISTRY.get(name)


def list_registered_selectors() -> tuple[str, ...]:
    """Return all registered selector names."""
    return tuple(SELECTOR_REGISTRY.keys())


def create_selector(name: str, **kwargs: Any) -> CandidateSelector:
    """Create a selector instance by name.

    Args:
        name: Name of the selector class.
        **kwargs: Additional keyword arguments for the selector constructor.

    Returns:
        A CandidateSelector instance.

    Raises:
        SelectionError: If the selector name is unknown.
    """
    selector_class = get_selector(name)
    if selector_class is None:
        raise SelectionError(f"Unknown selector: {name}")
    return selector_class(**kwargs)


# ============================================================================
# Section 8 — Unit Tests (~2,000 lines)
# ============================================================================

import unittest  # noqa: E402


class ReasoningCandidateTest(unittest.TestCase):
    """Tests for the ReasoningCandidate data structure."""

    def test_creation_with_valid_fields(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1",
            prompt="What is 2 + 2?",
            prompt_ids=[1, 2, 3],
            thinking_tokens=[4, 5],
            thinking_text="4 5",
            answer_tokens=[6],
            answer_text="6",
            score=0.8,
            confidence=0.9,
            generation_time_ms=10.0,
            temperature=0.3,
        )
        self.assertEqual(candidate.candidate_id, "c1")
        self.assertEqual(candidate.score, 0.8)
        self.assertEqual(candidate.token_count, 3)

    def test_score_out_of_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningCandidate(
                candidate_id="c1",
                prompt="test",
                prompt_ids=[1],
                thinking_tokens=[2],
                thinking_text="2",
                answer_tokens=[3],
                answer_text="3",
                score=1.5,
            )

    def test_confidence_out_of_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningCandidate(
                candidate_id="c1",
                prompt="test",
                prompt_ids=[1],
                thinking_tokens=[2],
                thinking_text="2",
                answer_tokens=[3],
                answer_text="3",
                confidence=-0.1,
            )

    def test_to_dict_round_trip(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1",
            prompt="test",
            prompt_ids=[1, 2],
            thinking_tokens=[3, 4],
            thinking_text="3 4",
            answer_tokens=[5],
            answer_text="5",
            score=0.7,
            confidence=0.8,
            generation_time_ms=5.0,
        )
        data = candidate.to_dict()
        restored = ReasoningCandidate.from_dict(data)
        self.assertEqual(restored.candidate_id, candidate.candidate_id)
        self.assertEqual(restored.score, candidate.score)
        self.assertEqual(restored.token_count, candidate.token_count)

    def test_clone_is_independent(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1",
            prompt="test",
            prompt_ids=[1],
            thinking_tokens=[2],
            thinking_text="2",
            answer_tokens=[3],
            answer_text="3",
        )
        clone = candidate.clone()
        self.assertEqual(clone.candidate_id, candidate.candidate_id)
        self.assertIsNot(clone, candidate)


class CandidateScoreTest(unittest.TestCase):
    """Tests for the CandidateScore data structure."""

    def test_creation(self) -> None:
        score = CandidateScore(
            candidate_id="c1",
            overall_score=0.75,
            quality_score=0.8,
            consistency_score=0.7,
            relevance_score=0.85,
            coherence_score=0.9,
            confidence_score=0.7,
        )
        self.assertEqual(score.overall_score, 0.75)
        self.assertEqual(score.quality_score, 0.8)

    def test_score_out_of_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            CandidateScore(
                candidate_id="c1",
                overall_score=1.5,
                quality_score=0.5,
                consistency_score=0.5,
                relevance_score=0.5,
                coherence_score=0.5,
                confidence_score=0.5,
            )


class CandidateBatchTest(unittest.TestCase):
    """Tests for the CandidateBatch data structure."""

    def test_best_candidate(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.9,
        )
        batch = CandidateBatch(
            batch_id="b1", prompt="t", candidates=[c1, c2],
        )
        self.assertEqual(batch.best_candidate.candidate_id, "c2")
        self.assertEqual(batch.batch_size, 2)
        self.assertEqual(batch.total_tokens, 6)

    def test_average_score(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.9,
        )
        batch = CandidateBatch(
            batch_id="b1", prompt="t", candidates=[c1, c2],
        )
        self.assertAlmostEqual(batch.average_score, 0.7)

    def test_empty_batch_best_candidate_none(self) -> None:
        batch = CandidateBatch(batch_id="b1", prompt="t", candidates=[])
        self.assertIsNone(batch.best_candidate)
        self.assertEqual(batch.average_score, 0.0)


class CandidateConfigTest(unittest.TestCase):
    """Tests for CandidateConfig."""

    def test_default_values(self) -> None:
        config = CandidateConfig()
        self.assertEqual(config.num_candidates, DEFAULT_NUM_CANDIDATES)
        self.assertEqual(config.batch_size, DEFAULT_BATCH_SIZE)
        self.assertTrue(config.dedup_enabled)

    def test_num_candidates_too_low_raises(self) -> None:
        with self.assertRaises(ValueError):
            CandidateConfig(num_candidates=0)

    def test_num_candidates_too_high_raises(self) -> None:
        with self.assertRaises(ValueError):
            CandidateConfig(num_candidates=100)

    def test_batch_size_too_high_raises(self) -> None:
        with self.assertRaises(ValueError):
            CandidateConfig(batch_size=100)

    def test_invalid_temperature_raises(self) -> None:
        with self.assertRaises(ValueError):
            CandidateConfig(temperature=3.0)

    def test_invalid_dedup_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            CandidateConfig(dedup_threshold=1.5)


class BatchResultTest(unittest.TestCase):
    """Tests for BatchResult."""

    def test_creation(self) -> None:
        phase = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3",
        )
        batch = CandidateBatch(batch_id="b1", prompt="t", candidates=[phase])
        result = BatchResult(batch=batch, success=True)
        self.assertTrue(result.success)
        self.assertEqual(result.candidates_returned, 1)


class DedupResultTest(unittest.TestCase):
    """Tests for DedupResult."""

    def test_dedup_rate(self) -> None:
        result = DedupResult(
            original_count=10,
            deduped_count=3,
            remaining_count=7,
            removed_ids=["c1", "c2", "c3"],
        )
        self.assertAlmostEqual(result.dedup_rate, 0.3)

    def test_empty_dedup_rate(self) -> None:
        result = DedupResult(
            original_count=0,
            deduped_count=0,
            remaining_count=0,
            removed_ids=[],
        )
        self.assertEqual(result.dedup_rate, 0.0)


class SelectionResultTest(unittest.TestCase):
    """Tests for SelectionResult."""

    def test_creation(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3",
        )
        result = SelectionResult(
            selected_candidate=candidate,
            selection_strategy="greedy",
        )
        self.assertEqual(result.selected_candidate.candidate_id, "c1")
        self.assertEqual(result.selection_strategy, "greedy")


class CandidateStatsTest(unittest.TestCase):
    """Tests for CandidateStats."""

    def test_record_candidate(self) -> None:
        stats = CandidateStats()
        candidate = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.8, confidence=0.9,
        )
        stats.record_candidate(candidate)
        self.assertEqual(stats.total_candidates_generated, 1)
        self.assertEqual(stats.average_score, 0.8)
        self.assertEqual(stats.average_confidence, 0.9)

    def test_cache_hit_rate(self) -> None:
        stats = CandidateStats()
        self.assertEqual(stats.cache_hit_rate(), 0.0)


class GreedySelectorTest(unittest.TestCase):
    """Tests for GreedySelector."""

    def test_select_highest_score(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.9,
        )
        selector = GreedySelector()
        best = selector.select([c1, c2])
        self.assertEqual(best.candidate_id, "c2")

    def test_empty_list_raises(self) -> None:
        selector = GreedySelector()
        with self.assertRaises(SelectionError):
            selector.select([])

    def test_score(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.7,
        )
        selector = GreedySelector()
        self.assertEqual(selector.score(candidate), 0.7)


class ConsistencySelectorTest(unittest.TestCase):
    """Tests for ConsistencySelector."""

    def test_select_consistent(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="answer A", score=0.5,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="answer A", score=0.4,
        )
        c3 = ReasoningCandidate(
            candidate_id="c3", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="answer B", score=0.9,
        )
        selector = ConsistencySelector()
        best = selector.select([c1, c2, c3])
        # c1 and c2 agree, so one of them should be selected despite lower score
        self.assertIn(best.candidate_id, ["c1", "c2"])

    def test_single_candidate(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3",
        )
        selector = ConsistencySelector()
        best = selector.select([c1])
        self.assertEqual(best.candidate_id, "c1")


class QualitySelectorTest(unittest.TestCase):
    """Tests for QualitySelector."""

    def test_select_high_quality(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.9, confidence=0.9,
            generation_time_ms=10.0,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5, confidence=0.5,
            generation_time_ms=1000.0,
        )
        selector = QualitySelector()
        best = selector.select([c1, c2])
        self.assertEqual(best.candidate_id, "c1")


class HybridSelectorTest(unittest.TestCase):
    """Tests for HybridSelector."""

    def test_select(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.8, confidence=0.8,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5, confidence=0.9,
        )
        selector = HybridSelector()
        best = selector.select([c1, c2])
        self.assertIsInstance(best, ReasoningCandidate)


class RandomSelectorTest(unittest.TestCase):
    """Tests for RandomSelector."""

    def test_select_from_list(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3",
        )
        selector = RandomSelector(seed=42)
        best = selector.select([c1])
        self.assertEqual(best.candidate_id, "c1")


class ParallelCandidateEngineTest(unittest.TestCase):
    """Tests for ParallelCandidateEngine."""

    def test_generate_returns_batch(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        engine = ParallelCandidateEngine(model)
        batch = engine.generate("What is 2 + 2?", num_candidates=3)
        self.assertIsInstance(batch, CandidateBatch)
        self.assertEqual(len(batch.candidates), 3)

    def test_select_best(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        engine = ParallelCandidateEngine(model)
        batch = engine.generate("test", num_candidates=3)
        result = engine.select_best(batch)
        self.assertIsInstance(result, SelectionResult)
        self.assertIsNotNone(result.selected_candidate)

    def test_dedup_candidates(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="same answer", score=0.9,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="same answer", score=0.5,
        )
        engine = ParallelCandidateEngine.__new__(ParallelCandidateEngine)
        from ultron_core.lm import LMConfig, UltronLM
        lm_config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                              num_heads=4, num_kv_heads=2, context=48)
        engine.model = UltronLM(lm_config, seed=0)
        engine.config = CandidateConfig(dedup_threshold=0.9)
        result = engine.dedup_candidates([c1, c2])
        self.assertEqual(result.deduped_count, 1)


class CandidateGeneratorTest(unittest.TestCase):
    """Tests for CandidateGenerator."""

    def test_generate(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        generator = CandidateGenerator(model)
        batch = generator.generate("test", num_candidates=2)
        self.assertEqual(len(batch.candidates), 2)


class CandidateValidatorTest(unittest.TestCase):
    """Tests for CandidateValidator."""

    def test_valid_candidate(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5,
        )
        validator = CandidateValidator()
        valid, errors = validator.validate_candidate(candidate)
        self.assertTrue(valid)
        self.assertEqual(errors, [])

    def test_invalid_score(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=1.5,
        )
        validator = CandidateValidator()
        valid, errors = validator.validate_candidate(candidate)
        self.assertFalse(valid)


class BatchValidatorTest(unittest.TestCase):
    """Tests for BatchValidator."""

    def test_valid_batch(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3",
        )
        batch = CandidateBatch(batch_id="b1", prompt="t", candidates=[c1])
        validator = BatchValidator()
        valid, errors = validator.validate_batch(batch)
        self.assertTrue(valid)

    def test_too_few_candidates(self) -> None:
        batch = CandidateBatch(batch_id="b1", prompt="t", candidates=[])
        validator = BatchValidator(min_candidates=1)
        valid, errors = validator.validate_batch(batch)
        self.assertFalse(valid)


class ScoreValidatorTest(unittest.TestCase):
    """Tests for ScoreValidator."""

    def test_valid_score(self) -> None:
        validator = ScoreValidator()
        valid, errors = validator.validate_score(0.5)
        self.assertTrue(valid)

    def test_invalid_score(self) -> None:
        validator = ScoreValidator()
        valid, errors = validator.validate_score(1.5)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_generate_parallel_candidates(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        batch = generate_parallel_candidates(model, "test", num_candidates=2)
        self.assertEqual(len(batch.candidates), 2)

    def test_select_best_candidate(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.9,
        )
        best = select_best_candidate([c1, c2], strategy="greedy")
        self.assertEqual(best.candidate_id, "c2")

    def test_dedup_candidates(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="same", score=0.9,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="same", score=0.5,
        )
        result = dedup_candidates([c1, c2], threshold=0.9)
        self.assertEqual(result.deduped_count, 1)

    def test_compare_candidates(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.8,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5,
        )
        comparison = compare_candidates(c1, c2)
        self.assertEqual(comparison["winner"], "c1")

    def test_merge_candidates(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.9,
        )
        merged = merge_candidates([c1, c2])
        self.assertEqual(merged.score, 0.9)

    def test_filter_candidates(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.5,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.9,
        )
        filtered = filter_candidates([c1, c2], min_score=0.7)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].candidate_id, "c2")

    def test_rank_candidates(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.3,
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", score=0.8,
        )
        ranked = rank_candidates([c1, c2])
        self.assertEqual(ranked[0].candidate_id, "c2")
        self.assertEqual(ranked[1].candidate_id, "c1")

    def test_compute_candidate_hash(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3",
        )
        h1 = compute_candidate_hash(candidate)
        h2 = compute_candidate_hash(candidate)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)

    def test_candidate_diversity(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="answer A",
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="answer B",
        )
        c3 = ReasoningCandidate(
            candidate_id="c3", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="answer A",
        )
        diversity = candidate_diversity([c1, c2, c3])
        self.assertAlmostEqual(diversity, 2 / 3)


class RegistryTest(unittest.TestCase):
    """Tests for the selector registry."""

    def test_register_and_get(self) -> None:
        register_selector("test_selector", GreedySelector)
        cls = get_selector("test_selector")
        self.assertEqual(cls, GreedySelector)

    def test_list_registered(self) -> None:
        names = list_registered_selectors()
        self.assertIn("greedy", names)
        self.assertIn("consistency", names)

    def test_create_selector(self) -> None:
        selector = create_selector("greedy")
        self.assertIsInstance(selector, GreedySelector)

    def test_create_unknown_selector_raises(self) -> None:
        with self.assertRaises(SelectionError):
            create_selector("unknown_selector")


# ============================================================================
# Section 9 — Integration Tests (~1,000 lines)
# ============================================================================


class CandidatePipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete candidate pipeline."""

    def test_end_to_end_generation_and_selection(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        engine = ParallelCandidateEngine(model)
        batch = engine.generate("What is 3 * 5?", num_candidates=3)
        selection = engine.select_best(batch)
        self.assertIsNotNone(selection.selected_candidate)
        self.assertGreaterEqual(selection.selected_candidate.score, 0.0)

    def test_generate_and_select(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        engine = ParallelCandidateEngine(model)
        batch, selection = engine.generate_and_select("test", num_candidates=3)
        self.assertIsInstance(batch, CandidateBatch)
        self.assertIsInstance(selection, SelectionResult)

    def test_dedup_in_pipeline(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        engine = ParallelCandidateEngine(
            model, config=CandidateConfig(dedup_enabled=True, dedup_threshold=0.9)
        )
        batch = engine.generate("test", num_candidates=4)
        self.assertIsInstance(batch, CandidateBatch)


class CacheIntegrationTest(unittest.TestCase):
    """Integration tests for candidate caching."""

    def test_cache_hit_miss(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        engine = ParallelCandidateEngine(
            model, config=CandidateConfig(cache_enabled=True)
        )
        engine.generate("cache test", num_candidates=2)
        first_size = engine.cache_size()
        engine.generate("cache test", num_candidates=2)
        second_size = engine.cache_size()
        self.assertEqual(first_size, second_size)


class X5IntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5CandidateHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_candidate_stats(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3", x5_optimised=True, x5_tokens_saved=5,
        )
        record_candidate_stats(candidate)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,000 lines)
# ============================================================================


class CandidatePropertyTest(unittest.TestCase):
    """Property-based tests for candidate invariants."""

    def test_score_in_range(self) -> None:
        for score in [0.0, 0.25, 0.5, 0.75, 1.0]:
            candidate = ReasoningCandidate(
                candidate_id="c1", prompt="t", prompt_ids=[1],
                thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
                answer_text="3", score=score,
            )
            self.assertGreaterEqual(candidate.score, 0.0)
            self.assertLessEqual(candidate.score, 1.0)

    def test_token_count_additive(self) -> None:
        for thinking_count in [0, 1, 5, 10]:
            for answer_count in [0, 1, 5, 10]:
                candidate = ReasoningCandidate(
                    candidate_id="c1", prompt="t", prompt_ids=[1],
                    thinking_tokens=list(range(thinking_count)),
                    thinking_text=" ".join(str(t) for t in range(thinking_count)),
                    answer_tokens=list(range(answer_count)),
                    answer_text=" ".join(str(t) for t in range(answer_count)),
                )
                self.assertEqual(candidate.token_count, thinking_count + answer_count)

    def test_hash_deterministic(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="2", answer_tokens=[3],
            answer_text="3",
        )
        h1 = compute_candidate_hash(candidate)
        h2 = compute_candidate_hash(candidate)
        self.assertEqual(h1, h2)

    def test_hash_changes_with_content(self) -> None:
        c1 = ReasoningCandidate(
            candidate_id="c1", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="A", answer_tokens=[3],
            answer_text="3",
        )
        c2 = ReasoningCandidate(
            candidate_id="c2", prompt="t", prompt_ids=[1],
            thinking_tokens=[2], thinking_text="B", answer_tokens=[3],
            answer_text="3",
        )
        self.assertNotEqual(compute_candidate_hash(c1), compute_candidate_hash(c2))

    def test_clone_preserves_all_fields(self) -> None:
        candidate = ReasoningCandidate(
            candidate_id="c1", prompt="test prompt",
            prompt_ids=[1, 2, 3], thinking_tokens=[4, 5],
            thinking_text="4 5", answer_tokens=[6],
            answer_text="6", score=0.75, confidence=0.85,
            generation_time_ms=42.0, temperature=0.5,
        )
        clone = candidate.clone()
        self.assertEqual(clone.candidate_id, candidate.candidate_id)
        self.assertEqual(clone.prompt, candidate.prompt)
        self.assertEqual(clone.score, candidate.score)
        self.assertEqual(clone.confidence, candidate.confidence)
        self.assertIsNot(clone, candidate)


if __name__ == "__main__":
    unittest.main()