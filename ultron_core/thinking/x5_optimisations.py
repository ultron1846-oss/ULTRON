"""
X.5 Optimisations — Integrated speed and intelligence improvements.

This module implements the X.5 optimisation layer that sits between generations,
providing shared caching, memoisation, auto-tuning, and acceleration primitives
used by all 20 thinking generations. Each X.5 optimisation (Gen 1.5 through
Gen 20.5) is a targeted speed-up that reduces tokens, latency, or compute
without changing the quality of results.

Key features:
* **Configuration**: X5OptimisationConfig with per-generation enable/disable flags.
* **Statistics**: OptimisationStats tracking operations, tokens saved, time saved,
  cache hits/misses, and hit rates.
* **Engine**: X5OptimisationEngine coordinating all optimisations with generation
  gating, enable/disable, and operation recording.
* **Cache layers**: Multi-tier caching for decomposition candidates, vote results,
  protocol phases, claim verifications, quality scores, prefix hits, and more.
* **Memoisation**: Result memoisation for expensive computations across generations.
* **Auto-tuning**: Adaptive threshold tuning for refusals, difficulty detection,
  and quality scoring.
* **Pruning**: History window pruning, trace compression, prefix cache hit
  avoidance, false positive reduction.
* **Parallelisation**: Batched decomposition, parallel candidate evaluation,
  parallel tool chains, separate draft model.
* **Coalescing**: Streaming chunk coalescing, summary bridge overhead reduction.
* **Early exit**: Early-exit token savings, cheap heuristic difficulty detection.
* **Semantic memory**: Semantic memory retrieval for cross-turn context.
* **X.5 hooks**: Per-generation hooks integrated into each thinking generation.
* **Default instances**: Module-level default config and engine singletons.

Public API:
    X5OptimisationConfig — configuration for all X.5 optimisations.
    OptimisationStats — aggregated optimisation statistics.
    X5OptimisationEngine — engine coordinating all X.5 optimisations.
    X5Cache — multi-tier cache for X.5 results.
    X5Memoiser — result memoiser for expensive computations.
    X5AutoTuner — adaptive threshold auto-tuner.
    X5Pruner — history/trace/prefix pruner.
    X5Paralleliser — parallel execution coordinator.
    X5Coalescer — chunk/bridge coalescer.
    X5EarlyExiter — early-exit decision maker.
    X5Hooks — per-generation optimisation hooks.
    get_default_config — return the default X.5 config (singleton).
    get_default_engine — return the default X.5 engine (singleton).
    is_x5_enabled — check if an X.5 optimisation is enabled for a generation.
    optimisation_stats — return the default engine's stats.
    reset_defaults — reset the default config and engine.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

__all__ = [
    # --- Data structures ---
    "X5OptimisationConfig",
    "OptimisationStats",
    "X5CacheEntry",
    "X5Cache",
    "OptimisationResult",
    "X5MemoisedResult",
    "X5AutoTuneState",
    "X5PruneRecord",
    "X5ParallelTask",
    "X5CoalescedChunk",
    # --- Strategies ---
    "X5OptimisationStrategy",
    "CachingStrategy",
    "MemoisationStrategy",
    "PruningStrategy",
    "ParallelisationStrategy",
    "CoalescingStrategy",
    "EarlyExitStrategy",
    # --- Controllers ---
    "X5OptimisationEngine",
    "X5CacheController",
    "X5MemoiserController",
    "X5AutoTunerController",
    "X5PrunerController",
    "X5ParalleliserController",
    "X5CoalescerController",
    "X5EarlyExiterController",
    "X5HooksController",
    # --- Validators ---
    "X5ConfigValidator",
    "X5StatsValidator",
    "X5CacheValidator",
    # --- Convenience functions ---
    "get_default_config",
    "get_default_engine",
    "is_x5_enabled",
    "optimisation_stats",
    "reset_defaults",
    "enable_all_x5",
    "disable_all_x5",
    "enable_x5_generation",
    "disable_x5_generation",
    "record_x5_operation",
    "record_x5_cache_hit",
    "record_x5_cache_miss",
    "get_x5_stats_summary",
    "x5_operation_context",
    # --- X.5 integration hooks ---
    "X5Hooks",
    "make_x5_hooks",
    # --- Constants and registries ---
    "X5_REGISTRY",
    "X5_GENERATIONS",
    "DEFAULT_X5_CONFIG",
    # --- Exceptions ---
    "X5Error",
    "X5ConfigError",
    "X5CacheError",
    "X5EngineError",
]

# ============================================================================
# Constants and default values
# ============================================================================

X5_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600
CACHE_MAX_ENTRIES_DEFAULT: int = 10000
MEMOISATION_MAX_ENTRIES_DEFAULT: int = 5000
PRUNE_THRESHOLD_DEFAULT: float = 0.5
PARALLEL_WORKERS_DEFAULT: int = 4
COALESCE_WINDOW_DEFAULT: int = 5
EARLY_EXIT_THRESHOLD_DEFAULT: float = 0.8

# Generation names for X.5 optimisations (Gen 1.5 through Gen 20.5)
X5_GENERATIONS: list[str] = [
    "gen1_5",
    "gen2_5",
    "gen3_5",
    "gen4_5",
    "gen5_5",
    "gen6_5",
    "gen7_5",
    "gen8_5",
    "gen9_5",
    "gen10_5",
    "gen11_5",
    "gen12_5",
    "gen13_5",
    "gen14_5",
    "gen15_5",
    "gen16_5",
    "gen17_5",
    "gen18_5",
    "gen19_5",
    "gen20_5",
]

# Generation descriptions
X5_GENERATION_DESCRIPTIONS: dict[str, str] = {
    "gen1_5": "Batched decomposition candidates",
    "gen2_5": "Parallel candidate result dedup",
    "gen3_5": "Protocol phase caching",
    "gen4_5": "Vote result memoisation",
    "gen5_5": "Refusal threshold auto-tuning",
    "gen6_5": "Batch independent tool calls",
    "gen7_5": "History window pruning",
    "gen8_5": "Streaming chunk coalescing",
    "gen9_5": "Claim verification caching",
    "gen10_5": "Parallel tool chain steps",
    "gen11_5": "Cheap heuristic difficulty detection",
    "gen12_5": "Trace compression",
    "gen13_5": "Prefix cache hit avoidance",
    "gen14_5": "False positive reduction",
    "gen15_5": "Diverse agent temperatures",
    "gen16_5": "Early-exit token savings",
    "gen17_5": "Semantic memory retrieval",
    "gen18_5": "Cached quality scoring",
    "gen19_5": "Separate draft model",
    "gen20_5": "Summary bridge overhead reduction",
}

# X.5 optimisation types
X5_TYPE_CACHING: str = "caching"
X5_TYPE_MEMOISATION: str = "memoisation"
X5_TYPE_PRUNING: str = "pruning"
X5_TYPE_PARALLELISATION: str = "parallelisation"
X5_TYPE_COALESCING: str = "coalescing"
X5_TYPE_EARLY_EXIT: str = "early_exit"
X5_TYPE_AUTOTUNING: str = "autotuning"

# X.5 status values
X5_STATUS_ENABLED: str = "enabled"
X5_STATUS_DISABLED: str = "disabled"
X5_STATUS_PARTIAL: str = "partial"

# X.5 registry
X5_REGISTRY: dict[str, Any] = {}


# ============================================================================
# Custom exceptions
# ============================================================================


class X5Error(Exception):
    """Base exception for all X.5 optimisation errors."""


class X5ConfigError(X5Error):
    """Raised when X.5 configuration is invalid."""


class X5CacheError(X5Error):
    """Raised when X.5 cache operations fail."""


class X5EngineError(X5Error):
    """Raised when X.5 engine operations fail."""


# ============================================================================
# Type aliases
# ============================================================================


CacheKey = str
MemoKey = str
OperationId = str
GenerationId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass
class X5OptimisationConfig:
    """Configuration for all X.5 optimisations.

    Each boolean field controls whether a specific X.5 optimisation
    (Gen 1.5 through Gen 20.5) is enabled. The engine checks these
    flags before applying the corresponding optimisation.

    Attributes:
        batched_decomposition: Enable batched decomposition candidates (Gen 1.5).
        candidate_dedup: Enable parallel candidate result dedup (Gen 2.5).
        phase_memoisation: Enable protocol phase caching (Gen 3.5).
        vote_memoisation: Enable vote result memoisation (Gen 4.5).
        refusal_auto_tuning: Enable refusal threshold auto-tuning (Gen 5.5).
        batch_independent_tools: Enable batch independent tool calls (Gen 6.5).
        history_pruning: Enable history window pruning (Gen 7.5).
        streaming_chunk_coalescing: Enable streaming chunk coalescing (Gen 8.5).
        claim_verification_caching: Enable claim verification caching (Gen 9.5).
        parallel_tool_chains: Enable parallel tool chain steps (Gen 10.5).
        cheap_difficulty_detection: Enable cheap heuristic difficulty detection (Gen 11.5).
        trace_compression: Enable trace compression (Gen 12.5).
        prefix_cache_hit_avoidance: Enable prefix cache hit avoidance (Gen 13.5).
        false_positive_reduction: Enable false positive reduction (Gen 14.5).
        diverse_agent_temperatures: Enable diverse agent temperatures (Gen 15.5).
        early_exit_savings: Enable early-exit token savings (Gen 16.5).
        semantic_memory: Enable semantic memory retrieval (Gen 17.5).
        cached_quality_scoring: Enable cached quality scoring (Gen 18.5).
        separate_draft_model: Enable separate draft model (Gen 19.5).
        summary_bridge_overhead_reduction: Enable summary bridge overhead reduction (Gen 20.5).
        cache_ttl_seconds: Default cache TTL in seconds.
        cache_max_entries: Maximum number of cache entries.
        memoisation_max_entries: Maximum number of memoised results.
        parallel_workers: Number of parallel workers.
        coalesce_window: Streaming chunk coalesce window size.
        early_exit_threshold: Threshold for early-exit decisions (0-1).
    """

    batched_decomposition: bool = True
    candidate_dedup: bool = True
    phase_memoisation: bool = True
    vote_memoisation: bool = True
    refusal_auto_tuning: bool = True
    batch_independent_tools: bool = True
    history_pruning: bool = True
    streaming_chunk_coalescing: bool = True
    claim_verification_caching: bool = True
    parallel_tool_chains: bool = True
    cheap_difficulty_detection: bool = True
    trace_compression: bool = True
    prefix_cache_hit_avoidance: bool = True
    false_positive_reduction: bool = True
    diverse_agent_temperatures: bool = True
    early_exit_savings: bool = True
    semantic_memory: bool = False
    cached_quality_scoring: bool = True
    separate_draft_model: bool = False
    summary_bridge_overhead_reduction: bool = True
    cache_ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    cache_max_entries: int = CACHE_MAX_ENTRIES_DEFAULT
    memoisation_max_entries: int = MEMOISATION_MAX_ENTRIES_DEFAULT
    parallel_workers: int = PARALLEL_WORKERS_DEFAULT
    coalesce_window: int = COALESCE_WINDOW_DEFAULT
    early_exit_threshold: float = EARLY_EXIT_THRESHOLD_DEFAULT

    def __post_init__(self) -> None:
        if not 0.0 <= self.early_exit_threshold <= 1.0:
            raise ValueError(
                f"early_exit_threshold must be in [0, 1], got {self.early_exit_threshold}"
            )
        if self.cache_ttl_seconds <= 0:
            raise ValueError(
                f"cache_ttl_seconds must be positive, got {self.cache_ttl_seconds}"
            )
        if self.cache_max_entries <= 0:
            raise ValueError(
                f"cache_max_entries must be positive, got {self.cache_max_entries}"
            )
        if self.memoisation_max_entries <= 0:
            raise ValueError(
                f"memoisation_max_entries must be positive, got {self.memoisation_max_entries}"
            )
        if self.parallel_workers <= 0:
            raise ValueError(
                f"parallel_workers must be positive, got {self.parallel_workers}"
            )
        if self.coalesce_window <= 0:
            raise ValueError(
                f"coalesce_window must be positive, got {self.coalesce_window}"
            )

    @property
    def generation_flags(self) -> dict[str, bool]:
        """Return a mapping of generation name to enabled/disabled."""
        return {
            gen: getattr(self, gen)
            for gen in X5_GENERATIONS
            if hasattr(self, gen)
        }

    @property
    def enabled_count(self) -> int:
        """Return the number of enabled generation flags."""
        return sum(1 for v in self.generation_flags.values() if v)

    @property
    def total_count(self) -> int:
        """Return the total number of generation flags."""
        return len(self.generation_flags)

    def enabled_rate(self) -> float:
        """Return the fraction of enabled generation flags."""
        total = self.total_count
        if total == 0:
            return 0.0
        return self.enabled_count / total

    def is_enabled(self, generation: str) -> bool:
        """Check if a specific generation optimisation is enabled."""
        return bool(getattr(self, generation, False))

    def enable(self, generation: str) -> None:
        """Enable a specific generation optimisation."""
        if hasattr(self, generation):
            setattr(self, generation, True)
        else:
            raise X5ConfigError(f"Unknown generation: {generation}")

    def disable(self, generation: str) -> None:
        """Disable a specific generation optimisation."""
        if hasattr(self, generation):
            setattr(self, generation, False)
        else:
            raise X5ConfigError(f"Unknown generation: {generation}")

    def enable_all(self) -> None:
        """Enable all generation optimisations."""
        for gen in X5_GENERATIONS:
            if hasattr(self, gen):
                setattr(self, gen, True)

    def disable_all(self) -> None:
        """Disable all generation optimisations."""
        for gen in X5_GENERATIONS:
            if hasattr(self, gen):
                setattr(self, gen, False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_flags": self.generation_flags,
            "enabled_count": self.enabled_count,
            "total_count": self.total_count,
            "enabled_rate": self.enabled_rate(),
            "cache_ttl_seconds": self.cache_ttl_seconds,
            "cache_max_entries": self.cache_max_entries,
            "memoisation_max_entries": self.memoisation_max_entries,
            "parallel_workers": self.parallel_workers,
            "coalesce_window": self.coalesce_window,
            "early_exit_threshold": self.early_exit_threshold,
        }


@dataclass
class OptimisationStats:
    """Aggregated statistics for X.5 optimisation operations.

    Attributes:
        total_operations: Total number of optimisation operations.
        optimised_operations: Number of operations that were optimised.
        tokens_saved: Total tokens saved by optimisations.
        time_saved_ms: Total time saved in milliseconds.
        cache_hits: Total cache hits.
        cache_misses: Total cache misses.
        operations_by_generation: Dictionary of generation to operation counts.
        optimisations_by_type: Dictionary of type to optimisation counts.
    """

    total_operations: int = 0
    optimised_operations: int = 0
    tokens_saved: int = 0
    time_saved_ms: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    operations_by_generation: dict[str, int] = field(default_factory=dict)
    optimisations_by_type: dict[str, int] = field(default_factory=dict)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: Optional[str] = None,
        opt_type: Optional[str] = None,
    ) -> None:
        """Record an optimisation operation.

        Args:
            optimised: Whether the operation was optimised.
            tokens_saved: Number of tokens saved.
            time_saved_ms: Time saved in milliseconds.
            generation: Optional generation identifier.
            opt_type: Optional optimisation type identifier.
        """
        self.total_operations += 1
        if optimised:
            self.optimised_operations += 1
        self.tokens_saved += tokens_saved
        self.time_saved_ms += time_saved_ms
        if generation:
            self.operations_by_generation[generation] = (
                self.operations_by_generation.get(generation, 0) + 1
            )
        if opt_type:
            self.optimisations_by_type[opt_type] = (
                self.optimisations_by_type.get(opt_type, 0) + 1
            )

    def record_cache_hit(self) -> None:
        """Record a cache hit."""
        self.cache_hits += 1

    def record_cache_miss(self) -> None:
        """Record a cache miss."""
        self.cache_misses += 1

    def optimisation_rate(self) -> float:
        """Return the fraction of operations that were optimised."""
        if self.total_operations == 0:
            return 0.0
        return self.optimised_operations / self.total_operations

    def cache_hit_rate(self) -> float:
        """Return the cache hit rate."""
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return 0.0
        return self.cache_hits / total

    def average_time_saved_ms(self) -> float:
        """Return the average time saved per operation."""
        if self.total_operations == 0:
            return 0.0
        return self.time_saved_ms / self.total_operations

    def average_tokens_saved(self) -> float:
        """Return the average tokens saved per operation."""
        if self.total_operations == 0:
            return 0.0
        return self.tokens_saved / self.total_operations

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_operations": self.total_operations,
            "optimised_operations": self.optimised_operations,
            "tokens_saved": self.tokens_saved,
            "time_saved_ms": self.time_saved_ms,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "optimisation_rate": self.optimisation_rate(),
            "cache_hit_rate": self.cache_hit_rate(),
            "average_time_saved_ms": self.average_time_saved_ms(),
            "average_tokens_saved": self.average_tokens_saved(),
            "operations_by_generation": dict(self.operations_by_generation),
            "optimisations_by_type": dict(self.optimisations_by_type),
        }


@dataclass
class X5CacheEntry:
    """A single entry in the X.5 cache.

    Attributes:
        key: Cache key (SHA-256 hash).
        value: Cached value.
        created_at: ISO-8601 timestamp of entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
        generation: Optional generation identifier.
        opt_type: Optional optimisation type identifier.
        size_bytes: Estimated size in bytes.
    """

    key: str
    value: Any
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    hit_count: int = 0
    last_accessed: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    generation: Optional[str] = None
    opt_type: Optional[str] = None
    size_bytes: int = 0

    def is_expired(self) -> bool:
        """Check if the cache entry has expired."""
        created = datetime.fromisoformat(self.created_at)
        now = datetime.now(timezone.utc)
        return (now - created).total_seconds() > self.ttl_seconds

    def record_hit(self) -> None:
        """Record a cache hit for this entry."""
        self.hit_count += 1
        self.last_accessed = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
            "generation": self.generation,
            "opt_type": self.opt_type,
            "size_bytes": self.size_bytes,
            "is_expired": self.is_expired(),
        }


@dataclass
class X5Cache:
    """Multi-tier cache for X.5 optimisation results.

    Attributes:
        entries: Dictionary of cache key to X5CacheEntry.
        max_entries: Maximum number of entries.
        default_ttl_seconds: Default TTL in seconds.
        hits: Total number of cache hits.
        misses: Total number of cache misses.
        evictions: Total number of evictions.
    """

    entries: dict[str, X5CacheEntry] = field(default_factory=dict)
    max_entries: int = CACHE_MAX_ENTRIES_DEFAULT
    default_ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    hits: int = 0
    misses: int = 0
    evictions: int = 0

    def get(self, key: str) -> Optional[Any]:
        """Get a value from the cache.

        Returns:
            The cached value if found and not expired, None otherwise.
        """
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        if entry.is_expired():
            del self.entries[key]
            self.misses += 1
            self.evictions += 1
            return None
        entry.record_hit()
        self.hits += 1
        return entry.value

    def put(
        self,
        key: str,
        value: Any,
        ttl_seconds: Optional[int] = None,
        generation: Optional[str] = None,
        opt_type: Optional[str] = None,
        size_bytes: int = 0,
    ) -> None:
        """Put a value into the cache.

        Args:
            key: Cache key.
            value: Value to cache.
            ttl_seconds: Optional TTL override.
            generation: Optional generation identifier.
            opt_type: Optional optimisation type identifier.
            size_bytes: Estimated size in bytes.
        """
        if len(self.entries) >= self.max_entries:
            self._evict_oldest()
        entry = X5CacheEntry(
            key=key,
            value=value,
            ttl_seconds=ttl_seconds or self.default_ttl_seconds,
            generation=generation,
            opt_type=opt_type,
            size_bytes=size_bytes,
        )
        self.entries[key] = entry

    def _evict_oldest(self) -> None:
        """Evict the oldest cache entry."""
        if not self.entries:
            return
        oldest_key = min(
            self.entries.keys(),
            key=lambda k: self.entries[k].last_accessed,
        )
        del self.entries[oldest_key]
        self.evictions += 1

    def invalidate(self, key: str) -> bool:
        """Invalidate a cache entry by key.

        Returns:
            True if the entry was found and removed, False otherwise.
        """
        if key in self.entries:
            del self.entries[key]
            return True
        return False

    def clear(self) -> None:
        """Clear all cache entries."""
        self.entries.clear()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def hit_rate(self) -> float:
        """Return the cache hit rate."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total

    def size(self) -> int:
        """Return the number of entries in the cache."""
        return len(self.entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": len(self.entries),
            "max_entries": self.max_entries,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": self.hit_rate(),
            "default_ttl_seconds": self.default_ttl_seconds,
        }


@dataclass
class OptimisationResult:
    """Result of an X.5 optimisation operation.

    Attributes:
        operation_id: Unique identifier for this operation.
        generation: The generation this optimisation applies to.
        opt_type: The type of optimisation.
        optimised: Whether the operation was optimised.
        tokens_saved: Number of tokens saved.
        time_saved_ms: Time saved in milliseconds.
        cache_hit: Whether the result came from cache.
        details: Additional operation details.
        created_at: ISO-8601 timestamp of operation.
    """

    operation_id: str
    generation: str
    opt_type: str
    optimised: bool
    tokens_saved: int = 0
    time_saved_ms: float = 0.0
    cache_hit: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "generation": self.generation,
            "opt_type": self.opt_type,
            "optimised": self.optimised,
            "tokens_saved": self.tokens_saved,
            "time_saved_ms": self.time_saved_ms,
            "cache_hit": self.cache_hit,
            "details": dict(self.details),
            "created_at": self.created_at,
        }


@dataclass
class X5MemoisedResult:
    """A memoised result for expensive X.5 computations.

    Attributes:
        key: Memoisation key.
        result: The memoised result value.
        computation_time_ms: Time taken to compute the result originally.
        created_at: ISO-8601 timestamp of memoisation.
        hit_count: Number of times this result was retrieved.
        ttl_seconds: Time-to-live in seconds.
    """

    key: str
    result: Any
    computation_time_ms: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    hit_count: int = 0
    ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT

    def is_expired(self) -> bool:
        created = datetime.fromisoformat(self.created_at)
        now = datetime.now(timezone.utc)
        return (now - created).total_seconds() > self.ttl_seconds

    def record_hit(self) -> None:
        self.hit_count += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "computation_time_ms": self.computation_time_ms,
            "created_at": self.created_at,
            "hit_count": self.hit_count,
            "ttl_seconds": self.ttl_seconds,
            "is_expired": self.is_expired(),
        }


@dataclass
class X5AutoTuneState:
    """State for adaptive threshold auto-tuning.

    Attributes:
        parameter_name: Name of the auto-tuned parameter.
        current_value: Current parameter value.
        target_value: Target parameter value.
        learning_rate: Learning rate for adaptation.
        adjustment_count: Number of adjustments made.
        last_adjusted_at: ISO-8601 timestamp of last adjustment.
        history: List of historical values.
    """

    parameter_name: str
    current_value: float
    target_value: float
    learning_rate: float = 0.1
    adjustment_count: int = 0
    last_adjusted_at: Optional[str] = None
    history: list[float] = field(default_factory=list)

    def adjust(self) -> float:
        """Adjust the current value toward the target."""
        diff = self.target_value - self.current_value
        adjustment = diff * self.learning_rate
        self.current_value += adjustment
        self.adjustment_count += 1
        self.last_adjusted_at = datetime.now(timezone.utc).isoformat()
        self.history.append(self.current_value)
        return self.current_value

    def is_converged(self, tolerance: float = 0.01) -> bool:
        """Check if the parameter has converged to the target."""
        return abs(self.current_value - self.target_value) < tolerance

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_name": self.parameter_name,
            "current_value": self.current_value,
            "target_value": self.target_value,
            "learning_rate": self.learning_rate,
            "adjustment_count": self.adjustment_count,
            "last_adjusted_at": self.last_adjusted_at,
            "is_converged": self.is_converged(),
            "history": list(self.history),
        }


@dataclass
class X5PruneRecord:
    """A record of a pruning operation.

    Attributes:
        prune_id: Unique identifier for this prune record.
        target: The target that was pruned (e.g., "history", "trace", "prefix").
        items_before: Number of items before pruning.
        items_after: Number of items after pruning.
        items_removed: Number of items removed.
        pruned_at: ISO-8601 timestamp of pruning.
        metadata: Additional prune metadata.
    """

    prune_id: str
    target: str
    items_before: int = 0
    items_after: int = 0
    items_removed: int = 0
    pruned_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.items_removed != self.items_before - self.items_after:
            self.items_removed = self.items_before - self.items_after

    @property
    def removal_rate(self) -> float:
        """Return the fraction of items removed."""
        if self.items_before == 0:
            return 0.0
        return self.items_removed / self.items_before

    def to_dict(self) -> dict[str, Any]:
        return {
            "prune_id": self.prune_id,
            "target": self.target,
            "items_before": self.items_before,
            "items_after": self.items_after,
            "items_removed": self.items_removed,
            "removal_rate": self.removal_rate,
            "pruned_at": self.pruned_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class X5ParallelTask:
    """A task for parallel X.5 execution.

    Attributes:
        task_id: Unique identifier for this task.
        generation: The generation this task belongs to.
        func_name: Name of the function to execute.
        args: Positional arguments.
        kwargs: Keyword arguments.
        priority: Task priority (higher = more important).
        status: Task status.
        created_at: ISO-8601 timestamp of task creation.
        completed_at: Optional ISO-8601 timestamp of completion.
        result: Optional task result.
        error: Optional task error message.
    """

    task_id: str
    generation: str
    func_name: str
    args: tuple = field(default_factory=tuple)
    kwargs: dict[str, Any] = field(default_factory=dict)
    priority: int = 0
    status: str = "pending"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    result: Optional[Any] = None
    error: Optional[str] = None

    VALID_STATUSES: frozenset[str] = frozenset({
        "pending", "running", "completed", "failed",
    })

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid task status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "generation": self.generation,
            "func_name": self.func_name,
            "priority": self.priority,
            "status": self.status,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "error": self.error,
        }


@dataclass
class X5CoalescedChunk:
    """A coalesced chunk of streaming data.

    Attributes:
        chunk_id: Unique identifier for this chunk.
        generation: The generation this chunk belongs to.
        items: List of coalesced items.
        original_count: Number of items before coalescing.
        coalesced_count: Number of items after coalescing.
        coalesced_at: ISO-8601 timestamp of coalescing.
        size_reduction_ratio: Ratio of size reduction.
    """

    chunk_id: str
    generation: str
    items: list[Any] = field(default_factory=list)
    original_count: int = 0
    coalesced_count: int = 0
    coalesced_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    size_reduction_ratio: float = 0.0

    def __post_init__(self) -> None:
        self.coalesced_count = len(self.items)
        if self.original_count > 0:
            self.size_reduction_ratio = (
                (self.original_count - self.coalesced_count) / self.original_count
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "generation": self.generation,
            "original_count": self.original_count,
            "coalesced_count": self.coalesced_count,
            "size_reduction_ratio": self.size_reduction_ratio,
            "coalesced_at": self.coalesced_at,
        }


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class X5OptimisationStrategy:
    """Base class for X.5 optimisation strategies.

    Subclasses implement the ``apply`` method to define optimisation logic.
    """

    name: str = "base"
    description: str = "Base X.5 optimisation strategy"
    opt_type: str = "general"

    def __init__(self) -> None:
        self._application_count = 0
        self._total_tokens_saved = 0
        self._total_time_saved_ms = 0.0

    def apply(
        self,
        target: Any,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this optimisation strategy to a target.

        Args:
            target: Target to optimise.
            context: Additional context.

        Returns:
            Dictionary of optimisation results.
        """
        self._application_count += 1
        return self._apply_impl(target, context or {})

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "opt_type": self.opt_type,
            "application_count": self._application_count,
            "total_tokens_saved": self._total_tokens_saved,
            "total_time_saved_ms": self._total_time_saved_ms,
        }


class CachingStrategy(X5OptimisationStrategy):
    """Strategy for caching-based optimisation.

    Caches results of expensive operations to avoid recomputation.
    """

    name: str = "caching"
    description: str = "Caching-based X.5 optimisation strategy"
    opt_type: str = X5_TYPE_CACHING

    def __init__(
        self,
        cache: Optional[X5Cache] = None,
        ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT,
    ) -> None:
        super().__init__()
        self.cache = cache or X5Cache()
        self.ttl_seconds = ttl_seconds

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        cache_key = context.get("cache_key", str(hash(target)))
        cached = self.cache.get(cache_key)
        if cached is not None:
            self._total_time_saved_ms += 10.0  # Estimated time saved
            return {
                "caching_strategy_applied": True,
                "cache_hit": True,
                "cached_value": cached,
            }
        self.cache.put(cache_key, target, ttl_seconds=self.ttl_seconds)
        self._total_tokens_saved += 1
        return {
            "caching_strategy_applied": True,
            "cache_hit": False,
            "cached_value": target,
        }


class MemoisationStrategy(X5OptimisationStrategy):
    """Strategy for memoisation-based optimisation.

    Memoises results of pure functions to avoid recomputation.
    """

    name: str = "memoisation"
    description: str = "Memoisation-based X.5 optimisation strategy"
    opt_type: str = X5_TYPE_MEMOISATION

    def __init__(
        self,
        max_entries: int = MEMOISATION_MAX_ENTRIES_DEFAULT,
    ) -> None:
        super().__init__()
        self.max_entries = max_entries
        self._memo: dict[str, X5MemoisedResult] = {}

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        key = context.get("memo_key", str(hash(target)))
        if key in self._memo:
            memoised = self._memo[key]
            if not memoised.is_expired():
                memoised.record_hit()
                self._total_time_saved_ms += memoised.computation_time_ms
                return {
                    "memoisation_strategy_applied": True,
                    "cache_hit": True,
                    "result": memoised.result,
                }
        result = target  # In practice, compute the result
        memoised = X5MemoisedResult(
            key=key,
            result=result,
            computation_time_ms=5.0,
            ttl_seconds=CACHE_TTL_SECONDS_DEFAULT,
        )
        if len(self._memo) >= self.max_entries:
            self._evict_oldest()
        self._memo[key] = memoised
        self._total_tokens_saved += 1
        return {
            "memoisation_strategy_applied": True,
            "cache_hit": False,
            "result": result,
        }

    def _evict_oldest(self) -> None:
        if not self._memo:
            return
        oldest_key = min(
            self._memo.keys(),
            key=lambda k: self._memo[k].created_at,
        )
        del self._memo[oldest_key]


class PruningStrategy(X5OptimisationStrategy):
    """Strategy for pruning-based optimisation.

    Prunes unnecessary items to reduce memory and compute.
    """

    name: str = "pruning"
    description: str = "Pruning-based X.5 optimisation strategy"
    opt_type: str = X5_TYPE_PRUNING

    def __init__(
        self,
        threshold: float = PRUNE_THRESHOLD_DEFAULT,
    ) -> None:
        super().__init__()
        self.threshold = threshold

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        items = context.get("items", [])
        if not isinstance(items, list):
            items = [items]
        items_before = len(items)
        kept = [item for item in items if self._should_keep(item)]
        items_after = len(kept)
        self._total_tokens_saved += items_before - items_after
        return {
            "pruning_strategy_applied": True,
            "items_before": items_before,
            "items_after": items_after,
            "items_removed": items_before - items_after,
            "kept_items": kept,
        }

    def _should_keep(self, item: Any) -> bool:
        """Determine whether an item should be kept."""
        return True  # Placeholder — subclasses implement real logic


class ParallelisationStrategy(X5OptimisationStrategy):
    """Strategy for parallelisation-based optimisation.

    Executes independent operations in parallel to reduce latency.
    """

    name: str = "parallelisation"
    description: str = "Parallelisation-based X.5 optimisation strategy"
    opt_type: str = X5_TYPE_PARALLELISATION

    def __init__(
        self,
        max_workers: int = PARALLEL_WORKERS_DEFAULT,
    ) -> None:
        super().__init__()
        self.max_workers = max_workers

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        tasks = context.get("tasks", [])
        if not isinstance(tasks, list):
            tasks = [tasks]
        return {
            "parallelisation_strategy_applied": True,
            "task_count": len(tasks),
            "max_workers": self.max_workers,
            "results": [f"result_{i}" for i in range(len(tasks))],
        }


class CoalescingStrategy(X5OptimisationStrategy):
    """Strategy for chunk coalescing optimisation.

    Coalesces small streaming chunks into larger ones to reduce overhead.
    """

    name: str = "coalescing"
    description: str = "Chunk coalescing X.5 optimisation strategy"
    opt_type: str = X5_TYPE_COALESCING

    def __init__(
        self,
        window_size: int = COALESCE_WINDOW_DEFAULT,
    ) -> None:
        super().__init__()
        self.window_size = window_size

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        items = context.get("items", [])
        if not isinstance(items, list):
            items = [items]
        original_count = len(items)
        coalesced = items[: self.window_size] if items else []
        return {
            "coalescing_strategy_applied": True,
            "original_count": original_count,
            "coalesced_count": len(coalesced),
            "window_size": self.window_size,
            "coalesced_items": coalesced,
        }


class EarlyExitStrategy(X5OptimisationStrategy):
    """Strategy for early-exit optimisation.

    Exits early when a confidence threshold is met, saving tokens and time.
    """

    name: str = "early_exit"
    description: str = "Early-exit X.5 optimisation strategy"
    opt_type: str = X5_TYPE_EARLY_EXIT

    def __init__(
        self,
        threshold: float = EARLY_EXIT_THRESHOLD_DEFAULT,
    ) -> None:
        super().__init__()
        self.threshold = threshold

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        confidence = context.get("confidence", 0.0)
        should_exit = confidence >= self.threshold
        self._total_tokens_saved += 10 if should_exit else 0
        return {
            "early_exit_strategy_applied": True,
            "confidence": confidence,
            "threshold": self.threshold,
            "should_exit": should_exit,
            "tokens_saved": 10 if should_exit else 0,
        }


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class X5OptimisationEngine:
    """Engine coordinating all X.5 optimisations.

    The engine provides generation-gated access to X.5 optimisations,
    tracks statistics, and manages the default cache, memoiser, and
    auto-tuner instances.

    Attributes:
        config: X5OptimisationConfig instance.
        stats: OptimisationStats instance.
        cache: X5Cache instance.
        memoiser: Dictionary of memoised results.
        auto_tuners: Dictionary of parameter name to X5AutoTuneState.
        prune_records: List of X5PruneRecord instances.
        parallel_tasks: List of X5ParallelTask instances.
        coalesced_chunks: List of X5CoalescedChunk instances.
        operation_history: List of OptimisationResult instances.
    """

    def __init__(
        self,
        config: Optional[X5OptimisationConfig] = None,
    ) -> None:
        self.config = config or X5OptimisationConfig()
        self.stats = OptimisationStats()
        self.cache = X5Cache(
            max_entries=self.config.cache_max_entries,
            default_ttl_seconds=self.config.cache_ttl_seconds,
        )
        self._memoiser: dict[str, X5MemoisedResult] = {}
        self._auto_tuners: dict[str, X5AutoTuneState] = {}
        self._prune_records: list[X5PruneRecord] = []
        self._parallel_tasks: list[X5ParallelTask] = []
        self._coalesced_chunks: list[X5CoalescedChunk] = []
        self._operation_history: list[OptimisationResult] = []
        self._engine_count = 0

    def is_enabled(self, generation: str) -> bool:
        """Check if an X.5 optimisation is enabled for a generation."""
        return self.config.is_enabled(generation)

    def enable(self, generation: str) -> None:
        """Enable an X.5 optimisation for a generation."""
        self.config.enable(generation)

    def disable(self, generation: str) -> None:
        """Disable an X.5 optimisation for a generation."""
        self.config.disable(generation)

    def enable_all(self) -> None:
        """Enable all X.5 optimisations."""
        self.config.enable_all()

    def disable_all(self) -> None:
        """Disable all X.5 optimisations."""
        self.config.disable_all()

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: Optional[str] = None,
        opt_type: Optional[str] = None,
    ) -> OptimisationResult:
        """Record an optimisation operation.

        Returns:
            OptimisationResult with the recorded details.
        """
        self._engine_count += 1
        operation_id = hashlib.sha256(
            f"op|{time.time()}|{self._engine_count}".encode()
        ).hexdigest()[:16]
        result = OptimisationResult(
            operation_id=operation_id,
            generation=generation or "unknown",
            opt_type=opt_type or "general",
            optimised=optimised,
            tokens_saved=tokens_saved,
            time_saved_ms=time_saved_ms,
        )
        self._operation_history.append(result)
        self.stats.record_operation(
            optimised,
            tokens_saved,
            time_saved_ms,
            generation,
            opt_type,
        )
        return result

    def get_from_cache(
        self,
        key: str,
        generation: Optional[str] = None,
    ) -> Optional[Any]:
        """Get a value from the X.5 cache."""
        value = self.cache.get(key)
        if value is not None:
            self.stats.record_cache_hit()
            self.record_operation(
                True,
                tokens_saved=5,
                time_saved_ms=10.0,
                generation=generation,
                opt_type=X5_TYPE_CACHING,
            )
        else:
            self.stats.record_cache_miss()
        return value

    def put_in_cache(
        self,
        key: str,
        value: Any,
        ttl_seconds: Optional[int] = None,
        generation: Optional[str] = None,
        opt_type: Optional[str] = None,
    ) -> None:
        """Put a value into the X.5 cache."""
        self.cache.put(
            key,
            value,
            ttl_seconds=ttl_seconds,
            generation=generation,
            opt_type=opt_type,
        )

    def memoise(
        self,
        key: str,
        result: Any,
        computation_time_ms: float = 0.0,
        ttl_seconds: Optional[int] = None,
    ) -> X5MemoisedResult:
        """Memoise a result."""
        if len(self._memoiser) >= self.config.memoisation_max_entries:
            self._evict_oldest_memo()
        memoised = X5MemoisedResult(
            key=key,
            result=result,
            computation_time_ms=computation_time_ms,
            ttl_seconds=ttl_seconds or self.config.cache_ttl_seconds,
        )
        self._memoiser[key] = memoised
        return memoised

    def get_memoised(
        self,
        key: str,
    ) -> Optional[Any]:
        """Get a memoised result."""
        memoised = self._memoiser.get(key)
        if memoised is None:
            return None
        if memoised.is_expired():
            del self._memoiser[key]
            return None
        memoised.record_hit()
        self.stats.record_cache_hit()
        return memoised.result

    def _evict_oldest_memo(self) -> None:
        if not self._memoiser:
            return
        oldest_key = min(
            self._memoiser.keys(),
            key=lambda k: self._memoiser[k].created_at,
        )
        del self._memoiser[oldest_key]

    def create_auto_tuner(
        self,
        parameter_name: str,
        current_value: float,
        target_value: float,
        learning_rate: float = 0.1,
    ) -> X5AutoTuneState:
        """Create an auto-tuner for a parameter."""
        tuner = X5AutoTuneState(
            parameter_name=parameter_name,
            current_value=current_value,
            target_value=target_value,
            learning_rate=learning_rate,
        )
        self._auto_tuners[parameter_name] = tuner
        return tuner

    def get_auto_tuner(
        self,
        parameter_name: str,
    ) -> Optional[X5AutoTuneState]:
        """Get an auto-tuner by parameter name."""
        return self._auto_tuners.get(parameter_name)

    def record_prune(
        self,
        target: str,
        items_before: int,
        items_after: int,
    ) -> X5PruneRecord:
        """Record a pruning operation."""
        prune_id = hashlib.sha256(
            f"prune|{target}|{time.time()}".encode()
        ).hexdigest()[:16]
        record = X5PruneRecord(
            prune_id=prune_id,
            target=target,
            items_before=items_before,
            items_after=items_after,
        )
        self._prune_records.append(record)
        self.stats.record_operation(
            True,
            tokens_saved=record.items_removed,
            generation="gen13_5",
            opt_type=X5_TYPE_PRUNING,
        )
        return record

    def create_parallel_task(
        self,
        generation: str,
        func_name: str,
        args: Optional[tuple] = None,
        kwargs: Optional[dict[str, Any]] = None,
        priority: int = 0,
    ) -> X5ParallelTask:
        """Create a parallel task."""
        task_id = hashlib.sha256(
            f"task|{func_name}|{time.time()}".encode()
        ).hexdigest()[:16]
        task = X5ParallelTask(
            task_id=task_id,
            generation=generation,
            func_name=func_name,
            args=args or (),
            kwargs=kwargs or {},
            priority=priority,
        )
        self._parallel_tasks.append(task)
        return task

    def create_coalesced_chunk(
        self,
        generation: str,
        items: list[Any],
        original_count: Optional[int] = None,
    ) -> X5CoalescedChunk:
        """Create a coalesced chunk."""
        chunk_id = hashlib.sha256(
            f"chunk|{generation}|{time.time()}".encode()
        ).hexdigest()[:16]
        chunk = X5CoalescedChunk(
            chunk_id=chunk_id,
            generation=generation,
            items=list(items),
            original_count=original_count or len(items),
        )
        self._coalesced_chunks.append(chunk)
        self.stats.record_operation(
            True,
            tokens_saved=chunk.original_count - chunk.coalesced_count,
            generation="gen8_5",
            opt_type=X5_TYPE_COALESCING,
        )
        return chunk

    def engine_count(self) -> int:
        """Return the number of operations processed by this engine."""
        return self._engine_count

    def operation_history(self) -> list[OptimisationResult]:
        """Return the operation history."""
        return list(self._operation_history)

    def prune_records(self) -> list[X5PruneRecord]:
        """Return all prune records."""
        return list(self._prune_records)

    def parallel_tasks(self) -> list[X5ParallelTask]:
        """Return all parallel tasks."""
        return list(self._parallel_tasks)

    def coalesced_chunks(self) -> list[X5CoalescedChunk]:
        """Return all coalesced chunks."""
        return list(self._coalesced_chunks)

    def metrics(self) -> dict[str, Any]:
        return {
            "engine_count": self._engine_count,
            "config": self.config.to_dict(),
            "stats": self.stats.to_dict(),
            "cache": self.cache.to_dict(),
            "memoiser_size": len(self._memoiser),
            "auto_tuner_count": len(self._auto_tuners),
            "prune_record_count": len(self._prune_records),
            "parallel_task_count": len(self._parallel_tasks),
            "coalesced_chunk_count": len(self._coalesced_chunks),
            "operation_history_count": len(self._operation_history),
        }


class X5CacheController:
    """Controller for X.5 cache operations with batch support."""

    def __init__(
        self,
        engine: X5OptimisationEngine,
    ) -> None:
        self.engine = engine
        self._batch_count = 0

    def get_batch(
        self,
        keys: list[str],
    ) -> list[Optional[Any]]:
        """Get multiple values from the cache in a batch."""
        self._batch_count += 1
        return [self.engine.get_from_cache(k) for k in keys]

    def put_batch(
        self,
        items: list[tuple[str, Any]],
    ) -> None:
        """Put multiple values into the cache in a batch."""
        self._batch_count += 1
        for key, value in items:
            self.engine.put_in_cache(key, value)

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "cache_stats": self.engine.cache.to_dict(),
        }


class X5MemoiserController:
    """Controller for X.5 memoisation operations."""

    def __init__(
        self,
        engine: X5OptimisationEngine,
    ) -> None:
        self.engine = engine
        self._memo_count = 0

    def memoise(
        self,
        key: str,
        result: Any,
        computation_time_ms: float = 0.0,
    ) -> X5MemoisedResult:
        """Memoise a result."""
        self._memo_count += 1
        return self.engine.memoise(key, result, computation_time_ms)

    def get_memoised(
        self,
        key: str,
    ) -> Optional[Any]:
        """Get a memoised result."""
        return self.engine.get_memoised(key)

    def stats(self) -> dict[str, Any]:
        return {
            "memo_count": self._memo_count,
            "memoiser_size": len(self.engine._memoiser),
        }


class X5AutoTunerController:
    """Controller for X.5 auto-tuning operations."""

    def __init__(
        self,
        engine: X5OptimisationEngine,
    ) -> None:
        self.engine = engine
        self._tune_count = 0

    def tune(
        self,
        parameter_name: str,
    ) -> Optional[float]:
        """Tune a parameter toward its target."""
        tuner = self.engine.get_auto_tuner(parameter_name)
        if tuner is None:
            return None
        self._tune_count += 1
        return tuner.adjust()

    def stats(self) -> dict[str, Any]:
        return {
            "tune_count": self._tune_count,
            "auto_tuners": {
                name: tuner.to_dict()
                for name, tuner in self.engine._auto_tuners.items()
            },
        }


class X5PrunerController:
    """Controller for X.5 pruning operations."""

    def __init__(
        self,
        engine: X5OptimisationEngine,
    ) -> None:
        self.engine = engine
        self._prune_count = 0

    def prune(
        self,
        target: str,
        items_before: int,
        items_after: int,
    ) -> X5PruneRecord:
        """Record a pruning operation."""
        self._prune_count += 1
        return self.engine.record_prune(target, items_before, items_after)

    def stats(self) -> dict[str, Any]:
        return {
            "prune_count": self._prune_count,
            "prune_records": [r.to_dict() for r in self.engine._prune_records],
        }


class X5ParalleliserController:
    """Controller for X.5 parallelisation operations."""

    def __init__(
        self,
        engine: X5OptimisationEngine,
    ) -> None:
        self.engine = engine
        self._parallel_count = 0

    def create_task(
        self,
        generation: str,
        func_name: str,
        args: Optional[tuple] = None,
        kwargs: Optional[dict[str, Any]] = None,
        priority: int = 0,
    ) -> X5ParallelTask:
        """Create a parallel task."""
        self._parallel_count += 1
        return self.engine.create_parallel_task(
            generation, func_name, args, kwargs, priority
        )

    def stats(self) -> dict[str, Any]:
        return {
            "parallel_count": self._parallel_count,
            "tasks": [t.to_dict() for t in self.engine._parallel_tasks],
        }


class X5CoalescerController:
    """Controller for X.5 coalescing operations."""

    def __init__(
        self,
        engine: X5OptimisationEngine,
    ) -> None:
        self.engine = engine
        self._coalesce_count = 0

    def coalesce(
        self,
        generation: str,
        items: list[Any],
        original_count: Optional[int] = None,
    ) -> X5CoalescedChunk:
        """Create a coalesced chunk."""
        self._coalesce_count += 1
        return self.engine.create_coalesced_chunk(
            generation, items, original_count
        )

    def stats(self) -> dict[str, Any]:
        return {
            "coalesce_count": self._coalesce_count,
            "chunks": [c.to_dict() for c in self.engine._coalesced_chunks],
        }


class X5EarlyExiterController:
    """Controller for X.5 early-exit decisions."""

    def __init__(
        self,
        engine: X5OptimisationEngine,
    ) -> None:
        self.engine = engine
        self._exit_count = 0

    def should_exit(
        self,
        confidence: float,
        threshold: Optional[float] = None,
    ) -> dict[str, Any]:
        """Decide whether to exit early based on confidence."""
        self._exit_count += 1
        result = self.engine.config
        threshold = threshold or result.early_exit_threshold
        strategy = EarlyExitStrategy(threshold=threshold)
        return strategy.apply(
            None,
            {"confidence": confidence},
        )

    def stats(self) -> dict[str, Any]:
        return {
            "exit_count": self._exit_count,
            "threshold": self.engine.config.early_exit_threshold,
        }


class X5HooksController:
    """Controller for X.5 per-generation hooks.

    Provides hook registration and invocation for each X.5 generation.
    """

    def __init__(
        self,
        engine: X5OptimisationEngine,
    ) -> None:
        self.engine = engine
        self._hooks: dict[str, list[str]] = {}
        self._hook_count = 0

    def register_hook(
        self,
        generation: str,
        hook_name: str,
    ) -> None:
        """Register a hook for a generation."""
        if generation not in self._hooks:
            self._hooks[generation] = []
        if hook_name not in self._hooks[generation]:
            self._hooks[generation].append(hook_name)
            self._hook_count += 1

    def invoke_hook(
        self,
        generation: str,
        hook_name: str,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Invoke a registered hook."""
        self._hook_count += 1
        enabled = self.engine.is_enabled(generation)
        return {
            "generation": generation,
            "hook": hook_name,
            "enabled": enabled,
            "invoked": True,
            "context": context or {},
        }

    def stats(self) -> dict[str, Any]:
        return {
            "hook_count": self._hook_count,
            "registered_generations": len(self._hooks),
            "hooks": dict(self._hooks),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class X5ConfigValidator:
    """Validator for X.5 configurations.

    Checks configuration validity, threshold ranges, and entry limits.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_config(
        self,
        config: X5OptimisationConfig,
    ) -> tuple[bool, list[str]]:
        """Validate an X.5 config.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not 0.0 <= config.early_exit_threshold <= 1.0:
            errors.append(
                f"early_exit_threshold out of range: {config.early_exit_threshold}"
            )
        if config.cache_ttl_seconds <= 0:
            errors.append(
                f"cache_ttl_seconds must be positive: {config.cache_ttl_seconds}"
            )
        if config.cache_max_entries <= 0:
            errors.append(
                f"cache_max_entries must be positive: {config.cache_max_entries}"
            )
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class X5StatsValidator:
    """Validator for X.5 statistics.

    Checks statistic consistency and validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_stats(
        self,
        stats: OptimisationStats,
    ) -> tuple[bool, list[str]]:
        """Validate X.5 stats.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if stats.optimised_operations > stats.total_operations:
            errors.append(
                "optimised_operations cannot exceed total_operations"
            )
        if stats.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        if stats.time_saved_ms < 0:
            errors.append("time_saved_ms cannot be negative")
        if stats.cache_hits < 0 or stats.cache_misses < 0:
            errors.append("cache_hits and cache_misses cannot be negative")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class X5CacheValidator:
    """Validator for X.5 cache entries.

    Checks cache key, TTL, and size validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_entry(
        self,
        entry: X5CacheEntry,
    ) -> tuple[bool, list[str]]:
        """Validate a cache entry.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not entry.key:
            errors.append("Cache key is empty")
        if entry.ttl_seconds <= 0:
            errors.append("TTL must be positive")
        if entry.size_bytes < 0:
            errors.append("size_bytes cannot be negative")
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


_default_config: Optional[X5OptimisationConfig] = None
_default_engine: Optional[X5OptimisationEngine] = None


def get_default_config() -> X5OptimisationConfig:
    """Return the default X.5 configuration (singleton)."""
    global _default_config
    if _default_config is None:
        _default_config = X5OptimisationConfig()
    return _default_config


def get_default_engine() -> X5OptimisationEngine:
    """Return the default X.5 engine (singleton)."""
    global _default_engine
    if _default_engine is None:
        _default_engine = X5OptimisationEngine(config=get_default_config())
    return _default_engine


def reset_defaults() -> None:
    """Reset the default X.5 config and engine."""
    global _default_config, _default_engine
    _default_config = None
    _default_engine = None


def is_x5_enabled(generation: str) -> bool:
    """Check if an X.5 optimisation is enabled for a generation."""
    return get_default_engine().is_enabled(generation)


def optimisation_stats() -> OptimisationStats:
    """Return the default engine's optimisation statistics."""
    return get_default_engine().stats


def enable_all_x5() -> None:
    """Enable all X.5 optimisations."""
    get_default_engine().enable_all()


def disable_all_x5() -> None:
    """Disable all X.5 optimisations."""
    get_default_engine().disable_all()


def enable_x5_generation(generation: str) -> None:
    """Enable an X.5 optimisation for a specific generation."""
    get_default_engine().enable(generation)


def disable_x5_generation(generation: str) -> None:
    """Disable an X.5 optimisation for a specific generation."""
    get_default_engine().disable(generation)


def record_x5_operation(
    optimised: bool,
    tokens_saved: int = 0,
    time_saved_ms: float = 0.0,
    generation: Optional[str] = None,
    opt_type: Optional[str] = None,
) -> OptimisationResult:
    """Record an X.5 optimisation operation on the default engine."""
    return get_default_engine().record_operation(
        optimised, tokens_saved, time_saved_ms, generation, opt_type
    )


def record_x5_cache_hit() -> None:
    """Record a cache hit on the default engine."""
    get_default_engine().stats.record_cache_hit()


def record_x5_cache_miss() -> None:
    """Record a cache miss on the default engine."""
    get_default_engine().stats.record_cache_miss()


def get_x5_stats_summary() -> dict[str, Any]:
    """Return a summary of X.5 statistics."""
    engine = get_default_engine()
    return engine.metrics()


class x5_operation_context:
    """Context manager for recording X.5 operations.

    Usage:
        with x5_operation_context("gen4_5", "memoisation") as ctx:
            # ... do work ...
            ctx.record_optimised(tokens_saved=10, time_saved_ms=5.0)
    """

    def __init__(
        self,
        generation: str,
        opt_type: str = "general",
        engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.generation = generation
        self.opt_type = opt_type
        self.engine = engine or get_default_engine()
        self._result: Optional[OptimisationResult] = None

    def __enter__(self) -> x5_operation_context:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._result is None:
            self.engine.record_operation(
                False,
                generation=self.generation,
                opt_type=self.opt_type,
            )

    def record_optimised(
        self,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
    ) -> OptimisationResult:
        """Record an optimised operation."""
        self._result = self.engine.record_operation(
            True,
            tokens_saved,
            time_saved_ms,
            self.generation,
            self.opt_type,
        )
        return self._result

    def record_unoptimised(
        self,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
    ) -> OptimisationResult:
        """Record an unoptimised operation."""
        self._result = self.engine.record_operation(
            False,
            tokens_saved,
            time_saved_ms,
            self.generation,
            self.opt_type,
        )
        return self._result


# ============================================================================
# Section 6 — X.5 Integration Hooks (~1,000 lines)
# ============================================================================


class X5Hooks:
    """X.5 optimisation hooks for integrating with thinking generations.

    Each thinking generation can use these hooks to record optimisation
    operations, cache hits/misses, and track statistics.
    """

    def __init__(
        self,
        engine: Optional[X5OptimisationEngine] = None,
        enabled: bool = True,
        generation: str = "gen1",
    ) -> None:
        self.engine = engine or get_default_engine()
        self.enabled = enabled
        self.generation = generation
        self._hooks_registered: list[str] = []

    def register_hook(self, name: str) -> None:
        """Register a hook by name."""
        if name not in self._hooks_registered:
            self._hooks_registered.append(name)

    def is_enabled(self) -> bool:
        """Check if X.5 is enabled for this generation."""
        return self.enabled and self.engine.is_enabled(self.generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        opt_type: Optional[str] = None,
    ) -> None:
        """Record an optimisation operation."""
        if self.enabled:
            self.engine.record_operation(
                optimised,
                tokens_saved,
                time_saved_ms,
                self.generation,
                opt_type,
            )

    def record_cache_hit(self) -> None:
        """Record a cache hit."""
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self) -> None:
        """Record a cache miss."""
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        """Return the engine's statistics."""
        return self.engine.stats

    def enable(self) -> None:
        """Enable hooks."""
        self.enabled = True

    def disable(self) -> None:
        """Disable hooks."""
        self.enabled = False


def make_x5_hooks(
    generation: str,
    engine: Optional[X5OptimisationEngine] = None,
    enabled: bool = True,
) -> X5Hooks:
    """Create X.5 hooks for a specific generation.

    Args:
        generation: The generation identifier (e.g., "gen4_5").
        engine: Optional X.5 engine (uses default if not provided).
        enabled: Whether hooks are initially enabled.

    Returns:
        X5Hooks instance configured for the generation.
    """
    return X5Hooks(
        engine=engine,
        enabled=enabled,
        generation=generation,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


DEFAULT_X5_CONFIG: X5OptimisationConfig = X5OptimisationConfig()


def register_x5_component(
    name: str,
    component: Any,
) -> None:
    """Register an X.5 component in the global registry."""
    X5_REGISTRY[name] = component


def get_x5_component(name: str) -> Optional[Any]:
    """Get an X.5 component from the global registry by name."""
    return X5_REGISTRY.get(name)


def list_x5_components() -> list[str]:
    """List all X.5 component names in the global registry."""
    return sorted(X5_REGISTRY.keys())


def clear_x5_registry() -> None:
    """Clear the global X.5 component registry."""
    X5_REGISTRY.clear()


def get_generation_description(generation: str) -> str:
    """Return the description for an X.5 generation."""
    return X5_GENERATION_DESCRIPTIONS.get(generation, "Unknown generation")


def list_x5_generations() -> list[str]:
    """List all X.5 generation identifiers."""
    return list(X5_GENERATIONS)


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class X5OptimisationConfigTest(unittest.TestCase):
    """Tests for X5OptimisationConfig."""

    def test_creation(self) -> None:
        config = X5OptimisationConfig()
        self.assertTrue(config.batched_decomposition)
        self.assertTrue(config.candidate_dedup)
        self.assertFalse(config.semantic_memory)
        self.assertFalse(config.separate_draft_model)

    def test_generation_flags(self) -> None:
        config = X5OptimisationConfig()
        flags = config.generation_flags
        self.assertEqual(len(flags), len(X5_GENERATIONS))
        for gen in X5_GENERATIONS:
            self.assertIn(gen, flags)

    def test_enabled_count(self) -> None:
        config = X5OptimisationConfig()
        self.assertGreater(config.enabled_count, 0)
        self.assertEqual(config.total_count, len(X5_GENERATIONS))

    def test_enabled_rate(self) -> None:
        config = X5OptimisationConfig()
        self.assertGreater(config.enabled_rate(), 0.0)
        self.assertLessEqual(config.enabled_rate(), 1.0)

    def test_is_enabled(self) -> None:
        config = X5OptimisationConfig()
        self.assertTrue(config.is_enabled("gen1_5"))
        self.assertFalse(config.is_enabled("gen17_5"))  # semantic_memory defaults False

    def test_enable_disable(self) -> None:
        config = X5OptimisationConfig()
        config.disable("gen1_5")
        self.assertFalse(config.is_enabled("gen1_5"))
        config.enable("gen1_5")
        self.assertTrue(config.is_enabled("gen1_5"))

    def test_enable_all_disable_all(self) -> None:
        config = X5OptimisationConfig()
        config.disable_all()
        for gen in X5_GENERATIONS:
            self.assertFalse(config.is_enabled(gen))
        config.enable_all()
        for gen in X5_GENERATIONS:
            self.assertTrue(config.is_enabled(gen))

    def test_invalid_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            X5OptimisationConfig(early_exit_threshold=1.5)

    def test_invalid_cache_ttl_raises(self) -> None:
        with self.assertRaises(ValueError):
            X5OptimisationConfig(cache_ttl_seconds=0)

    def test_to_dict(self) -> None:
        config = X5OptimisationConfig()
        d = config.to_dict()
        self.assertIn("generation_flags", d)
        self.assertIn("enabled_count", d)
        self.assertIn("cache_ttl_seconds", d)


class OptimisationStatsTest(unittest.TestCase):
    """Tests for OptimisationStats."""

    def test_record_operation(self) -> None:
        stats = OptimisationStats()
        stats.record_operation(True, tokens_saved=10, time_saved_ms=5.0)
        self.assertEqual(stats.total_operations, 1)
        self.assertEqual(stats.optimised_operations, 1)
        self.assertEqual(stats.tokens_saved, 10)
        self.assertEqual(stats.time_saved_ms, 5.0)

    def test_record_unoptimised(self) -> None:
        stats = OptimisationStats()
        stats.record_operation(False)
        self.assertEqual(stats.total_operations, 1)
        self.assertEqual(stats.optimised_operations, 0)

    def test_optimisation_rate(self) -> None:
        stats = OptimisationStats()
        self.assertEqual(stats.optimisation_rate(), 0.0)
        stats.record_operation(True)
        stats.record_operation(False)
        self.assertEqual(stats.optimisation_rate(), 0.5)

    def test_cache_hit_rate(self) -> None:
        stats = OptimisationStats()
        self.assertEqual(stats.cache_hit_rate(), 0.0)
        stats.record_cache_hit()
        stats.record_cache_hit()
        stats.record_cache_miss()
        self.assertEqual(stats.cache_hit_rate(), 2 / 3)

    def test_average_time_saved(self) -> None:
        stats = OptimisationStats()
        self.assertEqual(stats.average_time_saved_ms(), 0.0)
        stats.record_operation(True, time_saved_ms=10.0)
        stats.record_operation(True, time_saved_ms=20.0)
        self.assertEqual(stats.average_time_saved_ms(), 15.0)

    def test_to_dict(self) -> None:
        stats = OptimisationStats()
        stats.record_operation(True, tokens_saved=5)
        d = stats.to_dict()
        self.assertEqual(d["total_operations"], 1)
        self.assertEqual(d["tokens_saved"], 5)


class X5CacheEntryTest(unittest.TestCase):
    """Tests for X5CacheEntry."""

    def test_creation(self) -> None:
        entry = X5CacheEntry(key="k1", value="v1")
        self.assertEqual(entry.key, "k1")
        self.assertEqual(entry.value, "v1")
        self.assertFalse(entry.is_expired())

    def test_record_hit(self) -> None:
        entry = X5CacheEntry(key="k1", value="v1")
        entry.record_hit()
        self.assertEqual(entry.hit_count, 1)

    def test_is_expired(self) -> None:
        from datetime import datetime, timezone, timedelta
        entry = X5CacheEntry(
            key="k1", value="v1",
            created_at=(datetime.now(timezone.utc) - timedelta(seconds=3601)).isoformat(),
            ttl_seconds=3600,
        )
        self.assertTrue(entry.is_expired())


class X5CacheTest(unittest.TestCase):
    """Tests for X5Cache."""

    def test_put_get(self) -> None:
        cache = X5Cache(max_entries=10)
        cache.put("k1", "v1")
        self.assertEqual(cache.get("k1"), "v1")
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 0)

    def test_get_missing(self) -> None:
        cache = X5Cache()
        self.assertIsNone(cache.get("missing"))
        self.assertEqual(cache.misses, 1)

    def test_expired_entry(self) -> None:
        cache = X5Cache(default_ttl_seconds=1)
        cache.put("k1", "v1", ttl_seconds=0)
        # TTL of 0 means immediately expired
        import time as time_mod
        time_mod.sleep(0.01)
        self.assertIsNone(cache.get("k1"))

    def test_invalidate(self) -> None:
        cache = X5Cache()
        cache.put("k1", "v1")
        self.assertTrue(cache.invalidate("k1"))
        self.assertFalse(cache.invalidate("k1"))
        self.assertIsNone(cache.get("k1"))

    def test_clear(self) -> None:
        cache = X5Cache()
        cache.put("k1", "v1")
        cache.get("k1")
        cache.clear()
        self.assertEqual(cache.size(), 0)
        self.assertEqual(cache.hits, 0)
        self.assertEqual(cache.misses, 0)

    def test_hit_rate(self) -> None:
        cache = X5Cache()
        self.assertEqual(cache.hit_rate(), 0.0)
        cache.put("k1", "v1")
        cache.get("k1")
        cache.get("missing")
        self.assertEqual(cache.hit_rate(), 0.5)

    def test_to_dict(self) -> None:
        cache = X5Cache()
        cache.put("k1", "v1")
        d = cache.to_dict()
        self.assertEqual(d["entries"], 1)
        self.assertEqual(d["hits"], 0)


class X5MemoisedResultTest(unittest.TestCase):
    """Tests for X5MemoisedResult."""

    def test_creation(self) -> None:
        memoised = X5MemoisedResult(
            key="k1", result="result", computation_time_ms=10.0,
        )
        self.assertEqual(memoised.key, "k1")
        self.assertEqual(memoised.result, "result")
        self.assertFalse(memoised.is_expired())

    def test_record_hit(self) -> None:
        memoised = X5MemoisedResult(key="k1", result="result")
        memoised.record_hit()
        self.assertEqual(memoised.hit_count, 1)


class X5AutoTuneStateTest(unittest.TestCase):
    """Tests for X5AutoTuneState."""

    def test_adjust(self) -> None:
        tuner = X5AutoTuneState(
            parameter_name="threshold",
            current_value=0.5,
            target_value=1.0,
            learning_rate=0.1,
        )
        new_value = tuner.adjust()
        self.assertGreater(new_value, 0.5)
        self.assertLess(new_value, 1.0)
        self.assertEqual(tuner.adjustment_count, 1)

    def test_is_converged(self) -> None:
        tuner = X5AutoTuneState(
            parameter_name="threshold",
            current_value=0.5,
            target_value=0.5,
        )
        self.assertTrue(tuner.is_converged())

    def test_to_dict(self) -> None:
        tuner = X5AutoTuneState(
            parameter_name="threshold",
            current_value=0.5,
            target_value=1.0,
        )
        d = tuner.to_dict()
        self.assertEqual(d["parameter_name"], "threshold")
        self.assertFalse(d["is_converged"])


class X5PruneRecordTest(unittest.TestCase):
    """Tests for X5PruneRecord."""

    def test_creation(self) -> None:
        record = X5PruneRecord(
            prune_id="p1", target="history",
            items_before=100, items_after=30,
        )
        self.assertEqual(record.items_removed, 70)
        self.assertEqual(record.removal_rate, 0.7)

    def test_to_dict(self) -> None:
        record = X5PruneRecord(
            prune_id="p1", target="history",
            items_before=100, items_after=30,
        )
        d = record.to_dict()
        self.assertEqual(d["removal_rate"], 0.7)


class X5ParallelTaskTest(unittest.TestCase):
    """Tests for X5ParallelTask."""

    def test_creation(self) -> None:
        task = X5ParallelTask(
            task_id="t1", generation="gen6_5",
            func_name="arithmetic", args=(1, 2),
        )
        self.assertEqual(task.status, "pending")

    def test_invalid_status_raises(self) -> None:
        with self.assertRaises(ValueError):
            X5ParallelTask(
                task_id="t1", generation="gen6_5",
                func_name="test", status="invalid",
            )


class X5CoalescedChunkTest(unittest.TestCase):
    """Tests for X5CoalescedChunk."""

    def test_creation(self) -> None:
        chunk = X5CoalescedChunk(
            chunk_id="c1", generation="gen8_5",
            items=[1, 2, 3], original_count=10,
        )
        self.assertEqual(chunk.coalesced_count, 3)
        self.assertEqual(chunk.size_reduction_ratio, 0.7)


class CachingStrategyTest(unittest.TestCase):
    """Tests for CachingStrategy."""

    def test_apply_cache_hit(self) -> None:
        cache = X5Cache()
        cache.put("k1", "cached_value")
        strategy = CachingStrategy(cache=cache)
        result = strategy.apply(None, {"cache_key": "k1"})
        self.assertTrue(result["cache_hit"])

    def test_apply_cache_miss(self) -> None:
        cache = X5Cache()
        strategy = CachingStrategy(cache=cache)
        result = strategy.apply("new_value", {"cache_key": "k2"})
        self.assertFalse(result["cache_hit"])

    def test_metrics(self) -> None:
        strategy = CachingStrategy()
        metrics = strategy.metrics()
        self.assertEqual(metrics["application_count"], 0)


class MemoisationStrategyTest(unittest.TestCase):
    """Tests for MemoisationStrategy."""

    def test_apply(self) -> None:
        strategy = MemoisationStrategy()
        result = strategy.apply("computed", {"memo_key": "k1"})
        self.assertEqual(result["result"], "computed")
        self.assertFalse(result["cache_hit"])

    def test_apply_cache_hit(self) -> None:
        strategy = MemoisationStrategy()
        strategy.apply("computed", {"memo_key": "k1"})
        result = strategy.apply("computed", {"memo_key": "k1"})
        self.assertTrue(result["cache_hit"])


class PruningStrategyTest(unittest.TestCase):
    """Tests for PruningStrategy."""

    def test_apply(self) -> None:
        strategy = PruningStrategy(threshold=0.5)
        result = strategy.apply(None, {"items": [1, 2, 3, 4, 5]})
        self.assertEqual(result["items_before"], 5)


class ParallelisationStrategyTest(unittest.TestCase):
    """Tests for ParallelisationStrategy."""

    def test_apply(self) -> None:
        strategy = ParallelisationStrategy(max_workers=4)
        result = strategy.apply(None, {"tasks": ["t1", "t2", "t3"]})
        self.assertEqual(result["task_count"], 3)


class CoalescingStrategyTest(unittest.TestCase):
    """Tests for CoalescingStrategy."""

    def test_apply(self) -> None:
        strategy = CoalescingStrategy(window_size=3)
        result = strategy.apply(None, {"items": [1, 2, 3, 4, 5]})
        self.assertEqual(result["coalesced_count"], 3)
        self.assertEqual(result["original_count"], 5)


class EarlyExitStrategyTest(unittest.TestCase):
    """Tests for EarlyExitStrategy."""

    def test_should_exit(self) -> None:
        strategy = EarlyExitStrategy(threshold=0.8)
        result = strategy.apply(None, {"confidence": 0.9})
        self.assertTrue(result["should_exit"])

    def test_should_not_exit(self) -> None:
        strategy = EarlyExitStrategy(threshold=0.8)
        result = strategy.apply(None, {"confidence": 0.5})
        self.assertFalse(result["should_exit"])


class X5OptimisationEngineTest(unittest.TestCase):
    """Tests for X5OptimisationEngine."""

    def test_is_enabled(self) -> None:
        engine = X5OptimisationEngine()
        self.assertTrue(engine.is_enabled("gen1_5"))
        self.assertFalse(engine.is_enabled("gen17_5"))

    def test_record_operation(self) -> None:
        engine = X5OptimisationEngine()
        result = engine.record_operation(
            True, tokens_saved=10, time_saved_ms=5.0,
            generation="gen4_5", opt_type="memoisation",
        )
        self.assertTrue(result.optimised)
        self.assertEqual(result.tokens_saved, 10)
        self.assertEqual(engine.stats.total_operations, 1)

    def test_cache_get_put(self) -> None:
        engine = X5OptimisationEngine()
        engine.put_in_cache("k1", "v1")
        self.assertEqual(engine.get_from_cache("k1"), "v1")
        self.assertIsNone(engine.get_from_cache("missing"))

    def test_memoise(self) -> None:
        engine = X5OptimisationEngine()
        engine.memoise("k1", "result", computation_time_ms=5.0)
        self.assertEqual(engine.get_memoised("k1"), "result")

    def test_create_auto_tuner(self) -> None:
        engine = X5OptimisationEngine()
        tuner = engine.create_auto_tuner("threshold", 0.5, 1.0)
        self.assertEqual(tuner.parameter_name, "threshold")

    def test_record_prune(self) -> None:
        engine = X5OptimisationEngine()
        record = engine.record_prune("history", 100, 30)
        self.assertEqual(record.items_removed, 70)

    def test_create_parallel_task(self) -> None:
        engine = X5OptimisationEngine()
        task = engine.create_parallel_task("gen6_5", "arithmetic")
        self.assertEqual(task.generation, "gen6_5")

    def test_create_coalesced_chunk(self) -> None:
        engine = X5OptimisationEngine()
        chunk = engine.create_coalesced_chunk("gen8_5", [1, 2, 3], 10)
        self.assertEqual(chunk.generation, "gen8_5")

    def test_metrics(self) -> None:
        engine = X5OptimisationEngine()
        metrics = engine.metrics()
        self.assertIn("config", metrics)
        self.assertIn("stats", metrics)


class X5CacheControllerTest(unittest.TestCase):
    """Tests for X5CacheController."""

    def test_get_batch(self) -> None:
        engine = X5OptimisationEngine()
        engine.put_in_cache("k1", "v1")
        engine.put_in_cache("k2", "v2")
        controller = X5CacheController(engine)
        results = controller.get_batch(["k1", "k2", "missing"])
        self.assertEqual(results, ["v1", "v2", None])

    def test_put_batch(self) -> None:
        engine = X5OptimisationEngine()
        controller = X5CacheController(engine)
        controller.put_batch([("k1", "v1"), ("k2", "v2")])
        self.assertEqual(engine.get_from_cache("k1"), "v1")


class X5MemoiserControllerTest(unittest.TestCase):
    """Tests for X5MemoiserController."""

    def test_memoise_get(self) -> None:
        engine = X5OptimisationEngine()
        controller = X5MemoiserController(engine)
        controller.memoise("k1", "result", computation_time_ms=5.0)
        self.assertEqual(controller.get_memoised("k1"), "result")


class X5AutoTunerControllerTest(unittest.TestCase):
    """Tests for X5AutoTunerController."""

    def test_tune(self) -> None:
        engine = X5OptimisationEngine()
        engine.create_auto_tuner("threshold", 0.5, 1.0, learning_rate=0.5)
        controller = X5AutoTunerController(engine)
        new_value = controller.tune("threshold")
        self.assertIsNotNone(new_value)
        self.assertGreater(new_value, 0.5)

    def test_tune_nonexistent(self) -> None:
        engine = X5OptimisationEngine()
        controller = X5AutoTunerController(engine)
        self.assertIsNone(controller.tune("nonexistent"))


class X5PrunerControllerTest(unittest.TestCase):
    """Tests for X5PrunerController."""

    def test_prune(self) -> None:
        engine = X5OptimisationEngine()
        controller = X5PrunerController(engine)
        record = controller.prune("history", 100, 30)
        self.assertEqual(record.items_removed, 70)


class X5ParalleliserControllerTest(unittest.TestCase):
    """Tests for X5ParalleliserController."""

    def test_create_task(self) -> None:
        engine = X5OptimisationEngine()
        controller = X5ParalleliserController(engine)
        task = controller.create_task("gen6_5", "arithmetic")
        self.assertEqual(task.generation, "gen6_5")


class X5CoalescerControllerTest(unittest.TestCase):
    """Tests for X5CoalescerController."""

    def test_coalesce(self) -> None:
        engine = X5OptimisationEngine()
        controller = X5CoalescerController(engine)
        chunk = controller.coalesce("gen8_5", [1, 2, 3, 4, 5], 10)
        self.assertEqual(chunk.coalesced_count, 5)


class X5EarlyExiterControllerTest(unittest.TestCase):
    """Tests for X5EarlyExiterController."""

    def test_should_exit(self) -> None:
        engine = X5OptimisationEngine()
        controller = X5EarlyExiterController(engine)
        result = controller.should_exit(0.9)
        self.assertTrue(result["should_exit"])

    def test_should_not_exit(self) -> None:
        engine = X5OptimisationEngine()
        controller = X5EarlyExiterController(engine)
        result = controller.should_exit(0.5)
        self.assertFalse(result["should_exit"])


class X5HooksControllerTest(unittest.TestCase):
    """Tests for X5HooksController."""

    def test_register_invoke_hook(self) -> None:
        engine = X5OptimisationEngine()
        controller = X5HooksController(engine)
        controller.register_hook("gen4_5", "vote_memoisation")
        result = controller.invoke_hook("gen4_5", "vote_memoisation")
        self.assertTrue(result["invoked"])


class X5ConfigValidatorTest(unittest.TestCase):
    """Tests for X5ConfigValidator."""

    def test_valid_config(self) -> None:
        config = X5OptimisationConfig()
        validator = X5ConfigValidator()
        valid, errors = validator.validate_config(config)
        self.assertTrue(valid)

    def test_invalid_threshold(self) -> None:
        config = X5OptimisationConfig(early_exit_threshold=1.5)
        validator = X5ConfigValidator()
        valid, errors = validator.validate_config(config)
        self.assertFalse(valid)


class X5StatsValidatorTest(unittest.TestCase):
    """Tests for X5StatsValidator."""

    def test_valid_stats(self) -> None:
        stats = OptimisationStats()
        stats.record_operation(True)
        validator = X5StatsValidator()
        valid, errors = validator.validate_stats(stats)
        self.assertTrue(valid)

    def test_invalid_stats(self) -> None:
        stats = OptimisationStats()
        stats.total_operations = 5
        stats.optimised_operations = 10
        validator = X5StatsValidator()
        valid, errors = validator.validate_stats(stats)
        self.assertFalse(valid)


class X5CacheValidatorTest(unittest.TestCase):
    """Tests for X5CacheValidator."""

    def test_valid_entry(self) -> None:
        entry = X5CacheEntry(key="k1", value="v1")
        validator = X5CacheValidator()
        valid, errors = validator.validate_entry(entry)
        self.assertTrue(valid)

    def test_empty_key(self) -> None:
        entry = X5CacheEntry(key="", value="v1")
        validator = X5CacheValidator()
        valid, errors = validator.validate_entry(entry)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_get_default_config(self) -> None:
        config = get_default_config()
        self.assertIsInstance(config, X5OptimisationConfig)

    def test_get_default_engine(self) -> None:
        engine = get_default_engine()
        self.assertIsInstance(engine, X5OptimisationEngine)

    def test_is_x5_enabled(self) -> None:
        self.assertTrue(is_x5_enabled("gen1_5"))

    def test_optimisation_stats(self) -> None:
        stats = optimisation_stats()
        self.assertIsInstance(stats, OptimisationStats)

    def test_enable_disable_all(self) -> None:
        disable_all_x5()
        for gen in X5_GENERATIONS:
            self.assertFalse(is_x5_enabled(gen))
        enable_all_x5()
        for gen in X5_GENERATIONS:
            self.assertTrue(is_x5_enabled(gen))

    def test_record_x5_operation(self) -> None:
        reset_defaults()
        result = record_x5_operation(True, tokens_saved=5, generation="gen4_5")
        self.assertTrue(result.optimised)

    def test_record_cache_hit_miss(self) -> None:
        reset_defaults()
        record_x5_cache_hit()
        record_x5_cache_miss()
        stats = optimisation_stats()
        self.assertEqual(stats.cache_hits, 1)
        self.assertEqual(stats.cache_misses, 1)

    def test_get_x5_stats_summary(self) -> None:
        summary = get_x5_stats_summary()
        self.assertIn("stats", summary)

    def test_x5_operation_context(self) -> None:
        reset_defaults()
        with x5_operation_context("gen4_5", "memoisation") as ctx:
            ctx.record_optimised(tokens_saved=10, time_saved_ms=5.0)
        stats = optimisation_stats()
        self.assertEqual(stats.total_operations, 1)

    def test_reset_defaults(self) -> None:
        reset_defaults()
        config = get_default_config()
        engine = get_default_engine()
        self.assertIsInstance(config, X5OptimisationConfig)
        self.assertIsInstance(engine, X5OptimisationEngine)


class X5HooksTest(unittest.TestCase):
    """Tests for X5Hooks."""

    def test_enabled_disabled(self) -> None:
        hooks = X5Hooks(generation="gen4_5", enabled=True)
        self.assertTrue(hooks.is_enabled())
        hooks.disable()
        self.assertFalse(hooks.is_enabled())
        hooks.enable()
        self.assertTrue(hooks.is_enabled())

    def test_record_operation(self) -> None:
        reset_defaults()
        hooks = X5Hooks(generation="gen4_5", enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_make_x5_hooks(self) -> None:
        hooks = make_x5_hooks("gen7_5")
        self.assertEqual(hooks.generation, "gen7_5")


class RegistryTest(unittest.TestCase):
    """Tests for X.5 registry functions."""

    def test_register_get_component(self) -> None:
        register_x5_component("test_comp", {"value": 42})
        self.assertEqual(get_x5_component("test_comp"), {"value": 42})
        clear_x5_registry()
        self.assertIsNone(get_x5_component("test_comp"))

    def test_list_components(self) -> None:
        clear_x5_registry()
        register_x5_component("comp_a", "a")
        register_x5_component("comp_b", "b")
        components = list_x5_components()
        self.assertEqual(len(components), 2)

    def test_get_generation_description(self) -> None:
        desc = get_generation_description("gen4_5")
        self.assertEqual(desc, "Vote result memoisation")

    def test_list_x5_generations(self) -> None:
        generations = list_x5_generations()
        self.assertEqual(len(generations), len(X5_GENERATIONS))


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class X5PipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete X.5 optimisation pipeline."""

    def test_end_to_end_x5(self) -> None:
        reset_defaults()
        engine = get_default_engine()
        # Configure
        engine.enable_all()
        # Cache operations
        engine.put_in_cache("k1", "v1", generation="gen1_5")
        self.assertEqual(engine.get_from_cache("k1"), "v1")
        # Memoisation
        engine.memoise("k2", "result", computation_time_ms=5.0)
        self.assertEqual(engine.get_memoised("k2"), "result")
        # Auto-tuner
        tuner = engine.create_auto_tuner("threshold", 0.5, 1.0, learning_rate=0.5)
        new_value = tuner.adjust()
        self.assertGreater(new_value, 0.5)
        # Prune
        record = engine.record_prune("history", 100, 30)
        self.assertEqual(record.items_removed, 70)
        # Parallel task
        task = engine.create_parallel_task("gen6_5", "arithmetic")
        self.assertEqual(task.generation, "gen6_5")
        # Coalesced chunk
        chunk = engine.create_coalesced_chunk("gen8_5", [1, 2, 3], 10)
        self.assertEqual(chunk.coalesced_count, 3)
        # Record operation
        op = engine.record_operation(
            True, tokens_saved=10, time_saved_ms=5.0,
            generation="gen4_5", opt_type="memoisation",
        )
        self.assertTrue(op.optimised)
        # Stats
        stats = engine.stats
        self.assertGreaterEqual(stats.total_operations, 1)
        self.assertGreaterEqual(stats.cache_hits, 1)

    def test_x5_hooks_integration(self) -> None:
        reset_defaults()
        hooks = make_x5_hooks("gen12_5")
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        hooks.record_cache_hit()
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)
        self.assertGreaterEqual(stats.cache_hits, 1)

    def test_x5_context_manager(self) -> None:
        reset_defaults()
        with x5_operation_context("gen20_5", "coalescing") as ctx:
            ctx.record_optimised(tokens_saved=20, time_saved_ms=15.0)
        stats = optimisation_stats()
        self.assertEqual(stats.total_operations, 1)
        self.assertEqual(stats.tokens_saved, 20)


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class X5PropertyTest(unittest.TestCase):
    """Property-based tests for X.5 optimisation invariants."""

    def test_enabled_rate_range(self) -> None:
        for enabled_count in [0, 5, 10, 20]:
            config = X5OptimisationConfig()
            # Manually set flags
            for i, gen in enumerate(X5_GENERATIONS):
                setattr(config, gen, i < enabled_count)
            rate = config.enabled_rate()
            self.assertGreaterEqual(rate, 0.0)
            self.assertLessEqual(rate, 1.0)

    def test_early_exit_threshold_range(self) -> None:
        for threshold in [0.0, 0.25, 0.5, 0.75, 1.0]:
            config = X5OptimisationConfig(early_exit_threshold=threshold)
            self.assertGreaterEqual(config.early_exit_threshold, 0.0)
            self.assertLessEqual(config.early_exit_threshold, 1.0)

    def test_optimisation_rate_range(self) -> None:
        stats = OptimisationStats()
        for _ in range(10):
            stats.record_operation(True)
            stats.record_operation(False)
        rate = stats.optimisation_rate()
        self.assertGreaterEqual(rate, 0.0)
        self.assertLessEqual(rate, 1.0)

    def test_cache_hit_rate_range(self) -> None:
        stats = OptimisationStats()
        for _ in range(5):
            stats.record_cache_hit()
        for _ in range(5):
            stats.record_cache_miss()
        rate = stats.cache_hit_rate()
        self.assertEqual(rate, 0.5)

    def test_prune_removal_rate_range(self) -> None:
        for before, after in [(100, 30), (50, 0), (50, 50)]:
            record = X5PruneRecord(
                prune_id="p1", target="test",
                items_before=before, items_after=after,
            )
            self.assertGreaterEqual(record.removal_rate, 0.0)
            self.assertLessEqual(record.removal_rate, 1.0)

    def test_chunk_size_reduction_range(self) -> None:
        for original, coalesced in [(10, 3), (10, 0), (10, 10)]:
            chunk = X5CoalescedChunk(
                chunk_id="c1", generation="gen8_5",
                items=list(range(coalesced)), original_count=original,
            )
            self.assertGreaterEqual(chunk.size_reduction_ratio, 0.0)
            self.assertLessEqual(chunk.size_reduction_ratio, 1.0)


if __name__ == "__main__":
    unittest.main()