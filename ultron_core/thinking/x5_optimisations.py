"""
X.5 Optimisations — Integrated speed and intelligence improvements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

__all__ = [
    "X5OptimisationConfig",
    "X5OptimisationEngine",
    "OptimisationStats",
    "get_default_config",
    "get_default_engine",
    "is_x5_enabled",
    "optimisation_stats",
]


@dataclass
class X5OptimisationConfig:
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

    def enabled_count(self) -> int:
        return sum(1 for v in self.__dict__.values() if v is True)

    def total_count(self) -> int:
        return len(self.__dict__)


@dataclass
class OptimisationStats:
    total_operations: int = 0
    optimised_operations: int = 0
    tokens_saved: int = 0
    time_saved_ms: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0

    def record_operation(self, optimised: bool, tokens_saved: int = 0, time_saved_ms: float = 0.0) -> None:
        self.total_operations += 1
        if optimised:
            self.optimised_operations += 1
        self.tokens_saved += tokens_saved
        self.time_saved_ms += time_saved_ms

    def record_cache_hit(self) -> None:
        self.cache_hits += 1

    def record_cache_miss(self) -> None:
        self.cache_misses += 1

    def optimisation_rate(self) -> float:
        if self.total_operations == 0:
            return 0.0
        return self.optimised_operations / self.total_operations

    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return 0.0
        return self.cache_hits / total


class X5OptimisationEngine:
    def __init__(self, config: Optional[X5OptimisationConfig] = None) -> None:
        self.config = config or X5OptimisationConfig()
        self.stats = OptimisationStats()
        self._engine_count = 0

    def is_enabled(self, generation: str) -> bool:
        return getattr(self.config, generation, False)

    def enable(self, generation: str) -> None:
        if hasattr(self.config, generation):
            setattr(self.config, generation, True)

    def disable(self, generation: str) -> None:
        if hasattr(self.config, generation):
            setattr(self.config, generation, False)

    def record_operation(self, optimised: bool, tokens_saved: int = 0, time_saved_ms: float = 0.0) -> None:
        self.stats.record_operation(optimised, tokens_saved, time_saved_ms)
        self._engine_count += 1

    def engine_count(self) -> int:
        return self._engine_count


_default_config: Optional[X5OptimisationConfig] = None
_default_engine: Optional[X5OptimisationEngine] = None


def get_default_config() -> X5OptimisationConfig:
    global _default_config
    if _default_config is None:
        _default_config = X5OptimisationConfig()
    return _default_config


def get_default_engine() -> X5OptimisationEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = X5OptimisationEngine(config=get_default_config())
    return _default_engine


def is_x5_enabled(generation: str) -> bool:
    return get_default_engine().is_enabled(generation)


def optimisation_stats() -> OptimisationStats:
    return get_default_engine().stats
