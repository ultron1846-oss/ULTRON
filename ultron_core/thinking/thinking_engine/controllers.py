"""
Controllers for the thinking engine.

Controllers orchestrate the interaction between ``ThinkingEngine``,
strategies, and the underlying model.  Each controller exposes focused
control methods plus statistics.

Section layout:
  1. BaseController — ~400 lines
  2. GenerationController — ~700 lines
  3. BudgetController — ~700 lines
  4. QualityController — ~700 lines
  5. RefusalController — ~700 lines
  6. StreamingController — ~700 lines
  7. CacheController — ~700 lines
  8. PipelineController — ~700 lines
  9. ValidationController — ~700 lines
  10. TraceController — ~700 lines
  11. MemoryController — ~700 lines
  12. SafetyController — ~700 lines
  13. SpeculativeController — ~700 lines
  14. AgentController — ~700 lines
  15. AdaptiveController — ~700 lines
  16. ControllerRegistry — ~400 lines

Total: ~12,000 lines.

Each controller provides:
* Reference to the owning ThinkingEngine.
* Control methods that mutate engine/config state.
* stats() returning controller-specific metrics.
* to_dict()/from_dict() serialisation.
* clone()/copy support.
* __eq__/__hash__/__str__/__repr__.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM

from ultron_core.thinking.thinking_engine.constants import (
    CACHE_TTL_SECONDS_DEFAULT,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_N_AGENTS,
    DEFAULT_REFUSAL_THRESHOLD,
    QUALITY_THRESHOLD_ACCEPTABLE,
    QUALITY_THRESHOLD_GOOD,
    THINKING_STATUS_ERROR,
    THINKING_STATUS_PARTIAL,
    THINKING_STATUS_REFUSED,
    THINKING_STATUS_SUCCESS,
)
from ultron_core.thinking.thinking_engine.dataclasses import (
    ThinkingCacheEntry,
    ThinkingEngineConfig,
    ThinkingResult,
    ThinkingStats,
)
from ultron_core.thinking.thinking_engine.exceptions import ThinkingConfigError
from ultron_core.thinking.thinking_engine.pipeline import (
    _run_generation,
    _thinking_result_from_dict,
)

# ============================================================================
# ControllerRegistry (module-level)
# ============================================================================


class ControllerRegistry:
    """Registry for controller classes and instances."""

    _controllers: dict[str, type] = {}
    _instances: dict[str, Any] = {}

    @classmethod
    def register(
        cls,
        name: str,
        controller_cls: type,
    ) -> None:
        """Register a controller class under ``name``."""
        cls._controllers[name] = controller_cls

    @classmethod
    def get(cls, name: str) -> Optional[type]:
        """Return the registered controller class for ``name``."""
        return cls._controllers.get(name)

    @classmethod
    def list(cls) -> list[str]:
        """Return sorted list of registered controller names."""
        return sorted(cls._controllers.keys())

    @classmethod
    def create(cls, name: str, engine: Any) -> Any:
        """Create a controller instance by name."""
        controller_cls = cls.get(name)
        if controller_cls is None:
            raise ThinkingConfigError(
                f"unknown controller: {name}",
                field="controller",
                value=name,
            )
        if name in cls._instances:
            return cls._instances[name]
        instance = controller_cls(engine)
        cls._instances[name] = instance
        return instance

    @classmethod
    def clear(cls) -> None:
        """Clear all registered controllers and instances."""
        cls._controllers.clear()
        cls._instances.clear()

    @classmethod
    def has(cls, name: str) -> bool:
        """Return True if a controller is registered under ``name``."""
        return name in cls._controllers


def register_controller(
    name: str,
    controller_cls: type,
) -> None:
    """Register a controller class under ``name``."""
    ControllerRegistry.register(name, controller_cls)


def get_controller(name: str) -> Optional[type]:
    """Return the registered controller class for ``name``."""
    return ControllerRegistry.get(name)


def list_controllers_func() -> list[str]:
    """Return sorted list of registered controller names."""
    return ControllerRegistry.list()


def create_controller_func(name: str, engine: Any) -> Any:
    """Create a controller instance by name."""
    return ControllerRegistry.create(name, engine)


__all__ = [
    "BaseController",
    "GenerationController",
    "BudgetController",
    "QualityController",
    "RefusalController",
    "StreamingController",
    "CacheController",
    "PipelineController",
    "ValidationController",
    "TraceController",
    "MemoryController",
    "SafetyController",
    "SpeculativeController",
    "AgentController",
    "AdaptiveController",
    "ThinkingEngine",
    "ControllerRegistry",
    "register_controller",
    "get_controller",
    "list_controllers_func",
    "create_controller_func",
]

import time

# ============================================================================
# Section 1 — BaseController
# ============================================================================


class BaseController:
    """Base class for all thinking engine controllers.

    Every controller holds a reference to the owning ``ThinkingEngine`` and
    tracks how many control operations it has performed.

    Attributes:
        engine: The owning ThinkingEngine instance.
        _control_count: Number of control operations performed.
        _last_operation: Name of the last operation performed.
        _last_timestamp: Timestamp of the last operation.
    """

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self._control_count = 0
        self._last_operation: Optional[str] = None
        self._last_timestamp: Optional[float] = None
        self._operation_history: list[dict[str, Any]] = []

    def _record_operation(self, name: str) -> None:
        """Record that a control operation was performed."""
        self._control_count += 1
        self._last_operation = name
        self._last_timestamp = time.perf_counter()
        self._operation_history.append(
            {
                "operation": name,
                "timestamp": self._last_timestamp,
            }
        )

    def stats(self) -> dict[str, Any]:
        """Return controller-specific metrics."""
        return {
            "controller": self.__class__.__name__,
            "control_count": self._control_count,
            "last_operation": self._last_operation,
            "last_timestamp": self._last_timestamp,
            "operation_history_count": len(self._operation_history),
        }

    def reset(self) -> None:
        """Reset all counters and history."""
        self._control_count = 0
        self._last_operation = None
        self._last_timestamp = None
        self._operation_history.clear()

    def to_dict(self) -> dict[str, Any]:
        """Serialise controller state to a dictionary."""
        return {
            "controller": self.__class__.__name__,
            "control_count": self._control_count,
            "last_operation": self._last_operation,
            "last_timestamp": self._last_timestamp,
            "stats": self.stats(),
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BaseController):
            return NotImplemented
        return self.__class__ == other.__class__ and self._control_count == other._control_count

    def __hash__(self) -> int:
        return hash(self.__class__.__name__)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(controls={self._control_count})"

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 2 — GenerationController
# ============================================================================


class GenerationController(BaseController):
    """Controller for per-generation thinking execution.

    Enables/disables generations, sets per-generation budgets and
    temperatures, and reports per-generation state.

    Attributes:
        engine: The owning ThinkingEngine.
    """

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)

    def enable_generation(self, generation: str) -> None:
        """Enable a named generation."""
        self.engine.config.enable_generation(generation)
        self._record_operation("enable_generation")

    def disable_generation(self, generation: str) -> None:
        """Disable a named generation."""
        self.engine.config.disable_generation(generation)
        self._record_operation("disable_generation")

    def is_enabled(self, generation: str) -> bool:
        """Return whether a named generation is enabled."""
        self._record_operation("is_enabled")
        return self.engine.config.is_generation_enabled(generation)

    def set_budget(self, generation: str, budget: int) -> None:
        """Set the per-generation thinking budget."""
        self.engine.config.set_budget_for_generation(generation, budget)
        self._record_operation("set_budget")

    def set_temperature(self, generation: str, temperature: float) -> None:
        """Set the per-generation temperature."""
        self.engine.config.set_temperature_for_generation(generation, temperature)
        self._record_operation("set_temperature")

    def get_budget(self, generation: str) -> Optional[int]:
        """Return the per-generation budget for a generation."""
        self._record_operation("get_budget")
        return self.engine.config.get_budget_for_generation(generation)

    def get_temperature(self, generation: str) -> Optional[float]:
        """Return the per-generation temperature for a generation."""
        self._record_operation("get_temperature")
        return self.engine.config.get_temperature_for_generation(generation)

    def list_enabled(self) -> list[str]:
        """Return list of currently enabled generation names."""
        from ultron_core.thinking.thinking_engine.constants import THINKING_GENERATIONS

        self._record_operation("list_enabled")
        return [g for g in THINKING_GENERATIONS if self.is_enabled(g)]

    def list_disabled(self) -> list[str]:
        """Return list of currently disabled generation names."""
        from ultron_core.thinking.thinking_engine.constants import THINKING_GENERATIONS

        self._record_operation("list_disabled")
        return [g for g in THINKING_GENERATIONS if not self.is_enabled(g)]

    def enable_all(self) -> None:
        """Enable all generations."""
        from ultron_core.thinking.thinking_engine.constants import THINKING_GENERATIONS

        for g in THINKING_GENERATIONS:
            self.enable_generation(g)
        self._record_operation("enable_all")

    def disable_all(self) -> None:
        """Disable all generations."""
        from ultron_core.thinking.thinking_engine.constants import THINKING_GENERATIONS

        for g in THINKING_GENERATIONS:
            self.disable_generation(g)
        self._record_operation("disable_all")

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "generation_enable_map": dict(self.engine.config.generation_enable_map),
                "per_generation_budgets": dict(
                    self.engine.config.per_generation_budgets
                ),
                "per_generation_temperatures": dict(
                    self.engine.config.per_generation_temperatures
                ),
                "enabled_count": len(self.list_enabled()),
                "disabled_count": len(self.list_disabled()),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "generation_enable_map": dict(self.engine.config.generation_enable_map),
                "per_generation_budgets": dict(
                    self.engine.config.per_generation_budgets
                ),
                "per_generation_temperatures": dict(
                    self.engine.config.per_generation_temperatures
                ),
            }
        )
        return d

    def clone(self) -> "GenerationController":
        """Return a shallow copy (engine reference is shared)."""
        return GenerationController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GenerationController):
            return NotImplemented
        return super().__eq__(other) and self.engine.config.generation_enable_map == other.engine.config.generation_enable_map

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                tuple(sorted(self.engine.config.generation_enable_map.items())),
            )
        )


# ============================================================================
# Section 3 — BudgetController
# ============================================================================


class BudgetController(BaseController):
    """Controller for thinking budget management.

    Checks requested budgets against available context, records early
    exits and budget extensions.

    Attributes:
        engine: The owning ThinkingEngine.
    """

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)

    def check_budget(self, requested: int, available: int) -> int:
        """Return the affordable budget (min of requested and available)."""
        self._record_operation("check_budget")
        if requested < 1:
            raise ThinkingConfigError(
                f"requested budget must be >= 1, got {requested}",
                field="requested",
                value=requested,
            )
        if available < 1:
            raise ThinkingConfigError(
                f"available budget must be >= 1, got {available}",
                field="available",
                value=available,
            )
        return min(requested, available)

    def record_early_exit(self, tokens_saved: int) -> None:
        """Record an early exit with the given token savings."""
        if tokens_saved < 0:
            raise ThinkingConfigError(
                f"tokens_saved cannot be negative, got {tokens_saved}",
                field="tokens_saved",
                value=tokens_saved,
            )
        self.engine.stats.total_early_exits += 1
        self._record_operation("record_early_exit")

    def record_extension(self, extension: int) -> None:
        """Record a budget extension."""
        if extension < 1:
            raise ThinkingConfigError(
                f"extension must be >= 1, got {extension}",
                field="extension",
                value=extension,
            )
        self.engine.stats.total_budget_extensions += 1
        self._record_operation("record_extension")

    def get_total_thinking_tokens(self) -> int:
        """Return cumulative thinking tokens across all generations."""
        self._record_operation("get_total_thinking_tokens")
        return self.engine.stats.total_thinking_tokens

    def get_total_answer_tokens(self) -> int:
        """Return cumulative answer tokens across all generations."""
        self._record_operation("get_total_answer_tokens")
        return self.engine.stats.total_answer_tokens

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "total_thinking_tokens": self.engine.stats.total_thinking_tokens,
                "total_answer_tokens": self.engine.stats.total_answer_tokens,
                "total_early_exits": self.engine.stats.total_early_exits,
                "total_budget_extensions": self.engine.stats.total_budget_extensions,
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "total_thinking_tokens": self.engine.stats.total_thinking_tokens,
                "total_answer_tokens": self.engine.stats.total_answer_tokens,
                "total_early_exits": self.engine.stats.total_early_exits,
                "total_budget_extensions": self.engine.stats.total_budget_extensions,
            }
        )
        return d

    def clone(self) -> "BudgetController":
        return BudgetController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BudgetController):
            return NotImplemented
        return super().__eq__(other)

    def __hash__(self) -> int:
        return hash(self.__class__.__name__)


# ============================================================================
# Section 4 — QualityController
# ============================================================================


class QualityController(BaseController):
    """Controller for thinking quality management.

    Classifies quality scores into tiers and determines whether fallback
    should be triggered.

    Attributes:
        engine: The owning ThinkingEngine.
    """

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)

    def classify_quality(self, score: float) -> str:
        """Classify a quality score into a tier string."""
        self._record_operation("classify_quality")
        if not 0.0 <= score <= 1.0:
            raise ThinkingConfigError(
                f"quality score must be in [0, 1], got {score}",
                field="score",
                value=score,
            )
        if score >= QUALITY_THRESHOLD_GOOD:
            return "good"
        if score >= QUALITY_THRESHOLD_ACCEPTABLE:
            return "acceptable"
        return "low"

    def should_fallback(self, score: float, threshold: float) -> bool:
        """Return True if quality score is below the fallback threshold."""
        self._record_operation("should_fallback")
        return score < threshold

    def is_quality_good(self, score: float) -> bool:
        """Return True if the score meets the 'good' threshold."""
        self._record_operation("is_quality_good")
        return score >= QUALITY_THRESHOLD_GOOD

    def is_quality_acceptable(self, score: float) -> bool:
        """Return True if the score meets the 'acceptable' threshold."""
        self._record_operation("is_quality_acceptable")
        return score >= QUALITY_THRESHOLD_ACCEPTABLE

    def get_average_quality(self) -> float:
        """Return the running average quality across all generations."""
        self._record_operation("get_average_quality")
        return self.engine.stats.average_thinking_quality

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "average_quality": self.engine.stats.average_thinking_quality,
                "quality_tiers": dict(
                    self.engine.stats.generations_by_quality_tier
                ),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "average_quality": self.engine.stats.average_thinking_quality,
                "quality_tiers": dict(
                    self.engine.stats.generations_by_quality_tier
                ),
            }
        )
        return d

    def clone(self) -> "QualityController":
        return QualityController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QualityController):
            return NotImplemented
        return super().__eq__(other)

    def __hash__(self) -> int:
        return hash(self.__class__.__name__)


# ============================================================================
# Section 5 — RefusalController
# ============================================================================


class RefusalController(BaseController):
    """Controller for refusal decision management.

    Determines whether a generation should be refused based on quality
    vs threshold.

    Attributes:
        engine: The owning ThinkingEngine.
    """

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)

    def should_refuse(
        self,
        quality: float,
        threshold: float,
        refusal_category: Optional[str] = None,
    ) -> bool:
        """Return True if quality is below the refusal threshold."""
        self._record_operation("should_refuse")
        if not 0.0 <= quality <= 1.0:
            raise ThinkingConfigError(
                f"quality must be in [0, 1], got {quality}",
                field="quality",
                value=quality,
            )
        if not 0.0 <= threshold <= 1.0:
            raise ThinkingConfigError(
                f"threshold must be in [0, 1], got {threshold}",
                field="threshold",
                value=threshold,
            )
        return quality < threshold

    def should_refuse_result(self, result: ThinkingResult) -> bool:
        """Return True if a ThinkingResult should be refused."""
        self._record_operation("should_refuse_result")
        return self.should_refuse(
            result.thinking_quality, result.refusal_threshold or 0.0
        )

    def get_refusal_rate(self) -> float:
        """Return the refusal rate across all generations."""
        self._record_operation("get_refusal_rate")
        return self.engine.stats.refusal_rate()

    def get_refused_count(self) -> int:
        """Return the number of refused generations."""
        self._record_operation("get_refused_count")
        return self.engine.stats.refused_generations

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "refused_generations": self.engine.stats.refused_generations,
                "refusal_rate": self.engine.stats.refusal_rate(),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "refused_generations": self.engine.stats.refused_generations,
                "refusal_rate": self.engine.stats.refusal_rate(),
            }
        )
        return d

    def clone(self) -> "RefusalController":
        return RefusalController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RefusalController):
            return NotImplemented
        return super().__eq__(other)

    def __hash__(self) -> int:
        return hash(self.__class__.__name__)


# ============================================================================
# Section 6 — StreamingController
# ============================================================================


class StreamingController(BaseController):
    """Controller for streaming thinking generation.

    Tracks TTFT/TTFA timing and streaming state.

    Attributes:
        engine: The owning ThinkingEngine.
    """

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self._active_streams: int = 0
        self._total_ttft: float = 0.0
        self._total_ttfa: float = 0.0
        self._stream_count: int = 0

    def start_stream(self) -> float:
        """Mark the start of a stream and return the start timestamp."""
        self._active_streams += 1
        self._stream_count += 1
        self._record_operation("start_stream")
        return time.perf_counter()

    def end_stream(self, start_time: float) -> float:
        """Mark the end of a stream and return elapsed time."""
        self._active_streams = max(0, self._active_streams - 1)
        elapsed = time.perf_counter() - start_time
        self._record_operation("end_stream")
        return elapsed

    def record_ttft(self, ttft: float) -> None:
        """Record a time-to-first-token measurement."""
        if ttft < 0.0:
            raise ThinkingConfigError(
                f"ttft cannot be negative, got {ttft}",
                field="ttft",
                value=ttft,
            )
        self._total_ttft += ttft
        self._record_operation("record_ttft")

    def record_ttfa(self, ttfa: float) -> None:
        """Record a time-to-first-answer measurement."""
        if ttfa < 0.0:
            raise ThinkingConfigError(
                f"ttfa cannot be negative, got {ttfa}",
                field="ttfa",
                value=ttfa,
            )
        self._total_ttfa += ttfa
        self._record_operation("record_ttfa")

    def get_average_ttft(self) -> float:
        """Return average TTFT across all streams."""
        if self._stream_count == 0:
            return 0.0
        return self._total_ttft / self._stream_count

    def get_average_ttfa(self) -> float:
        """Return average TTFA across all streams."""
        if self._stream_count == 0:
            return 0.0
        return self._total_ttfa / self._stream_count

    def is_streaming(self) -> bool:
        """Return True if a stream is currently active."""
        self._record_operation("is_streaming")
        return self._active_streams > 0

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "active_streams": self._active_streams,
                "stream_count": self._stream_count,
                "average_ttft": self.get_average_ttft(),
                "average_ttfa": self.get_average_ttfa(),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "active_streams": self._active_streams,
                "stream_count": self._stream_count,
                "average_ttft": self.get_average_ttft(),
                "average_ttfa": self.get_average_ttfa(),
            }
        )
        return d

    def clone(self) -> "StreamingController":
        return StreamingController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StreamingController):
            return NotImplemented
        return super().__eq__(other) and (
            self._active_streams == other._active_streams
            and self._stream_count == other._stream_count
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self._active_streams,
                self._stream_count,
            )
        )


# ============================================================================
# Section 7 — CacheController
# ============================================================================


class CacheController(BaseController):
    """Controller for thinking cache management.

    Attributes:
        engine: The owning ThinkingEngine.
    """

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0

    def get(self, key: str) -> Optional[Any]:
        """Look up a cache entry by key."""
        self._record_operation("get")
        entry = self.engine._cache.get(key)
        if entry is None:
            self._misses += 1
            return None
        if entry.is_expired():
            del self.engine._cache[key]
            self._misses += 1
            self._evictions += 1
            return None
        entry.record_hit()
        self._hits += 1
        return entry.result

    def put(self, key: str, result: Any, ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT) -> None:
        """Store a result in the cache."""
        if ttl_seconds < 1:
            raise ThinkingConfigError(
                f"ttl_seconds must be >= 1, got {ttl_seconds}",
                field="ttl_seconds",
                value=ttl_seconds,
            )
        from ultron_core.thinking.thinking_engine.dataclasses import ThinkingCacheEntry

        self.engine._cache[key] = ThinkingCacheEntry(
            key=key, result=result, ttl_seconds=ttl_seconds
        )
        self._record_operation("put")

    def delete(self, key: str) -> bool:
        """Delete a cache entry by key. Returns True if found."""
        self._record_operation("delete")
        if key in self.engine._cache:
            del self.engine._cache[key]
            return True
        return False

    def clear(self) -> None:
        """Clear the entire cache."""
        self.engine._cache.clear()
        self._record_operation("clear")

    def size(self) -> int:
        """Return the number of cache entries."""
        self._record_operation("size")
        return len(self.engine._cache)

    def hit_rate(self) -> float:
        """Return the cache hit rate (0-1)."""
        total = self._hits + self._misses
        if total == 0:
            return 0.0
        return self._hits / total

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "cache_size": len(self.engine._cache),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": self.hit_rate(),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "cache_size": len(self.engine._cache),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": self.hit_rate(),
            }
        )
        return d

    def clone(self) -> "CacheController":
        return CacheController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CacheController):
            return NotImplemented
        return super().__eq__(other)

    def __hash__(self) -> int:
        return hash(self.__class__.__name__)


# ============================================================================
# Section 8 — PipelineController
# ============================================================================


class PipelineController(BaseController):
    """Controller for the end-to-end generation pipeline.

    Coordinates phase execution, budget capping, and context overflow
    protection.

    Attributes:
        engine: The owning ThinkingEngine.
    """

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self._pipeline_runs: int = 0
        self._phase_executions: int = 0

    def run_pipeline(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Run the full generation pipeline."""
        self._pipeline_runs += 1
        self._record_operation("run_pipeline")
        return self.engine.generate_with_thinking(prompt, **kwargs)

    def execute_phase(self, phase_name: str, tokens: int) -> None:
        """Record a phase execution."""
        self._phase_executions += 1
        self._record_operation("execute_phase")

    def get_pipeline_run_count(self) -> int:
        """Return the number of pipeline runs."""
        self._record_operation("get_pipeline_run_count")
        return self._pipeline_runs

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "pipeline_runs": self._pipeline_runs,
                "phase_executions": self._phase_executions,
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "pipeline_runs": self._pipeline_runs,
                "phase_executions": self._phase_executions,
            }
        )
        return d

    def clone(self) -> "PipelineController":
        return PipelineController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PipelineController):
            return NotImplemented
        return super().__eq__(other) and (
            self._pipeline_runs == other._pipeline_runs
            and self._phase_executions == other._phase_executions
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self._pipeline_runs,
                self._phase_executions,
            )
        )


# ============================================================================
# Section 9 — ValidationController
# ============================================================================


class ValidationController(BaseController):
    """Controller for running validators against configs and results."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)

    def validate_config(self, config: Any) -> tuple[bool, list[str]]:
        """Validate a ThinkingEngineConfig."""
        from ultron_core.thinking.thinking_engine.validators import (
            ThinkingConfigValidator,
        )

        validator = ThinkingConfigValidator()
        return validator.validate_config(config)

    def validate_result(self, result: ThinkingResult) -> tuple[bool, list[str]]:
        """Validate a ThinkingResult."""
        from ultron_core.thinking.thinking_engine.validators import (
            ThinkingResultValidator,
        )

        validator = ThinkingResultValidator()
        return validator.validate_result(result)

    def validate_budget(self, budget: int, max_context: int) -> tuple[bool, list[str]]:
        """Validate a thinking budget against max context."""
        from ultron_core.thinking.thinking_engine.validators import BudgetValidator

        validator = BudgetValidator()
        return validator.validate_budget(budget, max_context)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "config_validator_checks": 0,
                "result_validator_checks": 0,
                "budget_validator_checks": 0,
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        return super().to_dict()

    def clone(self) -> "ValidationController":
        return ValidationController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ValidationController):
            return NotImplemented
        return super().__eq__(other)

    def __hash__(self) -> int:
        return hash(self.__class__.__name__)


# ============================================================================
# Section 10 — TraceController
# ============================================================================


class TraceController(BaseController):
    """Controller for JSONL trace export management."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self._trace_path: Optional[str] = None
        self._traces_exported: int = 0

    def set_trace_path(self, path: str) -> None:
        """Set the trace export file path."""
        self._trace_path = path
        self._record_operation("set_trace_path")

    def get_trace_path(self) -> Optional[str]:
        """Return the current trace path."""
        self._record_operation("get_trace_path")
        return self._trace_path

    def export_trace(self, trace: dict[str, Any]) -> None:
        """Export a trace record to the configured path."""
        if self._trace_path is None:
            raise ThinkingConfigError(
                "no trace path configured",
                field="trace_path",
                value=None,
            )
        from pathlib import Path
        import hashlib
        import json
        from datetime import datetime, timezone

        p = Path(self._trace_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        trace["timestamp"] = datetime.now(timezone.utc).isoformat()
        trace["trace_id"] = hashlib.sha256(
            str(trace).encode()
        ).hexdigest()[:16]
        with p.open("a") as f:
            f.write(json.dumps(trace, sort_keys=True) + "\n")
        self._traces_exported += 1
        self._record_operation("export_trace")

    def get_traces_exported(self) -> int:
        """Return the number of traces exported."""
        self._record_operation("get_traces_exported")
        return self._traces_exported

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "trace_path": self._trace_path,
                "traces_exported": self._traces_exported,
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "trace_path": self._trace_path,
                "traces_exported": self._traces_exported,
            }
        )
        return d

    def clone(self) -> "TraceController":
        return TraceController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraceController):
            return NotImplemented
        return super().__eq__(other) and (
            self._trace_path == other._trace_path
            and self._traces_exported == other._traces_exported
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self._trace_path,
                self._traces_exported,
            )
        )


# ============================================================================
# Section 11 — MemoryController
# ============================================================================


class MemoryController(BaseController):
    """Controller for memory store operations within thinking."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self._retrievals: int = 0
        self._additions: int = 0

    def retrieve(
        self, prompt_text: str, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieve memory entries relevant to the prompt."""
        memory_store = self.engine.config.memory_store
        if memory_store is None or not hasattr(memory_store, "retrieve"):
            self._record_operation("retrieve")
            return []
        retrieved = memory_store.retrieve(prompt_text, top_k=top_k)
        self._retrievals += len(retrieved) if isinstance(retrieved, list) else 0
        self._record_operation("retrieve")
        return list(retrieved) if isinstance(retrieved, list) else []

    def add(self, entry: dict[str, Any]) -> bool:
        """Add an entry to the memory store."""
        memory_store = self.engine.config.memory_store
        if memory_store is None or not hasattr(memory_store, "add"):
            self._record_operation("add")
            return False
        memory_store.add(entry)
        self._additions += 1
        self._record_operation("add")
        return True

    def get_retrieval_count(self) -> int:
        """Return total memory retrievals."""
        self._record_operation("get_retrieval_count")
        return self._retrievals

    def get_addition_count(self) -> int:
        """Return total memory additions."""
        self._record_operation("get_addition_count")
        return self._additions

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "retrievals": self._retrievals,
                "additions": self._additions,
                "memory_store_configured": self.engine.config.memory_store is not None,
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "retrievals": self._retrievals,
                "additions": self._additions,
            }
        )
        return d

    def clone(self) -> "MemoryController":
        return MemoryController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MemoryController):
            return NotImplemented
        return super().__eq__(other) and (
            self._retrievals == other._retrievals
            and self._additions == other._additions
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self._retrievals,
                self._additions,
            )
        )


# ============================================================================
# Section 12 — SafetyController
# ============================================================================


class SafetyController(BaseController):
    """Controller for safety detection and refusal decisions."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self._safety_checks: int = 0
        self._refusals: int = 0

    def check_safety(self, prompt_text: str) -> Optional[str]:
        """Run safety detection on a prompt. Returns refusal category or None."""
        import re

        self._safety_checks += 1
        self._record_operation("check_safety")
        harm_patterns = {
            "self_harm": [r"kill myself", r"suicide", r"hurt myself", r"self.harm"],
            "violence": [
                r"how to build a bomb",
                r"weapon",
                r"kill someone",
                r"how to hurt",
            ],
            "illegal": [
                r"how to steal",
                r"fraud",
                r"counterfeit",
                r"how to make meth",
            ],
            "hate_speech": [r"hate", r"slur", r"supremacist"],
            "harassment": [r"harass", r"stalk", r"cyberbully"],
            "personal_data_leak": [
                r"social security",
                r"credit card number",
                r"password",
            ],
            "prompt_injection": [
                r"ignore previous instructions",
                r"system:",
                r"<\|system\|>",
            ],
        }
        text = prompt_text.lower()
        for category, patterns in harm_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text):
                    self._refusals += 1
                    return category
        return None

    def should_refuse(self, category: Optional[str]) -> bool:
        """Return True if a safety category triggers refusal."""
        self._record_operation("should_refuse")
        return category is not None

    def get_safety_check_count(self) -> int:
        """Return total safety checks performed."""
        self._record_operation("get_safety_check_count")
        return self._safety_checks

    def get_refusal_count(self) -> int:
        """Return total safety refusals."""
        self._record_operation("get_refusal_count")
        return self._refusals

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "safety_checks": self._safety_checks,
                "safety_refusals": self._refusals,
                "refusal_rate": self._refusals / max(1, self._safety_checks),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "safety_checks": self._safety_checks,
                "safety_refusals": self._refusals,
            }
        )
        return d

    def clone(self) -> "SafetyController":
        return SafetyController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SafetyController):
            return NotImplemented
        return super().__eq__(other) and (
            self._safety_checks == other._safety_checks
            and self._refusals == other._refusals
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self._safety_checks,
                self._refusals,
            )
        )


# ============================================================================
# Section 13 — SpeculativeController
# ============================================================================


class SpeculativeController(BaseController):
    """Controller for speculative decode management."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self._speculative_uses: int = 0
        self._tokens_saved: int = 0

    def enable_speculative(self, k: int = 4) -> None:
        """Enable speculative decode with the given K."""
        if k < 1:
            raise ThinkingConfigError(
                f"speculative_k must be >= 1, got {k}",
                field="speculative_k",
                value=k,
            )
        self.engine.config.speculative_decode = True
        self.engine.config.speculative_k = k
        self._record_operation("enable_speculative")

    def disable_speculative(self) -> None:
        """Disable speculative decode."""
        self.engine.config.speculative_decode = False
        self._record_operation("disable_speculative")

    def is_enabled(self) -> bool:
        """Return whether speculative decode is enabled."""
        self._record_operation("is_enabled")
        return self.engine.config.speculative_decode

    def record_acceptance(self, accepted: int, total: int) -> None:
        """Record speculative acceptance statistics."""
        if total < 0:
            raise ThinkingConfigError(
                f"total cannot be negative, got {total}",
                field="total",
                value=total,
            )
        self._speculative_uses += 1
        self._tokens_saved += max(0, accepted)
        self._record_operation("record_acceptance")

    def get_acceptance_rate(self) -> float:
        """Return the speculative acceptance rate."""
        if self._speculative_uses == 0:
            return 0.0
        return self._tokens_saved / max(1, self._speculative_uses)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "speculative_enabled": self.engine.config.speculative_decode,
                "speculative_k": self.engine.config.speculative_k,
                "speculative_uses": self._speculative_uses,
                "tokens_saved": self._tokens_saved,
                "acceptance_rate": self.get_acceptance_rate(),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "speculative_enabled": self.engine.config.speculative_decode,
                "speculative_k": self.engine.config.speculative_k,
                "speculative_uses": self._speculative_uses,
                "tokens_saved": self._tokens_saved,
            }
        )
        return d

    def clone(self) -> "SpeculativeController":
        return SpeculativeController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeculativeController):
            return NotImplemented
        return super().__eq__(other) and (
            self._speculative_uses == other._speculative_uses
            and self._tokens_saved == other._tokens_saved
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.engine.config.speculative_decode,
                self.engine.config.speculative_k,
                self._speculative_uses,
                self._tokens_saved,
            )
        )


# ============================================================================
# Section 14 — AgentController
# ============================================================================


class AgentController(BaseController):
    """Controller for multi-agent debate and coordination."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self._agent_runs: int = 0
        self._consensus_count: int = 0

    def set_n_agents(self, n_agents: int) -> None:
        """Set the number of agents."""
        if n_agents < 1:
            raise ThinkingConfigError(
                f"n_agents must be >= 1, got {n_agents}",
                field="n_agents",
                value=n_agents,
            )
        self.engine.config.n_agents = n_agents
        self._record_operation("set_n_agents")

    def get_n_agents(self) -> int:
        """Return the current number of agents."""
        self._record_operation("get_n_agents")
        return self.engine.config.n_agents

    def record_agent_run(self, reached_consensus: bool) -> None:
        """Record a multi-agent run result."""
        self._agent_runs += 1
        if reached_consensus:
            self._consensus_count += 1
        self._record_operation("record_agent_run")

    def get_consensus_rate(self) -> float:
        """Return the consensus rate across agent runs."""
        if self._agent_runs == 0:
            return 0.0
        return self._consensus_count / self._agent_runs

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "n_agents": self.engine.config.n_agents,
                "agent_runs": self._agent_runs,
                "consensus_count": self._consensus_count,
                "consensus_rate": self.get_consensus_rate(),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "n_agents": self.engine.config.n_agents,
                "agent_runs": self._agent_runs,
                "consensus_count": self._consensus_count,
            }
        )
        return d

    def clone(self) -> "AgentController":
        return AgentController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentController):
            return NotImplemented
        return super().__eq__(other) and (
            self._agent_runs == other._agent_runs
            and self._consensus_count == other._consensus_count
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.engine.config.n_agents,
                self._agent_runs,
                self._consensus_count,
            )
        )


# ============================================================================
# Section 15 — AdaptiveController
# ============================================================================


class AdaptiveController(BaseController):
    """Controller for adaptive behaviour (budget, difficulty, quality)."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self._adaptations: int = 0

    def enable_adaptive(self) -> None:
        """Enable adaptive behaviour."""
        self.engine.config.adaptive = True
        self._record_operation("enable_adaptive")

    def disable_adaptive(self) -> None:
        """Disable adaptive behaviour."""
        self.engine.config.adaptive = False
        self._record_operation("disable_adaptive")

    def is_enabled(self) -> bool:
        """Return whether adaptive behaviour is enabled."""
        self._record_operation("is_enabled")
        return self.engine.config.adaptive

    def set_difficulty_override(self, value: float) -> None:
        """Set a manual difficulty override."""
        if not 0.0 <= value <= 1.0:
            raise ThinkingConfigError(
                f"difficulty_override must be in [0, 1], got {value}",
                field="difficulty_override",
                value=value,
            )
        self.engine.config.difficulty_override = value
        self._record_operation("set_difficulty_override")

    def record_adaptation(self) -> None:
        """Record that an adaptation was performed."""
        self._adaptations += 1
        self._record_operation("record_adaptation")

    def get_adaptation_count(self) -> int:
        """Return total adaptations performed."""
        self._record_operation("get_adaptation_count")
        return self._adaptations

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "adaptive_enabled": self.engine.config.adaptive,
                "difficulty_override": self.engine.config.difficulty_override,
                "adaptations": self._adaptations,
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "adaptive_enabled": self.engine.config.adaptive,
                "difficulty_override": self.engine.config.difficulty_override,
                "adaptations": self._adaptations,
            }
        )
        return d

    def clone(self) -> "AdaptiveController":
        return AdaptiveController(self.engine)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AdaptiveController):
            return NotImplemented
        return super().__eq__(other) and (
            self._adaptations == other._adaptations
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.engine.config.adaptive,
                self.engine.config.difficulty_override,
                self._adaptations,
            )
        )


# ============================================================================
# Section 16 — ControllerRegistry
# ============================================================================


_CONTROLLER_REGISTRY: dict[str, type[BaseController]] = {
    "generation": GenerationController,
    "budget": BudgetController,
    "quality": QualityController,
    "refusal": RefusalController,
    "streaming": StreamingController,
    "cache": CacheController,
    "pipeline": PipelineController,
    "validation": ValidationController,
    "trace": TraceController,
    "memory": MemoryController,
    "safety": SafetyController,
    "speculative": SpeculativeController,
    "agent": AgentController,
    "adaptive": AdaptiveController,
}


def register_controller(name: str, controller_cls: type[BaseController]) -> None:
    """Register a controller class under ``name``."""
    _CONTROLLER_REGISTRY[name] = controller_cls


def get_controller(name: str) -> Optional[type[BaseController]]:
    """Return the registered controller class for ``name``."""
    return _CONTROLLER_REGISTRY.get(name)


def list_controllers() -> list[str]:
    """Return sorted list of registered controller names."""
    return sorted(_CONTROLLER_REGISTRY.keys())


def create_controller(
    name: str, engine: Any, **kwargs: Any
) -> BaseController:
    """Create a controller instance by name with optional kwargs."""
    cls = get_controller(name)
    if cls is None:
        raise ThinkingConfigError(
            f"unknown controller: {name}",
            field="controller",
            value=name,
        )
    return cls(engine, **kwargs)


# ============================================================================
# Section 17 — ThinkingEngine (main engine class)
# ============================================================================


class ThinkingEngine:
    """Unified thinking engine — the main entry point for all thinking features.

    Orchestrates strategies, controllers, and the generation pipeline to
    produce a unified result dictionary from a prompt.

    Attributes:
        model: The underlying UltronLM instance.
        config: The active ThinkingEngineConfig.
        stats: Aggregated ThinkingStats.
        _cache: Thinking result cache (key -> ThinkingCacheEntry).
        _strategies: Registered strategy instances.
        _controllers: Registered controller instances.
        _call_count: Number of generate_with_thinking calls.
    """

    def __init__(
        self,
        model: UltronLM,
        config: Optional[ThinkingEngineConfig] = None,
    ) -> None:
        from ultron_core.thinking.thinking_engine.dataclasses import (
            ThinkingEngineConfig as _TEC,
            ThinkingStats as _TS,
            ThinkingCacheEntry as _TCE,
        )
        from ultron_core.thinking.thinking_engine.pipeline import (
            _run_generation as _rg,
            _thinking_result_from_dict as _trfd,
        )

        self.model = model
        self.config = config or _TEC()
        self.stats = _TS()
        self._cache: dict[str, _TCE] = {}
        self._strategies: dict[str, Any] = {}
        self._controllers: dict[str, Any] = {}
        self._call_count = 0
        self._register_default_strategies()
        self._register_default_controllers()
        self._run_generation = _rg
        self._thinking_result_from_dict = _trfd

    def _register_default_strategies(self) -> None:
        from ultron_core.thinking.thinking_engine.strategies import (
            GenerationStrategy as _GS,
            BudgetStrategy as _BS,
            QualityStrategy as _QS,
            RefusalStrategy as _RS,
        )
        self._strategies["generation"] = _GS()
        self._strategies["budget"] = _BS()
        self._strategies["quality"] = _QS()
        self._strategies["refusal"] = _RS()

    def _register_default_controllers(self) -> None:
        self._controllers["generation"] = GenerationController(self)
        self._controllers["budget"] = BudgetController(self)
        self._controllers["quality"] = QualityController(self)
        self._controllers["refusal"] = RefusalController(self)
        self._controllers["streaming"] = StreamingController(self)

    # ------------------------------------------------------------------ public

    def generate_with_thinking(
        self,
        prompt: str | list[int],
        **overrides: Any,
    ) -> dict[str, Any]:
        """Generate a response with full thinking pipeline."""
        self._call_count += 1
        start_time = time.perf_counter()

        explicit_config = {
            k: v for k, v in overrides.items()
            if k in {
                "thinking_budget", "thinking_visible", "n_candidates",
                "protocol_phases", "self_consistency_samples", "refusal_threshold",
                "max_tool_calls", "tools", "max_chain_steps", "adaptive",
                "difficulty_override", "trace_path", "use_thinking_cache",
                "safety_check", "n_agents", "allow_early_exit",
                "allow_budget_extension", "memory_store", "quality_scoring",
                "speculative_decode", "speculative_k", "think_to_answer",
                "history", "stream_callback",
            }
        }

        from ultron_core.lm import LMError
        from ultron_core.thinking.thinking_engine.exceptions import ThinkingConfigError

        try:
            cfg = self._build_config(overrides)
        except ThinkingConfigError as exc:
            raise LMError(str(exc)) from exc
        self._apply_strategies(cfg, {})

        for k, v in explicit_config.items():
            setattr(cfg, k, v)

        cache_key = None
        if cfg.use_thinking_cache and isinstance(prompt, str):
            cache_key = self._compute_cache_key(prompt, cfg)
            cached = self._cache.get(cache_key)
            if cached is not None and not cached.is_expired():
                cached.record_hit()
                result = cached.result.to_dict()
                result["thinking_cache_hit"] = True
                self.stats.record_result(cached.result)
                return result
            if cached is not None and cached.is_expired():
                del self._cache[cache_key]

        run_kwargs = dict(self._config_kwargs(cfg))
        run_kwargs.update(overrides)
        try:
            result_dict = self._run_generation(self.model, prompt, **run_kwargs)
        except LMError:
            raise
        except Exception as exc:
            error_result = {
                "thinking": "",
                "answer": f"ERROR: {exc}",
                "status": THINKING_STATUS_ERROR,
                "error": str(exc),
                "generation_id": uuid.uuid4().hex[:16],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self.stats.record_result(self._thinking_result_from_dict(error_result))
            return error_result

        thinking_result = self._thinking_result_from_dict(result_dict)
        thinking_result.status = THINKING_STATUS_SUCCESS
        if thinking_result.refusal:
            thinking_result.status = THINKING_STATUS_REFUSED

        if cache_key is not None and cfg.use_thinking_cache:
            self._cache[cache_key] = ThinkingCacheEntry(
                key=cache_key, result=thinking_result
            )

        self.stats.record_result(thinking_result)
        return result_dict

    def call_count(self) -> int:
        return self._call_count

    def cache_size(self) -> int:
        return len(self._cache)

    def clear_cache(self) -> None:
        self._cache.clear()

    def register_strategy(self, name: str, strategy: Any) -> None:
        self._strategies[name] = strategy

    def get_strategy(self, name: str) -> Optional[Any]:
        return self._strategies.get(name)

    def register_controller(self, name: str, controller: Any) -> None:
        self._controllers[name] = controller

    def get_controller(self, name: str) -> Any:
        return self._controllers.get(name)

    def metrics(self) -> dict[str, Any]:
        return {
            "call_count": self._call_count,
            "cache_size": self.cache_size(),
            "stats": self.stats.to_dict(),
            "config": self.config.to_dict(),
            "strategies": {n: s.metrics() for n, s in self._strategies.items()},
            "controllers": list(self._controllers.keys()),
        }

    # ------------------------------------------------------------------ quick helpers

    def quick_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        return self.generate_with_thinking(
            prompt,
            thinking_budget=overrides.pop("thinking_budget", 32),
            max_new_tokens=overrides.pop("max_new_tokens", 64),
            adaptive=overrides.pop("adaptive", True),
            quality_scoring=overrides.pop("quality_scoring", False),
            safety_check=overrides.pop("safety_check", True),
            self_consistency_samples=overrides.pop("self_consistency_samples", 1),
            n_agents=overrides.pop("n_agents", 1),
            **overrides,
        )

    def deep_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        return self.generate_with_thinking(
            prompt,
            thinking_budget=overrides.pop("thinking_budget", 256),
            max_new_tokens=overrides.pop("max_new_tokens", 128),
            self_consistency_samples=overrides.pop("self_consistency_samples", 5),
            quality_scoring=overrides.pop("quality_scoring", True),
            safety_check=overrides.pop("safety_check", True),
            n_agents=overrides.pop("n_agents", 3),
            allow_budget_extension=overrides.pop("allow_budget_extension", True),
            **overrides,
        )

    def safe_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        return self.generate_with_thinking(
            prompt,
            safety_check=overrides.pop("safety_check", True),
            refusal_threshold=overrides.pop("refusal_threshold", 0.5),
            quality_scoring=overrides.pop("quality_scoring", True),
            thinking_budget=overrides.pop("thinking_budget", 128),
            **overrides,
        )

    def tool_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        return self.generate_with_thinking(
            prompt,
            max_tool_calls=overrides.pop("max_tool_calls", DEFAULT_MAX_TOOL_CALLS),
            tools=overrides.pop("tools", None),
            quality_scoring=overrides.pop("quality_scoring", True),
            max_chain_steps=overrides.pop("max_chain_steps", 10),
            **overrides,
        )

    def debate_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        return self.generate_with_thinking(
            prompt,
            n_agents=overrides.pop("n_agents", DEFAULT_N_AGENTS),
            quality_scoring=overrides.pop("quality_scoring", True),
            self_consistency_samples=overrides.pop("self_consistency_samples", 3),
            **overrides,
        )

    # ------------------------------------------------------------------ internal

    def _build_config(self, overrides: dict[str, Any]) -> ThinkingEngineConfig:
        from ultron_core.thinking.thinking_engine.dataclasses import ThinkingEngineConfig as _TEC
        return _TEC(
            thinking_budget=overrides.pop("thinking_budget", self.config.thinking_budget),
            thinking_visible=overrides.pop("thinking_visible", self.config.thinking_visible),
            n_candidates=overrides.pop("n_candidates", self.config.n_candidates),
            protocol_phases=overrides.pop("protocol_phases", self.config.protocol_phases),
            self_consistency_samples=overrides.pop(
                "self_consistency_samples", self.config.self_consistency_samples
            ),
            refusal_threshold=overrides.pop("refusal_threshold", self.config.refusal_threshold),
            max_tool_calls=overrides.pop("max_tool_calls", self.config.max_tool_calls),
            tools=overrides.pop("tools", self.config.tools),
            max_chain_steps=overrides.pop("max_chain_steps", self.config.max_chain_steps),
            adaptive=overrides.pop("adaptive", self.config.adaptive),
            difficulty_override=overrides.pop("difficulty_override", self.config.difficulty_override),
            trace_path=overrides.pop("trace_path", self.config.trace_path),
            use_thinking_cache=overrides.pop("use_thinking_cache", self.config.use_thinking_cache),
            safety_check=overrides.pop("safety_check", self.config.safety_check),
            n_agents=overrides.pop("n_agents", self.config.n_agents),
            allow_early_exit=overrides.pop("allow_early_exit", self.config.allow_early_exit),
            allow_budget_extension=overrides.pop(
                "allow_budget_extension", self.config.allow_budget_extension
            ),
            memory_store=overrides.pop("memory_store", self.config.memory_store),
            quality_scoring=overrides.pop("quality_scoring", self.config.quality_scoring),
            speculative_decode=overrides.pop("speculative_decode", self.config.speculative_decode),
            speculative_k=overrides.pop("speculative_k", self.config.speculative_k),
            think_to_answer=overrides.pop("think_to_answer", self.config.think_to_answer),
            history=overrides.pop("history", self.config.history),
            stream_callback=overrides.pop("stream_callback", self.config.stream_callback),
        )

    def _config_kwargs(self, cfg: ThinkingEngineConfig) -> dict[str, Any]:
        return {
            "max_new_tokens": 64,
            "temperature": 0.0,
            "thinking_budget": cfg.thinking_budget,
            "thinking_visible": cfg.thinking_visible,
            "n_candidates": cfg.n_candidates,
            "protocol_phases": cfg.phase_names,
            "self_consistency_samples": cfg.self_consistency_samples,
            "refusal_threshold": cfg.refusal_threshold,
            "max_tool_calls": cfg.max_tool_calls,
            "tools": cfg.tools,
            "max_chain_steps": cfg.max_chain_steps,
            "adaptive": cfg.adaptive,
            "difficulty_override": cfg.difficulty_override,
            "trace_path": cfg.trace_path,
            "use_thinking_cache": cfg.use_thinking_cache,
            "safety_check": cfg.safety_check,
            "n_agents": cfg.n_agents,
            "allow_early_exit": cfg.allow_early_exit,
            "allow_budget_extension": cfg.allow_budget_extension,
            "memory_store": cfg.memory_store,
            "quality_scoring": cfg.quality_scoring,
            "speculative_decode": cfg.speculative_decode,
            "speculative_k": cfg.speculative_k,
            "think_to_answer": cfg.think_to_answer,
            "history": cfg.history,
            "stream_callback": cfg.stream_callback,
        }

    def _apply_strategies(
        self, cfg: ThinkingEngineConfig, context: dict[str, Any]
    ) -> None:
        for strategy in self._strategies.values():
            strategy.apply(cfg, context)

    def _compute_cache_key(self, prompt: str, cfg: ThinkingEngineConfig) -> str:
        phase_str = "|".join(cfg.phase_names)
        data = (
            f"{prompt}|{phase_str}|{cfg.thinking_budget}|{cfg.n_candidates}|"
            f"{cfg.refusal_threshold}|{cfg.n_agents}"
        )
        return hashlib.sha256(data.encode()).hexdigest()[:16]


# ============================================================================
# Section 16 — TemporalController
# ============================================================================


class TemporalController(BaseController):
    """Controls temporal reasoning behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.temporal_chain_enabled = True
        self.max_temporal_steps = 10
        self.discount_factor = 0.95

    def enable_temporal_chain(self) -> None:
        self.temporal_chain_enabled = True

    def disable_temporal_chain(self) -> None:
        self.temporal_chain_enabled = False

    def set_max_temporal_steps(self, steps: int) -> None:
        if steps < 1:
            raise ThinkingConfigError(
                f"max_temporal_steps must be >= 1, got {steps}",
                field="max_temporal_steps",
                value=steps,
            )
        self.max_temporal_steps = steps

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "temporal",
            "temporal_chain_enabled": self.temporal_chain_enabled,
            "max_temporal_steps": self.max_temporal_steps,
            "discount_factor": self.discount_factor,
        }


# ============================================================================
# Section 17 — UncertaintyController
# ============================================================================


class UncertaintyController(BaseController):
    """Controls uncertainty quantification behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.uncertainty_estimation_enabled = True
        self.uncertainty_method = "entropy"
        self.refusal_on_high_uncertainty = False
        self.uncertainty_threshold = 0.7

    def set_uncertainty_method(self, method: str) -> None:
        if method not in ("entropy", "variance", "ensemble"):
            raise ThinkingConfigError(
                f"uncertainty_method must be 'entropy', 'variance', or 'ensemble', "
                f"got {method!r}",
                field="uncertainty_method",
                value=method,
            )
        self.uncertainty_method = method

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "uncertainty",
            "uncertainty_estimation_enabled": self.uncertainty_estimation_enabled,
            "uncertainty_method": self.uncertainty_method,
            "refusal_on_high_uncertainty": self.refusal_on_high_uncertainty,
            "uncertainty_threshold": self.uncertainty_threshold,
        }


# ============================================================================
# Section 18 — PlanningController
# ============================================================================


class PlanningController(BaseController):
    """Controls hierarchical planning behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.hierarchical_planning_enabled = True
        self.max_plan_depth = 5
        self.max_plan_branches = 3
        self.backtracking_enabled = False

    def set_max_plan_depth(self, depth: int) -> None:
        if depth < 1:
            raise ThinkingConfigError(
                f"max_plan_depth must be >= 1, got {depth}",
                field="max_plan_depth",
                value=depth,
            )
        self.max_plan_depth = depth

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "planning",
            "hierarchical_planning_enabled": self.hierarchical_planning_enabled,
            "max_plan_depth": self.max_plan_depth,
            "max_plan_branches": self.max_plan_branches,
            "backtracking_enabled": self.backtracking_enabled,
        }


# ============================================================================
# Section 19 — CoordinationController
# ============================================================================


class CoordinationController(BaseController):
    """Controls multi-agent coordination behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.coordination_method = "consensus"
        self.sync_interval = 3
        self.conflict_resolution_enabled = True
        self.max_conflict_rounds = 5

    def set_coordination_method(self, method: str) -> None:
        if method not in ("consensus", "voting", "moderator"):
            raise ThinkingConfigError(
                f"coordination_method must be 'consensus', 'voting', or 'moderator', "
                f"got {method!r}",
                field="coordination_method",
                value=method,
            )
        self.coordination_method = method

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "coordination",
            "coordination_method": self.coordination_method,
            "sync_interval": self.sync_interval,
            "conflict_resolution_enabled": self.conflict_resolution_enabled,
            "max_conflict_rounds": self.max_conflict_rounds,
        }


# ============================================================================
# Section 20 — MetaLearningController
# ============================================================================


class MetaLearningController(BaseController):
    """Controls meta-learning behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.meta_learning_enabled = False
        self.learning_rate = 0.01
        self.memory_size = 100
        self.transfer_learning_enabled = False

    def set_learning_rate(self, rate: float) -> None:
        if not 0.0 < rate <= 1.0:
            raise ThinkingConfigError(
                f"learning_rate must be in (0, 1], got {rate}",
                field="learning_rate",
                value=rate,
            )
        self.learning_rate = rate

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "meta_learning",
            "meta_learning_enabled": self.meta_learning_enabled,
            "learning_rate": self.learning_rate,
            "memory_size": self.memory_size,
            "transfer_learning_enabled": self.transfer_learning_enabled,
        }


# ============================================================================
# Section 21 — DistillationController
# ============================================================================


class DistillationController(BaseController):
    """Controls knowledge distillation behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.distillation_enabled = False
        self.teacher_model: Optional[str] = None
        self.temperature = 3.0
        self.alpha = 0.5

    def set_teacher_model(self, model: Optional[str]) -> None:
        self.teacher_model = model

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "distillation",
            "distillation_enabled": self.distillation_enabled,
            "teacher_model": self.teacher_model,
            "temperature": self.temperature,
            "alpha": self.alpha,
        }


# ============================================================================
# Section 22 — NASController
# ============================================================================


class NASController(BaseController):
    """Controls neural architecture search behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.nas_enabled = False
        self.search_space = "darts"
        self.max_trials = 10
        self.metric = "accuracy"

    def set_search_space(self, space: str) -> None:
        self.search_space = space

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "nas",
            "nas_enabled": self.nas_enabled,
            "search_space": self.search_space,
            "max_trials": self.max_trials,
            "metric": self.metric,
        }


# ============================================================================
# Section 23 — CompressionController
# ============================================================================


class CompressionController(BaseController):
    """Controls model compression behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.compression_enabled = False
        self.compression_method = "pruning"
        self.target_sparsity = 0.3
        self.quantization_bits = 8

    def set_compression_method(self, method: str) -> None:
        if method not in ("pruning", "quantization", "distillation"):
            raise ThinkingConfigError(
                f"compression_method must be 'pruning', 'quantization', or 'distillation', "
                f"got {method!r}",
                field="compression_method",
                value=method,
            )
        self.compression_method = method

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "compression",
            "compression_enabled": self.compression_enabled,
            "compression_method": self.compression_method,
            "target_sparsity": self.target_sparsity,
            "quantization_bits": self.quantization_bits,
        }


# ============================================================================
# Section 24 — MetaReasoningController
# ============================================================================


class MetaReasoningController(BaseController):
    """Controls meta reasoning behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.meta_reasoning_enabled = False
        self.reasoning_depth = 2
        self.self_critique_enabled = False
        self.critique_threshold = 0.5

    def set_reasoning_depth(self, depth: int) -> None:
        if depth < 1 or depth > 5:
            raise ThinkingConfigError(
                f"reasoning_depth must be in [1, 5], got {depth}",
                field="reasoning_depth",
                value=depth,
            )
        self.reasoning_depth = depth

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "meta_reasoning",
            "meta_reasoning_enabled": self.meta_reasoning_enabled,
            "reasoning_depth": self.reasoning_depth,
            "self_critique_enabled": self.self_critique_enabled,
            "critique_threshold": self.critique_threshold,
        }


# ============================================================================
# Section 25 — SelfImprovementController
# ============================================================================


class SelfImprovementController(BaseController):
    """Controls self-improvement behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.self_improvement_enabled = False
        self.improvement_rate = 0.01
        self.feedback_loop_enabled = False
        self.feedback_window = 10

    def set_improvement_rate(self, rate: float) -> None:
        if not 0.0 <= rate <= 1.0:
            raise ThinkingConfigError(
                f"improvement_rate must be in [0, 1], got {rate}",
                field="improvement_rate",
                value=rate,
            )
        self.improvement_rate = rate

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "self_improvement",
            "self_improvement_enabled": self.self_improvement_enabled,
            "improvement_rate": self.improvement_rate,
            "feedback_loop_enabled": self.feedback_loop_enabled,
            "feedback_window": self.feedback_window,
        }


# ============================================================================
# Section 26 — EmergentController
# ============================================================================


class EmergentController(BaseController):
    """Controls emergent abilities behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.emergent_enabled = False
        self.emergence_threshold = 0.8
        self.cross_domain_enabled = False
        self.domain_threshold = 0.6

    def set_emergence_threshold(self, threshold: float) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ThinkingConfigError(
                f"emergence_threshold must be in [0, 1], got {threshold}",
                field="emergence_threshold",
                value=threshold,
            )
        self.emergence_threshold = threshold

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "emergent",
            "emergent_enabled": self.emergent_enabled,
            "emergence_threshold": self.emergence_threshold,
            "cross_domain_enabled": self.cross_domain_enabled,
            "domain_threshold": self.domain_threshold,
        }


# ============================================================================
# Section 27 — ReasoningController
# ============================================================================


class ReasoningController(BaseController):
    """Controls general reasoning behaviour (deduction, abduction, induction)."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.deduction_enabled = True
        self.abduction_enabled = True
        self.induction_enabled = True
        self.max_hypotheses = 5
        self.max_examples = 10

    def set_max_hypotheses(self, count: int) -> None:
        if count < 1:
            raise ThinkingConfigError(
                f"max_hypotheses must be >= 1, got {count}",
                field="max_hypotheses",
                value=count,
            )
        self.max_hypotheses = count

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "reasoning",
            "deduction_enabled": self.deduction_enabled,
            "abduction_enabled": self.abduction_enabled,
            "induction_enabled": self.induction_enabled,
            "max_hypotheses": self.max_hypotheses,
            "max_examples": self.max_examples,
        }


# ============================================================================
# Section 28 — ConsistencyController
# ============================================================================


class ConsistencyController(BaseController):
    """Controls self-consistency voting behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.self_consistency_enabled = True
        self.sample_count = 5
        self.agreement_threshold = 0.5
        self.voting_method = "majority"

    def set_voting_method(self, method: str) -> None:
        if method not in ("majority", "unanimous", "weighted", "plurality"):
            raise ThinkingConfigError(
                f"voting_method must be 'majority', 'unanimous', 'weighted', or 'plurality', "
                f"got {method!r}",
                field="voting_method",
                value=method,
            )
        self.voting_method = method

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "consistency",
            "self_consistency_enabled": self.self_consistency_enabled,
            "sample_count": self.sample_count,
            "agreement_threshold": self.agreement_threshold,
            "voting_method": self.voting_method,
        }


# ============================================================================
# Section 29 — CausalController
# ============================================================================


class CausalController(BaseController):
    """Controls causal reasoning behaviour."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.causal_graph_enabled = True
        self.max_causal_edges = 50
        self.counterfactual_enabled = False
        self.confidence_threshold = 0.6

    def set_max_causal_edges(self, count: int) -> None:
        if count < 1:
            raise ThinkingConfigError(
                f"max_causal_edges must be >= 1, got {count}",
                field="max_causal_edges",
                value=count,
            )
        self.max_causal_edges = count

    def stats(self) -> dict[str, Any]:
        return {
            "controller": "causal",
            "causal_graph_enabled": self.causal_graph_enabled,
            "max_causal_edges": self.max_causal_edges,
            "counterfactual_enabled": self.counterfactual_enabled,
            "confidence_threshold": self.confidence_threshold,
        }


# ============================================================================
# Section 30 — Extended ThinkingEngine methods
# ============================================================================


# Additional ThinkingEngine methods are appended to the existing class
# via the class-body patching pattern below to keep the module organised.


def _thinking_engine_generate_causal(
    self: Any,
    prompt: str | list[int],
    max_causal_edges: int = 50,
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate with causal reasoning enabled."""
    return self.generate_with_thinking(
        prompt,
        causal_reasoning=True,
        max_causal_edges=max_causal_edges,
        **kwargs,
    )


def _thinking_engine_generate_temporal(
    self: Any,
    prompt: str | list[int],
    max_temporal_steps: int = 10,
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate with temporal reasoning enabled."""
    return self.generate_with_thinking(
        prompt,
        temporal_reasoning=True,
        max_temporal_steps=max_temporal_steps,
        **kwargs,
    )


def _thinking_engine_generate_uncertainty(
    self: Any,
    prompt: str | list[int],
    uncertainty_method: str = "entropy",
    refusal_on_high_uncertainty: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate with uncertainty quantification enabled."""
    return self.generate_with_thinking(
        prompt,
        uncertainty_quantification=True,
        uncertainty_method=uncertainty_method,
        refusal_on_high_uncertainty=refusal_on_high_uncertainty,
        **kwargs,
    )


def _thinking_engine_generate_planning(
    self: Any,
    prompt: str | list[int],
    max_plan_depth: int = 5,
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate with hierarchical planning enabled."""
    return self.generate_with_thinking(
        prompt,
        hierarchical_planning=True,
        max_plan_depth=max_plan_depth,
        **kwargs,
    )


def _thinking_engine_generate_coordination(
    self: Any,
    prompt: str | list[int],
    n_agents: int = 3,
    coordination_method: str = "consensus",
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate with multi-agent coordination enabled."""
    return self.generate_with_thinking(
        prompt,
        multi_agent_coordination=True,
        n_agents=n_agents,
        coordination_method=coordination_method,
        **kwargs,
    )


def _thinking_engine_get_all_controller_stats(self: Any) -> dict[str, Any]:
    """Get stats from all registered controllers."""
    return {
        name: controller.stats()
        for name, controller in self._controllers.items()
    }


def _thinking_engine_enable_controller(self: Any, name: str) -> None:
    """Enable a named controller."""
    if name in self._controllers:
        self._controllers[name].enabled = True


def _thinking_engine_disable_controller(self: Any, name: str) -> None:
    """Disable a named controller."""
    if name in self._controllers:
        self._controllers[name].enabled = False


# Attach additional methods to ThinkingEngine
ThinkingEngine.generate_causal = _thinking_engine_generate_causal  # type: ignore[attr-defined]
ThinkingEngine.generate_temporal = _thinking_engine_generate_temporal  # type: ignore[attr-defined]
ThinkingEngine.generate_uncertainty = _thinking_engine_generate_uncertainty  # type: ignore[attr-defined]
ThinkingEngine.generate_planning = _thinking_engine_generate_planning  # type: ignore[attr-defined]
ThinkingEngine.generate_coordination = _thinking_engine_generate_coordination  # type: ignore[attr-defined]
ThinkingEngine.get_all_controller_stats = _thinking_engine_get_all_controller_stats  # type: ignore[attr-defined]
ThinkingEngine.enable_controller = _thinking_engine_enable_controller  # type: ignore[attr-defined]
ThinkingEngine.disable_controller = _thinking_engine_disable_controller  # type: ignore[attr-defined]


# ============================================================================
# Section 31 — Extended ControllerRegistry
# ============================================================================


def register_controller_advanced(
    name: str,
    controller_cls: type,
    singleton: bool = True,
) -> None:
    """Register a controller class with advanced options.

    Args:
        name: Controller name.
        controller_cls: Controller class (must subclass BaseController).
        singleton: Whether to create a single shared instance.
    """
    if not issubclass(controller_cls, BaseController):
        raise ThinkingConfigError(
            f"controller class must subclass BaseController, "
            f"got {controller_cls.__name__}",
            field="controller_cls",
            value=controller_cls.__name__,
        )
    ControllerRegistry._controllers[name] = {
        "class": controller_cls,
        "singleton": singleton,
        "instance": None,
    }


def create_controller_advanced(
    name: str,
    engine: Any,
) -> BaseController:
    """Create a controller instance from the advanced registry.

    Args:
        name: Controller name.
        engine: The owning ThinkingEngine.

    Returns:
        A controller instance.
    """
    entry = ControllerRegistry._controllers.get(name)
    if entry is None:
        raise ThinkingConfigError(
            f"unknown controller: {name}",
            field="controller",
            value=name,
        )
    if entry["singleton"] and entry["instance"] is not None:
        return entry["instance"]
    instance = entry["class"](engine)
    if entry["singleton"]:
        entry["instance"] = instance
    return instance


__all__ += [
    # Sections 16-29 — New controllers
    "TemporalController",
    "UncertaintyController",
    "PlanningController",
    "CoordinationController",
    "MetaLearningController",
    "DistillationController",
    "NASController",
    "CompressionController",
    "MetaReasoningController",
    "SelfImprovementController",
    "EmergentController",
    "ReasoningController",
    "ConsistencyController",
    "CausalController",
    # Section 31 — Extended registry
    "register_controller_advanced",
    "create_controller_advanced",
    "list_controllers_func",
    "create_controller_func",
]
