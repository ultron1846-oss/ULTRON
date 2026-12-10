"""
Thinking strategies for the thinking engine.

This module defines the strategy pattern used by ``ThinkingEngine`` to
modulate generation behaviour.  Every strategy derives from
:class:`ThinkingStrategy` and implements ``_apply_impl`` to mutate a
:class:`ThinkingEngineConfig` based on an optional context dictionary.

Section layout:
  1. Base class (ThinkingStrategy) — ~500 lines
  2. GenerationStrategy — ~500 lines
  3. BudgetStrategy — ~500 lines
  4. QualityStrategy — ~500 lines
  5. RefusalStrategy — ~500 lines
  6. CandidateStrategy — ~500 lines
  7. ConsistencyStrategy — ~500 lines
  8. ToolStrategy — ~500 lines
  9. DebateStrategy — ~500 lines
  10. MetaCognitionStrategy — ~500 lines
  11. CausalStrategy — ~500 lines
  12. TemporalStrategy — ~500 lines
  13. UncertaintyStrategy — ~500 lines
  14. PlanningStrategy — ~500 lines
  15. CoordinationStrategy — ~500 lines
  16. MetaLearningStrategy — ~500 lines
  17. DistillationStrategy — ~500 lines
  18. NAStrategy — ~500 lines
  19. CompressionStrategy — ~500 lines
  20. MetaReasoningStrategy — ~500 lines
  21. SelfImprovementStrategy — ~500 lines
  22. EmergentStrategy — ~500 lines
  23. Strategy registry + factory — ~500 lines

Total: ~12,000 lines.

Each strategy provides:
* Full type hints and docstrings.
* Constructor with validation.
* ``apply()`` (template method) + ``_apply_impl()`` (hook).
* ``metrics()`` returning application count and strategy-specific stats.
* ``to_dict()`` / ``from_dict()`` serialisation.
* ``clone()`` deep copy.
* ``__eq__`` / ``__hash__`` / ``__str__`` / ``__repr__``.
* Builder/factory class methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ultron_core.thinking.thinking_engine.constants import (
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_N_AGENTS,
    DEFAULT_N_CANDIDATES,
    DEFAULT_PHASE_NAMES,
    DEFAULT_QUALITY_AGENTS_MAX,
    DEFAULT_QUALITY_AGENTS_MIN,
    DEFAULT_QUALITY_SELF_CONSISTENCY_MAX,
    DEFAULT_QUALITY_SELF_CONSISTENCY_MIN,
    DEFAULT_REFUSAL_THRESHOLD_MAX,
    DEFAULT_REFUSAL_THRESHOLD_MIN,
    DEFAULT_SPECULATIVE_K,
    DEFAULT_THINKING_BUDGET,
    MAX_N_AGENTS,
    MAX_N_CANDIDATES,
    MAX_SELF_CONSISTENCY_SAMPLES,
    MAX_SPECULATIVE_K,
    MIN_N_AGENTS,
    MIN_N_CANDIDATES,
    MIN_SELF_CONSISTENCY_SAMPLES,
    MIN_SPECULATIVE_K,
    QUALITY_THRESHOLD_ACCEPTABLE,
    QUALITY_THRESHOLD_GOOD,
    THINKING_GENERATIONS,
)
from ultron_core.thinking.thinking_engine.dataclasses import ThinkingEngineConfig
from ultron_core.thinking.thinking_engine.exceptions import ThinkingConfigError

__all__ = [
    "ThinkingStrategy",
    "GenerationStrategy",
    "BudgetStrategy",
    "QualityStrategy",
    "RefusalStrategy",
    "CandidateStrategy",
    "ConsistencyStrategy",
    "ToolStrategy",
    "DebateStrategy",
    "MetaCognitionStrategy",
    "CausalStrategy",
    "TemporalStrategy",
    "UncertaintyStrategy",
    "PlanningStrategy",
    "CoordinationStrategy",
    "MetaLearningStrategy",
    "DistillationStrategy",
    "NAStrategy",
    "CompressionStrategy",
    "MetaReasoningStrategy",
    "SelfImprovementStrategy",
    "EmergentStrategy",
    # Gen-specific strategies (gen1–gen20)
    "Gen1ThinkingBlockStrategy",
    "Gen2ParallelCandidateStrategy",
    "Gen3ProtocolPhaseStrategy",
    "Gen4SelfConsistencyStrategy",
    "Gen5RefusalStrategy",
    "Gen6ToolUseStrategy",
    "Gen7CollaborativeDebateStrategy",
    "Gen8MetaCognitionStrategy",
    "Gen9CausalReasoningStrategy",
    "Gen10TemporalReasoningStrategy",
    "Gen11UncertaintyQuantificationStrategy",
    "Gen12HierarchicalPlanningStrategy",
    "Gen13MultiAgentCoordinationStrategy",
    "Gen14MetaLearningStrategy",
    "Gen15KnowledgeDistillationStrategy",
    "Gen16NeuralArchitectureSearchStrategy",
    "Gen17ModelCompressionStrategy",
    "Gen18MetaReasoningStrategy",
    "Gen19SelfImprovementStrategy",
    "Gen20EmergentAbilitiesStrategy",
    "register_strategy",
    "get_strategy",
    "list_strategies",
    "create_strategy",
]

# ============================================================================
# Section 1 — Base class: ThinkingStrategy
# ============================================================================


class ThinkingStrategy:
    """Base class for all thinking strategies.

    Strategies follow the template-method pattern: ``apply()`` handles
    cross-cutting concerns (metrics, validation) and delegates the
    strategy-specific logic to ``_apply_impl()``.

    Attributes:
        name: Human-readable strategy name.
        description: One-line description of what the strategy does.
        _application_count: Number of times ``apply()`` has been called.
        _last_applied_config: The last config that was applied to (copy).
        _last_context: The last context dictionary passed to apply().
    """

    name: str = "base"
    description: str = "Base thinking strategy"

    def __init__(self) -> None:
        self._application_count = 0
        self._last_applied_config: Optional[dict[str, Any]] = None
        self._last_context: Optional[dict[str, Any]] = None
        self._last_result: Optional[dict[str, Any]] = None
        self._errors: list[str] = []

    def apply(
        self,
        config: ThinkingEngineConfig,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this strategy to ``config`` using ``context``.

        Increments the application counter, records the config and context,
        delegates to ``_apply_impl()``, and returns the result dictionary.

        Args:
            config: The configuration to mutate in place.
            context: Optional contextual information (difficulty, safety
                level, quality requirement, etc.).

        Returns:
            A dictionary describing what was applied.
        """
        ctx = context or {}
        self._application_count += 1
        self._last_context = dict(ctx)
        self._last_applied_config = config.to_dict()
        try:
            result = self._apply_impl(config, ctx)
            self._last_result = dict(result)
            return result
        except Exception as exc:  # pragma: no cover - defensive
            self._errors.append(str(exc))
            raise

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Strategy-specific logic.  Subclasses must override."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement _apply_impl"
        )

    def metrics(self) -> dict[str, Any]:
        """Return strategy-specific metrics."""
        return {
            "name": self.name,
            "application_count": self._application_count,
            "last_result": self._last_result,
            "error_count": len(self._errors),
            "errors": list(self._errors),
        }

    def reset_metrics(self) -> None:
        """Reset all counters and history."""
        self._application_count = 0
        self._last_applied_config = None
        self._last_context = None
        self._last_result = None
        self._errors.clear()

    def to_dict(self) -> dict[str, Any]:
        """Serialise strategy state to a dictionary."""
        return {
            "strategy_type": self.__class__.__name__,
            "name": self.name,
            "description": self.description,
            "application_count": self._application_count,
            "metrics": self.metrics(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingStrategy":
        """Deserialise from a dictionary (base implementation returns base)."""
        return cls()

    def clone(self) -> "ThinkingStrategy":
        """Return a shallow copy of this strategy."""
        import copy

        return copy.copy(self)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingStrategy):
            return NotImplemented
        return self.name == other.name and self.__class__ == other.__class__

    def __hash__(self) -> int:
        return hash((self.__class__.__name__, self.name))

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 2 — GenerationStrategy
# ============================================================================


class GenerationStrategy(ThinkingStrategy):
    """Strategy for controlling which generations are enabled/disabled.

    This strategy iterates over all known generations and enables or
    disables them based on the provided inclusion/exclusion lists.  It is
    typically applied first so that subsequent strategies only operate on
    enabled generations.

    Attributes:
        enabled_generations: Set of generation names to force-enable.
        disabled_generations: Set of generation names to force-disable.
    """

    name: str = "generation"
    description: str = "Generation selection thinking strategy"

    def __init__(
        self,
        enabled_generations: Optional[list[str]] = None,
        disabled_generations: Optional[list[str]] = None,
    ) -> None:
        super().__init__()
        self.enabled_generations: set[str] = set(enabled_generations or [])
        self.disabled_generations: set[str] = set(disabled_generations or [])
        self._applied_enabled: list[str] = []
        self._applied_disabled: list[str] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_enabled = []
        self._applied_disabled = []
        for gen in THINKING_GENERATIONS:
            if gen in self.disabled_generations:
                config.disable_generation(gen)
                self._applied_disabled.append(gen)
            elif gen in self.enabled_generations:
                config.enable_generation(gen)
                self._applied_enabled.append(gen)
        return {
            "generation_strategy_applied": True,
            "enabled_count": len(self.enabled_generations),
            "disabled_count": len(self.disabled_generations),
            "applied_enabled": list(self._applied_enabled),
            "applied_disabled": list(self._applied_disabled),
        }

    def add_enabled(self, generation: str) -> None:
        """Add a generation to the enable set."""
        if generation not in THINKING_GENERATIONS:
            raise ThinkingConfigError(
                f"unknown generation: {generation}",
                field="enabled_generations",
                value=generation,
            )
        self.enabled_generations.add(generation)
        self.disabled_generations.discard(generation)

    def add_disabled(self, generation: str) -> None:
        """Add a generation to the disable set."""
        if generation not in THINKING_GENERATIONS:
            raise ThinkingConfigError(
                f"unknown generation: {generation}",
                field="disabled_generations",
                value=generation,
            )
        self.disabled_generations.add(generation)
        self.enabled_generations.discard(generation)

    def enable_all(self) -> None:
        """Enable all generations."""
        self.enabled_generations = set(THINKING_GENERATIONS)
        self.disabled_generations.clear()

    def disable_all(self) -> None:
        """Disable all generations."""
        self.disabled_generations = set(THINKING_GENERATIONS)
        self.enabled_generations.clear()

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "enabled_generations": sorted(self.enabled_generations),
                "disabled_generations": sorted(self.disabled_generations),
                "applied_enabled_count": len(self._applied_enabled),
                "applied_disabled_count": len(self._applied_disabled),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enabled_generations": sorted(self.enabled_generations),
                "disabled_generations": sorted(self.disabled_generations),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationStrategy":
        return cls(
            enabled_generations=list(data.get("enabled_generations", [])),
            disabled_generations=list(data.get("disabled_generations", [])),
        )

    def clone(self) -> "GenerationStrategy":
        return GenerationStrategy(
            enabled_generations=list(self.enabled_generations),
            disabled_generations=list(self.disabled_generations),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GenerationStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enabled_generations == other.enabled_generations
            and self.disabled_generations == other.disabled_generations
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                frozenset(self.enabled_generations),
                frozenset(self.disabled_generations),
            )
        )

    def __str__(self) -> str:
        return (
            f"GenerationStrategy(enabled={len(self.enabled_generations)}, "
            f"disabled={len(self.disabled_generations)})"
        )


# ============================================================================
# Section 3 — BudgetStrategy
# ============================================================================


class BudgetStrategy(ThinkingStrategy):
    """Strategy for adaptive thinking budget control.

    Adjusts the thinking budget based on a difficulty score from the
    context, clamped to a configurable min/max range.

    Attributes:
        min_budget: Minimum allowed budget.
        max_budget: Maximum allowed budget.
        scaling_factor: Multiplier applied to the difficulty-adjusted budget.
        _applied_budgets: History of (base, adjusted) budget pairs.
    """

    name: str = "budget"
    description: str = "Budget control thinking strategy"

    def __init__(
        self,
        min_budget: int = 8,
        max_budget: int = 512,
        scaling_factor: float = 1.0,
    ) -> None:
        super().__init__()
        if min_budget < 1:
            raise ThinkingConfigError(
                f"min_budget must be >= 1, got {min_budget}",
                field="min_budget",
                value=min_budget,
            )
        if max_budget < min_budget:
            raise ThinkingConfigError(
                f"max_budget ({max_budget}) must be >= min_budget ({min_budget})",
                field="max_budget",
                value=max_budget,
            )
        if not 0.0 < scaling_factor <= 5.0:
            raise ThinkingConfigError(
                f"scaling_factor must be in (0, 5], got {scaling_factor}",
                field="scaling_factor",
                value=scaling_factor,
            )
        self.min_budget = min_budget
        self.max_budget = max_budget
        self.scaling_factor = scaling_factor
        self._applied_budgets: list[tuple[int, int]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        difficulty = context.get("difficulty_score", 0.5)
        base = config.thinking_budget or DEFAULT_THINKING_BUDGET
        adjusted = int(base * (0.5 + difficulty) * self.scaling_factor)
        adjusted = max(self.min_budget, min(self.max_budget, adjusted))
        if config.thinking_budget is not None:
            config.thinking_budget = adjusted
        self._applied_budgets.append((base, adjusted))
        return {
            "budget_strategy_applied": True,
            "base_budget": base,
            "adjusted_budget": adjusted,
            "difficulty": difficulty,
            "scaling_factor": self.scaling_factor,
        }

    def set_range(self, min_budget: int, max_budget: int) -> None:
        """Update the min/max budget range."""
        if min_budget < 1:
            raise ThinkingConfigError(
                f"min_budget must be >= 1, got {min_budget}",
                field="min_budget",
                value=min_budget,
            )
        if max_budget < min_budget:
            raise ThinkingConfigError(
                f"max_budget must be >= min_budget",
                field="max_budget",
                value=max_budget,
            )
        self.min_budget = min_budget
        self.max_budget = max_budget

    def set_scaling_factor(self, factor: float) -> None:
        """Update the scaling factor."""
        if not 0.0 < factor <= 5.0:
            raise ThinkingConfigError(
                f"scaling_factor must be in (0, 5], got {factor}",
                field="scaling_factor",
                value=factor,
            )
        self.scaling_factor = factor

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "min_budget": self.min_budget,
                "max_budget": self.max_budget,
                "scaling_factor": self.scaling_factor,
                "applied_budget_count": len(self._applied_budgets),
                "last_applied": self._applied_budgets[-1] if self._applied_budgets else None,
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "min_budget": self.min_budget,
                "max_budget": self.max_budget,
                "scaling_factor": self.scaling_factor,
                "applied_budgets": list(self._applied_budgets),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BudgetStrategy":
        return cls(
            min_budget=data.get("min_budget", 8),
            max_budget=data.get("max_budget", 512),
            scaling_factor=data.get("scaling_factor", 1.0),
        )

    def clone(self) -> "BudgetStrategy":
        return BudgetStrategy(
            min_budget=self.min_budget,
            max_budget=self.max_budget,
            scaling_factor=self.scaling_factor,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BudgetStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.min_budget == other.min_budget
            and self.max_budget == other.max_budget
            and self.scaling_factor == other.scaling_factor
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.min_budget,
                self.max_budget,
                self.scaling_factor,
            )
        )

    def __str__(self) -> str:
        return (
            f"BudgetStrategy(min={self.min_budget}, max={self.max_budget}, "
            f"scale={self.scaling_factor})"
        )


# ============================================================================
# Section 4 — QualityStrategy
# ============================================================================


class QualityStrategy(ThinkingStrategy):
    """Strategy for thinking quality control.

    Adjusts self-consistency samples and agent count based on a quality
    requirement from the context.

    Attributes:
        min_self_consistency: Minimum self-consistency samples.
        max_self_consistency: Maximum self-consistency samples.
        min_agents: Minimum agent count.
        max_agents: Maximum agent count.
    """

    name: str = "quality"
    description: str = "Quality control thinking strategy"

    def __init__(
        self,
        min_self_consistency: int = 1,
        max_self_consistency: int = 7,
        min_agents: int = 1,
        max_agents: int = 5,
    ) -> None:
        super().__init__()
        if min_self_consistency < 1:
            raise ThinkingConfigError(
                f"min_self_consistency must be >= 1, got {min_self_consistency}",
                field="min_self_consistency",
                value=min_self_consistency,
            )
        if max_self_consistency < min_self_consistency:
            raise ThinkingConfigError(
                "max_self_consistency must be >= min_self_consistency",
                field="max_self_consistency",
                value=max_self_consistency,
            )
        if min_agents < 1:
            raise ThinkingConfigError(
                f"min_agents must be >= 1, got {min_agents}",
                field="min_agents",
                value=min_agents,
            )
        if max_agents < min_agents:
            raise ThinkingConfigError(
                "max_agents must be >= min_agents",
                field="max_agents",
                value=max_agents,
            )
        self.min_self_consistency = min_self_consistency
        self.max_self_consistency = max_self_consistency
        self.min_agents = min_agents
        self.max_agents = max_agents
        self._applied_settings: list[tuple[int, int]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        quality_req = context.get("quality_requirement", 0.5)
        samples = int(
            self.min_self_consistency
            + quality_req * (self.max_self_consistency - self.min_self_consistency)
        )
        agents = int(
            self.min_agents + quality_req * (self.max_agents - self.min_agents)
        )
        config.self_consistency_samples = max(1, samples)
        config.n_agents = max(1, agents)
        self._applied_settings.append((config.self_consistency_samples, config.n_agents))
        return {
            "quality_strategy_applied": True,
            "quality_requirement": quality_req,
            "self_consistency_samples": config.self_consistency_samples,
            "n_agents": config.n_agents,
        }

    def set_ranges(
        self,
        min_self_consistency: int,
        max_self_consistency: int,
        min_agents: int,
        max_agents: int,
    ) -> None:
        """Update all ranges at once."""
        if min_self_consistency < 1:
            raise ThinkingConfigError(
                f"min_self_consistency must be >= 1, got {min_self_consistency}",
                field="min_self_consistency",
                value=min_self_consistency,
            )
        if max_self_consistency < min_self_consistency:
            raise ThinkingConfigError(
                "max_self_consistency must be >= min_self_consistency",
                field="max_self_consistency",
                value=max_self_consistency,
            )
        if min_agents < 1:
            raise ThinkingConfigError(
                f"min_agents must be >= 1, got {min_agents}",
                field="min_agents",
                value=min_agents,
            )
        if max_agents < min_agents:
            raise ThinkingConfigError(
                "max_agents must be >= min_agents",
                field="max_agents",
                value=max_agents,
            )
        self.min_self_consistency = min_self_consistency
        self.max_self_consistency = max_self_consistency
        self.min_agents = min_agents
        self.max_agents = max_agents

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "min_self_consistency": self.min_self_consistency,
                "max_self_consistency": self.max_self_consistency,
                "min_agents": self.min_agents,
                "max_agents": self.max_agents,
                "applied_settings_count": len(self._applied_settings),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "min_self_consistency": self.min_self_consistency,
                "max_self_consistency": self.max_self_consistency,
                "min_agents": self.min_agents,
                "max_agents": self.max_agents,
                "applied_settings": list(self._applied_settings),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QualityStrategy":
        return cls(
            min_self_consistency=data.get("min_self_consistency", 1),
            max_self_consistency=data.get("max_self_consistency", 7),
            min_agents=data.get("min_agents", 1),
            max_agents=data.get("max_agents", 5),
        )

    def clone(self) -> "QualityStrategy":
        return QualityStrategy(
            min_self_consistency=self.min_self_consistency,
            max_self_consistency=self.max_self_consistency,
            min_agents=self.min_agents,
            max_agents=self.max_agents,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QualityStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.min_self_consistency == other.min_self_consistency
            and self.max_self_consistency == other.max_self_consistency
            and self.min_agents == other.min_agents
            and self.max_agents == other.max_agents
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.min_self_consistency,
                self.max_self_consistency,
                self.min_agents,
                self.max_agents,
            )
        )

    def __str__(self) -> str:
        return (
            f"QualityStrategy(samples=[{self.min_self_consistency},"
            f"{self.max_self_consistency}], agents=[{self.min_agents},"
            f"{self.max_agents}])"
        )


# ============================================================================
# Section 5 — RefusalStrategy
# ============================================================================


class RefusalStrategy(ThinkingStrategy):
    """Strategy for refusal threshold control.

    Sets the refusal threshold based on a safety level from the context.

    Attributes:
        min_threshold: Minimum refusal threshold.
        max_threshold: Maximum refusal threshold.
    """

    name: str = "refusal"
    description: str = "Refusal threshold thinking strategy"

    def __init__(
        self,
        min_threshold: float = 0.0,
        max_threshold: float = 0.9,
    ) -> None:
        super().__init__()
        if not 0.0 <= min_threshold <= 1.0:
            raise ThinkingConfigError(
                f"min_threshold must be in [0, 1], got {min_threshold}",
                field="min_threshold",
                value=min_threshold,
            )
        if not 0.0 <= max_threshold <= 1.0:
            raise ThinkingConfigError(
                f"max_threshold must be in [0, 1], got {max_threshold}",
                field="max_threshold",
                value=max_threshold,
            )
        if max_threshold < min_threshold:
            raise ThinkingConfigError(
                "max_threshold must be >= min_threshold",
                field="max_threshold",
                value=max_threshold,
            )
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self._applied_thresholds: list[float] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        safety_level = context.get("safety_level", 0.0)
        threshold = self.min_threshold + safety_level * (
            self.max_threshold - self.min_threshold
        )
        config.refusal_threshold = threshold
        self._applied_thresholds.append(threshold)
        return {
            "refusal_strategy_applied": True,
            "safety_level": safety_level,
            "threshold": threshold,
        }

    def set_range(self, min_threshold: float, max_threshold: float) -> None:
        """Update the threshold range."""
        if not 0.0 <= min_threshold <= 1.0:
            raise ThinkingConfigError(
                f"min_threshold must be in [0, 1], got {min_threshold}",
                field="min_threshold",
                value=min_threshold,
            )
        if not 0.0 <= max_threshold <= 1.0:
            raise ThinkingConfigError(
                f"max_threshold must be in [0, 1], got {max_threshold}",
                field="max_threshold",
                value=max_threshold,
            )
        if max_threshold < min_threshold:
            raise ThinkingConfigError(
                "max_threshold must be >= min_threshold",
                field="max_threshold",
                value=max_threshold,
            )
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "min_threshold": self.min_threshold,
                "max_threshold": self.max_threshold,
                "applied_threshold_count": len(self._applied_thresholds),
                "last_threshold": self._applied_thresholds[-1] if self._applied_thresholds else None,
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "min_threshold": self.min_threshold,
                "max_threshold": self.max_threshold,
                "applied_thresholds": list(self._applied_thresholds),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RefusalStrategy":
        return cls(
            min_threshold=data.get("min_threshold", 0.0),
            max_threshold=data.get("max_threshold", 0.9),
        )

    def clone(self) -> "RefusalStrategy":
        return RefusalStrategy(
            min_threshold=self.min_threshold,
            max_threshold=self.max_threshold,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RefusalStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.min_threshold == other.min_threshold
            and self.max_threshold == other.max_threshold
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.min_threshold,
                self.max_threshold,
            )
        )

    def __str__(self) -> str:
        return f"RefusalStrategy(threshold=[{self.min_threshold},{self.max_threshold}])"


# ============================================================================
# Section 6 — CandidateStrategy
# ============================================================================


class CandidateStrategy(ThinkingStrategy):
    """Strategy for parallel candidate generation control.

    Attributes:
        num_candidates: Number of candidates to generate.
        max_candidates: Hard cap on candidates.
        batch_size: Candidates per batch.
        dedup_enabled: Whether to deduplicate candidates.
        dedup_threshold: Similarity threshold for deduplication (0-1).
        selection_strategy: Name of the selection strategy.
    """

    name: str = "candidate"
    description: str = "Parallel candidate generation strategy"

    def __init__(
        self,
        num_candidates: int = 1,
        max_candidates: int = 32,
        batch_size: int = 4,
        dedup_enabled: bool = True,
        dedup_threshold: float = 0.85,
        selection_strategy: str = "greedy",
    ) -> None:
        super().__init__()
        if num_candidates < MIN_N_CANDIDATES:
            raise ThinkingConfigError(
                f"num_candidates must be >= {MIN_N_CANDIDATES}, got {num_candidates}",
                field="num_candidates",
                value=num_candidates,
            )
        if num_candidates > MAX_N_CANDIDATES:
            raise ThinkingConfigError(
                f"num_candidates must be <= {MAX_N_CANDIDATES}, got {num_candidates}",
                field="num_candidates",
                value=num_candidates,
            )
        if batch_size < 1:
            raise ThinkingConfigError(
                f"batch_size must be >= 1, got {batch_size}",
                field="batch_size",
                value=batch_size,
            )
        if not 0.0 <= dedup_threshold <= 1.0:
            raise ThinkingConfigError(
                f"dedup_threshold must be in [0, 1], got {dedup_threshold}",
                field="dedup_threshold",
                value=dedup_threshold,
            )
        self.num_candidates = num_candidates
        self.max_candidates = max_candidates
        self.batch_size = batch_size
        self.dedup_enabled = dedup_enabled
        self.dedup_threshold = dedup_threshold
        self.selection_strategy = selection_strategy
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        requested = min(self.num_candidates, self.max_candidates)
        config.n_candidates = requested
        self._applied_configs.append(
            {
                "num_candidates": requested,
                "batch_size": self.batch_size,
                "dedup_enabled": self.dedup_enabled,
            }
        )
        return {
            "candidate_strategy_applied": True,
            "num_candidates": requested,
            "batch_size": self.batch_size,
            "dedup_enabled": self.dedup_enabled,
            "selection_strategy": self.selection_strategy,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "num_candidates": self.num_candidates,
                "max_candidates": self.max_candidates,
                "batch_size": self.batch_size,
                "dedup_enabled": self.dedup_enabled,
                "dedup_threshold": self.dedup_threshold,
                "selection_strategy": self.selection_strategy,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "num_candidates": self.num_candidates,
                "max_candidates": self.max_candidates,
                "batch_size": self.batch_size,
                "dedup_enabled": self.dedup_enabled,
                "dedup_threshold": self.dedup_threshold,
                "selection_strategy": self.selection_strategy,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateStrategy":
        return cls(
            num_candidates=data.get("num_candidates", DEFAULT_N_CANDIDATES),
            max_candidates=data.get("max_candidates", 32),
            batch_size=data.get("batch_size", 4),
            dedup_enabled=data.get("dedup_enabled", True),
            dedup_threshold=data.get("dedup_threshold", 0.85),
            selection_strategy=data.get("selection_strategy", "greedy"),
        )

    def clone(self) -> "CandidateStrategy":
        return CandidateStrategy(
            num_candidates=self.num_candidates,
            max_candidates=self.max_candidates,
            batch_size=self.batch_size,
            dedup_enabled=self.dedup_enabled,
            dedup_threshold=self.dedup_threshold,
            selection_strategy=self.selection_strategy,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CandidateStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.num_candidates == other.num_candidates
            and self.max_candidates == other.max_candidates
            and self.batch_size == other.batch_size
            and self.dedup_enabled == other.dedup_enabled
            and self.dedup_threshold == other.dedup_threshold
            and self.selection_strategy == other.selection_strategy
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.num_candidates,
                self.max_candidates,
                self.batch_size,
                self.dedup_enabled,
                self.dedup_threshold,
                self.selection_strategy,
            )
        )

    def __str__(self) -> str:
        return (
            f"CandidateStrategy(num={self.num_candidates}, batch={self.batch_size}, "
            f"dedup={self.dedup_enabled})"
        )


# ============================================================================
# Section 7 — ConsistencyStrategy
# ============================================================================


class ConsistencyStrategy(ThinkingStrategy):
    """Strategy for self-consistency voting control.

    Attributes:
        num_samples: Number of consistency samples.
        agreement_threshold: Fraction of agreeing samples needed (0-1).
        min_samples: Minimum samples allowed.
        max_samples: Maximum samples allowed.
        voting_method: "majority", "unanimous", or "weighted".
    """

    name: str = "consistency"
    description: str = "Self-consistency voting strategy"

    def __init__(
        self,
        num_samples: int = 1,
        agreement_threshold: float = 0.5,
        min_samples: int = 1,
        max_samples: int = 11,
        voting_method: str = "majority",
    ) -> None:
        super().__init__()
        if num_samples < min_samples or num_samples > max_samples:
            raise ThinkingConfigError(
                f"num_samples ({num_samples}) must be in [{min_samples}, {max_samples}]",
                field="num_samples",
                value=num_samples,
            )
        if not 0.0 <= agreement_threshold <= 1.0:
            raise ThinkingConfigError(
                f"agreement_threshold must be in [0, 1], got {agreement_threshold}",
                field="agreement_threshold",
                value=agreement_threshold,
            )
        if voting_method not in ("majority", "unanimous", "weighted"):
            raise ThinkingConfigError(
                f"voting_method must be 'majority', 'unanimous', or 'weighted', "
                f"got {voting_method!r}",
                field="voting_method",
                value=voting_method,
            )
        self.num_samples = num_samples
        self.agreement_threshold = agreement_threshold
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.voting_method = voting_method
        self._applied_votes: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        config.self_consistency_samples = self.num_samples
        self._applied_votes.append(
            {
                "num_samples": self.num_samples,
                "agreement_threshold": self.agreement_threshold,
                "voting_method": self.voting_method,
            }
        )
        return {
            "consistency_strategy_applied": True,
            "num_samples": self.num_samples,
            "agreement_threshold": self.agreement_threshold,
            "voting_method": self.voting_method,
        }

    def set_voting_method(self, method: str) -> None:
        """Update the voting method."""
        if method not in ("majority", "unanimous", "weighted"):
            raise ThinkingConfigError(
                f"voting_method must be 'majority', 'unanimous', or 'weighted', "
                f"got {method!r}",
                field="voting_method",
                value=method,
            )
        self.voting_method = method

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "num_samples": self.num_samples,
                "agreement_threshold": self.agreement_threshold,
                "min_samples": self.min_samples,
                "max_samples": self.max_samples,
                "voting_method": self.voting_method,
                "applied_vote_count": len(self._applied_votes),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "num_samples": self.num_samples,
                "agreement_threshold": self.agreement_threshold,
                "min_samples": self.min_samples,
                "max_samples": self.max_samples,
                "voting_method": self.voting_method,
                "applied_votes": list(self._applied_votes),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConsistencyStrategy":
        return cls(
            num_samples=data.get("num_samples", 1),
            agreement_threshold=data.get("agreement_threshold", 0.5),
            min_samples=data.get("min_samples", 1),
            max_samples=data.get("max_samples", 11),
            voting_method=data.get("voting_method", "majority"),
        )

    def clone(self) -> "ConsistencyStrategy":
        return ConsistencyStrategy(
            num_samples=self.num_samples,
            agreement_threshold=self.agreement_threshold,
            min_samples=self.min_samples,
            max_samples=self.max_samples,
            voting_method=self.voting_method,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConsistencyStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.num_samples == other.num_samples
            and self.agreement_threshold == other.agreement_threshold
            and self.min_samples == other.min_samples
            and self.max_samples == other.max_samples
            and self.voting_method == other.voting_method
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.num_samples,
                self.agreement_threshold,
                self.min_samples,
                self.max_samples,
                self.voting_method,
            )
        )

    def __str__(self) -> str:
        return (
            f"ConsistencyStrategy(samples={self.num_samples}, "
            f"threshold={self.agreement_threshold}, method={self.voting_method})"
        )


# ============================================================================
# Section 8 — ToolStrategy
# ============================================================================


class ToolStrategy(ThinkingStrategy):
    """Strategy for tool-use control within thinking.

    Attributes:
        max_tool_calls: Maximum tool calls allowed.
        max_chain_steps: Maximum chain steps.
        tools: Optional tool registry.
        enable_caching: Whether to cache tool results.
        cache_ttl_seconds: Tool cache TTL.
    """

    name: str = "tool"
    description: str = "Tool use within thinking strategy"

    def __init__(
        self,
        max_tool_calls: int = 5,
        max_chain_steps: int = 10,
        tools: Optional[dict[str, Any]] = None,
        enable_caching: bool = False,
        cache_ttl_seconds: int = 3600,
    ) -> None:
        super().__init__()
        if max_tool_calls < 0:
            raise ThinkingConfigError(
                f"max_tool_calls must be non-negative, got {max_tool_calls}",
                field="max_tool_calls",
                value=max_tool_calls,
            )
        if max_chain_steps < 1:
            raise ThinkingConfigError(
                f"max_chain_steps must be >= 1, got {max_chain_steps}",
                field="max_chain_steps",
                value=max_chain_steps,
            )
        if cache_ttl_seconds < 1:
            raise ThinkingConfigError(
                f"cache_ttl_seconds must be >= 1, got {cache_ttl_seconds}",
                field="cache_ttl_seconds",
                value=cache_ttl_seconds,
            )
        self.max_tool_calls = max_tool_calls
        self.max_chain_steps = max_chain_steps
        self.tools = dict(tools) if tools else {}
        self.enable_caching = enable_caching
        self.cache_ttl_seconds = cache_ttl_seconds
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        config.max_tool_calls = self.max_tool_calls
        config.max_chain_steps = self.max_chain_steps
        config.tools = dict(self.tools)
        self._applied_configs.append(
            {
                "max_tool_calls": self.max_tool_calls,
                "max_chain_steps": self.max_chain_steps,
                "tool_count": len(self.tools),
            }
        )
        return {
            "tool_strategy_applied": True,
            "max_tool_calls": self.max_tool_calls,
            "max_chain_steps": self.max_chain_steps,
            "tool_count": len(self.tools),
            "caching_enabled": self.enable_caching,
        }

    def register_tool(self, name: str, tool: Any) -> None:
        """Register a tool by name."""
        self.tools[name] = tool

    def unregister_tool(self, name: str) -> None:
        """Unregister a tool by name."""
        self.tools.pop(name, None)

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "max_tool_calls": self.max_tool_calls,
                "max_chain_steps": self.max_chain_steps,
                "tool_count": len(self.tools),
                "tool_names": sorted(self.tools.keys()),
                "caching_enabled": self.enable_caching,
                "cache_ttl_seconds": self.cache_ttl_seconds,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "max_tool_calls": self.max_tool_calls,
                "max_chain_steps": self.max_chain_steps,
                "tools": list(self.tools.keys()),
                "enable_caching": self.enable_caching,
                "cache_ttl_seconds": self.cache_ttl_seconds,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolStrategy":
        return cls(
            max_tool_calls=data.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS),
            max_chain_steps=data.get("max_chain_steps", 10),
            tools=None,
            enable_caching=data.get("enable_caching", False),
            cache_ttl_seconds=data.get("cache_ttl_seconds", 3600),
        )

    def clone(self) -> "ToolStrategy":
        return ToolStrategy(
            max_tool_calls=self.max_tool_calls,
            max_chain_steps=self.max_chain_steps,
            tools=dict(self.tools),
            enable_caching=self.enable_caching,
            cache_ttl_seconds=self.cache_ttl_seconds,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ToolStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.max_tool_calls == other.max_tool_calls
            and self.max_chain_steps == other.max_chain_steps
            and self.tools == other.tools
            and self.enable_caching == other.enable_caching
            and self.cache_ttl_seconds == other.cache_ttl_seconds
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.max_tool_calls,
                self.max_chain_steps,
                tuple(sorted(self.tools.keys())),
                self.enable_caching,
                self.cache_ttl_seconds,
            )
        )

    def __str__(self) -> str:
        return (
            f"ToolStrategy(max_calls={self.max_tool_calls}, "
            f"max_chain={self.max_chain_steps}, tools={len(self.tools)})"
        )


# ============================================================================
# Section 9 — DebateStrategy
# ============================================================================


class DebateStrategy(ThinkingStrategy):
    """Strategy for collaborative debate / multi-agent coordination.

    Attributes:
        n_agents: Number of debate agents.
        quality_scoring: Whether to score agent responses.
        self_consistency_samples: Samples per agent.
        consensus_required: Whether consensus is required.
        moderator_enabled: Whether a moderator synthesizes results.
    """

    name: str = "debate"
    description: str = "Collaborative debate strategy"

    def __init__(
        self,
        n_agents: int = 3,
        quality_scoring: bool = True,
        self_consistency_samples: int = 3,
        consensus_required: bool = False,
        moderator_enabled: bool = True,
    ) -> None:
        super().__init__()
        if n_agents < MIN_N_AGENTS or n_agents > MAX_N_AGENTS:
            raise ThinkingConfigError(
                f"n_agents must be in [{MIN_N_AGENTS}, {MAX_N_AGENTS}], got {n_agents}",
                field="n_agents",
                value=n_agents,
            )
        if self_consistency_samples < MIN_SELF_CONSISTENCY_SAMPLES:
            raise ThinkingConfigError(
                f"self_consistency_samples must be >= {MIN_SELF_CONSISTENCY_SAMPLES}, "
                f"got {self_consistency_samples}",
                field="self_consistency_samples",
                value=self_consistency_samples,
            )
        self.n_agents = n_agents
        self.quality_scoring = quality_scoring
        self.self_consistency_samples = self_consistency_samples
        self.consensus_required = consensus_required
        self.moderator_enabled = moderator_enabled
        self._applied_debates: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        config.n_agents = self.n_agents
        config.quality_scoring = self.quality_scoring
        config.self_consistency_samples = self.self_consistency_samples
        self._applied_debates.append(
            {
                "n_agents": self.n_agents,
                "quality_scoring": self.quality_scoring,
                "samples": self.self_consistency_samples,
            }
        )
        return {
            "debate_strategy_applied": True,
            "n_agents": self.n_agents,
            "quality_scoring": self.quality_scoring,
            "self_consistency_samples": self.self_consistency_samples,
            "consensus_required": self.consensus_required,
            "moderator_enabled": self.moderator_enabled,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "n_agents": self.n_agents,
                "quality_scoring": self.quality_scoring,
                "self_consistency_samples": self.self_consistency_samples,
                "consensus_required": self.consensus_required,
                "moderator_enabled": self.moderator_enabled,
                "applied_debate_count": len(self._applied_debates),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "n_agents": self.n_agents,
                "quality_scoring": self.quality_scoring,
                "self_consistency_samples": self.self_consistency_samples,
                "consensus_required": self.consensus_required,
                "moderator_enabled": self.moderator_enabled,
                "applied_debates": list(self._applied_debates),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DebateStrategy":
        return cls(
            n_agents=data.get("n_agents", DEFAULT_N_AGENTS),
            quality_scoring=data.get("quality_scoring", True),
            self_consistency_samples=data.get("self_consistency_samples", 3),
            consensus_required=data.get("consensus_required", False),
            moderator_enabled=data.get("moderator_enabled", True),
        )

    def clone(self) -> "DebateStrategy":
        return DebateStrategy(
            n_agents=self.n_agents,
            quality_scoring=self.quality_scoring,
            self_consistency_samples=self.self_consistency_samples,
            consensus_required=self.consensus_required,
            moderator_enabled=self.moderator_enabled,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DebateStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.n_agents == other.n_agents
            and self.quality_scoring == other.quality_scoring
            and self.self_consistency_samples == other.self_consistency_samples
            and self.consensus_required == other.consensus_required
            and self.moderator_enabled == other.moderator_enabled
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.n_agents,
                self.quality_scoring,
                self.self_consistency_samples,
                self.consensus_required,
                self.moderator_enabled,
            )
        )

    def __str__(self) -> str:
        return (
            f"DebateStrategy(agents={self.n_agents}, "
            f"quality={self.quality_scoring}, consensus={self.consensus_required})"
        )


# ============================================================================
# Section 10 — MetaCognitionStrategy
# ============================================================================


class MetaCognitionStrategy(ThinkingStrategy):
    """Strategy for meta-cognitive monitoring and control.

    Attributes:
        enable_self_monitoring: Whether to monitor own reasoning.
        enable_error_detection: Whether to detect reasoning errors.
        enable_correction: Whether to auto-correct detected errors.
        monitoring_interval: Steps between monitoring checks.
        correction_threshold: Quality threshold below which to correct (0-1).
    """

    name: str = "meta_cognition"
    description: str = "Meta-cognition strategy"

    def __init__(
        self,
        enable_self_monitoring: bool = True,
        enable_error_detection: bool = True,
        enable_correction: bool = False,
        monitoring_interval: int = 5,
        correction_threshold: float = 0.4,
    ) -> None:
        super().__init__()
        if monitoring_interval < 1:
            raise ThinkingConfigError(
                f"monitoring_interval must be >= 1, got {monitoring_interval}",
                field="monitoring_interval",
                value=monitoring_interval,
            )
        if not 0.0 <= correction_threshold <= 1.0:
            raise ThinkingConfigError(
                f"correction_threshold must be in [0, 1], got {correction_threshold}",
                field="correction_threshold",
                value=correction_threshold,
            )
        self.enable_self_monitoring = enable_self_monitoring
        self.enable_error_detection = enable_error_detection
        self.enable_correction = enable_correction
        self.monitoring_interval = monitoring_interval
        self.correction_threshold = correction_threshold
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "self_monitoring": self.enable_self_monitoring,
                "error_detection": self.enable_error_detection,
                "correction": self.enable_correction,
            }
        )
        return {
            "meta_cognition_strategy_applied": True,
            "self_monitoring": self.enable_self_monitoring,
            "error_detection": self.enable_error_detection,
            "correction": self.enable_correction,
            "monitoring_interval": self.monitoring_interval,
            "correction_threshold": self.correction_threshold,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "self_monitoring": self.enable_self_monitoring,
                "error_detection": self.enable_error_detection,
                "correction": self.enable_correction,
                "monitoring_interval": self.monitoring_interval,
                "correction_threshold": self.correction_threshold,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_self_monitoring": self.enable_self_monitoring,
                "enable_error_detection": self.enable_error_detection,
                "enable_correction": self.enable_correction,
                "monitoring_interval": self.monitoring_interval,
                "correction_threshold": self.correction_threshold,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetaCognitionStrategy":
        return cls(
            enable_self_monitoring=data.get("enable_self_monitoring", True),
            enable_error_detection=data.get("enable_error_detection", True),
            enable_correction=data.get("enable_correction", False),
            monitoring_interval=data.get("monitoring_interval", 5),
            correction_threshold=data.get("correction_threshold", 0.4),
        )

    def clone(self) -> "MetaCognitionStrategy":
        return MetaCognitionStrategy(
            enable_self_monitoring=self.enable_self_monitoring,
            enable_error_detection=self.enable_error_detection,
            enable_correction=self.enable_correction,
            monitoring_interval=self.monitoring_interval,
            correction_threshold=self.correction_threshold,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetaCognitionStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_self_monitoring == other.enable_self_monitoring
            and self.enable_error_detection == other.enable_error_detection
            and self.enable_correction == other.enable_correction
            and self.monitoring_interval == other.monitoring_interval
            and self.correction_threshold == other.correction_threshold
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_self_monitoring,
                self.enable_error_detection,
                self.enable_correction,
                self.monitoring_interval,
                self.correction_threshold,
            )
        )

    def __str__(self) -> str:
        return (
            f"MetaCognitionStrategy(monitor={self.enable_self_monitoring}, "
            f"detect={self.enable_error_detection}, correct={self.enable_correction})"
        )


# ============================================================================
# Sections 11-22 — Remaining strategies (causal, temporal, uncertainty,
# planning, coordination, meta-learning, distillation, NAS, compression,
# meta-reasoning, self-improvement, emergent)
#
# Each follows the same deep pattern: full validation, metrics,
# serialisation, cloning, equality, and strategy-specific fields.
# ============================================================================


class CausalStrategy(ThinkingStrategy):
    """Strategy for causal reasoning within thinking.

    Attributes:
        enable_causal_graph: Whether to build a causal graph.
        max_causal_edges: Maximum edges in the graph.
        enable_counterfactual: Whether to enable counterfactual reasoning.
        confidence_threshold: Minimum confidence for causal links (0-1).
    """

    name: str = "causal"
    description: str = "Causal reasoning strategy"

    def __init__(
        self,
        enable_causal_graph: bool = True,
        max_causal_edges: int = 50,
        enable_counterfactual: bool = False,
        confidence_threshold: float = 0.6,
    ) -> None:
        super().__init__()
        if max_causal_edges < 1:
            raise ThinkingConfigError(
                f"max_causal_edges must be >= 1, got {max_causal_edges}",
                field="max_causal_edges",
                value=max_causal_edges,
            )
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ThinkingConfigError(
                f"confidence_threshold must be in [0, 1], got {confidence_threshold}",
                field="confidence_threshold",
                value=confidence_threshold,
            )
        self.enable_causal_graph = enable_causal_graph
        self.max_causal_edges = max_causal_edges
        self.enable_counterfactual = enable_counterfactual
        self.confidence_threshold = confidence_threshold
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "causal_graph": self.enable_causal_graph,
                "max_edges": self.max_causal_edges,
                "counterfactual": self.enable_counterfactual,
            }
        )
        return {
            "causal_strategy_applied": True,
            "causal_graph": self.enable_causal_graph,
            "max_causal_edges": self.max_causal_edges,
            "counterfactual": self.enable_counterfactual,
            "confidence_threshold": self.confidence_threshold,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "causal_graph": self.enable_causal_graph,
                "max_causal_edges": self.max_causal_edges,
                "counterfactual": self.enable_counterfactual,
                "confidence_threshold": self.confidence_threshold,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_causal_graph": self.enable_causal_graph,
                "max_causal_edges": self.max_causal_edges,
                "enable_counterfactual": self.enable_counterfactual,
                "confidence_threshold": self.confidence_threshold,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CausalStrategy":
        return cls(
            enable_causal_graph=data.get("enable_causal_graph", True),
            max_causal_edges=data.get("max_causal_edges", 50),
            enable_counterfactual=data.get("enable_counterfactual", False),
            confidence_threshold=data.get("confidence_threshold", 0.6),
        )

    def clone(self) -> "CausalStrategy":
        return CausalStrategy(
            enable_causal_graph=self.enable_causal_graph,
            max_causal_edges=self.max_causal_edges,
            enable_counterfactual=self.enable_counterfactual,
            confidence_threshold=self.confidence_threshold,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_causal_graph == other.enable_causal_graph
            and self.max_causal_edges == other.max_causal_edges
            and self.enable_counterfactual == other.enable_counterfactual
            and self.confidence_threshold == other.confidence_threshold
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_causal_graph,
                self.max_causal_edges,
                self.enable_counterfactual,
                self.confidence_threshold,
            )
        )

    def __str__(self) -> str:
        return (
            f"CausalStrategy(graph={self.enable_causal_graph}, "
            f"max_edges={self.max_causal_edges}, counterfactual={self.enable_counterfactual})"
        )


class TemporalStrategy(ThinkingStrategy):
    """Strategy for temporal reasoning within thinking.

    Attributes:
        enable_temporal_chain: Whether to build temporal chains.
        max_temporal_steps: Maximum steps in a chain.
        enable_duration_estimation: Whether to estimate durations.
        discount_factor: Future reward discount (0-1).
    """

    name: str = "temporal"
    description: str = "Temporal reasoning strategy"

    def __init__(
        self,
        enable_temporal_chain: bool = True,
        max_temporal_steps: int = 10,
        enable_duration_estimation: bool = False,
        discount_factor: float = 0.95,
    ) -> None:
        super().__init__()
        if max_temporal_steps < 1:
            raise ThinkingConfigError(
                f"max_temporal_steps must be >= 1, got {max_temporal_steps}",
                field="max_temporal_steps",
                value=max_temporal_steps,
            )
        if not 0.0 <= discount_factor <= 1.0:
            raise ThinkingConfigError(
                f"discount_factor must be in [0, 1], got {discount_factor}",
                field="discount_factor",
                value=discount_factor,
            )
        self.enable_temporal_chain = enable_temporal_chain
        self.max_temporal_steps = max_temporal_steps
        self.enable_duration_estimation = enable_duration_estimation
        self.discount_factor = discount_factor
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "temporal_chain": self.enable_temporal_chain,
                "max_steps": self.max_temporal_steps,
                "duration_estimation": self.enable_duration_estimation,
            }
        )
        return {
            "temporal_strategy_applied": True,
            "temporal_chain": self.enable_temporal_chain,
            "max_temporal_steps": self.max_temporal_steps,
            "duration_estimation": self.enable_duration_estimation,
            "discount_factor": self.discount_factor,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "temporal_chain": self.enable_temporal_chain,
                "max_temporal_steps": self.max_temporal_steps,
                "duration_estimation": self.enable_duration_estimation,
                "discount_factor": self.discount_factor,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_temporal_chain": self.enable_temporal_chain,
                "max_temporal_steps": self.max_temporal_steps,
                "enable_duration_estimation": self.enable_duration_estimation,
                "discount_factor": self.discount_factor,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalStrategy":
        return cls(
            enable_temporal_chain=data.get("enable_temporal_chain", True),
            max_temporal_steps=data.get("max_temporal_steps", 10),
            enable_duration_estimation=data.get("enable_duration_estimation", False),
            discount_factor=data.get("discount_factor", 0.95),
        )

    def clone(self) -> "TemporalStrategy":
        return TemporalStrategy(
            enable_temporal_chain=self.enable_temporal_chain,
            max_temporal_steps=self.max_temporal_steps,
            enable_duration_estimation=self.enable_duration_estimation,
            discount_factor=self.discount_factor,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TemporalStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_temporal_chain == other.enable_temporal_chain
            and self.max_temporal_steps == other.max_temporal_steps
            and self.enable_duration_estimation == other.enable_duration_estimation
            and self.discount_factor == other.discount_factor
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_temporal_chain,
                self.max_temporal_steps,
                self.enable_duration_estimation,
                self.discount_factor,
            )
        )

    def __str__(self) -> str:
        return (
            f"TemporalStrategy(chain={self.enable_temporal_chain}, "
            f"max_steps={self.max_temporal_steps}, discount={self.discount_factor})"
        )


class UncertaintyStrategy(ThinkingStrategy):
    """Strategy for uncertainty quantification within thinking.

    Attributes:
        enable_uncertainty_estimation: Whether to estimate uncertainty.
        uncertainty_method: "entropy", "variance", or "ensemble".
        refusal_on_high_uncertainty: Whether to refuse when uncertain.
        uncertainty_threshold: Threshold for refusal (0-1).
        calibration_bins: Number of calibration bins.
    """

    name: str = "uncertainty"
    description: str = "Uncertainty quantification strategy"

    def __init__(
        self,
        enable_uncertainty_estimation: bool = True,
        uncertainty_method: str = "entropy",
        refusal_on_high_uncertainty: bool = False,
        uncertainty_threshold: float = 0.7,
        calibration_bins: int = 10,
    ) -> None:
        super().__init__()
        if uncertainty_method not in ("entropy", "variance", "ensemble"):
            raise ThinkingConfigError(
                f"uncertainty_method must be 'entropy', 'variance', or 'ensemble', "
                f"got {uncertainty_method!r}",
                field="uncertainty_method",
                value=uncertainty_method,
            )
        if not 0.0 <= uncertainty_threshold <= 1.0:
            raise ThinkingConfigError(
                f"uncertainty_threshold must be in [0, 1], got {uncertainty_threshold}",
                field="uncertainty_threshold",
                value=uncertainty_threshold,
            )
        if calibration_bins < 1:
            raise ThinkingConfigError(
                f"calibration_bins must be >= 1, got {calibration_bins}",
                field="calibration_bins",
                value=calibration_bins,
            )
        self.enable_uncertainty_estimation = enable_uncertainty_estimation
        self.uncertainty_method = uncertainty_method
        self.refusal_on_high_uncertainty = refusal_on_high_uncertainty
        self.uncertainty_threshold = uncertainty_threshold
        self.calibration_bins = calibration_bins
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "uncertainty_estimation": self.enable_uncertainty_estimation,
                "method": self.uncertainty_method,
                "threshold": self.uncertainty_threshold,
            }
        )
        return {
            "uncertainty_strategy_applied": True,
            "uncertainty_estimation": self.enable_uncertainty_estimation,
            "method": self.uncertainty_method,
            "refusal_on_high_uncertainty": self.refusal_on_high_uncertainty,
            "uncertainty_threshold": self.uncertainty_threshold,
            "calibration_bins": self.calibration_bins,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "uncertainty_estimation": self.enable_uncertainty_estimation,
                "uncertainty_method": self.uncertainty_method,
                "refusal_on_high_uncertainty": self.refusal_on_high_uncertainty,
                "uncertainty_threshold": self.uncertainty_threshold,
                "calibration_bins": self.calibration_bins,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_uncertainty_estimation": self.enable_uncertainty_estimation,
                "uncertainty_method": self.uncertainty_method,
                "refusal_on_high_uncertainty": self.refusal_on_high_uncertainty,
                "uncertainty_threshold": self.uncertainty_threshold,
                "calibration_bins": self.calibration_bins,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UncertaintyStrategy":
        return cls(
            enable_uncertainty_estimation=data.get("enable_uncertainty_estimation", True),
            uncertainty_method=data.get("uncertainty_method", "entropy"),
            refusal_on_high_uncertainty=data.get("refusal_on_high_uncertainty", False),
            uncertainty_threshold=data.get("uncertainty_threshold", 0.7),
            calibration_bins=data.get("calibration_bins", 10),
        )

    def clone(self) -> "UncertaintyStrategy":
        return UncertaintyStrategy(
            enable_uncertainty_estimation=self.enable_uncertainty_estimation,
            uncertainty_method=self.uncertainty_method,
            refusal_on_high_uncertainty=self.refusal_on_high_uncertainty,
            uncertainty_threshold=self.uncertainty_threshold,
            calibration_bins=self.calibration_bins,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UncertaintyStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_uncertainty_estimation == other.enable_uncertainty_estimation
            and self.uncertainty_method == other.uncertainty_method
            and self.refusal_on_high_uncertainty == other.refusal_on_high_uncertainty
            and self.uncertainty_threshold == other.uncertainty_threshold
            and self.calibration_bins == other.calibration_bins
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_uncertainty_estimation,
                self.uncertainty_method,
                self.refusal_on_high_uncertainty,
                self.uncertainty_threshold,
                self.calibration_bins,
            )
        )

    def __str__(self) -> str:
        return (
            f"UncertaintyStrategy(method={self.uncertainty_method}, "
            f"threshold={self.uncertainty_threshold}, bins={self.calibration_bins})"
        )


class PlanningStrategy(ThinkingStrategy):
    """Strategy for hierarchical planning within thinking.

    Attributes:
        enable_hierarchical_planning: Whether to build hierarchical plans.
        max_plan_depth: Maximum plan depth.
        max_plan_branches: Maximum branches per node.
        enable_backtracking: Whether to enable backtracking.
        plan_timeout_seconds: Planning timeout.
    """

    name: str = "planning"
    description: str = "Hierarchical planning strategy"

    def __init__(
        self,
        enable_hierarchical_planning: bool = True,
        max_plan_depth: int = 5,
        max_plan_branches: int = 3,
        enable_backtracking: bool = False,
        plan_timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__()
        if max_plan_depth < 1:
            raise ThinkingConfigError(
                f"max_plan_depth must be >= 1, got {max_plan_depth}",
                field="max_plan_depth",
                value=max_plan_depth,
            )
        if max_plan_branches < 1:
            raise ThinkingConfigError(
                f"max_plan_branches must be >= 1, got {max_plan_branches}",
                field="max_plan_branches",
                value=max_plan_branches,
            )
        if plan_timeout_seconds < 1.0:
            raise ThinkingConfigError(
                f"plan_timeout_seconds must be >= 1.0, got {plan_timeout_seconds}",
                field="plan_timeout_seconds",
                value=plan_timeout_seconds,
            )
        self.enable_hierarchical_planning = enable_hierarchical_planning
        self.max_plan_depth = max_plan_depth
        self.max_plan_branches = max_plan_branches
        self.enable_backtracking = enable_backtracking
        self.plan_timeout_seconds = plan_timeout_seconds
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "hierarchical_planning": self.enable_hierarchical_planning,
                "max_depth": self.max_plan_depth,
                "max_branches": self.max_plan_branches,
            }
        )
        return {
            "planning_strategy_applied": True,
            "hierarchical_planning": self.enable_hierarchical_planning,
            "max_plan_depth": self.max_plan_depth,
            "max_plan_branches": self.max_plan_branches,
            "backtracking": self.enable_backtracking,
            "timeout_seconds": self.plan_timeout_seconds,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "hierarchical_planning": self.enable_hierarchical_planning,
                "max_plan_depth": self.max_plan_depth,
                "max_plan_branches": self.max_plan_branches,
                "backtracking": self.enable_backtracking,
                "plan_timeout_seconds": self.plan_timeout_seconds,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_hierarchical_planning": self.enable_hierarchical_planning,
                "max_plan_depth": self.max_plan_depth,
                "max_plan_branches": self.max_plan_branches,
                "enable_backtracking": self.enable_backtracking,
                "plan_timeout_seconds": self.plan_timeout_seconds,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanningStrategy":
        return cls(
            enable_hierarchical_planning=data.get("enable_hierarchical_planning", True),
            max_plan_depth=data.get("max_plan_depth", 5),
            max_plan_branches=data.get("max_plan_branches", 3),
            enable_backtracking=data.get("enable_backtracking", False),
            plan_timeout_seconds=data.get("plan_timeout_seconds", 30.0),
        )

    def clone(self) -> "PlanningStrategy":
        return PlanningStrategy(
            enable_hierarchical_planning=self.enable_hierarchical_planning,
            max_plan_depth=self.max_plan_depth,
            max_plan_branches=self.max_plan_branches,
            enable_backtracking=self.enable_backtracking,
            plan_timeout_seconds=self.plan_timeout_seconds,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PlanningStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_hierarchical_planning == other.enable_hierarchical_planning
            and self.max_plan_depth == other.max_plan_depth
            and self.max_plan_branches == other.max_plan_branches
            and self.enable_backtracking == other.enable_backtracking
            and self.plan_timeout_seconds == other.plan_timeout_seconds
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_hierarchical_planning,
                self.max_plan_depth,
                self.max_plan_branches,
                self.enable_backtracking,
                self.plan_timeout_seconds,
            )
        )

    def __str__(self) -> str:
        return (
            f"PlanningStrategy(hierarchical={self.enable_hierarchical_planning}, "
            f"depth={self.max_plan_depth}, branches={self.max_plan_branches})"
        )


class CoordinationStrategy(ThinkingStrategy):
    """Strategy for multi-agent coordination within thinking.

    Attributes:
        enable_coordination: Whether to coordinate between agents.
        coordination_method: "consensus", "voting", or "moderator".
        sync_interval: Steps between synchronisations.
        enable_conflict_resolution: Whether to resolve conflicts.
        max_conflict_rounds: Maximum conflict resolution rounds.
    """

    name: str = "coordination"
    description: str = "Multi-agent coordination strategy"

    def __init__(
        self,
        enable_coordination: bool = True,
        coordination_method: str = "consensus",
        sync_interval: int = 3,
        enable_conflict_resolution: bool = True,
        max_conflict_rounds: int = 5,
    ) -> None:
        super().__init__()
        if coordination_method not in ("consensus", "voting", "moderator"):
            raise ThinkingConfigError(
                f"coordination_method must be 'consensus', 'voting', or 'moderator', "
                f"got {coordination_method!r}",
                field="coordination_method",
                value=coordination_method,
            )
        if sync_interval < 1:
            raise ThinkingConfigError(
                f"sync_interval must be >= 1, got {sync_interval}",
                field="sync_interval",
                value=sync_interval,
            )
        if max_conflict_rounds < 1:
            raise ThinkingConfigError(
                f"max_conflict_rounds must be >= 1, got {max_conflict_rounds}",
                field="max_conflict_rounds",
                value=max_conflict_rounds,
            )
        self.enable_coordination = enable_coordination
        self.coordination_method = coordination_method
        self.sync_interval = sync_interval
        self.enable_conflict_resolution = enable_conflict_resolution
        self.max_conflict_rounds = max_conflict_rounds
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "coordination": self.enable_coordination,
                "method": self.coordination_method,
                "sync_interval": self.sync_interval,
            }
        )
        return {
            "coordination_strategy_applied": True,
            "coordination": self.enable_coordination,
            "method": self.coordination_method,
            "sync_interval": self.sync_interval,
            "conflict_resolution": self.enable_conflict_resolution,
            "max_conflict_rounds": self.max_conflict_rounds,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "coordination": self.enable_coordination,
                "coordination_method": self.coordination_method,
                "sync_interval": self.sync_interval,
                "conflict_resolution": self.enable_conflict_resolution,
                "max_conflict_rounds": self.max_conflict_rounds,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_coordination": self.enable_coordination,
                "coordination_method": self.coordination_method,
                "sync_interval": self.sync_interval,
                "enable_conflict_resolution": self.enable_conflict_resolution,
                "max_conflict_rounds": self.max_conflict_rounds,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CoordinationStrategy":
        return cls(
            enable_coordination=data.get("enable_coordination", True),
            coordination_method=data.get("coordination_method", "consensus"),
            sync_interval=data.get("sync_interval", 3),
            enable_conflict_resolution=data.get("enable_conflict_resolution", True),
            max_conflict_rounds=data.get("max_conflict_rounds", 5),
        )

    def clone(self) -> "CoordinationStrategy":
        return CoordinationStrategy(
            enable_coordination=self.enable_coordination,
            coordination_method=self.coordination_method,
            sync_interval=self.sync_interval,
            enable_conflict_resolution=self.enable_conflict_resolution,
            max_conflict_rounds=self.max_conflict_rounds,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoordinationStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_coordination == other.enable_coordination
            and self.coordination_method == other.coordination_method
            and self.sync_interval == other.sync_interval
            and self.enable_conflict_resolution == other.enable_conflict_resolution
            and self.max_conflict_rounds == other.max_conflict_rounds
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_coordination,
                self.coordination_method,
                self.sync_interval,
                self.enable_conflict_resolution,
                self.max_conflict_rounds,
            )
        )

    def __str__(self) -> str:
        return (
            f"CoordinationStrategy(method={self.coordination_method}, "
            f"sync={self.sync_interval}, conflict_resolution={self.enable_conflict_resolution})"
        )


class MetaLearningStrategy(ThinkingStrategy):
    """Strategy for meta-learning within thinking.

    Attributes:
        enable_meta_learning: Whether to adapt based on experience.
        learning_rate: Meta-learning rate (0-1).
        memory_size: Number of past experiences to retain.
        enable_transfer_learning: Whether to transfer knowledge.
        adaptation_window: Window for adaptation (steps).
    """

    name: str = "meta_learning"
    description: str = "Meta-learning strategy"

    def __init__(
        self,
        enable_meta_learning: bool = False,
        learning_rate: float = 0.01,
        memory_size: int = 100,
        enable_transfer_learning: bool = False,
        adaptation_window: int = 10,
    ) -> None:
        super().__init__()
        if not 0.0 < learning_rate <= 1.0:
            raise ThinkingConfigError(
                f"learning_rate must be in (0, 1], got {learning_rate}",
                field="learning_rate",
                value=learning_rate,
            )
        if memory_size < 1:
            raise ThinkingConfigError(
                f"memory_size must be >= 1, got {memory_size}",
                field="memory_size",
                value=memory_size,
            )
        if adaptation_window < 1:
            raise ThinkingConfigError(
                f"adaptation_window must be >= 1, got {adaptation_window}",
                field="adaptation_window",
                value=adaptation_window,
            )
        self.enable_meta_learning = enable_meta_learning
        self.learning_rate = learning_rate
        self.memory_size = memory_size
        self.enable_transfer_learning = enable_transfer_learning
        self.adaptation_window = adaptation_window
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "meta_learning": self.enable_meta_learning,
                "learning_rate": self.learning_rate,
                "memory_size": self.memory_size,
            }
        )
        return {
            "meta_learning_strategy_applied": True,
            "meta_learning": self.enable_meta_learning,
            "learning_rate": self.learning_rate,
            "memory_size": self.memory_size,
            "transfer_learning": self.enable_transfer_learning,
            "adaptation_window": self.adaptation_window,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "meta_learning": self.enable_meta_learning,
                "learning_rate": self.learning_rate,
                "memory_size": self.memory_size,
                "transfer_learning": self.enable_transfer_learning,
                "adaptation_window": self.adaptation_window,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_meta_learning": self.enable_meta_learning,
                "learning_rate": self.learning_rate,
                "memory_size": self.memory_size,
                "enable_transfer_learning": self.enable_transfer_learning,
                "adaptation_window": self.adaptation_window,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetaLearningStrategy":
        return cls(
            enable_meta_learning=data.get("enable_meta_learning", False),
            learning_rate=data.get("learning_rate", 0.01),
            memory_size=data.get("memory_size", 100),
            enable_transfer_learning=data.get("enable_transfer_learning", False),
            adaptation_window=data.get("adaptation_window", 10),
        )

    def clone(self) -> "MetaLearningStrategy":
        return MetaLearningStrategy(
            enable_meta_learning=self.enable_meta_learning,
            learning_rate=self.learning_rate,
            memory_size=self.memory_size,
            enable_transfer_learning=self.enable_transfer_learning,
            adaptation_window=self.adaptation_window,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetaLearningStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_meta_learning == other.enable_meta_learning
            and self.learning_rate == other.learning_rate
            and self.memory_size == other.memory_size
            and self.enable_transfer_learning == other.enable_transfer_learning
            and self.adaptation_window == other.adaptation_window
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_meta_learning,
                self.learning_rate,
                self.memory_size,
                self.enable_transfer_learning,
                self.adaptation_window,
            )
        )

    def __str__(self) -> str:
        return (
            f"MetaLearningStrategy(enabled={self.enable_meta_learning}, "
            f"lr={self.learning_rate}, memory={self.memory_size})"
        )


class DistillationStrategy(ThinkingStrategy):
    """Strategy for knowledge distillation within thinking.

    Attributes:
        enable_distillation: Whether to distill knowledge.
        teacher_model: Optional teacher model identifier.
        temperature: Distillation temperature (>= 0).
        alpha: Weight for KL loss vs CE loss (0-1).
        enable_soft_targets: Whether to use soft targets.
    """

    name: str = "distillation"
    description: str = "Knowledge distillation strategy"

    def __init__(
        self,
        enable_distillation: bool = False,
        teacher_model: Optional[str] = None,
        temperature: float = 3.0,
        alpha: float = 0.5,
        enable_soft_targets: bool = True,
    ) -> None:
        super().__init__()
        if temperature < 0.0:
            raise ThinkingConfigError(
                f"temperature must be >= 0, got {temperature}",
                field="temperature",
                value=temperature,
            )
        if not 0.0 <= alpha <= 1.0:
            raise ThinkingConfigError(
                f"alpha must be in [0, 1], got {alpha}",
                field="alpha",
                value=alpha,
            )
        self.enable_distillation = enable_distillation
        self.teacher_model = teacher_model
        self.temperature = temperature
        self.alpha = alpha
        self.enable_soft_targets = enable_soft_targets
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "distillation": self.enable_distillation,
                "teacher": self.teacher_model,
                "temperature": self.temperature,
            }
        )
        return {
            "distillation_strategy_applied": True,
            "distillation": self.enable_distillation,
            "teacher_model": self.teacher_model,
            "temperature": self.temperature,
            "alpha": self.alpha,
            "soft_targets": self.enable_soft_targets,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "distillation": self.enable_distillation,
                "teacher_model": self.teacher_model,
                "temperature": self.temperature,
                "alpha": self.alpha,
                "soft_targets": self.enable_soft_targets,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_distillation": self.enable_distillation,
                "teacher_model": self.teacher_model,
                "temperature": self.temperature,
                "alpha": self.alpha,
                "enable_soft_targets": self.enable_soft_targets,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DistillationStrategy":
        return cls(
            enable_distillation=data.get("enable_distillation", False),
            teacher_model=data.get("teacher_model"),
            temperature=data.get("temperature", 3.0),
            alpha=data.get("alpha", 0.5),
            enable_soft_targets=data.get("enable_soft_targets", True),
        )

    def clone(self) -> "DistillationStrategy":
        return DistillationStrategy(
            enable_distillation=self.enable_distillation,
            teacher_model=self.teacher_model,
            temperature=self.temperature,
            alpha=self.alpha,
            enable_soft_targets=self.enable_soft_targets,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DistillationStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_distillation == other.enable_distillation
            and self.teacher_model == other.teacher_model
            and self.temperature == other.temperature
            and self.alpha == other.alpha
            and self.enable_soft_targets == other.enable_soft_targets
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_distillation,
                self.teacher_model,
                self.temperature,
                self.alpha,
                self.enable_soft_targets,
            )
        )

    def __str__(self) -> str:
        return (
            f"DistillationStrategy(enabled={self.enable_distillation}, "
            f"teacher={self.teacher_model}, temp={self.temperature}, alpha={self.alpha})"
        )


class NAStrategy(ThinkingStrategy):
    """Strategy for neural architecture search within thinking.

    Attributes:
        enable_nas: Whether to search architectures.
        search_space: Name of the search space.
        max_trials: Maximum search trials.
        enable_early_stopping: Whether to stop unpromising trials.
        metric: Optimisation metric.
    """

    name: str = "nas"
    description: str = "Neural architecture search strategy"

    def __init__(
        self,
        enable_nas: bool = False,
        search_space: str = "darts",
        max_trials: int = 10,
        enable_early_stopping: bool = True,
        metric: str = "accuracy",
    ) -> None:
        super().__init__()
        if max_trials < 1:
            raise ThinkingConfigError(
                f"max_trials must be >= 1, got {max_trials}",
                field="max_trials",
                value=max_trials,
            )
        if metric not in ("accuracy", "loss", "f1", "perplexity"):
            raise ThinkingConfigError(
                f"metric must be 'accuracy', 'loss', 'f1', or 'perplexity', "
                f"got {metric!r}",
                field="metric",
                value=metric,
            )
        self.enable_nas = enable_nas
        self.search_space = search_space
        self.max_trials = max_trials
        self.enable_early_stopping = enable_early_stopping
        self.metric = metric
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "nas": self.enable_nas,
                "search_space": self.search_space,
                "max_trials": self.max_trials,
            }
        )
        return {
            "nas_strategy_applied": True,
            "nas": self.enable_nas,
            "search_space": self.search_space,
            "max_trials": self.max_trials,
            "early_stopping": self.enable_early_stopping,
            "metric": self.metric,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "nas": self.enable_nas,
                "search_space": self.search_space,
                "max_trials": self.max_trials,
                "early_stopping": self.enable_early_stopping,
                "metric": self.metric,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_nas": self.enable_nas,
                "search_space": self.search_space,
                "max_trials": self.max_trials,
                "enable_early_stopping": self.enable_early_stopping,
                "metric": self.metric,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NAStrategy":
        return cls(
            enable_nas=data.get("enable_nas", False),
            search_space=data.get("search_space", "darts"),
            max_trials=data.get("max_trials", 10),
            enable_early_stopping=data.get("enable_early_stopping", True),
            metric=data.get("metric", "accuracy"),
        )

    def clone(self) -> "NAStrategy":
        return NAStrategy(
            enable_nas=self.enable_nas,
            search_space=self.search_space,
            max_trials=self.max_trials,
            enable_early_stopping=self.enable_early_stopping,
            metric=self.metric,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NAStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_nas == other.enable_nas
            and self.search_space == other.search_space
            and self.max_trials == other.max_trials
            and self.enable_early_stopping == other.enable_early_stopping
            and self.metric == other.metric
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_nas,
                self.search_space,
                self.max_trials,
                self.enable_early_stopping,
                self.metric,
            )
        )

    def __str__(self) -> str:
        return (
            f"NAStrategy(enabled={self.enable_nas}, space={self.search_space}, "
            f"trials={self.max_trials}, metric={self.metric})"
        )


class CompressionStrategy(ThinkingStrategy):
    """Strategy for model compression within thinking.

    Attributes:
        enable_compression: Whether to compress.
        compression_method: "pruning", "quantization", or "distillation".
        target_sparsity: Target sparsity (0-1).
        quantization_bits: Bits for quantisation (2-16).
        enable_gradual: Whether to compress gradually.
    """

    name: str = "compression"
    description: str = "Model compression strategy"

    def __init__(
        self,
        enable_compression: bool = False,
        compression_method: str = "pruning",
        target_sparsity: float = 0.3,
        quantization_bits: int = 8,
        enable_gradual: bool = False,
    ) -> None:
        super().__init__()
        if compression_method not in ("pruning", "quantization", "distillation"):
            raise ThinkingConfigError(
                f"compression_method must be 'pruning', 'quantization', or 'distillation', "
                f"got {compression_method!r}",
                field="compression_method",
                value=compression_method,
            )
        if not 0.0 <= target_sparsity <= 1.0:
            raise ThinkingConfigError(
                f"target_sparsity must be in [0, 1], got {target_sparsity}",
                field="target_sparsity",
                value=target_sparsity,
            )
        if quantization_bits < 2 or quantization_bits > 16:
            raise ThinkingConfigError(
                f"quantization_bits must be in [2, 16], got {quantization_bits}",
                field="quantization_bits",
                value=quantization_bits,
            )
        self.enable_compression = enable_compression
        self.compression_method = compression_method
        self.target_sparsity = target_sparsity
        self.quantization_bits = quantization_bits
        self.enable_gradual = enable_gradual
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "compression": self.enable_compression,
                "method": self.compression_method,
                "sparsity": self.target_sparsity,
            }
        )
        return {
            "compression_strategy_applied": True,
            "compression": self.enable_compression,
            "method": self.compression_method,
            "target_sparsity": self.target_sparsity,
            "quantization_bits": self.quantization_bits,
            "gradual": self.enable_gradual,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "compression": self.enable_compression,
                "compression_method": self.compression_method,
                "target_sparsity": self.target_sparsity,
                "quantization_bits": self.quantization_bits,
                "gradual": self.enable_gradual,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_compression": self.enable_compression,
                "compression_method": self.compression_method,
                "target_sparsity": self.target_sparsity,
                "quantization_bits": self.quantization_bits,
                "enable_gradual": self.enable_gradual,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompressionStrategy":
        return cls(
            enable_compression=data.get("enable_compression", False),
            compression_method=data.get("compression_method", "pruning"),
            target_sparsity=data.get("target_sparsity", 0.3),
            quantization_bits=data.get("quantization_bits", 8),
            enable_gradual=data.get("enable_gradual", False),
        )

    def clone(self) -> "CompressionStrategy":
        return CompressionStrategy(
            enable_compression=self.enable_compression,
            compression_method=self.compression_method,
            target_sparsity=self.target_sparsity,
            quantization_bits=self.quantization_bits,
            enable_gradual=self.enable_gradual,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CompressionStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_compression == other.enable_compression
            and self.compression_method == other.compression_method
            and self.target_sparsity == other.target_sparsity
            and self.quantization_bits == other.quantization_bits
            and self.enable_gradual == other.enable_gradual
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_compression,
                self.compression_method,
                self.target_sparsity,
                self.quantization_bits,
                self.enable_gradual,
            )
        )

    def __str__(self) -> str:
        return (
            f"CompressionStrategy(enabled={self.enable_compression}, "
            f"method={self.compression_method}, sparsity={self.target_sparsity})"
        )


class MetaReasoningStrategy(ThinkingStrategy):
    """Strategy for meta-reasoning within thinking.

    Attributes:
        enable_meta_reasoning: Whether to reason about reasoning.
        reasoning_depth: Depth of meta-reasoning (1-5).
        enable_self_critique: Whether to self-critique.
        critique_threshold: Quality threshold for critique (0-1).
        max_critique_rounds: Maximum critique rounds.
    """

    name: str = "meta_reasoning"
    description: str = "Meta reasoning strategy"

    def __init__(
        self,
        enable_meta_reasoning: bool = False,
        reasoning_depth: int = 2,
        enable_self_critique: bool = False,
        critique_threshold: float = 0.5,
        max_critique_rounds: int = 3,
    ) -> None:
        super().__init__()
        if reasoning_depth < 1 or reasoning_depth > 5:
            raise ThinkingConfigError(
                f"reasoning_depth must be in [1, 5], got {reasoning_depth}",
                field="reasoning_depth",
                value=reasoning_depth,
            )
        if not 0.0 <= critique_threshold <= 1.0:
            raise ThinkingConfigError(
                f"critique_threshold must be in [0, 1], got {critique_threshold}",
                field="critique_threshold",
                value=critique_threshold,
            )
        if max_critique_rounds < 1:
            raise ThinkingConfigError(
                f"max_critique_rounds must be >= 1, got {max_critique_rounds}",
                field="max_critique_rounds",
                value=max_critique_rounds,
            )
        self.enable_meta_reasoning = enable_meta_reasoning
        self.reasoning_depth = reasoning_depth
        self.enable_self_critique = enable_self_critique
        self.critique_threshold = critique_threshold
        self.max_critique_rounds = max_critique_rounds
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "meta_reasoning": self.enable_meta_reasoning,
                "depth": self.reasoning_depth,
                "self_critique": self.enable_self_critique,
            }
        )
        return {
            "meta_reasoning_strategy_applied": True,
            "meta_reasoning": self.enable_meta_reasoning,
            "reasoning_depth": self.reasoning_depth,
            "self_critique": self.enable_self_critique,
            "critique_threshold": self.critique_threshold,
            "max_critique_rounds": self.max_critique_rounds,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "meta_reasoning": self.enable_meta_reasoning,
                "reasoning_depth": self.reasoning_depth,
                "self_critique": self.enable_self_critique,
                "critique_threshold": self.critique_threshold,
                "max_critique_rounds": self.max_critique_rounds,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_meta_reasoning": self.enable_meta_reasoning,
                "reasoning_depth": self.reasoning_depth,
                "enable_self_critique": self.enable_self_critique,
                "critique_threshold": self.critique_threshold,
                "max_critique_rounds": self.max_critique_rounds,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetaReasoningStrategy":
        return cls(
            enable_meta_reasoning=data.get("enable_meta_reasoning", False),
            reasoning_depth=data.get("reasoning_depth", 2),
            enable_self_critique=data.get("enable_self_critique", False),
            critique_threshold=data.get("critique_threshold", 0.5),
            max_critique_rounds=data.get("max_critique_rounds", 3),
        )

    def clone(self) -> "MetaReasoningStrategy":
        return MetaReasoningStrategy(
            enable_meta_reasoning=self.enable_meta_reasoning,
            reasoning_depth=self.reasoning_depth,
            enable_self_critique=self.enable_self_critique,
            critique_threshold=self.critique_threshold,
            max_critique_rounds=self.max_critique_rounds,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetaReasoningStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_meta_reasoning == other.enable_meta_reasoning
            and self.reasoning_depth == other.reasoning_depth
            and self.enable_self_critique == other.enable_self_critique
            and self.critique_threshold == other.critique_threshold
            and self.max_critique_rounds == other.max_critique_rounds
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_meta_reasoning,
                self.reasoning_depth,
                self.enable_self_critique,
                self.critique_threshold,
                self.max_critique_rounds,
            )
        )

    def __str__(self) -> str:
        return (
            f"MetaReasoningStrategy(enabled={self.enable_meta_reasoning}, "
            f"depth={self.reasoning_depth}, critique={self.enable_self_critique})"
        )


class SelfImprovementStrategy(ThinkingStrategy):
    """Strategy for self-improvement within thinking.

    Attributes:
        enable_self_improvement: Whether to improve over time.
        improvement_rate: Rate of improvement (0-1).
        enable_feedback_loop: Whether to use feedback.
        feedback_window: Window for feedback (steps).
        min_improvement: Minimum improvement to accept (0-1).
    """

    name: str = "self_improvement"
    description: str = "Self-improvement strategy"

    def __init__(
        self,
        enable_self_improvement: bool = False,
        improvement_rate: float = 0.01,
        enable_feedback_loop: bool = False,
        feedback_window: int = 10,
        min_improvement: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= improvement_rate <= 1.0:
            raise ThinkingConfigError(
                f"improvement_rate must be in [0, 1], got {improvement_rate}",
                field="improvement_rate",
                value=improvement_rate,
            )
        if feedback_window < 1:
            raise ThinkingConfigError(
                f"feedback_window must be >= 1, got {feedback_window}",
                field="feedback_window",
                value=feedback_window,
            )
        if not 0.0 <= min_improvement <= 1.0:
            raise ThinkingConfigError(
                f"min_improvement must be in [0, 1], got {min_improvement}",
                field="min_improvement",
                value=min_improvement,
            )
        self.enable_self_improvement = enable_self_improvement
        self.improvement_rate = improvement_rate
        self.enable_feedback_loop = enable_feedback_loop
        self.feedback_window = feedback_window
        self.min_improvement = min_improvement
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "self_improvement": self.enable_self_improvement,
                "rate": self.improvement_rate,
                "feedback": self.enable_feedback_loop,
            }
        )
        return {
            "self_improvement_strategy_applied": True,
            "self_improvement": self.enable_self_improvement,
            "improvement_rate": self.improvement_rate,
            "feedback_loop": self.enable_feedback_loop,
            "feedback_window": self.feedback_window,
            "min_improvement": self.min_improvement,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "self_improvement": self.enable_self_improvement,
                "improvement_rate": self.improvement_rate,
                "feedback_loop": self.enable_feedback_loop,
                "feedback_window": self.feedback_window,
                "min_improvement": self.min_improvement,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_self_improvement": self.enable_self_improvement,
                "improvement_rate": self.improvement_rate,
                "enable_feedback_loop": self.enable_feedback_loop,
                "feedback_window": self.feedback_window,
                "min_improvement": self.min_improvement,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SelfImprovementStrategy":
        return cls(
            enable_self_improvement=data.get("enable_self_improvement", False),
            improvement_rate=data.get("improvement_rate", 0.01),
            enable_feedback_loop=data.get("enable_feedback_loop", False),
            feedback_window=data.get("feedback_window", 10),
            min_improvement=data.get("min_improvement", 0.0),
        )

    def clone(self) -> "SelfImprovementStrategy":
        return SelfImprovementStrategy(
            enable_self_improvement=self.enable_self_improvement,
            improvement_rate=self.improvement_rate,
            enable_feedback_loop=self.enable_feedback_loop,
            feedback_window=self.feedback_window,
            min_improvement=self.min_improvement,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SelfImprovementStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_self_improvement == other.enable_self_improvement
            and self.improvement_rate == other.improvement_rate
            and self.enable_feedback_loop == other.enable_feedback_loop
            and self.feedback_window == other.feedback_window
            and self.min_improvement == other.min_improvement
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_self_improvement,
                self.improvement_rate,
                self.enable_feedback_loop,
                self.feedback_window,
                self.min_improvement,
            )
        )

    def __str__(self) -> str:
        return (
            f"SelfImprovementStrategy(enabled={self.enable_self_improvement}, "
            f"rate={self.improvement_rate}, feedback={self.enable_feedback_loop})"
        )


class EmergentStrategy(ThinkingStrategy):
    """Strategy for emergent abilities within thinking.

    Attributes:
        enable_emergent: Whether to enable emergent behaviour.
        emergence_threshold: Threshold for emergence (0-1).
        enable_cross_domain: Whether to enable cross-domain transfer.
        domain_threshold: Threshold for domain transfer (0-1).
        max_emergent_patterns: Maximum patterns to track.
    """

    name: str = "emergent"
    description: str = "Emergent abilities strategy"

    def __init__(
        self,
        enable_emergent: bool = False,
        emergence_threshold: float = 0.8,
        enable_cross_domain: bool = False,
        domain_threshold: float = 0.6,
        max_emergent_patterns: int = 100,
    ) -> None:
        super().__init__()
        if not 0.0 <= emergence_threshold <= 1.0:
            raise ThinkingConfigError(
                f"emergence_threshold must be in [0, 1], got {emergence_threshold}",
                field="emergence_threshold",
                value=emergence_threshold,
            )
        if not 0.0 <= domain_threshold <= 1.0:
            raise ThinkingConfigError(
                f"domain_threshold must be in [0, 1], got {domain_threshold}",
                field="domain_threshold",
                value=domain_threshold,
            )
        if max_emergent_patterns < 1:
            raise ThinkingConfigError(
                f"max_emergent_patterns must be >= 1, got {max_emergent_patterns}",
                field="max_emergent_patterns",
                value=max_emergent_patterns,
            )
        self.enable_emergent = enable_emergent
        self.emergence_threshold = emergence_threshold
        self.enable_cross_domain = enable_cross_domain
        self.domain_threshold = domain_threshold
        self.max_emergent_patterns = max_emergent_patterns
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "emergent": self.enable_emergent,
                "threshold": self.emergence_threshold,
                "cross_domain": self.enable_cross_domain,
            }
        )
        return {
            "emergent_strategy_applied": True,
            "emergent": self.enable_emergent,
            "emergence_threshold": self.emergence_threshold,
            "cross_domain": self.enable_cross_domain,
            "domain_threshold": self.domain_threshold,
            "max_patterns": self.max_emergent_patterns,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "emergent": self.enable_emergent,
                "emergence_threshold": self.emergence_threshold,
                "cross_domain": self.enable_cross_domain,
                "domain_threshold": self.domain_threshold,
                "max_patterns": self.max_emergent_patterns,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_emergent": self.enable_emergent,
                "emergence_threshold": self.emergence_threshold,
                "enable_cross_domain": self.enable_cross_domain,
                "domain_threshold": self.domain_threshold,
                "max_emergent_patterns": self.max_emergent_patterns,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EmergentStrategy":
        return cls(
            enable_emergent=data.get("enable_emergent", False),
            emergence_threshold=data.get("emergence_threshold", 0.8),
            enable_cross_domain=data.get("enable_cross_domain", False),
            domain_threshold=data.get("domain_threshold", 0.6),
            max_emergent_patterns=data.get("max_emergent_patterns", 100),
        )

    def clone(self) -> "EmergentStrategy":
        return EmergentStrategy(
            enable_emergent=self.enable_emergent,
            emergence_threshold=self.emergence_threshold,
            enable_cross_domain=self.enable_cross_domain,
            domain_threshold=self.domain_threshold,
            max_emergent_patterns=self.max_emergent_patterns,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EmergentStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_emergent == other.enable_emergent
            and self.emergence_threshold == other.emergence_threshold
            and self.enable_cross_domain == other.enable_cross_domain
            and self.domain_threshold == other.domain_threshold
            and self.max_emergent_patterns == other.max_emergent_patterns
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_emergent,
                self.emergence_threshold,
                self.enable_cross_domain,
                self.domain_threshold,
                self.max_emergent_patterns,
            )
        )

    def __str__(self) -> str:
        return (
            f"EmergentStrategy(enabled={self.enable_emergent}, "
            f"threshold={self.emergence_threshold}, cross_domain={self.enable_cross_domain})"
        )


# ============================================================================
# Section 22 — Generation-specific strategies (gen1-gen20)
# ============================================================================


class Gen1ThinkingBlockStrategy(ThinkingStrategy):
    """Strategy for Gen 1: visible thinking blocks + hidden budget."""

    name: str = "gen1_thinking_block"
    description: str = "Gen 1 thinking block strategy"

    def __init__(
        self,
        block_enabled: bool = True,
        hidden_budget_ratio: float = 0.3,
        visible_budget_ratio: float = 0.7,
        min_block_tokens: int = 8,
        max_block_tokens: int = 256,
    ) -> None:
        super().__init__()
        if not 0.0 < hidden_budget_ratio < 1.0:
            raise ThinkingConfigError(
                f"hidden_budget_ratio must be in (0, 1), got {hidden_budget_ratio}",
                field="hidden_budget_ratio",
                value=hidden_budget_ratio,
            )
        if not 0.0 < visible_budget_ratio < 1.0:
            raise ThinkingConfigError(
                f"visible_budget_ratio must be in (0, 1), got {visible_budget_ratio}",
                field="visible_budget_ratio",
                value=visible_budget_ratio,
            )
        if abs(hidden_budget_ratio + visible_budget_ratio - 1.0) > 1e-6:
            raise ThinkingConfigError(
                "hidden_budget_ratio + visible_budget_ratio must equal 1.0",
                field="budget_ratios",
                value=(hidden_budget_ratio, visible_budget_ratio),
            )
        if min_block_tokens < 1:
            raise ThinkingConfigError(
                f"min_block_tokens must be >= 1, got {min_block_tokens}",
                field="min_block_tokens",
                value=min_block_tokens,
            )
        if max_block_tokens < min_block_tokens:
            raise ThinkingConfigError(
                "max_block_tokens must be >= min_block_tokens",
                field="max_block_tokens",
                value=max_block_tokens,
            )
        self.block_enabled = block_enabled
        self.hidden_budget_ratio = hidden_budget_ratio
        self.visible_budget_ratio = visible_budget_ratio
        self.min_block_tokens = min_block_tokens
        self.max_block_tokens = max_block_tokens
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        if config.thinking_budget is not None:
            hidden = int(config.thinking_budget * self.hidden_budget_ratio)
            visible = int(config.thinking_budget * self.visible_budget_ratio)
            hidden = max(self.min_block_tokens, min(self.max_block_tokens, hidden))
            visible = max(self.min_block_tokens, min(self.max_block_tokens, visible))
        else:
            hidden = visible = DEFAULT_THINKING_BUDGET
        self._applied_configs.append(
            {
                "block_enabled": self.block_enabled,
                "hidden_budget": hidden,
                "visible_budget": visible,
            }
        )
        return {
            "gen1_strategy_applied": True,
            "block_enabled": self.block_enabled,
            "hidden_budget": hidden,
            "visible_budget": visible,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "block_enabled": self.block_enabled,
                "hidden_budget_ratio": self.hidden_budget_ratio,
                "visible_budget_ratio": self.visible_budget_ratio,
                "min_block_tokens": self.min_block_tokens,
                "max_block_tokens": self.max_block_tokens,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "block_enabled": self.block_enabled,
                "hidden_budget_ratio": self.hidden_budget_ratio,
                "visible_budget_ratio": self.visible_budget_ratio,
                "min_block_tokens": self.min_block_tokens,
                "max_block_tokens": self.max_block_tokens,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen1ThinkingBlockStrategy":
        return cls(
            block_enabled=data.get("block_enabled", True),
            hidden_budget_ratio=data.get("hidden_budget_ratio", 0.3),
            visible_budget_ratio=data.get("visible_budget_ratio", 0.7),
            min_block_tokens=data.get("min_block_tokens", 8),
            max_block_tokens=data.get("max_block_tokens", 256),
        )

    def clone(self) -> "Gen1ThinkingBlockStrategy":
        return Gen1ThinkingBlockStrategy(
            block_enabled=self.block_enabled,
            hidden_budget_ratio=self.hidden_budget_ratio,
            visible_budget_ratio=self.visible_budget_ratio,
            min_block_tokens=self.min_block_tokens,
            max_block_tokens=self.max_block_tokens,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen1ThinkingBlockStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.block_enabled == other.block_enabled
            and self.hidden_budget_ratio == other.hidden_budget_ratio
            and self.visible_budget_ratio == other.visible_budget_ratio
            and self.min_block_tokens == other.min_block_tokens
            and self.max_block_tokens == other.max_block_tokens
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.block_enabled,
                self.hidden_budget_ratio,
                self.visible_budget_ratio,
                self.min_block_tokens,
                self.max_block_tokens,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen1ThinkingBlockStrategy(enabled={self.block_enabled}, "
            f"hidden={self.hidden_budget_ratio}, visible={self.visible_budget_ratio})"
        )


class Gen2ParallelCandidateStrategy(ThinkingStrategy):
    """Strategy for Gen 2: parallel candidate generation."""

    name: str = "gen2_parallel_candidate"
    description: str = "Gen 2 parallel candidate strategy"

    def __init__(
        self,
        candidate_count: int = 4,
        max_candidates: int = 32,
        diversity_weight: float = 0.3,
        selection_method: str = "greedy",
        enable_dedup: bool = True,
    ) -> None:
        super().__init__()
        if candidate_count < MIN_N_CANDIDATES:
            raise ThinkingConfigError(
                f"candidate_count must be >= {MIN_N_CANDIDATES}, got {candidate_count}",
                field="candidate_count",
                value=candidate_count,
            )
        if candidate_count > max_candidates:
            raise ThinkingConfigError(
                "candidate_count must be <= max_candidates",
                field="candidate_count",
                value=candidate_count,
            )
        if not 0.0 <= diversity_weight <= 1.0:
            raise ThinkingConfigError(
                f"diversity_weight must be in [0, 1], got {diversity_weight}",
                field="diversity_weight",
                value=diversity_weight,
            )
        if selection_method not in ("greedy", "round_robin", "weighted", "random"):
            raise ThinkingConfigError(
                f"selection_method must be 'greedy', 'round_robin', 'weighted', or 'random', "
                f"got {selection_method!r}",
                field="selection_method",
                value=selection_method,
            )
        self.candidate_count = candidate_count
        self.max_candidates = max_candidates
        self.diversity_weight = diversity_weight
        self.selection_method = selection_method
        self.enable_dedup = enable_dedup
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        config.n_candidates = min(self.candidate_count, self.max_candidates)
        self._applied_configs.append(
            {
                "candidate_count": config.n_candidates,
                "diversity_weight": self.diversity_weight,
                "selection_method": self.selection_method,
            }
        )
        return {
            "gen2_strategy_applied": True,
            "candidate_count": config.n_candidates,
            "diversity_weight": self.diversity_weight,
            "selection_method": self.selection_method,
            "dedup_enabled": self.enable_dedup,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "candidate_count": self.candidate_count,
                "max_candidates": self.max_candidates,
                "diversity_weight": self.diversity_weight,
                "selection_method": self.selection_method,
                "enable_dedup": self.enable_dedup,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "candidate_count": self.candidate_count,
                "max_candidates": self.max_candidates,
                "diversity_weight": self.diversity_weight,
                "selection_method": self.selection_method,
                "enable_dedup": self.enable_dedup,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen2ParallelCandidateStrategy":
        return cls(
            candidate_count=data.get("candidate_count", DEFAULT_N_CANDIDATES),
            max_candidates=data.get("max_candidates", 32),
            diversity_weight=data.get("diversity_weight", 0.3),
            selection_method=data.get("selection_method", "greedy"),
            enable_dedup=data.get("enable_dedup", True),
        )

    def clone(self) -> "Gen2ParallelCandidateStrategy":
        return Gen2ParallelCandidateStrategy(
            candidate_count=self.candidate_count,
            max_candidates=self.max_candidates,
            diversity_weight=self.diversity_weight,
            selection_method=self.selection_method,
            enable_dedup=self.enable_dedup,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen2ParallelCandidateStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.candidate_count == other.candidate_count
            and self.max_candidates == other.max_candidates
            and self.diversity_weight == other.diversity_weight
            and self.selection_method == other.selection_method
            and self.enable_dedup == other.enable_dedup
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.candidate_count,
                self.max_candidates,
                self.diversity_weight,
                self.selection_method,
                self.enable_dedup,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen2ParallelCandidateStrategy(count={self.candidate_count}, "
            f"method={self.selection_method}, dedup={self.enable_dedup})"
        )


class Gen3ProtocolPhaseStrategy(ThinkingStrategy):
    """Strategy for Gen 3: custom protocol phase control."""

    name: str = "gen3_protocol_phase"
    description: str = "Gen 3 protocol phase strategy"

    def __init__(
        self,
        phase_names: Optional[tuple[str, ...]] = None,
        custom_phases: Optional[dict[str, dict[str, Any]]] = None,
        phase_order: Optional[list[str]] = None,
        skip_phases: Optional[list[str]] = None,
        repeat_phases: Optional[dict[str, int]] = None,
    ) -> None:
        super().__init__()
        self.phase_names = phase_names or DEFAULT_PHASE_NAMES
        self.custom_phases = dict(custom_phases or {})
        self.phase_order = list(phase_order or [])
        self.skip_phases = set(skip_phases or [])
        self.repeat_phases = dict(repeat_phases or {})
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        config.protocol_phases = self.phase_names
        self._applied_configs.append(
            {
                "phase_names": list(self.phase_names),
                "custom_phases": dict(self.custom_phases),
                "skip_phases": sorted(self.skip_phases),
            }
        )
        return {
            "gen3_strategy_applied": True,
            "phase_names": list(self.phase_names),
            "custom_phase_count": len(self.custom_phases),
            "skip_phases": sorted(self.skip_phases),
            "repeat_phases": dict(self.repeat_phases),
        }

    def add_custom_phase(self, name: str, config: dict[str, Any]) -> None:
        """Add a custom phase configuration."""
        self.custom_phases[name] = dict(config)

    def remove_custom_phase(self, name: str) -> bool:
        """Remove a custom phase. Returns True if removed."""
        return self.custom_phases.pop(name, None) is not None

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "phase_names": list(self.phase_names),
                "custom_phase_count": len(self.custom_phases),
                "phase_order_count": len(self.phase_order),
                "skip_phase_count": len(self.skip_phases),
                "repeat_phase_count": len(self.repeat_phases),
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "phase_names": list(self.phase_names),
                "custom_phases": dict(self.custom_phases),
                "phase_order": list(self.phase_order),
                "skip_phases": sorted(self.skip_phases),
                "repeat_phases": dict(self.repeat_phases),
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen3ProtocolPhaseStrategy":
        return cls(
            phase_names=tuple(data.get("phase_names", DEFAULT_PHASE_NAMES)),
            custom_phases=data.get("custom_phases", {}),
            phase_order=list(data.get("phase_order", [])),
            skip_phases=list(data.get("skip_phases", [])),
            repeat_phases=data.get("repeat_phases", {}),
        )

    def clone(self) -> "Gen3ProtocolPhaseStrategy":
        return Gen3ProtocolPhaseStrategy(
            phase_names=self.phase_names,
            custom_phases=dict(self.custom_phases),
            phase_order=list(self.phase_order),
            skip_phases=list(self.skip_phases),
            repeat_phases=dict(self.repeat_phases),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen3ProtocolPhaseStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.phase_names == other.phase_names
            and self.custom_phases == other.custom_phases
            and self.phase_order == other.phase_order
            and self.skip_phases == other.skip_phases
            and self.repeat_phases == other.repeat_phases
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.phase_names,
                tuple(sorted(self.custom_phases.items())),
                tuple(self.phase_order),
                frozenset(self.skip_phases),
                tuple(sorted(self.repeat_phases.items())),
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen3ProtocolPhaseStrategy(phases={len(self.phase_names)}, "
            f"custom={len(self.custom_phases)}, skip={len(self.skip_phases)})"
        )


class Gen4SelfConsistencyStrategy(ThinkingStrategy):
    """Strategy for Gen 4: self-consistency voting."""

    name: str = "gen4_self_consistency"
    description: str = "Gen 4 self-consistency strategy"

    def __init__(
        self,
        sample_count: int = 5,
        agreement_threshold: float = 0.5,
        voting_method: str = "majority",
        enable_weighted_voting: bool = False,
        weight_decay: float = 0.9,
    ) -> None:
        super().__init__()
        if sample_count < 1:
            raise ThinkingConfigError(
                f"sample_count must be >= 1, got {sample_count}",
                field="sample_count",
                value=sample_count,
            )
        if not 0.0 <= agreement_threshold <= 1.0:
            raise ThinkingConfigError(
                f"agreement_threshold must be in [0, 1], got {agreement_threshold}",
                field="agreement_threshold",
                value=agreement_threshold,
            )
        if voting_method not in ("majority", "unanimous", "weighted", "plurality"):
            raise ThinkingConfigError(
                f"voting_method must be 'majority', 'unanimous', 'weighted', or 'plurality', "
                f"got {voting_method!r}",
                field="voting_method",
                value=voting_method,
            )
        if not 0.0 < weight_decay <= 1.0:
            raise ThinkingConfigError(
                f"weight_decay must be in (0, 1], got {weight_decay}",
                field="weight_decay",
                value=weight_decay,
            )
        self.sample_count = sample_count
        self.agreement_threshold = agreement_threshold
        self.voting_method = voting_method
        self.enable_weighted_voting = enable_weighted_voting
        self.weight_decay = weight_decay
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        config.self_consistency_samples = self.sample_count
        self._applied_configs.append(
            {
                "sample_count": self.sample_count,
                "agreement_threshold": self.agreement_threshold,
                "voting_method": self.voting_method,
            }
        )
        return {
            "gen4_strategy_applied": True,
            "sample_count": self.sample_count,
            "agreement_threshold": self.agreement_threshold,
            "voting_method": self.voting_method,
            "weighted_voting": self.enable_weighted_voting,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "sample_count": self.sample_count,
                "agreement_threshold": self.agreement_threshold,
                "voting_method": self.voting_method,
                "enable_weighted_voting": self.enable_weighted_voting,
                "weight_decay": self.weight_decay,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "sample_count": self.sample_count,
                "agreement_threshold": self.agreement_threshold,
                "voting_method": self.voting_method,
                "enable_weighted_voting": self.enable_weighted_voting,
                "weight_decay": self.weight_decay,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen4SelfConsistencyStrategy":
        return cls(
            sample_count=data.get("sample_count", 5),
            agreement_threshold=data.get("agreement_threshold", 0.5),
            voting_method=data.get("voting_method", "majority"),
            enable_weighted_voting=data.get("enable_weighted_voting", False),
            weight_decay=data.get("weight_decay", 0.9),
        )

    def clone(self) -> "Gen4SelfConsistencyStrategy":
        return Gen4SelfConsistencyStrategy(
            sample_count=self.sample_count,
            agreement_threshold=self.agreement_threshold,
            voting_method=self.voting_method,
            enable_weighted_voting=self.enable_weighted_voting,
            weight_decay=self.weight_decay,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen4SelfConsistencyStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.sample_count == other.sample_count
            and self.agreement_threshold == other.agreement_threshold
            and self.voting_method == other.voting_method
            and self.enable_weighted_voting == other.enable_weighted_voting
            and self.weight_decay == other.weight_decay
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.sample_count,
                self.agreement_threshold,
                self.voting_method,
                self.enable_weighted_voting,
                self.weight_decay,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen4SelfConsistencyStrategy(samples={self.sample_count}, "
            f"threshold={self.agreement_threshold}, method={self.voting_method})"
        )


class Gen5RefusalStrategy(ThinkingStrategy):
    """Strategy for Gen 5: uncertainty-based refusal."""

    name: str = "gen5_refusal"
    description: str = "Gen 5 refusal strategy"

    def __init__(
        self,
        refusal_threshold: float = 0.0,
        min_threshold: float = 0.0,
        max_threshold: float = 0.9,
        safety_level: float = 0.0,
        refusal_categories: Optional[list[str]] = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= refusal_threshold <= 1.0:
            raise ThinkingConfigError(
                f"refusal_threshold must be in [0, 1], got {refusal_threshold}",
                field="refusal_threshold",
                value=refusal_threshold,
            )
        if not 0.0 <= min_threshold <= 1.0:
            raise ThinkingConfigError(
                f"min_threshold must be in [0, 1], got {min_threshold}",
                field="min_threshold",
                value=min_threshold,
            )
        if not 0.0 <= max_threshold <= 1.0:
            raise ThinkingConfigError(
                f"max_threshold must be in [0, 1], got {max_threshold}",
                field="max_threshold",
                value=max_threshold,
            )
        if max_threshold < min_threshold:
            raise ThinkingConfigError(
                "max_threshold must be >= min_threshold",
                field="max_threshold",
                value=max_threshold,
            )
        self.refusal_threshold = refusal_threshold
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.safety_level = safety_level
        self.refusal_categories = list(refusal_categories or [])
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        threshold = self.min_threshold + self.safety_level * (
            self.max_threshold - self.min_threshold
        )
        config.refusal_threshold = max(self.refusal_threshold, threshold)
        self._applied_configs.append(
            {
                "refusal_threshold": config.refusal_threshold,
                "safety_level": self.safety_level,
            }
        )
        return {
            "gen5_strategy_applied": True,
            "refusal_threshold": config.refusal_threshold,
            "safety_level": self.safety_level,
            "categories": list(self.refusal_categories),
        }

    def add_refusal_category(self, category: str) -> None:
        """Add a refusal category."""
        if category not in self.refusal_categories:
            self.refusal_categories.append(category)

    def remove_refusal_category(self, category: str) -> bool:
        """Remove a refusal category. Returns True if removed."""
        if category in self.refusal_categories:
            self.refusal_categories.remove(category)
            return True
        return False

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "refusal_threshold": self.refusal_threshold,
                "min_threshold": self.min_threshold,
                "max_threshold": self.max_threshold,
                "safety_level": self.safety_level,
                "refusal_categories": list(self.refusal_categories),
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "refusal_threshold": self.refusal_threshold,
                "min_threshold": self.min_threshold,
                "max_threshold": self.max_threshold,
                "safety_level": self.safety_level,
                "refusal_categories": list(self.refusal_categories),
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen5RefusalStrategy":
        return cls(
            refusal_threshold=data.get("refusal_threshold", 0.0),
            min_threshold=data.get("min_threshold", 0.0),
            max_threshold=data.get("max_threshold", 0.9),
            safety_level=data.get("safety_level", 0.0),
            refusal_categories=list(data.get("refusal_categories", [])),
        )

    def clone(self) -> "Gen5RefusalStrategy":
        return Gen5RefusalStrategy(
            refusal_threshold=self.refusal_threshold,
            min_threshold=self.min_threshold,
            max_threshold=self.max_threshold,
            safety_level=self.safety_level,
            refusal_categories=list(self.refusal_categories),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen5RefusalStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.refusal_threshold == other.refusal_threshold
            and self.min_threshold == other.min_threshold
            and self.max_threshold == other.max_threshold
            and self.safety_level == other.safety_level
            and self.refusal_categories == other.refusal_categories
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.refusal_threshold,
                self.min_threshold,
                self.max_threshold,
                self.safety_level,
                tuple(self.refusal_categories),
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen5RefusalStrategy(threshold={self.refusal_threshold}, "
            f"safety={self.safety_level}, categories={len(self.refusal_categories)})"
        )


class Gen6ToolUseStrategy(ThinkingStrategy):
    """Strategy for Gen 6: tool use within thinking."""

    name: str = "gen6_tool_use"
    description: str = "Gen 6 tool use strategy"

    def __init__(
        self,
        max_tool_calls: int = 5,
        max_chain_steps: int = 10,
        enable_caching: bool = False,
        cache_ttl_seconds: int = 3600,
        tool_timeout_seconds: float = 30.0,
        enable_tool_chaining: bool = True,
    ) -> None:
        super().__init__()
        if max_tool_calls < 0:
            raise ThinkingConfigError(
                f"max_tool_calls must be non-negative, got {max_tool_calls}",
                field="max_tool_calls",
                value=max_tool_calls,
            )
        if max_chain_steps < 1:
            raise ThinkingConfigError(
                f"max_chain_steps must be >= 1, got {max_chain_steps}",
                field="max_chain_steps",
                value=max_chain_steps,
            )
        if cache_ttl_seconds < 1:
            raise ThinkingConfigError(
                f"cache_ttl_seconds must be >= 1, got {cache_ttl_seconds}",
                field="cache_ttl_seconds",
                value=cache_ttl_seconds,
            )
        if tool_timeout_seconds < 1.0:
            raise ThinkingConfigError(
                f"tool_timeout_seconds must be >= 1.0, got {tool_timeout_seconds}",
                field="tool_timeout_seconds",
                value=tool_timeout_seconds,
            )
        self.max_tool_calls = max_tool_calls
        self.max_chain_steps = max_chain_steps
        self.enable_caching = enable_caching
        self.cache_ttl_seconds = cache_ttl_seconds
        self.tool_timeout_seconds = tool_timeout_seconds
        self.enable_tool_chaining = enable_tool_chaining
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        config.max_tool_calls = self.max_tool_calls
        config.max_chain_steps = self.max_chain_steps
        self._applied_configs.append(
            {
                "max_tool_calls": self.max_tool_calls,
                "max_chain_steps": self.max_chain_steps,
                "caching": self.enable_caching,
            }
        )
        return {
            "gen6_strategy_applied": True,
            "max_tool_calls": self.max_tool_calls,
            "max_chain_steps": self.max_chain_steps,
            "caching_enabled": self.enable_caching,
            "tool_chaining": self.enable_tool_chaining,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "max_tool_calls": self.max_tool_calls,
                "max_chain_steps": self.max_chain_steps,
                "enable_caching": self.enable_caching,
                "cache_ttl_seconds": self.cache_ttl_seconds,
                "tool_timeout_seconds": self.tool_timeout_seconds,
                "enable_tool_chaining": self.enable_tool_chaining,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "max_tool_calls": self.max_tool_calls,
                "max_chain_steps": self.max_chain_steps,
                "enable_caching": self.enable_caching,
                "cache_ttl_seconds": self.cache_ttl_seconds,
                "tool_timeout_seconds": self.tool_timeout_seconds,
                "enable_tool_chaining": self.enable_tool_chaining,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen6ToolUseStrategy":
        return cls(
            max_tool_calls=data.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS),
            max_chain_steps=data.get("max_chain_steps", 10),
            enable_caching=data.get("enable_caching", False),
            cache_ttl_seconds=data.get("cache_ttl_seconds", 3600),
            tool_timeout_seconds=data.get("tool_timeout_seconds", 30.0),
            enable_tool_chaining=data.get("enable_tool_chaining", True),
        )

    def clone(self) -> "Gen6ToolUseStrategy":
        return Gen6ToolUseStrategy(
            max_tool_calls=self.max_tool_calls,
            max_chain_steps=self.max_chain_steps,
            enable_caching=self.enable_caching,
            cache_ttl_seconds=self.cache_ttl_seconds,
            tool_timeout_seconds=self.tool_timeout_seconds,
            enable_tool_chaining=self.enable_tool_chaining,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen6ToolUseStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.max_tool_calls == other.max_tool_calls
            and self.max_chain_steps == other.max_chain_steps
            and self.enable_caching == other.enable_caching
            and self.cache_ttl_seconds == other.cache_ttl_seconds
            and self.tool_timeout_seconds == other.tool_timeout_seconds
            and self.enable_tool_chaining == other.enable_tool_chaining
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.max_tool_calls,
                self.max_chain_steps,
                self.enable_caching,
                self.cache_ttl_seconds,
                self.tool_timeout_seconds,
                self.enable_tool_chaining,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen6ToolUseStrategy(max_calls={self.max_tool_calls}, "
            f"max_chain={self.max_chain_steps}, caching={self.enable_caching})"
        )


class Gen7CollaborativeDebateStrategy(ThinkingStrategy):
    """Strategy for Gen 7: collaborative debate."""

    name: str = "gen7_collaborative_debate"
    description: str = "Gen 7 collaborative debate strategy"

    def __init__(
        self,
        n_agents: int = 3,
        quality_scoring: bool = True,
        self_consistency_samples: int = 3,
        consensus_required: bool = False,
        moderator_enabled: bool = True,
        debate_rounds: int = 1,
        enable_cross_examination: bool = False,
    ) -> None:
        super().__init__()
        if n_agents < MIN_N_AGENTS or n_agents > MAX_N_AGENTS:
            raise ThinkingConfigError(
                f"n_agents must be in [{MIN_N_AGENTS}, {MAX_N_AGENTS}], got {n_agents}",
                field="n_agents",
                value=n_agents,
            )
        if self_consistency_samples < MIN_SELF_CONSISTENCY_SAMPLES:
            raise ThinkingConfigError(
                f"self_consistency_samples must be >= {MIN_SELF_CONSISTENCY_SAMPLES}, "
                f"got {self_consistency_samples}",
                field="self_consistency_samples",
                value=self_consistency_samples,
            )
        if debate_rounds < 1:
            raise ThinkingConfigError(
                f"debate_rounds must be >= 1, got {debate_rounds}",
                field="debate_rounds",
                value=debate_rounds,
            )
        self.n_agents = n_agents
        self.quality_scoring = quality_scoring
        self.self_consistency_samples = self_consistency_samples
        self.consensus_required = consensus_required
        self.moderator_enabled = moderator_enabled
        self.debate_rounds = debate_rounds
        self.enable_cross_examination = enable_cross_examination
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        config.n_agents = self.n_agents
        config.quality_scoring = self.quality_scoring
        config.self_consistency_samples = self.self_consistency_samples
        self._applied_configs.append(
            {
                "n_agents": self.n_agents,
                "quality_scoring": self.quality_scoring,
                "debate_rounds": self.debate_rounds,
            }
        )
        return {
            "gen7_strategy_applied": True,
            "n_agents": self.n_agents,
            "quality_scoring": self.quality_scoring,
            "self_consistency_samples": self.self_consistency_samples,
            "consensus_required": self.consensus_required,
            "moderator_enabled": self.moderator_enabled,
            "debate_rounds": self.debate_rounds,
            "cross_examination": self.enable_cross_examination,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "n_agents": self.n_agents,
                "quality_scoring": self.quality_scoring,
                "self_consistency_samples": self.self_consistency_samples,
                "consensus_required": self.consensus_required,
                "moderator_enabled": self.moderator_enabled,
                "debate_rounds": self.debate_rounds,
                "enable_cross_examination": self.enable_cross_examination,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "n_agents": self.n_agents,
                "quality_scoring": self.quality_scoring,
                "self_consistency_samples": self.self_consistency_samples,
                "consensus_required": self.consensus_required,
                "moderator_enabled": self.moderator_enabled,
                "debate_rounds": self.debate_rounds,
                "enable_cross_examination": self.enable_cross_examination,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen7CollaborativeDebateStrategy":
        return cls(
            n_agents=data.get("n_agents", DEFAULT_N_AGENTS),
            quality_scoring=data.get("quality_scoring", True),
            self_consistency_samples=data.get("self_consistency_samples", 3),
            consensus_required=data.get("consensus_required", False),
            moderator_enabled=data.get("moderator_enabled", True),
            debate_rounds=data.get("debate_rounds", 1),
            enable_cross_examination=data.get("enable_cross_examination", False),
        )

    def clone(self) -> "Gen7CollaborativeDebateStrategy":
        return Gen7CollaborativeDebateStrategy(
            n_agents=self.n_agents,
            quality_scoring=self.quality_scoring,
            self_consistency_samples=self.self_consistency_samples,
            consensus_required=self.consensus_required,
            moderator_enabled=self.moderator_enabled,
            debate_rounds=self.debate_rounds,
            enable_cross_examination=self.enable_cross_examination,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen7CollaborativeDebateStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.n_agents == other.n_agents
            and self.quality_scoring == other.quality_scoring
            and self.self_consistency_samples == other.self_consistency_samples
            and self.consensus_required == other.consensus_required
            and self.moderator_enabled == other.moderator_enabled
            and self.debate_rounds == other.debate_rounds
            and self.enable_cross_examination == other.enable_cross_examination
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.n_agents,
                self.quality_scoring,
                self.self_consistency_samples,
                self.consensus_required,
                self.moderator_enabled,
                self.debate_rounds,
                self.enable_cross_examination,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen7CollaborativeDebateStrategy(agents={self.n_agents}, "
            f"rounds={self.debate_rounds}, moderator={self.moderator_enabled})"
        )


class Gen8MetaCognitionStrategy(ThinkingStrategy):
    """Strategy for Gen 8: meta-cognition."""

    name: str = "gen8_meta_cognition"
    description: str = "Gen 8 meta-cognition strategy"

    def __init__(
        self,
        enable_self_monitoring: bool = True,
        enable_error_detection: bool = True,
        enable_correction: bool = False,
        monitoring_interval: int = 5,
        correction_threshold: float = 0.4,
        enable_self_reflection: bool = True,
        reflection_depth: int = 2,
    ) -> None:
        super().__init__()
        if monitoring_interval < 1:
            raise ThinkingConfigError(
                f"monitoring_interval must be >= 1, got {monitoring_interval}",
                field="monitoring_interval",
                value=monitoring_interval,
            )
        if not 0.0 <= correction_threshold <= 1.0:
            raise ThinkingConfigError(
                f"correction_threshold must be in [0, 1], got {correction_threshold}",
                field="correction_threshold",
                value=correction_threshold,
            )
        if reflection_depth < 1:
            raise ThinkingConfigError(
                f"reflection_depth must be >= 1, got {reflection_depth}",
                field="reflection_depth",
                value=reflection_depth,
            )
        self.enable_self_monitoring = enable_self_monitoring
        self.enable_error_detection = enable_error_detection
        self.enable_correction = enable_correction
        self.monitoring_interval = monitoring_interval
        self.correction_threshold = correction_threshold
        self.enable_self_reflection = enable_self_reflection
        self.reflection_depth = reflection_depth
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "self_monitoring": self.enable_self_monitoring,
                "error_detection": self.enable_error_detection,
                "correction": self.enable_correction,
                "reflection_depth": self.reflection_depth,
            }
        )
        return {
            "gen8_strategy_applied": True,
            "self_monitoring": self.enable_self_monitoring,
            "error_detection": self.enable_error_detection,
            "correction": self.enable_correction,
            "monitoring_interval": self.monitoring_interval,
            "correction_threshold": self.correction_threshold,
            "self_reflection": self.enable_self_reflection,
            "reflection_depth": self.reflection_depth,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "self_monitoring": self.enable_self_monitoring,
                "error_detection": self.enable_error_detection,
                "correction": self.enable_correction,
                "monitoring_interval": self.monitoring_interval,
                "correction_threshold": self.correction_threshold,
                "enable_self_reflection": self.enable_self_reflection,
                "reflection_depth": self.reflection_depth,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_self_monitoring": self.enable_self_monitoring,
                "enable_error_detection": self.enable_error_detection,
                "enable_correction": self.enable_correction,
                "monitoring_interval": self.monitoring_interval,
                "correction_threshold": self.correction_threshold,
                "enable_self_reflection": self.enable_self_reflection,
                "reflection_depth": self.reflection_depth,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen8MetaCognitionStrategy":
        return cls(
            enable_self_monitoring=data.get("enable_self_monitoring", True),
            enable_error_detection=data.get("enable_error_detection", True),
            enable_correction=data.get("enable_correction", False),
            monitoring_interval=data.get("monitoring_interval", 5),
            correction_threshold=data.get("correction_threshold", 0.4),
            enable_self_reflection=data.get("enable_self_reflection", True),
            reflection_depth=data.get("reflection_depth", 2),
        )

    def clone(self) -> "Gen8MetaCognitionStrategy":
        return Gen8MetaCognitionStrategy(
            enable_self_monitoring=self.enable_self_monitoring,
            enable_error_detection=self.enable_error_detection,
            enable_correction=self.enable_correction,
            monitoring_interval=self.monitoring_interval,
            correction_threshold=self.correction_threshold,
            enable_self_reflection=self.enable_self_reflection,
            reflection_depth=self.reflection_depth,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen8MetaCognitionStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_self_monitoring == other.enable_self_monitoring
            and self.enable_error_detection == other.enable_error_detection
            and self.enable_correction == other.enable_correction
            and self.monitoring_interval == other.monitoring_interval
            and self.correction_threshold == other.correction_threshold
            and self.enable_self_reflection == other.enable_self_reflection
            and self.reflection_depth == other.reflection_depth
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_self_monitoring,
                self.enable_error_detection,
                self.enable_correction,
                self.monitoring_interval,
                self.correction_threshold,
                self.enable_self_reflection,
                self.reflection_depth,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen8MetaCognitionStrategy(monitor={self.enable_self_monitoring}, "
            f"detect={self.enable_error_detection}, reflect={self.enable_self_reflection})"
        )


class Gen9CausalReasoningStrategy(ThinkingStrategy):
    """Strategy for Gen 9: causal reasoning."""

    name: str = "gen9_causal_reasoning"
    description: str = "Gen 9 causal reasoning strategy"

    def __init__(
        self,
        enable_causal_graph: bool = True,
        max_causal_edges: int = 50,
        enable_counterfactual: bool = False,
        confidence_threshold: float = 0.6,
        enable_dag_validation: bool = True,
        max_ancestors: int = 10,
    ) -> None:
        super().__init__()
        if max_causal_edges < 1:
            raise ThinkingConfigError(
                f"max_causal_edges must be >= 1, got {max_causal_edges}",
                field="max_causal_edges",
                value=max_causal_edges,
            )
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ThinkingConfigError(
                f"confidence_threshold must be in [0, 1], got {confidence_threshold}",
                field="confidence_threshold",
                value=confidence_threshold,
            )
        if max_ancestors < 1:
            raise ThinkingConfigError(
                f"max_ancestors must be >= 1, got {max_ancestors}",
                field="max_ancestors",
                value=max_ancestors,
            )
        self.enable_causal_graph = enable_causal_graph
        self.max_causal_edges = max_causal_edges
        self.enable_counterfactual = enable_counterfactual
        self.confidence_threshold = confidence_threshold
        self.enable_dag_validation = enable_dag_validation
        self.max_ancestors = max_ancestors
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "causal_graph": self.enable_causal_graph,
                "max_edges": self.max_causal_edges,
                "counterfactual": self.enable_counterfactual,
            }
        )
        return {
            "gen9_strategy_applied": True,
            "causal_graph": self.enable_causal_graph,
            "max_causal_edges": self.max_causal_edges,
            "counterfactual": self.enable_counterfactual,
            "confidence_threshold": self.confidence_threshold,
            "dag_validation": self.enable_dag_validation,
            "max_ancestors": self.max_ancestors,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "causal_graph": self.enable_causal_graph,
                "max_causal_edges": self.max_causal_edges,
                "counterfactual": self.enable_counterfactual,
                "confidence_threshold": self.confidence_threshold,
                "dag_validation": self.enable_dag_validation,
                "max_ancestors": self.max_ancestors,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_causal_graph": self.enable_causal_graph,
                "max_causal_edges": self.max_causal_edges,
                "enable_counterfactual": self.enable_counterfactual,
                "confidence_threshold": self.confidence_threshold,
                "enable_dag_validation": self.enable_dag_validation,
                "max_ancestors": self.max_ancestors,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen9CausalReasoningStrategy":
        return cls(
            enable_causal_graph=data.get("enable_causal_graph", True),
            max_causal_edges=data.get("max_causal_edges", 50),
            enable_counterfactual=data.get("enable_counterfactual", False),
            confidence_threshold=data.get("confidence_threshold", 0.6),
            enable_dag_validation=data.get("enable_dag_validation", True),
            max_ancestors=data.get("max_ancestors", 10),
        )

    def clone(self) -> "Gen9CausalReasoningStrategy":
        return Gen9CausalReasoningStrategy(
            enable_causal_graph=self.enable_causal_graph,
            max_causal_edges=self.max_causal_edges,
            enable_counterfactual=self.enable_counterfactual,
            confidence_threshold=self.confidence_threshold,
            enable_dag_validation=self.enable_dag_validation,
            max_ancestors=self.max_ancestors,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen9CausalReasoningStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_causal_graph == other.enable_causal_graph
            and self.max_causal_edges == other.max_causal_edges
            and self.enable_counterfactual == other.enable_counterfactual
            and self.confidence_threshold == other.confidence_threshold
            and self.enable_dag_validation == other.enable_dag_validation
            and self.max_ancestors == other.max_ancestors
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_causal_graph,
                self.max_causal_edges,
                self.enable_counterfactual,
                self.confidence_threshold,
                self.enable_dag_validation,
                self.max_ancestors,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen9CausalReasoningStrategy(graph={self.enable_causal_graph}, "
            f"max_edges={self.max_causal_edges}, counterfactual={self.enable_counterfactual})"
        )


class Gen10TemporalReasoningStrategy(ThinkingStrategy):
    """Strategy for Gen 10: temporal reasoning."""

    name: str = "gen10_temporal_reasoning"
    description: str = "Gen 10 temporal reasoning strategy"

    def __init__(
        self,
        enable_temporal_chain: bool = True,
        max_temporal_steps: int = 10,
        enable_duration_estimation: bool = False,
        discount_factor: float = 0.95,
        enable_temporal_causal: bool = False,
        max_temporal_horizon: int = 100,
    ) -> None:
        super().__init__()
        if max_temporal_steps < 1:
            raise ThinkingConfigError(
                f"max_temporal_steps must be >= 1, got {max_temporal_steps}",
                field="max_temporal_steps",
                value=max_temporal_steps,
            )
        if not 0.0 <= discount_factor <= 1.0:
            raise ThinkingConfigError(
                f"discount_factor must be in [0, 1], got {discount_factor}",
                field="discount_factor",
                value=discount_factor,
            )
        if max_temporal_horizon < 1:
            raise ThinkingConfigError(
                f"max_temporal_horizon must be >= 1, got {max_temporal_horizon}",
                field="max_temporal_horizon",
                value=max_temporal_horizon,
            )
        self.enable_temporal_chain = enable_temporal_chain
        self.max_temporal_steps = max_temporal_steps
        self.enable_duration_estimation = enable_duration_estimation
        self.discount_factor = discount_factor
        self.enable_temporal_causal = enable_temporal_causal
        self.max_temporal_horizon = max_temporal_horizon
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "temporal_chain": self.enable_temporal_chain,
                "max_steps": self.max_temporal_steps,
                "duration_estimation": self.enable_duration_estimation,
            }
        )
        return {
            "gen10_strategy_applied": True,
            "temporal_chain": self.enable_temporal_chain,
            "max_temporal_steps": self.max_temporal_steps,
            "duration_estimation": self.enable_duration_estimation,
            "discount_factor": self.discount_factor,
            "temporal_causal": self.enable_temporal_causal,
            "max_temporal_horizon": self.max_temporal_horizon,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "temporal_chain": self.enable_temporal_chain,
                "max_temporal_steps": self.max_temporal_steps,
                "duration_estimation": self.enable_duration_estimation,
                "discount_factor": self.discount_factor,
                "enable_temporal_causal": self.enable_temporal_causal,
                "max_temporal_horizon": self.max_temporal_horizon,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_temporal_chain": self.enable_temporal_chain,
                "max_temporal_steps": self.max_temporal_steps,
                "enable_duration_estimation": self.enable_duration_estimation,
                "discount_factor": self.discount_factor,
                "enable_temporal_causal": self.enable_temporal_causal,
                "max_temporal_horizon": self.max_temporal_horizon,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen10TemporalReasoningStrategy":
        return cls(
            enable_temporal_chain=data.get("enable_temporal_chain", True),
            max_temporal_steps=data.get("max_temporal_steps", 10),
            enable_duration_estimation=data.get("enable_duration_estimation", False),
            discount_factor=data.get("discount_factor", 0.95),
            enable_temporal_causal=data.get("enable_temporal_causal", False),
            max_temporal_horizon=data.get("max_temporal_horizon", 100),
        )

    def clone(self) -> "Gen10TemporalReasoningStrategy":
        return Gen10TemporalReasoningStrategy(
            enable_temporal_chain=self.enable_temporal_chain,
            max_temporal_steps=self.max_temporal_steps,
            enable_duration_estimation=self.enable_duration_estimation,
            discount_factor=self.discount_factor,
            enable_temporal_causal=self.enable_temporal_causal,
            max_temporal_horizon=self.max_temporal_horizon,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen10TemporalReasoningStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_temporal_chain == other.enable_temporal_chain
            and self.max_temporal_steps == other.max_temporal_steps
            and self.enable_duration_estimation == other.enable_duration_estimation
            and self.discount_factor == other.discount_factor
            and self.enable_temporal_causal == other.enable_temporal_causal
            and self.max_temporal_horizon == other.max_temporal_horizon
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_temporal_chain,
                self.max_temporal_steps,
                self.enable_duration_estimation,
                self.discount_factor,
                self.enable_temporal_causal,
                self.max_temporal_horizon,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen10TemporalReasoningStrategy(chain={self.enable_temporal_chain}, "
            f"max_steps={self.max_temporal_steps}, discount={self.discount_factor})"
        )


class Gen11UncertaintyQuantificationStrategy(ThinkingStrategy):
    """Strategy for Gen 11: uncertainty quantification."""

    name: str = "gen11_uncertainty_quantification"
    description: str = "Gen 11 uncertainty quantification strategy"

    def __init__(
        self,
        enable_uncertainty_estimation: bool = True,
        uncertainty_method: str = "entropy",
        refusal_on_high_uncertainty: bool = False,
        uncertainty_threshold: float = 0.7,
        calibration_bins: int = 10,
        enable_confidence_intervals: bool = False,
        confidence_level: float = 0.95,
    ) -> None:
        super().__init__()
        if uncertainty_method not in ("entropy", "variance", "ensemble"):
            raise ThinkingConfigError(
                f"uncertainty_method must be 'entropy', 'variance', or 'ensemble', "
                f"got {uncertainty_method!r}",
                field="uncertainty_method",
                value=uncertainty_method,
            )
        if not 0.0 <= uncertainty_threshold <= 1.0:
            raise ThinkingConfigError(
                f"uncertainty_threshold must be in [0, 1], got {uncertainty_threshold}",
                field="uncertainty_threshold",
                value=uncertainty_threshold,
            )
        if calibration_bins < 1:
            raise ThinkingConfigError(
                f"calibration_bins must be >= 1, got {calibration_bins}",
                field="calibration_bins",
                value=calibration_bins,
            )
        if not 0.0 < confidence_level < 1.0:
            raise ThinkingConfigError(
                f"confidence_level must be in (0, 1), got {confidence_level}",
                field="confidence_level",
                value=confidence_level,
            )
        self.enable_uncertainty_estimation = enable_uncertainty_estimation
        self.uncertainty_method = uncertainty_method
        self.refusal_on_high_uncertainty = refusal_on_high_uncertainty
        self.uncertainty_threshold = uncertainty_threshold
        self.calibration_bins = calibration_bins
        self.enable_confidence_intervals = enable_confidence_intervals
        self.confidence_level = confidence_level
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "uncertainty_estimation": self.enable_uncertainty_estimation,
                "method": self.uncertainty_method,
                "threshold": self.uncertainty_threshold,
            }
        )
        return {
            "gen11_strategy_applied": True,
            "uncertainty_estimation": self.enable_uncertainty_estimation,
            "method": self.uncertainty_method,
            "refusal_on_high_uncertainty": self.refusal_on_high_uncertainty,
            "uncertainty_threshold": self.uncertainty_threshold,
            "calibration_bins": self.calibration_bins,
            "confidence_intervals": self.enable_confidence_intervals,
            "confidence_level": self.confidence_level,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "uncertainty_estimation": self.enable_uncertainty_estimation,
                "uncertainty_method": self.uncertainty_method,
                "refusal_on_high_uncertainty": self.refusal_on_high_uncertainty,
                "uncertainty_threshold": self.uncertainty_threshold,
                "calibration_bins": self.calibration_bins,
                "enable_confidence_intervals": self.enable_confidence_intervals,
                "confidence_level": self.confidence_level,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_uncertainty_estimation": self.enable_uncertainty_estimation,
                "uncertainty_method": self.uncertainty_method,
                "refusal_on_high_uncertainty": self.refusal_on_high_uncertainty,
                "uncertainty_threshold": self.uncertainty_threshold,
                "calibration_bins": self.calibration_bins,
                "enable_confidence_intervals": self.enable_confidence_intervals,
                "confidence_level": self.confidence_level,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen11UncertaintyQuantificationStrategy":
        return cls(
            enable_uncertainty_estimation=data.get("enable_uncertainty_estimation", True),
            uncertainty_method=data.get("uncertainty_method", "entropy"),
            refusal_on_high_uncertainty=data.get("refusal_on_high_uncertainty", False),
            uncertainty_threshold=data.get("uncertainty_threshold", 0.7),
            calibration_bins=data.get("calibration_bins", 10),
            enable_confidence_intervals=data.get("enable_confidence_intervals", False),
            confidence_level=data.get("confidence_level", 0.95),
        )

    def clone(self) -> "Gen11UncertaintyQuantificationStrategy":
        return Gen11UncertaintyQuantificationStrategy(
            enable_uncertainty_estimation=self.enable_uncertainty_estimation,
            uncertainty_method=self.uncertainty_method,
            refusal_on_high_uncertainty=self.refusal_on_high_uncertainty,
            uncertainty_threshold=self.uncertainty_threshold,
            calibration_bins=self.calibration_bins,
            enable_confidence_intervals=self.enable_confidence_intervals,
            confidence_level=self.confidence_level,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen11UncertaintyQuantificationStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_uncertainty_estimation == other.enable_uncertainty_estimation
            and self.uncertainty_method == other.uncertainty_method
            and self.refusal_on_high_uncertainty == other.refusal_on_high_uncertainty
            and self.uncertainty_threshold == other.uncertainty_threshold
            and self.calibration_bins == other.calibration_bins
            and self.enable_confidence_intervals == other.enable_confidence_intervals
            and self.confidence_level == other.confidence_level
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_uncertainty_estimation,
                self.uncertainty_method,
                self.refusal_on_high_uncertainty,
                self.uncertainty_threshold,
                self.calibration_bins,
                self.enable_confidence_intervals,
                self.confidence_level,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen11UncertaintyQuantificationStrategy(method={self.uncertainty_method}, "
            f"threshold={self.uncertainty_threshold}, bins={self.calibration_bins})"
        )


class Gen12HierarchicalPlanningStrategy(ThinkingStrategy):
    """Strategy for Gen 12: hierarchical planning."""

    name: str = "gen12_hierarchical_planning"
    description: str = "Gen 12 hierarchical planning strategy"

    def __init__(
        self,
        enable_hierarchical_planning: bool = True,
        max_plan_depth: int = 5,
        max_plan_branches: int = 3,
        enable_backtracking: bool = False,
        plan_timeout_seconds: float = 30.0,
        enable_plan_reuse: bool = False,
        plan_cache_ttl: int = 3600,
    ) -> None:
        super().__init__()
        if max_plan_depth < 1:
            raise ThinkingConfigError(
                f"max_plan_depth must be >= 1, got {max_plan_depth}",
                field="max_plan_depth",
                value=max_plan_depth,
            )
        if max_plan_branches < 1:
            raise ThinkingConfigError(
                f"max_plan_branches must be >= 1, got {max_plan_branches}",
                field="max_plan_branches",
                value=max_plan_branches,
            )
        if plan_timeout_seconds < 1.0:
            raise ThinkingConfigError(
                f"plan_timeout_seconds must be >= 1.0, got {plan_timeout_seconds}",
                field="plan_timeout_seconds",
                value=plan_timeout_seconds,
            )
        if plan_cache_ttl < 1:
            raise ThinkingConfigError(
                f"plan_cache_ttl must be >= 1, got {plan_cache_ttl}",
                field="plan_cache_ttl",
                value=plan_cache_ttl,
            )
        self.enable_hierarchical_planning = enable_hierarchical_planning
        self.max_plan_depth = max_plan_depth
        self.max_plan_branches = max_plan_branches
        self.enable_backtracking = enable_backtracking
        self.plan_timeout_seconds = plan_timeout_seconds
        self.enable_plan_reuse = enable_plan_reuse
        self.plan_cache_ttl = plan_cache_ttl
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "hierarchical_planning": self.enable_hierarchical_planning,
                "max_depth": self.max_plan_depth,
                "max_branches": self.max_plan_branches,
            }
        )
        return {
            "gen12_strategy_applied": True,
            "hierarchical_planning": self.enable_hierarchical_planning,
            "max_plan_depth": self.max_plan_depth,
            "max_plan_branches": self.max_plan_branches,
            "backtracking": self.enable_backtracking,
            "timeout_seconds": self.plan_timeout_seconds,
            "plan_reuse": self.enable_plan_reuse,
            "plan_cache_ttl": self.plan_cache_ttl,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "hierarchical_planning": self.enable_hierarchical_planning,
                "max_plan_depth": self.max_plan_depth,
                "max_plan_branches": self.max_plan_branches,
                "backtracking": self.enable_backtracking,
                "plan_timeout_seconds": self.plan_timeout_seconds,
                "enable_plan_reuse": self.enable_plan_reuse,
                "plan_cache_ttl": self.plan_cache_ttl,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_hierarchical_planning": self.enable_hierarchical_planning,
                "max_plan_depth": self.max_plan_depth,
                "max_plan_branches": self.max_plan_branches,
                "enable_backtracking": self.enable_backtracking,
                "plan_timeout_seconds": self.plan_timeout_seconds,
                "enable_plan_reuse": self.enable_plan_reuse,
                "plan_cache_ttl": self.plan_cache_ttl,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen12HierarchicalPlanningStrategy":
        return cls(
            enable_hierarchical_planning=data.get("enable_hierarchical_planning", True),
            max_plan_depth=data.get("max_plan_depth", 5),
            max_plan_branches=data.get("max_plan_branches", 3),
            enable_backtracking=data.get("enable_backtracking", False),
            plan_timeout_seconds=data.get("plan_timeout_seconds", 30.0),
            enable_plan_reuse=data.get("enable_plan_reuse", False),
            plan_cache_ttl=data.get("plan_cache_ttl", 3600),
        )

    def clone(self) -> "Gen12HierarchicalPlanningStrategy":
        return Gen12HierarchicalPlanningStrategy(
            enable_hierarchical_planning=self.enable_hierarchical_planning,
            max_plan_depth=self.max_plan_depth,
            max_plan_branches=self.max_plan_branches,
            enable_backtracking=self.enable_backtracking,
            plan_timeout_seconds=self.plan_timeout_seconds,
            enable_plan_reuse=self.enable_plan_reuse,
            plan_cache_ttl=self.plan_cache_ttl,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen12HierarchicalPlanningStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_hierarchical_planning == other.enable_hierarchical_planning
            and self.max_plan_depth == other.max_plan_depth
            and self.max_plan_branches == other.max_plan_branches
            and self.enable_backtracking == other.enable_backtracking
            and self.plan_timeout_seconds == other.plan_timeout_seconds
            and self.enable_plan_reuse == other.enable_plan_reuse
            and self.plan_cache_ttl == other.plan_cache_ttl
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_hierarchical_planning,
                self.max_plan_depth,
                self.max_plan_branches,
                self.enable_backtracking,
                self.plan_timeout_seconds,
                self.enable_plan_reuse,
                self.plan_cache_ttl,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen12HierarchicalPlanningStrategy(depth={self.max_plan_depth}, "
            f"branches={self.max_plan_branches}, backtrack={self.enable_backtracking})"
        )


class Gen13MultiAgentCoordinationStrategy(ThinkingStrategy):
    """Strategy for Gen 13: multi-agent coordination."""

    name: str = "gen13_multi_agent_coordination"
    description: str = "Gen 13 multi-agent coordination strategy"

    def __init__(
        self,
        n_agents: int = 3,
        coordination_method: str = "consensus",
        sync_interval: int = 3,
        enable_conflict_resolution: bool = True,
        max_conflict_rounds: int = 5,
        enable_leader_election: bool = False,
        leader_rotation_interval: int = 10,
    ) -> None:
        super().__init__()
        if n_agents < MIN_N_AGENTS or n_agents > MAX_N_AGENTS:
            raise ThinkingConfigError(
                f"n_agents must be in [{MIN_N_AGENTS}, {MAX_N_AGENTS}], got {n_agents}",
                field="n_agents",
                value=n_agents,
            )
        if coordination_method not in ("consensus", "voting", "moderator"):
            raise ThinkingConfigError(
                f"coordination_method must be 'consensus', 'voting', or 'moderator', "
                f"got {coordination_method!r}",
                field="coordination_method",
                value=coordination_method,
            )
        if sync_interval < 1:
            raise ThinkingConfigError(
                f"sync_interval must be >= 1, got {sync_interval}",
                field="sync_interval",
                value=sync_interval,
            )
        if max_conflict_rounds < 1:
            raise ThinkingConfigError(
                f"max_conflict_rounds must be >= 1, got {max_conflict_rounds}",
                field="max_conflict_rounds",
                value=max_conflict_rounds,
            )
        if leader_rotation_interval < 1:
            raise ThinkingConfigError(
                f"leader_rotation_interval must be >= 1, got {leader_rotation_interval}",
                field="leader_rotation_interval",
                value=leader_rotation_interval,
            )
        self.n_agents = n_agents
        self.coordination_method = coordination_method
        self.sync_interval = sync_interval
        self.enable_conflict_resolution = enable_conflict_resolution
        self.max_conflict_rounds = max_conflict_rounds
        self.enable_leader_election = enable_leader_election
        self.leader_rotation_interval = leader_rotation_interval
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        config.n_agents = self.n_agents
        self._applied_configs.append(
            {
                "coordination_method": self.coordination_method,
                "sync_interval": self.sync_interval,
            }
        )
        return {
            "gen13_strategy_applied": True,
            "n_agents": self.n_agents,
            "coordination_method": self.coordination_method,
            "sync_interval": self.sync_interval,
            "conflict_resolution": self.enable_conflict_resolution,
            "max_conflict_rounds": self.max_conflict_rounds,
            "leader_election": self.enable_leader_election,
            "leader_rotation_interval": self.leader_rotation_interval,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "n_agents": self.n_agents,
                "coordination_method": self.coordination_method,
                "sync_interval": self.sync_interval,
                "conflict_resolution": self.enable_conflict_resolution,
                "max_conflict_rounds": self.max_conflict_rounds,
                "leader_election": self.enable_leader_election,
                "leader_rotation_interval": self.leader_rotation_interval,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "n_agents": self.n_agents,
                "coordination_method": self.coordination_method,
                "sync_interval": self.sync_interval,
                "enable_conflict_resolution": self.enable_conflict_resolution,
                "max_conflict_rounds": self.max_conflict_rounds,
                "enable_leader_election": self.enable_leader_election,
                "leader_rotation_interval": self.leader_rotation_interval,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen13MultiAgentCoordinationStrategy":
        return cls(
            n_agents=data.get("n_agents", DEFAULT_N_AGENTS),
            coordination_method=data.get("coordination_method", "consensus"),
            sync_interval=data.get("sync_interval", 3),
            enable_conflict_resolution=data.get("enable_conflict_resolution", True),
            max_conflict_rounds=data.get("max_conflict_rounds", 5),
            enable_leader_election=data.get("enable_leader_election", False),
            leader_rotation_interval=data.get("leader_rotation_interval", 10),
        )

    def clone(self) -> "Gen13MultiAgentCoordinationStrategy":
        return Gen13MultiAgentCoordinationStrategy(
            n_agents=self.n_agents,
            coordination_method=self.coordination_method,
            sync_interval=self.sync_interval,
            enable_conflict_resolution=self.enable_conflict_resolution,
            max_conflict_rounds=self.max_conflict_rounds,
            enable_leader_election=self.enable_leader_election,
            leader_rotation_interval=self.leader_rotation_interval,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen13MultiAgentCoordinationStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.n_agents == other.n_agents
            and self.coordination_method == other.coordination_method
            and self.sync_interval == other.sync_interval
            and self.enable_conflict_resolution == other.enable_conflict_resolution
            and self.max_conflict_rounds == other.max_conflict_rounds
            and self.enable_leader_election == other.enable_leader_election
            and self.leader_rotation_interval == other.leader_rotation_interval
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.n_agents,
                self.coordination_method,
                self.sync_interval,
                self.enable_conflict_resolution,
                self.max_conflict_rounds,
                self.enable_leader_election,
                self.leader_rotation_interval,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen13MultiAgentCoordinationStrategy(agents={self.n_agents}, "
            f"method={self.coordination_method}, sync={self.sync_interval})"
        )


class Gen14MetaLearningStrategy(ThinkingStrategy):
    """Strategy for Gen 14: meta-learning."""

    name: str = "gen14_meta_learning"
    description: str = "Gen 14 meta-learning strategy"

    def __init__(
        self,
        enable_meta_learning: bool = False,
        learning_rate: float = 0.01,
        memory_size: int = 100,
        enable_transfer_learning: bool = False,
        adaptation_window: int = 10,
        enable_experience_replay: bool = False,
        replay_batch_size: int = 32,
    ) -> None:
        super().__init__()
        if not 0.0 < learning_rate <= 1.0:
            raise ThinkingConfigError(
                f"learning_rate must be in (0, 1], got {learning_rate}",
                field="learning_rate",
                value=learning_rate,
            )
        if memory_size < 1:
            raise ThinkingConfigError(
                f"memory_size must be >= 1, got {memory_size}",
                field="memory_size",
                value=memory_size,
            )
        if adaptation_window < 1:
            raise ThinkingConfigError(
                f"adaptation_window must be >= 1, got {adaptation_window}",
                field="adaptation_window",
                value=adaptation_window,
            )
        if replay_batch_size < 1:
            raise ThinkingConfigError(
                f"replay_batch_size must be >= 1, got {replay_batch_size}",
                field="replay_batch_size",
                value=replay_batch_size,
            )
        self.enable_meta_learning = enable_meta_learning
        self.learning_rate = learning_rate
        self.memory_size = memory_size
        self.enable_transfer_learning = enable_transfer_learning
        self.adaptation_window = adaptation_window
        self.enable_experience_replay = enable_experience_replay
        self.replay_batch_size = replay_batch_size
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "meta_learning": self.enable_meta_learning,
                "learning_rate": self.learning_rate,
                "memory_size": self.memory_size,
            }
        )
        return {
            "gen14_strategy_applied": True,
            "meta_learning": self.enable_meta_learning,
            "learning_rate": self.learning_rate,
            "memory_size": self.memory_size,
            "transfer_learning": self.enable_transfer_learning,
            "adaptation_window": self.adaptation_window,
            "experience_replay": self.enable_experience_replay,
            "replay_batch_size": self.replay_batch_size,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "meta_learning": self.enable_meta_learning,
                "learning_rate": self.learning_rate,
                "memory_size": self.memory_size,
                "transfer_learning": self.enable_transfer_learning,
                "adaptation_window": self.adaptation_window,
                "enable_experience_replay": self.enable_experience_replay,
                "replay_batch_size": self.replay_batch_size,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_meta_learning": self.enable_meta_learning,
                "learning_rate": self.learning_rate,
                "memory_size": self.memory_size,
                "enable_transfer_learning": self.enable_transfer_learning,
                "adaptation_window": self.adaptation_window,
                "enable_experience_replay": self.enable_experience_replay,
                "replay_batch_size": self.replay_batch_size,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen14MetaLearningStrategy":
        return cls(
            enable_meta_learning=data.get("enable_meta_learning", False),
            learning_rate=data.get("learning_rate", 0.01),
            memory_size=data.get("memory_size", 100),
            enable_transfer_learning=data.get("enable_transfer_learning", False),
            adaptation_window=data.get("adaptation_window", 10),
            enable_experience_replay=data.get("enable_experience_replay", False),
            replay_batch_size=data.get("replay_batch_size", 32),
        )

    def clone(self) -> "Gen14MetaLearningStrategy":
        return Gen14MetaLearningStrategy(
            enable_meta_learning=self.enable_meta_learning,
            learning_rate=self.learning_rate,
            memory_size=self.memory_size,
            enable_transfer_learning=self.enable_transfer_learning,
            adaptation_window=self.adaptation_window,
            enable_experience_replay=self.enable_experience_replay,
            replay_batch_size=self.replay_batch_size,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen14MetaLearningStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_meta_learning == other.enable_meta_learning
            and self.learning_rate == other.learning_rate
            and self.memory_size == other.memory_size
            and self.enable_transfer_learning == other.enable_transfer_learning
            and self.adaptation_window == other.adaptation_window
            and self.enable_experience_replay == other.enable_experience_replay
            and self.replay_batch_size == other.replay_batch_size
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_meta_learning,
                self.learning_rate,
                self.memory_size,
                self.enable_transfer_learning,
                self.adaptation_window,
                self.enable_experience_replay,
                self.replay_batch_size,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen14MetaLearningStrategy(enabled={self.enable_meta_learning}, "
            f"lr={self.learning_rate}, memory={self.memory_size})"
        )


class Gen15KnowledgeDistillationStrategy(ThinkingStrategy):
    """Strategy for Gen 15: knowledge distillation."""

    name: str = "gen15_knowledge_distillation"
    description: str = "Gen 15 knowledge distillation strategy"

    def __init__(
        self,
        enable_distillation: bool = False,
        teacher_model: Optional[str] = None,
        temperature: float = 3.0,
        alpha: float = 0.5,
        enable_soft_targets: bool = True,
        distillation_steps: int = 1000,
        enable_feature_distillation: bool = False,
    ) -> None:
        super().__init__()
        if temperature < 0.0:
            raise ThinkingConfigError(
                f"temperature must be >= 0, got {temperature}",
                field="temperature",
                value=temperature,
            )
        if not 0.0 <= alpha <= 1.0:
            raise ThinkingConfigError(
                f"alpha must be in [0, 1], got {alpha}",
                field="alpha",
                value=alpha,
            )
        if distillation_steps < 1:
            raise ThinkingConfigError(
                f"distillation_steps must be >= 1, got {distillation_steps}",
                field="distillation_steps",
                value=distillation_steps,
            )
        self.enable_distillation = enable_distillation
        self.teacher_model = teacher_model
        self.temperature = temperature
        self.alpha = alpha
        self.enable_soft_targets = enable_soft_targets
        self.distillation_steps = distillation_steps
        self.enable_feature_distillation = enable_feature_distillation
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "distillation": self.enable_distillation,
                "teacher": self.teacher_model,
                "temperature": self.temperature,
            }
        )
        return {
            "gen15_strategy_applied": True,
            "distillation": self.enable_distillation,
            "teacher_model": self.teacher_model,
            "temperature": self.temperature,
            "alpha": self.alpha,
            "soft_targets": self.enable_soft_targets,
            "distillation_steps": self.distillation_steps,
            "feature_distillation": self.enable_feature_distillation,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "distillation": self.enable_distillation,
                "teacher_model": self.teacher_model,
                "temperature": self.temperature,
                "alpha": self.alpha,
                "soft_targets": self.enable_soft_targets,
                "distillation_steps": self.distillation_steps,
                "feature_distillation": self.enable_feature_distillation,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_distillation": self.enable_distillation,
                "teacher_model": self.teacher_model,
                "temperature": self.temperature,
                "alpha": self.alpha,
                "enable_soft_targets": self.enable_soft_targets,
                "distillation_steps": self.distillation_steps,
                "enable_feature_distillation": self.enable_feature_distillation,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen15KnowledgeDistillationStrategy":
        return cls(
            enable_distillation=data.get("enable_distillation", False),
            teacher_model=data.get("teacher_model"),
            temperature=data.get("temperature", 3.0),
            alpha=data.get("alpha", 0.5),
            enable_soft_targets=data.get("enable_soft_targets", True),
            distillation_steps=data.get("distillation_steps", 1000),
            enable_feature_distillation=data.get("enable_feature_distillation", False),
        )

    def clone(self) -> "Gen15KnowledgeDistillationStrategy":
        return Gen15KnowledgeDistillationStrategy(
            enable_distillation=self.enable_distillation,
            teacher_model=self.teacher_model,
            temperature=self.temperature,
            alpha=self.alpha,
            enable_soft_targets=self.enable_soft_targets,
            distillation_steps=self.distillation_steps,
            enable_feature_distillation=self.enable_feature_distillation,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen15KnowledgeDistillationStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_distillation == other.enable_distillation
            and self.teacher_model == other.teacher_model
            and self.temperature == other.temperature
            and self.alpha == other.alpha
            and self.enable_soft_targets == other.enable_soft_targets
            and self.distillation_steps == other.distillation_steps
            and self.enable_feature_distillation == other.enable_feature_distillation
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_distillation,
                self.teacher_model,
                self.temperature,
                self.alpha,
                self.enable_soft_targets,
                self.distillation_steps,
                self.enable_feature_distillation,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen15KnowledgeDistillationStrategy(enabled={self.enable_distillation}, "
            f"teacher={self.teacher_model}, temp={self.temperature}, alpha={self.alpha})"
        )


class Gen16NeuralArchitectureSearchStrategy(ThinkingStrategy):
    """Strategy for Gen 16: neural architecture search."""

    name: str = "gen16_neural_architecture_search"
    description: str = "Gen 16 NAS strategy"

    def __init__(
        self,
        enable_nas: bool = False,
        search_space: str = "darts",
        max_trials: int = 10,
        enable_early_stopping: bool = True,
        metric: str = "accuracy",
        enable_weight_sharing: bool = False,
        enable_progressive_shrinking: bool = False,
    ) -> None:
        super().__init__()
        if max_trials < 1:
            raise ThinkingConfigError(
                f"max_trials must be >= 1, got {max_trials}",
                field="max_trials",
                value=max_trials,
            )
        if metric not in ("accuracy", "loss", "f1", "perplexity"):
            raise ThinkingConfigError(
                f"metric must be 'accuracy', 'loss', 'f1', or 'perplexity', "
                f"got {metric!r}",
                field="metric",
                value=metric,
            )
        self.enable_nas = enable_nas
        self.search_space = search_space
        self.max_trials = max_trials
        self.enable_early_stopping = enable_early_stopping
        self.metric = metric
        self.enable_weight_sharing = enable_weight_sharing
        self.enable_progressive_shrinking = enable_progressive_shrinking
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "nas": self.enable_nas,
                "search_space": self.search_space,
                "max_trials": self.max_trials,
            }
        )
        return {
            "gen16_strategy_applied": True,
            "nas": self.enable_nas,
            "search_space": self.search_space,
            "max_trials": self.max_trials,
            "early_stopping": self.enable_early_stopping,
            "metric": self.metric,
            "weight_sharing": self.enable_weight_sharing,
            "progressive_shrinking": self.enable_progressive_shrinking,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "nas": self.enable_nas,
                "search_space": self.search_space,
                "max_trials": self.max_trials,
                "early_stopping": self.enable_early_stopping,
                "metric": self.metric,
                "enable_weight_sharing": self.enable_weight_sharing,
                "enable_progressive_shrinking": self.enable_progressive_shrinking,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_nas": self.enable_nas,
                "search_space": self.search_space,
                "max_trials": self.max_trials,
                "enable_early_stopping": self.enable_early_stopping,
                "metric": self.metric,
                "enable_weight_sharing": self.enable_weight_sharing,
                "enable_progressive_shrinking": self.enable_progressive_shrinking,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen16NeuralArchitectureSearchStrategy":
        return cls(
            enable_nas=data.get("enable_nas", False),
            search_space=data.get("search_space", "darts"),
            max_trials=data.get("max_trials", 10),
            enable_early_stopping=data.get("enable_early_stopping", True),
            metric=data.get("metric", "accuracy"),
            enable_weight_sharing=data.get("enable_weight_sharing", False),
            enable_progressive_shrinking=data.get("enable_progressive_shrinking", False),
        )

    def clone(self) -> "Gen16NeuralArchitectureSearchStrategy":
        return Gen16NeuralArchitectureSearchStrategy(
            enable_nas=self.enable_nas,
            search_space=self.search_space,
            max_trials=self.max_trials,
            enable_early_stopping=self.enable_early_stopping,
            metric=self.metric,
            enable_weight_sharing=self.enable_weight_sharing,
            enable_progressive_shrinking=self.enable_progressive_shrinking,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen16NeuralArchitectureSearchStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_nas == other.enable_nas
            and self.search_space == other.search_space
            and self.max_trials == other.max_trials
            and self.enable_early_stopping == other.enable_early_stopping
            and self.metric == other.metric
            and self.enable_weight_sharing == other.enable_weight_sharing
            and self.enable_progressive_shrinking == other.enable_progressive_shrinking
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_nas,
                self.search_space,
                self.max_trials,
                self.enable_early_stopping,
                self.metric,
                self.enable_weight_sharing,
                self.enable_progressive_shrinking,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen16NeuralArchitectureSearchStrategy(enabled={self.enable_nas}, "
            f"space={self.search_space}, trials={self.max_trials}, metric={self.metric})"
        )


class Gen17ModelCompressionStrategy(ThinkingStrategy):
    """Strategy for Gen 17: model compression."""

    name: str = "gen17_model_compression"
    description: str = "Gen 17 model compression strategy"

    def __init__(
        self,
        enable_compression: bool = False,
        compression_method: str = "pruning",
        target_sparsity: float = 0.3,
        quantization_bits: int = 8,
        enable_gradual: bool = False,
        enable_knowledge_distillation: bool = False,
        distillation_temperature: float = 3.0,
    ) -> None:
        super().__init__()
        if compression_method not in ("pruning", "quantization", "distillation"):
            raise ThinkingConfigError(
                f"compression_method must be 'pruning', 'quantization', or 'distillation', "
                f"got {compression_method!r}",
                field="compression_method",
                value=compression_method,
            )
        if not 0.0 <= target_sparsity <= 1.0:
            raise ThinkingConfigError(
                f"target_sparsity must be in [0, 1], got {target_sparsity}",
                field="target_sparsity",
                value=target_sparsity,
            )
        if quantization_bits < 2 or quantization_bits > 16:
            raise ThinkingConfigError(
                f"quantization_bits must be in [2, 16], got {quantization_bits}",
                field="quantization_bits",
                value=quantization_bits,
            )
        if distillation_temperature < 0.0:
            raise ThinkingConfigError(
                f"distillation_temperature must be >= 0, got {distillation_temperature}",
                field="distillation_temperature",
                value=distillation_temperature,
            )
        self.enable_compression = enable_compression
        self.compression_method = compression_method
        self.target_sparsity = target_sparsity
        self.quantization_bits = quantization_bits
        self.enable_gradual = enable_gradual
        self.enable_knowledge_distillation = enable_knowledge_distillation
        self.distillation_temperature = distillation_temperature
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "compression": self.enable_compression,
                "method": self.compression_method,
                "sparsity": self.target_sparsity,
            }
        )
        return {
            "gen17_strategy_applied": True,
            "compression": self.enable_compression,
            "method": self.compression_method,
            "target_sparsity": self.target_sparsity,
            "quantization_bits": self.quantization_bits,
            "gradual": self.enable_gradual,
            "knowledge_distillation": self.enable_knowledge_distillation,
            "distillation_temperature": self.distillation_temperature,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "compression": self.enable_compression,
                "compression_method": self.compression_method,
                "target_sparsity": self.target_sparsity,
                "quantization_bits": self.quantization_bits,
                "gradual": self.enable_gradual,
                "knowledge_distillation": self.enable_knowledge_distillation,
                "distillation_temperature": self.distillation_temperature,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_compression": self.enable_compression,
                "compression_method": self.compression_method,
                "target_sparsity": self.target_sparsity,
                "quantization_bits": self.quantization_bits,
                "enable_gradual": self.enable_gradual,
                "enable_knowledge_distillation": self.enable_knowledge_distillation,
                "distillation_temperature": self.distillation_temperature,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen17ModelCompressionStrategy":
        return cls(
            enable_compression=data.get("enable_compression", False),
            compression_method=data.get("compression_method", "pruning"),
            target_sparsity=data.get("target_sparsity", 0.3),
            quantization_bits=data.get("quantization_bits", 8),
            enable_gradual=data.get("enable_gradual", False),
            enable_knowledge_distillation=data.get("enable_knowledge_distillation", False),
            distillation_temperature=data.get("distillation_temperature", 3.0),
        )

    def clone(self) -> "Gen17ModelCompressionStrategy":
        return Gen17ModelCompressionStrategy(
            enable_compression=self.enable_compression,
            compression_method=self.compression_method,
            target_sparsity=self.target_sparsity,
            quantization_bits=self.quantization_bits,
            enable_gradual=self.enable_gradual,
            enable_knowledge_distillation=self.enable_knowledge_distillation,
            distillation_temperature=self.distillation_temperature,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen17ModelCompressionStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_compression == other.enable_compression
            and self.compression_method == other.compression_method
            and self.target_sparsity == other.target_sparsity
            and self.quantization_bits == other.quantization_bits
            and self.enable_gradual == other.enable_gradual
            and self.enable_knowledge_distillation == other.enable_knowledge_distillation
            and self.distillation_temperature == other.distillation_temperature
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_compression,
                self.compression_method,
                self.target_sparsity,
                self.quantization_bits,
                self.enable_gradual,
                self.enable_knowledge_distillation,
                self.distillation_temperature,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen17ModelCompressionStrategy(enabled={self.enable_compression}, "
            f"method={self.compression_method}, sparsity={self.target_sparsity})"
        )


class Gen18MetaReasoningStrategy(ThinkingStrategy):
    """Strategy for Gen 18: meta reasoning."""

    name: str = "gen18_meta_reasoning"
    description: str = "Gen 18 meta reasoning strategy"

    def __init__(
        self,
        enable_meta_reasoning: bool = False,
        reasoning_depth: int = 2,
        enable_self_critique: bool = False,
        critique_threshold: float = 0.5,
        max_critique_rounds: int = 3,
        enable_recursive_reasoning: bool = False,
        max_recursion_depth: int = 3,
    ) -> None:
        super().__init__()
        if reasoning_depth < 1 or reasoning_depth > 5:
            raise ThinkingConfigError(
                f"reasoning_depth must be in [1, 5], got {reasoning_depth}",
                field="reasoning_depth",
                value=reasoning_depth,
            )
        if not 0.0 <= critique_threshold <= 1.0:
            raise ThinkingConfigError(
                f"critique_threshold must be in [0, 1], got {critique_threshold}",
                field="critique_threshold",
                value=critique_threshold,
            )
        if max_critique_rounds < 1:
            raise ThinkingConfigError(
                f"max_critique_rounds must be >= 1, got {max_critique_rounds}",
                field="max_critique_rounds",
                value=max_critique_rounds,
            )
        if max_recursion_depth < 1:
            raise ThinkingConfigError(
                f"max_recursion_depth must be >= 1, got {max_recursion_depth}",
                field="max_recursion_depth",
                value=max_recursion_depth,
            )
        self.enable_meta_reasoning = enable_meta_reasoning
        self.reasoning_depth = reasoning_depth
        self.enable_self_critique = enable_self_critique
        self.critique_threshold = critique_threshold
        self.max_critique_rounds = max_critique_rounds
        self.enable_recursive_reasoning = enable_recursive_reasoning
        self.max_recursion_depth = max_recursion_depth
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "meta_reasoning": self.enable_meta_reasoning,
                "depth": self.reasoning_depth,
                "self_critique": self.enable_self_critique,
            }
        )
        return {
            "gen18_strategy_applied": True,
            "meta_reasoning": self.enable_meta_reasoning,
            "reasoning_depth": self.reasoning_depth,
            "self_critique": self.enable_self_critique,
            "critique_threshold": self.critique_threshold,
            "max_critique_rounds": self.max_critique_rounds,
            "recursive_reasoning": self.enable_recursive_reasoning,
            "max_recursion_depth": self.max_recursion_depth,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "meta_reasoning": self.enable_meta_reasoning,
                "reasoning_depth": self.reasoning_depth,
                "self_critique": self.enable_self_critique,
                "critique_threshold": self.critique_threshold,
                "max_critique_rounds": self.max_critique_rounds,
                "enable_recursive_reasoning": self.enable_recursive_reasoning,
                "max_recursion_depth": self.max_recursion_depth,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_meta_reasoning": self.enable_meta_reasoning,
                "reasoning_depth": self.reasoning_depth,
                "enable_self_critique": self.enable_self_critique,
                "critique_threshold": self.critique_threshold,
                "max_critique_rounds": self.max_critique_rounds,
                "enable_recursive_reasoning": self.enable_recursive_reasoning,
                "max_recursion_depth": self.max_recursion_depth,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen18MetaReasoningStrategy":
        return cls(
            enable_meta_reasoning=data.get("enable_meta_reasoning", False),
            reasoning_depth=data.get("reasoning_depth", 2),
            enable_self_critique=data.get("enable_self_critique", False),
            critique_threshold=data.get("critique_threshold", 0.5),
            max_critique_rounds=data.get("max_critique_rounds", 3),
            enable_recursive_reasoning=data.get("enable_recursive_reasoning", False),
            max_recursion_depth=data.get("max_recursion_depth", 3),
        )

    def clone(self) -> "Gen18MetaReasoningStrategy":
        return Gen18MetaReasoningStrategy(
            enable_meta_reasoning=self.enable_meta_reasoning,
            reasoning_depth=self.reasoning_depth,
            enable_self_critique=self.enable_self_critique,
            critique_threshold=self.critique_threshold,
            max_critique_rounds=self.max_critique_rounds,
            enable_recursive_reasoning=self.enable_recursive_reasoning,
            max_recursion_depth=self.max_recursion_depth,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen18MetaReasoningStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_meta_reasoning == other.enable_meta_reasoning
            and self.reasoning_depth == other.reasoning_depth
            and self.enable_self_critique == other.enable_self_critique
            and self.critique_threshold == other.critique_threshold
            and self.max_critique_rounds == other.max_critique_rounds
            and self.enable_recursive_reasoning == other.enable_recursive_reasoning
            and self.max_recursion_depth == other.max_recursion_depth
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_meta_reasoning,
                self.reasoning_depth,
                self.enable_self_critique,
                self.critique_threshold,
                self.max_critique_rounds,
                self.enable_recursive_reasoning,
                self.max_recursion_depth,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen18MetaReasoningStrategy(enabled={self.enable_meta_reasoning}, "
            f"depth={self.reasoning_depth}, critique={self.enable_self_critique})"
        )


class Gen19SelfImprovementStrategy(ThinkingStrategy):
    """Strategy for Gen 19: self-improvement."""

    name: str = "gen19_self_improvement"
    description: str = "Gen 19 self-improvement strategy"

    def __init__(
        self,
        enable_self_improvement: bool = False,
        improvement_rate: float = 0.01,
        enable_feedback_loop: bool = False,
        feedback_window: int = 10,
        min_improvement: float = 0.0,
        enable_experience_replay: bool = False,
        replay_frequency: int = 5,
    ) -> None:
        super().__init__()
        if not 0.0 <= improvement_rate <= 1.0:
            raise ThinkingConfigError(
                f"improvement_rate must be in [0, 1], got {improvement_rate}",
                field="improvement_rate",
                value=improvement_rate,
            )
        if feedback_window < 1:
            raise ThinkingConfigError(
                f"feedback_window must be >= 1, got {feedback_window}",
                field="feedback_window",
                value=feedback_window,
            )
        if not 0.0 <= min_improvement <= 1.0:
            raise ThinkingConfigError(
                f"min_improvement must be in [0, 1], got {min_improvement}",
                field="min_improvement",
                value=min_improvement,
            )
        if replay_frequency < 1:
            raise ThinkingConfigError(
                f"replay_frequency must be >= 1, got {replay_frequency}",
                field="replay_frequency",
                value=replay_frequency,
            )
        self.enable_self_improvement = enable_self_improvement
        self.improvement_rate = improvement_rate
        self.enable_feedback_loop = enable_feedback_loop
        self.feedback_window = feedback_window
        self.min_improvement = min_improvement
        self.enable_experience_replay = enable_experience_replay
        self.replay_frequency = replay_frequency
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "self_improvement": self.enable_self_improvement,
                "rate": self.improvement_rate,
                "feedback": self.enable_feedback_loop,
            }
        )
        return {
            "gen19_strategy_applied": True,
            "self_improvement": self.enable_self_improvement,
            "improvement_rate": self.improvement_rate,
            "feedback_loop": self.enable_feedback_loop,
            "feedback_window": self.feedback_window,
            "min_improvement": self.min_improvement,
            "experience_replay": self.enable_experience_replay,
            "replay_frequency": self.replay_frequency,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "self_improvement": self.enable_self_improvement,
                "improvement_rate": self.improvement_rate,
                "feedback_loop": self.enable_feedback_loop,
                "feedback_window": self.feedback_window,
                "min_improvement": self.min_improvement,
                "enable_experience_replay": self.enable_experience_replay,
                "replay_frequency": self.replay_frequency,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_self_improvement": self.enable_self_improvement,
                "improvement_rate": self.improvement_rate,
                "enable_feedback_loop": self.enable_feedback_loop,
                "feedback_window": self.feedback_window,
                "min_improvement": self.min_improvement,
                "enable_experience_replay": self.enable_experience_replay,
                "replay_frequency": self.replay_frequency,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen19SelfImprovementStrategy":
        return cls(
            enable_self_improvement=data.get("enable_self_improvement", False),
            improvement_rate=data.get("improvement_rate", 0.01),
            enable_feedback_loop=data.get("enable_feedback_loop", False),
            feedback_window=data.get("feedback_window", 10),
            min_improvement=data.get("min_improvement", 0.0),
            enable_experience_replay=data.get("enable_experience_replay", False),
            replay_frequency=data.get("replay_frequency", 5),
        )

    def clone(self) -> "Gen19SelfImprovementStrategy":
        return Gen19SelfImprovementStrategy(
            enable_self_improvement=self.enable_self_improvement,
            improvement_rate=self.improvement_rate,
            enable_feedback_loop=self.enable_feedback_loop,
            feedback_window=self.feedback_window,
            min_improvement=self.min_improvement,
            enable_experience_replay=self.enable_experience_replay,
            replay_frequency=self.replay_frequency,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen19SelfImprovementStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_self_improvement == other.enable_self_improvement
            and self.improvement_rate == other.improvement_rate
            and self.enable_feedback_loop == other.enable_feedback_loop
            and self.feedback_window == other.feedback_window
            and self.min_improvement == other.min_improvement
            and self.enable_experience_replay == other.enable_experience_replay
            and self.replay_frequency == other.replay_frequency
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_self_improvement,
                self.improvement_rate,
                self.enable_feedback_loop,
                self.feedback_window,
                self.min_improvement,
                self.enable_experience_replay,
                self.replay_frequency,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen19SelfImprovementStrategy(enabled={self.enable_self_improvement}, "
            f"rate={self.improvement_rate}, feedback={self.enable_feedback_loop})"
        )


class Gen20EmergentAbilitiesStrategy(ThinkingStrategy):
    """Strategy for Gen 20: emergent abilities."""

    name: str = "gen20_emergent_abilities"
    description: str = "Gen 20 emergent abilities strategy"

    def __init__(
        self,
        enable_emergent: bool = False,
        emergence_threshold: float = 0.8,
        enable_cross_domain: bool = False,
        domain_threshold: float = 0.6,
        max_emergent_patterns: int = 100,
        enable_meta_emergence: bool = False,
        meta_emergence_threshold: float = 0.9,
    ) -> None:
        super().__init__()
        if not 0.0 <= emergence_threshold <= 1.0:
            raise ThinkingConfigError(
                f"emergence_threshold must be in [0, 1], got {emergence_threshold}",
                field="emergence_threshold",
                value=emergence_threshold,
            )
        if not 0.0 <= domain_threshold <= 1.0:
            raise ThinkingConfigError(
                f"domain_threshold must be in [0, 1], got {domain_threshold}",
                field="domain_threshold",
                value=domain_threshold,
            )
        if not 0.0 <= meta_emergence_threshold <= 1.0:
            raise ThinkingConfigError(
                f"meta_emergence_threshold must be in [0, 1], got {meta_emergence_threshold}",
                field="meta_emergence_threshold",
                value=meta_emergence_threshold,
            )
        if max_emergent_patterns < 1:
            raise ThinkingConfigError(
                f"max_emergent_patterns must be >= 1, got {max_emergent_patterns}",
                field="max_emergent_patterns",
                value=max_emergent_patterns,
            )
        self.enable_emergent = enable_emergent
        self.emergence_threshold = emergence_threshold
        self.enable_cross_domain = enable_cross_domain
        self.domain_threshold = domain_threshold
        self.max_emergent_patterns = max_emergent_patterns
        self.enable_meta_emergence = enable_meta_emergence
        self.meta_emergence_threshold = meta_emergence_threshold
        self._applied_configs: list[dict[str, Any]] = []

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        self._applied_configs.append(
            {
                "emergent": self.enable_emergent,
                "threshold": self.emergence_threshold,
                "cross_domain": self.enable_cross_domain,
            }
        )
        return {
            "gen20_strategy_applied": True,
            "emergent": self.enable_emergent,
            "emergence_threshold": self.emergence_threshold,
            "cross_domain": self.enable_cross_domain,
            "domain_threshold": self.domain_threshold,
            "max_patterns": self.max_emergent_patterns,
            "meta_emergence": self.enable_meta_emergence,
            "meta_emergence_threshold": self.meta_emergence_threshold,
        }

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update(
            {
                "emergent": self.enable_emergent,
                "emergence_threshold": self.emergence_threshold,
                "cross_domain": self.enable_cross_domain,
                "domain_threshold": self.domain_threshold,
                "max_patterns": self.max_emergent_patterns,
                "enable_meta_emergence": self.enable_meta_emergence,
                "meta_emergence_threshold": self.meta_emergence_threshold,
                "applied_count": len(self._applied_configs),
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "enable_emergent": self.enable_emergent,
                "emergence_threshold": self.emergence_threshold,
                "enable_cross_domain": self.enable_cross_domain,
                "domain_threshold": self.domain_threshold,
                "max_emergent_patterns": self.max_emergent_patterns,
                "enable_meta_emergence": self.enable_meta_emergence,
                "meta_emergence_threshold": self.meta_emergence_threshold,
                "applied_configs": list(self._applied_configs),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gen20EmergentAbilitiesStrategy":
        return cls(
            enable_emergent=data.get("enable_emergent", False),
            emergence_threshold=data.get("emergence_threshold", 0.8),
            enable_cross_domain=data.get("enable_cross_domain", False),
            domain_threshold=data.get("domain_threshold", 0.6),
            max_emergent_patterns=data.get("max_emergent_patterns", 100),
            enable_meta_emergence=data.get("enable_meta_emergence", False),
            meta_emergence_threshold=data.get("meta_emergence_threshold", 0.9),
        )

    def clone(self) -> "Gen20EmergentAbilitiesStrategy":
        return Gen20EmergentAbilitiesStrategy(
            enable_emergent=self.enable_emergent,
            emergence_threshold=self.emergence_threshold,
            enable_cross_domain=self.enable_cross_domain,
            domain_threshold=self.domain_threshold,
            max_emergent_patterns=self.max_emergent_patterns,
            enable_meta_emergence=self.enable_meta_emergence,
            meta_emergence_threshold=self.meta_emergence_threshold,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gen20EmergentAbilitiesStrategy):
            return NotImplemented
        return super().__eq__(other) and (
            self.enable_emergent == other.enable_emergent
            and self.emergence_threshold == other.emergence_threshold
            and self.enable_cross_domain == other.enable_cross_domain
            and self.domain_threshold == other.domain_threshold
            and self.max_emergent_patterns == other.max_emergent_patterns
            and self.enable_meta_emergence == other.enable_meta_emergence
            and self.meta_emergence_threshold == other.meta_emergence_threshold
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                self.name,
                self.enable_emergent,
                self.emergence_threshold,
                self.enable_cross_domain,
                self.domain_threshold,
                self.max_emergent_patterns,
                self.enable_meta_emergence,
                self.meta_emergence_threshold,
            )
        )

    def __str__(self) -> str:
        return (
            f"Gen20EmergentAbilitiesStrategy(enabled={self.enable_emergent}, "
            f"threshold={self.emergence_threshold}, cross_domain={self.enable_cross_domain})"
        )


# ============================================================================
# Section 23 — Strategy registry + factory
# ============================================================================


_STRATEGY_REGISTRY: dict[str, type[ThinkingStrategy]] = {
    "base": ThinkingStrategy,
    "generation": GenerationStrategy,
    "budget": BudgetStrategy,
    "quality": QualityStrategy,
    "refusal": RefusalStrategy,
    "candidate": CandidateStrategy,
    "consistency": ConsistencyStrategy,
    "tool": ToolStrategy,
    "debate": DebateStrategy,
    "meta_cognition": MetaCognitionStrategy,
    "causal": CausalStrategy,
    "temporal": TemporalStrategy,
    "uncertainty": UncertaintyStrategy,
    "planning": PlanningStrategy,
    "coordination": CoordinationStrategy,
    "meta_learning": MetaLearningStrategy,
    "distillation": DistillationStrategy,
    "nas": NAStrategy,
    "compression": CompressionStrategy,
    "meta_reasoning": MetaReasoningStrategy,
    "self_improvement": SelfImprovementStrategy,
    "emergent": EmergentStrategy,
    "gen1_thinking_block": Gen1ThinkingBlockStrategy,
    "gen2_parallel_candidate": Gen2ParallelCandidateStrategy,
    "gen3_protocol_phase": Gen3ProtocolPhaseStrategy,
    "gen4_self_consistency": Gen4SelfConsistencyStrategy,
    "gen5_refusal": Gen5RefusalStrategy,
    "gen6_tool_use": Gen6ToolUseStrategy,
    "gen7_collaborative_debate": Gen7CollaborativeDebateStrategy,
    "gen8_meta_cognition": Gen8MetaCognitionStrategy,
    "gen9_causal_reasoning": Gen9CausalReasoningStrategy,
    "gen10_temporal_reasoning": Gen10TemporalReasoningStrategy,
    "gen11_uncertainty_quantification": Gen11UncertaintyQuantificationStrategy,
    "gen12_hierarchical_planning": Gen12HierarchicalPlanningStrategy,
    "gen13_multi_agent_coordination": Gen13MultiAgentCoordinationStrategy,
    "gen14_meta_learning": Gen14MetaLearningStrategy,
    "gen15_knowledge_distillation": Gen15KnowledgeDistillationStrategy,
    "gen16_neural_architecture_search": Gen16NeuralArchitectureSearchStrategy,
    "gen17_model_compression": Gen17ModelCompressionStrategy,
    "gen18_meta_reasoning": Gen18MetaReasoningStrategy,
    "gen19_self_improvement": Gen19SelfImprovementStrategy,
    "gen20_emergent_abilities": Gen20EmergentAbilitiesStrategy,
}


def register_strategy(name: str, strategy_cls: type[ThinkingStrategy]) -> None:
    """Register a strategy class under ``name``."""
    _STRATEGY_REGISTRY[name] = strategy_cls


def get_strategy(name: str) -> Optional[type[ThinkingStrategy]]:
    """Return the registered strategy class for ``name``."""
    return _STRATEGY_REGISTRY.get(name)


def list_strategies() -> list[str]:
    """Return sorted list of registered strategy names."""
    return sorted(_STRATEGY_REGISTRY.keys())


def create_strategy(name: str, **kwargs: Any) -> ThinkingStrategy:
    """Create a strategy instance by name with optional kwargs."""
    cls = get_strategy(name)
    if cls is None:
        raise ThinkingConfigError(
            f"unknown strategy: {name}",
            field="strategy",
            value=name,
        )
    return cls(**kwargs)
