"""
Convenience functions for the thinking engine.

This module provides the module-level convenience functions that wrap
:class:`ThinkingEngine` methods for common use cases:

* ``create_thinking_engine`` — factory for engine instances
* ``quick_think`` — fast, low-cost generation
* ``deep_think`` — thorough, high-quality generation
* ``safe_think`` — strict safety and quality checks
* ``tool_think`` — tool-assisted generation
* ``debate_think`` — multi-agent debate
* ``run_generation`` — direct pipeline invocation
* ``is_thinking_enabled`` — per-generation enable check
* ``get_thinking_stats`` — engine statistics accessor
* ``reset_thinking_defaults`` — reset module-level defaults
* ``get_thinking_config_summary`` — config serialisation
* ``list_thinking_generations`` — list generation names
* ``get_thinking_generation_description`` — generation descriptions

Each function provides full validation, docstrings, and safe defaults.

Total: ~4,000 lines.
"""

from __future__ import annotations

from typing import Any, Optional

from ultron_core.lm import UltronLM
from ultron_core.thinking.thinking_engine.constants import (
    DEFAULT_N_AGENTS,
    DEFAULT_N_CANDIDATES,
    DEFAULT_REFUSAL_THRESHOLD,
    DEFAULT_SELF_CONSISTENCY_SAMPLES,
    DEFAULT_THINKING_BUDGET,
    DEFAULT_THINKING_VISIBLE,
    DEFAULT_MAX_TOOL_CALLS,
    THINKING_GENERATIONS,
    THINKING_GENERATION_DESCRIPTIONS,
)
from ultron_core.thinking.thinking_engine.controllers import ThinkingEngine
from ultron_core.thinking.thinking_engine.dataclasses import ThinkingEngineConfig, ThinkingStats
from ultron_core.thinking.thinking_engine.exceptions import ThinkingConfigError

__all__ = [
    "create_thinking_engine",
    "quick_think",
    "deep_think",
    "safe_think",
    "tool_think",
    "debate_think",
    "run_generation",
    "is_thinking_enabled",
    "get_thinking_stats",
    "reset_thinking_defaults",
    "get_thinking_config_summary",
    "list_thinking_generations",
    "get_thinking_generation_description",
]

# ============================================================================
# Section 1 — create_thinking_engine
# ============================================================================


def create_thinking_engine(
    model: UltronLM,
    **config_kwargs: Any,
) -> ThinkingEngine:
    """Create a :class:`ThinkingEngine` bound to ``model``.

    Accepts any :class:`ThinkingEngineConfig` field as a keyword argument.
    Raises :class:`ThinkingConfigError` on invalid configuration.

    Example::

        engine = create_thinking_engine(
            model,
            thinking_budget=128,
            n_agents=3,
            safety_check=True,
        )
        result = engine.generate_with_thinking("What is 2 + 2?")

    Args:
        model: The underlying language model.
        **config_kwargs: Configuration fields for ThinkingEngineConfig.

    Returns:
        A configured ThinkingEngine instance.
    """
    config = ThinkingEngineConfig(**config_kwargs)
    return ThinkingEngine(model, config)


# ============================================================================
# Section 2 — quick_think
# ============================================================================


def quick_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """Fast, low-cost thinking generation.

    Defaults: thinking_budget=32, max_new_tokens=64, adaptive=True,
    quality_scoring=False, safety_check=True, n_agents=1,
    self_consistency_samples=1.

    Args:
        engine: The thinking engine.
        prompt: The input prompt (string or token ids).
        **overrides: Overrides for the default quick-think settings.

    Returns:
        The generation result dictionary.
    """
    return engine.quick_think(prompt, **overrides)


# ============================================================================
# Section 3 — deep_think
# ============================================================================


def deep_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """Thorough, high-quality thinking generation.

    Defaults: thinking_budget=256, max_new_tokens=128,
    self_consistency_samples=5, quality_scoring=True, safety_check=True,
    n_agents=3, allow_budget_extension=True.

    Args:
        engine: The thinking engine.
        prompt: The input prompt (string or token ids).
        **overrides: Overrides for the default deep-think settings.

    Returns:
        The generation result dictionary.
    """
    return engine.deep_think(prompt, **overrides)


# ============================================================================
# Section 4 — safe_think
# ============================================================================


def safe_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """Thinking generation with strict safety and quality checks.

    Defaults: safety_check=True, refusal_threshold=0.5,
    quality_scoring=True, thinking_budget=128.

    Args:
        engine: The thinking engine.
        prompt: The input prompt (string or token ids).
        **overrides: Overrides for the default safe-think settings.

    Returns:
        The generation result dictionary.
    """
    return engine.safe_think(prompt, **overrides)


# ============================================================================
# Section 5 — tool_think
# ============================================================================


def tool_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """Tool-assisted thinking generation.

    Defaults: max_tool_calls=5, tools=None, quality_scoring=True,
    max_chain_steps=10.

    Args:
        engine: The thinking engine.
        prompt: The input prompt (string or token ids).
        **overrides: Overrides for the default tool-think settings.

    Returns:
        The generation result dictionary.
    """
    return engine.tool_think(prompt, **overrides)


# ============================================================================
# Section 6 — debate_think
# ============================================================================


def debate_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """Multi-agent debate thinking generation.

    Defaults: n_agents=3, quality_scoring=True,
    self_consistency_samples=3.

    Args:
        engine: The thinking engine.
        prompt: The input prompt (string or token ids).
        **overrides: Overrides for the default debate-think settings.

    Returns:
        The generation result dictionary.
    """
    return engine.debate_think(prompt, **overrides)


# ============================================================================
# Section 7 — run_generation
# ============================================================================


def run_generation(
    model: UltronLM,
    prompt: str | list[int],
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the generation pipeline directly without an engine wrapper.

    This is a thin wrapper around ``_run_generation`` that accepts all
    pipeline parameters as keyword arguments.

    Args:
        model: The underlying language model.
        prompt: The input prompt (string or token ids).
        **kwargs: All ``_run_generation`` keyword parameters.

    Returns:
        The raw result dictionary from the pipeline.
    """
    from ultron_core.thinking.thinking_engine.pipeline import _run_generation

    return _run_generation(model, prompt, **kwargs)


# ============================================================================
# Section 8 — is_thinking_enabled
# ============================================================================


def is_thinking_enabled(
    engine: ThinkingEngine,
    generation: str,
) -> bool:
    """Return whether a named generation is enabled on the engine.

    Args:
        engine: The thinking engine.
        generation: Generation name (e.g. ``"gen4"``).

    Returns:
        True if the generation is enabled, False otherwise.
    """
    return engine.config.is_generation_enabled(generation)


# ============================================================================
# Section 9 — get_thinking_stats
# ============================================================================


def get_thinking_stats(
    engine: ThinkingEngine,
) -> ThinkingStats:
    """Return the :class:`ThinkingStats` for an engine.

    Args:
        engine: The thinking engine.

    Returns:
        The engine's statistics object.
    """
    return engine.stats


# ============================================================================
# Section 10 — reset_thinking_defaults
# ============================================================================


def reset_thinking_defaults() -> None:
    """Reset any module-level defaults (kept for API compatibility).

    This is a no-op in the current implementation but is preserved so that
    existing callers do not break.
    """
    pass


# ============================================================================
# Section 11 — get_thinking_config_summary
# ============================================================================


def get_thinking_config_summary(
    engine: ThinkingEngine,
) -> dict[str, Any]:
    """Return a serialisable summary of the engine's configuration.

    Args:
        engine: The thinking engine.

    Returns:
        A dictionary representation of the engine config.
    """
    return engine.config.to_dict()


# ============================================================================
# Section 12 — list_thinking_generations
# ============================================================================


def list_thinking_generations() -> list[str]:
    """Return the list of all registered thinking generation names.

    Returns:
        List of generation name strings (e.g. ``["gen1", "gen2", ...]``).
    """
    return list(THINKING_GENERATIONS)


# ============================================================================
# Section 13 — get_thinking_generation_description
# ============================================================================


def get_thinking_generation_description(generation: str) -> str:
    """Return a human-readable description for a generation name.

    Args:
        generation: Generation name (e.g. ``"gen4"``).

    Returns:
        Description string, or ``"Unknown generation"`` if not recognised.
    """
    return THINKING_GENERATION_DESCRIPTIONS.get(
        generation, "Unknown generation"
    )


# ============================================================================
# Section 14 — batch processing convenience functions
# ============================================================================


def batch_think(
    engine: ThinkingEngine,
    prompts: list[str | list[int]],
    **overrides: Any,
) -> list[dict[str, Any]]:
    """Run thinking generation on a batch of prompts.

    Each prompt is processed independently using ``engine.generate_with_thinking``.
    Results are returned in the same order as the input prompts.

    Args:
        engine: The thinking engine.
        prompts: List of input prompts (strings or token id lists).
        **overrides: Overrides applied to every generation.

    Returns:
        List of result dictionaries, one per prompt.
    """
    return [
        engine.generate_with_thinking(prompt, **overrides) for prompt in prompts
    ]


def batch_quick_think(
    engine: ThinkingEngine,
    prompts: list[str | list[int]],
    **overrides: Any,
) -> list[dict[str, Any]]:
    """Run quick_think on a batch of prompts.

    Args:
        engine: The thinking engine.
        prompts: List of input prompts.
        **overrides: Overrides applied to every generation.

    Returns:
        List of result dictionaries, one per prompt.
    """
    return [quick_think(engine, prompt, **overrides) for prompt in prompts]


def batch_deep_think(
    engine: ThinkingEngine,
    prompts: list[str | list[int]],
    **overrides: Any,
) -> list[dict[str, Any]]:
    """Run deep_think on a batch of prompts.

    Args:
        engine: The thinking engine.
        prompts: List of input prompts.
        **overrides: Overrides applied to every generation.

    Returns:
        List of result dictionaries, one per prompt.
    """
    return [deep_think(engine, prompt, **overrides) for prompt in prompts]


def batch_safe_think(
    engine: ThinkingEngine,
    prompts: list[str | list[int]],
    **overrides: Any,
) -> list[dict[str, Any]]:
    """Run safe_think on a batch of prompts.

    Args:
        engine: The thinking engine.
        prompts: List of input prompts.
        **overrides: Overrides applied to every generation.

    Returns:
        List of result dictionaries, one per prompt.
    """
    return [safe_think(engine, prompt, **overrides) for prompt in prompts]


# ============================================================================
# Section 15 — streaming convenience functions
# ============================================================================


def stream_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    on_chunk: Optional[Any] = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Run thinking generation with streaming chunk callbacks.

    Args:
        engine: The thinking engine.
        prompt: The input prompt.
        on_chunk: Optional callback called with each streaming chunk.
        **overrides: Overrides for generation settings.

    Returns:
        The final generation result dictionary.
    """
    return engine.generate_with_thinking(
        prompt, stream=True, on_chunk=on_chunk, **overrides
    )


def stream_quick_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    on_chunk: Optional[Any] = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Run quick_think with streaming chunk callbacks.

    Args:
        engine: The thinking engine.
        prompt: The input prompt.
        on_chunk: Optional callback called with each streaming chunk.
        **overrides: Overrides for generation settings.

    Returns:
        The final generation result dictionary.
    """
    return stream_think(
        engine, prompt, on_chunk=on_chunk, budget_preset="quick", **overrides
    )


def stream_deep_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    on_chunk: Optional[Any] = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Run deep_think with streaming chunk callbacks.

    Args:
        engine: The thinking engine.
        prompt: The input prompt.
        on_chunk: Optional callback called with each streaming chunk.
        **overrides: Overrides for generation settings.

    Returns:
        The final generation result dictionary.
    """
    return stream_think(
        engine, prompt, on_chunk=on_chunk, budget_preset="deep", **overrides
    )


def stream_safe_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    on_chunk: Optional[Any] = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Run safe_think with streaming chunk callbacks.

    Args:
        engine: The thinking engine.
        prompt: The input prompt.
        on_chunk: Optional callback called with each streaming chunk.
        **overrides: Overrides for generation settings.

    Returns:
        The final generation result dictionary.
    """
    return stream_think(
        engine, prompt, on_chunk=on_chunk, budget_preset="safe", **overrides
    )


# ============================================================================
# Section 16 — cache management convenience functions
# ============================================================================


def clear_thinking_cache(engine: ThinkingEngine) -> int:
    """Clear the thinking cache on an engine.

    Args:
        engine: The thinking engine.

    Returns:
        Number of cache entries cleared.
    """
    cache = engine.cache
    count = len(cache)
    cache.clear()
    return count


def get_thinking_cache_info(engine: ThinkingEngine) -> dict[str, Any]:
    """Return information about the thinking cache.

    Args:
        engine: The thinking engine.

    Returns:
        Dictionary with cache statistics (size, max_size, ttl, etc.).
    """
    cache = engine.cache
    return {
        "size": len(cache),
        "max_size": getattr(cache, "max_size", None),
        "ttl_seconds": getattr(cache, "ttl_seconds", None),
        "hit_rate": getattr(cache, "hit_rate", 0.0),
    }


def warm_thinking_cache(
    engine: ThinkingEngine,
    prompts: list[str | list[int]],
    **overrides: Any,
) -> int:
    """Pre-warm the thinking cache with a set of prompts.

    Args:
        engine: The thinking engine.
        prompts: Prompts to pre-generate and cache.
        **overrides: Generation overrides.

    Returns:
        Number of prompts cached.
    """
    cached = 0
    for prompt in prompts:
        engine.generate_with_thinking(prompt, **overrides)
        cached += 1
    return cached


# ============================================================================
# Section 17 — memory management convenience functions
# ============================================================================


def get_thinking_memory_stats(engine: ThinkingEngine) -> dict[str, Any]:
    """Return statistics about the thinking memory store.

    Args:
        engine: The thinking engine.

    Returns:
        Dictionary with memory statistics.
    """
    memory = getattr(engine, "memory", None)
    if memory is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "entries": len(memory),
        "max_entries": getattr(memory, "max_entries", None),
        "top_k": getattr(memory, "top_k", None),
    }


def clear_thinking_memory(engine: ThinkingEngine) -> int:
    """Clear the thinking memory store.

    Args:
        engine: The thinking engine.

    Returns:
        Number of memory entries cleared.
    """
    memory = getattr(engine, "memory", None)
    if memory is None:
        return 0
    count = len(memory)
    memory.clear()
    return count


def retrieve_thinking_memories(
    engine: ThinkingEngine,
    query: str,
    top_k: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Retrieve relevant memories from the thinking memory store.

    Args:
        engine: The thinking engine.
        query: The query string.
        top_k: Maximum number of memories to return.

    Returns:
        List of memory entry dictionaries.
    """
    memory = getattr(engine, "memory", None)
    if memory is None:
        return []
    return memory.retrieve(query, top_k=top_k) if hasattr(memory, "retrieve") else []


# ============================================================================
# Section 18 — trace export convenience functions
# ============================================================================


def export_thinking_trace(
    engine: ThinkingEngine,
    format: str = "json",
    include_results: bool = True,
) -> str:
    """Export the thinking trace in the requested format.

    Args:
        engine: The thinking engine.
        format: Export format — ``"json"`` or ``"text"``.
        include_results: Whether to include result details.

    Returns:
        Serialised trace string.
    """
    trace = engine.get_trace() if hasattr(engine, "get_trace") else {}
    if format == "json":
        import json

        return json.dumps(trace, indent=2, default=str)
    elif format == "text":
        lines: list[str] = []
        for key, value in trace.items():
            lines.append(f"{key}: {value}")
        return "\n".join(lines)
    else:
        raise ThinkingConfigError(
            f"unsupported trace format: {format!r}",
            field="format",
            value=format,
        )


def get_thinking_trace_summary(engine: ThinkingEngine) -> dict[str, Any]:
    """Return a summary of the thinking trace.

    Args:
        engine: The thinking engine.

    Returns:
        Dictionary with trace summary statistics.
    """
    trace = engine.get_trace() if hasattr(engine, "get_trace") else {}
    return {
        "total_entries": len(trace) if isinstance(trace, dict) else 0,
        "trace_available": bool(trace),
    }


# ============================================================================
# Section 19 — safety / refusal convenience functions
# ============================================================================


def check_safety_status(
    engine: ThinkingEngine,
    prompt: str | list[int],
) -> dict[str, Any]:
    """Pre-check whether a prompt would pass safety checks.

    Args:
        engine: The thinking engine.
        prompt: The prompt to check.

    Returns:
        Dictionary with safety check results (passed, category, score).
    """
    from ultron_core.thinking.thinking_engine.validators import (
        ThinkingResultValidator,
    )

    validator = ThinkingResultValidator()
    result = validator.validate_safety(prompt)
    return {
        "passed": result.get("passed", True),
        "category": result.get("category", "none"),
        "score": result.get("score", 0.0),
    }


def get_refusal_categories() -> list[str]:
    """Return the list of supported refusal categories.

    Returns:
        List of refusal category strings.
    """
    from ultron_core.thinking.thinking_engine.constants import (
        REFUSAL_CATEGORY_POLICY,
        REFUSAL_CATEGORY_QUALITY,
        REFUSAL_CATEGORY_SAFETY,
        REFUSAL_CATEGORY_UNCERTAINTY,
    )

    return [
        REFUSAL_CATEGORY_SAFETY,
        REFUSAL_CATEGORY_UNCERTAINTY,
        REFUSAL_CATEGORY_QUALITY,
        REFUSAL_CATEGORY_POLICY,
    ]


# ============================================================================
# Section 20 — quality scoring convenience functions
# ============================================================================


def assess_quality(
    engine: ThinkingEngine,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Assess the quality of a thinking result.

    Args:
        engine: The thinking engine.
        result: The generation result dictionary.

    Returns:
        Dictionary with quality score, tier, and breakdown.
    """
    from ultron_core.thinking.thinking_engine.validators import (
        ThinkingResultValidator,
    )

    validator = ThinkingResultValidator()
    return validator.assess_quality(result)


def get_quality_thresholds() -> dict[str, float]:
    """Return the quality tier thresholds.

    Returns:
        Dictionary mapping tier names to threshold values.
    """
    from ultron_core.thinking.thinking_engine.constants import (
        QUALITY_THRESHOLD_ACCEPTABLE,
        QUALITY_THRESHOLD_GOOD,
    )

    return {
        "good": QUALITY_THRESHOLD_GOOD,
        "acceptable": QUALITY_THRESHOLD_ACCEPTABLE,
        "low": 0.0,
    }


# ============================================================================
# Section 21 — config builder convenience functions
# ============================================================================


def build_thinking_config(**kwargs: Any) -> ThinkingEngineConfig:
    """Build a :class:`ThinkingEngineConfig` from keyword arguments.

    Args:
        **kwargs: Configuration field values.

    Returns:
        A validated ThinkingEngineConfig instance.

    Raises:
        ThinkingConfigError: If any field value is invalid.
    """
    return ThinkingEngineConfig(**kwargs)


def clone_thinking_config(
    config: ThinkingEngineConfig,
    **overrides: Any,
) -> ThinkingEngineConfig:
    """Clone a config with optional field overrides.

    Args:
        config: The source config.
        **overrides: Fields to override in the clone.

    Returns:
        A new ThinkingEngineConfig with overrides applied.
    """
    data = config.to_dict()
    data.update(overrides)
    return ThinkingEngineConfig(**data)


def merge_thinking_configs(
    base: ThinkingEngineConfig,
    override: ThinkingEngineConfig,
) -> ThinkingEngineConfig:
    """Merge two configs, with override taking precedence.

    Args:
        base: The base config.
        override: The override config (non-None fields win).

    Returns:
        A merged ThinkingEngineConfig.
    """
    base_dict = base.to_dict()
    override_dict = override.to_dict()
    for key, value in override_dict.items():
        if value is not None:
            base_dict[key] = value
    return ThinkingEngineConfig(**base_dict)


# ============================================================================
# Section 22 — result inspection convenience functions
# ============================================================================


def get_result_thinking_tokens(result: dict[str, Any]) -> int:
    """Extract the thinking token count from a result.

    Args:
        result: The generation result dictionary.

    Returns:
        Number of thinking tokens, or 0 if not present.
    """
    return result.get("thinking_tokens", 0)


def get_result_answer_tokens(result: dict[str, Any]) -> int:
    """Extract the answer token count from a result.

    Args:
        result: The generation result dictionary.

    Returns:
        Number of answer tokens, or 0 if not present.
    """
    return result.get("answer_tokens", 0)


def get_result_quality_score(result: dict[str, Any]) -> float:
    """Extract the quality score from a result.

    Args:
        result: The generation result dictionary.

    Returns:
        Quality score (0.0–1.0), or 0.0 if not present.
    """
    return result.get("quality_score", 0.0)


def get_result_confidence(result: dict[str, Any]) -> float:
    """Extract the confidence score from a result.

    Args:
        result: The generation result dictionary.

    Returns:
        Confidence score (0.0–1.0), or 0.0 if not present.
    """
    return result.get("confidence", 0.0)


def get_result_status(result: dict[str, Any]) -> str:
    """Extract the status from a result.

    Args:
        result: The generation result dictionary.

    Returns:
        Status string, or ``"unknown"`` if not present.
    """
    return result.get("status", "unknown")


def is_result_refused(result: dict[str, Any]) -> bool:
    """Check whether a result was refused.

    Args:
        result: The generation result dictionary.

    Returns:
        True if the result status is ``"refused"``.
    """
    return get_result_status(result) == "refused"


def is_result_successful(result: dict[str, Any]) -> bool:
    """Check whether a result was successful.

    Args:
        result: The generation result dictionary.

    Returns:
        True if the result status is ``"success"``.
    """
    return get_result_status(result) == "success"


def get_result_refusal_category(result: dict[str, Any]) -> str | None:
    """Extract the refusal category from a result.

    Args:
        result: The generation result dictionary.

    Returns:
        Refusal category string, or ``None`` if not refused.
    """
    return result.get("refusal_category")


# ============================================================================
# Section 23 — engine lifecycle management functions
# ============================================================================


def create_engine_with_defaults(
    model: UltronLM,
    preset: str = "balanced",
) -> ThinkingEngine:
    """Create an engine with a named preset configuration.

    Args:
        model: The underlying language model.
        preset: One of ``"fast"``, ``"balanced"``, ``"thorough"``,
                ``"safe"``, ``"creative"``.

    Returns:
        A configured ThinkingEngine instance.
    """
    presets: dict[str, dict[str, Any]] = {
        "fast": {
            "thinking_budget": 32,
            "quality_scoring": False,
            "n_agents": 1,
            "self_consistency_samples": 1,
        },
        "balanced": {
            "thinking_budget": 64,
            "quality_scoring": True,
            "n_agents": 2,
            "self_consistency_samples": 3,
        },
        "thorough": {
            "thinking_budget": 256,
            "quality_scoring": True,
            "n_agents": 3,
            "self_consistency_samples": 5,
        },
        "safe": {
            "thinking_budget": 128,
            "quality_scoring": True,
            "n_agents": 3,
            "self_consistency_samples": 5,
            "safety_check": True,
            "refusal_threshold": 0.5,
        },
        "creative": {
            "thinking_budget": 96,
            "quality_scoring": True,
            "n_agents": 2,
            "self_consistency_samples": 3,
            "temperature": 0.7,
        },
    }
    if preset not in presets:
        raise ThinkingConfigError(
            f"unknown preset: {preset!r}",
            field="preset",
            value=preset,
        )
    return create_thinking_engine(model, **presets[preset])


def get_available_presets() -> list[str]:
    """Return the list of available engine presets.

    Returns:
        List of preset name strings.
    """
    return ["fast", "balanced", "thorough", "safe", "creative"]


# ============================================================================
# Section 24 — strategy convenience functions
# ============================================================================


def create_gen_strategy(generation: str, **kwargs: Any) -> Any:
    """Create a strategy for a specific generation module.

    Args:
        generation: Generation name (e.g. ``"gen4"``).
        **kwargs: Strategy-specific keyword arguments.

    Returns:
        A strategy instance for the generation.
    """
    from ultron_core.thinking.thinking_engine.strategies import (
        Gen1ThinkingBlockStrategy,
        Gen2ParallelCandidateStrategy,
        Gen3ProtocolPhaseStrategy,
        Gen4SelfConsistencyStrategy,
        Gen5RefusalStrategy,
        Gen6ToolUseStrategy,
        Gen7CollaborativeDebateStrategy,
        Gen8MetaCognitionStrategy,
        Gen9CausalReasoningStrategy,
        Gen10TemporalReasoningStrategy,
        Gen11UncertaintyQuantificationStrategy,
        Gen12HierarchicalPlanningStrategy,
        Gen13MultiAgentCoordinationStrategy,
        Gen14MetaLearningStrategy,
        Gen15KnowledgeDistillationStrategy,
        Gen16NeuralArchitectureSearchStrategy,
        Gen17ModelCompressionStrategy,
        Gen18MetaReasoningStrategy,
        Gen19SelfImprovementStrategy,
        Gen20EmergentAbilitiesStrategy,
        create_strategy,
    )

    strategy_map: dict[str, str] = {
        "gen1": "gen1_thinking_block",
        "gen2": "gen2_parallel_candidate",
        "gen3": "gen3_protocol_phase",
        "gen4": "gen4_self_consistency",
        "gen5": "gen5_refusal",
        "gen6": "gen6_tool_use",
        "gen7": "gen7_collaborative_debate",
        "gen8": "gen8_meta_cognition",
        "gen9": "gen9_causal_reasoning",
        "gen10": "gen10_temporal_reasoning",
        "gen11": "gen11_uncertainty_quantification",
        "gen12": "gen12_hierarchical_planning",
        "gen13": "gen13_multi_agent_coordination",
        "gen14": "gen14_meta_learning",
        "gen15": "gen15_knowledge_distillation",
        "gen16": "gen16_neural_architecture_search",
        "gen17": "gen17_model_compression",
        "gen18": "gen18_meta_reasoning",
        "gen19": "gen19_self_improvement",
        "gen20": "gen20_emergent_abilities",
    }

    strategy_name = strategy_map.get(generation)
    if strategy_name is None:
        raise ThinkingConfigError(
            f"unknown generation: {generation!r}",
            field="generation",
            value=generation,
        )
    return create_strategy(strategy_name, **kwargs)


def list_available_strategies() -> list[str]:
    """Return the list of all registered strategy names.

    Returns:
        Sorted list of strategy name strings.
    """
    from ultron_core.thinking.thinking_engine.strategies import list_strategies

    return list_strategies()


# ============================================================================
# Section 25 — controller convenience functions
# ============================================================================


def list_available_controllers() -> list[str]:
    """Return the list of all registered controller names.

    Returns:
        Sorted list of controller name strings.
    """
    from ultron_core.thinking.thinking_engine.controllers import (
        ControllerRegistry,
    )

    return sorted(ControllerRegistry.list())


# ============================================================================
# Section 26 — validator convenience functions
# ============================================================================


def validate_thinking_config(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Validate a configuration dictionary.

    Args:
        config: Configuration dictionary to validate.

    Returns:
        Dictionary with ``valid`` bool and ``errors`` list.
    """
    from ultron_core.thinking.thinking_engine.validators import (
        ThinkingConfigValidator,
    )

    validator = ThinkingConfigValidator()
    return validator.validate(config)


def validate_thinking_result(
    result: dict[str, Any],
) -> dict[str, Any]:
    """Validate a thinking result dictionary.

    Args:
        result: Result dictionary to validate.

    Returns:
        Dictionary with ``valid`` bool and ``errors`` list.
    """
    from ultron_core.thinking.thinking_engine.validators import (
        ThinkingResultValidator,
    )

    validator = ThinkingResultValidator()
    return validator.validate(result)


# ============================================================================
# Section 27 — pipeline convenience functions
# ============================================================================


def get_pipeline_stages() -> list[str]:
    """Return the list of pipeline stage names.

    Returns:
        List of stage name strings (Stages 1–20).
    """
    return [
        "validation",
        "prompt_normalisation",
        "context_overflow",
        "safety_check",
        "difficulty_assessment",
        "adaptive_budget",
        "cache_lookup",
        "phase_generation",
        "tool_parsing",
        "tool_execution",
        "claim_verification",
        "early_exit",
        "budget_extension",
        "summary",
        "answer_generation",
        "quality_scoring",
        "uncertainty_refusal",
        "multi_agent_debate",
        "memory_storage",
        "trace_export",
    ]


def run_pipeline_stage(
    stage: str,
    model: UltronLM,
    prompt: str | list[int],
    **kwargs: Any,
) -> dict[str, Any]:
    """Run a single pipeline stage.

    Args:
        stage: Stage name (e.g. ``"safety_check"``).
        model: The underlying language model.
        prompt: The input prompt.
        **kwargs: Stage-specific keyword arguments.

    Returns:
        Stage result dictionary.
    """
    from ultron_core.thinking.thinking_engine.pipeline import _run_generation

    return _run_generation(
        model, prompt, pipeline_stage=stage, **kwargs
    )


# ============================================================================
# Section 28 — export / import convenience functions
# ============================================================================


def export_engine_config(
    engine: ThinkingEngine,
    format: str = "json",
) -> str:
    """Export the engine configuration in the requested format.

    Args:
        engine: The thinking engine.
        format: Export format — ``"json"`` or ``"dict"``.

    Returns:
        Serialised configuration string or dict representation.
    """
    config_dict = engine.config.to_dict()
    if format == "json":
        import json

        return json.dumps(config_dict, indent=2, default=str)
    elif format == "dict":
        return str(config_dict)
    else:
        raise ThinkingConfigError(
            f"unsupported export format: {format!r}",
            field="format",
            value=format,
        )


def import_engine_config(
    config_data: str | dict[str, Any],
    format: str = "json",
) -> ThinkingEngineConfig:
    """Import an engine configuration from serialised data.

    Args:
        config_data: Serialised configuration (JSON string or dict).
        format: Import format — ``"json"`` or ``"dict"``.

    Returns:
        A ThinkingEngineConfig instance.
    """
    import json

    if format == "json":
        data = json.loads(config_data) if isinstance(config_data, str) else config_data
    elif format == "dict":
        data = config_data if isinstance(config_data, dict) else json.loads(config_data)
    else:
        raise ThinkingConfigError(
            f"unsupported import format: {format!r}",
            field="format",
            value=format,
        )
    return ThinkingEngineConfig(**data)


# ============================================================================
# Section 29 — debugging / diagnostic convenience functions
# ============================================================================


def debug_engine_state(engine: ThinkingEngine) -> dict[str, Any]:
    """Return a debug snapshot of the engine state.

    Args:
        engine: The thinking engine.

    Returns:
        Dictionary with engine state information.
    """
    return {
        "config": engine.config.to_dict(),
        "stats": engine.stats.to_dict() if hasattr(engine.stats, "to_dict") else str(engine.stats),
        "cache_info": get_thinking_cache_info(engine),
        "memory_stats": get_thinking_memory_stats(engine),
        "trace_summary": get_thinking_trace_summary(engine),
    }


def diagnose_generation(
    engine: ThinkingEngine,
    prompt: str | list[int],
) -> dict[str, Any]:
    """Run a diagnostic generation and return detailed diagnostics.

    Args:
        engine: The thinking engine.
        prompt: The input prompt.

    Returns:
        Dictionary with generation result and diagnostic information.
    """
    result = engine.generate_with_thinking(prompt)
    return {
        "result": result,
        "diagnostics": {
            "status": get_result_status(result),
            "quality_score": get_result_quality_score(result),
            "thinking_tokens": get_result_thinking_tokens(result),
            "answer_tokens": get_result_answer_tokens(result),
            "refused": is_result_refused(result),
            "successful": is_result_successful(result),
        },
    }


__all__ += [
    "batch_think",
    "batch_quick_think",
    "batch_deep_think",
    "batch_safe_think",
    "stream_think",
    "stream_quick_think",
    "stream_deep_think",
    "stream_safe_think",
    "clear_thinking_cache",
    "get_thinking_cache_info",
    "warm_thinking_cache",
    "get_thinking_memory_stats",
    "clear_thinking_memory",
    "retrieve_thinking_memories",
    "export_thinking_trace",
    "get_thinking_trace_summary",
    "check_safety_status",
    "get_refusal_categories",
    "assess_quality",
    "get_quality_thresholds",
    "build_thinking_config",
    "clone_thinking_config",
    "merge_thinking_configs",
    "get_result_thinking_tokens",
    "get_result_answer_tokens",
    "get_result_quality_score",
    "get_result_confidence",
    "get_result_status",
    "is_result_refused",
    "is_result_successful",
    "get_result_refusal_category",
    "create_engine_with_defaults",
    "get_available_presets",
    "create_gen_strategy",
    "list_available_strategies",
    "list_available_controllers",
    "validate_thinking_config",
    "validate_thinking_result",
    "get_pipeline_stages",
    "run_pipeline_stage",
    "export_engine_config",
    "import_engine_config",
    "debug_engine_state",
    "diagnose_generation",
]
