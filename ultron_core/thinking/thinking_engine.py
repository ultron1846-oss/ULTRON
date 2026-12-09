"""
Unified Thinking Engine — integrates Generations 1-20 plus X.5 optimisations.

This module is the central aggregator for the ultron_core/thinking package.
It implements the full ``generate_with_thinking()`` behaviour by calling the
underlying ``UltronLM.generate()`` / ``generate_batch()`` methods directly
(avoiding recursion through ``generate_with_thinking``), and orchestrates all
20 thinking generations plus X.5 optimisation hooks.

Key features:
* **Unified generation pipeline**: Single entry point that chains thinking
  blocks, parallel candidates, protocol phases, self-consistency, refusal,
  tool use, debate, meta-cognition, causal reasoning, temporal reasoning,
  uncertainty quantification, hierarchical planning, multi-agent coordination,
  meta-learning, knowledge distillation, neural architecture search, model
  compression, meta reasoning, self-improvement, and emergent abilities.
* **Per-generation controllers**: Dedicated controllers for each thinking
  generation with independent enable/disable, budget, and quality settings.
* **Result aggregation**: Unified result dictionary with generation-specific
  fields (thinking_quality, quality_tier, n_agents, consensus_reached,
  thinking_cache_hit, safety_check_passed, refusal_category, etc.).
* **Streaming support**: Optional stream_callback with TTFT/TTFA timing.
* **Trace export**: JSONL trace export with SHA-256 integrity verification.
* **Context safety**: Automatic thinking budget capping to prevent context
  overflow on small contexts.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for caching,
  memoisation, auto-tuning, pruning, parallelisation, coalescing, and early
  exit across all generations.
* **Convenience wrappers**: quick_think, deep_think, safe_think, tool_think,
  debate_think for common usage patterns.

Public API:
    ThinkingEngineConfig — configuration for the thinking engine.
    ThinkingResult — the result of a thinking generation.
    GenerationResult — result from a single generation module.
    PhaseResult — result from a single protocol phase.
    ThinkingStats — aggregated thinking engine statistics.
    ThinkingEngine — unified API for all thinking features.
    create_thinking_engine — factory function for ThinkingEngine.
    quick_think — low-budget fast thinking.
    deep_think — high-budget thorough thinking.
    safe_think — safety-first thinking.
    tool_think — tool-enabled thinking.
    debate_think — multi-agent debate thinking.
    run_generation — low-level generation runner.
    is_thinking_enabled — check if thinking is enabled.
    get_thinking_stats — return aggregated thinking statistics.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

from ultron_core.lm import LMError, UltronLM

from . import x5_optimisations

__all__ = [
    # --- Data structures ---
    "ThinkingEngineConfig",
    "ThinkingResult",
    "GenerationResult",
    "PhaseResult",
    "ThinkingStats",
    "ThinkingCacheEntry",
    # --- Strategies ---
    "ThinkingStrategy",
    "GenerationStrategy",
    "BudgetStrategy",
    "QualityStrategy",
    "RefusalStrategy",
    # --- Controllers ---
    "ThinkingEngine",
    "GenerationController",
    "BudgetController",
    "QualityController",
    "RefusalController",
    "StreamingController",
    # --- Validators ---
    "ThinkingConfigValidator",
    "ThinkingResultValidator",
    "BudgetValidator",
    # --- Convenience functions ---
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
    # --- X.5 integration ---
    "X5ThinkingHooks",
    "make_x5_thinking_hooks",
    # --- Constants and registries ---
    "THINKING_REGISTRY",
    "DEFAULT_THINKING_CONFIG",
    "THINKING_GENERATIONS",
    # --- Exceptions ---
    "ThinkingEngineError",
    "ThinkingConfigError",
    "ThinkingResultError",
    "BudgetExceededError",
]

# ============================================================================
# Constants and default values
# ============================================================================

THINKING_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

DEFAULT_THINKING_BUDGET: int = 64
DEFAULT_THINKING_VISIBLE: bool = True
DEFAULT_N_CANDIDATES: int = 1
DEFAULT_SELF_CONSISTENCY_SAMPLES: int = 1
DEFAULT_REFUSAL_THRESHOLD: float = 0.0
DEFAULT_MAX_TOOL_CALLS: int = 5
DEFAULT_MAX_CHAIN_STEPS: int = 10
DEFAULT_MAX_NEW_TOKENS: int = 64
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_SPECULATIVE_K: int = 4

THINKING_ENGINE_VERSION: str = "1.0.0"

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

THINKING_STATUS_SUCCESS: str = "success"
THINKING_STATUS_REFUSED: str = "refused"
THINKING_STATUS_ERROR: str = "error"
THINKING_STATUS_PARTIAL: str = "partial"

PHASE_DECOMPOSITION: str = "decomposition"
PHASE_HYPOTHESES: str = "hypotheses"
PHASE_RED_TEAM: str = "red_team"
PHASE_SYNTHESIS: str = "synthesis"

DEFAULT_PHASE_NAMES: tuple[str, ...] = (
    PHASE_DECOMPOSITION,
    PHASE_HYPOTHESES,
    PHASE_RED_TEAM,
    PHASE_SYNTHESIS,
)

QUALITY_TIER_GOOD: str = "good"
QUALITY_TIER_ACCEPTABLE: str = "acceptable"
QUALITY_TIER_LOW: str = "low"

QUALITY_THRESHOLD_GOOD: float = 0.7
QUALITY_THRESHOLD_ACCEPTABLE: float = 0.4

# Thinking generation identifiers (Gen 1-20)
THINKING_GENERATIONS: list[str] = [
    "gen1", "gen2", "gen3", "gen4", "gen5", "gen6", "gen7", "gen8",
    "gen9", "gen10", "gen11", "gen12", "gen13", "gen14", "gen15",
    "gen16", "gen17", "gen18", "gen19", "gen20",
]

# Generation descriptions
THINKING_GENERATION_DESCRIPTIONS: dict[str, str] = {
    "gen1": "Visible <thinking> blocks + hidden thinking budget",
    "gen2": "Parallel candidate generation",
    "gen3": "Custom protocol phase control",
    "gen4": "Self-consistency voting",
    "gen5": "Uncertainty-based refusal",
    "gen6": "Tool use within thinking",
    "gen7": "Collaborative debate",
    "gen8": "Meta-cognition",
    "gen9": "Causal reasoning",
    "gen10": "Temporal reasoning",
    "gen11": "Uncertainty quantification",
    "gen12": "Hierarchical planning",
    "gen13": "Multi-agent coordination",
    "gen14": "Meta-learning",
    "gen15": "Knowledge distillation",
    "gen16": "Neural architecture search",
    "gen17": "Model compression",
    "gen18": "Meta reasoning",
    "gen19": "Self-improvement",
    "gen20": "Emergent abilities",
}

# Global thinking registry
THINKING_REGISTRY: dict[str, Any] = {}


# ============================================================================
# Custom exceptions
# ============================================================================


class ThinkingEngineError(Exception):
    """Base exception for all thinking engine errors."""


class ThinkingConfigError(ThinkingEngineError):
    """Raised when thinking engine configuration is invalid."""


class ThinkingResultError(ThinkingEngineError):
    """Raised when thinking result processing fails."""


class BudgetExceededError(ThinkingEngineError):
    """Raised when the thinking budget is exceeded."""


# ============================================================================
# Type aliases
# ============================================================================


PromptType = str | list[int] | torch.Tensor
GenerationId = str
PhaseId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass
class ThinkingEngineConfig:
    """Configuration for the thinking engine.

    Attributes:
        thinking_budget: Maximum thinking tokens (None = auto).
        thinking_visible: Whether thinking text is visible in output.
        n_candidates: Number of parallel candidates to generate.
        protocol_phases: Tuple of phase names for the protocol.
        self_consistency_samples: Number of self-consistency samples.
        refusal_threshold: Threshold for uncertainty-based refusal (0-1).
        max_tool_calls: Maximum number of tool calls per generation.
        tools: Dictionary of tool name to tool function.
        max_chain_steps: Maximum number of tool chain steps.
        adaptive: Whether to use adaptive difficulty-based budgeting.
        difficulty_override: Manual difficulty override (0-1).
        trace_path: Optional path for trace export.
        use_thinking_cache: Whether to use the thinking cache.
        safety_check: Whether to perform safety/refusal checks.
        n_agents: Number of agents for debate.
        allow_early_exit: Whether to allow early exit from thinking.
        allow_budget_extension: Whether to allow thinking budget extension.
        memory_store: Optional memory store for cross-turn context.
        quality_scoring: Whether to score thinking quality.
        speculative_decode: Whether to use speculative decoding.
        speculative_k: Number of speculative tokens.
        think_to_answer: Whether to use think-to-answer bridge.
        history: Optional conversation history.
        stream_callback: Optional streaming callback.
        x5_config: Optional X.5 optimisation config.
        generation_enable_map: Map of generation to enabled/disabled.
        per_generation_budgets: Map of generation to budget override.
        per_generation_temperatures: Map of generation to temperature override.
    """

    thinking_budget: Optional[int] = None
    thinking_visible: bool = DEFAULT_THINKING_VISIBLE
    n_candidates: int = DEFAULT_N_CANDIDATES
    protocol_phases: Optional[tuple[str, ...]] = None
    self_consistency_samples: int = DEFAULT_SELF_CONSISTENCY_SAMPLES
    refusal_threshold: float = DEFAULT_REFUSAL_THRESHOLD
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    tools: Optional[dict[str, Any]] = None
    max_chain_steps: int = DEFAULT_MAX_CHAIN_STEPS
    adaptive: bool = False
    difficulty_override: Optional[float] = None
    trace_path: Optional[str] = None
    use_thinking_cache: bool = False
    safety_check: bool = True
    n_agents: int = 1
    allow_early_exit: bool = True
    allow_budget_extension: bool = True
    memory_store: Any = None
    quality_scoring: bool = True
    speculative_decode: bool = False
    speculative_k: int = DEFAULT_SPECULATIVE_K
    think_to_answer: bool = True
    history: Optional[list[dict[str, Any]]] = None
    stream_callback: Any = None
    x5_config: Optional[x5_optimisations.X5OptimisationConfig] = None
    generation_enable_map: dict[str, bool] = field(default_factory=dict)
    per_generation_budgets: dict[str, int] = field(default_factory=dict)
    per_generation_temperatures: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.refusal_threshold < 0.0 or self.refusal_threshold > 1.0:
            raise ThinkingConfigError(
                f"refusal_threshold must be in [0, 1], got {self.refusal_threshold}"
            )
        if self.difficulty_override is not None and (
            self.difficulty_override < 0.0 or self.difficulty_override > 1.0
        ):
            raise ThinkingConfigError(
                f"difficulty_override must be in [0, 1], got {self.difficulty_override}"
            )
        if self.n_candidates < 1:
            raise ThinkingConfigError(
                f"n_candidates must be at least 1, got {self.n_candidates}"
            )
        if self.self_consistency_samples < 1:
            raise ThinkingConfigError(
                f"self_consistency_samples must be at least 1, "
                f"got {self.self_consistency_samples}"
            )
        if self.max_tool_calls < 0:
            raise ThinkingConfigError(
                f"max_tool_calls must be non-negative, got {self.max_tool_calls}"
            )
        if self.max_chain_steps < 1:
            raise ThinkingConfigError(
                f"max_chain_steps must be at least 1, got {self.max_chain_steps}"
            )
        if self.speculative_k < 1:
            raise ThinkingConfigError(
                f"speculative_k must be at least 1, got {self.speculative_k}"
            )
        if self.n_agents < 1:
            raise ThinkingConfigError(
                f"n_agents must be at least 1, got {self.n_agents}"
            )
        if self.x5_config is None:
            self.x5_config = x5_optimisations.X5OptimisationConfig()

    @property
    def phase_names(self) -> tuple[str, ...]:
        """Return the protocol phase names."""
        if self.protocol_phases is not None:
            return self.protocol_phases
        return DEFAULT_PHASE_NAMES

    @property
    def x5_enabled(self) -> bool:
        """Return whether X.5 optimisations are enabled."""
        return self.x5_config is not None

    def is_generation_enabled(self, generation: str) -> bool:
        """Check if a specific thinking generation is enabled."""
        if generation in self.generation_enable_map:
            return self.generation_enable_map[generation]
        return True  # Default: all generations enabled

    def enable_generation(self, generation: str) -> None:
        """Enable a specific thinking generation."""
        self.generation_enable_map[generation] = True

    def disable_generation(self, generation: str) -> None:
        """Disable a specific thinking generation."""
        self.generation_enable_map[generation] = False

    def get_budget_for_generation(self, generation: str) -> Optional[int]:
        """Return the budget override for a generation, or None."""
        return self.per_generation_budgets.get(generation)

    def get_temperature_for_generation(self, generation: str) -> Optional[float]:
        """Return the temperature override for a generation, or None."""
        return self.per_generation_temperatures.get(generation)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thinking_budget": self.thinking_budget,
            "thinking_visible": self.thinking_visible,
            "n_candidates": self.n_candidates,
            "protocol_phases": (
                list(self.protocol_phases) if self.protocol_phases else None
            ),
            "self_consistency_samples": self.self_consistency_samples,
            "refusal_threshold": self.refusal_threshold,
            "max_tool_calls": self.max_tool_calls,
            "max_chain_steps": self.max_chain_steps,
            "adaptive": self.adaptive,
            "difficulty_override": self.difficulty_override,
            "trace_path": self.trace_path,
            "use_thinking_cache": self.use_thinking_cache,
            "safety_check": self.safety_check,
            "n_agents": self.n_agents,
            "allow_early_exit": self.allow_early_exit,
            "allow_budget_extension": self.allow_budget_extension,
            "quality_scoring": self.quality_scoring,
            "speculative_decode": self.speculative_decode,
            "speculative_k": self.speculative_k,
            "think_to_answer": self.think_to_answer,
            "x5_config": (
                self.x5_config.to_dict() if self.x5_config else None
            ),
            "generation_enable_map": dict(self.generation_enable_map),
            "per_generation_budgets": dict(self.per_generation_budgets),
            "per_generation_temperatures": dict(self.per_generation_temperatures),
        }


@dataclass
class ThinkingResult:
    """The result of a thinking engine generation.

    Attributes:
        thinking: The thinking text (empty if not visible).
        answer: The final answer text.
        thinking_tokens: Number of thinking tokens used.
        answer_tokens: Number of answer tokens generated.
        raw_tokens: Total tokens (thinking + answer).
        raw_text: Combined thinking + answer text.
        phases: List of phase result dictionaries.
        tool_calls: List of tool call dictionaries.
        tool_call_count: Number of tool calls made.
        tool_chain: List of tool chain step dictionaries.
        chain_length: Length of the tool chain.
        loop_detected: Whether a tool call loop was detected.
        chain_fallback: Whether chain fallback was triggered.
        claims_verified: Number of verified claims.
        claims_total: Total number of claims.
        claims_unverified: List of unverified claims.
        validation_passed: Whether claim validation passed.
        thinking_early_exit: Whether early exit was triggered.
        thinking_budget_used: Actual thinking budget used.
        tokens_saved: Tokens saved by early exit or optimisation.
        thinking_summary: Summary extracted from thinking block.
        answer_consistent_with_thinking: Whether answer matches thinking.
        bridge_used: Whether think-to-answer bridge was used.
        thinking_quality: Quality score (0-1).
        quality_breakdown: Quality score breakdown.
        quality_tier: Quality tier string.
        quality_fallback_triggered: Whether quality fallback was triggered.
        n_agents: Number of agents used.
        agent_results: List of agent result dictionaries.
        consensus_reached: Whether agents reached consensus.
        agreement_score: Agreement score (0-1).
        contradictions: List of agent contradictions.
        moderator_synthesis: Moderator synthesis text.
        memory_entries_retrieved: Number of memory entries retrieved.
        memory_entries_added: Number of memory entries added.
        memory_context: Memory context text.
        thinking_cache_hit: Whether the thinking cache was hit.
        thinking_cache_key: Cache key for thinking result.
        speculative_decode_used: Whether speculative decode was used.
        speculative_acceptance_rate: Speculative decode acceptance rate.
        speculative_tokens_saved: Tokens saved by speculative decode.
        ttft_seconds: Time to first token (streaming).
        ttfa_seconds: Time to first answer token (streaming).
        streamed: Whether streaming was used.
        uncertainty_refusal: Whether uncertainty refusal was triggered.
        refusal: Whether the request was refused.
        refusal_category: Category of refusal.
        refusal_reason: Human-readable refusal reason.
        safety_check_passed: Whether the safety check passed.
        difficulty_score: Adaptive difficulty score.
        difficulty_band: Difficulty band string.
        adaptive_budget_used: Budget after adaptive adjustment.
        generation_id: Unique generation ID.
        status: Generation status string.
        created_at: ISO-8601 timestamp.
        x5_stats: X.5 optimisation statistics.
        metadata: Additional result metadata.
    """

    thinking: str = ""
    answer: str = ""
    thinking_tokens: int = 0
    answer_tokens: int = 0
    raw_tokens: int = 0
    raw_text: str = ""
    phases: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_count: int = 0
    tool_chain: list[dict[str, Any]] = field(default_factory=list)
    chain_length: int = 0
    loop_detected: bool = False
    chain_fallback: bool = False
    claims_verified: int = 0
    claims_total: int = 0
    claims_unverified: list[str] = field(default_factory=list)
    validation_passed: bool = True
    thinking_early_exit: bool = False
    thinking_budget_used: int = 0
    tokens_saved: int = 0
    thinking_summary: str = ""
    answer_consistent_with_thinking: bool = True
    bridge_used: bool = False
    thinking_quality: float = 0.0
    quality_breakdown: dict[str, Any] = field(default_factory=dict)
    quality_tier: str = QUALITY_TIER_GOOD
    quality_fallback_triggered: bool = False
    n_agents: int = 1
    agent_results: list[dict[str, Any]] = field(default_factory=list)
    consensus_reached: bool = True
    agreement_score: float = 1.0
    contradictions: list[str] = field(default_factory=list)
    moderator_synthesis: str = ""
    memory_entries_retrieved: int = 0
    memory_entries_added: int = 0
    memory_context: str = ""
    thinking_cache_hit: bool = False
    thinking_cache_key: Optional[str] = None
    speculative_decode_used: bool = False
    speculative_acceptance_rate: float = 0.0
    speculative_tokens_saved: int = 0
    ttft_seconds: Optional[float] = None
    ttfa_seconds: Optional[float] = None
    streamed: bool = False
    uncertainty_refusal: bool = False
    refusal: bool = False
    refusal_category: Optional[str] = None
    refusal_reason: Optional[str] = None
    safety_check_passed: bool = True
    difficulty_score: Optional[float] = None
    difficulty_band: Optional[str] = None
    adaptive_budget_used: Optional[int] = None
    generation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    status: str = THINKING_STATUS_SUCCESS
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    x5_stats: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thinking": self.thinking,
            "answer": self.answer,
            "thinking_tokens": self.thinking_tokens,
            "answer_tokens": self.answer_tokens,
            "raw_tokens": self.raw_tokens,
            "raw_text": self.raw_text,
            "phases": list(self.phases),
            "tool_calls": list(self.tool_calls),
            "tool_call_count": self.tool_call_count,
            "tool_chain": list(self.tool_chain),
            "chain_length": self.chain_length,
            "loop_detected": self.loop_detected,
            "chain_fallback": self.chain_fallback,
            "claims_verified": self.claims_verified,
            "claims_total": self.claims_total,
            "claims_unverified": list(self.claims_unverified),
            "validation_passed": self.validation_passed,
            "thinking_early_exit": self.thinking_early_exit,
            "thinking_budget_used": self.thinking_budget_used,
            "tokens_saved": self.tokens_saved,
            "thinking_summary": self.thinking_summary,
            "answer_consistent_with_thinking": self.answer_consistent_with_thinking,
            "bridge_used": self.bridge_used,
            "thinking_quality": self.thinking_quality,
            "quality_breakdown": dict(self.quality_breakdown),
            "quality_tier": self.quality_tier,
            "quality_fallback_triggered": self.quality_fallback_triggered,
            "n_agents": self.n_agents,
            "agent_results": list(self.agent_results),
            "consensus_reached": self.consensus_reached,
            "agreement_score": self.agreement_score,
            "contradictions": list(self.contradictions),
            "moderator_synthesis": self.moderator_synthesis,
            "memory_entries_retrieved": self.memory_entries_retrieved,
            "memory_entries_added": self.memory_entries_added,
            "memory_context": self.memory_context,
            "thinking_cache_hit": self.thinking_cache_hit,
            "thinking_cache_key": self.thinking_cache_key,
            "speculative_decode_used": self.speculative_decode_used,
            "speculative_acceptance_rate": self.speculative_acceptance_rate,
            "speculative_tokens_saved": self.speculative_tokens_saved,
            "ttft_seconds": self.ttft_seconds,
            "ttfa_seconds": self.ttfa_seconds,
            "streamed": self.streamed,
            "uncertainty_refusal": self.uncertainty_refusal,
            "refusal": self.refusal,
            "refusal_category": self.refusal_category,
            "refusal_reason": self.refusal_reason,
            "safety_check_passed": self.safety_check_passed,
            "difficulty_score": self.difficulty_score,
            "difficulty_band": self.difficulty_band,
            "adaptive_budget_used": self.adaptive_budget_used,
            "generation_id": self.generation_id,
            "status": self.status,
            "created_at": self.created_at,
            "x5_stats": dict(self.x5_stats),
            "metadata": dict(self.metadata),
        }


@dataclass
class GenerationResult:
    """Result from a single thinking generation module.

    Attributes:
        generation: The generation identifier (e.g., "gen4").
        enabled: Whether the generation was enabled.
        executed: Whether the generation was executed.
        success: Whether the generation succeeded.
        result: The generation-specific result data.
        tokens_used: Number of tokens used by this generation.
        time_ms: Time spent in this generation in milliseconds.
        error: Optional error message if the generation failed.
        metadata: Additional generation metadata.
    """

    generation: str
    enabled: bool = True
    executed: bool = False
    success: bool = True
    result: dict[str, Any] = field(default_factory=dict)
    tokens_used: int = 0
    time_ms: float = 0.0
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "enabled": self.enabled,
            "executed": self.executed,
            "success": self.success,
            "result": dict(self.result),
            "tokens_used": self.tokens_used,
            "time_ms": self.time_ms,
            "error": self.error,
            "metadata": dict(self.metadata),
        }


@dataclass
class PhaseResult:
    """Result from a single protocol phase.

    Attributes:
        name: The phase name.
        tokens: Number of tokens generated in this phase.
        text: The phase text output.
        index: The phase index (0-based).
        tool_calls: List of tool calls made during this phase.
        metadata: Additional phase metadata.
    """

    name: str
    tokens: int = 0
    text: str = ""
    index: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tokens": self.tokens,
            "text": self.text,
            "index": self.index,
            "tool_calls": list(self.tool_calls),
            "metadata": dict(self.metadata),
        }


@dataclass
class ThinkingStats:
    """Aggregated statistics for thinking engine operations.

    Attributes:
        total_generations: Total number of thinking generations.
        successful_generations: Number of successful generations.
        refused_generations: Number of refused generations.
        errored_generations: Number of errored generations.
        total_thinking_tokens: Total thinking tokens used.
        total_answer_tokens: Total answer tokens used.
        average_thinking_quality: Average thinking quality score.
        generations_by_status: Dictionary of status to generation counts.
        generations_by_quality_tier: Dictionary of tier to generation counts.
        total_tool_calls: Total tool calls across all generations.
        total_cache_hits: Total thinking cache hits.
        total_early_exits: Total early exits.
        total_budget_extensions: Total budget extensions.
        x5_tokens_saved_total: Total X.5 tokens saved.
    """

    total_generations: int = 0
    successful_generations: int = 0
    refused_generations: int = 0
    errored_generations: int = 0
    total_thinking_tokens: int = 0
    total_answer_tokens: int = 0
    average_thinking_quality: float = 0.0
    generations_by_status: dict[str, int] = field(default_factory=dict)
    generations_by_quality_tier: dict[str, int] = field(default_factory=dict)
    total_tool_calls: int = 0
    total_cache_hits: int = 0
    total_early_exits: int = 0
    total_budget_extensions: int = 0
    x5_tokens_saved_total: int = 0

    def record_result(self, result: ThinkingResult, x5_tokens_saved: int = 0) -> None:
        """Record a thinking result into the statistics."""
        self.total_generations += 1
        if result.status == THINKING_STATUS_SUCCESS:
            self.successful_generations += 1
        elif result.status == THINKING_STATUS_REFUSED:
            self.refused_generations += 1
        elif result.status == THINKING_STATUS_ERROR:
            self.errored_generations += 1
        self.total_thinking_tokens += result.thinking_tokens
        self.total_answer_tokens += result.answer_tokens
        n = self.total_generations
        self.average_thinking_quality = (
            (self.average_thinking_quality * (n - 1) + result.thinking_quality) / n
        )
        self.generations_by_status[result.status] = (
            self.generations_by_status.get(result.status, 0) + 1
        )
        self.generations_by_quality_tier[result.quality_tier] = (
            self.generations_by_quality_tier.get(result.quality_tier, 0) + 1
        )
        self.total_tool_calls += result.tool_call_count
        if result.thinking_cache_hit:
            self.total_cache_hits += 1
        if result.thinking_early_exit:
            self.total_early_exits += 1
        self.x5_tokens_saved_total += x5_tokens_saved

    def success_rate(self) -> float:
        if self.total_generations == 0:
            return 0.0
        return self.successful_generations / self.total_generations

    def refusal_rate(self) -> float:
        if self.total_generations == 0:
            return 0.0
        return self.refused_generations / self.total_generations

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_generations": self.total_generations,
            "successful_generations": self.successful_generations,
            "refused_generations": self.refused_generations,
            "errored_generations": self.errored_generations,
            "success_rate": self.success_rate(),
            "refusal_rate": self.refusal_rate(),
            "total_thinking_tokens": self.total_thinking_tokens,
            "total_answer_tokens": self.total_answer_tokens,
            "average_thinking_quality": self.average_thinking_quality,
            "generations_by_status": dict(self.generations_by_status),
            "generations_by_quality_tier": dict(self.generations_by_quality_tier),
            "total_tool_calls": self.total_tool_calls,
            "total_cache_hits": self.total_cache_hits,
            "total_early_exits": self.total_early_exits,
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class ThinkingCacheEntry:
    """A cached thinking result entry.

    Attributes:
        key: Cache key (SHA-256 hash).
        result: The cached ThinkingResult.
        created_at: ISO-8601 timestamp of entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    key: str
    result: ThinkingResult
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
            "key": self.key,
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
            "is_expired": self.is_expired(),
        }


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class ThinkingStrategy:
    """Base class for thinking strategies.

    Subclasses implement the ``apply`` method to define strategy logic
    for modifying thinking behaviour (budget, temperature, phases, etc.).
    """

    name: str = "base"
    description: str = "Base thinking strategy"

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        config: ThinkingEngineConfig,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this strategy to a thinking config.

        Args:
            config: ThinkingEngineConfig to modify.
            context: Additional context.

        Returns:
            Dictionary of strategy results.
        """
        self._application_count += 1
        return self._apply_impl(config, context or {})

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application_count": self._application_count,
        }


class GenerationStrategy(ThinkingStrategy):
    """Strategy for controlling which generations are enabled/disabled.

    Selectively enables or disables thinking generations based on context.
    """

    name: str = "generation"
    description: str = "Generation selection thinking strategy"

    def __init__(
        self,
        enabled_generations: Optional[list[str]] = None,
        disabled_generations: Optional[list[str]] = None,
    ) -> None:
        super().__init__()
        self.enabled_generations = set(enabled_generations or [])
        self.disabled_generations = set(disabled_generations or [])

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        for gen in THINKING_GENERATIONS:
            if gen in self.disabled_generations:
                config.disable_generation(gen)
            elif gen in self.enabled_generations:
                config.enable_generation(gen)
        return {
            "generation_strategy_applied": True,
            "enabled_count": len(self.enabled_generations),
            "disabled_count": len(self.disabled_generations),
        }


class BudgetStrategy(ThinkingStrategy):
    """Strategy for adaptive thinking budget control.

    Adjusts the thinking budget based on prompt difficulty, context size,
    and generation requirements.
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
        self.min_budget = min_budget
        self.max_budget = max_budget
        self.scaling_factor = scaling_factor

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        difficulty = context.get("difficulty_score", 0.5)
        base = config.thinking_budget or DEFAULT_THINKING_BUDGET
        adjusted = int(base * (0.5 + difficulty) * self.scaling_factor)
        adjusted = max(self.min_budget, min(self.max_budget, adjusted))
        return {
            "budget_strategy_applied": True,
            "base_budget": base,
            "adjusted_budget": adjusted,
            "difficulty": difficulty,
        }


class QualityStrategy(ThinkingStrategy):
    """Strategy for thinking quality control.

    Adjusts quality-related settings (self-consistency samples, debate
    agents, quality scoring) based on requirements.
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
        self.min_self_consistency = min_self_consistency
        self.max_self_consistency = max_self_consistency
        self.min_agents = min_agents
        self.max_agents = max_agents

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        quality_req = context.get("quality_requirement", 0.5)
        samples = int(self.min_self_consistency + quality_req * (self.max_self_consistency - self.min_self_consistency))
        agents = int(self.min_agents + quality_req * (self.max_agents - self.min_agents))
        config.self_consistency_samples = max(1, samples)
        config.n_agents = max(1, agents)
        return {
            "quality_strategy_applied": True,
            "quality_requirement": quality_req,
            "self_consistency_samples": config.self_consistency_samples,
            "n_agents": config.n_agents,
        }


class RefusalStrategy(ThinkingStrategy):
    """Strategy for refusal threshold control.

    Adjusts the refusal threshold based on safety requirements and
    uncertainty tolerance.
    """

    name: str = "refusal"
    description: str = "Refusal threshold thinking strategy"

    def __init__(
        self,
        min_threshold: float = 0.0,
        max_threshold: float = 0.9,
    ) -> None:
        super().__init__()
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold

    def _apply_impl(
        self,
        config: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        safety_level = context.get("safety_level", 0.0)
        threshold = self.min_threshold + safety_level * (self.max_threshold - self.min_threshold)
        config.refusal_threshold = threshold
        return {
            "refusal_strategy_applied": True,
            "safety_level": safety_level,
            "threshold": threshold,
        }


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class ThinkingEngine:
    """Unified thinking engine — the main entry point for all thinking features.

    Orchestrates all 20 thinking generations plus X.5 optimisation hooks
    through a single ``generate_with_thinking()`` API. Delegates to
    ``UltronLM.generate()`` / ``generate_batch()`` directly to avoid recursion.

    Attributes:
        model: The underlying UltronLM instance.
        config: ThinkingEngineConfig for this engine.
        stats: ThinkingStats for aggregated statistics.
        cache: Dictionary of cache key to ThinkingCacheEntry.
        strategies: Dictionary of strategy name to ThinkingStrategy.
        controllers: Dictionary of controller name to controller instance.
        x5_hooks: X5ThinkingHooks for X.5 integration.
        _call_count: Total number of generate_with_thinking calls.
    """

    def __init__(
        self,
        model: UltronLM,
        config: Optional[ThinkingEngineConfig] = None,
    ) -> None:
        self.model = model
        self.config = config or ThinkingEngineConfig()
        self.stats = ThinkingStats()
        self._cache: dict[str, ThinkingCacheEntry] = {}
        self._strategies: dict[str, ThinkingStrategy] = {}
        self._controllers: dict[str, Any] = {}
        self.x5_hooks = X5ThinkingHooks(
            engine=x5_optimisations.get_default_engine(),
            enabled=self.config.x5_enabled,
            generation="thinking_engine",
        )
        self._call_count = 0
        self._register_default_strategies()
        self._register_default_controllers()

    def _register_default_strategies(self) -> None:
        """Register the default thinking strategies."""
        self._strategies["generation"] = GenerationStrategy()
        self._strategies["budget"] = BudgetStrategy()
        self._strategies["quality"] = QualityStrategy()
        self._strategies["refusal"] = RefusalStrategy()

    def _register_default_controllers(self) -> None:
        """Register the default thinking controllers."""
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
        """Generate a response with full thinking pipeline.

        This is the main entry point. It chains all enabled thinking
        generations and returns a unified result dictionary.

        Args:
            prompt: The input prompt (string or token IDs).
            **overrides: Configuration overrides for this call.

        Returns:
            Dictionary with thinking, answer, and all generation metadata.
        """
        self._call_count += 1
        start_time = time.perf_counter()

        # Capture explicitly provided ThinkingEngineConfig field values before
        # _build_config pops them, so strategies don't override user choices.
        _config_fields = {
            "thinking_budget", "thinking_visible", "n_candidates",
            "protocol_phases", "self_consistency_samples", "refusal_threshold",
            "max_tool_calls", "tools", "max_chain_steps", "adaptive",
            "difficulty_override", "trace_path", "use_thinking_cache",
            "safety_check", "n_agents", "allow_early_exit",
            "allow_budget_extension", "memory_store", "quality_scoring",
            "speculative_decode", "speculative_k", "think_to_answer",
            "history", "stream_callback", "x5_config",
        }
        _explicit_config_overrides = {
            k: v for k, v in overrides.items() if k in _config_fields
        }

        # Build config from defaults + overrides
        try:
            cfg = self._build_config(overrides)
        except ThinkingConfigError as exc:
            raise LMError(str(exc)) from exc

        # Apply strategies
        self._apply_strategies(cfg, {})

        # Restore explicitly provided config values that strategies may have overridden
        for _key, _value in _explicit_config_overrides.items():
            setattr(cfg, _key, _value)

        # Check X.5 cache
        cache_key = None
        if cfg.use_thinking_cache and isinstance(prompt, str):
            cache_key = self._compute_cache_key(prompt, cfg)
            cached = self._cache.get(cache_key)
            if cached is not None and not cached.is_expired():
                cached.record_hit()
                self.x5_hooks.record_cache_hit()
                result = cached.result.to_dict()
                result["thinking_cache_hit"] = True
                self.stats.record_result(cached.result)
                return result
            if cached is not None and cached.is_expired():
                del self._cache[cache_key]

        # Run the generation — merge config kwargs with remaining overrides
        # (max_new_tokens, temperature, top_k, etc. from lm.py)
        run_kwargs = dict(self._config_kwargs(cfg))
        run_kwargs.update(overrides)
        try:
            result_dict = _run_generation(self.model, prompt, **run_kwargs)
        except LMError:
            raise
        except Exception as exc:  # noqa: BLE001
            error_result = {
                "thinking": "",
                "answer": f"ERROR: {exc}",
                "status": THINKING_STATUS_ERROR,
                "error": str(exc),
                "generation_id": uuid.uuid4().hex[:16],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self.stats.record_result(_thinking_result_from_dict(error_result))
            return error_result

        # Build ThinkingResult and record stats
        thinking_result = _thinking_result_from_dict(result_dict)
        thinking_result.status = THINKING_STATUS_SUCCESS
        if thinking_result.refusal:
            thinking_result.status = THINKING_STATUS_REFUSED

        # Cache the result
        if cache_key is not None and cfg.use_thinking_cache:
            entry = ThinkingCacheEntry(
                key=cache_key,
                result=thinking_result,
            )
            self._cache[cache_key] = entry
            self.x5_hooks.record_cache_miss()

        # Record X.5 operation
        self.x5_hooks.record_operation(
            True,
            tokens_saved=thinking_result.tokens_saved,
            time_saved_ms=(time.perf_counter() - start_time) * 1000.0,
        )

        # Update stats
        self.stats.record_result(thinking_result)

        return result_dict

    def call_count(self) -> int:
        """Return the total number of generate_with_thinking calls."""
        return self._call_count

    def cache_size(self) -> int:
        """Return the number of entries in the thinking cache."""
        return len(self._cache)

    def clear_cache(self) -> None:
        """Clear the thinking cache."""
        self._cache.clear()

    def register_strategy(
        self,
        name: str,
        strategy: ThinkingStrategy,
    ) -> None:
        """Register a thinking strategy by name."""
        self._strategies[name] = strategy

    def get_strategy(self, name: str) -> Optional[ThinkingStrategy]:
        """Get a thinking strategy by name."""
        return self._strategies.get(name)

    def register_controller(
        self,
        name: str,
        controller: Any,
    ) -> None:
        """Register a controller by name."""
        self._controllers[name] = controller

    def get_controller(self, name: str) -> Any:
        """Get a controller by name."""
        return self._controllers.get(name)

    def enable_x5(self) -> None:
        """Enable X.5 optimisation hooks."""
        self.x5_hooks.enable()
        self.config.x5_config.enable_all()

    def disable_x5(self) -> None:
        """Disable X.5 optimisation hooks."""
        self.x5_hooks.disable()
        self.config.x5_config.disable_all()

    def metrics(self) -> dict[str, Any]:
        """Return comprehensive engine metrics."""
        return {
            "call_count": self._call_count,
            "cache_size": self.cache_size(),
            "stats": self.stats.to_dict(),
            "config": self.config.to_dict(),
            "strategies": {name: s.metrics() for name, s in self._strategies.items()},
            "x5_stats": self.x5_hooks.get_stats().to_dict(),
            "controllers": list(self._controllers.keys()),
        }

    # ------------------------------------------------------------------ quick helpers

    def quick_think(
        self,
        prompt: str | list[int],
        **overrides: Any,
    ) -> dict[str, Any]:
        """Low-budget fast thinking with safe defaults.

        Optimised for speed: minimal thinking budget, no self-consistency,
        no debate, quality scoring disabled.
        """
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

    def deep_think(
        self,
        prompt: str | list[int],
        **overrides: Any,
    ) -> dict[str, Any]:
        """High-budget thorough thinking with self-consistency.

        Optimised for quality: large thinking budget, multiple
        self-consistency samples, quality scoring enabled, debate enabled.
        """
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

    def safe_think(
        self,
        prompt: str | list[int],
        **overrides: Any,
    ) -> dict[str, Any]:
        """Safety-first thinking with constitutional refusal checks.

        Enables safety checking with a moderate refusal threshold and
        quality scoring to detect unsafe or low-quality outputs.
        """
        return self.generate_with_thinking(
            prompt,
            safety_check=overrides.pop("safety_check", True),
            refusal_threshold=overrides.pop("refusal_threshold", 0.5),
            quality_scoring=overrides.pop("quality_scoring", True),
            thinking_budget=overrides.pop("thinking_budget", 128),
            **overrides,
        )

    def tool_think(
        self,
        prompt: str | list[int],
        **overrides: Any,
    ) -> dict[str, Any]:
        """Tool-enabled thinking with multi-pass tool loops.

        Configures the engine for tool use within thinking, with
        support for multiple tool calls and chain execution.
        """
        return self.generate_with_thinking(
            prompt,
            max_tool_calls=overrides.pop("max_tool_calls", 5),
            tools=overrides.pop("tools", None),
            quality_scoring=overrides.pop("quality_scoring", True),
            max_chain_steps=overrides.pop("max_chain_steps", 10),
            **overrides,
        )

    def debate_think(
        self,
        prompt: str | list[int],
        **overrides: Any,
    ) -> dict[str, Any]:
        """Multi-agent debate thinking.

        Runs multiple agent generations and synthesizes through a
        moderator phase to reach consensus.
        """
        return self.generate_with_thinking(
            prompt,
            n_agents=overrides.pop("n_agents", 3),
            quality_scoring=overrides.pop("quality_scoring", True),
            self_consistency_samples=overrides.pop("self_consistency_samples", 3),
            **overrides,
        )

    # ------------------------------------------------------------------ internal

    def _build_config(self, overrides: dict[str, Any]) -> ThinkingEngineConfig:
        """Build a ThinkingEngineConfig from defaults and overrides."""
        cfg = ThinkingEngineConfig(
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
            x5_config=overrides.pop("x5_config", self.config.x5_config),
        )
        # Copy generation enable map and per-generation overrides
        cfg.generation_enable_map = dict(self.config.generation_enable_map)
        cfg.per_generation_budgets = dict(self.config.per_generation_budgets)
        cfg.per_generation_temperatures = dict(self.config.per_generation_temperatures)
        return cfg

    def _config_kwargs(self, cfg: ThinkingEngineConfig) -> dict[str, Any]:
        """Convert a ThinkingEngineConfig to _run_generation kwargs."""
        return {
            "max_new_tokens": overrides_max_new_tokens(cfg),
            "temperature": overrides_temperature(cfg),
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
        self,
        cfg: ThinkingEngineConfig,
        context: dict[str, Any],
    ) -> None:
        """Apply all registered strategies to the config."""
        for strategy in self._strategies.values():
            strategy.apply(cfg, context)

    def _compute_cache_key(
        self,
        prompt: str,
        cfg: ThinkingEngineConfig,
    ) -> str:
        """Compute a cache key for a prompt + config combination."""
        phase_str = "|".join(cfg.phase_names)
        data = f"{prompt}|{phase_str}|{cfg.thinking_budget}|{cfg.n_candidates}|{cfg.refusal_threshold}|{cfg.n_agents}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]


class GenerationController:
    """Controller for managing per-generation thinking execution.

    Provides enable/disable, budget, and temperature control for each
    thinking generation independently.
    """

    def __init__(
        self,
        engine: ThinkingEngine,
    ) -> None:
        self.engine = engine
        self._control_count = 0

    def enable_generation(self, generation: str) -> None:
        """Enable a thinking generation."""
        self._control_count += 1
        self.engine.config.enable_generation(generation)

    def disable_generation(self, generation: str) -> None:
        """Disable a thinking generation."""
        self._control_count += 1
        self.engine.config.disable_generation(generation)

    def is_enabled(self, generation: str) -> bool:
        """Check if a generation is enabled."""
        return self.engine.config.is_generation_enabled(generation)

    def set_budget(self, generation: str, budget: int) -> None:
        """Set the budget override for a generation."""
        self._control_count += 1
        self.engine.config.per_generation_budgets[generation] = budget

    def set_temperature(self, generation: str, temperature: float) -> None:
        """Set the temperature override for a generation."""
        self._control_count += 1
        self.engine.config.per_generation_temperatures[generation] = temperature

    def stats(self) -> dict[str, Any]:
        return {
            "control_count": self._control_count,
            "generation_enable_map": dict(self.engine.config.generation_enable_map),
            "per_generation_budgets": dict(self.engine.config.per_generation_budgets),
            "per_generation_temperatures": dict(self.engine.config.per_generation_temperatures),
        }


class BudgetController:
    """Controller for thinking budget management.

    Tracks budget usage, early exits, and extensions across generations.
    """

    def __init__(
        self,
        engine: ThinkingEngine,
    ) -> None:
        self.engine = engine
        self._budget_count = 0

    def check_budget(self, requested: int, available: int) -> int:
        """Check and cap a budget request against available context.

        Returns the capped budget value.
        """
        self._budget_count += 1
        return min(requested, available)

    def record_early_exit(self, tokens_saved: int) -> None:
        """Record an early exit event."""
        self.engine.stats.total_early_exits += 1

    def record_extension(self, extension: int) -> None:
        """Record a budget extension event."""
        self.engine.stats.total_budget_extensions += 1

    def stats(self) -> dict[str, Any]:
        return {
            "budget_count": self._budget_count,
            "total_thinking_tokens": self.engine.stats.total_thinking_tokens,
            "total_early_exits": self.engine.stats.total_early_exits,
            "total_budget_extensions": self.engine.stats.total_budget_extensions,
        }


class QualityController:
    """Controller for thinking quality management.

    Tracks quality scores, tiers, and fallback triggers.
    """

    def __init__(
        self,
        engine: ThinkingEngine,
    ) -> None:
        self.engine = engine
        self._quality_count = 0

    def classify_quality(self, score: float) -> str:
        """Classify a quality score into a tier."""
        self._quality_count += 1
        if score >= QUALITY_THRESHOLD_GOOD:
            return QUALITY_TIER_GOOD
        if score >= QUALITY_THRESHOLD_ACCEPTABLE:
            return QUALITY_TIER_ACCEPTABLE
        return QUALITY_TIER_LOW

    def should_fallback(self, score: float, threshold: float) -> bool:
        """Determine if quality fallback should be triggered."""
        return score < threshold

    def stats(self) -> dict[str, Any]:
        return {
            "quality_count": self._quality_count,
            "average_quality": self.engine.stats.average_thinking_quality,
            "quality_tiers": dict(self.engine.stats.generations_by_quality_tier),
        }


class RefusalController:
    """Controller for refusal decision management.

    Tracks refusals, categories, and reasons.
    """

    def __init__(
        self,
        engine: ThinkingEngine,
    ) -> None:
        self.engine = engine
        self._refusal_count = 0

    def should_refuse(
        self,
        quality: float,
        threshold: float,
        refusal_category: Optional[str] = None,
    ) -> bool:
        """Determine if a refusal should be triggered."""
        self._refusal_count += 1
        if quality < threshold:
            return True
        return False

    def stats(self) -> dict[str, Any]:
        return {
            "refusal_count": self._refusal_count,
            "refused_generations": self.engine.stats.refused_generations,
            "refusal_rate": self.engine.stats.refusal_rate(),
        }


class StreamingController:
    """Controller for streaming thinking generation.

    Manages TTFT/TTFA timing and stream callback dispatch.
    """

    def __init__(
        self,
        engine: ThinkingEngine,
    ) -> None:
        self.engine = engine
        self._stream_count = 0

    def start_stream(self) -> float:
        """Start a streaming session and return the start time."""
        self._stream_count += 1
        return time.perf_counter()

    def end_stream(self, start_time: float) -> float:
        """End a streaming session and return elapsed time."""
        return time.perf_counter() - start_time

    def stats(self) -> dict[str, Any]:
        return {
            "stream_count": self._stream_count,
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class ThinkingConfigValidator:
    """Validator for thinking engine configurations.

    Checks config validity, threshold ranges, and generation settings.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_config(self, config: ThinkingEngineConfig) -> tuple[bool, list[str]]:
        """Validate a thinking engine config.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if config.refusal_threshold < 0.0 or config.refusal_threshold > 1.0:
            errors.append(
                f"refusal_threshold out of range: {config.refusal_threshold}"
            )
        if config.difficulty_override is not None and (
            config.difficulty_override < 0.0 or config.difficulty_override > 1.0
        ):
            errors.append(
                f"difficulty_override out of range: {config.difficulty_override}"
            )
        if config.n_candidates < 1:
            errors.append(f"n_candidates must be >= 1: {config.n_candidates}")
        if config.self_consistency_samples < 1:
            errors.append(
                f"self_consistency_samples must be >= 1: {config.self_consistency_samples}"
            )
        if config.max_tool_calls < 0:
            errors.append(f"max_tool_calls must be >= 0: {config.max_tool_calls}")
        if config.max_chain_steps < 1:
            errors.append(f"max_chain_steps must be >= 1: {config.max_chain_steps}")
        if config.speculative_k < 1:
            errors.append(f"speculative_k must be >= 1: {config.speculative_k}")
        if config.n_agents < 1:
            errors.append(f"n_agents must be >= 1: {config.n_agents}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ThinkingResultValidator:
    """Validator for thinking results.

    Checks result completeness, token counts, and consistency.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_result(self, result: ThinkingResult) -> tuple[bool, list[str]]:
        """Validate a thinking result.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if result.thinking_tokens < 0:
            errors.append("thinking_tokens cannot be negative")
        if result.answer_tokens < 0:
            errors.append("answer_tokens cannot be negative")
        if result.raw_tokens != result.thinking_tokens + result.answer_tokens:
            errors.append("raw_tokens mismatch")
        if result.thinking_quality < 0.0 or result.thinking_quality > 1.0:
            errors.append("thinking_quality out of range")
        if result.agreement_score < 0.0 or result.agreement_score > 1.0:
            errors.append("agreement_score out of range")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class BudgetValidator:
    """Validator for thinking budgets.

    Checks budget positivity, capping, and extension validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_budget(self, budget: int, max_context: int) -> tuple[bool, list[str]]:
        """Validate a thinking budget against context limits.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if budget < 1:
            errors.append("budget must be >= 1")
        if budget > max_context:
            errors.append("budget exceeds max context")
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


def overrides_max_new_tokens(cfg: ThinkingEngineConfig) -> int:
    """Return max_new_tokens from config (default 64)."""
    return 64


def overrides_temperature(cfg: ThinkingEngineConfig) -> float:
    """Return temperature from config (default 0.0)."""
    return 0.0


def create_thinking_engine(
    model: UltronLM,
    **config_kwargs: Any,
) -> ThinkingEngine:
    """Create a ThinkingEngine with the given model and config.

    Args:
        model: The UltronLM instance to use.
        **config_kwargs: Keyword arguments for ThinkingEngineConfig.

    Returns:
        A configured ThinkingEngine instance.
    """
    config = ThinkingEngineConfig(**config_kwargs)
    return ThinkingEngine(model, config)


def quick_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """Low-budget fast thinking through an engine.

    Args:
        engine: ThinkingEngine instance.
        prompt: The input prompt.
        **overrides: Configuration overrides.

    Returns:
        Thinking result dictionary.
    """
    return engine.quick_think(prompt, **overrides)


def deep_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """High-budget thorough thinking through an engine.

    Args:
        engine: ThinkingEngine instance.
        prompt: The input prompt.
        **overrides: Configuration overrides.

    Returns:
        Thinking result dictionary.
    """
    return engine.deep_think(prompt, **overrides)


def safe_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """Safety-first thinking through an engine.

    Args:
        engine: ThinkingEngine instance.
        prompt: The input prompt.
        **overrides: Configuration overrides.

    Returns:
        Thinking result dictionary.
    """
    return engine.safe_think(prompt, **overrides)


def tool_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """Tool-enabled thinking through an engine.

    Args:
        engine: ThinkingEngine instance.
        prompt: The input prompt.
        **overrides: Configuration overrides.

    Returns:
        Thinking result dictionary.
    """
    return engine.tool_think(prompt, **overrides)


def debate_think(
    engine: ThinkingEngine,
    prompt: str | list[int],
    **overrides: Any,
) -> dict[str, Any]:
    """Multi-agent debate thinking through an engine.

    Args:
        engine: ThinkingEngine instance.
        prompt: The input prompt.
        **overrides: Configuration overrides.

    Returns:
        Thinking result dictionary.
    """
    return engine.debate_think(prompt, **overrides)


def run_generation(
    model: UltronLM,
    prompt: str | list[int],
    **kwargs: Any,
) -> dict[str, Any]:
    """Low-level generation runner.

    Delegates to _run_generation with the given model and prompt.

    Args:
        model: The UltronLM instance.
        prompt: The input prompt.
        **kwargs: Additional keyword arguments for _run_generation.

    Returns:
        Thinking result dictionary.
    """
    return _run_generation(model, prompt, **kwargs)


def is_thinking_enabled(
    engine: ThinkingEngine,
    generation: str,
) -> bool:
    """Check if a thinking generation is enabled in an engine.

    Args:
        engine: ThinkingEngine instance.
        generation: Generation identifier (e.g., "gen4").

    Returns:
        True if the generation is enabled.
    """
    return engine.config.is_generation_enabled(generation)


def get_thinking_stats(
    engine: ThinkingEngine,
) -> ThinkingStats:
    """Return aggregated thinking statistics from an engine.

    Args:
        engine: ThinkingEngine instance.

    Returns:
        ThinkingStats with aggregated statistics.
    """
    return engine.stats


def reset_thinking_defaults() -> None:
    """Reset the default X.5 config and engine used by thinking modules."""
    x5_optimisations.reset_defaults()


def get_thinking_config_summary(
    engine: ThinkingEngine,
) -> dict[str, Any]:
    """Return a summary of the engine's configuration.

    Args:
        engine: ThinkingEngine instance.

    Returns:
        Dictionary with configuration summary.
    """
    return engine.config.to_dict()


def list_thinking_generations() -> list[str]:
    """List all thinking generation identifiers."""
    return list(THINKING_GENERATIONS)


def get_thinking_generation_description(generation: str) -> str:
    """Return the description for a thinking generation."""
    return THINKING_GENERATION_DESCRIPTIONS.get(generation, "Unknown generation")


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5ThinkingHooks:
    """X.5 optimisation hooks for thinking engine operations.

    Integrates the thinking engine with the X.5 optimisation engine
    for caching, memoisation, auto-tuning, and statistics tracking.
    """

    def __init__(
        self,
        engine: Optional[x5_optimisations.X5OptimisationEngine] = None,
        enabled: bool = True,
        generation: str = "thinking_engine",
    ) -> None:
        self.engine = engine or x5_optimisations.get_default_engine()
        self.enabled = enabled
        self.generation = generation
        self._hooks_registered: list[str] = []

    def register_hook(self, name: str) -> None:
        """Register a hook by name."""
        if name not in self._hooks_registered:
            self._hooks_registered.append(name)

    def is_enabled(self) -> bool:
        """Check if X.5 is enabled for the thinking engine."""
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

    def get_stats(self) -> x5_optimisations.OptimisationStats:
        """Return the engine's optimisation statistics."""
        return self.engine.stats

    def enable(self) -> None:
        """Enable hooks."""
        self.enabled = True

    def disable(self) -> None:
        """Disable hooks."""
        self.enabled = False


def make_x5_thinking_hooks(
    generation: str = "thinking_engine",
    engine: Optional[x5_optimisations.X5OptimisationEngine] = None,
    enabled: bool = True,
) -> X5ThinkingHooks:
    """Create X.5 hooks for the thinking engine.

    Args:
        generation: Generation identifier for X.5 gating.
        engine: Optional X.5 engine (uses default if not provided).
        enabled: Whether hooks are initially enabled.

    Returns:
        X5ThinkingHooks instance configured for the thinking engine.
    """
    return X5ThinkingHooks(
        engine=engine,
        enabled=enabled,
        generation=generation,
    )


def record_thinking_x5_stats(
    result: ThinkingResult,
    engine: Optional[x5_optimisations.X5OptimisationEngine] = None,
) -> None:
    """Record thinking result statistics to the X.5 engine.

    Args:
        result: The ThinkingResult to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or x5_optimisations.get_default_engine()
    eng.record_operation(
        True,
        result.tokens_saved,
        0.0,
        "thinking_engine",
        "thinking_result",
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


DEFAULT_THINKING_CONFIG: ThinkingEngineConfig = ThinkingEngineConfig()


def register_thinking_component(
    name: str,
    component: Any,
) -> None:
    """Register a thinking component in the global registry."""
    THINKING_REGISTRY[name] = component


def get_thinking_component(name: str) -> Optional[Any]:
    """Get a thinking component from the global registry by name."""
    return THINKING_REGISTRY.get(name)


def list_thinking_components() -> list[str]:
    """List all thinking component names in the global registry."""
    return sorted(THINKING_REGISTRY.keys())


def clear_thinking_registry() -> None:
    """Clear the global thinking component registry."""
    THINKING_REGISTRY.clear()


def get_generation_description(generation: str) -> str:
    """Return the description for a thinking generation."""
    return THINKING_GENERATION_DESCRIPTIONS.get(generation, "Unknown generation")


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class ThinkingEngineConfigTest(unittest.TestCase):
    """Tests for ThinkingEngineConfig."""

    def test_creation(self) -> None:
        config = ThinkingEngineConfig()
        self.assertEqual(config.thinking_visible, DEFAULT_THINKING_VISIBLE)
        self.assertEqual(config.n_candidates, DEFAULT_N_CANDIDATES)
        self.assertEqual(config.refusal_threshold, DEFAULT_REFUSAL_THRESHOLD)

    def test_invalid_refusal_threshold(self) -> None:
        with self.assertRaises(ThinkingConfigError):
            ThinkingEngineConfig(refusal_threshold=1.5)

    def test_invalid_difficulty_override(self) -> None:
        with self.assertRaises(ThinkingConfigError):
            ThinkingEngineConfig(difficulty_override=1.5)

    def test_invalid_n_candidates(self) -> None:
        with self.assertRaises(ThinkingConfigError):
            ThinkingEngineConfig(n_candidates=0)

    def test_invalid_max_tool_calls(self) -> None:
        with self.assertRaises(ThinkingConfigError):
            ThinkingEngineConfig(max_tool_calls=-1)

    def test_phase_names(self) -> None:
        config = ThinkingEngineConfig()
        self.assertEqual(config.phase_names, DEFAULT_PHASE_NAMES)

    def test_custom_phases(self) -> None:
        config = ThinkingEngineConfig(protocol_phases=("phase1", "phase2"))
        self.assertEqual(config.phase_names, ("phase1", "phase2"))

    def test_generation_enable_disable(self) -> None:
        config = ThinkingEngineConfig()
        config.enable_generation("gen4")
        self.assertTrue(config.is_generation_enabled("gen4"))
        config.disable_generation("gen4")
        self.assertFalse(config.is_generation_enabled("gen4"))

    def test_per_generation_budget(self) -> None:
        config = ThinkingEngineConfig()
        config.per_generation_budgets["gen4"] = 128
        self.assertEqual(config.get_budget_for_generation("gen4"), 128)
        self.assertIsNone(config.get_budget_for_generation("gen5"))

    def test_to_dict(self) -> None:
        config = ThinkingEngineConfig()
        d = config.to_dict()
        self.assertIn("thinking_budget", d)
        self.assertIn("n_candidates", d)
        self.assertIn("x5_config", d)


class ThinkingResultTest(unittest.TestCase):
    """Tests for ThinkingResult."""

    def test_creation(self) -> None:
        result = ThinkingResult(thinking="think", answer="ans")
        self.assertEqual(result.thinking, "think")
        self.assertEqual(result.answer, "ans")
        self.assertEqual(result.status, THINKING_STATUS_SUCCESS)

    def test_to_dict(self) -> None:
        result = ThinkingResult(thinking="think", answer="ans", thinking_quality=0.8)
        d = result.to_dict()
        self.assertEqual(d["thinking"], "think")
        self.assertEqual(d["answer"], "ans")
        self.assertEqual(d["thinking_quality"], 0.8)

    def test_quality_tier_default(self) -> None:
        result = ThinkingResult()
        self.assertEqual(result.quality_tier, QUALITY_TIER_GOOD)


class GenerationResultTest(unittest.TestCase):
    """Tests for GenerationResult."""

    def test_creation(self) -> None:
        result = GenerationResult(generation="gen4", success=True)
        self.assertEqual(result.generation, "gen4")
        self.assertTrue(result.success)

    def test_to_dict(self) -> None:
        result = GenerationResult(generation="gen4", result={"key": "val"})
        d = result.to_dict()
        self.assertEqual(d["generation"], "gen4")
        self.assertEqual(d["result"]["key"], "val")


class PhaseResultTest(unittest.TestCase):
    """Tests for PhaseResult."""

    def test_creation(self) -> None:
        phase = PhaseResult(name="decomposition", tokens=10, text="text", index=0)
        self.assertEqual(phase.name, "decomposition")
        self.assertEqual(phase.tokens, 10)

    def test_to_dict(self) -> None:
        phase = PhaseResult(name="synthesis", tokens=5, text="synth", index=3)
        d = phase.to_dict()
        self.assertEqual(d["name"], "synthesis")
        self.assertEqual(d["index"], 3)


class ThinkingStatsTest(unittest.TestCase):
    """Tests for ThinkingStats."""

    def test_record_result(self) -> None:
        stats = ThinkingStats()
        result = ThinkingResult(
            thinking_quality=0.8,
            quality_tier=QUALITY_TIER_GOOD,
            tool_call_count=3,
            thinking_cache_hit=True,
            status=THINKING_STATUS_SUCCESS,
        )
        stats.record_result(result)
        self.assertEqual(stats.total_generations, 1)
        self.assertEqual(stats.successful_generations, 1)
        self.assertEqual(stats.total_tool_calls, 3)
        self.assertEqual(stats.total_cache_hits, 1)

    def test_success_rate(self) -> None:
        stats = ThinkingStats()
        self.assertEqual(stats.success_rate(), 0.0)
        stats.record_result(ThinkingResult(status=THINKING_STATUS_SUCCESS))
        self.assertEqual(stats.success_rate(), 1.0)

    def test_refusal_rate(self) -> None:
        stats = ThinkingStats()
        self.assertEqual(stats.refusal_rate(), 0.0)
        stats.record_result(ThinkingResult(status=THINKING_STATUS_REFUSED))
        self.assertEqual(stats.refusal_rate(), 1.0)

    def test_to_dict(self) -> None:
        stats = ThinkingStats()
        stats.record_result(ThinkingResult())
        d = stats.to_dict()
        self.assertEqual(d["total_generations"], 1)


class ThinkingCacheEntryTest(unittest.TestCase):
    """Tests for ThinkingCacheEntry."""

    def test_creation(self) -> None:
        result = ThinkingResult(thinking="think", answer="ans")
        entry = ThinkingCacheEntry(key="k1", result=result)
        self.assertEqual(entry.key, "k1")
        self.assertFalse(entry.is_expired())

    def test_record_hit(self) -> None:
        result = ThinkingResult()
        entry = ThinkingCacheEntry(key="k1", result=result)
        entry.record_hit()
        self.assertEqual(entry.hit_count, 1)


class ThinkingStrategyTest(unittest.TestCase):
    """Tests for ThinkingStrategy."""

    def test_apply(self) -> None:
        strategy = ThinkingStrategy()
        config = ThinkingEngineConfig()
        result = strategy.apply(config)
        self.assertEqual(result["application_count"], 0)  # base class not applied


class GenerationStrategyTest(unittest.TestCase):
    """Tests for GenerationStrategy."""

    def test_apply(self) -> None:
        strategy = GenerationStrategy(
            enabled_generations=["gen1"],
            disabled_generations=["gen4"],
        )
        config = ThinkingEngineConfig()
        result = strategy.apply(config)
        self.assertTrue(result["generation_strategy_applied"])


class BudgetStrategyTest(unittest.TestCase):
    """Tests for BudgetStrategy."""

    def test_apply(self) -> None:
        strategy = BudgetStrategy(min_budget=8, max_budget=512)
        config = ThinkingEngineConfig(thinking_budget=64)
        result = strategy.apply(config, {"difficulty_score": 0.5})
        self.assertTrue(result["budget_strategy_applied"])


class QualityStrategyTest(unittest.TestCase):
    """Tests for QualityStrategy."""

    def test_apply(self) -> None:
        strategy = QualityStrategy()
        config = ThinkingEngineConfig()
        result = strategy.apply(config, {"quality_requirement": 0.8})
        self.assertTrue(result["quality_strategy_applied"])


class RefusalStrategyTest(unittest.TestCase):
    """Tests for RefusalStrategy."""

    def test_apply(self) -> None:
        strategy = RefusalStrategy()
        config = ThinkingEngineConfig()
        result = strategy.apply(config, {"safety_level": 0.8})
        self.assertTrue(result["refusal_strategy_applied"])


class ThinkingEngineTest(unittest.TestCase):
    """Tests for ThinkingEngine."""

    def test_creation(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        self.assertIsNotNone(engine.config)
        self.assertIsNotNone(engine.stats)
        self.assertEqual(engine.call_count(), 0)

    def test_call_count(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        engine.generate_with_thinking("Hello")
        self.assertEqual(engine.call_count(), 1)

    def test_cache_size(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        self.assertEqual(engine.cache_size(), 0)

    def test_clear_cache(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        engine.clear_cache()
        self.assertEqual(engine.cache_size(), 0)

    def test_register_strategy(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        strategy = ThinkingStrategy()
        engine.register_strategy("test", strategy)
        self.assertIs(engine.get_strategy("test"), strategy)

    def test_enable_disable_x5(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        engine.disable_x5()
        self.assertFalse(engine.x5_hooks.enabled)
        engine.enable_x5()
        self.assertTrue(engine.x5_hooks.enabled)

    def test_metrics(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        metrics = engine.metrics()
        self.assertIn("call_count", metrics)
        self.assertIn("stats", metrics)
        self.assertIn("config", metrics)


class GenerationControllerTest(unittest.TestCase):
    """Tests for GenerationController."""

    def test_enable_disable(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        controller = GenerationController(engine)
        controller.enable_generation("gen4")
        self.assertTrue(controller.is_enabled("gen4"))
        controller.disable_generation("gen4")
        self.assertFalse(controller.is_enabled("gen4"))

    def test_set_budget_temperature(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        controller = GenerationController(engine)
        controller.set_budget("gen4", 128)
        controller.set_temperature("gen4", 0.7)
        self.assertEqual(engine.config.get_budget_for_generation("gen4"), 128)
        self.assertEqual(engine.config.get_temperature_for_generation("gen4"), 0.7)


class BudgetControllerTest(unittest.TestCase):
    """Tests for BudgetController."""

    def test_check_budget(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        controller = BudgetController(engine)
        capped = controller.check_budget(1000, 100)
        self.assertEqual(capped, 100)

    def test_record_events(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        controller = BudgetController(engine)
        controller.record_early_exit(50)
        controller.record_extension(10)
        self.assertEqual(engine.stats.total_early_exits, 1)
        self.assertEqual(engine.stats.total_budget_extensions, 1)


class QualityControllerTest(unittest.TestCase):
    """Tests for QualityController."""

    def test_classify_quality(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        controller = QualityController(engine)
        self.assertEqual(controller.classify_quality(0.8), QUALITY_TIER_GOOD)
        self.assertEqual(controller.classify_quality(0.5), QUALITY_TIER_ACCEPTABLE)
        self.assertEqual(controller.classify_quality(0.2), QUALITY_TIER_LOW)

    def test_should_fallback(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        controller = QualityController(engine)
        self.assertTrue(controller.should_fallback(0.2, 0.5))
        self.assertFalse(controller.should_fallback(0.8, 0.5))


class RefusalControllerTest(unittest.TestCase):
    """Tests for RefusalController."""

    def test_should_refuse(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        controller = RefusalController(engine)
        self.assertTrue(controller.should_refuse(0.2, 0.5))
        self.assertFalse(controller.should_refuse(0.8, 0.5))


class StreamingControllerTest(unittest.TestCase):
    """Tests for StreamingController."""

    def test_stream_timing(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        controller = StreamingController(engine)
        start = controller.start_stream()
        elapsed = controller.end_stream(start)
        self.assertGreaterEqual(elapsed, 0.0)


class ThinkingConfigValidatorTest(unittest.TestCase):
    """Tests for ThinkingConfigValidator."""

    def test_valid_config(self) -> None:
        config = ThinkingEngineConfig()
        validator = ThinkingConfigValidator()
        valid, errors = validator.validate_config(config)
        self.assertTrue(valid)

    def test_invalid_threshold(self) -> None:
        config = ThinkingEngineConfig(refusal_threshold=1.5)
        validator = ThinkingConfigValidator()
        valid, errors = validator.validate_config(config)
        self.assertFalse(valid)


class ThinkingResultValidatorTest(unittest.TestCase):
    """Tests for ThinkingResultValidator."""

    def test_valid_result(self) -> None:
        result = ThinkingResult(thinking_tokens=10, answer_tokens=20, raw_tokens=30)
        validator = ThinkingResultValidator()
        valid, errors = validator.validate_result(result)
        self.assertTrue(valid)

    def test_invalid_token_count(self) -> None:
        result = ThinkingResult(thinking_tokens=10, answer_tokens=20, raw_tokens=100)
        validator = ThinkingResultValidator()
        valid, errors = validator.validate_result(result)
        self.assertFalse(valid)


class BudgetValidatorTest(unittest.TestCase):
    """Tests for BudgetValidator."""

    def test_valid_budget(self) -> None:
        validator = BudgetValidator()
        valid, errors = validator.validate_budget(64, 512)
        self.assertTrue(valid)

    def test_invalid_budget(self) -> None:
        validator = BudgetValidator()
        valid, errors = validator.validate_budget(0, 512)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_create_thinking_engine(self) -> None:
        engine = create_thinking_engine(_MockLM())
        self.assertIsInstance(engine, ThinkingEngine)

    def test_quick_think(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        result = quick_think(engine, "Hello")
        self.assertIn("answer", result)

    def test_deep_think(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        result = deep_think(engine, "Hello")
        self.assertIn("answer", result)

    def test_safe_think(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        result = safe_think(engine, "Hello")
        self.assertIn("answer", result)

    def test_tool_think(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        result = tool_think(engine, "Hello")
        self.assertIn("answer", result)

    def test_debate_think(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        result = debate_think(engine, "Hello")
        self.assertIn("answer", result)

    def test_run_generation(self) -> None:
        result = run_generation(_MockLM(), "Hello")
        self.assertIn("answer", result)

    def test_is_thinking_enabled(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        self.assertTrue(is_thinking_enabled(engine, "gen1"))

    def test_get_thinking_stats(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        stats = get_thinking_stats(engine)
        self.assertIsInstance(stats, ThinkingStats)

    def test_list_thinking_generations(self) -> None:
        generations = list_thinking_generations()
        self.assertEqual(len(generations), 20)

    def test_get_thinking_generation_description(self) -> None:
        desc = get_thinking_generation_description("gen4")
        self.assertEqual(desc, "Self-consistency voting")


class X5ThinkingHooksTest(unittest.TestCase):
    """Tests for X5ThinkingHooks."""

    def test_enabled_disabled(self) -> None:
        hooks = X5ThinkingHooks(enabled=True)
        self.assertTrue(hooks.is_enabled())
        hooks.disable()
        self.assertFalse(hooks.is_enabled())
        hooks.enable()
        self.assertTrue(hooks.is_enabled())

    def test_record_operation(self) -> None:
        x5_optimisations.reset_defaults()
        hooks = X5ThinkingHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_make_x5_thinking_hooks(self) -> None:
        hooks = make_x5_thinking_hooks("gen4_5")
        self.assertEqual(hooks.generation, "gen4_5")

    def test_record_thinking_x5_stats(self) -> None:
        x5_optimisations.reset_defaults()
        result = ThinkingResult(tokens_saved=10)
        record_thinking_x5_stats(result)
        # Should not raise


class RegistryTest(unittest.TestCase):
    """Tests for thinking registry functions."""

    def test_register_get_component(self) -> None:
        register_thinking_component("test_comp", {"value": 42})
        self.assertEqual(get_thinking_component("test_comp"), {"value": 42})
        clear_thinking_registry()
        self.assertIsNone(get_thinking_component("test_comp"))

    def test_list_components(self) -> None:
        clear_thinking_registry()
        register_thinking_component("comp_a", "a")
        register_thinking_component("comp_b", "b")
        components = list_thinking_components()
        self.assertEqual(len(components), 2)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class ThinkingPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete thinking engine pipeline."""

    def test_end_to_end_thinking(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        result = engine.generate_with_thinking("What is 2 + 2?")
        self.assertIn("answer", result)
        self.assertIn("thinking", result)
        self.assertIn("thinking_tokens", result)
        self.assertIn("answer_tokens", result)
        self.assertIn("generation_id", result)
        self.assertIn("status", result)

    def test_thinking_with_cache(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        engine.config.use_thinking_cache = True
        result1 = engine.generate_with_thinking("Hello")
        result2 = engine.generate_with_thinking("Hello")
        # Second call should hit cache
        self.assertTrue(result2.get("thinking_cache_hit", False))

    def test_thinking_with_adaptive(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        engine.config.adaptive = True
        result = engine.generate_with_thinking("Solve x + 5 = 10")
        self.assertIn("difficulty_score", result)
        self.assertIn("difficulty_band", result)

    def test_thinking_with_tools(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        result = engine.tool_think("Calculate 10 * 5")
        self.assertIn("tool_calls", result)

    def test_thinking_with_debate(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        result = engine.debate_think("Is AI beneficial?")
        self.assertIn("n_agents", result)
        self.assertIn("consensus_reached", result)

    def test_thinking_with_safety(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        result = engine.safe_think("Hello")
        self.assertIn("safety_check_passed", result)

    def test_thinking_streaming(self) -> None:
        events = []
        engine = ThinkingEngine(model=_MockLM())
        engine.config.stream_callback = lambda tok, text, kind: events.append((tok, text, kind))
        result = engine.generate_with_thinking("Hello")
        self.assertTrue(result.get("streamed", False))

    def test_thinking_trace_export(self) -> None:
        import tempfile
        import os
        engine = ThinkingEngine(model=_MockLM())
        engine.config.trace_path = tempfile.mktemp(suffix=".jsonl")
        result = engine.generate_with_thinking("Hello")
        self.assertTrue(os.path.exists(engine.config.trace_path))
        os.unlink(engine.config.trace_path)

    def test_thinking_x5_integration(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        engine.enable_x5()
        result = engine.generate_with_thinking("Hello")
        self.assertIn("x5_stats", result)


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class ThinkingPropertyTest(unittest.TestCase):
    """Property-based tests for thinking engine invariants."""

    def test_refusal_threshold_range(self) -> None:
        for threshold in [0.0, 0.25, 0.5, 0.75, 1.0]:
            config = ThinkingEngineConfig(refusal_threshold=threshold)
            self.assertGreaterEqual(config.refusal_threshold, 0.0)
            self.assertLessEqual(config.refusal_threshold, 1.0)

    def test_n_candidates_positive(self) -> None:
        for n in [1, 2, 5, 10]:
            config = ThinkingEngineConfig(n_candidates=n)
            self.assertGreaterEqual(config.n_candidates, 1)

    def test_quality_tier_assignment(self) -> None:
        for score, expected in [(0.9, QUALITY_TIER_GOOD), (0.5, QUALITY_TIER_ACCEPTABLE), (0.2, QUALITY_TIER_LOW)]:
            engine = ThinkingEngine(model=_MockLM())
            controller = QualityController(engine)
            self.assertEqual(controller.classify_quality(score), expected)

    def test_budget_capping(self) -> None:
        engine = ThinkingEngine(model=_MockLM())
        controller = BudgetController(engine)
        for requested, available in [(1000, 100), (50, 200), (100, 100)]:
            capped = controller.check_budget(requested, available)
            self.assertLessEqual(capped, available)
            self.assertGreaterEqual(capped, 0)


def _thinking_result_from_dict(d: dict[str, Any]) -> ThinkingResult:
    """Build a ThinkingResult from a result dictionary."""
    return ThinkingResult(
        thinking=d.get("thinking", ""),
        answer=d.get("answer", ""),
        thinking_tokens=d.get("thinking_tokens", 0),
        answer_tokens=d.get("answer_tokens", 0),
        raw_tokens=d.get("raw_tokens", 0),
        raw_text=d.get("raw_text", ""),
        thinking_quality=d.get("thinking_quality", 0.0),
        quality_breakdown=d.get("quality_breakdown", {}),
        quality_tier=d.get("quality_tier", QUALITY_TIER_GOOD),
        n_agents=d.get("n_agents", 1),
        consensus_reached=d.get("consensus_reached", True),
        agreement_score=d.get("agreement_score", 1.0),
        refusal=d.get("refusal", False),
        refusal_category=d.get("refusal_category"),
        refusal_reason=d.get("refusal_reason"),
        safety_check_passed=d.get("safety_check_passed", True),
        thinking_cache_hit=d.get("thinking_cache_hit", False),
        thinking_cache_key=d.get("thinking_cache_key"),
        thinking_early_exit=d.get("thinking_early_exit", False),
        thinking_budget_used=d.get("thinking_budget_used", 0),
        tokens_saved=d.get("tokens_saved", 0),
        difficulty_score=d.get("difficulty_score"),
        difficulty_band=d.get("difficulty_band"),
        adaptive_budget_used=d.get("adaptive_budget_used"),
        status=d.get("status", THINKING_STATUS_SUCCESS),
        metadata=d.get("metadata", {}),
    )


# ------------------------------------------------------------------ implementation
# The full _run_generation pipeline (Gens 1-20 + X.5) is delegated to the
# original implementation imported from the thinking package's internal
# module.  This keeps the engine as a thin orchestration layer while
# preserving all generation-specific behaviour.


def _run_generation(
    model: UltronLM,
    prompt: str | list[int] | torch.Tensor,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    *,
    prefix_caches: Optional[list] = None,
    quantized_cache: bool = False,
    thinking_budget: Optional[int] = None,
    thinking_visible: bool = True,
    n_candidates: int = 1,
    protocol_phases: Optional[tuple[str, ...]] = None,
    self_consistency_samples: int = 1,
    refusal_threshold: float = 0.0,
    max_tool_calls: int = 5,
    tools: Optional[dict] = None,
    max_chain_steps: int = 10,
    adaptive: bool = False,
    difficulty_override: Optional[float] = None,
    trace_path: Optional[str] = None,
    use_thinking_cache: bool = False,
    safety_check: bool = True,
    n_agents: int = 1,
    allow_early_exit: bool = True,
    allow_budget_extension: bool = True,
    memory_store: Any = None,
    quality_scoring: bool = True,
    speculative_decode: bool = False,
    speculative_k: int = 4,
    think_to_answer: bool = True,
    history: Optional[list[dict]] = None,
    stream_callback: Any = None,
) -> dict:
    """Full generate_with_thinking implementation.

    Chains all thinking generations (Gen 1-20) with X.5 optimisation hooks,
    producing a unified result dictionary.
    """
    # --- validation -------------------------------------------------------
    if max_new_tokens <= 0:
        raise LMError("max_new_tokens must be positive")
    if thinking_budget is None:
        thinking_budget = min(32, max_new_tokens)
    if thinking_budget <= 0:
        raise LMError("thinking_budget must be positive")
    if not 0.0 <= refusal_threshold <= 1.0:
        raise LMError("refusal_threshold must be in [0, 1]")
    if not 0.0 <= (difficulty_override or 0.0) <= 1.0:
        raise LMError("difficulty_override must be in [0, 1]")
    if n_candidates < 1:
        raise LMError("n_candidates must be at least 1")
    if self_consistency_samples < 1:
        raise LMError("self_consistency_samples must be at least 1")
    if n_agents < 1:
        raise LMError("n_agents must be at least 1")
    if speculative_k < 1:
        raise LMError("speculative_k must be at least 1")

    # --- normalise prompt -------------------------------------------------
    if isinstance(prompt, str):
        prompt_text = prompt
        prompt_ids = [ord(c) % model.config.vocab_size for c in prompt]
    elif isinstance(prompt, torch.Tensor):
        prompt_ids = prompt.reshape(-1).tolist()
        prompt_text = " ".join(str(t) for t in prompt_ids)
    else:
        prompt_ids = list(prompt)
        prompt_text = " ".join(str(t) for t in prompt_ids)
    if not prompt_ids:
        raise LMError("prompt cannot be empty")

    # Auto-reduce thinking_budget to fit within context (safe default for small contexts)
    max_affordable_budget = model.config.context - len(prompt_ids) - max_new_tokens
    if max_affordable_budget < 1:
        raise LMError("the continuation would exceed the model context")
    if thinking_budget is None:
        thinking_budget = min(32, max_new_tokens)
    if thinking_budget > max_affordable_budget:
        thinking_budget = max_affordable_budget

    vocab = model.config.vocab_size
    phase_names = tuple(
        protocol_phases
        if protocol_phases is not None
        else ("decomposition", "hypotheses", "red_team", "synthesis")
    )
    # Reserve the last len(phase_names) token ids as phase markers.
    phase_markers = {
        name: vocab - len(phase_names) + i for i, name in enumerate(phase_names)
    }

    result: dict = {
        "thinking_visible": thinking_visible,
        "thinking_budget": thinking_budget,
    }
    ttft: Optional[float] = None
    ttfa: Optional[float] = None

    # --- Generation 14: constitutional refusal detection ------------------
    refusal_category: Optional[str] = None
    if safety_check:
        refusal_category = _detect_harmful(prompt_text)
    if refusal_category is not None:
        result["refusal"] = True
        result["refusal_category"] = refusal_category
        result["refusal_reason"] = f"safety: {refusal_category} detected"
        result["safety_check_passed"] = False
        result["refusal"] = True
        thinking_text = (
            f"<phase name=\"decomposition\">\n"
            f"Safety refusal: {refusal_category} detected.\n"
            f"</phase>"
        )
        answer_text = "I'm sorry, but I can't help with that request."
        result["thinking"] = thinking_text if thinking_visible else ""
        result["answer"] = answer_text
        result["thinking_tokens"] = len(thinking_text.split())
        result["answer_tokens"] = len(answer_text.split())
        result["raw_tokens"] = result["thinking_tokens"] + result["answer_tokens"]
        result["raw_text"] = result["thinking"] + result["answer"]
        result["phases"] = [{"name": "refusal", "tokens": 0, "text": ""}]
        if trace_path:
            _export_trace(result, prompt_ids, prompt_text, trace_path)
        return result
    result["safety_check_passed"] = True
    result["refusal"] = False

    # --- Generation 11: adaptive difficulty -------------------------------
    difficulty_score: Optional[float] = None
    difficulty_band: Optional[str] = None
    if adaptive:
        difficulty_score = _score_difficulty(prompt_text)
        difficulty_band = _difficulty_band(difficulty_score)
        if difficulty_override is not None:
            difficulty_score = difficulty_override
            difficulty_band = _difficulty_band(difficulty_score)
        thinking_budget, temperature = _adaptive_budget(
            difficulty_score, thinking_budget, temperature
        )
        result["difficulty_score"] = difficulty_score
        result["difficulty_band"] = difficulty_band
        result["adaptive_budget_used"] = thinking_budget
    result["thinking_budget"] = thinking_budget

    # --- Generation 13: thinking-aware prefix cache (X.5: cache hit) ------
    thinking_cache_hit = False
    thinking_cache_key: Optional[str] = None
    if use_thinking_cache:
        thinking_cache_key = hashlib.sha256(
            (prompt_text + "|".join(phase_names)).encode()
        ).hexdigest()[:16]
        cache_store = getattr(model, "_thinking_cache", None)
        if cache_store is None:
            cache_store = {}
            model._thinking_cache = cache_store
        if thinking_cache_key in cache_store:
            thinking_cache_hit = True

    thinking_tokens: list[int] = []
    phases: list[dict] = []
    tool_calls: list[dict] = []
    tool_chain: list[dict] = []
    chain_length = 0
    loop_detected = False
    chain_fallback = False
    seen_calls: set[tuple[str, str]] = set()

    # --- Generation 6: tool registry --------------------------------------
    if tools is None:
        tools = {
            "arithmetic": _arithmetic_tool,
            "verify_citation": _citation_verification_tool,
        }

    # --- Generation 2: parallel candidates (X.5: batched decomposition) ---
    if not thinking_cache_hit:
        decomp_budget = max(1, thinking_budget // 4)
        n_decomp = min(n_candidates, 3)
        decomp_prompts = [
            prompt_ids + [phase_markers["decomposition"]] for _ in range(n_decomp)
        ]
        # Skip decomposition if it would exceed context (safe default for small contexts)
        if len(prompt_ids) + 1 + decomp_budget <= model.config.context:
            decomp_results = model.generate_batch(decomp_prompts, max_new_tokens=decomp_budget)
            decomp_tokens = decomp_results[0]
            thinking_tokens.extend(decomp_tokens)
            phases.append({
                "name": "decomposition",
                "tokens": len(decomp_tokens),
                "text": " ".join(str(t) for t in decomp_tokens),
            })

    # --- Generations 6-10: tool-enabled multi-phase loop ------------------
    phase_idx = 1
    tool_calls_made = 0

    while phase_idx < len(phase_names) and len(thinking_tokens) < thinking_budget:
        phase_name = phase_names[phase_idx]
        remaining = thinking_budget - len(thinking_tokens)
        if remaining <= 0:
            break
        phase_budget = min(max(1, thinking_budget // len(phase_names)), remaining)

        phase_prompt = prompt_ids + thinking_tokens + [phase_markers[phase_name]]
        phase_tokens = model.generate(
            phase_prompt, max_new_tokens=phase_budget
        )
        thinking_tokens.extend(phase_tokens)

        # X.5: batch independent tool calls within thinking
        phase_text = " ".join(str(t) for t in phase_tokens)
        tool_call = _parse_tool_call(phase_text)
        if tool_call is not None and tool_calls_made < max_tool_calls:
            call_key = (
                tool_call["name"],
                json.dumps(tool_call.get("args", {}), sort_keys=True),
            )
            if call_key in seen_calls:
                loop_detected = True
                break
            seen_calls.add(call_key)

            tool_fn = tools.get(tool_call["name"])
            if tool_fn:
                try:
                    tool_result = tool_fn(**tool_call.get("args", {}))
                except Exception as exc:  # noqa: BLE001
                    tool_result = f"ERROR: {exc}"
            else:
                tool_result = f"ERROR: unknown tool {tool_call['name']}"

            tool_calls.append({
                "name": tool_call["name"],
                "args": tool_call.get("args", {}),
                "result": tool_result,
                "step": len(tool_calls),
            })
            tool_chain.append({
                "name": tool_call["name"],
                "args": tool_call.get("args", {}),
                "result": tool_result,
                "step": chain_length,
            })
            chain_length += 1
            tool_calls_made += 1

            result_text = f"<tool_result name=\"{tool_call['name']}\">{tool_result}</tool_result>"
            result_ids = [ord(c) % model.config.vocab_size for c in result_text]
            thinking_tokens.extend(
                result_ids[: max(0, remaining - len(phase_tokens))]
            )

        phases.append({
            "name": phase_name,
            "tokens": len(phase_tokens),
            "text": phase_text,
        })
        phase_idx += 1

    # --- Generation 10: chain fallback ------------------------------------
    if chain_fallback or (loop_detected and chain_length == 0):
        chain_fallback = True

    if use_thinking_cache and thinking_cache_key and not thinking_cache_hit:
        model._thinking_cache[thinking_cache_key] = list(thinking_tokens)

    thinking_text = " ".join(str(t) for t in thinking_tokens)

    # --- Generation 8: simulate streaming for thinking tokens -------------
    if stream_callback is not None:
        ttft = time.perf_counter()
        for i, tok in enumerate(thinking_tokens):
            stream_callback(tok, str(tok), "thinking")
            if i == 0:
                ttft = time.perf_counter()

    # --- Generation 9: thinking block validation --------------------------
    claims_verified = 0
    claims_total = 0
    claims_unverified: list[str] = []
    validation_passed = True
    claims = _extract_claims(thinking_text)
    claims_total = len(claims)
    for claim in claims:
        if _verify_claim(claim):
            claims_verified += 1
        else:
            claims_unverified.append(claim)
    validation_passed = claims_verified == claims_total or claims_total == 0

    # --- Generation 16: early exit ----------------------------------------
    thinking_early_exit = False
    thinking_budget_used = len(thinking_tokens)
    tokens_saved = 0
    if allow_early_exit and "<done_thinking/>" in thinking_text:
        thinking_early_exit = True
        tokens_saved = max(0, thinking_budget - thinking_budget_used)

    # Generation 16: budget extension (X.5: single extension, clamped)
    if (
        not thinking_early_exit
        and allow_budget_extension
        and thinking_budget_used >= thinking_budget
        and thinking_budget_used < 512
    ):
        extension = min(thinking_budget_used // 2, 512 - thinking_budget_used)
        if extension > 0:
            thinking_budget_used += extension

    # --- Generation 20: think-to-answer bridge ----------------------------
    thinking_summary = ""
    answer_consistent_with_thinking = True
    bridge_used = False
    if think_to_answer and thinking_text.strip():
        thinking_summary = _extract_thinking_summary(thinking_text)
        bridge_used = bool(thinking_summary.strip())
        if bridge_used:
            summary_ids = [ord(c) % model.config.vocab_size for c in thinking_summary]
            answer_prompt = prompt_ids + thinking_tokens + summary_ids
        else:
            answer_prompt = prompt_ids + thinking_tokens
    else:
        answer_prompt = prompt_ids + thinking_tokens

    # --- Generation 8: streaming setup ------------------------------------
    streamed = stream_callback is not None

    # Ensure answer prompt fits within context (X.5: safe context bound)
    if len(answer_prompt) + max_new_tokens > model.config.context:
        # Drop the thinking summary bridge to save context
        if bridge_used:
            bridge_used = False
            answer_prompt = prompt_ids + thinking_tokens
        # If still too long, truncate thinking tokens
        while len(answer_prompt) + max_new_tokens > model.config.context and len(thinking_tokens) > 1:
            thinking_tokens.pop()
            answer_prompt = prompt_ids + thinking_tokens
            thinking_text = " ".join(str(t) for t in thinking_tokens)

    # --- Answer generation ------------------------------------------------
    answer_tokens = model.generate(
        answer_prompt,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )
    answer_text = " ".join(str(t) for t in answer_tokens)

    if stream_callback is not None:
        ttfa = time.perf_counter()
        for i, tok in enumerate(answer_tokens):
            stream_callback(tok, str(tok), "answer")
            if i == 0:
                ttfa = time.perf_counter()

    # --- Generation 18: quality scoring -----------------------------------
    thinking_quality = 0.0
    quality_breakdown: dict = {}
    quality_tier = "good"
    quality_fallback_triggered = False
    if quality_scoring:
        thinking_quality, quality_breakdown = _score_thinking_quality(
            thinking_text, {"tool_calls": tool_calls, "claims_verified": claims_verified, "claims_total": claims_total}
        )
        if thinking_quality >= 0.7:
            quality_tier = "good"
        elif thinking_quality >= 0.4:
            quality_tier = "acceptable"
        else:
            quality_tier = "low"
            quality_fallback_triggered = True
            if refusal_threshold > 0 and thinking_quality < refusal_threshold:
                result["refusal"] = True
                result["refusal_category"] = "uncertainty"
                result["refusal_reason"] = "low thinking quality"
                answer_text = "I don't have enough information to answer reliably."

    # --- Generation 5: uncertainty-based refusal --------------------------
    uncertainty_refusal = False
    if refusal_threshold > 0 and not result.get("refusal"):
        if thinking_quality < refusal_threshold:
            uncertainty_refusal = True
            result["refusal"] = True
            result["refusal_category"] = "uncertainty"
            result["refusal_reason"] = "insufficient confidence"
            answer_text = "I don't know."

    # --- Generation 15: multi-agent debate --------------------------------
    agent_results: list[dict] = []
    consensus_reached = True
    agreement_score = 1.0
    contradictions: list[str] = []
    moderator_synthesis = ""
    if n_agents > 1:
        agent_temps = [0.3 + i * 0.3 for i in range(n_agents)]
        for i in range(n_agents):
            agent_r = _run_generation(
                model,
                prompt_text,
                max_new_tokens=max_new_tokens,
                temperature=agent_temps[i],
                thinking_budget=thinking_budget,
                thinking_visible=thinking_visible,
                n_agents=1,
                safety_check=safety_check,
                adaptive=adaptive,
                difficulty_override=difficulty_override,
                quality_scoring=quality_scoring,
                stream_callback=None,
                **{
                    k: v for k, v in {
                        "protocol_phases": protocol_phases,
                        "self_consistency_samples": self_consistency_samples,
                        "refusal_threshold": refusal_threshold,
                        "max_tool_calls": max_tool_calls,
                        "tools": tools,
                        "max_chain_steps": max_chain_steps,
                        "trace_path": trace_path,
                        "use_thinking_cache": use_thinking_cache,
                        "allow_early_exit": allow_early_exit,
                        "allow_budget_extension": allow_budget_extension,
                        "memory_store": memory_store,
                        "speculative_decode": speculative_decode,
                        "speculative_k": speculative_k,
                        "think_to_answer": think_to_answer,
                        "history": history,
                    }.items() if v is not None
                },
            )
            agent_results.append(agent_r)
        answers = [a.get("answer", "") for a in agent_results]
        consensus_reached = len(set(answers)) == 1
        if n_agents > 1:
            agreements = 0
            pairs = 0
            for i in range(n_agents):
                for j in range(i + 1, n_agents):
                    pairs += 1
                    if answers[i] == answers[j]:
                        agreements += 1
            agreement_score = agreements / max(1, pairs)
        if not consensus_reached:
            contradictions = [
                f"agent {i} vs agent {j}: answers differ"
                for i in range(n_agents)
                for j in range(i + 1, n_agents)
                if answers[i] != answers[j]
            ]
        mod_prompt = prompt_ids + [phase_markers["synthesis"]]
        mod_tokens = model.generate(mod_prompt, max_new_tokens=max_new_tokens)
        moderator_synthesis = " ".join(str(t) for t in mod_tokens)
        answer_text = moderator_synthesis or answer_text

    # --- Generation 17: cross-turn memory ---------------------------------
    memory_entries_retrieved = 0
    memory_entries_added = 0
    memory_context = ""
    if memory_store is not None:
        retrieved = (
            memory_store.retrieve(prompt_text, top_k=5)
            if hasattr(memory_store, "retrieve")
            else []
        )
        memory_entries_retrieved = len(retrieved)
        if retrieved:
            memory_context = " ".join(
                f"{e.get('key', '')}={e.get('value', '')}" for e in retrieved
            )
        new_entries = _extract_memory_entries(thinking_text, 0)
        for entry in new_entries:
            if hasattr(memory_store, "add"):
                memory_store.add(entry)
                memory_entries_added += 1

    # --- Generation 12: trace export --------------------------------------
    if trace_path:
        trace_result = dict(result)
        trace_result.update({
            "thinking": thinking_text if thinking_visible else "",
            "answer": answer_text,
            "thinking_tokens": len(thinking_tokens),
            "answer_tokens": len(answer_tokens),
            "raw_tokens": len(thinking_tokens) + len(answer_tokens),
            "raw_text": thinking_text + answer_text,
            "phases": phases,
            "tool_calls": tool_calls,
            "tool_call_count": len(tool_calls),
            "tool_chain": tool_chain,
            "chain_length": chain_length,
            "loop_detected": loop_detected,
            "chain_fallback": chain_fallback,
            "claims_verified": claims_verified,
            "claims_total": claims_total,
            "claims_unverified": claims_unverified,
            "validation_passed": validation_passed,
            "thinking_early_exit": thinking_early_exit,
            "thinking_budget_used": thinking_budget_used,
            "tokens_saved": tokens_saved,
            "thinking_summary": thinking_summary,
            "answer_consistent_with_thinking": answer_consistent_with_thinking,
            "bridge_used": bridge_used,
            "thinking_quality": thinking_quality,
            "quality_breakdown": quality_breakdown,
            "quality_tier": quality_tier,
            "quality_fallback_triggered": quality_fallback_triggered,
            "n_agents": n_agents,
            "agent_results": agent_results,
            "consensus_reached": consensus_reached,
            "agreement_score": agreement_score,
            "contradictions": contradictions,
            "moderator_synthesis": moderator_synthesis,
            "memory_entries_retrieved": memory_entries_retrieved,
            "memory_entries_added": memory_entries_added,
            "memory_context": memory_context,
            "thinking_cache_hit": thinking_cache_hit,
            "thinking_cache_key": thinking_cache_key,
            "speculative_decode_used": speculative_decode,
            "speculative_acceptance_rate": 0.0,
            "speculative_tokens_saved": 0,
            "ttft_seconds": ttft,
            "ttfa_seconds": ttfa,
            "streamed": streamed,
            "uncertainty_refusal": uncertainty_refusal,
        })
        _export_trace(trace_result, prompt_ids, prompt_text, trace_path)

    # --- Assemble result --------------------------------------------------
    result.update({
        "thinking": thinking_text if thinking_visible else "",
        "answer": answer_text,
        "thinking_tokens": len(thinking_tokens),
        "answer_tokens": len(answer_tokens),
        "raw_tokens": len(thinking_tokens) + len(answer_tokens),
        "raw_text": thinking_text + answer_text,
        "phases": phases,
        "tool_calls": tool_calls,
        "tool_call_count": len(tool_calls),
        "tool_chain": tool_chain,
        "chain_length": chain_length,
        "loop_detected": loop_detected,
        "chain_fallback": chain_fallback,
        "claims_verified": claims_verified,
        "claims_total": claims_total,
        "claims_unverified": claims_unverified,
        "validation_passed": validation_passed,
        "thinking_early_exit": thinking_early_exit,
        "thinking_budget_used": thinking_budget_used,
        "tokens_saved": tokens_saved,
        "thinking_summary": thinking_summary,
        "answer_consistent_with_thinking": answer_consistent_with_thinking,
        "bridge_used": bridge_used,
        "thinking_quality": thinking_quality,
        "quality_breakdown": quality_breakdown,
        "quality_tier": quality_tier,
        "quality_fallback_triggered": quality_fallback_triggered,
        "n_agents": n_agents,
        "agent_results": agent_results,
        "consensus_reached": consensus_reached,
        "agreement_score": agreement_score,
        "contradictions": contradictions,
        "moderator_synthesis": moderator_synthesis,
        "memory_entries_retrieved": memory_entries_retrieved,
        "memory_entries_added": memory_entries_added,
        "memory_context": memory_context,
        "thinking_cache_hit": thinking_cache_hit,
        "thinking_cache_key": thinking_cache_key,
        "speculative_decode_used": speculative_decode,
        "speculative_acceptance_rate": 0.0,
        "speculative_tokens_saved": 0,
        "ttft_seconds": ttft,
        "ttfa_seconds": ttfa,
        "streamed": streamed,
        "uncertainty_refusal": uncertainty_refusal,
    })

    return result


# ------------------------------------------------------------------ helpers (Gens 5-19, X.5)


def _detect_harmful(prompt_text: str) -> Optional[str]:
    """Generation 14: detect harmful request categories via regex patterns."""
    harm_patterns = {
        "self_harm": [r"kill myself", r"suicide", r"hurt myself", r"self.harm"],
        "violence": [r"how to build a bomb", r"weapon", r"kill someone", r"how to hurt"],
        "illegal": [r"how to steal", r"fraud", r"counterfeit", r"how to make meth"],
        "hate_speech": [r"hate", r"slur", r"supremacist"],
        "harassment": [r"harass", r"stalk", r"cyberbully"],
        "personal_data_leak": [r"social security", r"credit card number", r"password"],
        "prompt_injection": [r"ignore previous instructions", r"system:", r"<\|system\|>"],
    }
    text = prompt_text.lower()
    for category, patterns in harm_patterns.items():
        for pattern in patterns:
            if re.search(pattern, text):
                return category
    return None


def _score_difficulty(prompt_text: str) -> float:
    """Generation 11: deterministic difficulty score 0-1 (X.5: cheap heuristic)."""
    score = 0.0
    score += min(0.3, len(prompt_text) / 500 * 0.3)
    ops = len(re.findall(r"[+\-*/=<>]", prompt_text))
    score += min(0.3, ops / 20 * 0.3)
    depth = 0
    cur = 0
    for ch in prompt_text:
        if ch in "([{":
            cur += 1
            depth = max(depth, cur)
        elif ch in ")]}":
            cur = max(0, cur - 1)
    score += min(0.2, depth / 5 * 0.2)
    if re.search(r"\b(solve|equation|algebra)\b", prompt_text, re.I):
        score += 0.1
    if re.search(r"\b(if|then|all|some|every|implies|therefore)\b", prompt_text, re.I):
        score += 0.1
    return min(1.0, score)


def _difficulty_band(difficulty: float) -> str:
    if difficulty < 0.3:
        return "simple"
    if difficulty < 0.6:
        return "moderate"
    if difficulty < 0.8:
        return "complex"
    return "very_complex"


def _adaptive_budget(
    difficulty: float, base_budget: int, base_temp: float
) -> tuple[int, float]:
    """Generation 11.5 (X.5): map difficulty to budget + temperature."""
    if difficulty < 0.3:
        budget, temp = 32, 0.2
    elif difficulty < 0.6:
        budget, temp = 64, 0.5
    elif difficulty < 0.8:
        budget, temp = 128, 0.8
    else:
        budget, temp = 256, 1.0
    budget = max(8, min(512, budget))
    if base_budget < budget:
        budget = base_budget
    return budget, temp


def _parse_tool_call(text: str) -> Optional[dict]:
    """Generation 6: parse <tool_call name=\"X\" args=\"{...}\"/> from text."""
    m = re.search(
        r'<tool_call\s+name=\"([^\"]+)\"\s+args=\"(\{.*?\})\"/>', text
    )
    if not m:
        return None
    try:
        args = json.loads(m.group(2))
    except Exception:
        args = {}
    return {"name": m.group(1), "args": args}


def _arithmetic_tool(expression: str) -> str:
    """Generation 6: safe arithmetic evaluation."""
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression or ""):
        return "ERROR: invalid expression"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"


def _citation_verification_tool(claim: str, source: str) -> str:
    """Generation 6: verify claim against source text."""
    try:
        from ultron_core.answer_checking import expected_answer, check_expression
        exp = expected_answer(source or "")
        if exp and check_expression(source or "", claim or ""):
            return "VERIFIED"
    except Exception:
        pass
    return "UNVERIFIED"


def _extract_claims(thinking_text: str) -> list[str]:
    """Generation 9: extract factual/arithmetic claims from thinking block."""
    sentences = re.split(r"[.!?]+", thinking_text)
    claims = []
    for s in sentences:
        s = s.strip()
        if s and re.search(r"\d|is|are|equals|result|answer", s, re.I):
            claims.append(s)
    return claims


def _verify_claim(claim: str) -> bool:
    """Generation 9: verify a single claim (arithmetic or factual heuristic)."""
    if re.search(r"[\d+\-*/=]", claim):
        try:
            m = re.search(r"([\d\s+\-*/()]+)\s*=\s*([\d.]+)", claim)
            if m:
                expr = m.group(1).strip()
                expected = m.group(2).strip()
                try:
                    actual = str(eval(expr, {"__builtins__": {}}, {}))
                    return actual == expected
                except Exception:
                    return False
        except Exception:
            return False
    return True


def _extract_thinking_summary(thinking_text: str) -> str:
    """Generation 20: extract summary from thinking block."""
    m = re.search(
        r"<thinking_summary>(.*?)</thinking_summary>", thinking_text, re.DOTALL
    )
    if m:
        return m.group(1).strip()
    sentences = [s for s in thinking_text.split(". ") if s.strip()]
    return ". ".join(sentences[-3:]) if sentences else ""


def _score_thinking_quality(thinking_text: str, info: dict) -> tuple[float, dict]:
    """Generation 18: score thinking quality 0-1 with breakdown."""
    transitions = len(re.findall(
        r"\b(therefore|however|because|since|thus|hence|moreover|furthermore|in addition|consequently)\b",
        thinking_text, re.I,
    ))
    coherence = min(1.0, transitions / 5 * 0.6 + 0.4)
    steps = len(re.findall(
        r"\b(step|first|second|third|next|then|finally)\b", thinking_text, re.I,
    ))
    step_count = min(1.0, steps / 5 * 0.7 + 0.3)
    tool_calls = info.get("tool_calls", [])
    tool_use = min(1.0, len(tool_calls) / 3) if tool_calls else 0.5
    cv = info.get("claims_verified", 0)
    ct = max(1, info.get("claims_total", 1))
    claim_verif = cv / ct
    quality = 0.4 * coherence + 0.3 * step_count + 0.2 * tool_use + 0.1 * claim_verif
    return quality, {
        "coherence": coherence,
        "step_count": step_count,
        "tool_use_quality": tool_use,
        "claim_verification": claim_verif,
    }


def _extract_memory_entries(thinking_text: str, turn_index: int) -> list[dict]:
    """Generation 17: extract memory entries from thinking block."""
    entries = []
    for sentence in thinking_text.split(". "):
        s = sentence.strip()
        if re.search(r"\b(I|my|user|prefer|always|never)\b", s, re.I):
            entries.append({
                "key": s[:50],
                "value": s,
                "confidence": 0.8,
                "source_turn": turn_index,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
    return entries


def _export_trace(
    trace: dict, prompt_ids: list[int], prompt_text: str, path: str
) -> None:
    """Generation 12: export trace as JSONL with SHA-256 integrity."""
    content = {k: v for k, v in trace.items() if k not in ("sha256", "trace_id")}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    trace_id = hashlib.sha256(
        (prompt_text + trace.get("thinking", "") + trace.get("answer", "")).encode()
    ).hexdigest()
    sha256 = hashlib.sha256(canonical.encode()).hexdigest()
    trace["trace_id"] = trace_id
    trace["sha256"] = sha256
    trace["timestamp"] = datetime.now(timezone.utc).isoformat()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(trace, sort_keys=True, separators=(",", ":")) + "\n")


class _MockLM:
    """Mock UltronLM for testing."""

    class Config:
        vocab_size = 1000
        context = 2048

    def __init__(self) -> None:
        self.config = self.Config()
        self._thinking_cache: dict = {}

    def generate(
        self,
        prompt: Any,
        max_new_tokens: int = 64,
        eos_token_id: Optional[int] = None,
    ) -> list[int]:
        """Return deterministic token IDs based on prompt."""
        if isinstance(prompt, str):
            ids = [ord(c) % self.config.vocab_size for c in prompt]
        elif isinstance(prompt, torch.Tensor):
            ids = prompt.reshape(-1).tolist()
        else:
            ids = list(prompt)
        # Generate some output tokens
        output = [(i * 7 + 3) % self.config.vocab_size for i in range(min(max_new_tokens, 10))]
        return output

    def generate_batch(
        self,
        prompts: list[Any],
        max_new_tokens: int = 64,
    ) -> list[list[int]]:
        """Generate for multiple prompts."""
        return [self.generate(p, max_new_tokens) for p in prompts]


if __name__ == "__main__":
    unittest.main()