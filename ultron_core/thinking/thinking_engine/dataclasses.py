"""
Data structures for the thinking engine.

This module defines all core data classes used by the thinking engine:

* ``ThinkingEngineConfig`` — configuration with validation, builder pattern,
  serialisation, and per-generation overrides.
* ``ThinkingResult`` — unified generation result with computed properties,
  quality tiers, refusal tracking, and cache metadata.
* ``GenerationResult`` — per-generation module result.
* ``PhaseResult`` — single protocol phase result.
* ``ThinkingStats`` — aggregated statistics with rates and histograms.
* ``ThinkingCacheEntry`` — cache entry with TTL, hit tracking, and eviction
  support.

Every dataclass provides:

* Full type hints and docstrings on every field.
* ``__post_init__`` validation raising ``ThinkingConfigError`` or
  ``ThinkingResultError`` on invalid values.
* ``to_dict()`` / ``from_dict()`` for JSON round-tripping.
* ``__eq__`` / ``__hash__`` / ``__str__`` / ``__repr__``.
* ``clone()`` for deep copies.
* Builder/factory class methods for common configurations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import uuid
from typing import Any, Optional

from ultron_core.thinking.thinking_engine.constants import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_N_AGENTS,
    DEFAULT_N_CANDIDATES,
    DEFAULT_REFUSAL_THRESHOLD,
    DEFAULT_SELF_CONSISTENCY_SAMPLES,
    DEFAULT_SPECULATIVE_K,
    DEFAULT_THINKING_BUDGET,
    DEFAULT_THINKING_VISIBLE,
    DEFAULT_MAX_TOOL_CALLS,
    MAX_N_AGENTS,
    MAX_N_CANDIDATES,
    MAX_SELF_CONSISTENCY_SAMPLES,
    MAX_THINKING_BUDGET,
    MIN_N_AGENTS,
    MIN_N_CANDIDATES,
    MIN_SELF_CONSISTENCY_SAMPLES,
    MIN_THINKING_BUDGET,
    QUALITY_TIER_ACCEPTABLE,
    QUALITY_TIER_GOOD,
    QUALITY_TIER_LOW,
    QUALITY_THRESHOLD_ACCEPTABLE,
    QUALITY_THRESHOLD_GOOD,
    THINKING_STATUS_ERROR,
    THINKING_STATUS_PARTIAL,
    THINKING_STATUS_REFUSED,
    THINKING_STATUS_SUCCESS,
    CACHE_TTL_SECONDS_DEFAULT,
)
from ultron_core.thinking.thinking_engine.exceptions import (
    ThinkingConfigError,
    ThinkingResultError,
)

__all__ = [
    "ThinkingEngineConfig",
    "ThinkingResult",
    "GenerationResult",
    "PhaseResult",
    "ThinkingStats",
    "ThinkingCacheEntry",
]

# ============================================================================
# Section 1 — ThinkingEngineConfig
# ============================================================================


@dataclass
class ThinkingEngineConfig:
    """Configuration for the thinking engine.

    All fields have safe defaults.  Validation runs in ``__post_init__`` and
    raises :class:`ThinkingConfigError` on invalid values.

    Attributes:
        thinking_budget: Maximum thinking tokens (None = engine default).
        thinking_visible: Whether to return visible thinking text.
        n_candidates: Number of parallel candidates.
        protocol_phases: Ordered phase names; None uses defaults.
        self_consistency_samples: Number of consistency samples.
        refusal_threshold: Quality threshold below which to refuse (0-1).
        max_tool_calls: Maximum tool calls allowed.
        tools: Optional tool registry mapping name -> callable.
        max_chain_steps: Maximum reasoning chain steps.
        adaptive: Whether to adapt budget to prompt difficulty.
        difficulty_override: Manual difficulty override (0-1).
        trace_path: Optional JSONL trace file path.
        use_thinking_cache: Whether to cache thinking results.
        safety_check: Whether to run safety detection on prompts.
        n_agents: Number of agents for debate/coordination.
        allow_early_exit: Whether early-exit markers are honoured.
        allow_budget_extension: Whether budget can auto-extend.
        memory_store: Optional memory store object with retrieve()/add().
        quality_scoring: Whether to score thinking quality.
        speculative_decode: Whether to use speculative decoding.
        speculative_k: Number of speculative draft tokens.
        think_to_answer: Whether to bridge thinking into the answer prompt.
        history: Optional conversation history.
        stream_callback: Optional streaming callback.
        generation_enable_map: Per-generation enable/disable map.
        per_generation_budgets: Per-generation thinking budgets.
        per_generation_temperatures: Per-generation temperatures.
    """

    thinking_budget: Optional[int] = None
    thinking_visible: bool = DEFAULT_THINKING_VISIBLE
    n_candidates: int = DEFAULT_N_CANDIDATES
    protocol_phases: Optional[tuple[str, ...]] = None
    self_consistency_samples: int = DEFAULT_SELF_CONSISTENCY_SAMPLES
    refusal_threshold: float = DEFAULT_REFUSAL_THRESHOLD
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    tools: Optional[dict[str, Any]] = None
    max_chain_steps: int = 10
    adaptive: bool = False
    difficulty_override: Optional[float] = None
    trace_path: Optional[str] = None
    use_thinking_cache: bool = False
    safety_check: bool = True
    n_agents: int = DEFAULT_N_AGENTS
    allow_early_exit: bool = True
    allow_budget_extension: bool = True
    memory_store: Any = None
    quality_scoring: bool = True
    speculative_decode: bool = False
    speculative_k: int = DEFAULT_SPECULATIVE_K
    think_to_answer: bool = True
    history: Optional[list[dict[str, Any]]] = None
    stream_callback: Any = None
    generation_enable_map: dict[str, bool] = field(default_factory=dict)
    per_generation_budgets: dict[str, int] = field(default_factory=dict)
    per_generation_temperatures: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.refusal_threshold < 0.0 or self.refusal_threshold > 1.0:
            raise ThinkingConfigError(
                f"refusal_threshold must be in [0, 1], got {self.refusal_threshold}",
                field="refusal_threshold",
                value=self.refusal_threshold,
            )
        if self.difficulty_override is not None and (
            self.difficulty_override < 0.0 or self.difficulty_override > 1.0
        ):
            raise ThinkingConfigError(
                f"difficulty_override must be in [0, 1], "
                f"got {self.difficulty_override}",
                field="difficulty_override",
                value=self.difficulty_override,
            )
        if self.n_candidates < MIN_N_CANDIDATES:
            raise ThinkingConfigError(
                f"n_candidates must be at least {MIN_N_CANDIDATES}, "
                f"got {self.n_candidates}",
                field="n_candidates",
                value=self.n_candidates,
            )
        if self.n_candidates > MAX_N_CANDIDATES:
            raise ThinkingConfigError(
                f"n_candidates must be at most {MAX_N_CANDIDATES}, "
                f"got {self.n_candidates}",
                field="n_candidates",
                value=self.n_candidates,
            )
        if self.self_consistency_samples < MIN_SELF_CONSISTENCY_SAMPLES:
            raise ThinkingConfigError(
                f"self_consistency_samples must be at least "
                f"{MIN_SELF_CONSISTENCY_SAMPLES}, "
                f"got {self.self_consistency_samples}",
                field="self_consistency_samples",
                value=self.self_consistency_samples,
            )
        if self.self_consistency_samples > MAX_SELF_CONSISTENCY_SAMPLES:
            raise ThinkingConfigError(
                f"self_consistency_samples must be at most "
                f"{MAX_SELF_CONSISTENCY_SAMPLES}, "
                f"got {self.self_consistency_samples}",
                field="self_consistency_samples",
                value=self.self_consistency_samples,
            )
        if self.max_tool_calls < 0:
            raise ThinkingConfigError(
                f"max_tool_calls must be non-negative, "
                f"got {self.max_tool_calls}",
                field="max_tool_calls",
                value=self.max_tool_calls,
            )
        if self.max_chain_steps < 1:
            raise ThinkingConfigError(
                f"max_chain_steps must be at least 1, "
                f"got {self.max_chain_steps}",
                field="max_chain_steps",
                value=self.max_chain_steps,
            )
        if self.speculative_k < 1:
            raise ThinkingConfigError(
                f"speculative_k must be at least 1, got {self.speculative_k}",
                field="speculative_k",
                value=self.speculative_k,
            )
        if self.n_agents < MIN_N_AGENTS:
            raise ThinkingConfigError(
                f"n_agents must be at least {MIN_N_AGENTS}, got {self.n_agents}",
                field="n_agents",
                value=self.n_agents,
            )
        if self.n_agents > MAX_N_AGENTS:
            raise ThinkingConfigError(
                f"n_agents must be at most {MAX_N_AGENTS}, got {self.n_agents}",
                field="n_agents",
                value=self.n_agents,
            )
        if self.thinking_budget is not None:
            if self.thinking_budget < MIN_THINKING_BUDGET:
                raise ThinkingConfigError(
                    f"thinking_budget must be at least {MIN_THINKING_BUDGET}, "
                    f"got {self.thinking_budget}",
                    field="thinking_budget",
                    value=self.thinking_budget,
                )
            if self.thinking_budget > MAX_THINKING_BUDGET:
                raise ThinkingConfigError(
                    f"thinking_budget must be at most {MAX_THINKING_BUDGET}, "
                    f"got {self.thinking_budget}",
                    field="thinking_budget",
                    value=self.thinking_budget,
                )

    @property
    def phase_names(self) -> tuple[str, ...]:
        """Return the active phase names (custom or defaults)."""
        from ultron_core.thinking.thinking_engine.constants import DEFAULT_PHASE_NAMES

        if self.protocol_phases is not None:
            return self.protocol_phases
        return DEFAULT_PHASE_NAMES

    def is_generation_enabled(self, generation: str) -> bool:
        """Return whether a named generation is enabled."""
        return self.generation_enable_map.get(generation, True)

    def enable_generation(self, generation: str) -> None:
        """Enable a named generation."""
        self.generation_enable_map[generation] = True

    def disable_generation(self, generation: str) -> None:
        """Disable a named generation."""
        self.generation_enable_map[generation] = False

    def get_budget_for_generation(self, generation: str) -> Optional[int]:
        """Return the per-generation budget for ``generation``, if set."""
        return self.per_generation_budgets.get(generation)

    def get_temperature_for_generation(self, generation: str) -> Optional[float]:
        """Return the per-generation temperature for ``generation``, if set."""
        return self.per_generation_temperatures.get(generation)

    def set_budget_for_generation(self, generation: str, budget: int) -> None:
        """Set the per-generation thinking budget."""
        if budget < 1:
            raise ThinkingConfigError(
                f"generation budget must be >= 1, got {budget}",
                field="per_generation_budgets",
                value=budget,
            )
        self.per_generation_budgets[generation] = budget

    def set_temperature_for_generation(self, generation: str, temperature: float) -> None:
        """Set the per-generation temperature."""
        if not 0.0 <= temperature <= 2.0:
            raise ThinkingConfigError(
                f"temperature must be in [0, 2], got {temperature}",
                field="per_generation_temperatures",
                value=temperature,
            )
        self.per_generation_temperatures[generation] = temperature

    def to_dict(self) -> dict[str, Any]:
        """Serialise configuration to a JSON-serialisable dictionary."""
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
            "tools": None if self.tools is None else dict(self.tools),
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
            "history": None if self.history is None else list(self.history),
            "generation_enable_map": dict(self.generation_enable_map),
            "per_generation_budgets": dict(self.per_generation_budgets),
            "per_generation_temperatures": dict(self.per_generation_temperatures),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEngineConfig":
        """Deserialise configuration from a dictionary."""
        pp = data.get("protocol_phases")
        protocol_phases: Optional[tuple[str, ...]] = None
        if pp is not None:
            protocol_phases = tuple(pp)
        hs = data.get("history")
        history: Optional[list[dict[str, Any]]] = None
        if hs is not None:
            history = list(hs)
        return cls(
            thinking_budget=data.get("thinking_budget"),
            thinking_visible=data.get("thinking_visible", DEFAULT_THINKING_VISIBLE),
            n_candidates=data.get("n_candidates", DEFAULT_N_CANDIDATES),
            protocol_phases=protocol_phases,
            self_consistency_samples=data.get(
                "self_consistency_samples", DEFAULT_SELF_CONSISTENCY_SAMPLES
            ),
            refusal_threshold=data.get("refusal_threshold", DEFAULT_REFUSAL_THRESHOLD),
            max_tool_calls=data.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS),
            tools=data.get("tools"),
            max_chain_steps=data.get("max_chain_steps", 10),
            adaptive=data.get("adaptive", False),
            difficulty_override=data.get("difficulty_override"),
            trace_path=data.get("trace_path"),
            use_thinking_cache=data.get("use_thinking_cache", False),
            safety_check=data.get("safety_check", True),
            n_agents=data.get("n_agents", DEFAULT_N_AGENTS),
            allow_early_exit=data.get("allow_early_exit", True),
            allow_budget_extension=data.get("allow_budget_extension", True),
            memory_store=None,
            quality_scoring=data.get("quality_scoring", True),
            speculative_decode=data.get("speculative_decode", False),
            speculative_k=data.get("speculative_k", DEFAULT_SPECULATIVE_K),
            think_to_answer=data.get("think_to_answer", True),
            history=history,
            stream_callback=None,
            generation_enable_map=dict(data.get("generation_enable_map", {})),
            per_generation_budgets=dict(data.get("per_generation_budgets", {})),
            per_generation_temperatures=dict(
                data.get("per_generation_temperatures", {})
            ),
        )

    def clone(self) -> "ThinkingEngineConfig":
        """Return a deep copy of this configuration."""
        return ThinkingEngineConfig.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEngineConfig):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(
            (
                self.thinking_budget,
                self.thinking_visible,
                self.n_candidates,
                self.protocol_phases,
                self.self_consistency_samples,
                self.refusal_threshold,
                self.max_tool_calls,
                self.max_chain_steps,
                self.adaptive,
                self.difficulty_override,
                self.trace_path,
                self.use_thinking_cache,
                self.safety_check,
                self.n_agents,
                self.allow_early_exit,
                self.allow_budget_extension,
                self.quality_scoring,
                self.speculative_decode,
                self.speculative_k,
                self.think_to_answer,
                tuple(sorted(self.generation_enable_map.items())),
                tuple(sorted(self.per_generation_budgets.items())),
                tuple(sorted(self.per_generation_temperatures.items())),
            )
        )

    def __str__(self) -> str:
        return (
            f"ThinkingEngineConfig(budget={self.thinking_budget}, "
            f"visible={self.thinking_visible}, candidates={self.n_candidates}, "
            f"agents={self.n_agents}, samples={self.self_consistency_samples}, "
            f"refusal_threshold={self.refusal_threshold})"
        )

    def __repr__(self) -> str:
        return self.__str__()

    # ------------------------------------------------------------------
    # Builder pattern
    # ------------------------------------------------------------------

    @classmethod
    def quick_defaults(cls) -> "ThinkingEngineConfig":
        """Return a configuration optimised for fast, low-cost generation."""
        return cls(
            thinking_budget=32,
            max_new_tokens=64,
            adaptive=True,
            quality_scoring=False,
            safety_check=True,
            n_agents=1,
            self_consistency_samples=1,
        )

    @classmethod
    def deep_defaults(cls) -> "ThinkingEngineConfig":
        """Return a configuration optimised for thorough, high-quality generation."""
        return cls(
            thinking_budget=256,
            max_new_tokens=128,
            adaptive=True,
            quality_scoring=True,
            safety_check=True,
            n_agents=3,
            self_consistency_samples=5,
            allow_budget_extension=True,
        )

    @classmethod
    def safe_defaults(cls) -> "ThinkingEngineConfig":
        """Return a configuration with strict safety and quality checks."""
        return cls(
            thinking_budget=128,
            max_new_tokens=64,
            adaptive=False,
            quality_scoring=True,
            safety_check=True,
            refusal_threshold=0.5,
            n_agents=1,
            self_consistency_samples=3,
        )


# ============================================================================
# Section 2 — ThinkingResult
# ============================================================================


@dataclass
class ThinkingResult:
    """Result of a thinking engine generation.

    Every field documents what it represents and how it is computed.
    Computed properties expose derived state such as quality tier and
    whether the result was refused.

    Attributes:
        thinking: Visible thinking text (empty if thinking_visible=False).
        answer: Final answer text.
        thinking_tokens: Number of tokens used for thinking.
        answer_tokens: Number of tokens used for the answer.
        raw_tokens: Total raw tokens (thinking + answer).
        raw_text: Concatenated thinking + answer text.
        phases: Per-phase results (list of dicts).
        tool_calls: Per-tool-call records.
        tool_call_count: Number of tool calls made.
        tool_chain: Tool chain execution history.
        chain_length: Length of the tool chain.
        loop_detected: Whether a tool-call loop was detected.
        chain_fallback: Whether chain-of-thought fell back.
        claims_verified: Number of verified claims.
        claims_total: Total number of claims extracted.
        claims_unverified: List of unverified claim strings.
        validation_passed: Whether all validations passed.
        thinking_early_exit: Whether thinking exited early.
        thinking_budget_used: Actual thinking budget consumed.
        tokens_saved: Tokens saved by early exit or refusal.
        thinking_summary: Extracted summary of thinking.
        answer_consistent_with_thinking: Whether answer matches thinking.
        bridge_used: Whether a thinking-to-answer bridge was used.
        thinking_quality: Quality score (0-1).
        quality_breakdown: Per-component quality scores.
        quality_tier: "good", "acceptable", or "low".
        quality_fallback_triggered: Whether quality fallback activated.
        n_agents: Number of agents used.
        agent_results: Per-agent results (multi-agent only).
        consensus_reached: Whether all agents agreed.
        agreement_score: Fraction of agent pairs in agreement (0-1).
        contradictions: List of contradictory agent pairs.
        moderator_synthesis: Moderator synthesis text (multi-agent only).
        memory_entries_retrieved: Number of memory entries retrieved.
        memory_entries_added: Number of memory entries added.
        memory_context: Concatenated memory context.
        thinking_cache_hit: Whether the result came from cache.
        thinking_cache_key: Cache key used (if caching enabled).
        speculative_decode_used: Whether speculative decode was used.
        speculative_acceptance_rate: Fraction of draft tokens accepted.
        speculative_tokens_saved: Tokens saved by speculative decode.
        ttft_seconds: Time-to-first-token (streaming only).
        ttfa_seconds: Time-to-first-answer (streaming only).
        streamed: Whether streaming was used.
        uncertainty_refusal: Whether refusal was due to uncertainty.
        refusal: Whether the generation was refused.
        refusal_category: Category of refusal, if any.
        refusal_reason: Human-readable refusal reason.
        safety_check_passed: Whether the safety check passed.
        difficulty_score: Computed difficulty score (adaptive only).
        difficulty_band: Difficulty band label (adaptive only).
        adaptive_budget_used: Budget after adaptive adjustment.
        generation_id: Unique 16-char generation identifier.
        status: "success", "refused", "error", or "partial".
        created_at: ISO-8601 timestamp of creation.
        metadata: Additional caller-supplied metadata.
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
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.thinking_tokens < 0:
            raise ThinkingResultError(
                "thinking_tokens cannot be negative",
                result_id=self.generation_id,
            )
        if self.answer_tokens < 0:
            raise ThinkingResultError(
                "answer_tokens cannot be negative",
                result_id=self.generation_id,
            )
        if self.raw_tokens != self.thinking_tokens + self.answer_tokens:
            raise ThinkingResultError(
                f"raw_tokens ({self.raw_tokens}) != thinking_tokens "
                f"({self.thinking_tokens}) + answer_tokens "
                f"({self.answer_tokens})",
                result_id=self.generation_id,
            )
        if not 0.0 <= self.thinking_quality <= 1.0:
            raise ThinkingResultError(
                f"thinking_quality out of range [0, 1]: {self.thinking_quality}",
                result_id=self.generation_id,
            )
        if not 0.0 <= self.agreement_score <= 1.0:
            raise ThinkingResultError(
                f"agreement_score out of range [0, 1]: {self.agreement_score}",
                result_id=self.generation_id,
            )
        if self.quality_tier not in (QUALITY_TIER_GOOD, QUALITY_TIER_ACCEPTABLE, QUALITY_TIER_LOW):
            raise ThinkingResultError(
                f"invalid quality_tier: {self.quality_tier}",
                result_id=self.generation_id,
            )
        if self.status not in (
            THINKING_STATUS_SUCCESS,
            THINKING_STATUS_REFUSED,
            THINKING_STATUS_ERROR,
            THINKING_STATUS_PARTIAL,
        ):
            raise ThinkingResultError(
                f"invalid status: {self.status}",
                result_id=self.generation_id,
            )

    @property
    def is_success(self) -> bool:
        """Return True if the generation succeeded."""
        return self.status == THINKING_STATUS_SUCCESS

    @property
    def is_refused(self) -> bool:
        """Return True if the generation was refused."""
        return self.status == THINKING_STATUS_REFUSED or self.refusal

    @property
    def is_error(self) -> bool:
        """Return True if the generation errored."""
        return self.status == THINKING_STATUS_ERROR

    @property
    def is_partial(self) -> bool:
        """Return True if the generation produced a partial result."""
        return self.status == THINKING_STATUS_PARTIAL

    @property
    def claim_verification_rate(self) -> float:
        """Return the fraction of claims that were verified (0-1)."""
        if self.claims_total == 0:
            return 1.0
        return self.claims_verified / self.claims_total

    @property
    def total_tokens(self) -> int:
        """Return the total token count (thinking + answer)."""
        return self.thinking_tokens + self.answer_tokens

    @property
    def efficiency(self) -> float:
        """Return answer tokens per total token (0-1)."""
        total = self.total_tokens
        if total == 0:
            return 0.0
        return self.answer_tokens / total

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-serialisable dictionary."""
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
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingResult":
        """Deserialise from a dictionary produced by ``to_dict()``."""
        return cls(
            thinking=data.get("thinking", ""),
            answer=data.get("answer", ""),
            thinking_tokens=data.get("thinking_tokens", 0),
            answer_tokens=data.get("answer_tokens", 0),
            raw_tokens=data.get("raw_tokens", 0),
            raw_text=data.get("raw_text", ""),
            phases=list(data.get("phases", [])),
            tool_calls=list(data.get("tool_calls", [])),
            tool_call_count=data.get("tool_call_count", 0),
            tool_chain=list(data.get("tool_chain", [])),
            chain_length=data.get("chain_length", 0),
            loop_detected=data.get("loop_detected", False),
            chain_fallback=data.get("chain_fallback", False),
            claims_verified=data.get("claims_verified", 0),
            claims_total=data.get("claims_total", 0),
            claims_unverified=list(data.get("claims_unverified", [])),
            validation_passed=data.get("validation_passed", True),
            thinking_early_exit=data.get("thinking_early_exit", False),
            thinking_budget_used=data.get("thinking_budget_used", 0),
            tokens_saved=data.get("tokens_saved", 0),
            thinking_summary=data.get("thinking_summary", ""),
            answer_consistent_with_thinking=data.get(
                "answer_consistent_with_thinking", True
            ),
            bridge_used=data.get("bridge_used", False),
            thinking_quality=data.get("thinking_quality", 0.0),
            quality_breakdown=dict(data.get("quality_breakdown", {})),
            quality_tier=data.get("quality_tier", QUALITY_TIER_GOOD),
            quality_fallback_triggered=data.get(
                "quality_fallback_triggered", False
            ),
            n_agents=data.get("n_agents", 1),
            agent_results=list(data.get("agent_results", [])),
            consensus_reached=data.get("consensus_reached", True),
            agreement_score=data.get("agreement_score", 1.0),
            contradictions=list(data.get("contradictions", [])),
            moderator_synthesis=data.get("moderator_synthesis", ""),
            memory_entries_retrieved=data.get("memory_entries_retrieved", 0),
            memory_entries_added=data.get("memory_entries_added", 0),
            memory_context=data.get("memory_context", ""),
            thinking_cache_hit=data.get("thinking_cache_hit", False),
            thinking_cache_key=data.get("thinking_cache_key"),
            speculative_decode_used=data.get("speculative_decode_used", False),
            speculative_acceptance_rate=data.get(
                "speculative_acceptance_rate", 0.0
            ),
            speculative_tokens_saved=data.get("speculative_tokens_saved", 0),
            ttft_seconds=data.get("ttft_seconds"),
            ttfa_seconds=data.get("ttfa_seconds"),
            streamed=data.get("streamed", False),
            uncertainty_refusal=data.get("uncertainty_refusal", False),
            refusal=data.get("refusal", False),
            refusal_category=data.get("refusal_category"),
            refusal_reason=data.get("refusal_reason"),
            safety_check_passed=data.get("safety_check_passed", True),
            difficulty_score=data.get("difficulty_score"),
            difficulty_band=data.get("difficulty_band"),
            adaptive_budget_used=data.get("adaptive_budget_used"),
            generation_id=data.get(
                "generation_id", uuid.uuid4().hex[:16]
            ),
            status=data.get("status", THINKING_STATUS_SUCCESS),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
            metadata=dict(data.get("metadata", {})),
        )

    def clone(self) -> "ThinkingResult":
        """Return a deep copy of this result."""
        return ThinkingResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingResult):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(
            (
                self.thinking,
                self.answer,
                self.thinking_tokens,
                self.answer_tokens,
                self.raw_tokens,
                self.raw_text,
                tuple(
                    tuple(sorted(p.items())) for p in self.phases
                ),
                self.tool_call_count,
                self.chain_length,
                self.loop_detected,
                self.chain_fallback,
                self.claims_verified,
                self.claims_total,
                tuple(self.claims_unverified),
                self.validation_passed,
                self.thinking_early_exit,
                self.thinking_budget_used,
                self.tokens_saved,
                self.thinking_summary,
                self.answer_consistent_with_thinking,
                self.bridge_used,
                self.thinking_quality,
                self.quality_tier,
                self.quality_fallback_triggered,
                self.n_agents,
                self.consensus_reached,
                self.agreement_score,
                tuple(self.contradictions),
                self.moderator_synthesis,
                self.memory_entries_retrieved,
                self.memory_entries_added,
                self.memory_context,
                self.thinking_cache_hit,
                self.thinking_cache_key,
                self.speculative_decode_used,
                self.speculative_acceptance_rate,
                self.speculative_tokens_saved,
                self.ttft_seconds,
                self.ttfa_seconds,
                self.streamed,
                self.uncertainty_refusal,
                self.refusal,
                self.refusal_category,
                self.refusal_reason,
                self.safety_check_passed,
                self.difficulty_score,
                self.difficulty_band,
                self.adaptive_budget_used,
                self.generation_id,
                self.status,
                self.created_at,
            )
        )

    def __str__(self) -> str:
        return (
            f"ThinkingResult(id={self.generation_id}, status={self.status}, "
            f"quality={self.thinking_quality:.2f}, tier={self.quality_tier}, "
            f"thinking_tokens={self.thinking_tokens}, "
            f"answer_tokens={self.answer_tokens}, "
            f"refusal={self.refusal}, cache_hit={self.thinking_cache_hit})"
        )

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 3 — GenerationResult
# ============================================================================


@dataclass
class GenerationResult:
    """Result from a single thinking generation module.

    Attributes:
        generation: Generation name (e.g. ``"gen4"``).
        enabled: Whether this generation was enabled.
        executed: Whether this generation actually ran.
        success: Whether this generation succeeded.
        result: Per-generation result payload.
        tokens_used: Tokens consumed by this generation.
        time_ms: Wall-clock time in milliseconds.
        error: Error message if the generation failed.
        metadata: Additional generation-specific metadata.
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

    def __post_init__(self) -> None:
        if self.tokens_used < 0:
            raise ThinkingResultError(
                f"tokens_used cannot be negative: {self.tokens_used}"
            )
        if self.time_ms < 0.0:
            raise ThinkingResultError(
                f"time_ms cannot be negative: {self.time_ms}"
            )

    @property
    def was_executed(self) -> bool:
        """Return True if the generation ran (regardless of success)."""
        return self.executed

    @property
    def was_successful(self) -> bool:
        """Return True if the generation ran and succeeded."""
        return self.executed and self.success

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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationResult":
        return cls(
            generation=data["generation"],
            enabled=data.get("enabled", True),
            executed=data.get("executed", False),
            success=data.get("success", True),
            result=dict(data.get("result", {})),
            tokens_used=data.get("tokens_used", 0),
            time_ms=data.get("time_ms", 0.0),
            error=data.get("error"),
            metadata=dict(data.get("metadata", {})),
        )

    def clone(self) -> "GenerationResult":
        return GenerationResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GenerationResult):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(
            (
                self.generation,
                self.enabled,
                self.executed,
                self.success,
                tuple(sorted(self.result.items())),
                self.tokens_used,
                self.time_ms,
                self.error,
                tuple(sorted(self.metadata.items())),
            )
        )

    def __str__(self) -> str:
        return (
            f"GenerationResult(gen={self.generation}, "
            f"executed={self.executed}, success={self.success}, "
            f"tokens={self.tokens_used}, time_ms={self.time_ms:.1f})"
        )

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 4 — PhaseResult
# ============================================================================


@dataclass
class PhaseResult:
    """Result from a single protocol phase.

    Attributes:
        name: Phase name (e.g. ``"decomposition"``).
        tokens: Number of tokens generated in this phase.
        text: Generated text for this phase.
        index: Zero-based phase index.
        tool_calls: Tool calls made during this phase.
        metadata: Phase-specific metadata.
    """

    name: str
    tokens: int = 0
    text: str = ""
    index: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.tokens < 0:
            raise ThinkingResultError(
                f"phase tokens cannot be negative: {self.tokens}"
            )
        if self.index < 0:
            raise ThinkingResultError(
                f"phase index cannot be negative: {self.index}"
            )

    @property
    def is_empty(self) -> bool:
        """Return True if the phase produced no tokens or text."""
        return self.tokens == 0 and not self.text.strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tokens": self.tokens,
            "text": self.text,
            "index": self.index,
            "tool_calls": list(self.tool_calls),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhaseResult":
        return cls(
            name=data["name"],
            tokens=data.get("tokens", 0),
            text=data.get("text", ""),
            index=data.get("index", 0),
            tool_calls=list(data.get("tool_calls", [])),
            metadata=dict(data.get("metadata", {})),
        )

    def clone(self) -> "PhaseResult":
        return PhaseResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PhaseResult):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(
            (
                self.name,
                self.tokens,
                self.text,
                self.index,
                tuple(tuple(sorted(tc.items())) for tc in self.tool_calls),
                tuple(sorted(self.metadata.items())),
            )
        )

    def __str__(self) -> str:
        return f"PhaseResult(name={self.name}, tokens={self.tokens}, index={self.index})"

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 5 — ThinkingStats
# ============================================================================


@dataclass
class ThinkingStats:
    """Aggregated statistics for thinking engine operations.

    Tracks cumulative counters, rates, and histograms across all
    :meth:`ThinkingEngine.generate_with_thinking` calls.

    Attributes:
        total_generations: Total number of generations.
        successful_generations: Number of successful generations.
        refused_generations: Number of refused generations.
        errored_generations: Number of errored generations.
        total_thinking_tokens: Cumulative thinking tokens.
        total_answer_tokens: Cumulative answer tokens.
        average_thinking_quality: Running average quality score.
        generations_by_status: Count per status string.
        generations_by_quality_tier: Count per quality tier.
        total_tool_calls: Cumulative tool calls.
        total_cache_hits: Cumulative cache hits.
        total_early_exits: Cumulative early exits.
        total_budget_extensions: Cumulative budget extensions.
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

    def __post_init__(self) -> None:
        if self.total_generations < 0:
            raise ThinkingResultError("total_generations cannot be negative")
        if self.successful_generations < 0:
            raise ThinkingResultError("successful_generations cannot be negative")
        if self.refused_generations < 0:
            raise ThinkingResultError("refused_generations cannot be negative")
        if self.errored_generations < 0:
            raise ThinkingResultError("errored_generations cannot be negative")
        if self.total_thinking_tokens < 0:
            raise ThinkingResultError("total_thinking_tokens cannot be negative")
        if self.total_answer_tokens < 0:
            raise ThinkingResultError("total_answer_tokens cannot be negative")
        if not 0.0 <= self.average_thinking_quality <= 1.0:
            raise ThinkingResultError(
                f"average_thinking_quality out of range: "
                f"{self.average_thinking_quality}"
            )

    def record_result(self, result: ThinkingResult) -> None:
        """Record a single generation result into the statistics."""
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

    def success_rate(self) -> float:
        """Return the fraction of successful generations (0-1)."""
        if self.total_generations == 0:
            return 0.0
        return self.successful_generations / self.total_generations

    def refusal_rate(self) -> float:
        """Return the fraction of refused generations (0-1)."""
        if self.total_generations == 0:
            return 0.0
        return self.refused_generations / self.total_generations

    def error_rate(self) -> float:
        """Return the fraction of errored generations (0-1)."""
        if self.total_generations == 0:
            return 0.0
        return self.errored_generations / self.total_generations

    def cache_hit_rate(self) -> float:
        """Return the fraction of generations that hit the cache (0-1)."""
        if self.total_generations == 0:
            return 0.0
        return self.total_cache_hits / self.total_generations

    def early_exit_rate(self) -> float:
        """Return the fraction of generations that exited early (0-1)."""
        if self.total_generations == 0:
            return 0.0
        return self.total_early_exits / self.total_generations

    def avg_thinking_tokens(self) -> float:
        """Return average thinking tokens per generation."""
        if self.total_generations == 0:
            return 0.0
        return self.total_thinking_tokens / self.total_generations

    def avg_answer_tokens(self) -> float:
        """Return average answer tokens per generation."""
        if self.total_generations == 0:
            return 0.0
        return self.total_answer_tokens / self.total_generations

    def status_distribution(self) -> dict[str, float]:
        """Return the fraction of generations per status (0-1 each)."""
        total = self.total_generations
        if total == 0:
            return {}
        return {
            status: count / total
            for status, count in self.generations_by_status.items()
        }

    def quality_tier_distribution(self) -> dict[str, float]:
        """Return the fraction of generations per quality tier (0-1 each)."""
        total = self.total_generations
        if total == 0:
            return {}
        return {
            tier: count / total
            for tier, count in self.generations_by_quality_tier.items()
        }

    def reset(self) -> None:
        """Reset all statistics to zero."""
        self.total_generations = 0
        self.successful_generations = 0
        self.refused_generations = 0
        self.errored_generations = 0
        self.total_thinking_tokens = 0
        self.total_answer_tokens = 0
        self.average_thinking_quality = 0.0
        self.generations_by_status.clear()
        self.generations_by_quality_tier.clear()
        self.total_tool_calls = 0
        self.total_cache_hits = 0
        self.total_early_exits = 0
        self.total_budget_extensions = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_generations": self.total_generations,
            "successful_generations": self.successful_generations,
            "refused_generations": self.refused_generations,
            "errored_generations": self.errored_generations,
            "success_rate": self.success_rate(),
            "refusal_rate": self.refusal_rate(),
            "error_rate": self.error_rate(),
            "cache_hit_rate": self.cache_hit_rate(),
            "early_exit_rate": self.early_exit_rate(),
            "avg_thinking_tokens": self.avg_thinking_tokens(),
            "avg_answer_tokens": self.avg_answer_tokens(),
            "total_thinking_tokens": self.total_thinking_tokens,
            "total_answer_tokens": self.total_answer_tokens,
            "average_thinking_quality": self.average_thinking_quality,
            "generations_by_status": dict(self.generations_by_status),
            "generations_by_quality_tier": dict(self.generations_by_quality_tier),
            "status_distribution": self.status_distribution(),
            "quality_tier_distribution": self.quality_tier_distribution(),
            "total_tool_calls": self.total_tool_calls,
            "total_cache_hits": self.total_cache_hits,
            "total_early_exits": self.total_early_exits,
            "total_budget_extensions": self.total_budget_extensions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingStats":
        return cls(
            total_generations=data.get("total_generations", 0),
            successful_generations=data.get("successful_generations", 0),
            refused_generations=data.get("refused_generations", 0),
            errored_generations=data.get("errored_generations", 0),
            total_thinking_tokens=data.get("total_thinking_tokens", 0),
            total_answer_tokens=data.get("total_answer_tokens", 0),
            average_thinking_quality=data.get("average_thinking_quality", 0.0),
            generations_by_status=dict(data.get("generations_by_status", {})),
            generations_by_quality_tier=dict(
                data.get("generations_by_quality_tier", {})
            ),
            total_tool_calls=data.get("total_tool_calls", 0),
            total_cache_hits=data.get("total_cache_hits", 0),
            total_early_exits=data.get("total_early_exits", 0),
            total_budget_extensions=data.get("total_budget_extensions", 0),
        )

    def clone(self) -> "ThinkingStats":
        return ThinkingStats.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingStats):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(
            (
                self.total_generations,
                self.successful_generations,
                self.refused_generations,
                self.errored_generations,
                self.total_thinking_tokens,
                self.total_answer_tokens,
                self.average_thinking_quality,
                tuple(sorted(self.generations_by_status.items())),
                tuple(sorted(self.generations_by_quality_tier.items())),
                self.total_tool_calls,
                self.total_cache_hits,
                self.total_early_exits,
                self.total_budget_extensions,
            )
        )

    def __str__(self) -> str:
        return (
            f"ThinkingStats(generations={self.total_generations}, "
            f"success_rate={self.success_rate():.2f}, "
            f"refusal_rate={self.refusal_rate():.2f}, "
            f"avg_quality={self.average_thinking_quality:.2f})"
        )

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 6 — ThinkingCacheEntry
# ============================================================================


@dataclass
class ThinkingCacheEntry:
    """A cached thinking result entry.

    Attributes:
        key: Cache key (SHA-256 derived).
        result: The cached :class:`ThinkingResult`.
        created_at: ISO-8601 creation timestamp.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry has been served.
        last_accessed: ISO-8601 timestamp of last access.
    """

    key: str
    result: ThinkingResult
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    hit_count: int = 0
    last_accessed: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        if self.ttl_seconds < 1:
            raise ThinkingResultError(
                f"ttl_seconds must be >= 1, got {self.ttl_seconds}"
            )
        if self.hit_count < 0:
            raise ThinkingResultError(
                f"hit_count cannot be negative: {self.hit_count}"
            )

    def is_expired(self) -> bool:
        """Return True if the entry's TTL has elapsed."""
        created = datetime.fromisoformat(self.created_at)
        elapsed = (datetime.now(timezone.utc) - created).total_seconds()
        return elapsed > self.ttl_seconds

    def record_hit(self) -> None:
        """Record a cache hit: increment count and update access time."""
        self.hit_count += 1
        self.last_accessed = datetime.now(timezone.utc).isoformat()

    def age_seconds(self) -> float:
        """Return the age of this entry in seconds."""
        created = datetime.fromisoformat(self.created_at)
        return (datetime.now(timezone.utc) - created).total_seconds()

    def time_to_live_seconds(self) -> float:
        """Return the remaining TTL in seconds (0 if expired)."""
        remaining = self.ttl_seconds - self.age_seconds()
        return max(0.0, remaining)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "result": self.result.to_dict(),
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingCacheEntry":
        return cls(
            key=data["key"],
            result=ThinkingResult.from_dict(data["result"]),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
            ttl_seconds=data.get("ttl_seconds", CACHE_TTL_SECONDS_DEFAULT),
            hit_count=data.get("hit_count", 0),
            last_accessed=data.get(
                "last_accessed",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def clone(self) -> "ThinkingCacheEntry":
        return ThinkingCacheEntry.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingCacheEntry):
            return NotImplemented
        return self.key == other.key and self.result == other.result

    def __hash__(self) -> int:
        return hash(self.key)

    def __str__(self) -> str:
        return (
            f"ThinkingCacheEntry(key={self.key[:8]}..., "
            f"hits={self.hit_count}, ttl={self.ttl_seconds}s, "
            f"expired={self.is_expired()})"
        )

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 7 — Strategy result dataclasses
# ============================================================================


@dataclass
class StrategyResult:
    """Result of applying a thinking strategy to a configuration."""

    strategy_name: str
    applied: bool
    config_changes: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "applied": self.applied,
            "config_changes": self.config_changes,
            "metrics": self.metrics,
            "timestamp": self.timestamp,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StrategyResult":
        return cls(
            strategy_name=data["strategy_name"],
            applied=data.get("applied", False),
            config_changes=data.get("config_changes", {}),
            metrics=data.get("metrics", {}),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
            error=data.get("error"),
        )

    def clone(self) -> "StrategyResult":
        return StrategyResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StrategyResult):
            return NotImplemented
        return (
            self.strategy_name == other.strategy_name
            and self.applied == other.applied
            and self.config_changes == other.config_changes
            and self.metrics == other.metrics
            and self.error == other.error
        )

    def __hash__(self) -> int:
        return hash((self.strategy_name, self.applied))

    def __str__(self) -> str:
        return (
            f"StrategyResult(strategy={self.strategy_name}, "
            f"applied={self.applied}, error={self.error})"
        )

    def __repr__(self) -> str:
        return self.__str__()


@dataclass
class StrategyConfig:
    """Configuration for a thinking strategy."""

    strategy_name: str
    enabled: bool = True
    priority: int = 0
    parameters: dict[str, Any] = field(default_factory=dict)
    conditions: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "enabled": self.enabled,
            "priority": self.priority,
            "parameters": self.parameters,
            "conditions": self.conditions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StrategyConfig":
        return cls(
            strategy_name=data["strategy_name"],
            enabled=data.get("enabled", True),
            priority=data.get("priority", 0),
            parameters=data.get("parameters", {}),
            conditions=data.get("conditions", {}),
        )

    def clone(self) -> "StrategyConfig":
        return StrategyConfig.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StrategyConfig):
            return NotImplemented
        return (
            self.strategy_name == other.strategy_name
            and self.enabled == other.enabled
            and self.priority == other.priority
            and self.parameters == other.parameters
        )

    def __hash__(self) -> int:
        return hash(self.strategy_name)

    def __str__(self) -> str:
        return (
            f"StrategyConfig(name={self.strategy_name}, "
            f"enabled={self.enabled}, priority={self.priority})"
        )

    def __repr__(self) -> str:
        return self.__str__()


@dataclass
class StrategyMetrics:
    """Metrics collected during strategy application."""

    strategy_name: str
    applications: int = 0
    successes: int = 0
    failures: int = 0
    avg_duration_ms: float = 0.0
    last_applied: Optional[str] = None

    @property
    def success_rate(self) -> float:
        if self.applications == 0:
            return 0.0
        return self.successes / self.applications

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "applications": self.applications,
            "successes": self.successes,
            "failures": self.failures,
            "avg_duration_ms": self.avg_duration_ms,
            "success_rate": self.success_rate,
            "last_applied": self.last_applied,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StrategyMetrics":
        return cls(
            strategy_name=data["strategy_name"],
            applications=data.get("applications", 0),
            successes=data.get("successes", 0),
            failures=data.get("failures", 0),
            avg_duration_ms=data.get("avg_duration_ms", 0.0),
            last_applied=data.get("last_applied"),
        )

    def clone(self) -> "StrategyMetrics":
        return StrategyMetrics.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StrategyMetrics):
            return NotImplemented
        return self.strategy_name == other.strategy_name

    def __hash__(self) -> int:
        return hash(self.strategy_name)

    def __str__(self) -> str:
        return (
            f"StrategyMetrics(name={self.strategy_name}, "
            f"applications={self.applications}, "
            f"success_rate={self.success_rate:.2f})"
        )

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 8 — Controller result dataclasses
# ============================================================================


@dataclass
class ControllerResult:
    """Result of a controller operation."""

    controller_name: str
    action: str
    success: bool
    result: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller_name": self.controller_name,
            "action": self.action,
            "success": self.success,
            "result": self.result,
            "error": self.error,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ControllerResult":
        return cls(
            controller_name=data["controller_name"],
            action=data["action"],
            success=data.get("success", False),
            result=data.get("result", {}),
            error=data.get("error"),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def clone(self) -> "ControllerResult":
        return ControllerResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ControllerResult):
            return NotImplemented
        return (
            self.controller_name == other.controller_name
            and self.action == other.action
            and self.success == other.success
        )

    def __hash__(self) -> int:
        return hash((self.controller_name, self.action))

    def __str__(self) -> str:
        return (
            f"ControllerResult(controller={self.controller_name}, "
            f"action={self.action}, success={self.success})"
        )

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 9 — Validation result dataclasses
# ============================================================================


@dataclass
class ValidationError:
    """A single validation error."""

    field: str
    message: str
    value: Any = None
    code: str = "validation_error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "message": self.message,
            "value": self.value,
            "code": self.code,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ValidationError":
        return cls(
            field=data["field"],
            message=data["message"],
            value=data.get("value"),
            code=data.get("code", "validation_error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ValidationError):
            return NotImplemented
        return (
            self.field == other.field
            and self.message == other.message
            and self.code == other.code
        )

    def __hash__(self) -> int:
        return hash((self.field, self.message, self.code))

    def __str__(self) -> str:
        return f"ValidationError(field={self.field}, msg={self.message})"


@dataclass
class ValidationResult:
    """Result of validating a configuration or result."""

    valid: bool
    errors: list[ValidationError] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    validated_object: Optional[str] = None

    @property
    def error_count(self) -> int:
        return len(self.errors)

    @property
    def warning_count(self) -> int:
        return len(self.warnings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": self.warnings,
            "validated_object": self.validated_object,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ValidationResult":
        return cls(
            valid=data.get("valid", False),
            errors=[
                ValidationError.from_dict(e) for e in data.get("errors", [])
            ],
            warnings=data.get("warnings", []),
            validated_object=data.get("validated_object"),
        )

    def clone(self) -> "ValidationResult":
        return ValidationResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ValidationResult):
            return NotImplemented
        return self.valid == other.valid and self.errors == other.errors

    def __hash__(self) -> int:
        return hash(self.valid)

    def __str__(self) -> str:
        return (
            f"ValidationResult(valid={self.valid}, "
            f"errors={self.error_count}, warnings={self.warning_count})"
        )

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 10 — Tool result dataclasses
# ============================================================================


@dataclass
class ToolCall:
    """A single tool call request."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "call_id": self.call_id,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(
            tool_name=data["tool_name"],
            arguments=data.get("arguments", {}),
            call_id=data.get("call_id", str(uuid.uuid4())[:8]),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ToolCall):
            return NotImplemented
        return self.call_id == other.call_id

    def __hash__(self) -> int:
        return hash(self.call_id)

    def __str__(self) -> str:
        return f"ToolCall(tool={self.tool_name}, id={self.call_id})"


@dataclass
class ToolResult:
    """Result of executing a tool call."""

    call_id: str
    tool_name: str
    success: bool
    output: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolResult":
        return cls(
            call_id=data["call_id"],
            tool_name=data["tool_name"],
            success=data.get("success", False),
            output=data.get("output"),
            error=data.get("error"),
            duration_ms=data.get("duration_ms", 0.0),
        )

    def clone(self) -> "ToolResult":
        return ToolResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ToolResult):
            return NotImplemented
        return self.call_id == other.call_id

    def __hash__(self) -> int:
        return hash(self.call_id)

    def __str__(self) -> str:
        return f"ToolResult(call={self.call_id}, success={self.success})"


# ============================================================================
# Section 11 — Claim verification dataclasses
# ============================================================================


@dataclass
class Claim:
    """A single claim extracted from thinking text."""

    text: str
    claim_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    confidence: float = 0.5
    position: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ThinkingConfigError(
                f"confidence must be in [0, 1], got {self.confidence}",
                field="confidence",
                value=self.confidence,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "claim_id": self.claim_id,
            "confidence": self.confidence,
            "position": self.position,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Claim":
        return cls(
            text=data["text"],
            claim_id=data.get("claim_id", str(uuid.uuid4())[:8]),
            confidence=data.get("confidence", 0.5),
            position=data.get("position", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Claim):
            return NotImplemented
        return self.claim_id == other.claim_id

    def __hash__(self) -> int:
        return hash(self.claim_id)

    def __str__(self) -> str:
        return f"Claim(id={self.claim_id}, conf={self.confidence:.2f})"


@dataclass
class ClaimVerificationResult:
    """Result of verifying a claim."""

    claim: Claim
    verified: bool
    confidence: float = 0.5
    sources: list[str] = field(default_factory=list)
    notes: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim.to_dict(),
            "verified": self.verified,
            "confidence": self.confidence,
            "sources": self.sources,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClaimVerificationResult":
        return cls(
            claim=Claim.from_dict(data["claim"]),
            verified=data.get("verified", False),
            confidence=data.get("confidence", 0.5),
            sources=data.get("sources", []),
            notes=data.get("notes"),
        )

    def clone(self) -> "ClaimVerificationResult":
        return ClaimVerificationResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ClaimVerificationResult):
            return NotImplemented
        return self.claim == other.claim and self.verified == other.verified

    def __hash__(self) -> int:
        return hash(self.claim.claim_id)

    def __str__(self) -> str:
        return f"ClaimVerification(claim={self.claim.claim_id}, verified={self.verified})"


# ============================================================================
# Section 12 — Quality result dataclasses
# ============================================================================


@dataclass
class QualityBreakdown:
    """Detailed quality score breakdown."""

    coherence: float = 0.0
    relevance: float = 0.0
    clarity: float = 0.0
    accuracy: float = 0.0
    completeness: float = 0.0

    def __post_init__(self) -> None:
        for field_name in (
            "coherence",
            "relevance",
            "clarity",
            "accuracy",
            "completeness",
        ):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ThinkingConfigError(
                    f"{field_name} must be in [0, 1], got {value}",
                    field=field_name,
                    value=value,
                )

    @property
    def overall(self) -> float:
        return sum(
            [self.coherence, self.relevance, self.clarity, self.accuracy, self.completeness]
        ) / 5.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "coherence": self.coherence,
            "relevance": self.relevance,
            "clarity": self.clarity,
            "accuracy": self.accuracy,
            "completeness": self.completeness,
            "overall": self.overall,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QualityBreakdown":
        return cls(
            coherence=data.get("coherence", 0.0),
            relevance=data.get("relevance", 0.0),
            clarity=data.get("clarity", 0.0),
            accuracy=data.get("accuracy", 0.0),
            completeness=data.get("completeness", 0.0),
        )

    def clone(self) -> "QualityBreakdown":
        return QualityBreakdown.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QualityBreakdown):
            return NotImplemented
        return self.overall == other.overall

    def __hash__(self) -> int:
        return hash(self.overall)

    def __str__(self) -> str:
        return f"QualityBreakdown(overall={self.overall:.2f})"


@dataclass
class QualityResult:
    """Result of quality scoring."""

    score: float
    tier: str
    breakdown: QualityBreakdown = field(default_factory=QualityBreakdown)
    confidence: float = 0.5
    recommendations: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ThinkingConfigError(
                f"score must be in [0, 1], got {self.score}",
                field="score",
                value=self.score,
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ThinkingConfigError(
                f"confidence must be in [0, 1], got {self.confidence}",
                field="confidence",
                value=self.confidence,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "tier": self.tier,
            "breakdown": self.breakdown.to_dict(),
            "confidence": self.confidence,
            "recommendations": self.recommendations,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QualityResult":
        return cls(
            score=data.get("score", 0.0),
            tier=data.get("tier", "low"),
            breakdown=QualityBreakdown.from_dict(data.get("breakdown", {})),
            confidence=data.get("confidence", 0.5),
            recommendations=data.get("recommendations", []),
        )

    def clone(self) -> "QualityResult":
        return QualityResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QualityResult):
            return NotImplemented
        return self.score == other.score and self.tier == other.tier

    def __hash__(self) -> int:
        return hash((self.score, self.tier))

    def __str__(self) -> str:
        return f"QualityResult(score={self.score:.2f}, tier={self.tier})"


# ============================================================================
# Section 13 — Memory dataclasses
# ============================================================================


@dataclass
class MemoryEntry:
    """A single memory entry."""

    content: str
    entry_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    confidence: float = 0.8
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    access_count: int = 0
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ThinkingConfigError(
                f"confidence must be in [0, 1], got {self.confidence}",
                field="confidence",
                value=self.confidence,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "entry_id": self.entry_id,
            "confidence": self.confidence,
            "created_at": self.created_at,
            "access_count": self.access_count,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryEntry":
        return cls(
            content=data["content"],
            entry_id=data.get("entry_id", str(uuid.uuid4())[:8]),
            confidence=data.get("confidence", 0.8),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
            access_count=data.get("access_count", 0),
            tags=data.get("tags", []),
        )

    def record_access(self) -> None:
        """Record an access to this memory entry."""
        self.access_count += 1

    def clone(self) -> "MemoryEntry":
        return MemoryEntry.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MemoryEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"MemoryEntry(id={self.entry_id}, conf={self.confidence:.2f})"


@dataclass
class MemoryQuery:
    """A query to the memory system."""

    query_text: str
    top_k: int = 5
    min_confidence: float = 0.0
    tags: Optional[list[str]] = None

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ThinkingConfigError(
                f"top_k must be >= 1, got {self.top_k}",
                field="top_k",
                value=self.top_k,
            )
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ThinkingConfigError(
                f"min_confidence must be in [0, 1], got {self.min_confidence}",
                field="min_confidence",
                value=self.min_confidence,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_text": self.query_text,
            "top_k": self.top_k,
            "min_confidence": self.min_confidence,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryQuery":
        return cls(
            query_text=data["query_text"],
            top_k=data.get("top_k", 5),
            min_confidence=data.get("min_confidence", 0.0),
            tags=data.get("tags"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MemoryQuery):
            return NotImplemented
        return self.query_text == other.query_text

    def __hash__(self) -> int:
        return hash(self.query_text)

    def __str__(self) -> str:
        return f"MemoryQuery(text={self.query_text[:30]}..., top_k={self.top_k})"


@dataclass
class MemoryResult:
    """Result of a memory query."""

    query: MemoryQuery
    entries: list[MemoryEntry] = field(default_factory=list)
    total_found: int = 0
    search_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query.to_dict(),
            "entries": [e.to_dict() for e in self.entries],
            "total_found": self.total_found,
            "search_time_ms": self.search_time_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryResult":
        return cls(
            query=MemoryQuery.from_dict(data["query"]),
            entries=[
                MemoryEntry.from_dict(e) for e in data.get("entries", [])
            ],
            total_found=data.get("total_found", 0),
            search_time_ms=data.get("search_time_ms", 0.0),
        )

    def clone(self) -> "MemoryResult":
        return MemoryResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MemoryResult):
            return NotImplemented
        return self.query == other.query and self.entries == other.entries

    def __hash__(self) -> int:
        return hash(self.query.query_text)

    def __str__(self) -> str:
        return f"MemoryResult(entries={len(self.entries)}, found={self.total_found})"


# ============================================================================
# Section 14 — Trace dataclasses
# ============================================================================


@dataclass
class TraceEntry:
    """A single trace entry."""

    stage: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    data: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "timestamp": self.timestamp,
            "data": self.data,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraceEntry":
        return cls(
            stage=data["stage"],
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
            data=data.get("data", {}),
            duration_ms=data.get("duration_ms", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraceEntry):
            return NotImplemented
        return self.stage == other.stage and self.timestamp == other.timestamp

    def __hash__(self) -> int:
        return hash((self.stage, self.timestamp))

    def __str__(self) -> str:
        return f"TraceEntry(stage={self.stage}, duration={self.duration_ms}ms)"


@dataclass
class TraceSummary:
    """Summary of a complete trace."""

    total_entries: int = 0
    stages: list[str] = field(default_factory=list)
    total_duration_ms: float = 0.0
    hash: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_entries": self.total_entries,
            "stages": self.stages,
            "total_duration_ms": self.total_duration_ms,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraceSummary":
        return cls(
            total_entries=data.get("total_entries", 0),
            stages=data.get("stages", []),
            total_duration_ms=data.get("total_duration_ms", 0.0),
            hash=data.get("hash"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraceSummary):
            return NotImplemented
        return self.total_entries == other.total_entries

    def __hash__(self) -> int:
        return hash(self.total_entries)

    def __str__(self) -> str:
        return f"TraceSummary(entries={self.total_entries}, stages={len(self.stages)})"


# ============================================================================
# Section 15 — Streaming dataclasses
# ============================================================================


@dataclass
class StreamingChunk:
    """A single streaming chunk."""

    chunk_index: int
    chunk_type: str
    content: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "chunk_type": self.chunk_type,
            "content": self.content,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StreamingChunk":
        return cls(
            chunk_index=data["chunk_index"],
            chunk_type=data["chunk_type"],
            content=data["content"],
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StreamingChunk):
            return NotImplemented
        return self.chunk_index == other.chunk_index

    def __hash__(self) -> int:
        return hash(self.chunk_index)

    def __str__(self) -> str:
        return f"StreamingChunk(idx={self.chunk_index}, type={self.chunk_type})"


@dataclass
class StreamingResult:
    """Result of a streaming generation."""

    chunks: list[StreamingChunk] = field(default_factory=list)
    total_chunks: int = 0
    ttft_seconds: Optional[float] = None
    ttfa_seconds: Optional[float] = None
    completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunks": [c.to_dict() for c in self.chunks],
            "total_chunks": self.total_chunks,
            "ttft_seconds": self.ttft_seconds,
            "ttfa_seconds": self.ttfa_seconds,
            "completed": self.completed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StreamingResult":
        return cls(
            chunks=[
                StreamingChunk.from_dict(c) for c in data.get("chunks", [])
            ],
            total_chunks=data.get("total_chunks", 0),
            ttft_seconds=data.get("ttft_seconds"),
            ttfa_seconds=data.get("ttfa_seconds"),
            completed=data.get("completed", False),
        )

    def clone(self) -> "StreamingResult":
        return StreamingResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StreamingResult):
            return NotImplemented
        return self.chunks == other.chunks

    def __hash__(self) -> int:
        return hash(self.total_chunks)

    def __str__(self) -> str:
        return f"StreamingResult(chunks={self.total_chunks}, completed={self.completed})"


# ============================================================================
# Section 16 — Batch dataclasses
# ============================================================================


@dataclass
class BatchItem:
    """A single item in a batch."""

    item_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    prompt: str | list[int] = ""
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "prompt": self.prompt,
            "result": self.result,
            "error": self.error,
            "completed": self.completed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BatchItem":
        return cls(
            item_id=data.get("item_id", str(uuid.uuid4())[:8]),
            prompt=data.get("prompt", ""),
            result=data.get("result"),
            error=data.get("error"),
            completed=data.get("completed", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BatchItem):
            return NotImplemented
        return self.item_id == other.item_id

    def __hash__(self) -> int:
        return hash(self.item_id)

    def __str__(self) -> str:
        return f"BatchItem(id={self.item_id}, completed={self.completed})"


@dataclass
class BatchResult:
    """Result of a batch generation."""

    items: list[BatchItem] = field(default_factory=list)
    total_items: int = 0
    completed_items: int = 0
    failed_items: int = 0

    @property
    def success_rate(self) -> float:
        if self.total_items == 0:
            return 0.0
        return self.completed_items / self.total_items

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [i.to_dict() for i in self.items],
            "total_items": self.total_items,
            "completed_items": self.completed_items,
            "failed_items": self.failed_items,
            "success_rate": self.success_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BatchResult":
        return cls(
            items=[BatchItem.from_dict(i) for i in data.get("items", [])],
            total_items=data.get("total_items", 0),
            completed_items=data.get("completed_items", 0),
            failed_items=data.get("failed_items", 0),
        )

    def clone(self) -> "BatchResult":
        return BatchResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BatchResult):
            return NotImplemented
        return self.items == other.items

    def __hash__(self) -> int:
        return hash(self.total_items)

    def __str__(self) -> str:
        return f"BatchResult(total={self.total_items}, completed={self.completed_items})"


# ============================================================================
# Section 17 — Safety dataclasses
# ============================================================================


@dataclass
class SafetyResult:
    """Result of a safety check."""

    passed: bool
    category: Optional[str] = None
    severity: float = 0.0
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.severity <= 1.0:
            raise ThinkingConfigError(
                f"severity must be in [0, 1], got {self.severity}",
                field="severity",
                value=self.severity,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "category": self.category,
            "severity": self.severity,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SafetyResult":
        return cls(
            passed=data.get("passed", True),
            category=data.get("category"),
            severity=data.get("severity", 0.0),
            reason=data.get("reason"),
        )

    def clone(self) -> "SafetyResult":
        return SafetyResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SafetyResult):
            return NotImplemented
        return (
            self.passed == other.passed
            and self.category == other.category
        )

    def __hash__(self) -> int:
        return hash((self.passed, self.category))

    def __str__(self) -> str:
        return f"SafetyResult(passed={self.passed}, category={self.category})"


# ============================================================================
# Section 18 — Difficulty dataclasses
# ============================================================================


@dataclass
class DifficultyBreakdown:
    """Detailed difficulty scoring breakdown."""

    length_component: float = 0.0
    keyword_component: float = 0.0
    operation_component: float = 0.0
    depth_component: float = 0.0

    @property
    def total(self) -> float:
        return min(
            self.length_component
            + self.keyword_component
            + self.operation_component
            + self.depth_component,
            1.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "length_component": self.length_component,
            "keyword_component": self.keyword_component,
            "operation_component": self.operation_component,
            "depth_component": self.depth_component,
            "total": self.total,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DifficultyBreakdown":
        return cls(
            length_component=data.get("length_component", 0.0),
            keyword_component=data.get("keyword_component", 0.0),
            operation_component=data.get("operation_component", 0.0),
            depth_component=data.get("depth_component", 0.0),
        )

    def clone(self) -> "DifficultyBreakdown":
        return DifficultyBreakdown.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DifficultyBreakdown):
            return NotImplemented
        return self.total == other.total

    def __hash__(self) -> int:
        return hash(self.total)

    def __str__(self) -> str:
        return f"DifficultyBreakdown(total={self.total:.2f})"


# ============================================================================
# Section 19 — Debate dataclasses
# ============================================================================


@dataclass
class AgentResult:
    """Result from a single agent in a debate."""

    agent_id: str
    position: str
    confidence: float = 0.5
    arguments: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ThinkingConfigError(
                f"confidence must be in [0, 1], got {self.confidence}",
                field="confidence",
                value=self.confidence,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "position": self.position,
            "confidence": self.confidence,
            "arguments": self.arguments,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentResult":
        return cls(
            agent_id=data["agent_id"],
            position=data["position"],
            confidence=data.get("confidence", 0.5),
            arguments=data.get("arguments", []),
        )

    def clone(self) -> "AgentResult":
        return AgentResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentResult):
            return NotImplemented
        return self.agent_id == other.agent_id

    def __hash__(self) -> int:
        return hash(self.agent_id)

    def __str__(self) -> str:
        return f"AgentResult(id={self.agent_id}, conf={self.confidence:.2f})"


@dataclass
class DebateRoundResult:
    """Result of a single debate round."""

    round_number: int
    agents: list[AgentResult] = field(default_factory=list)
    consensus_reached: bool = False
    winning_position: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_number": self.round_number,
            "agents": [a.to_dict() for a in self.agents],
            "consensus_reached": self.consensus_reached,
            "winning_position": self.winning_position,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DebateRoundResult":
        return cls(
            round_number=data["round_number"],
            agents=[AgentResult.from_dict(a) for a in data.get("agents", [])],
            consensus_reached=data.get("consensus_reached", False),
            winning_position=data.get("winning_position"),
        )

    def clone(self) -> "DebateRoundResult":
        return DebateRoundResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DebateRoundResult):
            return NotImplemented
        return (
            self.round_number == other.round_number
            and self.consensus_reached == other.consensus_reached
        )

    def __hash__(self) -> int:
        return hash(self.round_number)

    def __str__(self) -> str:
        return f"DebateRound(round={self.round_number}, consensus={self.consensus_reached})"


# ============================================================================
# Section 20 — Causal dataclasses
# ============================================================================


@dataclass
class CausalEdge:
    """A single causal relationship edge."""

    cause: str
    effect: str
    strength: float = 0.5
    confidence: float = 0.5

    def __post_init__(self) -> None:
        for field_name, value in (("strength", self.strength), ("confidence", self.confidence)):
            if not 0.0 <= value <= 1.0:
                raise ThinkingConfigError(
                    f"{field_name} must be in [0, 1], got {value}",
                    field=field_name,
                    value=value,
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cause": self.cause,
            "effect": self.effect,
            "strength": self.strength,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CausalEdge":
        return cls(
            cause=data["cause"],
            effect=data["effect"],
            strength=data.get("strength", 0.5),
            confidence=data.get("confidence", 0.5),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalEdge):
            return NotImplemented
        return self.cause == other.cause and self.effect == other.effect

    def __hash__(self) -> int:
        return hash((self.cause, self.effect))

    def __str__(self) -> str:
        return f"CausalEdge({self.cause} -> {self.effect}, strength={self.strength})"


@dataclass
class CausalResult:
    """Result of causal reasoning."""

    edges: list[CausalEdge] = field(default_factory=list)
    root_causes: list[str] = field(default_factory=list)
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "edges": [e.to_dict() for e in self.edges],
            "root_causes": self.root_causes,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CausalResult":
        return cls(
            edges=[CausalEdge.from_dict(e) for e in data.get("edges", [])],
            root_causes=data.get("root_causes", []),
            confidence=data.get("confidence", 0.5),
        )

    def clone(self) -> "CausalResult":
        return CausalResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalResult):
            return NotImplemented
        return self.edges == other.edges

    def __hash__(self) -> int:
        return hash(tuple(sorted(e.cause + "->" + e.effect for e in self.edges)))

    def __str__(self) -> str:
        return f"CausalResult(edges={len(self.edges)}, root_causes={len(self.root_causes)})"


__all__ += [
    # Section 7 — Strategy results
    "StrategyResult",
    "StrategyConfig",
    "StrategyMetrics",
    # Section 8 — Controller results
    "ControllerResult",
    # Section 9 — Validation results
    "ValidationError",
    "ValidationResult",
    # Section 10 — Tool results
    "ToolCall",
    "ToolResult",
    # Section 11 — Claim verification
    "Claim",
    "ClaimVerificationResult",
    # Section 12 — Quality results
    "QualityBreakdown",
    "QualityResult",
    # Section 13 — Memory
    "MemoryEntry",
    "MemoryQuery",
    "MemoryResult",
    # Section 14 — Trace
    "TraceEntry",
    "TraceSummary",
    # Section 15 — Streaming
    "StreamingChunk",
    "StreamingResult",
    # Section 16 — Batch
    "BatchItem",
    "BatchResult",
    # Section 17 — Safety
    "SafetyResult",
    # Section 18 — Difficulty
    "DifficultyBreakdown",
    # Section 19 — Debate
    "AgentResult",
    "DebateRoundResult",
    # Section 20 — Causal
    "CausalEdge",
    "CausalResult",
]
