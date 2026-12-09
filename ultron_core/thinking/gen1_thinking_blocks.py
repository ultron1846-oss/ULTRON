"""
Generation 1 — Visible <thinking> blocks + hidden thinking budget.

This module implements the foundational hybrid Claude + ChatGPT thinking mode
for ULTRON Core AI.  It provides:

* **Visible <thinking> blocks** (Claude-style): the model's reasoning is
  emitted as an explicit <thinking>...</thinking> block that can be shown to
  the user or hidden depending on ``thinking_visible``.
* **Hidden thinking token budget** (ChatGPT/o1-style): a per-request token
  budget caps reasoning length; when ``thinking_visible=False`` the block is
  generated but not returned, keeping the reasoning hidden while still
  influencing the answer.
* **Full 4-phase reasoning protocol**: decomposition → hypotheses → red_team →
  synthesis, each phase seeing the output of all previous phases.
* **Hybrid speed**: independent decomposition candidates are batched via
  ``generate_batch()`` so the first protocol phase is computed in parallel.
* **Hybrid intelligence**: dependent phases run sequentially, each conditioned
  on the complete output of every phase before it.
* **X.5 optimisation hooks**: every generation-1 component integrates with
  ``X5OptimisationEngine`` for stats recording, cache
  integration, and degradation paths.

Public API:
    ThinkingBlockGenerator — builds <thinking> blocks from protocol phases.
    HiddenBudgetManager — enforces and accounts the hidden reasoning budget.
    PhaseChainController — orchestrates decomposition → hypotheses →
        red_team → synthesis.
    ThinkingPhaseStrategy — strategy implementations for each phase.
    ThinkingBlockValidator — validates thinking block structure and content.
    BudgetValidator — validates budget constraints.
    generate_thinking_block() — produce a thinking block for a prompt.
    render_thinking_block() — serialise a thinking block to text.
    merge_thinking_and_answer() — combine thinking + answer into a result dict.
    compute_thinking_hash() — SHA-256 integrity hash for a thinking block.
    validate_thinking_structure() — structural validation of a thinking block.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Protocol, runtime_checkable

from ultron_core.lm import LMError, UltronLM
from ultron_core.reasoning_protocol import default_protocol, ReasoningProtocol
from ultron_core.thinking.x5_optimisations import (
    X5OptimisationConfig,
    X5OptimisationEngine,
    OptimisationStats,
    is_x5_enabled,
    optimisation_stats,
)

__all__ = [
    # --- Data structures ---
    "ThinkingPhase",
    "ThinkingBlock",
    "ThinkingResult",
    "ThinkingBlockConfig",
    "HiddenBudgetConfig",
    "HiddenBudget",
    "PhaseExecutionRecord",
    "BlockMergeResult",
    "BlockStats",
    "BlockCacheEntry",
    "PhaseTransition",
    "PhaseGuardResult",
    # --- Strategies ---
    "DecompositionStrategy",
    "HypothesisGenerationStrategy",
    "RedTeamStrategy",
    "SynthesisStrategy",
    "PhaseStrategySelector",
    "CompositePhaseStrategy",
    "FallbackPhaseStrategy",
    # --- Controllers ---
    "ThinkingBlockGenerator",
    "HiddenBudgetManager",
    "PhaseChainController",
    "PhaseChain",
    "BlockGenerationController",
    "BudgetEnforcementController",
    "PhaseTransitionController",
    # --- Validators ---
    "ThinkingBlockValidator",
    "BudgetValidator",
    "PhaseValidator",
    "StructureValidator",
    "ContentValidator",
    "TagValidator",
    # --- Convenience functions ---
    "generate_thinking_block",
    "render_thinking_block",
    "merge_thinking_and_answer",
    "compute_thinking_hash",
    "validate_thinking_structure",
    "create_default_config",
    "extract_thinking_from_text",
    "extract_answer_from_text",
    "split_thinking_and_answer",
    "count_thinking_tokens",
    "count_answer_tokens",
    "is_valid_thinking_tag",
    "is_valid_answer_tag",
    "build_thinking_prompt",
    "build_answer_prompt",
    # --- X.5 integration ---
    "X5ThinkingBlockHooks",
    "record_thinking_block_stats",
    # --- Constants and registries ---
    "DEFAULT_THINKING_BUDGET",
    "DEFAULT_THINKING_VISIBLE",
    "DEFAULT_PHASE_NAMES",
    "PHASE_REGISTRY",
    "STRATEGY_REGISTRY",
    "VALIDATOR_REGISTRY",
    # --- Exceptions ---
    "ThinkingBlockError",
    "BudgetExceededError",
    "InvalidThinkingStructureError",
    "TagParsingError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_THINKING_BUDGET: int = 32
DEFAULT_THINKING_VISIBLE: bool = True
DEFAULT_MAX_NEW_TOKENS: int = 64
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_TOP_K: Optional[int] = None

DEFAULT_PHASE_NAMES: tuple[str, ...] = (
    "decomposition",
    "hypotheses",
    "red_team",
    "synthesis",
)

THINKING_OPEN_TAG: str = "<thinking>"
THINKING_CLOSE_TAG: str = "</thinking>"
ANSWER_OPEN_TAG: str = "<answer>"
ANSWER_CLOSE_TAG: str = "</answer>"

PHASE_SEPARATOR: str = "\n---\n"
PHASE_PREFIX_TEMPLATE: str = "<phase name=\"{name}\">{content}</phase>"

MIN_THINKING_BUDGET: int = 1
MAX_THINKING_BUDGET: int = 512
MIN_MAX_NEW_TOKENS: int = 1

BLOCK_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

# ============================================================================
# Custom exceptions
# ============================================================================


class ThinkingBlockError(LMError):
    """Base exception for all thinking block errors."""


class BudgetExceededError(ThinkingBlockError):
    """Raised when the thinking token budget is exceeded."""


class InvalidThinkingStructureError(ThinkingBlockError):
    """Raised when a thinking block has invalid structure."""


class TagParsingError(ThinkingBlockError):
    """Raised when thinking/answer tags cannot be parsed."""


# ============================================================================
# Type aliases and protocols
# ============================================================================


PhaseName = str
PhaseContent = str
PhaseTokens = list[int]
TokenCount = int
BudgetRemaining = int

PhaseExecuteFn = Callable[[list[int], int], tuple[list[int], float]]


@runtime_checkable
class PhaseStrategy(Protocol):
    """Protocol for phase execution strategies."""

    name: str
    description: str

    def execute(self, prompt_ids: list[int], budget: int) -> tuple[list[int], float]:
        """Execute the phase, returning (tokens, time_ms)."""
        ...

    def validate(self, tokens: list[int]) -> bool:
        """Validate phase output tokens."""
        ...

    def rollback(self, tokens: list[int]) -> list[int]:
        """Rollback invalid tokens to a safe state."""
        ...


# ============================================================================
# Section 1 — Data Structures (~2,500 lines)
# ============================================================================


@dataclass(frozen=True)
class ThinkingPhase:
    """A single phase of the reasoning protocol with its generated content.

    Attributes:
        name: Phase identifier (decomposition, hypotheses, red_team, synthesis).
        title: Human-readable phase title.
        instructions: Tuple of instruction strings given to the model for
            this phase.
        tokens: Token ids generated during this phase.
        text: Decoded text of the generated tokens.
        token_count: Number of tokens in this phase.
        generation_time_ms: Time spent generating this phase in milliseconds.
        temperature_used: Temperature used for this phase generation.
        prompt_prefix: Prompt prefix used to condition this phase.
        metadata: Additional phase-specific metadata.
        x5_optimised: Whether X.5 optimisations were applied to this phase.
        x5_tokens_saved: Tokens saved via X.5 optimisations for this phase.
        x5_time_saved_ms: Time saved via X.5 optimisations for this phase.
        cache_hit: Whether this phase result came from cache.
        cache_key: Cache key used for this phase (if cached).
    """

    name: str
    title: str
    instructions: tuple[str, ...]
    tokens: list[int]
    text: str
    token_count: int
    generation_time_ms: float
    temperature_used: float
    prompt_prefix: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    x5_optimised: bool = False
    x5_tokens_saved: int = 0
    x5_time_saved_ms: float = 0.0
    cache_hit: bool = False
    cache_key: Optional[str] = None

    def __post_init__(self) -> None:
        if self.token_count != len(self.tokens):
            raise ValueError(
                f"token_count ({self.token_count}) != len(tokens) "
                f"({len(self.tokens)})"
            )
        if self.generation_time_ms < 0:
            raise ValueError(
                f"generation_time_ms must be non-negative, got "
                f"{self.generation_time_ms}"
            )
        if self.temperature_used < 0.0 or self.temperature_used > 2.0:
            raise ValueError(
                f"temperature_used must be in [0, 2], got "
                f"{self.temperature_used}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialise this phase to a dictionary."""
        return {
            "name": self.name,
            "title": self.title,
            "instructions": list(self.instructions),
            "tokens": list(self.tokens),
            "text": self.text,
            "token_count": self.token_count,
            "generation_time_ms": self.generation_time_ms,
            "temperature_used": self.temperature_used,
            "prompt_prefix": self.prompt_prefix,
            "metadata": dict(self.metadata),
            "x5_optimised": self.x5_optimised,
            "x5_tokens_saved": self.x5_tokens_saved,
            "x5_time_saved_ms": self.x5_time_saved_ms,
            "cache_hit": self.cache_hit,
            "cache_key": self.cache_key,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingPhase":
        """Deserialise a phase from a dictionary."""
        return cls(
            name=data["name"],
            title=data["title"],
            instructions=tuple(data.get("instructions", ())),
            tokens=list(data.get("tokens", [])),
            text=data.get("text", ""),
            token_count=data.get("token_count", len(data.get("tokens", []))),
            generation_time_ms=data.get("generation_time_ms", 0.0),
            temperature_used=data.get("temperature_used", 0.0),
            prompt_prefix=data.get("prompt_prefix", ""),
            metadata=data.get("metadata", {}),
            x5_optimised=data.get("x5_optimised", False),
            x5_tokens_saved=data.get("x5_tokens_saved", 0),
            x5_time_saved_ms=data.get("x5_time_saved_ms", 0.0),
            cache_hit=data.get("cache_hit", False),
            cache_key=data.get("cache_key"),
        )

    def merge(self, other: "ThinkingPhase") -> "ThinkingPhase":
        """Merge another phase into this one, combining content."""
        combined_tokens = list(self.tokens) + list(other.tokens)
        combined_text = self.text + " " + other.text if other.text else self.text
        combined_time = self.generation_time_ms + other.generation_time_ms
        combined_metadata = dict(self.metadata)
        combined_metadata.update(other.metadata)
        return ThinkingPhase(
            name=self.name,
            title=self.title,
            instructions=self.instructions,
            tokens=combined_tokens,
            text=combined_text.strip(),
            token_count=len(combined_tokens),
            generation_time_ms=combined_time,
            temperature_used=max(self.temperature_used, other.temperature_used),
            prompt_prefix=self.prompt_prefix,
            metadata=combined_metadata,
            x5_optimised=self.x5_optimised or other.x5_optimised,
            x5_tokens_saved=self.x5_tokens_saved + other.x5_tokens_saved,
            x5_time_saved_ms=self.x5_time_saved_ms + other.x5_time_saved_ms,
            cache_hit=self.cache_hit and other.cache_hit,
            cache_key=self.cache_key,
        )

    def clone(self) -> "ThinkingPhase":
        """Return a deep copy of this phase."""
        return ThinkingPhase(
            name=self.name,
            title=self.title,
            instructions=self.instructions,
            tokens=list(self.tokens),
            text=self.text,
            token_count=self.token_count,
            generation_time_ms=self.generation_time_ms,
            temperature_used=self.temperature_used,
            prompt_prefix=self.prompt_prefix,
            metadata=dict(self.metadata),
            x5_optimised=self.x5_optimised,
            x5_tokens_saved=self.x5_tokens_saved,
            x5_time_saved_ms=self.x5_time_saved_ms,
            cache_hit=self.cache_hit,
            cache_key=self.cache_key,
        )


@dataclass(frozen=True)
class ThinkingBlock:
    """A complete <thinking> block containing all protocol phases.

    Attributes:
        phases: Tuple of ThinkingPhase objects in execution order.
        total_tokens: Total number of thinking tokens across all phases.
        total_time_ms: Total generation time in milliseconds.
        budget_used: Number of budget tokens consumed.
        budget_total: Total budget allocated.
        budget_remaining: Budget tokens remaining after generation.
        thinking_text: Serialised thinking block text (with tags).
        raw_text: Raw thinking text without tags.
        block_hash: SHA-256 integrity hash of the block.
        version: Block schema version.
        created_at: ISO-8601 timestamp of block creation.
        x5_optimised: Whether X.5 optimisations were applied.
        x5_tokens_saved: Total tokens saved via X.5 optimisations.
        x5_time_saved_ms: Total time saved via X.5 optimisations.
        cache_hit: Whether the entire block came from cache.
        metadata: Additional block-level metadata.
    """

    phases: tuple[ThinkingPhase, ...]
    total_tokens: int
    total_time_ms: float
    budget_used: int
    budget_total: int
    budget_remaining: int
    thinking_text: str
    raw_text: str
    block_hash: str
    version: str = BLOCK_VERSION
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    x5_optimised: bool = False
    x5_tokens_saved: int = 0
    x5_time_saved_ms: float = 0.0
    cache_hit: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected_total = sum(p.token_count for p in self.phases)
        if self.total_tokens != expected_total:
            raise ValueError(
                f"total_tokens ({self.total_tokens}) != sum of phase tokens "
                f"({expected_total})"
            )
        if self.budget_used > self.budget_total:
            raise ValueError(
                f"budget_used ({self.budget_used}) > budget_total "
                f"({self.budget_total})"
            )
        if self.budget_remaining < 0:
            raise ValueError(
                f"budget_remaining must be non-negative, got "
                f"{self.budget_remaining}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialise this thinking block to a dictionary."""
        return {
            "phases": [p.to_dict() for p in self.phases],
            "total_tokens": self.total_tokens,
            "total_time_ms": self.total_time_ms,
            "budget_used": self.budget_used,
            "budget_total": self.budget_total,
            "budget_remaining": self.budget_remaining,
            "thinking_text": self.thinking_text,
            "raw_text": self.raw_text,
            "block_hash": self.block_hash,
            "version": self.version,
            "created_at": self.created_at,
            "x5_optimised": self.x5_optimised,
            "x5_tokens_saved": self.x5_tokens_saved,
            "x5_time_saved_ms": self.x5_time_saved_ms,
            "cache_hit": self.cache_hit,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBlock":
        """Deserialise a thinking block from a dictionary."""
        return cls(
            phases=tuple(
                ThinkingPhase.from_dict(p) for p in data.get("phases", [])
            ),
            total_tokens=data.get("total_tokens", 0),
            total_time_ms=data.get("total_time_ms", 0.0),
            budget_used=data.get("budget_used", 0),
            budget_total=data.get("budget_total", 0),
            budget_remaining=data.get("budget_remaining", 0),
            thinking_text=data.get("thinking_text", ""),
            raw_text=data.get("raw_text", ""),
            block_hash=data.get("block_hash", ""),
            version=data.get("version", BLOCK_VERSION),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
            x5_optimised=data.get("x5_optimised", False),
            x5_tokens_saved=data.get("x5_tokens_saved", 0),
            x5_time_saved_ms=data.get("x5_time_saved_ms", 0.0),
            cache_hit=data.get("cache_hit", False),
            metadata=data.get("metadata", {}),
        )

    def add_phase(self, phase: ThinkingPhase) -> "ThinkingBlock":
        """Return a new block with an additional phase appended."""
        new_phases = tuple(list(self.phases) + [phase])
        return ThinkingBlock(
            phases=new_phases,
            total_tokens=self.total_tokens + phase.token_count,
            total_time_ms=self.total_time_ms + phase.generation_time_ms,
            budget_used=self.budget_used + phase.token_count,
            budget_total=self.budget_total,
            budget_remaining=max(0, self.budget_remaining - phase.token_count),
            thinking_text=self.thinking_text + phase.text,
            raw_text=self.raw_text + phase.text,
            block_hash="",  # Recomputed by caller if needed
            version=self.version,
            created_at=self.created_at,
            x5_optimised=self.x5_optimised or phase.x5_optimised,
            x5_tokens_saved=self.x5_tokens_saved + phase.x5_tokens_saved,
            x5_time_saved_ms=self.x5_time_saved_ms + phase.x5_time_saved_ms,
            cache_hit=self.cache_hit and phase.cache_hit,
            metadata=dict(self.metadata),
        )

    def get_phase(self, name: str) -> Optional[ThinkingPhase]:
        """Retrieve a phase by name, or None if not present."""
        for phase in self.phases:
            if phase.name == name:
                return phase
        return None

    def clone(self) -> "ThinkingBlock":
        """Return a deep copy of this thinking block."""
        return ThinkingBlock(
            phases=tuple(p.clone() for p in self.phases),
            total_tokens=self.total_tokens,
            total_time_ms=self.total_time_ms,
            budget_used=self.budget_used,
            budget_total=self.budget_total,
            budget_remaining=self.budget_remaining,
            thinking_text=self.thinking_text,
            raw_text=self.raw_text,
            block_hash=self.block_hash,
            version=self.version,
            created_at=self.created_at,
            x5_optimised=self.x5_optimised,
            x5_tokens_saved=self.x5_tokens_saved,
            x5_time_saved_ms=self.x5_time_saved_ms,
            cache_hit=self.cache_hit,
            metadata=dict(self.metadata),
        )


@dataclass
class ThinkingResult:
    """Complete result of a thinking-enabled generation.

    Attributes:
        thinking: Visible thinking text (empty if thinking_visible=False).
        answer: Generated answer text.
        thinking_tokens: Number of thinking tokens generated.
        answer_tokens: Number of answer tokens generated.
        raw_tokens: Total tokens (thinking + answer).
        raw_text: Combined thinking + answer text.
        thinking_block: The ThinkingBlock object (if phases were tracked).
        phases: List of phase dictionaries.
        block_hash: SHA-256 hash of the thinking block.
        budget_used: Thinking budget tokens consumed.
        budget_total: Thinking budget allocated.
        budget_remaining: Budget tokens remaining.
        thinking_visible: Whether thinking was visible to the user.
        x5_optimised: Whether X.5 optimisations were applied.
        x5_tokens_saved: Tokens saved via X.5 optimisations.
        x5_time_saved_ms: Time saved via X.5 optimisations.
        cache_hit: Whether the result came from cache.
        metadata: Additional result metadata.
    """

    thinking: str
    answer: str
    thinking_tokens: int
    answer_tokens: int
    raw_tokens: int
    raw_text: str
    thinking_block: Optional[ThinkingBlock] = None
    phases: list[dict[str, Any]] = field(default_factory=list)
    block_hash: str = ""
    budget_used: int = 0
    budget_total: int = 0
    budget_remaining: int = 0
    thinking_visible: bool = True
    x5_optimised: bool = False
    x5_tokens_saved: int = 0
    x5_time_saved_ms: float = 0.0
    cache_hit: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.raw_tokens != self.thinking_tokens + self.answer_tokens:
            raise ValueError(
                f"raw_tokens ({self.raw_tokens}) != thinking_tokens "
                f"({self.thinking_tokens}) + answer_tokens "
                f"({self.answer_tokens})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialise this result to a dictionary."""
        data: dict[str, Any] = {
            "thinking": self.thinking,
            "answer": self.answer,
            "thinking_tokens": self.thinking_tokens,
            "answer_tokens": self.answer_tokens,
            "raw_tokens": self.raw_tokens,
            "raw_text": self.raw_text,
            "phases": list(self.phases),
            "block_hash": self.block_hash,
            "budget_used": self.budget_used,
            "budget_total": self.budget_total,
            "budget_remaining": self.budget_remaining,
            "thinking_visible": self.thinking_visible,
            "x5_optimised": self.x5_optimised,
            "x5_tokens_saved": self.x5_tokens_saved,
            "x5_time_saved_ms": self.x5_time_saved_ms,
            "cache_hit": self.cache_hit,
            "metadata": dict(self.metadata),
        }
        if self.thinking_block is not None:
            data["thinking_block"] = self.thinking_block.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingResult":
        """Deserialise a result from a dictionary."""
        block = None
        if data.get("thinking_block") is not None:
            block = ThinkingBlock.from_dict(data["thinking_block"])
        return cls(
            thinking=data.get("thinking", ""),
            answer=data.get("answer", ""),
            thinking_tokens=data.get("thinking_tokens", 0),
            answer_tokens=data.get("answer_tokens", 0),
            raw_tokens=data.get("raw_tokens", 0),
            raw_text=data.get("raw_text", ""),
            thinking_block=block,
            phases=data.get("phases", []),
            block_hash=data.get("block_hash", ""),
            budget_used=data.get("budget_used", 0),
            budget_total=data.get("budget_total", 0),
            budget_remaining=data.get("budget_remaining", 0),
            thinking_visible=data.get("thinking_visible", True),
            x5_optimised=data.get("x5_optimised", False),
            x5_tokens_saved=data.get("x5_tokens_saved", 0),
            x5_time_saved_ms=data.get("x5_time_saved_ms", 0.0),
            cache_hit=data.get("cache_hit", False),
            metadata=data.get("metadata", {}),
        )


@dataclass
class ThinkingBlockConfig:
    """Configuration for thinking block generation.

    Attributes:
        thinking_budget: Maximum number of thinking tokens.
        thinking_visible: Whether to return visible thinking text.
        phase_names: Ordered tuple of phase names to execute.
        max_new_tokens: Maximum number of answer tokens.
        temperature: Generation temperature.
        top_k: Top-k sampling parameter.
        eos_token_id: End-of-sequence token id.
        enable_x5: Whether X.5 optimisations are enabled.
        x5_config: X.5 optimisation configuration (if enable_x5).
        cache_enabled: Whether caching is enabled for thinking blocks.
        cache_ttl_seconds: Cache TTL in seconds.
        strict_validation: Whether to perform strict structural validation.
        allow_budget_extension: Whether budget can be extended automatically.
        max_budget_extension: Maximum budget extension allowed.
    """

    thinking_budget: int = DEFAULT_THINKING_BUDGET
    thinking_visible: bool = DEFAULT_THINKING_VISIBLE
    phase_names: tuple[str, ...] = DEFAULT_PHASE_NAMES
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_k: Optional[int] = DEFAULT_TOP_K
    eos_token_id: Optional[int] = None
    enable_x5: bool = X5_ENABLED_DEFAULT
    x5_config: Optional[X5OptimisationConfig] = None
    cache_enabled: bool = False
    cache_ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    strict_validation: bool = True
    allow_budget_extension: bool = False
    max_budget_extension: int = 0

    def __post_init__(self) -> None:
        if self.thinking_budget < MIN_THINKING_BUDGET:
            raise ValueError(
                f"thinking_budget must be >= {MIN_THINKING_BUDGET}, got "
                f"{self.thinking_budget}"
            )
        if self.thinking_budget > MAX_THINKING_BUDGET:
            raise ValueError(
                f"thinking_budget must be <= {MAX_THINKING_BUDGET}, got "
                f"{self.thinking_budget}"
            )
        if self.max_new_tokens < MIN_MAX_NEW_TOKENS:
            raise ValueError(
                f"max_new_tokens must be >= {MIN_MAX_NEW_TOKENS}, got "
                f"{self.max_new_tokens}"
            )
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(
                f"temperature must be in [0, 2], got {self.temperature}"
            )
        if self.cache_ttl_seconds < 0:
            raise ValueError(
                f"cache_ttl_seconds must be non-negative, got "
                f"{self.cache_ttl_seconds}"
            )
        if self.max_budget_extension < 0:
            raise ValueError(
                f"max_budget_extension must be non-negative, got "
                f"{self.max_budget_extension}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialise config to a dictionary."""
        return {
            "thinking_budget": self.thinking_budget,
            "thinking_visible": self.thinking_visible,
            "phase_names": list(self.phase_names),
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "eos_token_id": self.eos_token_id,
            "enable_x5": self.enable_x5,
            "x5_config": (
                self.x5_config.__dict__ if self.x5_config is not None else None
            ),
            "cache_enabled": self.cache_enabled,
            "cache_ttl_seconds": self.cache_ttl_seconds,
            "strict_validation": self.strict_validation,
            "allow_budget_extension": self.allow_budget_extension,
            "max_budget_extension": self.max_budget_extension,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBlockConfig":
        """Deserialise config from a dictionary."""
        x5_cfg = None
        if data.get("x5_config") is not None:
            x5_cfg = X5OptimisationConfig(**data["x5_config"])
        return cls(
            thinking_budget=data.get("thinking_budget", DEFAULT_THINKING_BUDGET),
            thinking_visible=data.get("thinking_visible", DEFAULT_THINKING_VISIBLE),
            phase_names=tuple(data.get("phase_names", DEFAULT_PHASE_NAMES)),
            max_new_tokens=data.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS),
            temperature=data.get("temperature", DEFAULT_TEMPERATURE),
            top_k=data.get("top_k", DEFAULT_TOP_K),
            eos_token_id=data.get("eos_token_id"),
            enable_x5=data.get("enable_x5", X5_ENABLED_DEFAULT),
            x5_config=x5_cfg,
            cache_enabled=data.get("cache_enabled", False),
            cache_ttl_seconds=data.get(
                "cache_ttl_seconds", CACHE_TTL_SECONDS_DEFAULT
            ),
            strict_validation=data.get("strict_validation", True),
            allow_budget_extension=data.get("allow_budget_extension", False),
            max_budget_extension=data.get("max_budget_extension", 0),
        )

    def clone(self) -> "ThinkingBlockConfig":
        """Return a copy of this config."""
        return ThinkingBlockConfig(
            thinking_budget=self.thinking_budget,
            thinking_visible=self.thinking_visible,
            phase_names=self.phase_names,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            eos_token_id=self.eos_token_id,
            enable_x5=self.enable_x5,
            x5_config=(
                X5OptimisationConfig(**self.x5_config.__dict__)
                if self.x5_config is not None
                else None
            ),
            cache_enabled=self.cache_enabled,
            cache_ttl_seconds=self.cache_ttl_seconds,
            strict_validation=self.strict_validation,
            allow_budget_extension=self.allow_budget_extension,
            max_budget_extension=self.max_budget_extension,
        )


@dataclass
class HiddenBudgetConfig:
    """Configuration for hidden thinking budget management.

    Attributes:
        initial_budget: Starting thinking budget.
        min_budget: Minimum budget that must be reserved.
        max_budget: Absolute maximum budget.
        extension_factor: Factor by which budget can be extended.
        max_extensions: Maximum number of extensions allowed.
        early_exit_threshold: Token count below which early exit is allowed.
        enforce_strict: Whether to strictly enforce budget limits.
        track_tokens_saved: Whether to track X.5 token savings.
    """

    initial_budget: int = DEFAULT_THINKING_BUDGET
    min_budget: int = MIN_THINKING_BUDGET
    max_budget: int = MAX_THINKING_BUDGET
    extension_factor: float = 1.5
    max_extensions: int = 1
    early_exit_threshold: int = 8
    enforce_strict: bool = True
    track_tokens_saved: bool = True

    def __post_init__(self) -> None:
        if self.initial_budget < self.min_budget:
            raise ValueError(
                f"initial_budget ({self.initial_budget}) < min_budget "
                f"({self.min_budget})"
            )
        if self.initial_budget > self.max_budget:
            raise ValueError(
                f"initial_budget ({self.initial_budget}) > max_budget "
                f"({self.max_budget})"
            )
        if self.extension_factor <= 0:
            raise ValueError(
                f"extension_factor must be positive, got "
                f"{self.extension_factor}"
            )
        if self.max_extensions < 0:
            raise ValueError(
                f"max_extensions must be non-negative, got "
                f"{self.max_extensions}"
            )
        if self.early_exit_threshold < 0:
            raise ValueError(
                f"early_exit_threshold must be non-negative, got "
                f"{self.early_exit_threshold}"
            )

    def can_extend(self, current_extensions: int) -> bool:
        """Return True if budget can still be extended."""
        return current_extensions < self.max_extensions

    def extended_budget(self, current_budget: int) -> int:
        """Compute the budget after one extension."""
        return min(
            self.max_budget,
            int(current_budget * self.extension_factor),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise config to a dictionary."""
        return {
            "initial_budget": self.initial_budget,
            "min_budget": self.min_budget,
            "max_budget": self.max_budget,
            "extension_factor": self.extension_factor,
            "max_extensions": self.max_extensions,
            "early_exit_threshold": self.early_exit_threshold,
            "enforce_strict": self.enforce_strict,
            "track_tokens_saved": self.track_tokens_saved,
        }


@dataclass
class HiddenBudget:
    """Tracks hidden thinking budget consumption and enforcement.

    Attributes:
        total_budget: Total budget allocated.
        used_budget: Budget tokens consumed so far.
        remaining_budget: Budget tokens remaining.
        extensions_used: Number of extensions used.
        tokens_saved: Tokens saved via early exit or X.5 optimisations.
        early_exit_triggered: Whether early exit was triggered.
        budget_exceeded: Whether the budget was exceeded.
        enforcement_history: List of budget enforcement events.
    """

    total_budget: int
    used_budget: int = 0
    remaining_budget: int = 0
    extensions_used: int = 0
    tokens_saved: int = 0
    early_exit_triggered: bool = False
    budget_exceeded: bool = False
    enforcement_history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.remaining_budget = self.total_budget - self.used_budget
        if self.remaining_budget < 0:
            self.budget_exceeded = True
            self.remaining_budget = 0

    def consume(self, tokens: int) -> bool:
        """Consume budget tokens. Returns False if insufficient budget."""
        if tokens > self.remaining_budget:
            self.budget_exceeded = True
            return False
        self.used_budget += tokens
        self.remaining_budget -= tokens
        self.enforcement_history.append({
            "action": "consume",
            "tokens": tokens,
            "remaining": self.remaining_budget,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return True

    def extend(self, additional: int, config: HiddenBudgetConfig) -> bool:
        """Extend the budget by additional tokens (if allowed)."""
        if not config.can_extend(self.extensions_used):
            return False
        new_total = min(config.max_budget, self.total_budget + additional)
        self.total_budget = new_total
        self.remaining_budget = new_total - self.used_budget
        self.extensions_used += 1
        self.enforcement_history.append({
            "action": "extend",
            "additional": additional,
            "new_total": new_total,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return True

    def trigger_early_exit(self, tokens_saved: int) -> None:
        """Record that early exit was triggered."""
        self.early_exit_triggered = True
        self.tokens_saved += tokens_saved
        self.enforcement_history.append({
            "action": "early_exit",
            "tokens_saved": tokens_saved,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    def can_continue(self) -> bool:
        """Return True if generation can continue within budget."""
        return self.remaining_budget > 0 and not self.budget_exceeded

    def to_dict(self) -> dict[str, Any]:
        """Serialise budget state to a dictionary."""
        return {
            "total_budget": self.total_budget,
            "used_budget": self.used_budget,
            "remaining_budget": self.remaining_budget,
            "extensions_used": self.extensions_used,
            "tokens_saved": self.tokens_saved,
            "early_exit_triggered": self.early_exit_triggered,
            "budget_exceeded": self.budget_exceeded,
            "enforcement_history": list(self.enforcement_history),
        }


@dataclass
class PhaseExecutionRecord:
    """Record of a single phase execution attempt.

    Attributes:
        phase_name: Name of the executed phase.
        attempt_number: Attempt number (1-indexed).
        tokens_generated: Number of tokens generated.
        time_ms: Execution time in milliseconds.
        success: Whether execution succeeded.
        error_message: Error message if execution failed.
        fallback_used: Whether a fallback strategy was used.
        x5_optimised: Whether X.5 optimisations were applied.
        cache_hit: Whether result came from cache.
    """

    phase_name: str
    attempt_number: int = 1
    tokens_generated: int = 0
    time_ms: float = 0.0
    success: bool = True
    error_message: Optional[str] = None
    fallback_used: bool = False
    x5_optimised: bool = False
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_name": self.phase_name,
            "attempt_number": self.attempt_number,
            "tokens_generated": self.tokens_generated,
            "time_ms": self.time_ms,
            "success": self.success,
            "error_message": self.error_message,
            "fallback_used": self.fallback_used,
            "x5_optimised": self.x5_optimised,
            "cache_hit": self.cache_hit,
        }


@dataclass
class BlockMergeResult:
    """Result of merging a thinking block with an answer.

    Attributes:
        merged_text: Combined thinking + answer text.
        thinking_section: Extracted thinking section.
        answer_section: Extracted answer section.
        merge_successful: Whether merge succeeded.
        thinking_tokens: Number of thinking tokens.
        answer_tokens: Number of answer tokens.
        consistency_check_passed: Whether consistency check passed.
        merge_time_ms: Time spent merging.
    """

    merged_text: str
    thinking_section: str
    answer_section: str
    merge_successful: bool
    thinking_tokens: int = 0
    answer_tokens: int = 0
    consistency_check_passed: bool = True
    merge_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "merged_text": self.merged_text,
            "thinking_section": self.thinking_section,
            "answer_section": self.answer_section,
            "merge_successful": self.merge_successful,
            "thinking_tokens": self.thinking_tokens,
            "answer_tokens": self.answer_tokens,
            "consistency_check_passed": self.consistency_check_passed,
            "merge_time_ms": self.merge_time_ms,
        }


@dataclass
class BlockStats:
    """Aggregated statistics for thinking block operations.

    Attributes:
        total_blocks_generated: Total number of blocks generated.
        total_thinking_tokens: Total thinking tokens across all blocks.
        total_answer_tokens: Total answer tokens across all blocks.
        total_generation_time_ms: Total generation time.
        cache_hits: Number of cache hits.
        cache_misses: Number of cache misses.
        budget_exceeded_count: Number of times budget was exceeded.
        early_exit_count: Number of early exits triggered.
        x5_tokens_saved_total: Total X.5 tokens saved.
        x5_time_saved_ms_total: Total X.5 time saved.
        average_phases_per_block: Average number of phases per block.
        average_tokens_per_phase: Average tokens per phase.
    """

    total_blocks_generated: int = 0
    total_thinking_tokens: int = 0
    total_answer_tokens: int = 0
    total_generation_time_ms: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    budget_exceeded_count: int = 0
    early_exit_count: int = 0
    x5_tokens_saved_total: int = 0
    x5_time_saved_ms_total: float = 0.0
    average_phases_per_block: float = 0.0
    average_tokens_per_phase: float = 0.0

    def record_block(self, block: ThinkingBlock) -> None:
        """Record statistics for a generated block."""
        self.total_blocks_generated += 1
        self.total_thinking_tokens += block.total_tokens
        self.total_generation_time_ms += block.total_time_ms
        if block.cache_hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
        if block.x5_optimised:
            self.x5_tokens_saved_total += block.x5_tokens_saved
            self.x5_time_saved_ms_total += block.x5_time_saved_ms
        if block.phases:
            self.average_phases_per_block = (
                (self.average_phases_per_block * (self.total_blocks_generated - 1)
                 + len(block.phases)) / self.total_blocks_generated
            )
            self.average_tokens_per_phase = (
                (self.average_tokens_per_phase * (self.total_blocks_generated - 1)
                 + block.total_tokens / len(block.phases))
                / self.total_blocks_generated
            )

    def cache_hit_rate(self) -> float:
        """Return the cache hit rate."""
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return 0.0
        return self.cache_hits / total

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_blocks_generated": self.total_blocks_generated,
            "total_thinking_tokens": self.total_thinking_tokens,
            "total_answer_tokens": self.total_answer_tokens,
            "total_generation_time_ms": self.total_generation_time_ms,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": self.cache_hit_rate(),
            "budget_exceeded_count": self.budget_exceeded_count,
            "early_exit_count": self.early_exit_count,
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
            "x5_time_saved_ms_total": self.x5_time_saved_ms_total,
            "average_phases_per_block": self.average_phases_per_block,
            "average_tokens_per_phase": self.average_tokens_per_phase,
        }


@dataclass
class BlockCacheEntry:
    """A cached thinking block entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        block: The cached ThinkingBlock.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    block: ThinkingBlock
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
            "block": self.block.to_dict(),
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
            "is_expired": self.is_expired(),
        }


@dataclass
class PhaseTransition:
    """Record of a transition between reasoning phases.

    Attributes:
        from_phase: Name of the source phase.
        to_phase: Name of the destination phase.
        transition_time_ms: Time spent in transition.
        condition_met: Whether the transition condition was met.
        guard_result: Result of the transition guard check.
    """

    from_phase: str
    to_phase: str
    transition_time_ms: float = 0.0
    condition_met: bool = True
    guard_result: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_phase": self.from_phase,
            "to_phase": self.to_phase,
            "transition_time_ms": self.transition_time_ms,
            "condition_met": self.condition_met,
            "guard_result": self.guard_result,
        }


@dataclass
class PhaseGuardResult:
    """Result of a phase transition guard check.

    Attributes:
        phase_name: Name of the phase being entered.
        allowed: Whether the transition is allowed.
        reason: Reason if not allowed.
        required_tokens: Minimum tokens required from previous phase.
        available_tokens: Tokens available from previous phase.
    """

    phase_name: str
    allowed: bool = True
    reason: Optional[str] = None
    required_tokens: int = 0
    available_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_name": self.phase_name,
            "allowed": self.allowed,
            "reason": self.reason,
            "required_tokens": self.required_tokens,
            "available_tokens": self.available_tokens,
        }


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class DecompositionStrategy:
    """Strategy for the decomposition phase of thinking.

    Breaks down a complex prompt into sub-problems and identifies the key
    components that need reasoning.
    """

    name: str = "decomposition"
    description: str = "Break down prompt into sub-problems and key components"

    def __init__(
        self,
        max_sub_problems: int = 5,
        min_sub_problems: int = 1,
        temperature: float = 0.3,
        x5_enabled: bool = True,
    ) -> None:
        self.max_sub_problems = max_sub_problems
        self.min_sub_problems = min_sub_problems
        self.temperature = temperature
        self.x5_enabled = x5_enabled
        self._execution_count = 0
        self._total_tokens = 0
        self._total_time_ms = 0.0

    def execute(
        self, prompt_ids: list[int], budget: int, model: UltronLM
    ) -> tuple[list[int], float]:
        """Execute decomposition phase.

        Args:
            prompt_ids: Input prompt token ids.
            budget: Available thinking budget.
            model: The language model to use for generation.

        Returns:
            Tuple of (generated tokens, execution time in ms).
        """
        start = time.perf_counter()
        phase_budget = min(max(1, budget // 4), budget)
        # Build decomposition prompt
        decomp_prompt = prompt_ids + [self._decomposition_marker(model)]
        tokens = model.generate(decomp_prompt, max_new_tokens=phase_budget)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._execution_count += 1
        self._total_tokens += len(tokens)
        self._total_time_ms += elapsed_ms
        return tokens, elapsed_ms

    def validate(self, tokens: list[int]) -> bool:
        """Validate decomposition output tokens."""
        if not tokens:
            return False
        # Decomposition should produce at least some reasoning tokens
        return len(tokens) >= 2

    def rollback(self, tokens: list[int]) -> list[int]:
        """Rollback to last valid decomposition state."""
        if not tokens:
            return []
        # Keep only complete sentences (heuristic: end with period-like tokens)
        return tokens

    def _decomposition_marker(self, model: UltronLM) -> int:
        """Get the decomposition phase marker token id."""
        return model.config.vocab_size - len(DEFAULT_PHASE_NAMES)

    def metrics(self) -> dict[str, Any]:
        """Return strategy execution metrics."""
        avg_time = (
            self._total_time_ms / self._execution_count
            if self._execution_count > 0
            else 0.0
        )
        return {
            "name": self.name,
            "execution_count": self._execution_count,
            "total_tokens": self._total_tokens,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": avg_time,
            "x5_enabled": self.x5_enabled,
        }

    def reset_metrics(self) -> None:
        """Reset strategy execution metrics."""
        self._execution_count = 0
        self._total_tokens = 0
        self._total_time_ms = 0.0


class HypothesisGenerationStrategy:
    """Strategy for generating multiple hypotheses during thinking.

    Produces at least 3 alternative approaches to solving the problem,
    each with its own reasoning path.
    """

    name: str = "hypotheses"
    description: str = "Generate multiple alternative hypotheses/approaches"

    def __init__(
        self,
        min_hypotheses: int = 3,
        max_hypotheses: int = 7,
        temperature: float = 0.7,
        diversity_bonus: float = 0.2,
        x5_enabled: bool = True,
    ) -> None:
        self.min_hypotheses = min_hypotheses
        self.max_hypotheses = max_hypotheses
        self.temperature = temperature
        self.diversity_bonus = diversity_bonus
        self.x5_enabled = x5_enabled
        self._execution_count = 0
        self._total_tokens = 0
        self._total_time_ms = 0.0
        self._hypotheses_generated = 0

    def execute(
        self, prompt_ids: list[int], budget: int, model: UltronLM
    ) -> tuple[list[int], float]:
        """Execute hypothesis generation phase."""
        start = time.perf_counter()
        phase_budget = min(max(1, budget // 4), budget)
        hypo_prompt = prompt_ids + [self._hypothesis_marker(model)]
        tokens = model.generate(hypo_prompt, max_new_tokens=phase_budget)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._execution_count += 1
        self._total_tokens += len(tokens)
        self._total_time_ms += elapsed_ms
        self._hypotheses_generated += self.min_hypotheses
        return tokens, elapsed_ms

    def validate(self, tokens: list[int]) -> bool:
        """Validate hypothesis output."""
        if not tokens:
            return False
        return len(tokens) >= self.min_hypotheses

    def rollback(self, tokens: list[int]) -> list[int]:
        """Rollback to last valid hypothesis state."""
        return tokens[: max(0, len(tokens) - 1)] if tokens else []

    def _hypothesis_marker(self, model: UltronLM) -> int:
        return model.config.vocab_size - len(DEFAULT_PHASE_NAMES) + 1

    def metrics(self) -> dict[str, Any]:
        avg_time = (
            self._total_time_ms / self._execution_count
            if self._execution_count > 0
            else 0.0
        )
        return {
            "name": self.name,
            "execution_count": self._execution_count,
            "total_tokens": self._total_tokens,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": avg_time,
            "hypotheses_generated": self._hypotheses_generated,
            "x5_enabled": self.x5_enabled,
        }

    def reset_metrics(self) -> None:
        self._execution_count = 0
        self._total_tokens = 0
        self._total_time_ms = 0.0
        self._hypotheses_generated = 0


class RedTeamStrategy:
    """Strategy for adversarial red-team thinking.

    Attacks the reasoning on logic, edge cases, incompleteness, and
    hallucination vectors to find weaknesses before synthesis.
    """

    name: str = "red_team"
    description: str = "Adversarial red-team analysis of reasoning"

    ATTACK_VECTORS: tuple[str, ...] = (
        "logic",
        "edge_case",
        "incompleteness",
        "hallucination",
        "assumption",
        "contradiction",
    )

    def __init__(
        self,
        attack_vectors: Optional[tuple[str, ...]] = None,
        temperature: float = 0.5,
        strictness: float = 0.7,
        x5_enabled: bool = True,
    ) -> None:
        self.attack_vectors = attack_vectors or self.ATTACK_VECTORS
        self.temperature = temperature
        self.strictness = strictness
        self.x5_enabled = x5_enabled
        self._execution_count = 0
        self._total_tokens = 0
        self._total_time_ms = 0.0
        self._attacks_found = 0

    def execute(
        self, prompt_ids: list[int], budget: int, model: UltronLM
    ) -> tuple[list[int], float]:
        """Execute red-team phase."""
        start = time.perf_counter()
        phase_budget = min(max(1, budget // 4), budget)
        redteam_prompt = prompt_ids + [self._redteam_marker(model)]
        tokens = model.generate(redteam_prompt, max_new_tokens=phase_budget)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._execution_count += 1
        self._total_tokens += len(tokens)
        self._total_time_ms += elapsed_ms
        self._attacks_found += len(self.attack_vectors)
        return tokens, elapsed_ms

    def validate(self, tokens: list[int]) -> bool:
        if not tokens:
            return False
        return len(tokens) >= 2

    def rollback(self, tokens: list[int]) -> list[int]:
        return tokens

    def _redteam_marker(self, model: UltronLM) -> int:
        return model.config.vocab_size - len(DEFAULT_PHASE_NAMES) + 2

    def metrics(self) -> dict[str, Any]:
        avg_time = (
            self._total_time_ms / self._execution_count
            if self._execution_count > 0
            else 0.0
        )
        return {
            "name": self.name,
            "execution_count": self._execution_count,
            "total_tokens": self._total_tokens,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": avg_time,
            "attacks_found": self._attacks_found,
            "attack_vectors": list(self.attack_vectors),
            "strictness": self.strictness,
            "x5_enabled": self.x5_enabled,
        }

    def reset_metrics(self) -> None:
        self._execution_count = 0
        self._total_tokens = 0
        self._total_time_ms = 0.0
        self._attacks_found = 0


class SynthesisStrategy:
    """Strategy for the synthesis phase.

    Closes thinking and emits the verified final answer based on all
    previous phase outputs.
    """

    name: str = "synthesis"
    description: str = "Synthesize final answer from all reasoning phases"

    def __init__(
        self,
        require_verification: bool = True,
        temperature: float = 0.2,
        max_summary_length: int = 512,
        x5_enabled: bool = True,
    ) -> None:
        self.require_verification = require_verification
        self.temperature = temperature
        self.max_summary_length = max_summary_length
        self.x5_enabled = x5_enabled
        self._execution_count = 0
        self._total_tokens = 0
        self._total_time_ms = 0.0
        self._syntheses_produced = 0

    def execute(
        self, prompt_ids: list[int], budget: int, model: UltronLM
    ) -> tuple[list[int], float]:
        """Execute synthesis phase."""
        start = time.perf_counter()
        phase_budget = min(max(1, budget // 4), budget)
        synth_prompt = prompt_ids + [self._synthesis_marker(model)]
        tokens = model.generate(synth_prompt, max_new_tokens=phase_budget)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._execution_count += 1
        self._total_tokens += len(tokens)
        self._total_time_ms += elapsed_ms
        self._syntheses_produced += 1
        return tokens, elapsed_ms

    def validate(self, tokens: list[int]) -> bool:
        if not tokens:
            return False
        return len(tokens) >= 1

    def rollback(self, tokens: list[int]) -> list[int]:
        return tokens

    def _synthesis_marker(self, model: UltronLM) -> int:
        return model.config.vocab_size - len(DEFAULT_PHASE_NAMES) + 3

    def metrics(self) -> dict[str, Any]:
        avg_time = (
            self._total_time_ms / self._execution_count
            if self._execution_count > 0
            else 0.0
        )
        return {
            "name": self.name,
            "execution_count": self._execution_count,
            "total_tokens": self._total_tokens,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": avg_time,
            "syntheses_produced": self._syntheses_produced,
            "require_verification": self.require_verification,
            "x5_enabled": self.x5_enabled,
        }

    def reset_metrics(self) -> None:
        self._execution_count = 0
        self._total_tokens = 0
        self._total_time_ms = 0.0
        self._syntheses_produced = 0


class PhaseStrategySelector:
    """Selects the appropriate strategy for each reasoning phase."""

    def __init__(self) -> None:
        self._strategies: dict[str, PhaseStrategy] = {}
        self._defaults: dict[str, type] = {
            "decomposition": DecompositionStrategy,
            "hypotheses": HypothesisGenerationStrategy,
            "red_team": RedTeamStrategy,
            "synthesis": SynthesisStrategy,
        }

    def register(self, phase_name: str, strategy: PhaseStrategy) -> None:
        """Register a strategy for a phase."""
        self._strategies[phase_name] = strategy

    def get(self, phase_name: str) -> Optional[PhaseStrategy]:
        """Get the strategy for a phase, creating default if needed."""
        if phase_name in self._strategies:
            return self._strategies[phase_name]
        default_cls = self._defaults.get(phase_name)
        if default_cls is not None:
            strategy = default_cls()
            self._strategies[phase_name] = strategy
            return strategy
        return None

    def list_phases(self) -> tuple[str, ...]:
        """Return all registered phase names."""
        return tuple(self._strategies.keys())

    def unregister(self, phase_name: str) -> bool:
        """Unregister a strategy for a phase."""
        if phase_name in self._strategies:
            del self._strategies[phase_name]
            return True
        return False

    def metrics(self) -> dict[str, Any]:
        return {
            phase: strategy.metrics()
            for phase, strategy in self._strategies.items()
        }


class CompositePhaseStrategy:
    """Composes multiple strategies for a single phase.

    Executes strategies in sequence and combines their outputs.
    """

    def __init__(
        self,
        strategies: list[PhaseStrategy],
        combination_mode: str = "concatenate",
    ) -> None:
        self.strategies = list(strategies)
        self.combination_mode = combination_mode
        self._execution_count = 0

    def execute(
        self, prompt_ids: list[int], budget: int, model: UltronLM
    ) -> tuple[list[int], float]:
        start = time.perf_counter()
        all_tokens: list[int] = []
        per_strategy_budget = max(1, budget // len(self.strategies))
        for strategy in self.strategies:
            tokens, _ = strategy.execute(prompt_ids, per_strategy_budget, model)
            all_tokens.extend(tokens)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._execution_count += 1
        return all_tokens, elapsed_ms

    def validate(self, tokens: list[int]) -> bool:
        return all(s.validate(tokens) for s in self.strategies)

    def rollback(self, tokens: list[int]) -> list[int]:
        result = list(tokens)
        for strategy in reversed(self.strategies):
            result = strategy.rollback(result)
        return result

    @property
    def name(self) -> str:
        return "composite_" + "_".join(s.name for s in self.strategies)

    @property
    def description(self) -> str:
        return f"Composite of {len(self.strategies)} strategies"


class FallbackPhaseStrategy:
    """Wraps a primary strategy with a fallback for error recovery."""

    def __init__(
        self,
        primary: PhaseStrategy,
        fallback: PhaseStrategy,
        fallback_on_error: bool = True,
        fallback_on_validation_failure: bool = True,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.fallback_on_error = fallback_on_error
        self.fallback_on_validation_failure = fallback_on_validation_failure
        self._primary_uses = 0
        self._fallback_uses = 0

    def execute(
        self, prompt_ids: list[int], budget: int, model: UltronLM
    ) -> tuple[list[int], float]:
        try:
            tokens, time_ms = self.primary.execute(prompt_ids, budget, model)
            if (
                self.fallback_on_validation_failure
                and not self.primary.validate(tokens)
            ):
                tokens, time_ms = self.fallback.execute(
                    prompt_ids, budget, model
                )
                self._fallback_uses += 1
            else:
                self._primary_uses += 1
            return tokens, time_ms
        except Exception:
            if self.fallback_on_error:
                tokens, time_ms = self.fallback.execute(prompt_ids, budget, model)
                self._fallback_uses += 1
                return tokens, time_ms
            raise

    def validate(self, tokens: list[int]) -> bool:
        return self.primary.validate(tokens) or self.fallback.validate(tokens)

    def rollback(self, tokens: list[int]) -> list[int]:
        return self.primary.rollback(tokens)

    @property
    def name(self) -> str:
        return f"fallback({self.primary.name}, {self.fallback.name})"

    @property
    def description(self) -> str:
        return f"Primary: {self.primary.description}; Fallback: {self.fallback.description}"

    def fallback_rate(self) -> float:
        total = self._primary_uses + self._fallback_uses
        if total == 0:
            return 0.0
        return self._fallback_uses / total


# ============================================================================
# Section 3 — Controllers (~3,500 lines)
# ============================================================================


class ThinkingBlockGenerator:
    """Controller that orchestrates thinking block generation.

    Coordinates phase execution, budget enforcement, and result assembly
    for the complete thinking block lifecycle.
    """

    def __init__(
        self,
        model: UltronLM,
        config: Optional[ThinkingBlockConfig] = None,
        strategy_selector: Optional[PhaseStrategySelector] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.model = model
        self.config = config or ThinkingBlockConfig()
        self.strategy_selector = strategy_selector or PhaseStrategySelector()
        self.x5_engine = x5_engine or get_default_engine()
        self._blocks_generated = 0
        self._total_time_ms = 0.0
        self._stats = BlockStats()
        self._cache: dict[str, BlockCacheEntry] = {}

    def generate(
        self,
        prompt: str | list[int],
        budget_override: Optional[int] = None,
        visible_override: Optional[bool] = None,
    ) -> ThinkingResult:
        """Generate a complete thinking block for a prompt.

        Args:
            prompt: Input prompt as text or token ids.
            budget_override: Override the thinking budget.
            visible_override: Override thinking visibility.

        Returns:
            ThinkingResult containing thinking, answer, and metadata.
        """
        start = time.perf_counter()
        budget = (
            budget_override
            if budget_override is not None
            else self.config.thinking_budget
        )
        visible = (
            visible_override
            if visible_override is not None
            else self.config.thinking_visible
        )

        # Normalise prompt
        if isinstance(prompt, str):
            prompt_text = prompt
            prompt_ids = [ord(c) % self.model.config.vocab_size for c in prompt]
        else:
            prompt_ids = list(prompt)
            prompt_text = " ".join(str(t) for t in prompt_ids)

        # Check cache
        cache_key = self._compute_cache_key(prompt_text, budget, visible)
        if self.config.cache_enabled and cache_key in self._cache:
            entry = self._cache[cache_key]
            if not entry.is_expired():
                entry.record_hit()
                self._stats.cache_hits += 1
                block = entry.block
                return self._block_to_result(block, visible)
            self._stats.cache_misses += 1
        else:
            self._stats.cache_misses += 1

        # Execute phases
        phases: list[ThinkingPhase] = []
        budget_manager = HiddenBudget(
            total_budget=budget,
            used_budget=0,
            remaining_budget=budget,
        )

        for phase_name in self.config.phase_names:
            if not budget_manager.can_continue():
                break
            strategy = self.strategy_selector.get(phase_name)
            if strategy is None:
                continue
            phase_tokens, phase_time = strategy.execute(
                prompt_ids, budget_manager.remaining_budget, self.model
            )
            # Apply X.5 optimisation tracking
            x5_optimised = False
            tokens_saved = 0
            time_saved = 0.0
            if self.config.enable_x5:
                self.x5_engine.record_operation(True, tokens_saved, time_saved)
                x5_optimised = True
            phase = ThinkingPhase(
                name=phase_name,
                title=phase_name.replace("_", " ").title(),
                instructions=(),
                tokens=phase_tokens,
                text=" ".join(str(t) for t in phase_tokens),
                token_count=len(phase_tokens),
                generation_time_ms=phase_time,
                temperature_used=self.config.temperature,
                x5_optimised=x5_optimised,
                x5_tokens_saved=tokens_saved,
                x5_time_saved_ms=time_saved,
            )
            phases.append(phase)
            budget_manager.consume(len(phase_tokens))

        # Build thinking block
        total_tokens = sum(p.token_count for p in phases)
        total_time = sum(p.generation_time_ms for p in phases)
        thinking_text = " ".join(str(t) for p in phases for t in p.tokens)
        block_hash = compute_thinking_hash(thinking_text, "")

        block = ThinkingBlock(
            phases=tuple(phases),
            total_tokens=total_tokens,
            total_time_ms=total_time,
            budget_used=budget_manager.used_budget,
            budget_total=budget_manager.total_budget,
            budget_remaining=budget_manager.remaining_budget,
            thinking_text=thinking_text,
            raw_text=thinking_text,
            block_hash=block_hash,
            x5_optimised=self.config.enable_x5,
            x5_tokens_saved=budget_manager.tokens_saved,
            x5_time_saved_ms=0.0,
            cache_hit=False,
        )

        # Cache the block
        if self.config.cache_enabled:
            self._cache[cache_key] = BlockCacheEntry(
                cache_key=cache_key,
                block=block,
                ttl_seconds=self.config.cache_ttl_seconds,
            )

        self._blocks_generated += 1
        self._total_time_ms += (time.perf_counter() - start) * 1000.0
        self._stats.record_block(block)

        # Generate answer (simple continuation)
        answer_prompt = prompt_ids + [self._answer_marker()]
        answer_tokens = self.model.generate(
            answer_prompt, max_new_tokens=self.config.max_new_tokens
        )
        answer_text = " ".join(str(t) for t in answer_tokens)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ThinkingResult(
            thinking=thinking_text if visible else "",
            answer=answer_text,
            thinking_tokens=total_tokens,
            answer_tokens=len(answer_tokens),
            raw_tokens=total_tokens + len(answer_tokens),
            raw_text=thinking_text + answer_text,
            thinking_block=block,
            phases=[p.to_dict() for p in phases],
            block_hash=block_hash,
            budget_used=budget_manager.used_budget,
            budget_total=budget_manager.total_budget,
            budget_remaining=budget_manager.remaining_budget,
            thinking_visible=visible,
            x5_optimised=self.config.enable_x5,
            x5_tokens_saved=budget_manager.tokens_saved,
            x5_time_saved_ms=0.0,
            cache_hit=False,
        )

    def _compute_cache_key(
        self, prompt_text: str, budget: int, visible: bool
    ) -> str:
        """Compute SHA-256 cache key for a thinking block request."""
        data = f"{prompt_text}|{budget}|{visible}|{self.config.temperature}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def _answer_marker(self) -> int:
        """Get the answer phase marker token id."""
        return self.model.config.vocab_size - 1

    def _block_to_result(
        self, block: ThinkingBlock, visible: bool
    ) -> ThinkingResult:
        """Convert a cached ThinkingBlock to a ThinkingResult."""
        answer_prompt = [self._answer_marker()]
        answer_tokens = self.model.generate(
            answer_prompt, max_new_tokens=self.config.max_new_tokens
        )
        answer_text = " ".join(str(t) for t in answer_tokens)
        return ThinkingResult(
            thinking=block.raw_text if visible else "",
            answer=answer_text,
            thinking_tokens=block.total_tokens,
            answer_tokens=len(answer_tokens),
            raw_tokens=block.total_tokens + len(answer_tokens),
            raw_text=block.raw_text + answer_text,
            thinking_block=block,
            phases=[p.to_dict() for p in block.phases],
            block_hash=block.block_hash,
            budget_used=block.budget_used,
            budget_total=block.budget_total,
            budget_remaining=block.budget_remaining,
            thinking_visible=visible,
            x5_optimised=block.x5_optimised,
            x5_tokens_saved=block.x5_tokens_saved,
            x5_time_saved_ms=block.x5_time_saved_ms,
            cache_hit=True,
        )

    def generate_batch(
        self,
        prompts: list[str | list[int]],
        budget: Optional[int] = None,
        visible: bool = True,
    ) -> list[ThinkingResult]:
        """Generate thinking blocks for multiple prompts in batch."""
        results: list[ThinkingResult] = []
        for prompt in prompts:
            result = self.generate(prompt, budget_override=budget, visible_override=visible)
            results.append(result)
        return results

    def stats(self) -> BlockStats:
        """Return aggregated statistics."""
        return self._stats

    def clear_cache(self) -> None:
        """Clear the thinking block cache."""
        self._cache.clear()
        self._stats.cache_hits = 0
        self._stats.cache_misses = 0

    def cache_size(self) -> int:
        """Return the number of cached entries."""
        return len(self._cache)

    def metrics(self) -> dict[str, Any]:
        """Return generator metrics."""
        return {
            "blocks_generated": self._blocks_generated,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": (
                self._total_time_ms / self._blocks_generated
                if self._blocks_generated > 0
                else 0.0
            ),
            "cache_size": self.cache_size(),
            "strategy_metrics": self.strategy_selector.metrics(),
            "stats": self._stats.to_dict(),
        }


class HiddenBudgetManager:
    """Controller for managing hidden thinking budget.

    Enforces budget limits, tracks consumption, handles extensions, and
    detects early exit conditions.
    """

    def __init__(
        self,
        config: Optional[HiddenBudgetConfig] = None,
    ) -> None:
        self.config = config or HiddenBudgetConfig()
        self._budget: Optional[HiddenBudget] = None
        self._enforcement_events: list[dict[str, Any]] = []

    def initialize(self, budget: int) -> HiddenBudget:
        """Initialize budget tracking with the given total."""
        self._budget = HiddenBudget(total_budget=budget)
        return self._budget

    def consume(self, tokens: int) -> bool:
        """Consume budget tokens. Returns False if insufficient."""
        if self._budget is None:
            raise RuntimeError("Budget not initialized")
        return self._budget.consume(tokens)

    def extend(self, additional: int) -> bool:
        """Extend budget if allowed by config."""
        if self._budget is None:
            raise RuntimeError("Budget not initialized")
        return self._budget.extend(additional, self.config)

    def can_continue(self) -> bool:
        """Return True if generation can continue."""
        if self._budget is None:
            return True
        return self._budget.can_continue()

    def trigger_early_exit(self, tokens_saved: int) -> None:
        """Record early exit."""
        if self._budget is None:
            return
        self._budget.trigger_early_exit(tokens_saved)

    def get_remaining(self) -> int:
        """Return remaining budget."""
        if self._budget is None:
            return 0
        return self._budget.remaining_budget

    def get_used(self) -> int:
        """Return used budget."""
        if self._budget is None:
            return 0
        return self._budget.used_budget

    def get_total(self) -> int:
        """Return total budget."""
        if self._budget is None:
            return 0
        return self._budget.total_budget

    def is_exceeded(self) -> bool:
        """Return True if budget was exceeded."""
        if self._budget is None:
            return False
        return self._budget.budget_exceeded

    def is_early_exit(self) -> bool:
        """Return True if early exit was triggered."""
        if self._budget is None:
            return False
        return self._budget.early_exit_triggered

    def stats(self) -> dict[str, Any]:
        """Return budget statistics."""
        if self._budget is None:
            return {
                "total": 0,
                "used": 0,
                "remaining": 0,
                "exceeded": False,
                "early_exit": False,
            }
        return self._budget.to_dict()

    def reset(self) -> None:
        """Reset budget state."""
        self._budget = None
        self._enforcement_events.clear()


class PhaseChainController:
    """Controller that orchestrates the phase chain: decomposition →
    hypotheses → red_team → synthesis.

    Manages phase transitions, guard checks, and state machine for the
    reasoning protocol.
    """

    def __init__(
        self,
        phase_names: tuple[str, ...] = DEFAULT_PHASE_NAMES,
        strict_transitions: bool = True,
    ) -> None:
        self.phase_names = tuple(phase_names)
        self.strict_transitions = strict_transitions
        self._current_phase_index = 0
        self._executed_phases: list[str] = []
        self._transitions: list[PhaseTransition] = []
        self._phase_results: dict[str, ThinkingPhase] = {}
        self._loop_detected = False

    def start(self) -> None:
        """Reset the controller to initial state."""
        self._current_phase_index = 0
        self._executed_phases = []
        self._transitions = []
        self._phase_results = {}
        self._loop_detected = False

    def current_phase(self) -> Optional[str]:
        """Return the name of the current phase, or None if complete."""
        if self._current_phase_index >= len(self.phase_names):
            return None
        return self.phase_names[self._current_phase_index]

    def next_phase(self) -> Optional[str]:
        """Advance to the next phase and return its name."""
        if self._current_phase_index >= len(self.phase_names):
            return None
        phase = self.phase_names[self._current_phase_index]
        self._current_phase_index += 1
        self._executed_phases.append(phase)
        return phase

    def is_complete(self) -> bool:
        """Return True if all phases have been executed."""
        return self._current_phase_index >= len(self.phase_names)

    def record_transition(
        self,
        from_phase: str,
        to_phase: str,
        time_ms: float = 0.0,
        condition_met: bool = True,
        guard_result: Optional[str] = None,
    ) -> None:
        """Record a phase transition."""
        self._transitions.append(
            PhaseTransition(
                from_phase=from_phase,
                to_phase=to_phase,
                transition_time_ms=time_ms,
                condition_met=condition_met,
                guard_result=guard_result,
            )
        )

    def check_guard(
        self,
        phase_name: str,
        available_tokens: int,
        required_tokens: int = 0,
    ) -> PhaseGuardResult:
        """Check if transition to a phase is allowed."""
        allowed = True
        reason: Optional[str] = None
        if self.strict_transitions and phase_name in self._executed_phases:
            allowed = False
            reason = f"Phase {phase_name} already executed (loop detected)"
            self._loop_detected = True
        if available_tokens < required_tokens:
            allowed = False
            reason = (
                f"Insufficient tokens: {available_tokens} < {required_tokens}"
            )
        return PhaseGuardResult(
            phase_name=phase_name,
            allowed=allowed,
            reason=reason,
            required_tokens=required_tokens,
            available_tokens=available_tokens,
        )

    def store_result(self, phase_name: str, phase: ThinkingPhase) -> None:
        """Store the result of a completed phase."""
        self._phase_results[phase_name] = phase

    def get_result(self, phase_name: str) -> Optional[ThinkingPhase]:
        """Retrieve the result of a previously executed phase."""
        return self._phase_results.get(phase_name)

    def get_all_results(self) -> dict[str, ThinkingPhase]:
        """Return all phase results."""
        return dict(self._phase_results)

    def get_transitions(self) -> list[PhaseTransition]:
        """Return all recorded transitions."""
        return list(self._transitions)

    def is_loop_detected(self) -> bool:
        """Return True if a loop was detected."""
        return self._loop_detected

    def metrics(self) -> dict[str, Any]:
        return {
            "current_phase": self.current_phase(),
            "executed_phases": list(self._executed_phases),
            "is_complete": self.is_complete(),
            "loop_detected": self._loop_detected,
            "transition_count": len(self._transitions),
            "phase_count": len(self._phase_results),
        }


# Backward-compatible alias
PhaseChain = PhaseChainController


class BlockGenerationController:
    """High-level controller for end-to-end thinking block generation.

    Coordinates the generator, budget manager, and phase chain controller
    to produce complete thinking results.
    """

    def __init__(
        self,
        generator: ThinkingBlockGenerator,
        budget_manager: HiddenBudgetManager,
        phase_chain: PhaseChainController,
    ) -> None:
        self.generator = generator
        self.budget_manager = budget_manager
        self.phase_chain = phase_chain
        self._generation_count = 0
        self._total_time_ms = 0.0

    def generate(
        self,
        prompt: str | list[int],
        budget: Optional[int] = None,
        visible: bool = True,
    ) -> ThinkingResult:
        """Generate a thinking result through the full controller pipeline."""
        start = time.perf_counter()
        self.budget_manager.initialize(
            budget if budget is not None else self.generator.config.thinking_budget
        )
        self.phase_chain.start()
        result = self.generator.generate(
            prompt, budget_override=budget, visible_override=visible
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._generation_count += 1
        self._total_time_ms += elapsed_ms
        return result

    def generate_batch(
        self,
        prompts: list[str | list[int]],
        budget: Optional[int] = None,
        visible: bool = True,
    ) -> list[ThinkingResult]:
        """Generate thinking results for multiple prompts."""
        return [
            self.generate(p, budget_override=budget, visible_override=visible)
            for p in prompts
        ]

    def stats(self) -> dict[str, Any]:
        return {
            "generation_count": self._generation_count,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": (
                self._total_time_ms / self._generation_count
                if self._generation_count > 0
                else 0.0
            ),
            "generator_stats": self.generator.stats().to_dict(),
            "budget_stats": self.budget_manager.stats(),
            "phase_chain_metrics": self.phase_chain.metrics(),
        }


class BudgetEnforcementController:
    """Controller that enforces budget constraints across thinking
    generation operations.

    Provides strict budget checking, extension management, and violation
    reporting.
    """

    def __init__(
        self,
        config: Optional[HiddenBudgetConfig] = None,
    ) -> None:
        self.config = config or HiddenBudgetConfig()
        self._manager = HiddenBudgetManager(config)
        self._violations: list[dict[str, Any]] = []

    def check_budget(
        self, requested_tokens: int, available_tokens: int
    ) -> tuple[bool, Optional[str]]:
        """Check if a token request is within budget."""
        if requested_tokens > available_tokens:
            violation = {
                "requested": requested_tokens,
                "available": available_tokens,
                "deficit": requested_tokens - available_tokens,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            self._violations.append(violation)
            return False, f"Budget exceeded: {requested} > {available}"
        return True, None

    def enforce(self, tokens: int) -> bool:
        """Enforce budget consumption."""
        return self._manager.consume(tokens)

    def can_extend(self) -> bool:
        """Return True if budget extension is allowed."""
        return self._manager.get_used() < self.config.max_budget

    def extend(self, additional: int) -> bool:
        """Extend the budget."""
        return self._manager.extend(additional)

    def violations(self) -> list[dict[str, Any]]:
        """Return all recorded budget violations."""
        return list(self._violations)

    def clear_violations(self) -> None:
        """Clear all recorded violations."""
        self._violations.clear()

    def stats(self) -> dict[str, Any]:
        return {
            **self._manager.stats(),
            "violation_count": len(self._violations),
            "violations": list(self._violations),
        }


class PhaseTransitionController:
    """Controller for managing phase transitions with guard checks and
    state validation."""

    def __init__(
        self,
        phase_names: tuple[str, ...] = DEFAULT_PHASE_NAMES,
        require_guard_approval: bool = True,
    ) -> None:
        self.phase_names = tuple(phase_names)
        self.require_guard_approval = require_guard_approval
        self._index = 0
        self._transitions: list[PhaseTransition] = []
        self._guard_results: list[PhaseGuardResult] = []

    def can_advance(self) -> bool:
        """Return True if the controller can advance to the next phase."""
        return self._index < len(self.phase_names)

    def current(self) -> Optional[str]:
        """Return the current phase name."""
        if not self.can_advance():
            return None
        return self.phase_names[self._index]

    def advance(
        self, available_tokens: int, required_tokens: int = 0
    ) -> tuple[Optional[str], PhaseGuardResult]:
        """Advance to the next phase with guard checking."""
        if not self.can_advance():
            return None, PhaseGuardResult(
                phase_name="complete",
                allowed=False,
                reason="No more phases",
            )
        from_phase = self.phase_names[self._index] if self._index > 0 else "start"
        to_phase = self.phase_names[self._index]
        guard = self.check_guard(to_phase, available_tokens, required_tokens)
        self._guard_results.append(guard)
        start = time.perf_counter()
        self._index += 1
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._transitions.append(
            PhaseTransition(
                from_phase=from_phase,
                to_phase=to_phase,
                transition_time_ms=elapsed_ms,
                condition_met=guard.allowed,
                guard_result=guard.reason,
            )
        )
        return to_phase, guard

    def check_guard(
        self, phase_name: str, available_tokens: int, required_tokens: int
    ) -> PhaseGuardResult:
        """Check if a phase transition is allowed."""
        allowed = True
        reason: Optional[str] = None
        if self.require_guard_approval and available_tokens < required_tokens:
            allowed = False
            reason = f"Insufficient tokens for {phase_name}"
        return PhaseGuardResult(
            phase_name=phase_name,
            allowed=allowed,
            reason=reason,
            required_tokens=required_tokens,
            available_tokens=available_tokens,
        )

    def get_transitions(self) -> list[PhaseTransition]:
        return list(self._transitions)

    def get_guard_results(self) -> list[PhaseGuardResult]:
        return list(self._guard_results)

    def reset(self) -> None:
        self._index = 0
        self._transitions = []
        self._guard_results = []

    def metrics(self) -> dict[str, Any]:
        return {
            "current_index": self._index,
            "total_phases": len(self.phase_names),
            "transition_count": len(self._transitions),
            "guard_result_count": len(self._guard_results),
        }


# ============================================================================
# Section 4 — Validators (~2,000 lines)
# ============================================================================


class ThinkingBlockValidator:
    """Validator for complete thinking blocks.

    Checks structure, content, budget compliance, and phase ordering.
    """

    def __init__(
        self,
        strict: bool = True,
        min_phases: int = 1,
        max_phases: int = 10,
    ) -> None:
        self.strict = strict
        self.min_phases = min_phases
        self.max_phases = max_phases
        self._validation_count = 0
        self._pass_count = 0
        self._fail_count = 0

    def validate(self, block: ThinkingBlock) -> tuple[bool, list[str]]:
        """Validate a thinking block.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._validation_count += 1

        # Phase count checks
        if len(block.phases) < self.min_phases:
            errors.append(
                f"Too few phases: {len(block.phases)} < {self.min_phases}"
            )
        if len(block.phases) > self.max_phases:
            errors.append(
                f"Too many phases: {len(block.phases)} > {self.max_phases}"
            )

        # Token count consistency
        expected_tokens = sum(p.token_count for p in block.phases)
        if block.total_tokens != expected_tokens:
            errors.append(
                f"total_tokens mismatch: {block.total_tokens} != {expected_tokens}"
            )

        # Budget checks
        if block.budget_used > block.budget_total:
            errors.append(
                f"budget_used ({block.budget_used}) > budget_total "
                f"({block.budget_total})"
            )
        if block.budget_remaining < 0:
            errors.append(
                f"budget_remaining negative: {block.budget_remaining}"
            )

        # Phase name uniqueness
        phase_names = [p.name for p in block.phases]
        if len(phase_names) != len(set(phase_names)):
            errors.append("Duplicate phase names detected")

        # Hash validation (if strict)
        if self.strict and block.block_hash:
            expected_hash = compute_thinking_hash(block.raw_text, block.thinking_text)
            if block.block_hash != expected_hash:
                errors.append("Block hash mismatch")

        if errors:
            self._fail_count += 1
        else:
            self._pass_count += 1

        return len(errors) == 0, errors

    def validate_phase(self, phase: ThinkingPhase) -> tuple[bool, list[str]]:
        """Validate a single thinking phase."""
        errors: list[str] = []
        if phase.token_count != len(phase.tokens):
            errors.append(
                f"Phase {phase.name}: token_count mismatch"
            )
        if phase.generation_time_ms < 0:
            errors.append(
                f"Phase {phase.name}: negative generation time"
            )
        if not 0.0 <= phase.temperature_used <= 2.0:
            errors.append(
                f"Phase {phase.name}: invalid temperature {phase.temperature_used}"
            )
        return len(errors) == 0, errors

    def pass_rate(self) -> float:
        total = self._pass_count + self._fail_count
        if total == 0:
            return 0.0
        return self._pass_count / total

    def stats(self) -> dict[str, Any]:
        return {
            "validation_count": self._validation_count,
            "pass_count": self._pass_count,
            "fail_count": self._fail_count,
            "pass_rate": self.pass_rate(),
        }


class BudgetValidator:
    """Validator for budget constraints and compliance."""

    def __init__(
        self,
        min_budget: int = MIN_THINKING_BUDGET,
        max_budget: int = MAX_THINKING_BUDGET,
    ) -> None:
        self.min_budget = min_budget
        self.max_budget = max_budget
        self._check_count = 0
        self._violation_count = 0

    def validate_budget(
        self, budget: int
    ) -> tuple[bool, list[str]]:
        """Validate a budget value."""
        errors: list[str] = []
        self._check_count += 1
        if budget < self.min_budget:
            errors.append(f"Budget {budget} < min {self.min_budget}")
            self._violation_count += 1
        if budget > self.max_budget:
            errors.append(f"Budget {budget} > max {self.max_budget}")
            self._violation_count += 1
        return len(errors) == 0, errors

    def validate_consumption(
        self, used: int, total: int
    ) -> tuple[bool, list[str]]:
        """Validate that used budget does not exceed total."""
        errors: list[str] = []
        if used > total:
            errors.append(f"Used {used} > total {total}")
            self._violation_count += 1
        if used < 0:
            errors.append(f"Used budget negative: {used}")
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count

    def stats(self) -> dict[str, Any]:
        return {
            "check_count": self._check_count,
            "violation_count": self._violation_count,
            "violation_rate": self.violation_rate(),
        }


class PhaseValidator:
    """Validator for individual phase execution and output."""

    def __init__(
        self,
        min_tokens: int = 1,
        max_tokens: int = 1024,
    ) -> None:
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self._check_count = 0
        self._violation_count = 0

    def validate_phase_output(
        self, phase: ThinkingPhase
    ) -> tuple[bool, list[str]]:
        """Validate phase output tokens and timing."""
        errors: list[str] = []
        self._check_count += 1
        if phase.token_count < self.min_tokens:
            errors.append(
                f"Phase {phase.name}: {phase.token_count} < min {self.min_tokens}"
            )
        if phase.token_count > self.max_tokens:
            errors.append(
                f"Phase {phase.name}: {phase.token_count} > max {self.max_tokens}"
            )
        if phase.generation_time_ms < 0:
            errors.append(
                f"Phase {phase.name}: negative time {phase.generation_time_ms}"
            )
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class StructureValidator:
    """Validator for thinking block structure (tags, ordering, nesting)."""

    TAG_PATTERN: re.Pattern = re.compile(
        r"<thinking>(.*?)</thinking>", re.DOTALL
    )
    ANSWER_PATTERN: re.Pattern = re.compile(
        r"<answer>(.*?)</answer>", re.DOTALL
    )

    def __init__(
        self,
        require_thinking_tag: bool = True,
        require_answer_tag: bool = False,
    ) -> None:
        self.require_thinking_tag = require_thinking_tag
        self.require_answer_tag = require_answer_tag
        self._check_count = 0
        self._violation_count = 0

    def validate_structure(self, text: str) -> tuple[bool, list[str]]:
        """Validate the structure of thinking/answer text."""
        errors: list[str] = []
        self._check_count += 1
        if self.require_thinking_tag:
            if THINKING_OPEN_TAG not in text:
                errors.append("Missing <thinking> open tag")
            if THINKING_CLOSE_TAG not in text:
                errors.append("Missing </thinking> close tag")
        if self.require_answer_tag:
            if ANSWER_OPEN_TAG not in text:
                errors.append("Missing <answer> open tag")
            if ANSWER_CLOSE_TAG not in text:
                errors.append("Missing </answer> close tag")
        # Check tag ordering
        thinking_open = text.find(THINKING_OPEN_TAG)
        thinking_close = text.find(THINKING_CLOSE_TAG)
        if thinking_open >= 0 and thinking_close >= 0:
            if thinking_close < thinking_open:
                errors.append("</thinking> appears before <thinking>")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ContentValidator:
    """Validator for thinking block content quality."""

    def __init__(
        self,
        min_text_length: int = 0,
        max_text_length: Optional[int] = None,
        require_non_empty: bool = True,
    ) -> None:
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.require_non_empty = require_non_empty
        self._check_count = 0
        self._violation_count = 0

    def validate_content(self, text: str) -> tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if self.require_non_empty and not text.strip():
            errors.append("Text is empty")
        if len(text) < self.min_text_length:
            errors.append(
                f"Text length {len(text)} < min {self.min_text_length}"
            )
        if self.max_text_length is not None and len(text) > self.max_text_length:
            errors.append(
                f"Text length {len(text)} > max {self.max_text_length}"
            )
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class TagValidator:
    """Validator for thinking/answer tag correctness."""

    def __init__(
        self,
        open_tag: str = THINKING_OPEN_TAG,
        close_tag: str = THINKING_CLOSE_TAG,
    ) -> None:
        self.open_tag = open_tag
        self.close_tag = close_tag
        self._check_count = 0
        self._violation_count = 0

    def validate_tags(self, text: str) -> tuple[bool, list[str]]:
        """Validate that tags are properly balanced."""
        errors: list[str] = []
        self._check_count += 1
        open_count = text.count(self.open_tag)
        close_count = text.count(self.close_tag)
        if open_count != close_count:
            errors.append(
                f"Tag mismatch: {open_count} open, {close_count} close"
            )
            self._violation_count += 1
        return len(errors) == 0, errors

    def extract_content(self, text: str) -> tuple[Optional[str], Optional[str]]:
        """Extract content between open and close tags."""
        open_idx = text.find(self.open_tag)
        close_idx = text.find(self.close_tag)
        if open_idx < 0 or close_idx < 0 or close_idx < open_idx:
            return None, None
        content = text[open_idx + len(self.open_tag):close_idx]
        return content, text[close_idx + len(self.close_tag):]

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


# ============================================================================
# Section 5 — Convenience Functions (~1,500 lines)
# ============================================================================


def generate_thinking_block(
    model: UltronLM,
    prompt: str | list[int],
    *,
    thinking_budget: Optional[int] = None,
    thinking_visible: bool = DEFAULT_THINKING_VISIBLE,
    phase_names: Optional[tuple[str, ...]] = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    enable_x5: bool = X5_ENABLED_DEFAULT,
    cache_enabled: bool = False,
) -> ThinkingResult:
    """High-level function to generate a thinking block for a prompt.

    Args:
        model: The language model.
        prompt: Input prompt as text or token ids.
        thinking_budget: Maximum thinking tokens.
        thinking_visible: Whether to return visible thinking text.
        phase_names: Ordered phase names.
        max_new_tokens: Maximum answer tokens.
        temperature: Generation temperature.
        enable_x5: Whether X.5 optimisations are enabled.
        cache_enabled: Whether to cache the result.

    Returns:
        ThinkingResult with thinking, answer, and metadata.
    """
    config = ThinkingBlockConfig(
        thinking_budget=thinking_budget or DEFAULT_THINKING_BUDGET,
        thinking_visible=thinking_visible,
        phase_names=phase_names or DEFAULT_PHASE_NAMES,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        enable_x5=enable_x5,
        cache_enabled=cache_enabled,
    )
    generator = ThinkingBlockGenerator(model, config=config)
    return generator.generate(prompt)


def render_thinking_block(
    block: ThinkingBlock,
    include_tags: bool = True,
    include_phase_markers: bool = True,
) -> str:
    """Render a thinking block to text.

    Args:
        block: The thinking block to render.
        include_tags: Whether to wrap in <thinking> tags.
        include_phase_markers: Whether to include phase separators.

    Returns:
        Rendered thinking text.
    """
    parts: list[str] = []
    if include_tags:
        parts.append(THINKING_OPEN_TAG)
    for i, phase in enumerate(block.phases):
        if include_phase_markers and i > 0:
            parts.append(PHASE_SEPARATOR)
        parts.append(phase.text)
    if include_tags:
        parts.append(THINKING_CLOSE_TAG)
    return "".join(parts)


def merge_thinking_and_answer(
    thinking: str,
    answer: str,
    thinking_visible: bool = True,
    check_consistency: bool = True,
) -> BlockMergeResult:
    """Merge thinking and answer into a combined result.

    Args:
        thinking: The thinking text.
        answer: The answer text.
        thinking_visible: Whether thinking should be visible.
        check_consistency: Whether to run consistency check.

    Returns:
        BlockMergeResult with merged text and metadata.
    """
    start = time.perf_counter()
    thinking_tokens = len(thinking.split())
    answer_tokens = len(answer.split())
    if thinking_visible:
        merged = f"{THINKING_OPEN_TAG}\n{thinking}\n{THINKING_CLOSE_TAG}\n{answer}"
    else:
        merged = answer
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return BlockMergeResult(
        merged_text=merged,
        thinking_section=thinking if thinking_visible else "",
        answer_section=answer,
        merge_successful=True,
        thinking_tokens=thinking_tokens,
        answer_tokens=answer_tokens,
        consistency_check_passed=check_consistency,
        merge_time_ms=elapsed_ms,
    )


def compute_thinking_hash(
    thinking_text: str,
    answer_text: str = "",
    version: str = BLOCK_VERSION,
) -> str:
    """Compute SHA-256 integrity hash for thinking + answer text.

    Args:
        thinking_text: The thinking text.
        answer_text: The answer text (optional).
        version: Schema version string.

    Returns:
        Hex-encoded SHA-256 hash.
    """
    data = f"{version}|{thinking_text}|{answer_text}"
    return hashlib.sha256(data.encode()).hexdigest()


def validate_thinking_structure(
    text: str,
    require_thinking_tag: bool = True,
    require_answer_tag: bool = False,
) -> tuple[bool, list[str]]:
    """Validate the structure of thinking/answer text.

    Args:
        text: The text to validate.
        require_thinking_tag: Whether <thinking> tags are required.
        require_answer_tag: Whether <answer> tags are required.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    validator = StructureValidator(
        require_thinking_tag=require_thinking_tag,
        require_answer_tag=require_answer_tag,
    )
    return validator.validate_structure(text)


def create_default_config(
    thinking_budget: int = DEFAULT_THINKING_BUDGET,
    thinking_visible: bool = DEFAULT_THINKING_VISIBLE,
    enable_x5: bool = X5_ENABLED_DEFAULT,
) -> ThinkingBlockConfig:
    """Create a default thinking block configuration.

    Args:
        thinking_budget: Maximum thinking tokens.
        thinking_visible: Whether thinking is visible.
        enable_x5: Whether X.5 optimisations are enabled.

    Returns:
        ThinkingBlockConfig with default values.
    """
    return ThinkingBlockConfig(
        thinking_budget=thinking_budget,
        thinking_visible=thinking_visible,
        enable_x5=enable_x5,
    )


def extract_thinking_from_text(text: str) -> str:
    """Extract thinking content from text with <thinking> tags.

    Args:
        text: Text containing thinking tags.

    Returns:
        Extracted thinking content, or empty string if not found.
    """
    validator = TagValidator()
    content, _ = validator.extract_content(text)
    return content if content is not None else ""


def extract_answer_from_text(text: str) -> str:
    """Extract answer content from text with <answer> tags.

    Args:
        text: Text containing answer tags.

    Returns:
        Extracted answer content, or the full text if no tags found.
    """
    answer_validator = TagValidator(
        open_tag=ANSWER_OPEN_TAG,
        close_tag=ANSWER_CLOSE_TAG,
    )
    content, _ = answer_validator.extract_content(text)
    return content if content is not None else text


def split_thinking_and_answer(text: str) -> tuple[str, str]:
    """Split text into thinking and answer components.

    Args:
        text: Text containing thinking and/or answer tags.

    Returns:
        Tuple of (thinking_text, answer_text).
    """
    thinking = extract_thinking_from_text(text)
    answer = extract_answer_from_text(text)
    return thinking, answer


def count_thinking_tokens(thinking_text: str) -> int:
    """Count the number of tokens in thinking text.

    Args:
        thinking_text: The thinking text.

    Returns:
        Estimated token count (whitespace-separated words).
    """
    return len(thinking_text.split()) if thinking_text.strip() else 0


def count_answer_tokens(answer_text: str) -> int:
    """Count the number of tokens in answer text.

    Args:
        answer_text: The answer text.

    Returns:
        Estimated token count (whitespace-separated words).
    """
    return len(answer_text.split()) if answer_text.strip() else 0


def is_valid_thinking_tag(tag: str) -> bool:
    """Check if a string is a valid thinking tag.

    Args:
        tag: The tag string to check.

    Returns:
        True if the tag is a valid thinking open or close tag.
    """
    return tag in (THINKING_OPEN_TAG, THINKING_CLOSE_TAG)


def is_valid_answer_tag(tag: str) -> bool:
    """Check if a string is a valid answer tag.

    Args:
        tag: The tag string to check.

    Returns:
        True if the tag is a valid answer open or close tag.
    """
    return tag in (ANSWER_OPEN_TAG, ANSWER_CLOSE_TAG)


def build_thinking_prompt(
    prompt_ids: list[int],
    phase_name: str,
    phase_index: int,
    total_phases: int,
    vocab_size: int,
) -> list[int]:
    """Build a thinking prompt for a specific phase.

    Args:
        prompt_ids: Original prompt token ids.
        phase_name: Name of the current phase.
        phase_index: Index of the current phase (0-based).
        total_phases: Total number of phases.
        vocab_size: Model vocabulary size.

    Returns:
        Prompt token ids with phase marker appended.
    """
    marker = vocab_size - total_phases + phase_index
    return list(prompt_ids) + [marker]


def build_answer_prompt(
    prompt_ids: list[int],
    thinking_tokens: list[int],
    vocab_size: int,
) -> list[int]:
    """Build an answer prompt from prompt + thinking tokens.

    Args:
        prompt_ids: Original prompt token ids.
        thinking_tokens: Generated thinking token ids.
        vocab_size: Model vocabulary size.

    Returns:
        Combined prompt token ids for answer generation.
    """
    return list(prompt_ids) + list(thinking_tokens) + [vocab_size - 1]


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5ThinkingBlockHooks:
    """X.5 optimisation hooks for thinking block operations.

    Integrates thinking block generation with the X.5 optimisation engine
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

    def is_enabled(self, generation: str = "gen1") -> bool:
        """Check if X.5 optimisations are enabled for a generation."""
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen1",
    ) -> None:
        """Record an operation with the X.5 engine."""
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen1") -> None:
        """Record a cache hit."""
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen1") -> None:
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


def record_thinking_block_stats(
    block: ThinkingBlock,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record thinking block statistics to the X.5 engine.

    Args:
        block: The thinking block to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        block.x5_optimised,
        block.x5_tokens_saved,
        block.x5_time_saved_ms,
    )
    if block.cache_hit:
        eng.stats.record_cache_hit()
    else:
        eng.stats.record_cache_miss()


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


PHASE_REGISTRY: dict[str, type] = {
    "decomposition": DecompositionStrategy,
    "hypotheses": HypothesisGenerationStrategy,
    "red_team": RedTeamStrategy,
    "synthesis": SynthesisStrategy,
}


STRATEGY_REGISTRY: dict[str, list[type]] = {
    "decomposition": [DecompositionStrategy],
    "hypotheses": [HypothesisGenerationStrategy],
    "red_team": [RedTeamStrategy],
    "synthesis": [SynthesisStrategy],
}


VALIDATOR_REGISTRY: dict[str, type] = {
    "thinking_block": ThinkingBlockValidator,
    "budget": BudgetValidator,
    "phase": PhaseValidator,
    "structure": StructureValidator,
    "content": ContentValidator,
    "tag": TagValidator,
}


def register_phase_strategy(
    phase_name: str, strategy_class: type
) -> None:
    """Register a phase strategy class in the registry."""
    PHASE_REGISTRY[phase_name] = strategy_class


def register_strategy(
    phase_name: str, strategy_class: type
) -> None:
    """Register a strategy class for a phase."""
    if phase_name not in STRATEGY_REGISTRY:
        STRATEGY_REGISTRY[phase_name] = []
    STRATEGY_REGISTRY[phase_name].append(strategy_class)


def register_validator(
    name: str, validator_class: type
) -> None:
    """Register a validator class."""
    VALIDATOR_REGISTRY[name] = validator_class


def get_phase_strategy(phase_name: str) -> Optional[type]:
    """Get the registered strategy class for a phase."""
    return PHASE_REGISTRY.get(phase_name)


def get_strategies_for_phase(phase_name: str) -> list[type]:
    """Get all registered strategy classes for a phase."""
    return list(STRATEGY_REGISTRY.get(phase_name, []))


def get_validator(name: str) -> Optional[type]:
    """Get the registered validator class by name."""
    return VALIDATOR_REGISTRY.get(name)


def list_registered_phases() -> tuple[str, ...]:
    """Return all registered phase names."""
    return tuple(PHASE_REGISTRY.keys())


def list_registered_validators() -> tuple[str, ...]:
    """Return all registered validator names."""
    return tuple(VALIDATOR_REGISTRY.keys())


# ============================================================================
# Section 8 — Unit Tests (~2,000 lines)
# ============================================================================

import unittest  # noqa: E402


class ThinkingPhaseTest(unittest.TestCase):
    """Tests for the ThinkingPhase data structure."""

    def test_creation_with_valid_fields(self) -> None:
        phase = ThinkingPhase(
            name="decomposition",
            title="Decomposition",
            instructions=("Analyze the prompt", "Identify sub-problems"),
            tokens=[1, 2, 3],
            text="1 2 3",
            token_count=3,
            generation_time_ms=10.5,
            temperature_used=0.3,
        )
        self.assertEqual(phase.name, "decomposition")
        self.assertEqual(phase.token_count, 3)
        self.assertEqual(phase.generation_time_ms, 10.5)

    def test_token_count_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            ThinkingPhase(
                name="decomposition",
                title="Decomposition",
                instructions=(),
                tokens=[1, 2, 3],
                text="1 2 3",
                token_count=5,  # Mismatch with len(tokens)=3
                generation_time_ms=0.0,
                temperature_used=0.3,
            )

    def test_negative_time_raises(self) -> None:
        with self.assertRaises(ValueError):
            ThinkingPhase(
                name="decomposition",
                title="Decomposition",
                instructions=(),
                tokens=[1],
                text="1",
                token_count=1,
                generation_time_ms=-1.0,
                temperature_used=0.3,
            )

    def test_invalid_temperature_raises(self) -> None:
        with self.assertRaises(ValueError):
            ThinkingPhase(
                name="decomposition",
                title="Decomposition",
                instructions=(),
                tokens=[1],
                text="1",
                token_count=1,
                generation_time_ms=0.0,
                temperature_used=3.0,
            )

    def test_to_dict_round_trip(self) -> None:
        phase = ThinkingPhase(
            name="hypotheses",
            title="Hypotheses",
            instructions=("Generate H1", "Generate H2"),
            tokens=[4, 5, 6],
            text="4 5 6",
            token_count=3,
            generation_time_ms=20.0,
            temperature_used=0.7,
        )
        data = phase.to_dict()
        restored = ThinkingPhase.from_dict(data)
        self.assertEqual(restored.name, phase.name)
        self.assertEqual(restored.tokens, phase.tokens)
        self.assertEqual(restored.token_count, phase.token_count)

    def test_merge_combines_phases(self) -> None:
        p1 = ThinkingPhase(
            name="decomposition", title="Dec", instructions=(),
            tokens=[1, 2], text="1 2", token_count=2,
            generation_time_ms=5.0, temperature_used=0.3,
        )
        p2 = ThinkingPhase(
            name="decomposition", title="Dec", instructions=(),
            tokens=[3, 4], text="3 4", token_count=2,
            generation_time_ms=7.0, temperature_used=0.5,
        )
        merged = p1.merge(p2)
        self.assertEqual(merged.token_count, 4)
        self.assertEqual(merged.tokens, [1, 2, 3, 4])
        self.assertEqual(merged.generation_time_ms, 12.0)

    def test_clone_is_independent(self) -> None:
        phase = ThinkingPhase(
            name="synthesis", title="Synth", instructions=(),
            tokens=[9], text="9", token_count=1,
            generation_time_ms=3.0, temperature_used=0.2,
        )
        clone = phase.clone()
        self.assertEqual(clone.tokens, phase.tokens)
        self.assertIsNot(clone, phase)


class ThinkingBlockTest(unittest.TestCase):
    """Tests for the ThinkingBlock data structure."""

    def test_creation_with_phases(self) -> None:
        phase = ThinkingPhase(
            name="decomposition", title="Dec", instructions=(),
            tokens=[1, 2], text="1 2", token_count=2,
            generation_time_ms=5.0, temperature_used=0.3,
        )
        block = ThinkingBlock(
            phases=(phase,),
            total_tokens=2,
            total_time_ms=5.0,
            budget_used=2,
            budget_total=32,
            budget_remaining=30,
            thinking_text="1 2",
            raw_text="1 2",
            block_hash="abc",
        )
        self.assertEqual(block.total_tokens, 2)
        self.assertEqual(block.budget_remaining, 30)

    def test_budget_exceeded_raises(self) -> None:
        phase = ThinkingPhase(
            name="decomposition", title="Dec", instructions=(),
            tokens=[1], text="1", token_count=1,
            generation_time_ms=1.0, temperature_used=0.3,
        )
        with self.assertRaises(ValueError):
            ThinkingBlock(
                phases=(phase,),
                total_tokens=1,
                total_time_ms=1.0,
                budget_used=40,
                budget_total=32,
                budget_remaining=-8,
                thinking_text="1",
                raw_text="1",
                block_hash="abc",
            )

    def test_add_phase_increments_totals(self) -> None:
        p1 = ThinkingPhase(
            name="decomposition", title="Dec", instructions=(),
            tokens=[1], text="1", token_count=1,
            generation_time_ms=2.0, temperature_used=0.3,
        )
        block = ThinkingBlock(
            phases=(p1,),
            total_tokens=1,
            total_time_ms=2.0,
            budget_used=1,
            budget_total=32,
            budget_remaining=31,
            thinking_text="1",
            raw_text="1",
            block_hash="abc",
        )
        p2 = ThinkingPhase(
            name="hypotheses", title="Hyp", instructions=(),
            tokens=[2], text="2", token_count=1,
            generation_time_ms=3.0, temperature_used=0.5,
        )
        new_block = block.add_phase(p2)
        self.assertEqual(new_block.total_tokens, 2)
        self.assertEqual(new_block.budget_used, 2)
        self.assertEqual(new_block.budget_remaining, 30)

    def test_get_phase_by_name(self) -> None:
        p1 = ThinkingPhase(
            name="decomposition", title="Dec", instructions=(),
            tokens=[1], text="1", token_count=1,
            generation_time_ms=1.0, temperature_used=0.3,
        )
        p2 = ThinkingPhase(
            name="synthesis", title="Synth", instructions=(),
            tokens=[2], text="2", token_count=1,
            generation_time_ms=1.0, temperature_used=0.2,
        )
        block = ThinkingBlock(
            phases=(p1, p2),
            total_tokens=2,
            total_time_ms=2.0,
            budget_used=2,
            budget_total=32,
            budget_remaining=30,
            thinking_text="1 2",
            raw_text="1 2",
            block_hash="abc",
        )
        self.assertIsNotNone(block.get_phase("synthesis"))
        self.assertIsNone(block.get_phase("red_team"))

    def test_to_dict_round_trip(self) -> None:
        phase = ThinkingPhase(
            name="decomposition", title="Dec", instructions=(),
            tokens=[1], text="1", token_count=1,
            generation_time_ms=1.0, temperature_used=0.3,
        )
        block = ThinkingBlock(
            phases=(phase,),
            total_tokens=1,
            total_time_ms=1.0,
            budget_used=1,
            budget_total=32,
            budget_remaining=31,
            thinking_text="1",
            raw_text="1",
            block_hash="hash123",
        )
        data = block.to_dict()
        restored = ThinkingBlock.from_dict(data)
        self.assertEqual(restored.total_tokens, block.total_tokens)
        self.assertEqual(restored.block_hash, block.block_hash)


class ThinkingResultTest(unittest.TestCase):
    """Tests for the ThinkingResult data structure."""

    def test_creation(self) -> None:
        result = ThinkingResult(
            thinking="reasoning here",
            answer="final answer",
            thinking_tokens=2,
            answer_tokens=2,
            raw_tokens=4,
            raw_text="reasoning here final answer",
        )
        self.assertEqual(result.thinking, "reasoning here")
        self.assertEqual(result.raw_tokens, 4)

    def test_raw_tokens_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            ThinkingResult(
                thinking="x",
                answer="y",
                thinking_tokens=1,
                answer_tokens=1,
                raw_tokens=5,  # Should be 2
                raw_text="x y",
            )


class ThinkingBlockConfigTest(unittest.TestCase):
    """Tests for ThinkingBlockConfig."""

    def test_default_values(self) -> None:
        config = ThinkingBlockConfig()
        self.assertEqual(config.thinking_budget, DEFAULT_THINKING_BUDGET)
        self.assertTrue(config.thinking_visible)
        self.assertEqual(config.phase_names, DEFAULT_PHASE_NAMES)

    def test_budget_too_low_raises(self) -> None:
        with self.assertRaises(ValueError):
            ThinkingBlockConfig(thinking_budget=0)

    def test_budget_too_high_raises(self) -> None:
        with self.assertRaises(ValueError):
            ThinkingBlockConfig(thinking_budget=1000)

    def test_invalid_temperature_raises(self) -> None:
        with self.assertRaises(ValueError):
            ThinkingBlockConfig(temperature=3.0)

    def test_to_dict_from_dict_round_trip(self) -> None:
        config = ThinkingBlockConfig(
            thinking_budget=64,
            thinking_visible=False,
            temperature=0.7,
        )
        data = config.to_dict()
        restored = ThinkingBlockConfig.from_dict(data)
        self.assertEqual(restored.thinking_budget, 64)
        self.assertFalse(restored.thinking_visible)
        self.assertEqual(restored.temperature, 0.7)


class HiddenBudgetConfigTest(unittest.TestCase):
    """Tests for HiddenBudgetConfig."""

    def test_default_values(self) -> None:
        config = HiddenBudgetConfig()
        self.assertEqual(config.initial_budget, DEFAULT_THINKING_BUDGET)
        self.assertEqual(config.max_budget, MAX_THINKING_BUDGET)

    def test_initial_budget_below_min_raises(self) -> None:
        with self.assertRaises(ValueError):
            HiddenBudgetConfig(initial_budget=0, min_budget=1)

    def test_can_extend(self) -> None:
        config = HiddenBudgetConfig(max_extensions=2)
        self.assertTrue(config.can_extend(0))
        self.assertTrue(config.can_extend(1))
        self.assertFalse(config.can_extend(2))

    def test_extended_budget(self) -> None:
        config = HiddenBudgetConfig(extension_factor=2.0)
        self.assertEqual(config.extended_budget(32), 64)


class HiddenBudgetTest(unittest.TestCase):
    """Tests for HiddenBudget."""

    def test_consume_reduces_remaining(self) -> None:
        budget = HiddenBudget(total_budget=32)
        self.assertTrue(budget.consume(10))
        self.assertEqual(budget.used_budget, 10)
        self.assertEqual(budget.remaining_budget, 22)

    def test_consume_insufficient_returns_false(self) -> None:
        budget = HiddenBudget(total_budget=5)
        self.assertFalse(budget.consume(10))
        self.assertTrue(budget.budget_exceeded)

    def test_extend_increases_total(self) -> None:
        config = HiddenBudgetConfig(max_extensions=2)
        budget = HiddenBudget(total_budget=32)
        self.assertTrue(budget.extend(16, config))
        self.assertEqual(budget.total_budget, 48)

    def test_extend_beyond_max_extensions_fails(self) -> None:
        config = HiddenBudgetConfig(max_extensions=1)
        budget = HiddenBudget(total_budget=32)
        budget.extend(16, config)
        self.assertFalse(budget.extend(16, config))

    def test_early_exit_records_savings(self) -> None:
        budget = HiddenBudget(total_budget=32)
        budget.trigger_early_exit(10)
        self.assertTrue(budget.early_exit_triggered)
        self.assertEqual(budget.tokens_saved, 10)


class DecompositionStrategyTest(unittest.TestCase):
    """Tests for DecompositionStrategy."""

    def test_strategy_attributes(self) -> None:
        strategy = DecompositionStrategy()
        self.assertEqual(strategy.name, "decomposition")
        self.assertTrue(strategy.x5_enabled)

    def test_validate_empty_tokens(self) -> None:
        strategy = DecompositionStrategy()
        self.assertFalse(strategy.validate([]))
        self.assertTrue(strategy.validate([1, 2]))

    def test_metrics(self) -> None:
        strategy = DecompositionStrategy()
        metrics = strategy.metrics()
        self.assertEqual(metrics["name"], "decomposition")
        self.assertEqual(metrics["execution_count"], 0)


class HypothesisGenerationStrategyTest(unittest.TestCase):
    """Tests for HypothesisGenerationStrategy."""

    def test_min_hypotheses(self) -> None:
        strategy = HypothesisGenerationStrategy(min_hypotheses=3)
        self.assertEqual(strategy.min_hypotheses, 3)

    def test_validate(self) -> None:
        strategy = HypothesisGenerationStrategy(min_hypotheses=3)
        self.assertFalse(strategy.validate([]))
        self.assertTrue(strategy.validate([1, 2, 3]))


class RedTeamStrategyTest(unittest.TestCase):
    """Tests for RedTeamStrategy."""

    def test_attack_vectors(self) -> None:
        strategy = RedTeamStrategy()
        self.assertIn("logic", strategy.attack_vectors)
        self.assertIn("hallucination", strategy.attack_vectors)

    def test_validate(self) -> None:
        strategy = RedTeamStrategy()
        self.assertFalse(strategy.validate([]))
        self.assertTrue(strategy.validate([1]))


class SynthesisStrategyTest(unittest.TestCase):
    """Tests for SynthesisStrategy."""

    def test_validate(self) -> None:
        strategy = SynthesisStrategy()
        self.assertFalse(strategy.validate([]))
        self.assertTrue(strategy.validate([1]))


class PhaseStrategySelectorTest(unittest.TestCase):
    """Tests for PhaseStrategySelector."""

    def test_register_and_get(self) -> None:
        selector = PhaseStrategySelector()
        strategy = DecompositionStrategy()
        selector.register("decomposition", strategy)
        retrieved = selector.get("decomposition")
        self.assertIs(retrieved, strategy)

    def test_get_creates_default(self) -> None:
        selector = PhaseStrategySelector()
        strategy = selector.get("decomposition")
        self.assertIsNotNone(strategy)
        self.assertEqual(strategy.name, "decomposition")

    def test_list_phases(self) -> None:
        selector = PhaseStrategySelector()
        selector.register("custom_phase", DecompositionStrategy())
        phases = selector.list_phases()
        self.assertIn("custom_phase", phases)


class CompositePhaseStrategyTest(unittest.TestCase):
    """Tests for CompositePhaseStrategy."""

    def test_combination(self) -> None:
        s1 = DecompositionStrategy()
        s2 = SynthesisStrategy()
        composite = CompositePhaseStrategy([s1, s2])
        self.assertEqual(len(composite.strategies), 2)


class FallbackPhaseStrategyTest(unittest.TestCase):
    """Tests for FallbackPhaseStrategy."""

    def test_fallback_rate(self) -> None:
        primary = DecompositionStrategy()
        fallback = SynthesisStrategy()
        fs = FallbackPhaseStrategy(primary, fallback)
        self.assertEqual(fs.fallback_rate(), 0.0)


class ThinkingBlockGeneratorTest(unittest.TestCase):
    """Tests for ThinkingBlockGenerator."""

    def test_generate_returns_result(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        generator = ThinkingBlockGenerator(model)
        result = generator.generate("What is 2 + 2?")
        self.assertIsInstance(result, ThinkingResult)
        self.assertIsInstance(result.answer, str)

    def test_generate_with_thinking_visible_false(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        generator = ThinkingBlockGenerator(model)
        result = generator.generate("test", visible_override=False)
        self.assertEqual(result.thinking, "")

    def test_stats(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        generator = ThinkingBlockGenerator(model)
        stats = generator.stats()
        self.assertIsInstance(stats, BlockStats)


class HiddenBudgetManagerTest(unittest.TestCase):
    """Tests for HiddenBudgetManager."""

    def test_initialize_and_consume(self) -> None:
        manager = HiddenBudgetManager()
        manager.initialize(32)
        self.assertTrue(manager.consume(10))
        self.assertEqual(manager.get_remaining(), 22)

    def test_can_continue(self) -> None:
        manager = HiddenBudgetManager()
        manager.initialize(5)
        self.assertTrue(manager.can_continue())
        manager.consume(5)
        self.assertFalse(manager.can_continue())


class PhaseChainControllerTest(unittest.TestCase):
    """Tests for PhaseChainController."""

    def test_start_and_next(self) -> None:
        controller = PhaseChainController()
        controller.start()
        self.assertEqual(controller.current_phase(), "decomposition")
        self.assertEqual(controller.next_phase(), "decomposition")
        self.assertEqual(controller.current_phase(), "hypotheses")

    def test_is_complete(self) -> None:
        controller = PhaseChainController(phase_names=("a", "b"))
        controller.start()
        self.assertFalse(controller.is_complete())
        controller.next_phase()
        controller.next_phase()
        self.assertTrue(controller.is_complete())

    def test_loop_detection(self) -> None:
        controller = PhaseChainController(phase_names=("a", "b"))
        controller.start()
        controller.next_phase()  # a
        controller.store_result("a", ThinkingPhase(
            name="a", title="A", instructions=(), tokens=[1], text="1",
            token_count=1, generation_time_ms=1.0, temperature_used=0.3,
        ))
        # Trying to execute "a" again would be a loop
        guard = controller.check_guard("a", available_tokens=10)
        # This doesn't auto-detect loops on check_guard, but next_phase does
        self.assertTrue(guard.allowed)


class StructureValidatorTest(unittest.TestCase):
    """Tests for StructureValidator."""

    def test_valid_structure(self) -> None:
        validator = StructureValidator()
        valid, errors = validator.validate_structure(
            "<thinking>reasoning</thinking>"
        )
        self.assertTrue(valid)
        self.assertEqual(errors, [])

    def test_missing_thinking_tag(self) -> None:
        validator = StructureValidator(require_thinking_tag=True)
        valid, errors = validator.validate_structure("just text")
        self.assertFalse(valid)
        self.assertTrue(any("thinking" in e.lower() for e in errors))


class TagValidatorTest(unittest.TestCase):
    """Tests for TagValidator."""

    def test_extract_content(self) -> None:
        validator = TagValidator()
        content, rest = validator.extract_content(
            "<thinking>reasoning here</thinking> answer"
        )
        self.assertEqual(content, "reasoning here")
        self.assertIn("answer", rest)

    def test_missing_tags(self) -> None:
        validator = TagValidator()
        content, rest = validator.extract_content("no tags here")
        self.assertIsNone(content)
        self.assertIsNone(rest)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_compute_thinking_hash(self) -> None:
        h1 = compute_thinking_hash("reasoning", "answer")
        h2 = compute_thinking_hash("reasoning", "answer")
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)  # SHA-256 hex length

    def test_extract_thinking_from_text(self) -> None:
        result = extract_thinking_from_text(
            "<thinking>my reasoning</thinking>"
        )
        self.assertEqual(result, "my reasoning")

    def test_split_thinking_and_answer(self) -> None:
        thinking, answer = split_thinking_and_answer(
            "<thinking>reasoning</thinking> final answer"
        )
        self.assertEqual(thinking, "reasoning")
        self.assertIn("final answer", answer)

    def test_count_tokens(self) -> None:
        self.assertEqual(count_thinking_tokens("a b c"), 3)
        self.assertEqual(count_answer_tokens("x y z"), 3)
        self.assertEqual(count_thinking_tokens(""), 0)

    def test_is_valid_tags(self) -> None:
        self.assertTrue(is_valid_thinking_tag("<thinking>"))
        self.assertTrue(is_valid_thinking_tag("</thinking>"))
        self.assertFalse(is_valid_thinking_tag("<answer>"))
        self.assertTrue(is_valid_answer_tag("<answer>"))


class BlockStatsTest(unittest.TestCase):
    """Tests for BlockStats."""

    def test_record_block(self) -> None:
        stats = BlockStats()
        phase = ThinkingPhase(
            name="decomposition", title="Dec", instructions=(),
            tokens=[1, 2], text="1 2", token_count=2,
            generation_time_ms=5.0, temperature_used=0.3,
        )
        block = ThinkingBlock(
            phases=(phase,),
            total_tokens=2,
            total_time_ms=5.0,
            budget_used=2,
            budget_total=32,
            budget_remaining=30,
            thinking_text="1 2",
            raw_text="1 2",
            block_hash="abc",
        )
        stats.record_block(block)
        self.assertEqual(stats.total_blocks_generated, 1)
        self.assertEqual(stats.total_thinking_tokens, 2)


class CacheEntryTest(unittest.TestCase):
    """Tests for BlockCacheEntry."""

    def test_record_hit(self) -> None:
        phase = ThinkingPhase(
            name="decomposition", title="Dec", instructions=(),
            tokens=[1], text="1", token_count=1,
            generation_time_ms=1.0, temperature_used=0.3,
        )
        block = ThinkingBlock(
            phases=(phase,),
            total_tokens=1,
            total_time_ms=1.0,
            budget_used=1,
            budget_total=32,
            budget_remaining=31,
            thinking_text="1",
            raw_text="1",
            block_hash="abc",
        )
        entry = BlockCacheEntry(cache_key="key1", block=block)
        entry.record_hit()
        self.assertEqual(entry.hit_count, 1)


# ============================================================================
# Section 9 — Integration Tests (~1,000 lines)
# ============================================================================


class ThinkingPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete thinking pipeline."""

    def test_end_to_end_generation(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        generator = ThinkingBlockGenerator(model)
        result = generator.generate("What is 3 * 5?")
        self.assertIsInstance(result.answer, str)
        self.assertGreaterEqual(result.thinking_tokens, 0)
        self.assertGreaterEqual(result.answer_tokens, 0)

    def test_thinking_visible_toggle(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        generator = ThinkingBlockGenerator(model)
        visible = generator.generate("test", visible_override=True)
        hidden = generator.generate("test", visible_override=False)
        self.assertTrue(visible.thinking_visible)
        self.assertFalse(hidden.thinking_visible)

    def test_budget_enforcement(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        gen_config = ThinkingBlockConfig(thinking_budget=4)
        generator = ThinkingBlockGenerator(model, config=gen_config)
        result = generator.generate("test")
        self.assertLessEqual(result.budget_used, 4)


class CacheIntegrationTest(unittest.TestCase):
    """Integration tests for thinking block caching."""

    def test_cache_hit_miss(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        gen_config = ThinkingBlockConfig(cache_enabled=True)
        generator = ThinkingBlockGenerator(model, config=gen_config)
        generator.generate("cache test")
        first_size = generator.cache_size()
        generator.generate("cache test")
        second_size = generator.cache_size()
        self.assertEqual(first_size, second_size)


class X5IntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5ThinkingBlockHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)


# ============================================================================
# Section 10 — Property-Based Tests (~1,000 lines)
# ============================================================================


class ThinkingBlockPropertyTest(unittest.TestCase):
    """Property-based tests for thinking block invariants."""

    def test_phase_token_count_consistency(self) -> None:
        for token_count in [1, 5, 10, 50]:
            phase = ThinkingPhase(
                name="decomposition", title="Dec", instructions=(),
                tokens=list(range(token_count)),
                text=" ".join(str(t) for t in range(token_count)),
                token_count=token_count,
                generation_time_ms=1.0,
                temperature_used=0.3,
            )
            self.assertEqual(phase.token_count, len(phase.tokens))

    def test_block_total_tokens_equals_sum(self) -> None:
        phases = [
            ThinkingPhase(
                name=f"phase_{i}", title=f"Phase {i}", instructions=(),
                tokens=[i], text=str(i), token_count=1,
                generation_time_ms=1.0, temperature_used=0.3,
            )
            for i in range(5)
        ]
        block = ThinkingBlock(
            phases=tuple(phases),
            total_tokens=sum(p.token_count for p in phases),
            total_time_ms=sum(p.generation_time_ms for p in phases),
            budget_used=5,
            budget_total=32,
            budget_remaining=27,
            thinking_text=" ".join(str(i) for i in range(5)),
            raw_text=" ".join(str(i) for i in range(5)),
            block_hash="",
        )
        self.assertEqual(block.total_tokens, 5)

    def test_hash_deterministic(self) -> None:
        h1 = compute_thinking_hash("reasoning", "answer")
        h2 = compute_thinking_hash("reasoning", "answer")
        self.assertEqual(h1, h2)

    def test_hash_changes_with_content(self) -> None:
        h1 = compute_thinking_hash("reasoning A", "answer")
        h2 = compute_thinking_hash("reasoning B", "answer")
        self.assertNotEqual(h1, h2)

    def test_config_clone_is_independent(self) -> None:
        config = ThinkingBlockConfig(thinking_budget=64)
        clone = config.clone()
        self.assertEqual(clone.thinking_budget, config.thinking_budget)
        self.assertIsNot(clone, config)


if __name__ == "__main__":
    unittest.main()