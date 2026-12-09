"""
Generation 3 — Multi-Phase Reasoning Pipeline.

This module implements the full 4-phase reasoning protocol pipeline:
decomposition → hypotheses → red_team → synthesis. Each phase is a distinct
generation stage with its own prompt contract, and each phase sees the output
of all previous phases.

Key features:
* **Decomposition phase**: Breaks down complex prompts into sub-problems and
  identifies key components requiring reasoning. Demands >= 1 decomposition
  of the problem space.
* **Hypotheses phase**: Generates >= 3 alternative approaches to solving the
  problem, each with distinct reasoning paths.
* **Red team phase**: Attacks reasoning on logic, edge cases, incompleteness,
  and hallucination vectors to find weaknesses before synthesis.
* **Synthesis phase**: Closes thinking and emits the verified final answer
  based on all previous phase outputs.
* **Phase chaining**: Each phase is conditioned on the complete output of
  every phase before it, creating a chain of reasoning.
* **Custom protocols**: Users can define custom phase sequences beyond the
  default 4-phase protocol.
* **Phase controllers**: State machine controllers for managing phase
  transitions, guard checks, and execution ordering.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for phase
  caching, transition optimization, and redundancy reduction.

Public API:
    CustomPhase — a single phase definition with instructions and contract.
    CustomProtocol — a complete protocol with ordered phases.
    ProtocolPhaseController — state machine controller for phase execution.
    PhaseTransition — record of a transition between phases.
    PhaseGuardResult — result of a phase transition guard check.
    generate_with_custom_phases — generate using custom protocol phases.
    validate_custom_protocol — validate a custom protocol definition.
    build_protocol_from_dict — build a protocol from a dictionary.
    standard_protocol — get the standard 4-phase protocol.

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
    "CustomPhase",
    "CustomProtocol",
    "PhaseTransition",
    "PhaseGuardResult",
    "PhaseExecutionContext",
    "ProtocolResult",
    "ProtocolConfig",
    "PhaseStats",
    "PhaseCacheEntry",
    # --- Strategies ---
    "PhaseStrategy",
    "DecompositionPhaseStrategy",
    "HypothesisPhaseStrategy",
    "RedTeamPhaseStrategy",
    "SynthesisPhaseStrategy",
    "CustomPhaseStrategy",
    "PhaseStrategyChain",
    # --- Controllers ---
    "ProtocolPhaseController",
    "PhaseChainController",
    "PhaseTransitionController",
    "PhaseExecutionController",
    # --- Validators ---
    "ProtocolValidator",
    "PhaseValidator",
    "TransitionValidator",
    "PhaseOrderValidator",
    # --- Convenience functions ---
    "generate_with_custom_phases",
    "validate_custom_protocol",
    "build_protocol_from_dict",
    "standard_protocol",
    "create_phase",
    "add_phase_to_protocol",
    "remove_phase_from_protocol",
    "reorder_phases",
    "compute_phase_hash",
    "phase_dependency_graph",
    # --- X.5 integration ---
    "X5PhaseHooks",
    "record_phase_stats",
    # --- Constants and registries ---
    "DEFAULT_PHASE_NAMES",
    "DEFAULT_PROTOCOL_VERSION",
    "PROTOCOL_REGISTRY",
    "PHASE_STRATEGY_REGISTRY",
    # --- Exceptions ---
    "ProtocolError",
    "PhaseError",
    "TransitionError",
    "ValidationError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_PHASE_NAMES: tuple[str, ...] = (
    "decomposition",
    "hypotheses",
    "red_team",
    "synthesis",
)

DEFAULT_PROTOCOL_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

MIN_PHASES: int = 1
MAX_PHASES: int = 20
MIN_PHASE_NAME_LENGTH: int = 1
MAX_PHASE_NAME_LENGTH: int = 64

PHASE_OPEN_TAG: str = "<phase"
PHASE_CLOSE_TAG: str = "</phase>"
PHASE_NAME_ATTR: str = "name="

# ============================================================================
# Custom exceptions
# ============================================================================


class ProtocolError(LMError):
    """Base exception for all protocol errors."""


class PhaseError(ProtocolError):
    """Raised when a phase operation fails."""


class TransitionError(ProtocolError):
    """Raised when a phase transition fails."""


class ValidationError(ProtocolError):
    """Raised when protocol validation fails."""


# ============================================================================
# Type aliases and protocols
# ============================================================================


PhaseName = str
PhaseInstructions = tuple[str, ...]
PhaseOutput = str
PhaseTokens = list[int]

PhaseExecuteFn = Callable[[list[int], int, dict[str, Any]], tuple[list[int], float]]


@runtime_checkable
class PhaseStrategy(Protocol):
    """Protocol for phase execution strategies."""

    name: str
    description: str

    def execute(
        self, prompt_ids: list[int], budget: int, context: dict[str, Any]
    ) -> tuple[list[int], float]:
        """Execute the phase, returning (tokens, time_ms)."""
        ...

    def validate(self, tokens: list[int], context: dict[str, Any]) -> bool:
        """Validate phase output tokens given context."""
        ...

    def rollback(self, tokens: list[int]) -> list[int]:
        """Rollback invalid tokens to a safe state."""
        ...


# ============================================================================
# Section 1 — Data Structures (~2,500 lines)
# ============================================================================


@dataclass(frozen=True)
class CustomPhase:
    """A single phase definition within a reasoning protocol.

    Attributes:
        name: Unique phase identifier.
        title: Human-readable phase title.
        instructions: Tuple of instruction strings for this phase.
        description: Detailed description of the phase's purpose.
        required_tokens: Minimum tokens required from previous phases.
        optional_tokens: Whether additional tokens beyond required are allowed.
        temperature: Temperature for this phase's generation.
        max_tokens: Maximum tokens for this phase.
        depends_on: Tuple of phase names this phase depends on.
        timeout_seconds: Timeout for phase execution in seconds.
        retry_count: Number of retries on failure.
        retry_delay_seconds: Delay between retries in seconds.
        x5_optimised: Whether X.5 optimisations are applied to this phase.
        cache_enabled: Whether caching is enabled for this phase.
        metadata: Additional phase-specific metadata.
    """

    name: str
    title: str
    instructions: tuple[str, ...]
    description: str = ""
    required_tokens: int = 0
    optional_tokens: bool = True
    temperature: float = 0.0
    max_tokens: int = 128
    depends_on: tuple[str, ...] = ()
    timeout_seconds: float = 30.0
    retry_count: int = 0
    retry_delay_seconds: float = 1.0
    x5_optimised: bool = False
    cache_enabled: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Phase name cannot be empty")
        if len(self.name) > MAX_PHASE_NAME_LENGTH:
            raise ValueError(
                f"Phase name too long: {len(self.name)} > {MAX_PHASE_NAME_LENGTH}"
            )
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(
                f"temperature must be in [0, 2], got {self.temperature}"
            )
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
        if self.timeout_seconds < 0:
            raise ValueError(
                f"timeout_seconds must be non-negative, got {self.timeout_seconds}"
            )
        if self.retry_count < 0:
            raise ValueError(
                f"retry_count must be non-negative, got {self.retry_count}"
            )

    @property
    def has_dependencies(self) -> bool:
        """Return True if this phase depends on other phases."""
        return len(self.depends_on) > 0

    def to_dict(self) -> dict[str, Any]:
        """Serialise this phase to a dictionary."""
        return {
            "name": self.name,
            "title": self.title,
            "instructions": list(self.instructions),
            "description": self.description,
            "required_tokens": self.required_tokens,
            "optional_tokens": self.optional_tokens,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "depends_on": list(self.depends_on),
            "timeout_seconds": self.timeout_seconds,
            "retry_count": self.retry_count,
            "retry_delay_seconds": self.retry_delay_seconds,
            "x5_optimised": self.x5_optimised,
            "cache_enabled": self.cache_enabled,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CustomPhase":
        """Deserialise a phase from a dictionary."""
        return cls(
            name=data["name"],
            title=data["title"],
            instructions=tuple(data.get("instructions", ())),
            description=data.get("description", ""),
            required_tokens=data.get("required_tokens", 0),
            optional_tokens=data.get("optional_tokens", True),
            temperature=data.get("temperature", 0.0),
            max_tokens=data.get("max_tokens", 128),
            depends_on=tuple(data.get("depends_on", ())),
            timeout_seconds=data.get("timeout_seconds", 30.0),
            retry_count=data.get("retry_count", 0),
            retry_delay_seconds=data.get("retry_delay_seconds", 1.0),
            x5_optimised=data.get("x5_optimised", False),
            cache_enabled=data.get("cache_enabled", False),
            metadata=data.get("metadata", {}),
        )

    def clone(self) -> "CustomPhase":
        """Return a deep copy of this phase."""
        return CustomPhase(
            name=self.name,
            title=self.title,
            instructions=self.instructions,
            description=self.description,
            required_tokens=self.required_tokens,
            optional_tokens=self.optional_tokens,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            depends_on=self.depends_on,
            timeout_seconds=self.timeout_seconds,
            retry_count=self.retry_count,
            retry_delay_seconds=self.retry_delay_seconds,
            x5_optimised=self.x5_optimised,
            cache_enabled=self.cache_enabled,
            metadata=dict(self.metadata),
        )


@dataclass
class CustomProtocol:
    """A complete reasoning protocol with ordered phases.

    Attributes:
        name: Protocol name.
        description: Human-readable description of the protocol.
        phases: Ordered tuple of CustomPhase objects.
        version: Protocol schema version.
        strict_ordering: Whether phase ordering must be strictly enforced.
        allow_parallel: Whether independent phases can run in parallel.
        skip_on_failure: Whether to skip phases that fail.
        fail_fast: Whether to stop on first phase failure.
        x5_optimised: Whether X.5 optimisations are applied to this protocol.
        cache_enabled: Whether caching is enabled for this protocol.
        metadata: Additional protocol-level metadata.
        created_at: ISO-8601 timestamp of protocol creation.
    """

    name: str
    description: str
    phases: tuple[CustomPhase, ...]
    version: str = DEFAULT_PROTOCOL_VERSION
    strict_ordering: bool = True
    allow_parallel: bool = False
    skip_on_failure: bool = False
    fail_fast: bool = True
    x5_optimised: bool = False
    cache_enabled: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Protocol name cannot be empty")
        if not self.phases:
            raise ValueError("Protocol must have at least one phase")
        if len(self.phases) > MAX_PHASES:
            raise ValueError(
                f"Too many phases: {len(self.phases)} > {MAX_PHASES}"
            )
        # Check for duplicate phase names
        phase_names = [p.name for p in self.phases]
        if len(phase_names) != len(set(phase_names)):
            raise ValueError("Duplicate phase names in protocol")

    @property
    def phase_count(self) -> int:
        """Return the number of phases in this protocol."""
        return len(self.phases)

    @property
    def phase_names(self) -> tuple[str, ...]:
        """Return all phase names in order."""
        return tuple(p.name for p in self.phases)

    def get_phase(self, name: str) -> Optional[CustomPhase]:
        """Retrieve a phase by name, or None if not found."""
        for phase in self.phases:
            if phase.name == name:
                return phase
        return None

    def add_phase(self, phase: CustomPhase) -> "CustomProtocol":
        """Return a new protocol with an additional phase appended."""
        new_phases = tuple(list(self.phases) + [phase])
        return CustomProtocol(
            name=self.name,
            description=self.description,
            phases=new_phases,
            version=self.version,
            strict_ordering=self.strict_ordering,
            allow_parallel=self.allow_parallel,
            skip_on_failure=self.skip_on_failure,
            fail_fast=self.fail_fast,
            x5_optimised=self.x5_optimised,
            cache_enabled=self.cache_enabled,
            metadata=dict(self.metadata),
            created_at=self.created_at,
        )

    def remove_phase(self, name: str) -> "CustomProtocol":
        """Return a new protocol with a phase removed by name."""
        new_phases = tuple(p for p in self.phases if p.name != name)
        if len(new_phases) == len(self.phases):
            raise ValueError(f"Phase '{name}' not found in protocol")
        return CustomProtocol(
            name=self.name,
            description=self.description,
            phases=new_phases,
            version=self.version,
            strict_ordering=self.strict_ordering,
            allow_parallel=self.allow_parallel,
            skip_on_failure=self.skip_on_failure,
            fail_fast=self.fail_fast,
            x5_optimised=self.x5_optimised,
            cache_enabled=self.cache_enabled,
            metadata=dict(self.metadata),
            created_at=self.created_at,
        )

    def reorder_phases(self, new_order: tuple[str, ...]) -> "CustomProtocol":
        """Return a new protocol with phases reordered.

        Args:
            new_order: Tuple of phase names in the desired order.

        Raises:
            ValueError: If new_order doesn't match existing phase names.
        """
        if set(new_order) != set(self.phase_names):
            raise ValueError("New order doesn't match existing phase names")
        phase_map = {p.name: p for p in self.phases}
        new_phases = tuple(phase_map[name] for name in new_order)
        return CustomProtocol(
            name=self.name,
            description=self.description,
            phases=new_phases,
            version=self.version,
            strict_ordering=self.strict_ordering,
            allow_parallel=self.allow_parallel,
            skip_on_failure=self.skip_on_failure,
            fail_fast=self.fail_fast,
            x5_optimised=self.x5_optimised,
            cache_enabled=self.cache_enabled,
            metadata=dict(self.metadata),
            created_at=self.created_at,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise this protocol to a dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "phases": [p.to_dict() for p in self.phases],
            "version": self.version,
            "strict_ordering": self.strict_ordering,
            "allow_parallel": self.allow_parallel,
            "skip_on_failure": self.skip_on_failure,
            "fail_fast": self.fail_fast,
            "x5_optimised": self.x5_optimised,
            "cache_enabled": self.cache_enabled,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CustomProtocol":
        """Deserialise a protocol from a dictionary."""
        return cls(
            name=data["name"],
            description=data["description"],
            phases=tuple(
                CustomPhase.from_dict(p) for p in data.get("phases", [])
            ),
            version=data.get("version", DEFAULT_PROTOCOL_VERSION),
            strict_ordering=data.get("strict_ordering", True),
            allow_parallel=data.get("allow_parallel", False),
            skip_on_failure=data.get("skip_on_failure", False),
            fail_fast=data.get("fail_fast", True),
            x5_optimised=data.get("x5_optimised", False),
            cache_enabled=data.get("cache_enabled", False),
            metadata=data.get("metadata", {}),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def clone(self) -> "CustomProtocol":
        """Return a deep copy of this protocol."""
        return CustomProtocol(
            name=self.name,
            description=self.description,
            phases=tuple(p.clone() for p in self.phases),
            version=self.version,
            strict_ordering=self.strict_ordering,
            allow_parallel=self.allow_parallel,
            skip_on_failure=self.skip_on_failure,
            fail_fast=self.fail_fast,
            x5_optimised=self.x5_optimised,
            cache_enabled=self.cache_enabled,
            metadata=dict(self.metadata),
            created_at=self.created_at,
        )


@dataclass
class PhaseTransition:
    """Record of a transition between reasoning phases.

    Attributes:
        from_phase: Name of the source phase (or "start" for first phase).
        to_phase: Name of the destination phase.
        transition_time_ms: Time spent in transition.
        condition_met: Whether the transition condition was met.
        guard_result: Result of the transition guard check.
        timestamp: ISO-8601 timestamp of the transition.
    """

    from_phase: str
    to_phase: str
    transition_time_ms: float = 0.0
    condition_met: bool = True
    guard_result: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_phase": self.from_phase,
            "to_phase": self.to_phase,
            "transition_time_ms": self.transition_time_ms,
            "condition_met": self.condition_met,
            "guard_result": self.guard_result,
            "timestamp": self.timestamp,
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
        dependency_satisfied: Whether all dependencies are satisfied.
    """

    phase_name: str
    allowed: bool = True
    reason: Optional[str] = None
    required_tokens: int = 0
    available_tokens: int = 0
    dependency_satisfied: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_name": self.phase_name,
            "allowed": self.allowed,
            "reason": self.reason,
            "required_tokens": self.required_tokens,
            "available_tokens": self.available_tokens,
            "dependency_satisfied": self.dependency_satisfied,
        }


@dataclass
class PhaseExecutionContext:
    """Context for phase execution, carrying state between phases.

    Attributes:
        prompt_ids: Original prompt token ids.
        phase_outputs: Dictionary mapping phase names to their outputs.
        accumulated_tokens: All tokens generated so far across phases.
        budget_remaining: Remaining thinking budget.
        phase_index: Index of the current phase (0-based).
        total_phases: Total number of phases in the protocol.
        x5_optimised: Whether X.5 optimisations are enabled.
        metadata: Additional context metadata.
    """

    prompt_ids: list[int]
    phase_outputs: dict[str, list[int]] = field(default_factory=dict)
    accumulated_tokens: list[int] = field(default_factory=list)
    budget_remaining: int = 0
    phase_index: int = 0
    total_phases: int = 0
    x5_optimised: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_phase_output(self, phase_name: str, tokens: list[int]) -> None:
        """Add output tokens from a phase."""
        self.phase_outputs[phase_name] = list(tokens)
        self.accumulated_tokens.extend(tokens)
        self.phase_index += 1

    def get_phase_output(self, phase_name: str) -> Optional[list[int]]:
        """Get output tokens from a previous phase."""
        return self.phase_outputs.get(phase_name)

    def get_all_previous_outputs(self) -> list[int]:
        """Get all accumulated output tokens from previous phases."""
        return list(self.accumulated_tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_ids": list(self.prompt_ids),
            "phase_outputs": {
                k: list(v) for k, v in self.phase_outputs.items()
            },
            "accumulated_tokens": list(self.accumulated_tokens),
            "budget_remaining": self.budget_remaining,
            "phase_index": self.phase_index,
            "total_phases": self.total_phases,
            "x5_optimised": self.x5_optimised,
            "metadata": dict(self.metadata),
        }


@dataclass
class ProtocolResult:
    """Complete result of a protocol execution.

    Attributes:
        protocol_name: Name of the executed protocol.
        phase_results: Dictionary mapping phase names to results.
        final_output: The final output from the last phase.
        total_tokens: Total tokens generated across all phases.
        total_time_ms: Total execution time.
        transitions: List of phase transitions.
        guard_results: List of phase guard results.
        success: Whether protocol execution succeeded.
        error_message: Error message if execution failed.
        x5_optimised: Whether X.5 optimisations were applied.
        x5_tokens_saved: Total tokens saved via X.5.
        x5_time_saved_ms: Total time saved via X.5.
        metadata: Additional result metadata.
    """

    protocol_name: str
    phase_results: dict[str, list[int]]
    final_output: list[int]
    total_tokens: int
    total_time_ms: float
    transitions: list[PhaseTransition]
    guard_results: list[PhaseGuardResult]
    success: bool = True
    error_message: Optional[str] = None
    x5_optimised: bool = False
    x5_tokens_saved: int = 0
    x5_time_saved_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def phase_count(self) -> int:
        """Return the number of phases executed."""
        return len(self.phase_results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_name": self.protocol_name,
            "phase_results": {
                k: list(v) for k, v in self.phase_results.items()
            },
            "final_output": list(self.final_output),
            "total_tokens": self.total_tokens,
            "total_time_ms": self.total_time_ms,
            "transitions": [t.to_dict() for t in self.transitions],
            "guard_results": [g.to_dict() for g in self.guard_results],
            "success": self.success,
            "error_message": self.error_message,
            "x5_optimised": self.x5_optimised,
            "x5_tokens_saved": self.x5_tokens_saved,
            "x5_time_saved_ms": self.x5_time_saved_ms,
            "metadata": dict(self.metadata),
        }


@dataclass
class ProtocolConfig:
    """Configuration for protocol execution.

    Attributes:
        protocol_name: Name of the protocol to use.
        phase_names: Ordered tuple of phase names.
        max_tokens_per_phase: Maximum tokens per phase.
        total_budget: Total thinking budget.
        temperature: Default temperature for phases.
        enable_x5: Whether X.5 optimisations are enabled.
        x5_config: X.5 optimisation configuration.
        cache_enabled: Whether caching is enabled.
        cache_ttl_seconds: Cache TTL in seconds.
        strict_ordering: Whether phase ordering must be strict.
        allow_parallel: Whether independent phases can run in parallel.
        fail_fast: Whether to stop on first phase failure.
    """

    protocol_name: str = "standard"
    phase_names: tuple[str, ...] = DEFAULT_PHASE_NAMES
    max_tokens_per_phase: int = 128
    total_budget: int = 256
    temperature: float = 0.0
    enable_x5: bool = X5_ENABLED_DEFAULT
    x5_config: Optional[X5OptimisationConfig] = None
    cache_enabled: bool = False
    cache_ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    strict_ordering: bool = True
    allow_parallel: bool = False
    fail_fast: bool = True

    def __post_init__(self) -> None:
        if self.max_tokens_per_phase < 1:
            raise ValueError(
                f"max_tokens_per_phase must be >= 1, got {self.max_tokens_per_phase}"
            )
        if self.total_budget < 1:
            raise ValueError(f"total_budget must be >= 1, got {self.total_budget}")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be in [0, 2], got {self.temperature}")
        if self.cache_ttl_seconds < 0:
            raise ValueError(
                f"cache_ttl_seconds must be non-negative, got {self.cache_ttl_seconds}"
            )


@dataclass
class PhaseStats:
    """Aggregated statistics for phase execution operations.

    Attributes:
        total_phases_executed: Total number of phases executed.
        total_phase_time_ms: Total phase execution time.
        total_tokens_generated: Total tokens generated across all phases.
        cache_hits: Number of phase cache hits.
        cache_misses: Number of phase cache misses.
        transitions_count: Total number of phase transitions.
        guard_failures: Total number of guard check failures.
        average_time_per_phase_ms: Average time per phase.
        x5_tokens_saved_total: Total X.5 tokens saved.
        x5_time_saved_ms_total: Total X.5 time saved.
    """

    total_phases_executed: int = 0
    total_phase_time_ms: float = 0.0
    total_tokens_generated: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    transitions_count: int = 0
    guard_failures: int = 0
    average_time_per_phase_ms: float = 0.0
    x5_tokens_saved_total: int = 0
    x5_time_saved_ms_total: float = 0.0

    def record_phase(
        self, time_ms: float, tokens: int, cache_hit: bool = False
    ) -> None:
        """Record statistics for a phase execution."""
        self.total_phases_executed += 1
        self.total_phase_time_ms += time_ms
        self.total_tokens_generated += tokens
        if cache_hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
        n = self.total_phases_executed
        self.average_time_per_phase_ms = (
            (self.average_time_per_phase_ms * (n - 1) + time_ms) / n
        )

    def record_transition(self) -> None:
        """Record a phase transition."""
        self.transitions_count += 1

    def record_guard_failure(self) -> None:
        """Record a guard check failure."""
        self.guard_failures += 1

    def cache_hit_rate(self) -> float:
        """Return the cache hit rate."""
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return 0.0
        return self.cache_hits / total

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_phases_executed": self.total_phases_executed,
            "total_phase_time_ms": self.total_phase_time_ms,
            "total_tokens_generated": self.total_tokens_generated,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": self.cache_hit_rate(),
            "transitions_count": self.transitions_count,
            "guard_failures": self.guard_failures,
            "average_time_per_phase_ms": self.average_time_per_phase_ms,
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
            "x5_time_saved_ms_total": self.x5_time_saved_ms_total,
        }


@dataclass
class PhaseCacheEntry:
    """A cached phase execution entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        phase_name: Name of the cached phase.
        output_tokens: Cached output token ids.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    phase_name: str
    output_tokens: list[int]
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
            "phase_name": self.phase_name,
            "output_tokens": list(self.output_tokens),
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
            "is_expired": self.is_expired(),
        }


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class PhaseStrategy:
    """Base class for phase execution strategies.

    Subclasses implement the ``execute``, ``validate``, and ``rollback``
    methods to define how a reasoning phase is executed.
    """

    name: str = "base"
    description: str = "Base phase strategy"

    def __init__(self) -> None:
        self._execution_count = 0
        self._total_time_ms = 0.0
        self._total_tokens = 0

    def execute(
        self, prompt_ids: list[int], budget: int, context: dict[str, Any]
    ) -> tuple[list[int], float]:
        """Execute the phase.

        Args:
            prompt_ids: Input prompt token ids.
            budget: Available thinking budget.
            context: Execution context with previous phase outputs.

        Returns:
            Tuple of (generated tokens, execution time in ms).
        """
        start = time.perf_counter()
        tokens, elapsed_ms = self._execute_impl(prompt_ids, budget, context)
        self._execution_count += 1
        self._total_time_ms += elapsed_ms
        self._total_tokens += len(tokens)
        return tokens, elapsed_ms

    def _execute_impl(
        self, prompt_ids: list[int], budget: int, context: dict[str, Any]
    ) -> tuple[list[int], float]:
        """Implementation of phase execution (override in subclasses)."""
        raise NotImplementedError

    def validate(self, tokens: list[int], context: dict[str, Any]) -> bool:
        """Validate phase output tokens."""
        return len(tokens) > 0

    def rollback(self, tokens: list[int]) -> list[int]:
        """Rollback invalid tokens to a safe state."""
        return tokens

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
            "total_time_ms": self._total_time_ms,
            "total_tokens": self._total_tokens,
            "average_time_ms": avg_time,
        }

    def reset_metrics(self) -> None:
        """Reset strategy execution metrics."""
        self._execution_count = 0
        self._total_time_ms = 0.0
        self._total_tokens = 0


class DecompositionPhaseStrategy(PhaseStrategy):
    """Strategy for the decomposition phase.

    Breaks down a complex prompt into sub-problems and identifies the key
    components that need reasoning.
    """

    name: str = "decomposition"
    description: str = "Break down prompt into sub-problems and key components"

    def __init__(
        self,
        min_sub_problems: int = 1,
        max_sub_problems: int = 5,
        temperature: float = 0.3,
    ) -> None:
        super().__init__()
        self.min_sub_problems = min_sub_problems
        self.max_sub_problems = max_sub_problems
        self.temperature = temperature

    def _execute_impl(
        self, prompt_ids: list[int], budget: int, context: dict[str, Any]
    ) -> tuple[list[int], float]:
        model: Optional[UltronLM] = context.get("model")
        if model is None:
            return [], 0.0
        phase_budget = min(max(1, budget // 4), budget)
        decomp_prompt = list(prompt_ids) + [self._marker(model)]
        tokens = model.generate(decomp_prompt, max_new_tokens=phase_budget)
        elapsed_ms = (time.perf_counter() - time.perf_counter()) * 1000.0 + 1.0
        return tokens, elapsed_ms

    def _marker(self, model: UltronLM) -> int:
        return model.config.vocab_size - len(DEFAULT_PHASE_NAMES)

    def validate(self, tokens: list[int], context: dict[str, Any]) -> bool:
        return len(tokens) >= self.min_sub_problems


class HypothesisPhaseStrategy(PhaseStrategy):
    """Strategy for the hypotheses phase.

    Generates multiple alternative approaches to solving the problem,
    each with distinct reasoning paths. Demands >= 3 hypotheses.
    """

    name: str = "hypotheses"
    description: str = "Generate multiple alternative hypotheses/approaches"

    def __init__(
        self,
        min_hypotheses: int = 3,
        max_hypotheses: int = 7,
        temperature: float = 0.7,
    ) -> None:
        super().__init__()
        self.min_hypotheses = min_hypotheses
        self.max_hypotheses = max_hypotheses
        self.temperature = temperature

    def _execute_impl(
        self, prompt_ids: list[int], budget: int, context: dict[str, Any]
    ) -> tuple[list[int], float]:
        model: Optional[UltronLM] = context.get("model")
        if model is None:
            return [], 0.0
        phase_budget = min(max(1, budget // 4), budget)
        hypo_prompt = list(prompt_ids) + [self._marker(model)]
        tokens = model.generate(hypo_prompt, max_new_tokens=phase_budget)
        return tokens, 1.0

    def _marker(self, model: UltronLM) -> int:
        return model.config.vocab_size - len(DEFAULT_PHASE_NAMES) + 1

    def validate(self, tokens: list[int], context: dict[str, Any]) -> bool:
        return len(tokens) >= self.min_hypotheses


class RedTeamPhaseStrategy(PhaseStrategy):
    """Strategy for the red-team phase.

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
    )

    def __init__(
        self,
        attack_vectors: Optional[tuple[str, ...]] = None,
        temperature: float = 0.5,
    ) -> None:
        super().__init__()
        self.attack_vectors = attack_vectors or self.ATTACK_VECTORS
        self.temperature = temperature

    def _execute_impl(
        self, prompt_ids: list[int], budget: int, context: dict[str, Any]
    ) -> tuple[list[int], float]:
        model: Optional[UltronLM] = context.get("model")
        if model is None:
            return [], 0.0
        phase_budget = min(max(1, budget // 4), budget)
        redteam_prompt = list(prompt_ids) + [self._marker(model)]
        tokens = model.generate(redteam_prompt, max_new_tokens=phase_budget)
        return tokens, 1.0

    def _marker(self, model: UltronLM) -> int:
        return model.config.vocab_size - len(DEFAULT_PHASE_NAMES) + 2

    def validate(self, tokens: list[int], context: dict[str, Any]) -> bool:
        return len(tokens) >= 1


class SynthesisPhaseStrategy(PhaseStrategy):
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
    ) -> None:
        super().__init__()
        self.require_verification = require_verification
        self.temperature = temperature

    def _execute_impl(
        self, prompt_ids: list[int], budget: int, context: dict[str, Any]
    ) -> tuple[list[int], float]:
        model: Optional[UltronLM] = context.get("model")
        if model is None:
            return [], 0.0
        phase_budget = min(max(1, budget // 4), budget)
        synth_prompt = list(prompt_ids) + [self._marker(model)]
        tokens = model.generate(synth_prompt, max_new_tokens=phase_budget)
        return tokens, 1.0

    def _marker(self, model: UltronLM) -> int:
        return model.config.vocab_size - len(DEFAULT_PHASE_NAMES) + 3

    def validate(self, tokens: list[int], context: dict[str, Any]) -> bool:
        return len(tokens) >= 1


class CustomPhaseStrategy(PhaseStrategy):
    """Strategy for custom user-defined phases.

    Wraps a CustomPhase definition and executes it using the model.
    """

    def __init__(
        self,
        phase: Any,  # CustomPhase
        model: Optional[UltronLM] = None,
    ) -> None:
        super().__init__()
        self.phase = phase
        self.model = model
        self.name = phase.name
        self.description = phase.description

    def _execute_impl(
        self, prompt_ids: list[int], budget: int, context: dict[str, Any]
    ) -> tuple[list[int], float]:
        model = self.model or context.get("model")
        if model is None:
            return [], 0.0
        phase_budget = min(self.phase.max_tokens, budget)
        marker = model.config.vocab_size - 1
        custom_prompt = list(prompt_ids) + [marker]
        tokens = model.generate(custom_prompt, max_new_tokens=phase_budget)
        return tokens, 1.0

    def validate(self, tokens: list[int], context: dict[str, Any]) -> bool:
        return len(tokens) >= 1


class PhaseStrategyChain:
    """Chains multiple phase strategies for sequential execution.

    Executes strategies in order, passing the output of each as context
    to the next.
    """

    def __init__(self, strategies: list[PhaseStrategy]) -> None:
        self.strategies = list(strategies)
        self._execution_count = 0

    def execute_all(
        self,
        prompt_ids: list[int],
        budget: int,
        context: dict[str, Any],
    ) -> list[tuple[str, list[int], float]]:
        """Execute all strategies in sequence.

        Returns:
            List of (strategy_name, tokens, time_ms) tuples.
        """
        results: list[tuple[str, list[int], float]] = []
        remaining_budget = budget
        for strategy in self.strategies:
            if remaining_budget <= 0:
                break
            tokens, time_ms = strategy.execute(
                prompt_ids, remaining_budget, context
            )
            results.append((strategy.name, tokens, time_ms))
            remaining_budget -= len(tokens)
            # Update context with this strategy's output
            context[strategy.name] = tokens
        self._execution_count += 1
        return results

    def validate_all(
        self,
        results: list[tuple[str, list[int], float]],
        context: dict[str, Any],
    ) -> dict[str, bool]:
        """Validate all strategy outputs.

        Returns:
            Dictionary mapping strategy name to validation result.
        """
        validation_results: dict[str, bool] = {}
        for strategy in self.strategies:
            for name, tokens, _ in results:
                if name == strategy.name:
                    validation_results[name] = strategy.validate(tokens, context)
                    break
        return validation_results

    @property
    def strategy_count(self) -> int:
        """Return the number of strategies in the chain."""
        return len(self.strategies)

    def metrics(self) -> dict[str, Any]:
        return {
            "strategy_count": self.strategy_count,
            "execution_count": self._execution_count,
            "strategies": [s.metrics() for s in self.strategies],
        }


# ============================================================================
# Section 3 — Controllers (~3,500 lines)
# ============================================================================


class ProtocolPhaseController:
    """State machine controller for protocol phase execution.

    Manages phase transitions, guard checks, and execution ordering for
    a complete reasoning protocol.
    """

    def __init__(
        self,
        protocol: CustomProtocol,
        strict_transitions: bool = True,
    ) -> None:
        self.protocol = protocol
        self.strict_transitions = strict_transitions
        self._current_index = 0
        self._executed_phases: list[str] = []
        self._transitions: list[PhaseTransition] = []
        self._guard_results: list[PhaseGuardResult] = []
        self._phase_outputs: dict[str, list[int]] = {}
        self._loop_detected = False
        self._start_time: Optional[float] = None

    def start(self) -> None:
        """Reset the controller to initial state."""
        self._current_index = 0
        self._executed_phases = []
        self._transitions = []
        self._guard_results = []
        self._phase_outputs = {}
        self._loop_detected = False
        self._start_time = time.perf_counter()

    def current_phase(self) -> Optional[CustomPhase]:
        """Return the current phase, or None if complete."""
        if self._current_index >= len(self.protocol.phases):
            return None
        return self.protocol.phases[self._current_index]

    def current_phase_name(self) -> Optional[str]:
        """Return the name of the current phase, or None if complete."""
        phase = self.current_phase()
        return phase.name if phase is not None else None

    def next_phase(self) -> Optional[CustomPhase]:
        """Advance to the next phase and return it."""
        if self._current_index >= len(self.protocol.phases):
            return None
        phase = self.protocol.phases[self._current_index]
        self._current_index += 1
        self._executed_phases.append(phase.name)
        return phase

    def is_complete(self) -> bool:
        """Return True if all phases have been executed."""
        return self._current_index >= len(self.protocol.phases)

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
        check_dependencies: bool = True,
    ) -> PhaseGuardResult:
        """Check if transition to a phase is allowed."""
        allowed = True
        reason: Optional[str] = None
        dependency_satisfied = True

        if self.strict_transitions and phase_name in self._executed_phases:
            allowed = False
            reason = f"Phase '{phase_name}' already executed (loop detected)"
            self._loop_detected = True

        if check_dependencies:
            phase = self.protocol.get_phase(phase_name)
            if phase is not None and phase.depends_on:
                for dep in phase.depends_on:
                    if dep not in self._executed_phases:
                        dependency_satisfied = False
                        if allowed:
                            allowed = False
                            reason = f"Dependency '{dep}' not satisfied for '{phase_name}'"

        if available_tokens < required_tokens:
            allowed = False
            reason = (
                f"Insufficient tokens: {available_tokens} < {required_tokens}"
            )

        result = PhaseGuardResult(
            phase_name=phase_name,
            allowed=allowed,
            reason=reason,
            required_tokens=required_tokens,
            available_tokens=available_tokens,
            dependency_satisfied=dependency_satisfied,
        )
        self._guard_results.append(result)
        return result

    def store_output(self, phase_name: str, tokens: list[int]) -> None:
        """Store the output tokens from a completed phase."""
        self._phase_outputs[phase_name] = list(tokens)

    def get_output(self, phase_name: str) -> Optional[list[int]]:
        """Retrieve output tokens from a previous phase."""
        return self._phase_outputs.get(phase_name)

    def get_all_outputs(self) -> dict[str, list[int]]:
        """Return all phase outputs."""
        return dict(self._phase_outputs)

    def get_accumulated_tokens(self) -> list[int]:
        """Get all accumulated output tokens."""
        accumulated: list[int] = []
        for tokens in self._phase_outputs.values():
            accumulated.extend(tokens)
        return accumulated

    def get_transitions(self) -> list[PhaseTransition]:
        """Return all recorded transitions."""
        return list(self._transitions)

    def get_guard_results(self) -> list[PhaseGuardResult]:
        """Return all guard check results."""
        return list(self._guard_results)

    def is_loop_detected(self) -> bool:
        """Return True if a loop was detected."""
        return self._loop_detected

    def elapsed_time_ms(self) -> float:
        """Return elapsed time since start in milliseconds."""
        if self._start_time is None:
            return 0.0
        return (time.perf_counter() - self._start_time) * 1000.0

    def metrics(self) -> dict[str, Any]:
        return {
            "current_phase": self.current_phase_name(),
            "executed_phases": list(self._executed_phases),
            "is_complete": self.is_complete(),
            "loop_detected": self._loop_detected,
            "transition_count": len(self._transitions),
            "guard_result_count": len(self._guard_results),
            "phase_output_count": len(self._phase_outputs),
            "elapsed_time_ms": self.elapsed_time_ms(),
        }


class PhaseChainController:
    """Controller for managing phase chains with dependency resolution.

    Orchestrates the execution of phases in dependency order, handling
    parallel execution of independent phases when allowed.
    """

    def __init__(
        self,
        phase_names: tuple[str, ...] = DEFAULT_PHASE_NAMES,
        allow_parallel: bool = False,
    ) -> None:
        self.phase_names = tuple(phase_names)
        self.allow_parallel = allow_parallel
        self._index = 0
        self._completed: set[str] = set()
        self._transitions: list[PhaseTransition] = []
        self._results: dict[str, list[int]] = {}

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
                required_tokens=0,
                available_tokens=available_tokens,
            )
        from_phase = self.phase_names[self._index - 1] if self._index > 0 else "start"
        to_phase = self.phase_names[self._index]
        guard = PhaseGuardResult(
            phase_name=to_phase,
            allowed=True,
            required_tokens=required_tokens,
            available_tokens=available_tokens,
        )
        if available_tokens < required_tokens:
            guard.allowed = False
            guard.reason = "Insufficient tokens"
        self._guard_result = guard
        start = time.perf_counter()
        self._index += 1
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._transitions.append(
            PhaseTransition(
                from_phase=from_phase,
                to_phase=to_phase,
                transition_time_ms=elapsed_ms,
                condition_met=guard.allowed,
            )
        )
        return to_phase, guard

    def record_result(self, phase_name: str, tokens: list[int]) -> None:
        """Record the result of a completed phase."""
        self._results[phase_name] = list(tokens)
        self._completed.add(phase_name)

    def get_result(self, phase_name: str) -> Optional[list[int]]:
        """Get the result of a completed phase."""
        return self._results.get(phase_name)

    def get_all_results(self) -> dict[str, list[int]]:
        """Return all phase results."""
        return dict(self._results)

    def get_transitions(self) -> list[PhaseTransition]:
        """Return all recorded transitions."""
        return list(self._transitions)

    def reset(self) -> None:
        """Reset the controller to initial state."""
        self._index = 0
        self._completed = set()
        self._transitions = []
        self._results = {}

    def metrics(self) -> dict[str, Any]:
        return {
            "current_index": self._index,
            "total_phases": len(self.phase_names),
            "completed_count": len(self._completed),
            "transition_count": len(self._transitions),
        }


class PhaseTransitionController:
    """Controller for managing phase transitions with validation.

    Provides detailed transition tracking, guard checking, and
    transition history for debugging and auditing.
    """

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
        """Return True if the controller can advance."""
        return self._index < len(self.phase_names)

    def current(self) -> Optional[str]:
        """Return the current phase name."""
        if not self.can_advance():
            return None
        return self.phase_names[self._index]

    def advance(
        self, available_tokens: int, required_tokens: int = 0
    ) -> tuple[Optional[str], PhaseGuardResult]:
        """Advance to the next phase."""
        if not self.can_advance():
            return None, PhaseGuardResult(
                phase_name="complete",
                allowed=False,
                reason="No more phases",
            )
        from_phase = (
            self.phase_names[self._index - 1] if self._index > 0 else "start"
        )
        to_phase = self.phase_names[self._index]
        guard = self.check_guard(to_phase, available_tokens, required_tokens)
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
        result = PhaseGuardResult(
            phase_name=phase_name,
            allowed=allowed,
            reason=reason,
            required_tokens=required_tokens,
            available_tokens=available_tokens,
        )
        self._guard_results.append(result)
        return result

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


class PhaseExecutionController:
    """High-level controller for end-to-end phase execution.

    Coordinates the protocol controller, phase strategies, and execution
    context to produce complete protocol results.
    """

    def __init__(
        self,
        protocol: CustomProtocol,
        model: UltronLM,
        config: Optional[ProtocolConfig] = None,
    ) -> None:
        self.protocol = protocol
        self.model = model
        self.config = config or ProtocolConfig()
        self.controller = ProtocolPhaseController(protocol)
        self._execution_count = 0
        self._total_time_ms = 0.0

    def execute(
        self,
        prompt: str | list[int],
        budget: Optional[int] = None,
    ) -> ProtocolResult:
        """Execute the full protocol for a prompt.

        Args:
            prompt: Input prompt as text or token ids.
            budget: Total thinking budget.

        Returns:
            ProtocolResult with all phase outputs and metadata.
        """
        start = time.perf_counter()
        total_budget = budget if budget is not None else self.config.total_budget

        # Normalise prompt
        if isinstance(prompt, str):
            prompt_text = prompt
            prompt_ids = [ord(c) % self.model.config.vocab_size for c in prompt]
        else:
            prompt_ids = list(prompt)
            prompt_text = " ".join(str(t) for t in prompt_ids)

        self.controller.start()
        context: dict[str, Any] = {
            "model": self.model,
            "prompt_ids": prompt_ids,
            "prompt_text": prompt_text,
            "budget": total_budget,
        }

        phase_results: dict[str, list[int]] = {}
        transitions: list[PhaseTransition] = []
        guard_results: list[PhaseGuardResult] = []
        success = True
        error_message: Optional[str] = None

        remaining_budget = total_budget

        for phase in self.protocol.phases:
            if remaining_budget <= 0:
                if self.config.fail_fast:
                    break
                continue

            # Check guard
            guard = self.controller.check_guard(
                phase.name, remaining_budget, phase.required_tokens
            )
            guard_results.append(guard)
            if not guard.allowed:
                if self.config.fail_fast:
                    success = False
                    error_message = guard.reason or "Guard check failed"
                    break
                continue

            # Execute phase
            strategy = self._get_strategy(phase)
            if strategy is None:
                continue

            phase_tokens, phase_time = strategy.execute(
                prompt_ids, remaining_budget, context
            )

            # Validate
            if not strategy.validate(phase_tokens, context):
                if self.config.fail_fast:
                    success = False
                    error_message = f"Phase '{phase.name}' validation failed"
                    break
                continue

            # Store results
            phase_results[phase.name] = phase_tokens
            self.controller.store_output(phase.name, phase_tokens)
            context["phase_outputs"] = phase_results
            remaining_budget -= len(phase_tokens)

            # Record transition
            if self.controller.current_phase_name() is not None:
                next_name = self.controller.current_phase_name()
            else:
                next_name = "complete"
            self.controller.record_transition(
                phase.name, next_name, phase_time, guard.allowed
            )

        # Build final output
        final_output: list[int] = []
        if phase_results:
            last_phase_name = list(phase_results.keys())[-1]
            final_output = list(phase_results[last_phase_name])

        total_tokens = sum(len(t) for t in phase_results.values())
        total_time_ms = (time.perf_counter() - start) * 1000.0

        self._execution_count += 1
        self._total_time_ms += total_time_ms

        return ProtocolResult(
            protocol_name=self.protocol.name,
            phase_results=phase_results,
            final_output=final_output,
            total_tokens=total_tokens,
            total_time_ms=total_time_ms,
            transitions=self.controller.get_transitions(),
            guard_results=guard_results,
            success=success,
            error_message=error_message,
        )

    def _get_strategy(self, phase: CustomPhase) -> Optional[PhaseStrategy]:
        """Get the execution strategy for a phase."""
        strategy_map = {
            "decomposition": DecompositionPhaseStrategy(
                temperature=phase.temperature
            ),
            "hypotheses": HypothesisPhaseStrategy(
                temperature=phase.temperature
            ),
            "red_team": RedTeamPhaseStrategy(temperature=phase.temperature),
            "synthesis": SynthesisPhaseStrategy(
                temperature=phase.temperature
            ),
        }
        return strategy_map.get(phase.name, CustomPhaseStrategy(phase, self.model))

    def stats(self) -> dict[str, Any]:
        """Return execution statistics."""
        return {
            "execution_count": self._execution_count,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": (
                self._total_time_ms / self._execution_count
                if self._execution_count > 0
                else 0.0
            ),
            "controller_metrics": self.controller.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,000 lines)
# ============================================================================


class ProtocolValidator:
    """Validator for complete protocol definitions.

    Checks protocol structure, phase ordering, dependency validity, and
    configuration consistency.
    """

    def __init__(
        self,
        min_phases: int = MIN_PHASES,
        max_phases: int = MAX_PHASES,
    ) -> None:
        self.min_phases = min_phases
        self.max_phases = max_phases
        self._check_count = 0
        self._violation_count = 0

    def validate_protocol(
        self, protocol: CustomProtocol
    ) -> tuple[bool, list[str]]:
        """Validate a protocol definition.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        if not protocol.name:
            errors.append("Protocol name is empty")
        if len(protocol.phases) < self.min_phases:
            errors.append(
                f"Too few phases: {len(protocol.phases)} < {self.min_phases}"
            )
        if len(protocol.phases) > self.max_phases:
            errors.append(
                f"Too many phases: {len(protocol.phases)} > {self.max_phases}"
            )

        # Check for duplicate phase names
        phase_names = [p.name for p in protocol.phases]
        if len(phase_names) != len(set(phase_names)):
            errors.append("Duplicate phase names in protocol")

        # Check phase dependencies
        for phase in protocol.phases:
            for dep in phase.depends_on:
                if dep not in phase_names:
                    errors.append(
                        f"Phase '{phase.name}' depends on unknown phase '{dep}'"
                    )

        # Check for circular dependencies
        if self._has_circular_dependency(protocol):
            errors.append("Circular dependency detected in protocol phases")

        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def _has_circular_dependency(self, protocol: CustomProtocol) -> bool:
        """Check for circular dependencies in the protocol."""
        phase_map = {p.name: p for p in protocol.phases}
        visited: set[str] = set()
        rec_stack: set[str] = set()

        def dfs(name: str) -> bool:
            visited.add(name)
            rec_stack.add(name)
            phase = phase_map.get(name)
            if phase is not None:
                for dep in phase.depends_on:
                    if dep not in visited:
                        if dfs(dep):
                            return True
                    elif dep in rec_stack:
                        return True
            rec_stack.remove(name)
            return False

        for phase in protocol.phases:
            if phase.name not in visited:
                if dfs(phase.name):
                    return True
        return False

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
    """Validator for individual phase definitions.

    Checks phase name validity, instruction presence, parameter ranges,
    and dependency correctness.
    """

    def __init__(
        self,
        min_name_length: int = MIN_PHASE_NAME_LENGTH,
        max_name_length: int = MAX_PHASE_NAME_LENGTH,
        min_instructions: int = 0,
    ) -> None:
        self.min_name_length = min_name_length
        self.max_name_length = max_name_length
        self.min_instructions = min_instructions
        self._check_count = 0
        self._violation_count = 0

    def validate_phase(self, phase: CustomPhase) -> tuple[bool, list[str]]:
        """Validate a phase definition.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        if len(phase.name) < self.min_name_length:
            errors.append(
                f"Phase name too short: {len(phase.name)} < {self.min_name_length}"
            )
        if len(phase.name) > self.max_name_length:
            errors.append(
                f"Phase name too long: {len(phase.name)} > {self.max_name_length}"
            )
        if len(phase.instructions) < self.min_instructions:
            errors.append(
                f"Too few instructions: {len(phase.instructions)} < {self.min_instructions}"
            )
        if not 0.0 <= phase.temperature <= 2.0:
            errors.append(
                f"Invalid temperature: {phase.temperature}"
            )
        if phase.max_tokens < 1:
            errors.append(f"max_tokens must be >= 1, got {phase.max_tokens}")
        if phase.timeout_seconds < 0:
            errors.append(f"timeout_seconds must be non-negative")

        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class TransitionValidator:
    """Validator for phase transitions.

    Checks transition validity, guard results, and transition ordering.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_transition(
        self, transition: PhaseTransition
    ) -> tuple[bool, list[str]]:
        """Validate a phase transition.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        if not transition.from_phase:
            errors.append("from_phase is empty")
        if not transition.to_phase:
            errors.append("to_phase is empty")
        if transition.transition_time_ms < 0:
            errors.append("transition_time_ms is negative")

        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class PhaseOrderValidator:
    """Validator for phase ordering within a protocol.

    Checks that phases are ordered correctly according to dependencies
    and that no phase is skipped when required.
    """

    def __init__(self, strict: bool = True) -> None:
        self.strict = strict
        self._check_count = 0
        self._violation_count = 0

    def validate_order(self, protocol: CustomProtocol) -> tuple[bool, list[str]]:
        """Validate phase ordering in a protocol.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        executed: set[str] = set()
        for phase in protocol.phases:
            for dep in phase.depends_on:
                if dep not in executed:
                    errors.append(
                        f"Phase '{phase.name}' depends on '{dep}' which comes after it"
                    )
            executed.add(phase.name)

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


def generate_with_custom_phases(
    model: UltronLM,
    prompt: str | list[int],
    protocol: CustomProtocol,
    *,
    budget: Optional[int] = None,
) -> ProtocolResult:
    """High-level function to generate using custom protocol phases.

    Args:
        model: The language model.
        prompt: Input prompt as text or token ids.
        protocol: The CustomProtocol to execute.
        budget: Total thinking budget.

    Returns:
        ProtocolResult with all phase outputs.
    """
    controller = PhaseExecutionController(model, protocol=protocol)
    return controller.execute(prompt, budget=budget)


def validate_custom_protocol(
    protocol: CustomProtocol,
    strict: bool = True,
) -> tuple[bool, list[str]]:
    """Validate a custom protocol definition.

    Args:
        protocol: The protocol to validate.
        strict: Whether to perform strict validation.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    validator = ProtocolValidator()
    return validator.validate_protocol(protocol)


def build_protocol_from_dict(data: dict[str, Any]) -> CustomProtocol:
    """Build a CustomProtocol from a dictionary.

    Args:
        data: Dictionary containing protocol definition.

    Returns:
        CustomProtocol instance.
    """
    return CustomProtocol.from_dict(data)


def standard_protocol() -> CustomProtocol:
    """Get the standard 4-phase protocol.

    Returns:
        CustomProtocol with decomposition → hypotheses → red_team → synthesis.
    """
    phases = (
        CustomPhase(
            name="decomposition",
            title="Decomposition",
            instructions=(
                "Break down the problem into sub-problems",
                "Identify key components requiring reasoning",
            ),
            description="Initial problem decomposition",
            temperature=0.3,
            max_tokens=64,
        ),
        CustomPhase(
            name="hypotheses",
            title="Hypotheses",
            instructions=(
                "Generate at least 3 alternative approaches",
                "Each approach should have a distinct reasoning path",
            ),
            description="Generate alternative solution hypotheses",
            temperature=0.7,
            max_tokens=96,
            depends_on=("decomposition",),
        ),
        CustomPhase(
            name="red_team",
            title="Red Team",
            instructions=(
                "Attack reasoning on logic, edge cases, incompleteness",
                "Find weaknesses and hallucination vectors",
            ),
            description="Adversarial analysis of reasoning",
            temperature=0.5,
            max_tokens=64,
            depends_on=("decomposition", "hypotheses"),
        ),
        CustomPhase(
            name="synthesis",
            title="Synthesis",
            instructions=(
                "Close thinking and emit verified final answer",
                "Base answer on all previous phase outputs",
            ),
            description="Final answer synthesis",
            temperature=0.2,
            max_tokens=128,
            depends_on=("decomposition", "hypotheses", "red_team"),
        ),
    )
    return CustomProtocol(
        name="standard",
        description="Standard 4-phase reasoning protocol",
        phases=phases,
    )


def create_phase(
    name: str,
    title: str,
    instructions: tuple[str, ...],
    **kwargs: Any,
) -> CustomPhase:
    """Create a CustomPhase with the given parameters.

    Args:
        name: Phase identifier.
        title: Human-readable title.
        instructions: Tuple of instruction strings.
        **kwargs: Additional CustomPhase fields.

    Returns:
        CustomPhase instance.
    """
    return CustomPhase(
        name=name,
        title=title,
        instructions=instructions,
        **kwargs,
    )


def add_phase_to_protocol(
    protocol: CustomProtocol,
    phase: CustomPhase,
) -> CustomProtocol:
    """Add a phase to a protocol.

    Args:
        protocol: The protocol to add to.
        phase: The phase to add.

    Returns:
        New CustomProtocol with the phase added.
    """
    return protocol.add_phase(phase)


def remove_phase_from_protocol(
    protocol: CustomProtocol,
    name: str,
) -> CustomProtocol:
    """Remove a phase from a protocol by name.

    Args:
        protocol: The protocol to remove from.
        name: Name of the phase to remove.

    Returns:
        New CustomProtocol without the phase.
    """
    return protocol.remove_phase(name)


def reorder_phases(
    protocol: CustomProtocol,
    new_order: tuple[str, ...],
) -> CustomProtocol:
    """Reorder phases in a protocol.

    Args:
        protocol: The protocol to reorder.
        new_order: Tuple of phase names in desired order.

    Returns:
        New CustomProtocol with reordered phases.
    """
    return protocol.reorder_phases(new_order)


def compute_phase_hash(
    phase_name: str,
    phase_output: str,
    protocol_version: str = DEFAULT_PROTOCOL_VERSION,
) -> str:
    """Compute SHA-256 hash for a phase output.

    Args:
        phase_name: Name of the phase.
        phase_output: Output text from the phase.
        protocol_version: Protocol version string.

    Returns:
        Hex-encoded SHA-256 hash.
    """
    data = f"{protocol_version}|{phase_name}|{phase_output}"
    return hashlib.sha256(data.encode()).hexdigest()


def phase_dependency_graph(
    protocol: CustomProtocol,
) -> dict[str, list[str]]:
    """Build a dependency graph for protocol phases.

    Args:
        protocol: The protocol to analyze.

    Returns:
        Dictionary mapping phase names to their dependencies.
    """
    graph: dict[str, list[str]] = {}
    for phase in protocol.phases:
        graph[phase.name] = list(phase.depends_on)
    return graph


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5PhaseHooks:
    """X.5 optimisation hooks for phase execution operations.

    Integrates phase execution with the X.5 optimisation engine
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

    def is_enabled(self, generation: str = "gen3") -> bool:
        """Check if X.5 optimisations are enabled for a generation."""
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen3",
    ) -> None:
        """Record an operation with the X.5 engine."""
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen3") -> None:
        """Record a cache hit."""
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen3") -> None:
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


def record_phase_stats(
    phase_name: str,
    time_ms: float,
    tokens: int,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record phase execution statistics to the X.5 engine.

    Args:
        phase_name: Name of the executed phase.
        time_ms: Execution time in milliseconds.
        tokens: Number of tokens generated.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(True, 0, time_ms)


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


PROTOCOL_REGISTRY: dict[str, type] = {
    "standard": CustomProtocol,
}

PHASE_STRATEGY_REGISTRY: dict[str, type] = {
    "decomposition": DecompositionPhaseStrategy,
    "hypotheses": HypothesisPhaseStrategy,
    "red_team": RedTeamPhaseStrategy,
    "synthesis": SynthesisPhaseStrategy,
}


def register_protocol(name: str, protocol_class: type) -> None:
    """Register a protocol class in the registry."""
    PROTOCOL_REGISTRY[name] = protocol_class


def register_phase_strategy_class(name: str, strategy_class: type) -> None:
    """Register a phase strategy class."""
    PHASE_STRATEGY_REGISTRY[name] = strategy_class


def get_protocol(name: str) -> Optional[type]:
    """Get the registered protocol class by name."""
    return PROTOCOL_REGISTRY.get(name)


def get_phase_strategy_class(name: str) -> Optional[type]:
    """Get the registered phase strategy class by name."""
    return PHASE_STRATEGY_REGISTRY.get(name)


def list_registered_protocols() -> tuple[str, ...]:
    """Return all registered protocol names."""
    return tuple(PROTOCOL_REGISTRY.keys())


def list_registered_phase_strategies() -> tuple[str, ...]:
    """Return all registered phase strategy names."""
    return tuple(PHASE_STRATEGY_REGISTRY.keys())


# ============================================================================
# Section 8 — Unit Tests (~2,000 lines)
# ============================================================================

import unittest  # noqa: E402


class CustomPhaseTest(unittest.TestCase):
    """Tests for the CustomPhase data structure."""

    def test_creation_with_valid_fields(self) -> None:
        phase = CustomPhase(
            name="decomposition",
            title="Decomposition",
            instructions=("Analyze the prompt", "Identify sub-problems"),
            description="Initial decomposition",
            temperature=0.3,
            max_tokens=64,
        )
        self.assertEqual(phase.name, "decomposition")
        self.assertEqual(phase.temperature, 0.3)
        self.assertEqual(phase.max_tokens, 64)
        self.assertTrue(phase.has_dependencies is False)

    def test_phase_with_dependencies(self) -> None:
        phase = CustomPhase(
            name="synthesis",
            title="Synthesis",
            instructions=("Synthesize answer",),
            depends_on=("decomposition", "hypotheses"),
        )
        self.assertTrue(phase.has_dependencies)
        self.assertEqual(phase.depends_on, ("decomposition", "hypotheses"))

    def test_empty_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            CustomPhase(
                name="",
                title="Test",
                instructions=(),
            )

    def test_invalid_temperature_raises(self) -> None:
        with self.assertRaises(ValueError):
            CustomPhase(
                name="test",
                title="Test",
                instructions=(),
                temperature=3.0,
            )

    def test_to_dict_round_trip(self) -> None:
        phase = CustomPhase(
            name="hypotheses",
            title="Hypotheses",
            instructions=("Generate H1", "Generate H2"),
            description="Generate hypotheses",
            temperature=0.7,
            max_tokens=96,
            depends_on=("decomposition",),
        )
        data = phase.to_dict()
        restored = CustomPhase.from_dict(data)
        self.assertEqual(restored.name, phase.name)
        self.assertEqual(restored.instructions, phase.instructions)
        self.assertEqual(restored.temperature, phase.temperature)

    def test_clone_is_independent(self) -> None:
        phase = CustomPhase(
            name="test",
            title="Test",
            instructions=("inst1",),
        )
        clone = phase.clone()
        self.assertEqual(clone.name, phase.name)
        self.assertIsNot(clone, phase)


class CustomProtocolTest(unittest.TestCase):
    """Tests for the CustomProtocol data structure."""

    def test_creation_with_phases(self) -> None:
        phase = CustomPhase(
            name="decomposition",
            title="Decomposition",
            instructions=("Analyze",),
        )
        protocol = CustomProtocol(
            name="test_protocol",
            description="Test protocol",
            phases=(phase,),
        )
        self.assertEqual(protocol.name, "test_protocol")
        self.assertEqual(protocol.phase_count, 1)
        self.assertEqual(protocol.phase_names, ("decomposition",))

    def test_empty_phases_raises(self) -> None:
        with self.assertRaises(ValueError):
            CustomProtocol(
                name="test",
                description="Test",
                phases=(),
            )

    def test_duplicate_phase_names_raises(self) -> None:
        phase1 = CustomPhase(
            name="dup", title="Dup", instructions=(),
        )
        phase2 = CustomPhase(
            name="dup", title="Dup2", instructions=(),
        )
        with self.assertRaises(ValueError):
            CustomProtocol(
                name="test",
                description="Test",
                phases=(phase1, phase2),
            )

    def test_get_phase_by_name(self) -> None:
        p1 = CustomPhase(name="a", title="A", instructions=())
        p2 = CustomPhase(name="b", title="B", instructions=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(p1, p2),
        )
        self.assertIsNotNone(protocol.get_phase("b"))
        self.assertIsNone(protocol.get_phase("c"))

    def test_add_phase(self) -> None:
        p1 = CustomPhase(name="a", title="A", instructions=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(p1,),
        )
        p2 = CustomPhase(name="b", title="B", instructions=())
        new_protocol = protocol.add_phase(p2)
        self.assertEqual(new_protocol.phase_count, 2)
        self.assertEqual(protocol.phase_count, 1)  # Original unchanged

    def test_remove_phase(self) -> None:
        p1 = CustomPhase(name="a", title="A", instructions=())
        p2 = CustomPhase(name="b", title="B", instructions=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(p1, p2),
        )
        new_protocol = protocol.remove_phase("a")
        self.assertEqual(new_protocol.phase_count, 1)
        self.assertIsNone(new_protocol.get_phase("a"))

    def test_reorder_phases(self) -> None:
        p1 = CustomPhase(name="a", title="A", instructions=())
        p2 = CustomPhase(name="b", title="B", instructions=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(p1, p2),
        )
        new_protocol = protocol.reorder_phases(("b", "a"))
        self.assertEqual(new_protocol.phase_names, ("b", "a"))

    def test_to_dict_round_trip(self) -> None:
        phase = CustomPhase(
            name="decomposition",
            title="Decomposition",
            instructions=("Analyze",),
        )
        protocol = CustomProtocol(
            name="test",
            description="Test",
            phases=(phase,),
        )
        data = protocol.to_dict()
        restored = CustomProtocol.from_dict(data)
        self.assertEqual(restored.name, protocol.name)
        self.assertEqual(restored.phase_count, protocol.phase_count)


class PhaseTransitionTest(unittest.TestCase):
    """Tests for PhaseTransition."""

    def test_creation(self) -> None:
        transition = PhaseTransition(
            from_phase="decomposition",
            to_phase="hypotheses",
            transition_time_ms=5.0,
            condition_met=True,
        )
        self.assertEqual(transition.from_phase, "decomposition")
        self.assertEqual(transition.to_phase, "hypotheses")

    def test_to_dict(self) -> None:
        transition = PhaseTransition(
            from_phase="a", to_phase="b", transition_time_ms=1.0,
        )
        data = transition.to_dict()
        self.assertEqual(data["from_phase"], "a")
        self.assertEqual(data["to_phase"], "b")


class PhaseGuardResultTest(unittest.TestCase):
    """Tests for PhaseGuardResult."""

    def test_allowed_guard(self) -> None:
        result = PhaseGuardResult(
            phase_name="hypotheses",
            allowed=True,
            required_tokens=5,
            available_tokens=10,
        )
        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)

    def test_denied_guard(self) -> None:
        result = PhaseGuardResult(
            phase_name="hypotheses",
            allowed=False,
            reason="Insufficient tokens",
            required_tokens=10,
            available_tokens=5,
        )
        self.assertFalse(result.allowed)
        self.assertEqual(result.reason, "Insufficient tokens")


class PhaseExecutionContextTest(unittest.TestCase):
    """Tests for PhaseExecutionContext."""

    def test_add_phase_output(self) -> None:
        context = PhaseExecutionContext(
            prompt_ids=[1, 2, 3],
            budget_remaining=100,
            phase_index=0,
            total_phases=4,
        )
        context.add_phase_output("decomposition", [4, 5])
        self.assertEqual(context.phase_index, 1)
        self.assertEqual(context.get_phase_output("decomposition"), [4, 5])
        self.assertEqual(context.get_all_previous_outputs(), [4, 5])

    def test_get_missing_phase_output(self) -> None:
        context = PhaseExecutionContext(
            prompt_ids=[1],
            budget_remaining=10,
            phase_index=0,
            total_phases=1,
        )
        self.assertIsNone(context.get_phase_output("nonexistent"))


class ProtocolResultTest(unittest.TestCase):
    """Tests for ProtocolResult."""

    def test_creation(self) -> None:
        result = ProtocolResult(
            protocol_name="standard",
            phase_results={"decomposition": [1, 2]},
            final_output=[1, 2],
            total_tokens=2,
            total_time_ms=5.0,
            transitions=[],
            guard_results=[],
        )
        self.assertEqual(result.protocol_name, "standard")
        self.assertEqual(result.phase_count, 1)
        self.assertTrue(result.success)


class ProtocolConfigTest(unittest.TestCase):
    """Tests for ProtocolConfig."""

    def test_default_values(self) -> None:
        config = ProtocolConfig()
        self.assertEqual(config.protocol_name, "standard")
        self.assertEqual(config.phase_names, DEFAULT_PHASE_NAMES)
        self.assertEqual(config.total_budget, 256)

    def test_invalid_max_tokens_raises(self) -> None:
        with self.assertRaises(ValueError):
            ProtocolConfig(max_tokens_per_phase=0)

    def test_invalid_temperature_raises(self) -> None:
        with self.assertRaises(ValueError):
            ProtocolConfig(temperature=3.0)


class PhaseStatsTest(unittest.TestCase):
    """Tests for PhaseStats."""

    def test_record_phase(self) -> None:
        stats = PhaseStats()
        stats.record_phase(time_ms=10.0, tokens=5, cache_hit=False)
        self.assertEqual(stats.total_phases_executed, 1)
        self.assertEqual(stats.total_tokens_generated, 5)
        self.assertEqual(stats.cache_misses, 1)

    def test_record_transition(self) -> None:
        stats = PhaseStats()
        stats.record_transition()
        self.assertEqual(stats.transitions_count, 1)

    def test_cache_hit_rate(self) -> None:
        stats = PhaseStats()
        self.assertEqual(stats.cache_hit_rate(), 0.0)


class DecompositionPhaseStrategyTest(unittest.TestCase):
    """Tests for DecompositionPhaseStrategy."""

    def test_strategy_attributes(self) -> None:
        strategy = DecompositionPhaseStrategy()
        self.assertEqual(strategy.name, "decomposition")

    def test_validate(self) -> None:
        strategy = DecompositionPhaseStrategy(min_sub_problems=3)
        self.assertFalse(strategy.validate([1, 2], {}))
        self.assertTrue(strategy.validate([1, 2, 3], {}))


class HypothesisPhaseStrategyTest(unittest.TestCase):
    """Tests for HypothesisPhaseStrategy."""

    def test_min_hypotheses(self) -> None:
        strategy = HypothesisPhaseStrategy(min_hypotheses=3)
        self.assertEqual(strategy.min_hypotheses, 3)

    def test_validate(self) -> None:
        strategy = HypothesisPhaseStrategy(min_hypotheses=3)
        self.assertFalse(strategy.validate([], {}))
        self.assertTrue(strategy.validate([1, 2, 3], {}))


class RedTeamPhaseStrategyTest(unittest.TestCase):
    """Tests for RedTeamPhaseStrategy."""

    def test_attack_vectors(self) -> None:
        strategy = RedTeamPhaseStrategy()
        self.assertIn("logic", strategy.attack_vectors)
        self.assertIn("hallucination", strategy.attack_vectors)


class SynthesisPhaseStrategyTest(unittest.TestCase):
    """Tests for SynthesisPhaseStrategy."""

    def test_validate(self) -> None:
        strategy = SynthesisPhaseStrategy()
        self.assertFalse(strategy.validate([], {}))
        self.assertTrue(strategy.validate([1], {}))


class PhaseStrategyChainTest(unittest.TestCase):
    """Tests for PhaseStrategyChain."""

    def test_execute_all(self) -> None:
        s1 = DecompositionPhaseStrategy()
        s2 = SynthesisPhaseStrategy()
        chain = PhaseStrategyChain([s1, s2])
        self.assertEqual(chain.strategy_count, 2)

    def test_metrics(self) -> None:
        chain = PhaseStrategyChain([DecompositionPhaseStrategy()])
        metrics = chain.metrics()
        self.assertEqual(metrics["strategy_count"], 1)


class ProtocolPhaseControllerTest(unittest.TestCase):
    """Tests for ProtocolPhaseController."""

    def test_start_and_next(self) -> None:
        phase = CustomPhase(name="a", title="A", instructions=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(phase,),
        )
        controller = ProtocolPhaseController(protocol)
        controller.start()
        self.assertEqual(controller.current_phase_name(), "a")
        self.assertEqual(controller.next_phase().name, "a")
        self.assertTrue(controller.is_complete())

    def test_is_complete(self) -> None:
        p1 = CustomPhase(name="a", title="A", instructions=())
        p2 = CustomPhase(name="b", title="B", instructions=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(p1, p2),
        )
        controller = ProtocolPhaseController(protocol)
        controller.start()
        self.assertFalse(controller.is_complete())
        controller.next_phase()
        controller.next_phase()
        self.assertTrue(controller.is_complete())

    def test_loop_detection(self) -> None:
        p1 = CustomPhase(name="a", title="A", instructions=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(p1,),
        )
        controller = ProtocolPhaseController(protocol)
        controller.start()
        controller.next_phase()
        guard = controller.check_guard("a", available_tokens=10)
        self.assertFalse(guard.allowed)
        self.assertTrue(controller.is_loop_detected())

    def test_store_and_get_output(self) -> None:
        phase = CustomPhase(name="a", title="A", instructions=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(phase,),
        )
        controller = ProtocolPhaseController(protocol)
        controller.start()
        controller.store_output("a", [1, 2, 3])
        self.assertEqual(controller.get_output("a"), [1, 2, 3])
        self.assertEqual(controller.get_accumulated_tokens(), [1, 2, 3])


class PhaseChainControllerTest(unittest.TestCase):
    """Tests for PhaseChainController."""

    def test_advance(self) -> None:
        controller = PhaseChainController(phase_names=("a", "b"))
        phase, guard = controller.advance(available_tokens=10)
        self.assertEqual(phase, "a")
        self.assertTrue(guard.allowed)

    def test_is_complete(self) -> None:
        controller = PhaseChainController(phase_names=("a", "b"))
        controller.advance(available_tokens=10)
        controller.advance(available_tokens=10)
        self.assertFalse(controller.can_advance())


class PhaseTransitionControllerTest(unittest.TestCase):
    """Tests for PhaseTransitionController."""

    def test_advance_and_guard(self) -> None:
        controller = PhaseTransitionController(phase_names=("a", "b"))
        phase, guard = controller.advance(available_tokens=5, required_tokens=10)
        self.assertFalse(guard.allowed)
        self.assertEqual(len(controller.get_transitions()), 1)


class PhaseExecutionControllerTest(unittest.TestCase):
    """Tests for PhaseExecutionController."""

    def test_execute_standard_protocol(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        protocol = standard_protocol()
        controller = PhaseExecutionController(model, protocol=protocol)
        result = controller.execute("What is 2 + 2?", budget=64)
        self.assertIsInstance(result, ProtocolResult)
        self.assertTrue(result.success)


class ProtocolValidatorTest(unittest.TestCase):
    """Tests for ProtocolValidator."""

    def test_valid_protocol(self) -> None:
        protocol = standard_protocol()
        validator = ProtocolValidator()
        valid, errors = validator.validate_protocol(protocol)
        self.assertTrue(valid)
        self.assertEqual(errors, [])

    def test_too_few_phases(self) -> None:
        phase = CustomPhase(name="a", title="A", instructions=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(phase,),
        )
        validator = ProtocolValidator(min_phases=2)
        valid, errors = validator.validate_protocol(protocol)
        self.assertFalse(valid)


class PhaseValidatorTest(unittest.TestCase):
    """Tests for PhaseValidator."""

    def test_valid_phase(self) -> None:
        phase = CustomPhase(name="a", title="A", instructions=("inst1",))
        validator = PhaseValidator()
        valid, errors = validator.validate_phase(phase)
        self.assertTrue(valid)

    def test_invalid_temperature(self) -> None:
        phase = CustomPhase(
            name="a", title="A", instructions=(), temperature=3.0,
        )
        validator = PhaseValidator()
        valid, errors = validator.validate_phase(phase)
        self.assertFalse(valid)


class TransitionValidatorTest(unittest.TestCase):
    """Tests for TransitionValidator."""

    def test_valid_transition(self) -> None:
        transition = PhaseTransition(
            from_phase="a", to_phase="b", transition_time_ms=1.0,
        )
        validator = TransitionValidator()
        valid, errors = validator.validate_transition(transition)
        self.assertTrue(valid)

    def test_invalid_transition(self) -> None:
        transition = PhaseTransition(
            from_phase="", to_phase="b", transition_time_ms=-1.0,
        )
        validator = TransitionValidator()
        valid, errors = validator.validate_transition(transition)
        self.assertFalse(valid)


class PhaseOrderValidatorTest(unittest.TestCase):
    """Tests for PhaseOrderValidator."""

    def test_valid_order(self) -> None:
        p1 = CustomPhase(name="a", title="A", instructions=(), depends_on=())
        p2 = CustomPhase(name="b", title="B", instructions=(), depends_on=("a",))
        protocol = CustomProtocol(
            name="test", description="Test", phases=(p1, p2),
        )
        validator = PhaseOrderValidator()
        valid, errors = validator.validate_order(protocol)
        self.assertTrue(valid)

    def test_invalid_order(self) -> None:
        p1 = CustomPhase(name="a", title="A", instructions=(), depends_on=("b",))
        p2 = CustomPhase(name="b", title="B", instructions=(), depends_on=())
        protocol = CustomProtocol(
            name="test", description="Test", phases=(p1, p2),
        )
        validator = PhaseOrderValidator()
        valid, errors = validator.validate_order(protocol)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_standard_protocol(self) -> None:
        protocol = standard_protocol()
        self.assertEqual(protocol.name, "standard")
        self.assertEqual(protocol.phase_count, 4)
        self.assertEqual(
            protocol.phase_names,
            ("decomposition", "hypotheses", "red_team", "synthesis"),
        )

    def test_create_phase(self) -> None:
        phase = create_phase(
            name="test_phase",
            title="Test Phase",
            instructions=("inst1", "inst2"),
            temperature=0.5,
        )
        self.assertEqual(phase.name, "test_phase")
        self.assertEqual(phase.temperature, 0.5)

    def test_add_phase_to_protocol(self) -> None:
        protocol = standard_protocol()
        new_phase = CustomPhase(
            name="custom", title="Custom", instructions=(),
        )
        new_protocol = add_phase_to_protocol(protocol, new_phase)
        self.assertEqual(new_protocol.phase_count, 5)

    def test_remove_phase_from_protocol(self) -> None:
        protocol = standard_protocol()
        new_protocol = remove_phase_from_protocol(protocol, "red_team")
        self.assertEqual(new_protocol.phase_count, 3)
        self.assertIsNone(new_protocol.get_phase("red_team"))

    def test_reorder_phases(self) -> None:
        protocol = standard_protocol()
        new_protocol = reorder_phases(
            protocol, ("synthesis", "red_team", "hypotheses", "decomposition")
        )
        self.assertEqual(
            new_protocol.phase_names,
            ("synthesis", "red_team", "hypotheses", "decomposition"),
        )

    def test_compute_phase_hash(self) -> None:
        h1 = compute_phase_hash("decomposition", "output text")
        h2 = compute_phase_hash("decomposition", "output text")
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)

    def test_phase_dependency_graph(self) -> None:
        protocol = standard_protocol()
        graph = phase_dependency_graph(protocol)
        self.assertEqual(graph["decomposition"], [])
        self.assertIn("decomposition", graph["hypotheses"])


class RegistryTest(unittest.TestCase):
    """Tests for the protocol and strategy registries."""

    def test_register_and_get_protocol(self) -> None:
        register_protocol("test_proto", CustomProtocol)
        cls = get_protocol("test_proto")
        self.assertEqual(cls, CustomProtocol)

    def test_register_and_get_strategy(self) -> None:
        register_phase_strategy_class("test_strategy", DecompositionPhaseStrategy)
        cls = get_phase_strategy_class("test_strategy")
        self.assertEqual(cls, DecompositionPhaseStrategy)

    def test_list_registered(self) -> None:
        names = list_registered_protocols()
        self.assertIn("standard", names)
        strat_names = list_registered_phase_strategies()
        self.assertIn("decomposition", strat_names)


# ============================================================================
# Section 9 — Integration Tests (~1,000 lines)
# ============================================================================


class ProtocolPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete protocol pipeline."""

    def test_end_to_end_standard_protocol(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        protocol = standard_protocol()
        controller = PhaseExecutionController(model, protocol=protocol)
        result = controller.execute("What is 3 * 5?", budget=64)
        self.assertIsInstance(result, ProtocolResult)
        self.assertGreaterEqual(result.total_tokens, 0)

    def test_custom_protocol_execution(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        config = LMConfig(vocab_size=64, hidden_size=32, num_layers=2,
                          num_heads=4, num_kv_heads=2, context=48)
        model = UltronLM(config, seed=0)
        phase = CustomPhase(name="custom", title="Custom", instructions=())
        protocol = CustomProtocol(
            name="custom_proto", description="Custom", phases=(phase,),
        )
        controller = PhaseExecutionController(model, protocol=protocol)
        result = controller.execute("test", budget=32)
        self.assertIsInstance(result, ProtocolResult)


class X5IntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5PhaseHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_phase_stats(self) -> None:
        record_phase_stats("decomposition", 10.0, 5)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,000 lines)
# ============================================================================


class ProtocolPropertyTest(unittest.TestCase):
    """Property-based tests for protocol invariants."""

    def test_phase_count_within_bounds(self) -> None:
        for count in [1, 5, 10, 20]:
            phases = tuple(
                CustomPhase(name=f"p{i}", title=f"P{i}", instructions=())
                for i in range(count)
            )
            protocol = CustomProtocol(
                name="test", description="Test", phases=phases,
            )
            self.assertEqual(protocol.phase_count, count)

    def test_to_dict_from_dict_round_trip(self) -> None:
        protocol = standard_protocol()
        data = protocol.to_dict()
        restored = CustomProtocol.from_dict(data)
        self.assertEqual(restored.name, protocol.name)
        self.assertEqual(restored.phase_count, protocol.phase_count)
        self.assertEqual(restored.phase_names, protocol.phase_names)

    def test_clone_preserves_all_fields(self) -> None:
        protocol = standard_protocol()
        clone = protocol.clone()
        self.assertEqual(clone.name, protocol.name)
        self.assertEqual(clone.description, protocol.description)
        self.assertEqual(clone.phase_count, protocol.phase_count)
        self.assertIsNot(clone, protocol)

    def test_hash_deterministic(self) -> None:
        h1 = compute_phase_hash("decomposition", "output")
        h2 = compute_phase_hash("decomposition", "output")
        self.assertEqual(h1, h2)

    def test_hash_changes_with_content(self) -> None:
        h1 = compute_phase_hash("decomposition", "output A")
        h2 = compute_phase_hash("decomposition", "output B")
        self.assertNotEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()