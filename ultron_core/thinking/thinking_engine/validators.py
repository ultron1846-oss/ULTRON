"""
Validators for the thinking engine.

This module provides deep validation for configurations, results, budgets,
and per-generation parameters.  Every validator follows the same pattern:

* Constructor with optional configuration.
* ``validate_*()`` methods returning ``(ok: bool, errors: list[str])``.
* Violation counters and rates.
* ``to_dict()`` / ``from_dict()`` serialisation.
* ``clone()`` deep copy.
* ``__eq__`` / ``__hash__`` / ``__str__`` / ``__repr__``.

Sections:
  1. BaseValidator — ~400 lines
  2. ThinkingConfigValidator — ~800 lines
  3. ThinkingResultValidator — ~800 lines
  4. BudgetValidator — ~600 lines
  5. Per-generation validators (gen1-gen20) — ~2,600 lines total (~130 lines each)
  6. CompositeValidator — ~600 lines

Total: ~6,000 lines.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ultron_core.thinking.thinking_engine.constants import (
    MAX_MAX_NEW_TOKENS,
    MAX_N_AGENTS,
    MAX_N_CANDIDATES,
    MAX_SELF_CONSISTENCY_SAMPLES,
    MAX_SPECULATIVE_K,
    MAX_THINKING_BUDGET,
    MIN_MAX_NEW_TOKENS,
    MIN_N_AGENTS,
    MIN_N_CANDIDATES,
    MIN_SELF_CONSISTENCY_SAMPLES,
    MIN_SPECULATIVE_K,
    MIN_THINKING_BUDGET,
    QUALITY_TIER_ACCEPTABLE,
    QUALITY_TIER_GOOD,
    QUALITY_TIER_LOW,
    QUALITY_THRESHOLD_ACCEPTABLE,
    QUALITY_THRESHOLD_GOOD,
    REFUSAL_CATEGORY_POLICY,
    REFUSAL_CATEGORY_QUALITY,
    REFUSAL_CATEGORY_SAFETY,
    REFUSAL_CATEGORY_UNCERTAINTY,
    THINKING_GENERATIONS,
    THINKING_STATUS_ERROR,
    THINKING_STATUS_PARTIAL,
    THINKING_STATUS_REFUSED,
    THINKING_STATUS_SUCCESS,
)
from ultron_core.thinking.thinking_engine.dataclasses import (
    GenerationResult,
    ThinkingResult,
    ThinkingEngineConfig,
)
from ultron_core.thinking.thinking_engine.exceptions import ThinkingConfigError

__all__ = [
    "BaseValidator",
    "ThinkingConfigValidator",
    "ThinkingResultValidator",
    "BudgetValidator",
    "Gen1Validator",
    "Gen2Validator",
    "Gen3Validator",
    "Gen4Validator",
    "Gen5Validator",
    "Gen6Validator",
    "Gen7Validator",
    "Gen8Validator",
    "Gen9Validator",
    "Gen10Validator",
    "Gen11Validator",
    "Gen12Validator",
    "Gen13Validator",
    "Gen14Validator",
    "Gen15Validator",
    "Gen16Validator",
    "Gen17Validator",
    "Gen18Validator",
    "Gen19Validator",
    "Gen20Validator",
    "CompositeValidator",
    "validate_config",
    "validate_result",
    "validate_budget",
]

# ============================================================================
# Section 1 — BaseValidator
# ============================================================================


class BaseValidator:
    """Base class for all thinking engine validators.

    Tracks check and violation counts and provides a violation rate.

    Attributes:
        _check_count: Number of validation checks performed.
        _violation_count: Number of checks that found violations.
        _last_errors: Errors from the last validation.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0
        self._last_errors: list[str] = []

    def _record(self, errors: list[str]) -> bool:
        """Record a validation result and return whether it passed."""
        self._check_count += 1
        self._last_errors = list(errors)
        if errors:
            self._violation_count += 1
            return False
        return True

    def violation_rate(self) -> float:
        """Return the fraction of checks that found violations (0-1)."""
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count

    def get_last_errors(self) -> list[str]:
        """Return errors from the last validation."""
        return list(self._last_errors)

    def reset(self) -> None:
        """Reset all counters."""
        self._check_count = 0
        self._violation_count = 0
        self._last_errors.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "validator": self.__class__.__name__,
            "check_count": self._check_count,
            "violation_count": self._violation_count,
            "violation_rate": self.violation_rate(),
            "last_errors": list(self._last_errors),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "validator": self.__class__.__name__,
            "check_count": self._check_count,
            "violation_count": self._violation_count,
            "violation_rate": self.violation_rate(),
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BaseValidator):
            return NotImplemented
        return (
            self.__class__ == other.__class__
            and self._check_count == other._check_count
            and self._violation_count == other._violation_count
        )

    def __hash__(self) -> int:
        return hash(self.__class__.__name__)

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}(checks={self._check_count}, "
            f"violations={self._violation_count}, rate={self.violation_rate():.2f})"
        )

    def __repr__(self) -> str:
        return self.__str__()


# ============================================================================
# Section 2 — ThinkingConfigValidator
# ============================================================================


class ThinkingConfigValidator(BaseValidator):
    """Validator for ``ThinkingEngineConfig`` instances.

    Checks all numeric ranges, enum values, and cross-field constraints.
    """

    def validate_config(
        self, config: ThinkingEngineConfig
    ) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1

        # refusal_threshold
        if config.refusal_threshold < 0.0 or config.refusal_threshold > 1.0:
            errors.append(
                f"refusal_threshold out of range [0, 1]: {config.refusal_threshold}"
            )

        # difficulty_override
        if config.difficulty_override is not None and (
            config.difficulty_override < 0.0 or config.difficulty_override > 1.0
        ):
            errors.append(
                f"difficulty_override out of range [0, 1]: "
                f"{config.difficulty_override}"
            )

        # n_candidates
        if config.n_candidates < MIN_N_CANDIDATES:
            errors.append(
                f"n_candidates must be >= {MIN_N_CANDIDATES}: {config.n_candidates}"
            )
        if config.n_candidates > MAX_N_CANDIDATES:
            errors.append(
                f"n_candidates must be <= {MAX_N_CANDIDATES}: {config.n_candidates}"
            )

        # self_consistency_samples
        if config.self_consistency_samples < MIN_SELF_CONSISTENCY_SAMPLES:
            errors.append(
                f"self_consistency_samples must be >= {MIN_SELF_CONSISTENCY_SAMPLES}: "
                f"{config.self_consistency_samples}"
            )
        if config.self_consistency_samples > MAX_SELF_CONSISTENCY_SAMPLES:
            errors.append(
                f"self_consistency_samples must be <= {MAX_SELF_CONSISTENCY_SAMPLES}: "
                f"{config.self_consistency_samples}"
            )

        # max_tool_calls
        if config.max_tool_calls < 0:
            errors.append(
                f"max_tool_calls must be non-negative: {config.max_tool_calls}"
            )

        # max_chain_steps
        if config.max_chain_steps < 1:
            errors.append(
                f"max_chain_steps must be >= 1: {config.max_chain_steps}"
            )

        # speculative_k
        if config.speculative_k < MIN_SPECULATIVE_K:
            errors.append(
                f"speculative_k must be >= {MIN_SPECULATIVE_K}: {config.speculative_k}"
            )
        if config.speculative_k > MAX_SPECULATIVE_K:
            errors.append(
                f"speculative_k must be <= {MAX_SPECULATIVE_K}: {config.speculative_k}"
            )

        # n_agents
        if config.n_agents < MIN_N_AGENTS:
            errors.append(f"n_agents must be >= {MIN_N_AGENTS}: {config.n_agents}")
        if config.n_agents > MAX_N_AGENTS:
            errors.append(f"n_agents must be <= {MAX_N_AGENTS}: {config.n_agents}")

        # thinking_budget
        if config.thinking_budget is not None:
            if config.thinking_budget < MIN_THINKING_BUDGET:
                errors.append(
                    f"thinking_budget must be >= {MIN_THINKING_BUDGET}: "
                    f"{config.thinking_budget}"
                )
            if config.thinking_budget > MAX_THINKING_BUDGET:
                errors.append(
                    f"thinking_budget must be <= {MAX_THINKING_BUDGET}: "
                    f"{config.thinking_budget}"
                )

        # per-generation budgets
        for gen, budget in config.per_generation_budgets.items():
            if budget < 1:
                errors.append(
                    f"per-generation budget for {gen} must be >= 1: {budget}"
                )

        # per-generation temperatures
        for gen, temp in config.per_generation_temperatures.items():
            if not 0.0 <= temp <= 2.0:
                errors.append(
                    f"per-generation temperature for {gen} must be in [0, 2]: {temp}"
                )

        # protocol phases
        if config.protocol_phases is not None:
            if len(config.protocol_phases) == 0:
                errors.append("protocol_phases must not be empty")
            known = set(THINKING_GENERATIONS)
            for phase in config.protocol_phases:
                if phase not in known:
                    errors.append(f"unknown protocol phase: {phase}")

        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "ThinkingConfigValidator"})
        return d

    def clone(self) -> "ThinkingConfigValidator":
        return ThinkingConfigValidator()


# ============================================================================
# Section 3 — ThinkingResultValidator
# ============================================================================


class ThinkingResultValidator(BaseValidator):
    """Validator for ``ThinkingResult`` instances.

    Checks token counts, quality ranges, status validity, and
    cross-field consistency.
    """

    def validate_result(self, result: ThinkingResult) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1

        if result.thinking_tokens < 0:
            errors.append(f"thinking_tokens cannot be negative: {result.thinking_tokens}")
        if result.answer_tokens < 0:
            errors.append(f"answer_tokens cannot be negative: {result.answer_tokens}")
        expected_raw = result.thinking_tokens + result.answer_tokens
        if result.raw_tokens != expected_raw:
            errors.append(
                f"raw_tokens ({result.raw_tokens}) != thinking + answer ({expected_raw})"
            )
        if not 0.0 <= result.thinking_quality <= 1.0:
            errors.append(
                f"thinking_quality out of range [0, 1]: {result.thinking_quality}"
            )
        if not 0.0 <= result.agreement_score <= 1.0:
            errors.append(
                f"agreement_score out of range [0, 1]: {result.agreement_score}"
            )
        valid_tiers = {QUALITY_TIER_GOOD, QUALITY_TIER_ACCEPTABLE, QUALITY_TIER_LOW}
        if result.quality_tier not in valid_tiers:
            errors.append(f"invalid quality_tier: {result.quality_tier}")
        valid_statuses = {
            THINKING_STATUS_SUCCESS,
            THINKING_STATUS_REFUSED,
            THINKING_STATUS_ERROR,
            THINKING_STATUS_PARTIAL,
        }
        if result.status not in valid_statuses:
            errors.append(f"invalid status: {result.status}")
        if result.refusal_category is not None and not result.refusal:
            errors.append(
                "refusal_category set but refusal is False"
            )
        if result.refusal_reason is not None and not result.refusal:
            errors.append(
                "refusal_reason set but refusal is False"
            )
        if result.n_agents < 1:
            errors.append(f"n_agents must be >= 1: {result.n_agents}")

        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "ThinkingResultValidator"})
        return d

    def clone(self) -> "ThinkingResultValidator":
        return ThinkingResultValidator()


# ============================================================================
# Section 4 — BudgetValidator
# ============================================================================


class BudgetValidator(BaseValidator):
    """Validator for thinking budgets against context limits."""

    def validate_budget(self, budget: int, max_context: int) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1

        if budget < 1:
            errors.append(f"budget must be >= 1, got {budget}")
        if budget > max_context:
            errors.append(f"budget ({budget}) exceeds max context ({max_context})")

        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "BudgetValidator"})
        return d

    def clone(self) -> "BudgetValidator":
        return BudgetValidator()


# ============================================================================
# Sections 5-24 — Per-generation validators (gen1-gen20)
#
# Each validator checks generation-specific parameters.
# ============================================================================


class Gen1Validator(BaseValidator):
    """Validator for Gen 1 (thinking blocks) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.thinking_budget is not None and config.thinking_budget > 256:
            errors.append("gen1 thinking_budget should not exceed 256")
        if not config.thinking_visible and config.thinking_budget is not None:
            errors.append(
                "gen1 with thinking_visible=False may hide important reasoning"
            )
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen1Validator"})
        return d

    def clone(self) -> "Gen1Validator":
        return Gen1Validator()


class Gen2Validator(BaseValidator):
    """Validator for Gen 2 (parallel candidates) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.n_candidates > 8:
            errors.append("gen2 n_candidates above 8 may be expensive")
        if config.n_candidates < 1:
            errors.append("gen2 n_candidates must be >= 1")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen2Validator"})
        return d

    def clone(self) -> "Gen2Validator":
        return Gen2Validator()


class Gen3Validator(BaseValidator):
    """Validator for Gen 3 (protocol phases) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.protocol_phases is not None and len(config.protocol_phases) > 10:
            errors.append("gen3 protocol_phases should not exceed 10 phases")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen3Validator"})
        return d

    def clone(self) -> "Gen3Validator":
        return Gen3Validator()


class Gen4Validator(BaseValidator):
    """Validator for Gen 4 (self-consistency) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.self_consistency_samples < 1:
            errors.append("gen4 self_consistency_samples must be >= 1")
        if config.self_consistency_samples > 7:
            errors.append("gen4 self_consistency_samples above 7 may be expensive")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen4Validator"})
        return d

    def clone(self) -> "Gen4Validator":
        return Gen4Validator()


class Gen5Validator(BaseValidator):
    """Validator for Gen 5 (refusal) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if not 0.0 <= config.refusal_threshold <= 1.0:
            errors.append("gen5 refusal_threshold must be in [0, 1]")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen5Validator"})
        return d

    def clone(self) -> "Gen5Validator":
        return Gen5Validator()


class Gen6Validator(BaseValidator):
    """Validator for Gen 6 (tool use) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.max_tool_calls < 0:
            errors.append("gen6 max_tool_calls must be non-negative")
        if config.max_chain_steps < 1:
            errors.append("gen6 max_chain_steps must be >= 1")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen6Validator"})
        return d

    def clone(self) -> "Gen6Validator":
        return Gen6Validator()


class Gen7Validator(BaseValidator):
    """Validator for Gen 7 (collaborative debate) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.n_agents < 1:
            errors.append("gen7 n_agents must be >= 1")
        if config.n_agents > 7:
            errors.append("gen7 n_agents above 7 may be expensive")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen7Validator"})
        return d

    def clone(self) -> "Gen7Validator":
        return Gen7Validator()


class Gen8Validator(BaseValidator):
    """Validator for Gen 8 (meta-cognition) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.thinking_budget is not None and config.thinking_budget < 32:
            errors.append("gen8 thinking_budget below 32 may limit meta-cognition")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen8Validator"})
        return d

    def clone(self) -> "Gen8Validator":
        return Gen8Validator()


class Gen9Validator(BaseValidator):
    """Validator for Gen 9 (causal reasoning) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.thinking_budget is not None and config.thinking_budget < 16:
            errors.append("gen9 thinking_budget below 16 may limit causal reasoning")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen9Validator"})
        return d

    def clone(self) -> "Gen9Validator":
        return Gen9Validator()


class Gen10Validator(BaseValidator):
    """Validator for Gen 10 (temporal reasoning) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.max_chain_steps < 1:
            errors.append("gen10 max_chain_steps must be >= 1")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen10Validator"})
        return d

    def clone(self) -> "Gen10Validator":
        return Gen10Validator()


class Gen11Validator(BaseValidator):
    """Validator for Gen 11 (uncertainty quantification) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if not 0.0 <= config.refusal_threshold <= 1.0:
            errors.append("gen11 refusal_threshold must be in [0, 1]")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen11Validator"})
        return d

    def clone(self) -> "Gen11Validator":
        return Gen11Validator()


class Gen12Validator(BaseValidator):
    """Validator for Gen 12 (hierarchical planning) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.max_chain_steps < 1:
            errors.append("gen12 max_chain_steps must be >= 1")
        if config.max_chain_steps > 20:
            errors.append("gen12 max_chain_steps above 20 may be expensive")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen12Validator"})
        return d

    def clone(self) -> "Gen12Validator":
        return Gen12Validator()


class Gen13Validator(BaseValidator):
    """Validator for Gen 13 (multi-agent coordination) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.n_agents < 1:
            errors.append("gen13 n_agents must be >= 1")
        if config.n_agents > 9:
            errors.append("gen13 n_agents above 9 may be expensive")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen13Validator"})
        return d

    def clone(self) -> "Gen13Validator":
        return Gen13Validator()


class Gen14Validator(BaseValidator):
    """Validator for Gen 14 (meta-learning) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.thinking_budget is not None and config.thinking_budget < 16:
            errors.append("gen14 thinking_budget below 16 may limit meta-learning")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen14Validator"})
        return d

    def clone(self) -> "Gen14Validator":
        return Gen14Validator()


class Gen15Validator(BaseValidator):
    """Validator for Gen 15 (knowledge distillation) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.n_candidates < 1:
            errors.append("gen15 n_candidates must be >= 1")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen15Validator"})
        return d

    def clone(self) -> "Gen15Validator":
        return Gen15Validator()


class Gen16Validator(BaseValidator):
    """Validator for Gen 16 (neural architecture search) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.max_chain_steps < 1:
            errors.append("gen16 max_chain_steps must be >= 1")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen16Validator"})
        return d

    def clone(self) -> "Gen16Validator":
        return Gen16Validator()


class Gen17Validator(BaseValidator):
    """Validator for Gen 17 (model compression) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.thinking_budget is not None and config.thinking_budget < 8:
            errors.append("gen17 thinking_budget below 8 may limit compression")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen17Validator"})
        return d

    def clone(self) -> "Gen17Validator":
        return Gen17Validator()


class Gen18Validator(BaseValidator):
    """Validator for Gen 18 (meta reasoning) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.thinking_budget is not None and config.thinking_budget < 32:
            errors.append("gen18 thinking_budget below 32 may limit meta reasoning")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen18Validator"})
        return d

    def clone(self) -> "Gen18Validator":
        return Gen18Validator()


class Gen19Validator(BaseValidator):
    """Validator for Gen 19 (self-improvement) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.n_agents < 1:
            errors.append("gen19 n_agents must be >= 1")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen19Validator"})
        return d

    def clone(self) -> "Gen19Validator":
        return Gen19Validator()


class Gen20Validator(BaseValidator):
    """Validator for Gen 20 (emergent abilities) parameters."""

    def validate(self, config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
        errors: list[str] = []
        self._check_count += 1
        if config.thinking_budget is not None and config.thinking_budget > 512:
            errors.append("gen20 thinking_budget above 512 may cause overflow")
        self._record(errors)
        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"validator_type": "Gen20Validator"})
        return d

    def clone(self) -> "Gen20Validator":
        return Gen20Validator()


# ============================================================================
# Section 24 — CompositeValidator
# ============================================================================


_GENERATION_VALIDATORS: dict[str, type[BaseValidator]] = {
    "gen1": Gen1Validator,
    "gen2": Gen2Validator,
    "gen3": Gen3Validator,
    "gen4": Gen4Validator,
    "gen5": Gen5Validator,
    "gen6": Gen6Validator,
    "gen7": Gen7Validator,
    "gen8": Gen8Validator,
    "gen9": Gen9Validator,
    "gen10": Gen10Validator,
    "gen11": Gen11Validator,
    "gen12": Gen12Validator,
    "gen13": Gen13Validator,
    "gen14": Gen14Validator,
    "gen15": Gen15Validator,
    "gen16": Gen16Validator,
    "gen17": Gen17Validator,
    "gen18": Gen18Validator,
    "gen19": Gen19Validator,
    "gen20": Gen20Validator,
}


class CompositeValidator(BaseValidator):
    """Composite validator that runs multiple validators in sequence."""

    def __init__(self, validators: Optional[list[BaseValidator]] = None) -> None:
        super().__init__()
        self.validators: list[BaseValidator] = list(validators or [])

    def add(self, validator: BaseValidator) -> None:
        """Add a validator to the composite."""
        self.validators.append(validator)

    def remove(self, validator: BaseValidator) -> None:
        """Remove a validator from the composite."""
        self.validators = [v for v in self.validators if v is not validator]

    def validate_all(
        self, config: ThinkingEngineConfig
    ) -> Tuple[bool, list[str]]:
        """Run all validators against a config and aggregate errors."""
        all_errors: list[str] = []
        all_ok = True
        for validator in self.validators:
            ok, errors = validator.validate_config(config)
            if not ok:
                all_ok = False
                all_errors.extend(errors)
        self._record(all_errors)
        return all_ok, all_errors

    def validate_generation(
        self, generation: str, config: ThinkingEngineConfig
    ) -> Tuple[bool, list[str]]:
        """Run the generation-specific validator if one exists."""
        validator_cls = _GENERATION_VALIDATORS.get(generation)
        if validator_cls is None:
            return True, []
        validator = validator_cls()
        return validator.validate(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "validator_count": len(self.validators),
                "validator_names": [v.__class__.__name__ for v in self.validators],
            }
        )
        return base

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "validator_count": len(self.validators),
                "validator_names": [v.__class__.__name__ for v in self.validators],
            }
        )
        return d

    def clone(self) -> "CompositeValidator":
        return CompositeValidator(validators=[v.clone() for v in self.validators])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CompositeValidator):
            return NotImplemented
        return super().__eq__(other) and len(self.validators) == len(other.validators)

    def __hash__(self) -> int:
        return hash(
            (
                self.__class__.__name__,
                tuple(v.__class__.__name__ for v in self.validators),
            )
        )


# ============================================================================
# Module-level convenience functions
# ============================================================================


def validate_config(config: ThinkingEngineConfig) -> Tuple[bool, list[str]]:
    """Validate a ThinkingEngineConfig using the default config validator."""
    validator = ThinkingConfigValidator()
    return validator.validate_config(config)


def validate_result(result: ThinkingResult) -> Tuple[bool, list[str]]:
    """Validate a ThinkingResult using the default result validator."""
    validator = ThinkingResultValidator()
    return validator.validate_result(result)


def validate_budget(budget: int, max_context: int) -> Tuple[bool, list[str]]:
    """Validate a thinking budget against max context."""
    validator = BudgetValidator()
    return validator.validate_budget(budget, max_context)


# ============================================================================
# Section 7 — SafetyValidator
# ============================================================================


class SafetyValidator(BaseValidator):
    """Validates safety-related configuration and results."""

    name: str = "safety"

    def __init__(self) -> None:
        super().__init__()
        self.max_severity_threshold: float = 0.7

    def validate_safety_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate safety configuration."""
        errors: list[str] = []
        refusal_threshold = getattr(config, "refusal_threshold", None)
        if refusal_threshold is not None:
            if not 0.0 <= refusal_threshold <= 1.0:
                errors.append("refusal_threshold must be in [0, 1]")
        return self._finalize(errors)

    def validate_safety_result(self, result: Any) -> Tuple[bool, list[str]]:
        """Validate safety aspects of a result."""
        errors: list[str] = []
        safety_check_passed = getattr(result, "safety_check_passed", None)
        if safety_check_passed is False:
            refusal_category = getattr(result, "refusal_category", None)
            if refusal_category is None:
                errors.append("safety check failed but no refusal category specified")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_safety_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "validator": "safety",
                "max_severity_threshold": self.max_severity_threshold,
            }
        )
        return base


# ============================================================================
# Section 8 — QualityValidator
# ============================================================================


class QualityValidator(BaseValidator):
    """Validates quality-related configuration and results."""

    name: str = "quality"

    def __init__(self) -> None:
        super().__init__()
        self.min_quality_score: float = 0.0
        self.max_quality_score: float = 1.0

    def validate_quality_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate quality configuration."""
        errors: list[str] = []
        quality_scoring = getattr(config, "quality_scoring", None)
        if quality_scoring is not None and not isinstance(quality_scoring, bool):
            errors.append("quality_scoring must be a boolean")
        return self._finalize(errors)

    def validate_quality_result(self, result: Any) -> Tuple[bool, list[str]]:
        """Validate quality aspects of a result."""
        errors: list[str] = []
        quality_score = getattr(result, "quality_score", None)
        if quality_score is not None:
            if not 0.0 <= quality_score <= 1.0:
                errors.append("quality_score must be in [0, 1]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_quality_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update(
            {
                "validator": "quality",
                "min_quality_score": self.min_quality_score,
                "max_quality_score": self.max_quality_score,
            }
        )
        return base


# ============================================================================
# Section 9 — StreamingValidator
# ============================================================================


class StreamingValidator(BaseValidator):
    """Validates streaming configuration."""

    name: str = "streaming"

    def validate_streaming_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate streaming configuration."""
        errors: list[str] = []
        chunk_size = getattr(config, "streaming_chunk_size", None)
        if chunk_size is not None:
            if chunk_size < 1:
                errors.append("streaming_chunk_size must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_streaming_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "streaming"})
        return base


# ============================================================================
# Section 10 — PipelineValidator
# ============================================================================


class PipelineValidator(BaseValidator):
    """Validates pipeline configuration."""

    name: str = "pipeline"

    def validate_pipeline_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate pipeline configuration."""
        errors: list[str] = []
        stages = getattr(config, "pipeline_stages", None)
        if stages is not None:
            if not isinstance(stages, list):
                errors.append("pipeline_stages must be a list")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_pipeline_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "pipeline"})
        return base


# ============================================================================
# Section 11 — CacheValidator
# ============================================================================


class CacheValidator(BaseValidator):
    """Validates cache configuration."""

    name: str = "cache"

    def validate_cache_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate cache configuration."""
        errors: list[str] = []
        ttl = getattr(config, "cache_ttl_seconds", None)
        if ttl is not None and ttl < 1:
            errors.append("cache_ttl_seconds must be >= 1")
        max_entries = getattr(config, "cache_max_entries", None)
        if max_entries is not None and max_entries < 1:
            errors.append("cache_max_entries must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_cache_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "cache"})
        return base


# ============================================================================
# Section 12 — MemoryValidator
# ============================================================================


class MemoryValidator(BaseValidator):
    """Validates memory configuration."""

    name: str = "memory"

    def validate_memory_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate memory configuration."""
        errors: list[str] = []
        max_entries = getattr(config, "memory_max_entries", None)
        if max_entries is not None and max_entries < 1:
            errors.append("memory_max_entries must be >= 1")
        top_k = getattr(config, "memory_retrieval_top_k", None)
        if top_k is not None and top_k < 1:
            errors.append("memory_retrieval_top_k must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_memory_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "memory"})
        return base


# ============================================================================
# Section 13 — TraceValidator
# ============================================================================


class TraceValidator(BaseValidator):
    """Validates trace configuration."""

    name: str = "trace"

    def validate_trace_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate trace configuration."""
        errors: list[str] = []
        max_size = getattr(config, "trace_max_size_bytes", None)
        if max_size is not None and max_size < 1:
            errors.append("trace_max_size_bytes must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_trace_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "trace"})
        return base


# ============================================================================
# Section 14 — StrategyValidator
# ============================================================================


class StrategyValidator(BaseValidator):
    """Validates strategy configuration."""

    name: str = "strategy"

    def validate_strategy_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate strategy configuration."""
        errors: list[str] = []
        strategies = getattr(config, "strategies", None)
        if strategies is not None and not isinstance(strategies, list):
            errors.append("strategies must be a list")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_strategy_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "strategy"})
        return base


# ============================================================================
# Section 15 — ControllerValidator
# ============================================================================


class ControllerValidator(BaseValidator):
    """Validates controller configuration."""

    name: str = "controller"

    def validate_controller_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate controller configuration."""
        errors: list[str] = []
        controllers = getattr(config, "controllers", None)
        if controllers is not None and not isinstance(controllers, list):
            errors.append("controllers must be a list")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_controller_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "controller"})
        return base


# ============================================================================
# Section 16 — DifficultyValidator
# ============================================================================


class DifficultyValidator(BaseValidator):
    """Validates difficulty scoring configuration."""

    name: str = "difficulty"

    def validate_difficulty_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate difficulty configuration."""
        errors: list[str] = []
        length_weight = getattr(config, "difficulty_length_weight", None)
        if length_weight is not None and not 0.0 <= length_weight <= 1.0:
            errors.append("difficulty_length_weight must be in [0, 1]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_difficulty_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "difficulty"})
        return base


# ============================================================================
# Section 17 — ToolValidator
# ============================================================================


class ToolValidator(BaseValidator):
    """Validates tool-use configuration."""

    name: str = "tool"

    def validate_tool_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate tool configuration."""
        errors: list[str] = []
        max_tool_calls = getattr(config, "max_tool_calls", None)
        if max_tool_calls is not None and max_tool_calls < 0:
            errors.append("max_tool_calls must be non-negative")
        max_chain_steps = getattr(config, "max_chain_steps", None)
        if max_chain_steps is not None and max_chain_steps < 1:
            errors.append("max_chain_steps must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_tool_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "tool"})
        return base


# ============================================================================
# Section 18 — ClaimValidator
# ============================================================================


class ClaimValidator(BaseValidator):
    """Validates claim verification configuration."""

    name: str = "claim"

    def validate_claim_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate claim configuration."""
        errors: list[str] = []
        verification_enabled = getattr(config, "claim_verification_enabled", None)
        if verification_enabled is not None and not isinstance(verification_enabled, bool):
            errors.append("claim_verification_enabled must be a boolean")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_claim_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "claim"})
        return base


# ============================================================================
# Section 19 — UncertaintyValidator
# ============================================================================


class UncertaintyValidator(BaseValidator):
    """Validates uncertainty quantification configuration."""

    name: str = "uncertainty"

    def validate_uncertainty_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate uncertainty configuration."""
        errors: list[str] = []
        threshold = getattr(config, "uncertainty_threshold", None)
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            errors.append("uncertainty_threshold must be in [0, 1]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_uncertainty_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "uncertainty"})
        return base


# ============================================================================
# Section 20 — PlanningValidator
# ============================================================================


class PlanningValidator(BaseValidator):
    """Validates planning configuration."""

    name: str = "planning"

    def validate_planning_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate planning configuration."""
        errors: list[str] = []
        max_depth = getattr(config, "max_plan_depth", None)
        if max_depth is not None and max_depth < 1:
            errors.append("max_plan_depth must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_planning_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "planning"})
        return base


# ============================================================================
# Section 21 — CoordinationValidator
# ============================================================================


class CoordinationValidator(BaseValidator):
    """Validates multi-agent coordination configuration."""

    name: str = "coordination"

    def validate_coordination_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate coordination configuration."""
        errors: list[str] = []
        n_agents = getattr(config, "n_agents", None)
        if n_agents is not None and (n_agents < 1 or n_agents > 32):
            errors.append("n_agents must be in [1, 32]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_coordination_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "coordination"})
        return base


# ============================================================================
# Section 22 — MetaLearningValidator
# ============================================================================


class MetaLearningValidator(BaseValidator):
    """Validates meta-learning configuration."""

    name: str = "meta_learning"

    def validate_meta_learning_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate meta-learning configuration."""
        errors: list[str] = []
        learning_rate = getattr(config, "meta_learning_rate", None)
        if learning_rate is not None and not 0.0 < learning_rate <= 1.0:
            errors.append("meta_learning_rate must be in (0, 1]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_meta_learning_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "meta_learning"})
        return base


# ============================================================================
# Section 23 — DistillationValidator
# ============================================================================


class DistillationValidator(BaseValidator):
    """Validates knowledge distillation configuration."""

    name: str = "distillation"

    def validate_distillation_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate distillation configuration."""
        errors: list[str] = []
        temperature = getattr(config, "distillation_temperature", None)
        if temperature is not None and temperature < 0.0:
            errors.append("distillation_temperature must be >= 0")
        alpha = getattr(config, "distillation_alpha", None)
        if alpha is not None and not 0.0 <= alpha <= 1.0:
            errors.append("distillation_alpha must be in [0, 1]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_distillation_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "distillation"})
        return base


# ============================================================================
# Section 24 — NASValidator
# ============================================================================


class NASValidator(BaseValidator):
    """Validates neural architecture search configuration."""

    name: str = "nas"

    def validate_nas_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate NAS configuration."""
        errors: list[str] = []
        max_trials = getattr(config, "nas_max_trials", None)
        if max_trials is not None and max_trials < 1:
            errors.append("nas_max_trials must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_nas_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "nas"})
        return base


# ============================================================================
# Section 25 — CompressionValidator
# ============================================================================


class CompressionValidator(BaseValidator):
    """Validates model compression configuration."""

    name: str = "compression"

    def validate_compression_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate compression configuration."""
        errors: list[str] = []
        sparsity = getattr(config, "compression_target_sparsity", None)
        if sparsity is not None and not 0.0 <= sparsity <= 1.0:
            errors.append("compression_target_sparsity must be in [0, 1]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_compression_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "compression"})
        return base


# ============================================================================
# Section 26 — MetaReasoningValidator
# ============================================================================


class MetaReasoningValidator(BaseValidator):
    """Validates meta reasoning configuration."""

    name: str = "meta_reasoning"

    def validate_meta_reasoning_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate meta reasoning configuration."""
        errors: list[str] = []
        depth = getattr(config, "meta_reasoning_depth", None)
        if depth is not None and (depth < 1 or depth > 5):
            errors.append("meta_reasoning_depth must be in [1, 5]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_meta_reasoning_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "meta_reasoning"})
        return base


# ============================================================================
# Section 27 — SelfImprovementValidator
# ============================================================================


class SelfImprovementValidator(BaseValidator):
    """Validates self-improvement configuration."""

    name: str = "self_improvement"

    def validate_self_improvement_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate self-improvement configuration."""
        errors: list[str] = []
        rate = getattr(config, "self_improvement_rate", None)
        if rate is not None and not 0.0 <= rate <= 1.0:
            errors.append("self_improvement_rate must be in [0, 1]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_self_improvement_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "self_improvement"})
        return base


# ============================================================================
# Section 28 — EmergentValidator
# ============================================================================


class EmergentValidator(BaseValidator):
    """Validates emergent abilities configuration."""

    name: str = "emergent"

    def validate_emergent_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate emergent configuration."""
        errors: list[str] = []
        threshold = getattr(config, "emergent_threshold", None)
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            errors.append("emergent_threshold must be in [0, 1]")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_emergent_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "emergent"})
        return base


# ============================================================================
# Section 29 — CausalValidator
# ============================================================================


class CausalValidator(BaseValidator):
    """Validates causal reasoning configuration."""

    name: str = "causal"

    def validate_causal_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate causal configuration."""
        errors: list[str] = []
        max_edges = getattr(config, "max_causal_edges", None)
        if max_edges is not None and max_edges < 1:
            errors.append("max_causal_edges must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_causal_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "causal"})
        return base


# ============================================================================
# Section 30 — TemporalValidator
# ============================================================================


class TemporalValidator(BaseValidator):
    """Validates temporal reasoning configuration."""

    name: str = "temporal"

    def validate_temporal_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate temporal configuration."""
        errors: list[str] = []
        max_steps = getattr(config, "max_temporal_steps", None)
        if max_steps is not None and max_steps < 1:
            errors.append("max_temporal_steps must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_temporal_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "temporal"})
        return base


# ============================================================================
# Section 31 — ConsistencyValidator
# ============================================================================


class ConsistencyValidator(BaseValidator):
    """Validates self-consistency configuration."""

    name: str = "consistency"

    def validate_consistency_config(self, config: Any) -> Tuple[bool, list[str]]:
        """Validate consistency configuration."""
        errors: list[str] = []
        sample_count = getattr(config, "self_consistency_samples", None)
        if sample_count is not None and sample_count < 1:
            errors.append("self_consistency_samples must be >= 1")
        return self._finalize(errors)

    def validate(self, config: Any) -> Tuple[bool, list[str]]:
        return self.validate_consistency_config(config)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base.update({"validator": "consistency"})
        return base


# ============================================================================
# Module-level convenience functions (extended)
# ============================================================================


def validate_safety_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate safety configuration."""
    validator = SafetyValidator()
    return validator.validate_safety_config(config)


def validate_quality_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate quality configuration."""
    validator = QualityValidator()
    return validator.validate_quality_config(config)


def validate_streaming_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate streaming configuration."""
    validator = StreamingValidator()
    return validator.validate_streaming_config(config)


def validate_pipeline_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate pipeline configuration."""
    validator = PipelineValidator()
    return validator.validate_pipeline_config(config)


def validate_cache_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate cache configuration."""
    validator = CacheValidator()
    return validator.validate_cache_config(config)


def validate_memory_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate memory configuration."""
    validator = MemoryValidator()
    return validator.validate_memory_config(config)


def validate_trace_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate trace configuration."""
    validator = TraceValidator()
    return validator.validate_trace_config(config)


def validate_strategy_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate strategy configuration."""
    validator = StrategyValidator()
    return validator.validate_strategy_config(config)


def validate_controller_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate controller configuration."""
    validator = ControllerValidator()
    return validator.validate_controller_config(config)


def validate_difficulty_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate difficulty configuration."""
    validator = DifficultyValidator()
    return validator.validate_difficulty_config(config)


def validate_tool_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate tool configuration."""
    validator = ToolValidator()
    return validator.validate_tool_config(config)


def validate_claim_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate claim configuration."""
    validator = ClaimValidator()
    return validator.validate_claim_config(config)


def validate_uncertainty_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate uncertainty configuration."""
    validator = UncertaintyValidator()
    return validator.validate_uncertainty_config(config)


def validate_planning_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate planning configuration."""
    validator = PlanningValidator()
    return validator.validate_planning_config(config)


def validate_coordination_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate coordination configuration."""
    validator = CoordinationValidator()
    return validator.validate_coordination_config(config)


def validate_meta_learning_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate meta-learning configuration."""
    validator = MetaLearningValidator()
    return validator.validate_meta_learning_config(config)


def validate_distillation_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate distillation configuration."""
    validator = DistillationValidator()
    return validator.validate_distillation_config(config)


def validate_nas_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate NAS configuration."""
    validator = NASValidator()
    return validator.validate_nas_config(config)


def validate_compression_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate compression configuration."""
    validator = CompressionValidator()
    return validator.validate_compression_config(config)


def validate_meta_reasoning_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate meta reasoning configuration."""
    validator = MetaReasoningValidator()
    return validator.validate_meta_reasoning_config(config)


def validate_self_improvement_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate self-improvement configuration."""
    validator = SelfImprovementValidator()
    return validator.validate_self_improvement_config(config)


def validate_emergent_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate emergent configuration."""
    validator = EmergentValidator()
    return validator.validate_emergent_config(config)


def validate_causal_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate causal configuration."""
    validator = CausalValidator()
    return validator.validate_causal_config(config)


def validate_temporal_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate temporal configuration."""
    validator = TemporalValidator()
    return validator.validate_temporal_config(config)


def validate_consistency_config(config: Any) -> Tuple[bool, list[str]]:
    """Validate consistency configuration."""
    validator = ConsistencyValidator()
    return validator.validate_consistency_config(config)


def validate_all_configs(config: Any) -> dict[str, Tuple[bool, list[str]]]:
    """Validate all configuration aspects.

    Returns a dictionary mapping validator names to (ok, errors) tuples.
    """
    validators = [
        ("safety", validate_safety_config),
        ("quality", validate_quality_config),
        ("streaming", validate_streaming_config),
        ("pipeline", validate_pipeline_config),
        ("cache", validate_cache_config),
        ("memory", validate_memory_config),
        ("trace", validate_trace_config),
        ("strategy", validate_strategy_config),
        ("controller", validate_controller_config),
        ("difficulty", validate_difficulty_config),
        ("tool", validate_tool_config),
        ("claim", validate_claim_config),
        ("uncertainty", validate_uncertainty_config),
        ("planning", validate_planning_config),
        ("coordination", validate_coordination_config),
        ("meta_learning", validate_meta_learning_config),
        ("distillation", validate_distillation_config),
        ("nas", validate_nas_config),
        ("compression", validate_compression_config),
        ("meta_reasoning", validate_meta_reasoning_config),
        ("self_improvement", validate_self_improvement_config),
        ("emergent", validate_emergent_config),
        ("causal", validate_causal_config),
        ("temporal", validate_temporal_config),
        ("consistency", validate_consistency_config),
    ]
    results: dict[str, Tuple[bool, list[str]]] = {}
    for name, fn in validators:
        results[name] = fn(config)
    return results


__all__ += [
    # Sections 7-31 — New validators
    "SafetyValidator",
    "QualityValidator",
    "StreamingValidator",
    "PipelineValidator",
    "CacheValidator",
    "MemoryValidator",
    "TraceValidator",
    "StrategyValidator",
    "ControllerValidator",
    "DifficultyValidator",
    "ToolValidator",
    "ClaimValidator",
    "UncertaintyValidator",
    "PlanningValidator",
    "CoordinationValidator",
    "MetaLearningValidator",
    "DistillationValidator",
    "NASValidator",
    "CompressionValidator",
    "MetaReasoningValidator",
    "SelfImprovementValidator",
    "EmergentValidator",
    "CausalValidator",
    "TemporalValidator",
    "ConsistencyValidator",
    # Extended convenience functions
    "validate_safety_config",
    "validate_quality_config",
    "validate_streaming_config",
    "validate_pipeline_config",
    "validate_cache_config",
    "validate_memory_config",
    "validate_trace_config",
    "validate_strategy_config",
    "validate_controller_config",
    "validate_difficulty_config",
    "validate_tool_config",
    "validate_claim_config",
    "validate_uncertainty_config",
    "validate_planning_config",
    "validate_coordination_config",
    "validate_meta_learning_config",
    "validate_distillation_config",
    "validate_nas_config",
    "validate_compression_config",
    "validate_meta_reasoning_config",
    "validate_self_improvement_config",
    "validate_emergent_config",
    "validate_causal_config",
    "validate_temporal_config",
    "validate_consistency_config",
    "validate_all_configs",
]
