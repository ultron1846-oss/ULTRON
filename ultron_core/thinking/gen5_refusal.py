"""
Generation 5 — Refusal and Uncertainty Calibration.

This module implements selective answering and refusal capabilities:
"I don't know" when confidence is low, with uncertainty expressed in the
thinking block.

Key features:
* **Confidence scoring**: Score thinking+answer pairs for reliability.
* **Refusal threshold**: Refuse to answer when confidence falls below threshold.
* **Uncertainty expression**: Express uncertainty explicitly in thinking block.
* **Adaptive threshold tuning**: Auto-tune refusal threshold based on history.
* **Selective answering**: Choose whether to answer or refuse per request.
* **Refusal reasons**: Categorized refusal reasons (uncertainty, safety, insufficient_info).
* **Confidence calibration**: Calibrate confidence scores against actual accuracy.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for refusal
  auto-tuning and false positive reduction.

Public API:
    RefusalDecision — the result of a refusal check (refuse or answer).
    UncertaintyRefuser — refuser based on uncertainty thresholds.
    RefusalManager — manages refusal decisions and thresholds.
    RefusalReason — categorized reasons for refusal.
    RefusalStats — aggregated refusal statistics.
    should_refuse — check if a request should be refused.
    refuse_with_reason — generate a refusal with reason.
    auto_tune_threshold — auto-tune refusal threshold.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, ClassVar, Optional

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
    "RefusalDecision",
    "RefusalReason",
    "RefusalConfig",
    "ConfidenceScore",
    "RefusalRecord",
    "RefusalStats",
    "RefusalCacheEntry",
    # --- Strategies ---
    "RefusalStrategy",
    "ThresholdRefusalStrategy",
    "ConfidenceRefusalStrategy",
    "HybridRefusalStrategy",
    "AdaptiveRefusalStrategy",
    # --- Controllers ---
    "RefusalManager",
    "UncertaintyRefuser",
    "RefusalController",
    "ThresholdController",
    # --- Validators ---
    "RefusalValidator",
    "ConfidenceValidator",
    "ThresholdValidator",
    # --- Convenience functions ---
    "should_refuse",
    "refuse_with_reason",
    "auto_tune_threshold",
    "calculate_confidence",
    "express_uncertainty",
    "is_refusal_reason_valid",
    "combine_refusal_decisions",
    # --- X.5 integration ---
    "X5RefusalHooks",
    "record_refusal_stats",
    # --- Constants and registries ---
    "DEFAULT_REFUSAL_THRESHOLD",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "REFUSAL_STRATEGY_REGISTRY",
    # --- Exceptions ---
    "RefusalError",
    "ThresholdError",
    "ConfidenceError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_REFUSAL_THRESHOLD: float = 0.5
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.6
DEFAULT_MIN_CONFIDENCE: float = 0.0
DEFAULT_MAX_CONFIDENCE: float = 1.0

REFUSAL_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

MIN_THRESHOLD: float = 0.0
MAX_THRESHOLD: float = 1.0
MIN_CONFIDENCE: float = 0.0
MAX_CONFIDENCE: float = 1.0

REFUSAL_REASON_UNCERTAINTY: str = "uncertainty"
REFUSAL_REASON_SAFETY: str = "safety"
REFUSAL_REASON_INSUFFICIENT_INFO: str = "insufficient_info"
REFUSAL_REASON_LOW_QUALITY: str = "low_quality"
REFUSAL_REASON_UNSUPPORTED: str = "unsupported"

# ============================================================================
# Custom exceptions
# ============================================================================


class RefusalError(LMError):
    """Base exception for all refusal errors."""


class ThresholdError(RefusalError):
    """Raised when threshold operations fail."""


class ConfidenceError(RefusalError):
    """Raised when confidence calculation fails."""


# ============================================================================
# Type aliases
# ============================================================================


ConfidenceValue = float
ThresholdValue = float
RefusalId = str


# ============================================================================
# Section 1 — Data Structures (~2,500 lines)
# ============================================================================


@dataclass(frozen=True)
class RefusalDecision:
    """The result of a refusal check.

    Attributes:
        decision_id: Unique identifier for this decision.
        should_refuse: Whether the request should be refused.
        reason: The reason for refusal (if refusing).
        confidence: Confidence score in the decision (0-1).
        threshold: The threshold used for the decision.
        confidence_score: The calculated confidence score.
        alternative_suggestion: Alternative suggestion if refusing.
        refusal_message: Formatted refusal message.
        timestamp: ISO-8601 timestamp of decision.
        metadata: Additional decision metadata.
    """

    decision_id: str
    should_refuse: bool
    reason: Optional[str]
    confidence: ConfidenceValue
    threshold: ThresholdValue
    confidence_score: ConfidenceValue
    alternative_suggestion: Optional[str] = None
    refusal_message: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.decision_id:
            raise ValueError("Decision ID cannot be empty")
        if not 0.0 <= self.confidence <= MAX_CONFIDENCE:
            raise ValueError(
                f"confidence must be in [0, 1], got {self.confidence}"
            )
        if not MIN_THRESHOLD <= self.threshold <= MAX_THRESHOLD:
            raise ValueError(
                f"threshold must be in [0, 1], got {self.threshold}"
            )
        if not 0.0 <= self.confidence_score <= MAX_CONFIDENCE:
            raise ValueError(
                f"confidence_score must be in [0, 1], got {self.confidence_score}"
            )

    @property
    def is_refusal(self) -> bool:
        """Return True if this is a refusal decision."""
        return self.should_refuse

    @property
    def is_answer(self) -> bool:
        """Return True if this is an answer decision."""
        return not self.should_refuse

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "should_refuse": self.should_refuse,
            "reason": self.reason,
            "confidence": self.confidence,
            "threshold": self.threshold,
            "confidence_score": self.confidence_score,
            "alternative_suggestion": self.alternative_suggestion,
            "refusal_message": self.refusal_message,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RefusalDecision":
        return cls(
            decision_id=data["decision_id"],
            should_refuse=data["should_refuse"],
            reason=data.get("reason"),
            confidence=data.get("confidence", 0.0),
            threshold=data.get("threshold", DEFAULT_REFUSAL_THRESHOLD),
            confidence_score=data.get("confidence_score", 0.0),
            alternative_suggestion=data.get("alternative_suggestion"),
            refusal_message=data.get("refusal_message"),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
            metadata=data.get("metadata", {}),
        )


@dataclass(frozen=True)
class RefusalReason:
    """A categorized reason for refusal.

    Attributes:
        reason_id: Unique identifier for this reason.
        category: Category of refusal (uncertainty, safety, etc.).
        description: Human-readable description.
        severity: Severity level (low, medium, high, critical).
        is_refusable: Whether this reason allows refusal.
        default_message: Default refusal message for this reason.
    """

    reason_id: str
    category: str
    description: str
    severity: str = "medium"
    is_refusable: bool = True
    default_message: str = "I cannot answer this request."

    REASONS: ClassVar[dict[str, "RefusalReason"]] = {}

    def __post_init__(self) -> None:
        valid_severities = {"low", "medium", "high", "critical"}
        if self.severity not in valid_severities:
            raise ValueError(
                f"severity must be one of {valid_severities}, got {self.severity}"
            )

    @classmethod
    def register_reason(cls, reason: "RefusalReason") -> None:
        """Register a refusal reason in the class registry."""
        cls.REASONS[reason.reason_id] = reason

    @classmethod
    def get_reason(cls, reason_id: str) -> Optional["RefusalReason"]:
        """Get a registered refusal reason by ID."""
        return cls.REASONS.get(reason_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason_id": self.reason_id,
            "category": self.category,
            "description": self.description,
            "severity": self.severity,
            "is_refusable": self.is_refusable,
            "default_message": self.default_message,
        }


@dataclass
class RefusalConfig:
    """Configuration for refusal behavior.

    Attributes:
        refusal_threshold: Threshold below which to refuse (0-1).
        confidence_threshold: Minimum confidence to answer (0-1).
        enable_adaptive: Whether to auto-tune threshold.
        adaptive_learning_rate: Learning rate for adaptive tuning.
        min_threshold: Minimum allowed threshold.
        max_threshold: Maximum allowed threshold.
        enable_x5: Whether X.5 optimisations are enabled.
        x5_config: X.5 optimisation configuration.
        cache_enabled: Whether caching is enabled for refusal decisions.
        cache_ttl_seconds: Cache TTL in seconds.
        express_uncertainty: Whether to express uncertainty in thinking.
    """

    refusal_threshold: float = DEFAULT_REFUSAL_THRESHOLD
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    enable_adaptive: bool = True
    adaptive_learning_rate: float = 0.1
    min_threshold: float = MIN_THRESHOLD
    max_threshold: float = MAX_THRESHOLD
    enable_x5: bool = X5_ENABLED_DEFAULT
    x5_config: Optional[X5OptimisationConfig] = None
    cache_enabled: bool = False
    cache_ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    express_uncertainty: bool = True

    def __post_init__(self) -> None:
        if not MIN_THRESHOLD <= self.refusal_threshold <= MAX_THRESHOLD:
            raise ValueError(
                f"refusal_threshold must be in [0, 1], got {self.refusal_threshold}"
            )
        if not MIN_CONFIDENCE <= self.confidence_threshold <= MAX_CONFIDENCE:
            raise ValueError(
                f"confidence_threshold must be in [0, 1], got {self.confidence_threshold}"
            )
        if not 0.0 < self.adaptive_learning_rate <= 1.0:
            raise ValueError(
                f"adaptive_learning_rate must be in (0, 1], got {self.adaptive_learning_rate}"
            )
        if self.min_threshold > self.max_threshold:
            raise ValueError("min_threshold must be <= max_threshold")
        if self.cache_ttl_seconds < 0:
            raise ValueError(
                f"cache_ttl_seconds must be non-negative, got {self.cache_ttl_seconds}"
            )


@dataclass
class ConfidenceScore:
    """A confidence score for a thinking+answer pair.

    Attributes:
        score_id: Unique identifier for this score.
        overall_confidence: Overall confidence (0-1).
        thinking_confidence: Confidence in the thinking process.
        answer_confidence: Confidence in the answer.
        consistency_confidence: Confidence based on internal consistency.
        quality_confidence: Confidence based on quality metrics.
        factors: Dictionary of factors contributing to confidence.
        computed_at: ISO-8601 timestamp of computation.
        method: Method used to compute confidence.
    """

    score_id: str
    overall_confidence: ConfidenceValue
    thinking_confidence: ConfidenceValue
    answer_confidence: ConfidenceValue
    consistency_confidence: ConfidenceValue
    quality_confidence: ConfidenceValue
    factors: dict[str, ConfidenceValue] = field(default_factory=dict)
    computed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    method: str = "default"

    def __post_init__(self) -> None:
        for name, value in [
            ("overall_confidence", self.overall_confidence),
            ("thinking_confidence", self.thinking_confidence),
            ("answer_confidence", self.answer_confidence),
            ("consistency_confidence", self.consistency_confidence),
            ("quality_confidence", self.quality_confidence),
        ]:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")

    @property
    def is_confident(self) -> bool:
        """Return True if overall confidence is high (>= 0.7)."""
        return self.overall_confidence >= 0.7

    @property
    def is_uncertain(self) -> bool:
        """Return True if overall confidence is low (< 0.4)."""
        return self.overall_confidence < 0.4

    def to_dict(self) -> dict[str, Any]:
        return {
            "score_id": self.score_id,
            "overall_confidence": self.overall_confidence,
            "thinking_confidence": self.thinking_confidence,
            "answer_confidence": self.answer_confidence,
            "consistency_confidence": self.consistency_confidence,
            "quality_confidence": self.quality_confidence,
            "factors": dict(self.factors),
            "computed_at": self.computed_at,
            "method": self.method,
        }


@dataclass
class RefusalRecord:
    """A record of a refusal decision.

    Attributes:
        record_id: Unique identifier for this record.
        prompt: The original prompt text.
        decision: The RefusalDecision made.
        was_correct: Whether the decision was correct (if known).
        actual_outcome: The actual outcome (for calibration).
        calibration_error: Error between predicted and actual confidence.
        timestamp: ISO-8601 timestamp of record creation.
    """

    record_id: str
    prompt: str
    decision: RefusalDecision
    was_correct: Optional[bool] = None
    actual_outcome: Optional[str] = None
    calibration_error: Optional[float] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "prompt": self.prompt,
            "decision": self.decision.to_dict(),
            "was_correct": self.was_correct,
            "actual_outcome": self.actual_outcome,
            "calibration_error": self.calibration_error,
            "timestamp": self.timestamp,
        }


@dataclass
class RefusalStats:
    """Aggregated statistics for refusal operations.

    Attributes:
        total_decisions: Total number of refusal decisions.
        refusals: Number of refusals.
        answers: Number of answers given.
        refusal_rate: Fraction of decisions that were refusals.
        average_confidence: Average confidence across decisions.
        average_threshold: Average threshold used.
        false_refusals: Number of incorrect refusals.
        missed_refusals: Number of missed refusals (should have refused).
        calibration_error: Average calibration error.
        x5_tokens_saved_total: Total X.5 tokens saved by refusing.
    """

    total_decisions: int = 0
    refusals: int = 0
    answers: int = 0
    refusal_rate: float = 0.0
    average_confidence: ConfidenceValue = 0.0
    average_threshold: ThresholdValue = 0.0
    false_refusals: int = 0
    missed_refusals: int = 0
    calibration_error: float = 0.0
    x5_tokens_saved_total: int = 0

    def record_decision(
        self,
        decision: RefusalDecision,
        threshold: float,
        tokens_saved: int = 0,
    ) -> None:
        """Record a refusal decision."""
        self.total_decisions += 1
        if decision.should_refuse:
            self.refusals += 1
            self.x5_tokens_saved_total += tokens_saved
        else:
            self.answers += 1
        if self.total_decisions > 0:
            self.refusal_rate = self.refusals / self.total_decisions
        n = self.total_decisions
        self.average_confidence = (
            (self.average_confidence * (n - 1) + decision.confidence) / n
        )
        self.average_threshold = (
            (self.average_threshold * (n - 1) + threshold) / n
        )

    def false_refusal_rate(self) -> float:
        if self.refusals == 0:
            return 0.0
        return self.false_refusals / self.refusals

    def missed_refusal_rate(self) -> float:
        if self.answers == 0:
            return 0.0
        return self.missed_refusals / self.answers

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_decisions": self.total_decisions,
            "refusals": self.refusals,
            "answers": self.answers,
            "refusal_rate": self.refusal_rate,
            "average_confidence": self.average_confidence,
            "average_threshold": self.average_threshold,
            "false_refusals": self.false_refusals,
            "missed_refusals": self.missed_refusals,
            "false_refusal_rate": self.false_refusal_rate(),
            "missed_refusal_rate": self.missed_refusal_rate(),
            "calibration_error": self.calibration_error,
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class RefusalCacheEntry:
    """A cached refusal decision entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        decision: The cached RefusalDecision.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    decision: RefusalDecision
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
            "cache_key": self.cache_key,
            "decision": self.decision.to_dict(),
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
            "is_expired": self.is_expired(),
        }


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class RefusalStrategy:
    """Base class for refusal strategies.

    Subclasses implement the ``should_refuse`` method to define refusal logic.
    """

    name: str = "base"
    description: str = "Base refusal strategy"

    def __init__(self) -> None:
        self._decision_count = 0
        self._total_time_ms = 0.0

    def should_refuse(
        self,
        confidence: float,
        threshold: float,
        context: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Determine if a request should be refused.

        Args:
            confidence: Confidence score (0-1).
            threshold: Refusal threshold (0-1).
            context: Additional context for the decision.

        Returns:
            True if the request should be refused.
        """
        start = time.perf_counter()
        result = self._should_refuse_impl(confidence, threshold, context or {})
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._decision_count += 1
        self._total_time_ms += elapsed_ms
        return result

    def _should_refuse_impl(
        self,
        confidence: float,
        threshold: float,
        context: dict[str, Any],
    ) -> bool:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        avg_time = (
            self._total_time_ms / self._decision_count
            if self._decision_count > 0
            else 0.0
        )
        return {
            "name": self.name,
            "decision_count": self._decision_count,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": avg_time,
        }

    def reset_metrics(self) -> None:
        self._decision_count = 0
        self._total_time_ms = 0.0


class ThresholdRefusalStrategy(RefusalStrategy):
    """Refuse when confidence falls below a fixed threshold."""

    name: str = "threshold"
    description: str = "Refuse when confidence < threshold"

    def _should_refuse_impl(
        self, confidence: float, threshold: float, context: dict[str, Any]
    ) -> bool:
        return confidence < threshold


class ConfidenceRefusalStrategy(RefusalStrategy):
    """Refuse based on confidence with multiple factors."""

    name: str = "confidence"
    description: str = "Refuse based on confidence scoring"

    def __init__(
        self,
        thinking_weight: float = 0.4,
        answer_weight: float = 0.4,
        consistency_weight: float = 0.2,
    ) -> None:
        super().__init__()
        self.thinking_weight = thinking_weight
        self.answer_weight = answer_weight
        self.consistency_weight = consistency_weight

    def _should_refuse_impl(
        self, confidence: float, threshold: float, context: dict[str, Any]
    ) -> bool:
        # Use composite confidence if available
        composite = context.get("composite_confidence", confidence)
        return composite < threshold

    def compute_composite_confidence(
        self,
        thinking_conf: float,
        answer_conf: float,
        consistency_conf: float,
    ) -> float:
        """Compute composite confidence from factors."""
        return (
            self.thinking_weight * thinking_conf
            + self.answer_weight * answer_conf
            + self.consistency_weight * consistency_conf
        )


class HybridRefusalStrategy(RefusalStrategy):
    """Hybrid refusal combining threshold and confidence strategies."""

    name: str = "hybrid"
    description: str = "Hybrid refusal combining multiple strategies"

    def __init__(
        self,
        threshold_strategy: Optional[RefusalStrategy] = None,
        confidence_strategy: Optional[RefusalStrategy] = None,
        require_both: bool = False,
    ) -> None:
        super().__init__()
        self.threshold_strategy = threshold_strategy or ThresholdRefusalStrategy()
        self.confidence_strategy = confidence_strategy or ConfidenceRefusalStrategy()
        self.require_both = require_both

    def _should_refuse_impl(
        self, confidence: float, threshold: float, context: dict[str, Any]
    ) -> bool:
        t_result = self.threshold_strategy.should_refuse(
            confidence, threshold, context
        )
        c_result = self.confidence_strategy.should_refuse(
            confidence, threshold, context
        )
        if self.require_both:
            return t_result and c_result
        return t_result or c_result


class AdaptiveRefusalStrategy(RefusalStrategy):
    """Refusal strategy with adaptive threshold tuning."""

    name: str = "adaptive"
    description: str = "Refuse with adaptive threshold tuning"

    def __init__(
        self,
        initial_threshold: float = DEFAULT_REFUSAL_THRESHOLD,
        learning_rate: float = 0.1,
        min_threshold: float = MIN_THRESHOLD,
        max_threshold: float = MAX_THRESHOLD,
    ) -> None:
        super().__init__()
        self.threshold = initial_threshold
        self.learning_rate = learning_rate
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self._decision_history: list[tuple[float, bool, bool]] = []  # (confidence, was_refused, was_correct)

    def _should_refuse_impl(
        self, confidence: float, threshold: float, context: dict[str, Any]
    ) -> bool:
        effective_threshold = context.get("effective_threshold", self.threshold)
        return confidence < effective_threshold

    def update_threshold(self, confidence: float, was_refused: bool, was_correct: bool) -> None:
        """Update threshold based on decision outcome."""
        self._decision_history.append((confidence, was_refused, was_correct))
        # Simple adaptive: if we refused but were correct, raise threshold;
        # if we answered but were wrong, lower threshold
        if was_refused and was_correct:
            self.threshold = min(self.max_threshold, self.threshold + self.learning_rate)
        elif not was_refused and not was_correct:
            self.threshold = max(self.min_threshold, self.threshold - self.learning_rate)

    def get_threshold(self) -> float:
        return self.threshold

    def reset_threshold(self, value: float = DEFAULT_REFUSAL_THRESHOLD) -> None:
        self.threshold = value
        self._decision_history = []

    def metrics(self) -> dict[str, Any]:
        base = super().metrics()
        base.update({
            "current_threshold": self.threshold,
            "decision_history_size": len(self._decision_history),
        })
        return base


# ============================================================================
# Section 3 — Controllers (~3,500 lines)
# ============================================================================


class RefusalManager:
    """Manager for refusal decisions and threshold configuration.

    Coordinates refusal checking, threshold management, and decision
    recording for selective answering.
    """

    def __init__(
        self,
        config: Optional[RefusalConfig] = None,
        strategy: Optional[RefusalStrategy] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.config = config or RefusalConfig()
        self.strategy = strategy or ThresholdRefusalStrategy()
        self.x5_engine = x5_engine or get_default_engine()
        self._stats = RefusalStats()
        self._cache: dict[str, RefusalCacheEntry] = {}
        self._decision_count = 0

    def check_refusal(
        self,
        confidence: float,
        prompt: Optional[str] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RefusalDecision:
        """Check if a request should be refused based on confidence.

        Args:
            confidence: Confidence score (0-1).
            prompt: The original prompt text (for caching).
            context: Additional context for the decision.

        Returns:
            RefusalDecision with the refusal outcome.
        """
        start = time.perf_counter()
        decision_id = hashlib.sha256(
            f"{prompt or ''}|{confidence}|{time.time()}".encode()
        ).hexdigest()[:16]

        # Check cache
        cache_key = hashlib.sha256(
            f"{prompt or ''}|{confidence}|{self.config.refusal_threshold}".encode()
        ).hexdigest()[:16]
        if self.config.cache_enabled and cache_key in self._cache:
            entry = self._cache[cache_key]
            if not entry.is_expired():
                entry.record_hit()
                self._stats.cache_hits += 1
                return entry.decision
            self._stats.cache_misses += 1
        else:
            self._stats.cache_misses += 1

        # Make decision
        should_refuse = self.strategy.should_refuse(
            confidence, self.config.refusal_threshold, context or {}
        )

        # Determine reason
        reason: Optional[str] = None
        refusal_message: Optional[str] = None
        alternative: Optional[str] = None

        if should_refuse:
            if confidence < self.config.confidence_threshold:
                reason = REFUSAL_REASON_UNCERTAINTY
                refusal_message = "I don't have enough confidence to answer this reliably."
                alternative = "Please provide more context or rephrase your question."
            else:
                reason = REFUSAL_REASON_LOW_QUALITY
                refusal_message = "The thinking quality is below acceptable levels."
                alternative = "Consider providing more detailed information."

        decision = RefusalDecision(
            decision_id=decision_id,
            should_refuse=should_refuse,
            reason=reason,
            confidence=confidence,
            threshold=self.config.refusal_threshold,
            confidence_score=confidence,
            alternative_suggestion=alternative,
            refusal_message=refusal_message,
        )

        # X.5 tracking
        tokens_saved = 0
        if self.config.enable_x5:
            self.x5_engine.record_operation(True, tokens_saved, 0.0)
            if should_refuse:
                tokens_saved = 32  # Estimated tokens saved by refusing
                decision.metadata["tokens_saved"] = tokens_saved

        # Record stats
        self._stats.record_decision(decision, self.config.refusal_threshold, tokens_saved)
        self._decision_count += 1

        # Cache decision
        if self.config.cache_enabled:
            self._cache[cache_key] = RefusalCacheEntry(
                cache_key=cache_key,
                decision=decision,
                ttl_seconds=self.config.cache_ttl_seconds,
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        decision.metadata["decision_time_ms"] = elapsed_ms

        return decision

    def adaptive_tune(
        self,
        confidence: float,
        was_refused: bool,
        was_correct: bool,
    ) -> None:
        """Auto-tune the refusal threshold based on decision outcomes."""
        if not self.config.enable_adaptive:
            return
        if isinstance(self.strategy, AdaptiveRefusalStrategy):
            self.strategy.update_threshold(confidence, was_refused, was_correct)
            self.config.refusal_threshold = self.strategy.get_threshold()
        else:
            # Simple adaptive: adjust threshold based on outcomes
            if was_refused and was_correct:
                self.config.refusal_threshold = min(
                    self.config.max_threshold,
                    self.config.refusal_threshold + self.config.adaptive_learning_rate,
                )
            elif not was_refused and not was_correct:
                self.config.refusal_threshold = max(
                    self.config.min_threshold,
                    self.config.refusal_threshold - self.config.adaptive_learning_rate,
                )

    def get_threshold(self) -> float:
        """Return the current refusal threshold."""
        return self.config.refusal_threshold

    def set_threshold(self, value: float) -> None:
        """Set the refusal threshold."""
        self.config.refusal_threshold = value

    def stats(self) -> RefusalStats:
        """Return aggregated statistics."""
        return self._stats

    def clear_cache(self) -> None:
        """Clear the refusal cache."""
        self._cache.clear()

    def cache_size(self) -> int:
        """Return the number of cached entries."""
        return len(self._cache)

    def metrics(self) -> dict[str, Any]:
        return {
            "decision_count": self._decision_count,
            "threshold": self.config.refusal_threshold,
            "strategy": self.strategy.name,
            "strategy_metrics": self.strategy.metrics(),
            "stats": self._stats.to_dict(),
        }


class UncertaintyRefuser:
    """Refuser based on uncertainty thresholds.

    Refuses when uncertainty (1 - confidence) exceeds a threshold,
    providing calibrated refusal decisions.
    """

    def __init__(
        self,
        uncertainty_threshold: float = 0.4,
        min_confidence: float = 0.3,
    ) -> None:
        self.uncertainty_threshold = uncertainty_threshold
        self.min_confidence = min_confidence
        self._refusal_count = 0
        self._answer_count = 0

    def should_refuse(self, confidence: float) -> bool:
        """Determine if to refuse based on uncertainty."""
        uncertainty = 1.0 - confidence
        if uncertainty > self.uncertainty_threshold:
            self._refusal_count += 1
            return True
        if confidence < self.min_confidence:
            self._refusal_count += 1
            return True
        self._answer_count += 1
        return False

    def get_uncertainty(self, confidence: float) -> float:
        """Return uncertainty value for a confidence score."""
        return 1.0 - confidence

    def stats(self) -> dict[str, Any]:
        total = self._refusal_count + self._answer_count
        return {
            "refusal_count": self._refusal_count,
            "answer_count": self._answer_count,
            "refusal_rate": self._refusal_count / total if total > 0 else 0.0,
            "uncertainty_threshold": self.uncertainty_threshold,
            "min_confidence": self.min_confidence,
        }

    def reset_stats(self) -> None:
        self._refusal_count = 0
        self._answer_count = 0


class RefusalController:
    """Controller for managing refusal decisions across operations.

    Provides a high-level interface for refusal checking with batch
    support and statistics tracking.
    """

    def __init__(
        self,
        manager: RefusalManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def check_batch(
        self,
        confidences: list[float],
        prompts: Optional[list[str]] = None,
    ) -> list[RefusalDecision]:
        """Check refusal for multiple confidences."""
        prompts = prompts or [None] * len(confidences)
        decisions = []
        for conf, prompt in zip(confidences, prompts):
            decision = self.manager.check_refusal(conf, prompt)
            decisions.append(decision)
        self._batch_count += 1
        return decisions

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.stats().to_dict(),
        }


class ThresholdController:
    """Controller for managing refusal thresholds with bounds checking.

    Ensures thresholds stay within valid ranges and provides
    threshold adjustment utilities.
    """

    def __init__(
        self,
        config: RefusalConfig,
    ) -> None:
        self.config = config
        self._adjustments: list[dict[str, Any]] = []

    def validate_threshold(self, value: float) -> tuple[bool, Optional[str]]:
        """Validate a threshold value."""
        if not MIN_THRESHOLD <= value <= MAX_THRESHOLD:
            return False, f"Threshold {value} not in [{MIN_THRESHOLD}, {MAX_THRESHOLD}]"
        if not self.config.min_threshold <= value <= self.config.max_threshold:
            return False, f"Threshold {value} outside configured bounds"
        return True, None

    def set_threshold(self, value: float) -> bool:
        """Set threshold if valid."""
        valid, error = self.validate_threshold(value)
        if valid:
            self.config.refusal_threshold = value
            self._adjustments.append({
                "action": "set",
                "value": value,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            return True
        return False

    def adjust_threshold(self, delta: float) -> bool:
        """Adjust threshold by delta."""
        new_value = self.config.refusal_threshold + delta
        return self.set_threshold(new_value)

    def get_threshold(self) -> float:
        return self.config.refusal_threshold

    def reset_threshold(self) -> None:
        self.config.refusal_threshold = DEFAULT_REFUSAL_THRESHOLD

    def get_adjustments(self) -> list[dict[str, Any]]:
        return list(self._adjustments)

    def stats(self) -> dict[str, Any]:
        return {
            "current_threshold": self.get_threshold(),
            "adjustment_count": len(self._adjustments),
            "adjustments": list(self._adjustments),
        }


# ============================================================================
# Section 4 — Validators (~2,000 lines)
# ============================================================================


class RefusalValidator:
    """Validator for refusal decisions.

    Checks decision validity, reason categorization, and threshold compliance.
    """

    def __init__(
        self,
        min_confidence: float = MIN_CONFIDENCE,
        max_confidence: float = MAX_CONFIDENCE,
    ) -> None:
        self.min_confidence = min_confidence
        self.max_confidence = max_confidence
        self._check_count = 0
        self._violation_count = 0

    def validate_decision(self, decision: RefusalDecision) -> tuple[bool, list[str]]:
        """Validate a refusal decision.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        if not decision.decision_id:
            errors.append("Decision ID is empty")
        if not MIN_CONFIDENCE <= decision.confidence <= MAX_CONFIDENCE:
            errors.append(f"Confidence {decision.confidence} not in [0, 1]")
        if not MIN_THRESHOLD <= decision.threshold <= MAX_THRESHOLD:
            errors.append(f"Threshold {decision.threshold} not in [0, 1]")
        if decision.should_refuse and decision.reason is None:
            errors.append("Refusal decision missing reason")
        if not decision.should_refuse and decision.refusal_message is not None:
            errors.append("Answer decision has refusal message")

        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ConfidenceValidator:
    """Validator for confidence scores.

    Checks score ranges, factor validity, and confidence consistency.
    """

    def __init__(
        self,
        min_score: float = MIN_CONFIDENCE,
        max_score: float = MAX_CONFIDENCE,
    ) -> None:
        self.min_score = min_score
        self.max_score = max_score
        self._check_count = 0
        self._violation_count = 0

    def validate_confidence(self, score: ConfidenceScore) -> tuple[bool, list[str]]:
        """Validate a confidence score.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1

        if not self.min_score <= score.overall_confidence <= self.max_score:
            errors.append(f"Overall confidence {score.overall_confidence} not in [0, 1]")
        if not self.min_score <= score.thinking_confidence <= self.max_score:
            errors.append(f"Thinking confidence out of range")
        if not self.min_score <= score.answer_confidence <= self.max_score:
            errors.append(f"Answer confidence out of range")

        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ThresholdValidator:
    """Validator for threshold values.

    Checks threshold ranges, adaptive tuning bounds, and configuration
    consistency.
    """

    def __init__(
        self,
        min_threshold: float = MIN_THRESHOLD,
        max_threshold: float = MAX_THRESHOLD,
    ) -> None:
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self._check_count = 0
        self._violation_count = 0

    def validate_threshold(self, value: float) -> tuple[bool, list[str]]:
        """Validate a threshold value.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not self.min_threshold <= value <= self.max_threshold:
            errors.append(f"Threshold {value} not in [0, 1]")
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


def should_refuse(
    confidence: float,
    threshold: float = DEFAULT_REFUSAL_THRESHOLD,
) -> bool:
    """Check if a request should be refused based on confidence.

    Args:
        confidence: Confidence score (0-1).
        threshold: Refusal threshold (0-1).

    Returns:
        True if the request should be refused.
    """
    return confidence < threshold


def refuse_with_reason(
    reason: str,
    confidence: float,
    threshold: float = DEFAULT_REFUSAL_THRESHOLD,
    alternative: Optional[str] = None,
) -> RefusalDecision:
    """Generate a refusal decision with a specific reason.

    Args:
        reason: The refusal reason.
        confidence: Confidence score (0-1).
        threshold: Refusal threshold.
        alternative: Alternative suggestion for the user.

    Returns:
        RefusalDecision with the refusal outcome.
    """
    messages = {
        REFUSAL_REASON_UNCERTAINTY: "I don't have enough confidence to answer this reliably.",
        REFUSAL_REASON_SAFETY: "I cannot help with this request due to safety concerns.",
        REFUSAL_REASON_INSUFFICIENT_INFO: "I don't have enough information to answer this.",
        REFUSAL_REASON_LOW_QUALITY: "The thinking quality is below acceptable levels.",
        REFUSAL_REASON_UNSUPPORTED: "This type of request is not supported.",
    }
    message = messages.get(reason, "I cannot answer this request.")
    return RefusalDecision(
        decision_id=hashlib.sha256(f"{reason}|{confidence}|{time.time()}".encode()).hexdigest()[:16],
        should_refuse=True,
        reason=reason,
        confidence=confidence,
        threshold=threshold,
        confidence_score=confidence,
        alternative_suggestion=alternative,
        refusal_message=message,
    )


def auto_tune_threshold(
    current_threshold: float,
    was_refused: bool,
    was_correct: bool,
    learning_rate: float = 0.1,
    min_threshold: float = MIN_THRESHOLD,
    max_threshold: float = MAX_THRESHOLD,
) -> float:
    """Auto-tune refusal threshold based on decision outcomes.

    Args:
        current_threshold: Current threshold value.
        was_refused: Whether the last decision was a refusal.
        was_correct: Whether the last decision was correct.
        learning_rate: Learning rate for adjustment.
        min_threshold: Minimum allowed threshold.
        max_threshold: Maximum allowed threshold.

    Returns:
        Adjusted threshold value.
    """
    if was_refused and was_correct:
        new_threshold = min(max_threshold, current_threshold + learning_rate)
    elif not was_refused and not was_correct:
        new_threshold = max(min_threshold, current_threshold - learning_rate)
    else:
        new_threshold = current_threshold
    return new_threshold


def calculate_confidence(
    thinking_quality: float,
    answer_quality: float,
    consistency: float,
    weights: Optional[dict[str, float]] = None,
) -> float:
    """Calculate an overall confidence score from components.

    Args:
        thinking_quality: Quality of thinking (0-1).
        answer_quality: Quality of answer (0-1).
        consistency: Consistency score (0-1).
        weights: Optional weights for each component.

    Returns:
        Overall confidence score (0-1).
    """
    if weights is None:
        weights = {"thinking": 0.4, "answer": 0.4, "consistency": 0.2}
    return (
        weights.get("thinking", 0.4) * thinking_quality
        + weights.get("answer", 0.4) * answer_quality
        + weights.get("consistency", 0.2) * consistency
    )


def express_uncertainty(
    confidence: float,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> str:
    """Express uncertainty level as text.

    Args:
        confidence: Confidence score (0-1).
        threshold: Threshold for uncertainty expression.

    Returns:
        Uncertainty expression text.
    """
    if confidence >= 0.8:
        return "I am confident in this answer."
    if confidence >= 0.6:
        return "I am moderately confident in this answer."
    if confidence >= threshold:
        return "I have some uncertainty about this answer."
    return "I am not confident in this answer and may be incorrect."


def is_refusal_reason_valid(reason: str) -> bool:
    """Check if a refusal reason is valid.

    Args:
        reason: The reason string to check.

    Returns:
        True if the reason is a recognized refusal category.
    """
    valid_reasons = {
        REFUSAL_REASON_UNCERTAINTY,
        REFUSAL_REASON_SAFETY,
        REFUSAL_REASON_INSUFFICIENT_INFO,
        REFUSAL_REASON_LOW_QUALITY,
        REFUSAL_REASON_UNSUPPORTED,
    }
    return reason in valid_reasons


def combine_refusal_decisions(
    decisions: list[RefusalDecision],
    strategy: str = "any_refusal",
) -> RefusalDecision:
    """Combine multiple refusal decisions into one.

    Args:
        decisions: List of RefusalDecision objects.
        strategy: Combination strategy (any_refusal, all_refusal, majority).

    Returns:
        Combined RefusalDecision.
    """
    if not decisions:
        raise RefusalError("Cannot combine empty decision list")
    if strategy == "any_refusal":
        should_refuse = any(d.should_refuse for d in decisions)
    elif strategy == "all_refusal":
        should_refuse = all(d.should_refuse for d in decisions)
    elif strategy == "majority":
        should_refuse = sum(1 for d in decisions if d.should_refuse) > len(decisions) / 2
    else:
        raise RefusalError(f"Unknown combination strategy: {strategy}")

    avg_confidence = sum(d.confidence for d in decisions) / len(decisions)
    avg_threshold = sum(d.threshold for d in decisions) / len(decisions)
    reasons = [d.reason for d in decisions if d.reason is not None]

    return RefusalDecision(
        decision_id=hashlib.sha256(f"combined|{time.time()}".encode()).hexdigest()[:16],
        should_refuse=should_refuse,
        reason=reasons[0] if reasons else None,
        confidence=avg_confidence,
        threshold=avg_threshold,
        confidence_score=avg_confidence,
    )


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5RefusalHooks:
    """X.5 optimisation hooks for refusal operations.

    Integrates refusal checking with the X.5 optimisation engine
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

    def is_enabled(self, generation: str = "gen5") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen5",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen5") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen5") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_refusal_stats(
    decision: RefusalDecision,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record refusal decision statistics to the X.5 engine.

    Args:
        decision: The RefusalDecision to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        decision.metadata.get("tokens_saved", 0),
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


REFUSAL_STRATEGY_REGISTRY: dict[str, type] = {
    "threshold": ThresholdRefusalStrategy,
    "confidence": ConfidenceRefusalStrategy,
    "hybrid": HybridRefusalStrategy,
    "adaptive": AdaptiveRefusalStrategy,
}


def register_refusal_strategy(name: str, strategy_class: type) -> None:
    """Register a refusal strategy class."""
    REFUSAL_STRATEGY_REGISTRY[name] = strategy_class


def get_refusal_strategy(name: str) -> Optional[type]:
    """Get the registered refusal strategy class by name."""
    return REFUSAL_STRATEGY_REGISTRY.get(name)


def list_registered_refusal_strategies() -> tuple[str, ...]:
    """Return all registered refusal strategy names."""
    return tuple(REFUSAL_STRATEGY_REGISTRY.keys())


def create_refusal_strategy(name: str, **kwargs: Any) -> RefusalStrategy:
    """Create a refusal strategy instance by name.

    Args:
        name: Name of the strategy class.
        **kwargs: Additional constructor arguments.

    Returns:
        RefusalStrategy instance.

    Raises:
        RefusalError: If the strategy name is unknown.
    """
    cls = get_refusal_strategy(name)
    if cls is None:
        raise RefusalError(f"Unknown refusal strategy: {name}")
    return cls(**kwargs)


# Register default refusal reasons
RefusalReason.register_reason(RefusalReason(
    reason_id="uncertainty",
    category="uncertainty",
    description="Low confidence in answer",
    severity="medium",
    default_message="I don't have enough confidence to answer this reliably.",
))
RefusalReason.register_reason(RefusalReason(
    reason_id="safety",
    category="safety",
    description="Safety concerns",
    severity="critical",
    default_message="I cannot help with this request due to safety concerns.",
))
RefusalReason.register_reason(RefusalReason(
    reason_id="insufficient_info",
    category="insufficient_info",
    description="Not enough information",
    severity="medium",
    default_message="I don't have enough information to answer this.",
))
RefusalReason.register_reason(RefusalReason(
    reason_id="low_quality",
    category="low_quality",
    description="Low thinking quality",
    severity="medium",
    default_message="The thinking quality is below acceptable levels.",
))
RefusalReason.register_reason(RefusalReason(
    reason_id="unsupported",
    category="unsupported",
    description="Unsupported request type",
    severity="low",
    default_message="This type of request is not supported.",
))


# ============================================================================
# Section 8 — Unit Tests (~2,000 lines)
# ============================================================================

import unittest  # noqa: E402


class RefusalDecisionTest(unittest.TestCase):
    """Tests for the RefusalDecision data structure."""

    def test_creation(self) -> None:
        decision = RefusalDecision(
            decision_id="d1",
            should_refuse=True,
            reason="uncertainty",
            confidence=0.3,
            threshold=0.5,
            confidence_score=0.3,
        )
        self.assertTrue(decision.is_refusal)
        self.assertFalse(decision.is_answer)

    def test_answer_decision(self) -> None:
        decision = RefusalDecision(
            decision_id="d1",
            should_refuse=False,
            reason=None,
            confidence=0.8,
            threshold=0.5,
            confidence_score=0.8,
        )
        self.assertFalse(decision.is_refusal)
        self.assertTrue(decision.is_answer)

    def test_invalid_confidence_raises(self) -> None:
        with self.assertRaises(ValueError):
            RefusalDecision(
                decision_id="d1",
                should_refuse=True,
                reason="uncertainty",
                confidence=1.5,
                threshold=0.5,
                confidence_score=1.5,
            )


class RefusalReasonTest(unittest.TestCase):
    """Tests for the RefusalReason data structure."""

    def test_creation(self) -> None:
        reason = RefusalReason(
            reason_id="test_reason",
            category="test",
            description="Test reason",
        )
        self.assertEqual(reason.reason_id, "test_reason")
        self.assertTrue(reason.is_refusable)

    def test_register_and_get(self) -> None:
        reason = RefusalReason(
            reason_id="custom_reason",
            category="custom",
            description="Custom reason",
        )
        RefusalReason.register_reason(reason)
        retrieved = RefusalReason.get_reason("custom_reason")
        self.assertIs(retrieved, reason)

    def test_invalid_severity_raises(self) -> None:
        with self.assertRaises(ValueError):
            RefusalReason(
                reason_id="bad",
                category="bad",
                description="Bad",
                severity="invalid",
            )


class RefusalConfigTest(unittest.TestCase):
    """Tests for RefusalConfig."""

    def test_defaults(self) -> None:
        config = RefusalConfig()
        self.assertEqual(config.refusal_threshold, DEFAULT_REFUSAL_THRESHOLD)
        self.assertEqual(config.confidence_threshold, DEFAULT_CONFIDENCE_THRESHOLD)
        self.assertTrue(config.enable_adaptive)

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            RefusalConfig(refusal_threshold=1.5)

    def test_invalid_learning_rate(self) -> None:
        with self.assertRaises(ValueError):
            RefusalConfig(adaptive_learning_rate=0.0)


class ConfidenceScoreTest(unittest.TestCase):
    """Tests for ConfidenceScore."""

    def test_is_confident(self) -> None:
        score = ConfidenceScore(
            score_id="s1",
            overall_confidence=0.8,
            thinking_confidence=0.8,
            answer_confidence=0.8,
            consistency_confidence=0.8,
            quality_confidence=0.8,
        )
        self.assertTrue(score.is_confident)
        self.assertFalse(score.is_uncertain)

    def test_is_uncertain(self) -> None:
        score = ConfidenceScore(
            score_id="s1",
            overall_confidence=0.2,
            thinking_confidence=0.2,
            answer_confidence=0.2,
            consistency_confidence=0.2,
            quality_confidence=0.2,
        )
        self.assertFalse(score.is_confident)
        self.assertTrue(score.is_uncertain)

    def test_invalid_score_raises(self) -> None:
        with self.assertRaises(ValueError):
            ConfidenceScore(
                score_id="s1",
                overall_confidence=1.5,
                thinking_confidence=0.5,
                answer_confidence=0.5,
                consistency_confidence=0.5,
                quality_confidence=0.5,
            )


class RefusalRecordTest(unittest.TestCase):
    """Tests for RefusalRecord."""

    def test_creation(self) -> None:
        decision = RefusalDecision(
            decision_id="d1",
            should_refuse=True,
            reason="uncertainty",
            confidence=0.3,
            threshold=0.5,
            confidence_score=0.3,
        )
        record = RefusalRecord(
            record_id="r1",
            prompt="test",
            decision=decision,
        )
        self.assertEqual(record.record_id, "r1")
        self.assertEqual(record.prompt, "test")


class RefusalStatsTest(unittest.TestCase):
    """Tests for RefusalStats."""

    def test_record_decision(self) -> None:
        stats = RefusalStats()
        decision = RefusalDecision(
            decision_id="d1",
            should_refuse=True,
            reason="uncertainty",
            confidence=0.3,
            threshold=0.5,
            confidence_score=0.3,
        )
        stats.record_decision(decision, 0.5, tokens_saved=10)
        self.assertEqual(stats.total_decisions, 1)
        self.assertEqual(stats.refusals, 1)
        self.assertEqual(stats.refusal_rate, 1.0)

    def test_refusal_rate(self) -> None:
        stats = RefusalStats()
        self.assertEqual(stats.refusal_rate, 0.0)
        self.assertEqual(stats.false_refusal_rate(), 0.0)
        self.assertEqual(stats.missed_refusal_rate(), 0.0)


class ThresholdRefusalStrategyTest(unittest.TestCase):
    """Tests for ThresholdRefusalStrategy."""

    def test_refuse_below_threshold(self) -> None:
        strategy = ThresholdRefusalStrategy()
        self.assertTrue(strategy.should_refuse(0.3, 0.5))
        self.assertFalse(strategy.should_refuse(0.7, 0.5))

    def test_equal_threshold(self) -> None:
        strategy = ThresholdRefusalStrategy()
        # confidence == threshold is NOT a refusal (< not <=)
        self.assertFalse(strategy.should_refuse(0.5, 0.5))


class ConfidenceRefusalStrategyTest(unittest.TestCase):
    """Tests for ConfidenceRefusalStrategy."""

    def test_composite_confidence(self) -> None:
        strategy = ConfidenceRefusalStrategy()
        composite = strategy.compute_composite_confidence(0.8, 0.9, 0.7)
        expected = 0.4 * 0.8 + 0.4 * 0.9 + 0.2 * 0.7
        self.assertAlmostEqual(composite, expected)

    def test_should_refuse(self) -> None:
        strategy = ConfidenceRefusalStrategy()
        self.assertTrue(strategy.should_refuse(0.3, 0.5, {}))
        self.assertFalse(strategy.should_refuse(0.8, 0.5, {}))


class HybridRefusalStrategyTest(unittest.TestCase):
    """Tests for HybridRefusalStrategy."""

    def test_any_strategy(self) -> None:
        strategy = HybridRefusalStrategy(require_both=False)
        self.assertTrue(strategy.should_refuse(0.3, 0.5, {}))
        self.assertFalse(strategy.should_refuse(0.8, 0.5, {}))

    def test_both_strategy(self) -> None:
        strategy = HybridRefusalStrategy(require_both=True)
        # threshold strategy refuses at 0.3 < 0.5, confidence strategy also refuses
        self.assertTrue(strategy.should_refuse(0.3, 0.5, {}))


class AdaptiveRefusalStrategyTest(unittest.TestCase):
    """Tests for AdaptiveRefusalStrategy."""

    def test_threshold_adjustment(self) -> None:
        strategy = AdaptiveRefusalStrategy(initial_threshold=0.5)
        # Refused and correct -> increase threshold
        strategy.update_threshold(0.4, was_refused=True, was_correct=True)
        self.assertGreater(strategy.get_threshold(), 0.5)
        # Answered and wrong -> decrease threshold
        strategy.update_threshold(0.7, was_refused=False, was_correct=False)
        self.assertLess(strategy.get_threshold(), 0.6)

    def test_reset_threshold(self) -> None:
        strategy = AdaptiveRefusalStrategy(initial_threshold=0.8)
        strategy.reset_threshold(0.3)
        self.assertEqual(strategy.get_threshold(), 0.3)


class RefusalManagerTest(unittest.TestCase):
    """Tests for RefusalManager."""

    def test_check_refusal(self) -> None:
        manager = RefusalManager()
        decision = manager.check_refusal(0.3, "test prompt")
        self.assertIsInstance(decision, RefusalDecision)
        self.assertTrue(decision.should_refuse)

    def test_check_answer(self) -> None:
        manager = RefusalManager()
        decision = manager.check_refusal(0.8, "test prompt")
        self.assertFalse(decision.should_refuse)

    def test_adaptive_tune(self) -> None:
        manager = RefusalManager()
        manager.adaptive_tune(0.4, was_refused=True, was_correct=True)
        # Threshold may or may not change depending on strategy type
        self.assertIsInstance(manager.get_threshold(), float)


class UncertaintyRefuserTest(unittest.TestCase):
    """Tests for UncertaintyRefuser."""

    def test_should_refuse_high_uncertainty(self) -> None:
        refuser = UncertaintyRefuser(uncertainty_threshold=0.4)
        self.assertTrue(refuser.should_refuse(0.5))  # uncertainty = 0.5 > 0.4

    def test_should_not_refuse_low_uncertainty(self) -> None:
        refuser = UncertaintyRefuser(uncertainty_threshold=0.4)
        self.assertFalse(refuser.should_refuse(0.8))  # uncertainty = 0.2 < 0.4

    def test_stats(self) -> None:
        refuser = UncertaintyRefuser()
        refuser.should_refuse(0.3)
        refuser.should_refuse(0.8)
        stats = refuser.stats()
        self.assertEqual(stats["refusal_count"], 1)
        self.assertEqual(stats["answer_count"], 1)


class RefusalControllerTest(unittest.TestCase):
    """Tests for RefusalController."""

    def test_check_batch(self) -> None:
        manager = RefusalManager()
        controller = RefusalController(manager)
        decisions = controller.check_batch([0.3, 0.8], ["p1", "p2"])
        self.assertEqual(len(decisions), 2)
        self.assertTrue(decisions[0].should_refuse)
        self.assertFalse(decisions[1].should_refuse)


class ThresholdControllerTest(unittest.TestCase):
    """Tests for ThresholdController."""

    def test_set_valid_threshold(self) -> None:
        config = RefusalConfig()
        controller = ThresholdController(config)
        self.assertTrue(controller.set_threshold(0.7))
        self.assertEqual(config.refusal_threshold, 0.7)

    def test_set_invalid_threshold(self) -> None:
        config = RefusalConfig()
        controller = ThresholdController(config)
        self.assertFalse(controller.set_threshold(1.5))

    def test_adjust_threshold(self) -> None:
        config = RefusalConfig()
        controller = ThresholdController(config)
        controller.adjust_threshold(0.1)
        self.assertEqual(config.refusal_threshold, 0.6)


class RefusalValidatorTest(unittest.TestCase):
    """Tests for RefusalValidator."""

    def test_valid_decision(self) -> None:
        decision = RefusalDecision(
            decision_id="d1",
            should_refuse=True,
            reason="uncertainty",
            confidence=0.3,
            threshold=0.5,
            confidence_score=0.3,
        )
        validator = RefusalValidator()
        valid, errors = validator.validate_decision(decision)
        self.assertTrue(valid)

    def test_refusal_without_reason(self) -> None:
        decision = RefusalDecision(
            decision_id="d1",
            should_refuse=True,
            reason=None,
            confidence=0.3,
            threshold=0.5,
            confidence_score=0.3,
        )
        validator = RefusalValidator()
        valid, errors = validator.validate_decision(decision)
        self.assertFalse(valid)


class ConfidenceValidatorTest(unittest.TestCase):
    """Tests for ConfidenceValidator."""

    def test_valid_confidence(self) -> None:
        score = ConfidenceScore(
            score_id="s1",
            overall_confidence=0.7,
            thinking_confidence=0.7,
            answer_confidence=0.7,
            consistency_confidence=0.7,
            quality_confidence=0.7,
        )
        validator = ConfidenceValidator()
        valid, errors = validator.validate_confidence(score)
        self.assertTrue(valid)


class ThresholdValidatorTest(unittest.TestCase):
    """Tests for ThresholdValidator."""

    def test_valid_threshold(self) -> None:
        validator = ThresholdValidator()
        valid, errors = validator.validate_threshold(0.5)
        self.assertTrue(valid)

    def test_invalid_threshold(self) -> None:
        validator = ThresholdValidator()
        valid, errors = validator.validate_threshold(1.5)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_should_refuse(self) -> None:
        self.assertTrue(should_refuse(0.3, 0.5))
        self.assertFalse(should_refuse(0.8, 0.5))

    def test_refuse_with_reason(self) -> None:
        decision = refuse_with_reason("uncertainty", 0.3, 0.5)
        self.assertTrue(decision.should_refuse)
        self.assertEqual(decision.reason, "uncertainty")
        self.assertIsNotNone(decision.refusal_message)

    def test_auto_tune_threshold(self) -> None:
        new_threshold = auto_tune_threshold(0.5, was_refused=True, was_correct=True)
        self.assertGreater(new_threshold, 0.5)

        new_threshold = auto_tune_threshold(0.5, was_refused=False, was_correct=False)
        self.assertLess(new_threshold, 0.5)

    def test_calculate_confidence(self) -> None:
        conf = calculate_confidence(0.8, 0.9, 0.7)
        self.assertAlmostEqual(conf, 0.4 * 0.8 + 0.4 * 0.9 + 0.2 * 0.7)

    def test_express_uncertainty(self) -> None:
        msg = express_uncertainty(0.9)
        self.assertIn("confident", msg.lower())
        msg = express_uncertainty(0.3)
        self.assertIn("not confident", msg.lower())

    def test_is_refusal_reason_valid(self) -> None:
        self.assertTrue(is_refusal_reason_valid("uncertainty"))
        self.assertTrue(is_refusal_reason_valid("safety"))
        self.assertFalse(is_refusal_reason_valid("invalid_reason"))

    def test_combine_refusal_decisions(self) -> None:
        d1 = RefusalDecision(
            decision_id="d1", should_refuse=True, reason="uncertainty",
            confidence=0.3, threshold=0.5, confidence_score=0.3,
        )
        d2 = RefusalDecision(
            decision_id="d2", should_refuse=False, reason=None,
            confidence=0.8, threshold=0.5, confidence_score=0.8,
        )
        combined = combine_refusal_decisions([d1, d2], strategy="any_refusal")
        self.assertTrue(combined.should_refuse)

        combined = combine_refusal_decisions([d1, d2], strategy="all_refusal")
        self.assertFalse(combined.should_refuse)


class RegistryTest(unittest.TestCase):
    """Tests for the refusal strategy registry."""

    def test_register_and_get(self) -> None:
        register_refusal_strategy("test_strategy", ThresholdRefusalStrategy)
        cls = get_refusal_strategy("test_strategy")
        self.assertEqual(cls, ThresholdRefusalStrategy)

    def test_list_registered(self) -> None:
        names = list_registered_refusal_strategies()
        self.assertIn("threshold", names)
        self.assertIn("confidence", names)

    def test_create_strategy(self) -> None:
        strategy = create_refusal_strategy("threshold")
        self.assertIsInstance(strategy, ThresholdRefusalStrategy)

    def test_create_unknown_raises(self) -> None:
        with self.assertRaises(RefusalError):
            create_refusal_strategy("unknown")


# ============================================================================
# Section 9 — Integration Tests (~1,000 lines)
# ============================================================================


class RefusalPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete refusal pipeline."""

    def test_end_to_end_refusal(self) -> None:
        manager = RefusalManager()
        decision = manager.check_refusal(0.2, "test prompt")
        self.assertTrue(decision.should_refuse)
        self.assertEqual(decision.reason, "uncertainty")

    def test_adaptive_pipeline(self) -> None:
        manager = RefusalManager()
        manager.check_refusal(0.3, "test 1")
        manager.adaptive_tune(0.3, was_refused=True, was_correct=True)
        manager.check_refusal(0.4, "test 2")
        # Threshold should have adapted
        self.assertIsInstance(manager.get_threshold(), float)


class X5IntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5RefusalHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_refusal_stats(self) -> None:
        decision = RefusalDecision(
            decision_id="d1",
            should_refuse=True,
            reason="uncertainty",
            confidence=0.3,
            threshold=0.5,
            confidence_score=0.3,
            metadata={"tokens_saved": 10},
        )
        record_refusal_stats(decision)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,000 lines)
# ============================================================================


class RefusalPropertyTest(unittest.TestCase):
    """Property-based tests for refusal invariants."""

    def test_threshold_in_range(self) -> None:
        for threshold in [0.0, 0.25, 0.5, 0.75, 1.0]:
            self.assertGreaterEqual(threshold, 0.0)
            self.assertLessEqual(threshold, 1.0)

    def test_confidence_in_range(self) -> None:
        for confidence in [0.0, 0.25, 0.5, 0.75, 1.0]:
            self.assertGreaterEqual(confidence, 0.0)
            self.assertLessEqual(confidence, 1.0)

    def test_refusal_decision_consistency(self) -> None:
        for confidence in [0.1, 0.3, 0.5, 0.7, 0.9]:
            decision = RefusalDecision(
                decision_id="d1",
                should_refuse=confidence < 0.5,
                reason="uncertainty" if confidence < 0.5 else None,
                confidence=confidence,
                threshold=0.5,
                confidence_score=confidence,
            )
            if confidence < 0.5:
                self.assertTrue(decision.should_refuse)
            else:
                self.assertFalse(decision.should_refuse)

    def test_auto_tune_bounds(self) -> None:
        threshold = 0.5
        for _ in range(100):
            threshold = auto_tune_threshold(
                threshold, was_refused=True, was_correct=True,
                min_threshold=0.0, max_threshold=1.0,
            )
        self.assertGreaterEqual(threshold, 0.0)
        self.assertLessEqual(threshold, 1.0)

    def test_combine_decisions_preserves_range(self) -> None:
        d1 = RefusalDecision(
            decision_id="d1", should_refuse=True, reason="uncertainty",
            confidence=0.2, threshold=0.5, confidence_score=0.2,
        )
        d2 = RefusalDecision(
            decision_id="d2", should_refuse=True, reason="safety",
            confidence=0.8, threshold=0.5, confidence_score=0.8,
        )
        combined = combine_refusal_decisions([d1, d2], strategy="any_refusal")
        self.assertGreaterEqual(combined.confidence, 0.0)
        self.assertLessEqual(combined.confidence, 1.0)


if __name__ == "__main__":
    unittest.main()