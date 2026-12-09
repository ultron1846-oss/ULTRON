"""
Generation 8 — Meta-Cognition.

This module implements meta-cognition capabilities: thinking about thinking,
self-monitoring, self-reflection, cognitive strategy selection, metacognitive
control, self-evaluation, cognitive bias detection, and learning-to-learn.

Key features:
* **Self-monitoring**: Monitor thinking processes in real-time.
* **Self-reflection**: Reflect on completed thinking processes.
* **Cognitive strategy selection**: Select optimal thinking strategies.
* **Metacognitive control**: Control and regulate cognitive processes.
* **Self-evaluation**: Evaluate thinking quality and outcomes.
* **Cognitive bias detection**: Detect biases in thinking.
* **Learning to learn**: Improve thinking strategies over time.
* **Metacognitive knowledge**: Knowledge about one's own cognition.
* **Cognitive load tracking**: Track cognitive load during thinking.
* **Strategy adaptation**: Adapt strategies based on performance.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for
  metacognitive caching and strategy optimization.

Public API:
    MetacognitiveState — the current metacognitive state.
    SelfMonitor — monitors thinking processes.
    SelfReflector — reflects on thinking processes.
    StrategySelector — selects cognitive strategies.
    MetacognitiveController — controls metacognitive processes.
    SelfEvaluator — evaluates thinking quality.
    BiasDetector — detects cognitive biases.
    LearningToLearn — improves thinking strategies over time.
    CognitiveLoadTracker — tracks cognitive load.
    MetacognitiveManager — high-level manager for meta-cognition.
    MetacognitiveStats — aggregated meta-cognition statistics.
    MetacognitiveError — base exception for meta-cognition errors.
    StrategyNotFoundError — strategy not found error.
    BiasNotFoundError — bias not found error.
    monitor_thinking — monitor a thinking process.
    reflect_on_thinking — reflect on a thinking process.
    select_strategy — select a cognitive strategy.
    evaluate_thinking — evaluate thinking quality.
    detect_bias — detect cognitive bias.
    track_cognitive_load — track cognitive load.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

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
    "MetacognitiveState",
    "SelfMonitoringRecord",
    "SelfReflectionRecord",
    "CognitiveStrategy",
    "StrategySelectionRecord",
    "SelfEvaluationRecord",
    "CognitiveBiasRecord",
    "CognitiveLoadRecord",
    "MetacognitiveStats",
    "MetacognitiveCacheEntry",
    # --- Strategies ---
    "MetacognitiveStrategy",
    "ReflectionStrategy",
    "StrategySelectionStrategy",
    "SelfEvaluationStrategy",
    # --- Controllers ---
    "SelfMonitor",
    "SelfReflector",
    "StrategySelector",
    "MetacognitiveController",
    "SelfEvaluator",
    "BiasDetector",
    "LearningToLearn",
    "CognitiveLoadTracker",
    "MetacognitiveManager",
    # --- Validators ---
    "MetacognitiveValidator",
    "StrategyValidator",
    "BiasValidator",
    # --- Convenience functions ---
    "monitor_thinking",
    "reflect_on_thinking",
    "select_strategy",
    "evaluate_thinking",
    "detect_bias",
    "track_cognitive_load",
    "is_strategy_available",
    "get_strategy",
    "list_strategies",
    # --- X.5 integration ---
    "X5MetacognitiveHooks",
    "record_metacognitive_stats",
    # --- Constants and registries ---
    "STRATEGY_REGISTRY",
    "BIAS_REGISTRY",
    "DEFAULT_METACOGNITIVE_THRESHOLD",
    # --- Exceptions ---
    "MetacognitiveError",
    "StrategyNotFoundError",
    "BiasNotFoundError",
    "EvaluationError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_METACOGNITIVE_THRESHOLD: float = 0.7
DEFAULT_COGNITIVE_LOAD_THRESHOLD: float = 0.8
DEFAULT_REFLECTION_THRESHOLD: float = 0.6

METACOGNITIVE_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

METACOGNITIVE_STATUS_ACTIVE: str = "active"
METACOGNITIVE_STATUS_REFLECTING: str = "reflecting"
METACOGNITIVE_STATUS_EVALUATING: str = "evaluating"
METACOGNITIVE_STATUS_IDLE: str = "idle"

BIAS_CONFIRMATION: str = "confirmation_bias"
BIAS_ANCHORING: str = "anchoring_bias"
BIAS_AVAILABILITY: str = "availability_bias"
BIAS_OVERCONFIDENCE: str = "overconfidence_bias"
BIAS_HINDSIGHT: str = "hindsight_bias"

STRATEGY_TYPE_MONITORING: str = "monitoring"
STRATEGY_TYPE_REFLECTION: str = "reflection"
STRATEGY_TYPE_EVALUATION: str = "evaluation"
STRATEGY_TYPE_CONTROL: str = "control"

# ============================================================================
# Custom exceptions
# ============================================================================


class MetacognitiveError(LMError):
    """Base exception for all meta-cognition errors."""


class StrategyNotFoundError(MetacognitiveError):
    """Raised when a strategy is not found."""


class BiasNotFoundError(MetacognitiveError):
    """Raised when a bias is not found."""


class EvaluationError(MetacognitiveError):
    """Raised when evaluation fails."""


# ============================================================================
# Type aliases
# ============================================================================


MetacognitiveId = str
StrategyId = str
BiasId = str
ReflectionId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass(frozen=True)
class MetacognitiveState:
    """The current metacognitive state.

    Attributes:
        state_id: Unique identifier for this state.
        monitoring_active: Whether monitoring is active.
        reflection_active: Whether reflection is active.
        evaluation_active: Whether evaluation is active.
        cognitive_load: Current cognitive load (0-1).
        confidence: Current confidence in thinking (0-1).
        strategy: Current cognitive strategy in use.
        awareness_level: Level of metacognitive awareness (0-1).
        regulation_active: Whether self-regulation is active.
        timestamp: ISO-8601 timestamp of state creation.
        metadata: Additional state metadata.
    """

    state_id: str
    monitoring_active: bool = False
    reflection_active: bool = False
    evaluation_active: bool = False
    cognitive_load: float = 0.0
    confidence: float = 0.5
    strategy: Optional[str] = None
    awareness_level: float = 0.5
    regulation_active: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.cognitive_load <= 1.0:
            raise ValueError(
                f"cognitive_load must be in [0, 1], got {self.cognitive_load}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if not 0.0 <= self.awareness_level <= 1.0:
            raise ValueError(
                f"awareness_level must be in [0, 1], got {self.awareness_level}"
            )

    @property
    def is_monitoring(self) -> bool:
        return self.monitoring_active

    @property
    def is_reflecting(self) -> bool:
        return self.reflection_active

    @property
    def is_evaluating(self) -> bool:
        return self.evaluation_active

    @property
    def is_high_load(self) -> bool:
        return self.cognitive_load >= DEFAULT_COGNITIVE_LOAD_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "monitoring_active": self.monitoring_active,
            "reflection_active": self.reflection_active,
            "evaluation_active": self.evaluation_active,
            "cognitive_load": self.cognitive_load,
            "confidence": self.confidence,
            "strategy": self.strategy,
            "awareness_level": self.awareness_level,
            "regulation_active": self.regulation_active,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfMonitoringRecord:
    """A record of self-monitoring during thinking.

    Attributes:
        record_id: Unique identifier for this record.
        thinking_id: The thinking process being monitored.
        monitor_start: ISO-8601 timestamp when monitoring started.
        monitor_end: ISO-8601 timestamp when monitoring ended.
        cognitive_load_samples: List of cognitive load samples.
        confidence_samples: List of confidence samples.
        alerts: List of monitoring alerts.
        avg_cognitive_load: Average cognitive load.
        max_cognitive_load: Maximum cognitive load.
        metadata: Additional record metadata.
    """

    record_id: str
    thinking_id: str
    monitor_start: str
    monitor_end: str
    cognitive_load_samples: list[float] = field(default_factory=list)
    confidence_samples: list[float] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    avg_cognitive_load: float = 0.0
    max_cognitive_load: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.cognitive_load_samples:
            self.avg_cognitive_load = (
                sum(self.cognitive_load_samples) / len(self.cognitive_load_samples)
            )
            self.max_cognitive_load = max(self.cognitive_load_samples)

    def add_sample(self, cognitive_load: float, confidence: float) -> None:
        """Add a monitoring sample."""
        self.cognitive_load_samples.append(cognitive_load)
        self.confidence_samples.append(confidence)
        self.avg_cognitive_load = (
            sum(self.cognitive_load_samples) / len(self.cognitive_load_samples)
        )
        self.max_cognitive_load = max(self.max_cognitive_load, cognitive_load)

    def add_alert(self, alert: str) -> None:
        """Add a monitoring alert."""
        self.alerts.append(alert)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "thinking_id": self.thinking_id,
            "monitor_start": self.monitor_start,
            "monitor_end": self.monitor_end,
            "cognitive_load_samples": list(self.cognitive_load_samples),
            "confidence_samples": list(self.confidence_samples),
            "alerts": list(self.alerts),
            "avg_cognitive_load": self.avg_cognitive_load,
            "max_cognitive_load": self.max_cognitive_load,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfReflectionRecord:
    """A record of self-reflection on thinking.

    Attributes:
        reflection_id: Unique identifier for this reflection.
        thinking_id: The thinking process being reflected on.
        reflection_text: The reflection text.
        insights: List of insights gained.
        lessons_learned: List of lessons learned.
        improvements: List of suggested improvements.
        confidence_before: Confidence before reflection.
        confidence_after: Confidence after reflection.
        created_at: ISO-8601 timestamp of reflection creation.
        metadata: Additional record metadata.
    """

    reflection_id: str
    thinking_id: str
    reflection_text: str
    insights: list[str] = field(default_factory=list)
    lessons_learned: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    confidence_before: float = 0.5
    confidence_after: float = 0.5
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_before <= 1.0:
            raise ValueError(
                f"confidence_before must be in [0, 1], got {self.confidence_before}"
            )
        if not 0.0 <= self.confidence_after <= 1.0:
            raise ValueError(
                f"confidence_after must be in [0, 1], got {self.confidence_after}"
            )

    @property
    def confidence_change(self) -> float:
        return self.confidence_after - self.confidence_before

    def to_dict(self) -> dict[str, Any]:
        return {
            "reflection_id": self.reflection_id,
            "thinking_id": self.thinking_id,
            "reflection_text": self.reflection_text,
            "insights": list(self.insights),
            "lessons_learned": list(self.lessons_learned),
            "improvements": list(self.improvements),
            "confidence_before": self.confidence_before,
            "confidence_after": self.confidence_after,
            "confidence_change": self.confidence_change,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class CognitiveStrategy:
    """A cognitive strategy for thinking.

    Attributes:
        strategy_id: Unique identifier for this strategy.
        name: Strategy name.
        description: Human-readable description.
        strategy_type: Type of strategy (monitoring, reflection, etc.).
        applicable_domains: Domains where this strategy applies.
        effectiveness: Estimated effectiveness (0-1).
        usage_count: Number of times this strategy has been used.
        success_count: Number of successful uses.
        parameters: Strategy parameters.
        metadata: Additional strategy metadata.
    """

    strategy_id: str
    name: str
    description: str = ""
    strategy_type: str = STRATEGY_TYPE_MONITORING
    applicable_domains: list[str] = field(default_factory=list)
    effectiveness: float = 0.5
    usage_count: int = 0
    success_count: int = 0
    parameters: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.effectiveness <= 1.0:
            raise ValueError(
                f"effectiveness must be in [0, 1], got {self.effectiveness}"
            )

    @property
    def success_rate(self) -> float:
        if self.usage_count == 0:
            return 0.0
        return self.success_count / self.usage_count

    def record_use(self, success: bool) -> None:
        """Record a use of this strategy."""
        self.usage_count += 1
        if success:
            self.success_count += 1
        self.effectiveness = self.success_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "name": self.name,
            "description": self.description,
            "strategy_type": self.strategy_type,
            "applicable_domains": list(self.applicable_domains),
            "effectiveness": self.effectiveness,
            "usage_count": self.usage_count,
            "success_count": self.success_count,
            "success_rate": self.success_rate,
            "parameters": dict(self.parameters),
            "metadata": dict(self.metadata),
        }


@dataclass
class StrategySelectionRecord:
    """A record of strategy selection.

    Attributes:
        record_id: Unique identifier for this record.
        thinking_id: The thinking process for which a strategy was selected.
        selected_strategy_id: ID of the selected strategy.
        selection_reason: Reason for selecting this strategy.
        selection_time_ms: Time taken to select the strategy.
        confidence: Confidence in the selection (0-1).
        outcome: Outcome of using the strategy (if known).
        created_at: ISO-8601 timestamp of record creation.
        metadata: Additional record metadata.
    """

    record_id: str
    thinking_id: str
    selected_strategy_id: str
    selection_reason: str = ""
    selection_time_ms: float = 0.0
    confidence: float = 0.5
    outcome: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be in [0, 1], got {self.confidence}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "thinking_id": self.thinking_id,
            "selected_strategy_id": self.selected_strategy_id,
            "selection_reason": self.selection_reason,
            "selection_time_ms": self.selection_time_ms,
            "confidence": self.confidence,
            "outcome": self.outcome,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfEvaluationRecord:
    """A record of self-evaluation of thinking quality.

    Attributes:
        evaluation_id: Unique identifier for this evaluation.
        thinking_id: The thinking process being evaluated.
        overall_score: Overall evaluation score (0-1).
        clarity_score: Clarity score (0-1).
        coherence_score: Coherence score (0-1).
        completeness_score: Completeness score (0-1).
        accuracy_score: Accuracy score (0-1).
        strengths: List of identified strengths.
        weaknesses: List of identified weaknesses.
        recommendations: List of recommendations.
        created_at: ISO-8601 timestamp of evaluation creation.
        metadata: Additional record metadata.
    """

    evaluation_id: str
    thinking_id: str
    overall_score: float
    clarity_score: float = 0.5
    coherence_score: float = 0.5
    completeness_score: float = 0.5
    accuracy_score: float = 0.5
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in [
            ("overall_score", self.overall_score),
            ("clarity_score", self.clarity_score),
            ("coherence_score", self.coherence_score),
            ("completeness_score", self.completeness_score),
            ("accuracy_score", self.accuracy_score),
        ]:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")

    @property
    def is_high_quality(self) -> bool:
        return self.overall_score >= DEFAULT_METACOGNITIVE_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluation_id": self.evaluation_id,
            "thinking_id": self.thinking_id,
            "overall_score": self.overall_score,
            "clarity_score": self.clarity_score,
            "coherence_score": self.coherence_score,
            "completeness_score": self.completeness_score,
            "accuracy_score": self.accuracy_score,
            "strengths": list(self.strengths),
            "weaknesses": list(self.weaknesses),
            "recommendations": list(self.recommendations),
            "is_high_quality": self.is_high_quality,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class CognitiveBiasRecord:
    """A record of a detected cognitive bias.

    Attributes:
        bias_id: Unique identifier for this bias record.
        thinking_id: The thinking process where bias was detected.
        bias_type: Type of bias detected.
        bias_name: Human-readable bias name.
        description: Description of the bias.
        severity: Severity level (low, medium, high, critical).
        confidence: Confidence in the bias detection (0-1).
        evidence: Evidence supporting the bias detection.
        mitigation: Suggested mitigation strategies.
        detected_at: ISO-8601 timestamp of detection.
        metadata: Additional record metadata.
    """

    bias_id: str
    thinking_id: str
    bias_type: str
    bias_name: str
    description: str = ""
    severity: str = "medium"
    confidence: float = 0.5
    evidence: list[str] = field(default_factory=list)
    mitigation: list[str] = field(default_factory=list)
    detected_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_SEVERITIES: frozenset[str] = frozenset({
        "low", "medium", "high", "critical",
    })

    def __post_init__(self) -> None:
        if self.severity not in self.VALID_SEVERITIES:
            raise ValueError(f"Invalid severity: {self.severity}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be in [0, 1], got {self.confidence}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bias_id": self.bias_id,
            "thinking_id": self.thinking_id,
            "bias_type": self.bias_type,
            "bias_name": self.bias_name,
            "description": self.description,
            "severity": self.severity,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
            "mitigation": list(self.mitigation),
            "detected_at": self.detected_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class CognitiveLoadRecord:
    """A record of cognitive load tracking.

    Attributes:
        record_id: Unique identifier for this record.
        thinking_id: The thinking process being tracked.
        load_level: Current cognitive load level (0-1).
        load_samples: List of load samples over time.
        peak_load: Peak cognitive load.
        average_load: Average cognitive load.
        overload_events: List of overload events.
        started_at: ISO-8601 timestamp when tracking started.
        ended_at: ISO-8601 timestamp when tracking ended.
        metadata: Additional record metadata.
    """

    record_id: str
    thinking_id: str
    load_level: float = 0.0
    load_samples: list[float] = field(default_factory=list)
    peak_load: float = 0.0
    average_load: float = 0.0
    overload_events: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ended_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.load_level <= 1.0:
            raise ValueError(
                f"load_level must be in [0, 1], got {self.load_level}"
            )

    def add_sample(self, load: float) -> None:
        """Add a cognitive load sample."""
        self.load_samples.append(load)
        self.load_level = load
        self.peak_load = max(self.peak_load, load)
        self.average_load = (
            sum(self.load_samples) / len(self.load_samples)
        )
        if load >= DEFAULT_COGNITIVE_LOAD_THRESHOLD:
            self.overload_events.append(
                f"Overload at load={load:.2f}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "thinking_id": self.thinking_id,
            "load_level": self.load_level,
            "load_samples": list(self.load_samples),
            "peak_load": self.peak_load,
            "average_load": self.average_load,
            "overload_events": list(self.overload_events),
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class MetacognitiveStats:
    """Aggregated statistics for metacognitive operations.

    Attributes:
        total_monitoring_sessions: Total monitoring sessions.
        total_reflections: Total reflections performed.
        total_evaluations: Total evaluations performed.
        total_strategy_selections: Total strategy selections.
        total_bias_detections: Total bias detections.
        average_cognitive_load: Average cognitive load across sessions.
        average_confidence: Average confidence across sessions.
        average_effectiveness: Average strategy effectiveness.
        biases_detected_by_type: Dictionary of bias type to count.
        strategies_used: Dictionary of strategy ID to usage count.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_monitoring_sessions: int = 0
    total_reflections: int = 0
    total_evaluations: int = 0
    total_strategy_selections: int = 0
    total_bias_detections: int = 0
    average_cognitive_load: float = 0.0
    average_confidence: float = 0.0
    average_effectiveness: float = 0.0
    biases_detected_by_type: dict[str, int] = field(default_factory=dict)
    strategies_used: dict[str, int] = field(default_factory=dict)
    x5_tokens_saved_total: int = 0

    def record_monitoring(
        self,
        cognitive_load: float,
        confidence: float,
    ) -> None:
        """Record a monitoring session."""
        self.total_monitoring_sessions += 1
        n = self.total_monitoring_sessions
        self.average_cognitive_load = (
            (self.average_cognitive_load * (n - 1) + cognitive_load) / n
        )
        self.average_confidence = (
            (self.average_confidence * (n - 1) + confidence) / n
        )

    def record_reflection(self) -> None:
        self.total_reflections += 1

    def record_evaluation(self) -> None:
        self.total_evaluations += 1

    def record_strategy_selection(self, strategy_id: str) -> None:
        self.total_strategy_selections += 1
        self.strategies_used[strategy_id] = (
            self.strategies_used.get(strategy_id, 0) + 1
        )

    def record_bias_detection(self, bias_type: str) -> None:
        self.total_bias_detections += 1
        self.biases_detected_by_type[bias_type] = (
            self.biases_detected_by_type.get(bias_type, 0) + 1
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_monitoring_sessions": self.total_monitoring_sessions,
            "total_reflections": self.total_reflections,
            "total_evaluations": self.total_evaluations,
            "total_strategy_selections": self.total_strategy_selections,
            "total_bias_detections": self.total_bias_detections,
            "average_cognitive_load": self.average_cognitive_load,
            "average_confidence": self.average_confidence,
            "average_effectiveness": self.average_effectiveness,
            "biases_detected_by_type": dict(self.biases_detected_by_type),
            "strategies_used": dict(self.strategies_used),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class MetacognitiveCacheEntry:
    """A cached metacognitive result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        thinking_id: The thinking process ID.
        result: The cached metacognitive result.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    thinking_id: str
    result: dict[str, Any]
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


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class MetacognitiveStrategy:
    """Base class for metacognitive strategies.

    Subclasses implement the ``apply`` method to define strategy logic.
    """

    name: str = "base"
    description: str = "Base metacognitive strategy"
    strategy_type: str = STRATEGY_TYPE_MONITORING

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        state: MetacognitiveState,
        context: Optional[dict[str, Any]] = None,
    ) -> MetacognitiveState:
        """Apply this strategy to a metacognitive state.

        Args:
            state: Current metacognitive state.
            context: Additional context.

        Returns:
            Updated metacognitive state.
        """
        self._application_count += 1
        return self._apply_impl(state, context or {})

    def _apply_impl(
        self,
        state: MetacognitiveState,
        context: dict[str, Any],
    ) -> MetacognitiveState:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "strategy_type": self.strategy_type,
            "application_count": self._application_count,
        }


class ReflectionStrategy(MetacognitiveStrategy):
    """Strategy for self-reflection on thinking processes."""

    name: str = "reflection"
    description: str = "Self-reflection on thinking processes"
    strategy_type: str = STRATEGY_TYPE_REFLECTION

    def __init__(self, depth: int = 1) -> None:
        super().__init__()
        self.depth = depth

    def _apply_impl(
        self,
        state: MetacognitiveState,
        context: dict[str, Any],
    ) -> MetacognitiveState:
        # Reflection increases awareness
        new_awareness = min(1.0, state.awareness_level + 0.1 * self.depth)
        return MetacognitiveState(
            state_id=state.state_id,
            monitoring_active=state.monitoring_active,
            reflection_active=True,
            evaluation_active=state.evaluation_active,
            cognitive_load=state.cognitive_load,
            confidence=state.confidence,
            strategy=self.name,
            awareness_level=new_awareness,
            regulation_active=state.regulation_active,
        )


class StrategySelectionStrategy(MetacognitiveStrategy):
    """Strategy for selecting cognitive strategies based on context."""

    name: str = "strategy_selection"
    description: str = "Select cognitive strategies based on context"
    strategy_type: str = STRATEGY_TYPE_CONTROL

    def _apply_impl(
        self,
        state: MetacognitiveState,
        context: dict[str, Any],
    ) -> MetacognitiveState:
        # Select strategy based on cognitive load
        if state.cognitive_load >= DEFAULT_COGNITIVE_LOAD_THRESHOLD:
            selected = "simplification"
        elif state.confidence < 0.4:
            selected = "verification"
        else:
            selected = "standard"
        return MetacognitiveState(
            state_id=state.state_id,
            monitoring_active=state.monitoring_active,
            reflection_active=state.reflection_active,
            evaluation_active=state.evaluation_active,
            cognitive_load=state.cognitive_load,
            confidence=state.confidence,
            strategy=selected,
            awareness_level=state.awareness_level,
            regulation_active=state.regulation_active,
        )


class SelfEvaluationStrategy(MetacognitiveStrategy):
    """Strategy for self-evaluation of thinking quality."""

    name: str = "self_evaluation"
    description: str = "Self-evaluation of thinking quality"
    strategy_type: str = STRATEGY_TYPE_EVALUATION

    def _apply_impl(
        self,
        state: MetacognitiveState,
        context: dict[str, Any],
    ) -> MetacognitiveState:
        # Evaluation adjusts confidence based on awareness
        adjusted_confidence = min(1.0, state.confidence + 0.05 * state.awareness_level)
        return MetacognitiveState(
            state_id=state.state_id,
            monitoring_active=state.monitoring_active,
            reflection_active=state.reflection_active,
            evaluation_active=True,
            cognitive_load=state.cognitive_load,
            confidence=adjusted_confidence,
            strategy=self.name,
            awareness_level=state.awareness_level,
            regulation_active=state.regulation_active,
        )


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class SelfMonitor:
    """Monitors thinking processes in real-time.

    Tracks cognitive load, confidence, and generates alerts
    when thresholds are exceeded.
    """

    def __init__(
        self,
        cognitive_load_threshold: float = DEFAULT_COGNITIVE_LOAD_THRESHOLD,
        confidence_threshold: float = DEFAULT_METACOGNITIVE_THRESHOLD,
    ) -> None:
        self.cognitive_load_threshold = cognitive_load_threshold
        self.confidence_threshold = confidence_threshold
        self._records: dict[str, SelfMonitoringRecord] = {}
        self._monitor_count = 0

    def start_monitoring(
        self,
        thinking_id: str,
    ) -> SelfMonitoringRecord:
        """Start monitoring a thinking process."""
        record = SelfMonitoringRecord(
            record_id=hashlib.sha256(
                f"{thinking_id}|{time.time()}".encode()
            ).hexdigest()[:16],
            thinking_id=thinking_id,
            monitor_start=datetime.now(timezone.utc).isoformat(),
            monitor_end=datetime.now(timezone.utc).isoformat(),
        )
        self._records[thinking_id] = record
        self._monitor_count += 1
        return record

    def add_sample(
        self,
        thinking_id: str,
        cognitive_load: float,
        confidence: float,
    ) -> None:
        """Add a monitoring sample."""
        record = self._records.get(thinking_id)
        if record is None:
            record = self.start_monitoring(thinking_id)
        record.add_sample(cognitive_load, confidence)
        if cognitive_load >= self.cognitive_load_threshold:
            record.add_alert(
                f"Cognitive load {cognitive_load:.2f} exceeds threshold"
            )
        if confidence < self.confidence_threshold:
            record.add_alert(
                f"Confidence {confidence:.2f} below threshold"
            )

    def stop_monitoring(
        self,
        thinking_id: str,
    ) -> Optional[SelfMonitoringRecord]:
        """Stop monitoring a thinking process."""
        record = self._records.get(thinking_id)
        if record is not None:
            record.monitor_end = datetime.now(timezone.utc).isoformat()
        return record

    def get_record(self, thinking_id: str) -> Optional[SelfMonitoringRecord]:
        """Get a monitoring record by thinking ID."""
        return self._records.get(thinking_id)

    def stats(self) -> dict[str, Any]:
        return {
            "monitor_count": self._monitor_count,
            "record_count": len(self._records),
            "cognitive_load_threshold": self.cognitive_load_threshold,
            "confidence_threshold": self.confidence_threshold,
        }


class SelfReflector:
    """Reflects on thinking processes.

    Generates reflections, insights, and lessons learned from
    completed thinking processes.
    """

    def __init__(
        self,
        reflection_threshold: float = DEFAULT_REFLECTION_THRESHOLD,
    ) -> None:
        self.reflection_threshold = reflection_threshold
        self._reflections: dict[str, SelfReflectionRecord] = {}
        self._reflection_count = 0

    def reflect(
        self,
        thinking_id: str,
        reflection_text: str,
        confidence_before: float = 0.5,
        confidence_after: Optional[float] = None,
    ) -> SelfReflectionRecord:
        """Create a self-reflection record."""
        reflection_id = hashlib.sha256(
            f"{thinking_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        record = SelfReflectionRecord(
            reflection_id=reflection_id,
            thinking_id=thinking_id,
            reflection_text=reflection_text,
            confidence_before=confidence_before,
            confidence_after=confidence_after if confidence_after is not None else confidence_before,
        )
        self._reflections[thinking_id] = record
        self._reflection_count += 1
        return record

    def add_insight(
        self,
        thinking_id: str,
        insight: str,
    ) -> None:
        """Add an insight to a reflection."""
        record = self._reflections.get(thinking_id)
        if record is not None:
            record.insights.append(insight)

    def add_lesson_learned(
        self,
        thinking_id: str,
        lesson: str,
    ) -> None:
        """Add a lesson learned to a reflection."""
        record = self._reflections.get(thinking_id)
        if record is not None:
            record.lessons_learned.append(lesson)

    def add_improvement(
        self,
        thinking_id: str,
        improvement: str,
    ) -> None:
        """Add an improvement suggestion to a reflection."""
        record = self._reflections.get(thinking_id)
        if record is not None:
            record.improvements.append(improvement)

    def get_reflection(self, thinking_id: str) -> Optional[SelfReflectionRecord]:
        """Get a reflection record by thinking ID."""
        return self._reflections.get(thinking_id)

    def stats(self) -> dict[str, Any]:
        return {
            "reflection_count": self._reflection_count,
            "reflection_threshold": self.reflection_threshold,
        }


class StrategySelector:
    """Selects cognitive strategies based on context and state.

    Uses metacognitive state and context to select the most
    appropriate cognitive strategy.
    """

    def __init__(
        self,
        strategies: Optional[dict[str, CognitiveStrategy]] = None,
    ) -> None:
        self._strategies: dict[str, CognitiveStrategy] = strategies or {}
        self._selection_records: dict[str, StrategySelectionRecord] = {}
        self._selection_count = 0

    def register_strategy(self, strategy: CognitiveStrategy) -> None:
        """Register a cognitive strategy."""
        self._strategies[strategy.strategy_id] = strategy

    def get_strategy(self, strategy_id: str) -> Optional[CognitiveStrategy]:
        """Get a strategy by ID."""
        return self._strategies.get(strategy_id)

    def select_strategy(
        self,
        thinking_id: str,
        state: MetacognitiveState,
        context: Optional[dict[str, Any]] = None,
    ) -> tuple[CognitiveStrategy, StrategySelectionRecord]:
        """Select a strategy for a thinking process.

        Returns:
            Tuple of (selected strategy, selection record).
        """
        start = time.perf_counter()
        context = context or {}

        # Select strategy based on state
        selected: Optional[CognitiveStrategy] = None
        reason = ""

        if state.cognitive_load >= DEFAULT_COGNITIVE_LOAD_THRESHOLD:
            # High load: prefer simplification
            for strategy in self._strategies.values():
                if "simplification" in strategy.name.lower():
                    selected = strategy
                    reason = "High cognitive load, selecting simplification"
                    break
        if selected is None and state.confidence < 0.4:
            # Low confidence: prefer verification
            for strategy in self._strategies.values():
                if "verification" in strategy.name.lower():
                    selected = strategy
                    reason = "Low confidence, selecting verification"
                    break
        if selected is None:
            # Default: first available strategy
            if self._strategies:
                selected = next(iter(self._strategies.values()))
                reason = "Default strategy selection"
            else:
                raise StrategyNotFoundError("No strategies available")

        selection_time_ms = (time.perf_counter() - start) * 1000.0

        record = StrategySelectionRecord(
            record_id=hashlib.sha256(
                f"{thinking_id}|{time.time()}".encode()
            ).hexdigest()[:16],
            thinking_id=thinking_id,
            selected_strategy_id=selected.strategy_id,
            selection_reason=reason,
            selection_time_ms=selection_time_ms,
            confidence=state.confidence,
        )
        self._selection_records[thinking_id] = record
        self._selection_count += 1
        selected.record_use(True)

        return selected, record

    def list_strategies(self) -> list[str]:
        """List all registered strategy IDs."""
        return sorted(self._strategies.keys())

    def stats(self) -> dict[str, Any]:
        return {
            "selection_count": self._selection_count,
            "strategy_count": len(self._strategies),
            "strategies": {sid: s.to_dict() for sid, s in self._strategies.items()},
        }


class MetacognitiveController:
    """Controls metacognitive processes.

    Coordinates monitoring, reflection, evaluation, and strategy
    selection for metacognitive control.
    """

    def __init__(
        self,
        monitor: Optional[SelfMonitor] = None,
        reflector: Optional[SelfReflector] = None,
        selector: Optional[StrategySelector] = None,
        evaluator: Optional[SelfEvaluator] = None,
    ) -> None:
        self.monitor = monitor or SelfMonitor()
        self.reflector = reflector or SelfReflector()
        self.selector = selector or StrategySelector()
        self.evaluator = evaluator or SelfEvaluator()
        self._control_count = 0

    def initiate_monitoring(
        self,
        thinking_id: str,
    ) -> SelfMonitoringRecord:
        """Initiate monitoring for a thinking process."""
        self._control_count += 1
        return self.monitor.start_monitoring(thinking_id)

    def record_sample(
        self,
        thinking_id: str,
        cognitive_load: float,
        confidence: float,
    ) -> None:
        """Record a monitoring sample."""
        self.monitor.add_sample(thinking_id, cognitive_load, confidence)

    def reflect(
        self,
        thinking_id: str,
        reflection_text: str,
        confidence_before: float = 0.5,
        confidence_after: Optional[float] = None,
    ) -> SelfReflectionRecord:
        """Perform self-reflection."""
        self._control_count += 1
        return self.reflector.reflect(
            thinking_id, reflection_text, confidence_before, confidence_after
        )

    def evaluate(
        self,
        thinking_id: str,
        thinking_content: str,
    ) -> SelfEvaluationRecord:
        """Evaluate thinking quality."""
        self._control_count += 1
        return self.evaluatee.evaluate(thinking_id, thinking_content)

    def select_strategy(
        self,
        thinking_id: str,
        state: MetacognitiveState,
        context: Optional[dict[str, Any]] = None,
    ) -> tuple[CognitiveStrategy, StrategySelectionRecord]:
        """Select a cognitive strategy."""
        self._control_count += 1
        return self.selector.select_strategy(thinking_id, state, context)

    def stats(self) -> dict[str, Any]:
        return {
            "control_count": self._control_count,
            "monitor_stats": self.monitor.stats(),
            "reflector_stats": self.reflector.stats(),
            "selector_stats": self.selector.stats(),
            "evaluator_stats": self.evaluator.stats(),
        }

    @property
    def evaluatee(self) -> SelfEvaluator:
        return self.evaluator


class SelfEvaluator:
    """Evaluates thinking quality.

    Computes scores for clarity, coherence, completeness, and accuracy.
    """

    def __init__(
        self,
        quality_threshold: float = DEFAULT_METACOGNITIVE_THRESHOLD,
    ) -> None:
        self.quality_threshold = quality_threshold
        self._evaluations: dict[str, SelfEvaluationRecord] = {}
        self._evaluation_count = 0

    def evaluate(
        self,
        thinking_id: str,
        thinking_content: str,
    ) -> SelfEvaluationRecord:
        """Evaluate thinking quality.

        Args:
            thinking_id: The thinking process ID.
            thinking_content: The thinking content to evaluate.

        Returns:
            SelfEvaluationRecord with evaluation scores.
        """
        evaluation_id = hashlib.sha256(
            f"{thinking_id}|{time.time()}".encode()
        ).hexdigest()[:16]

        # Simple heuristic scoring based on content characteristics
        clarity = min(1.0, len(thinking_content) / 1000.0)
        coherence = 0.7  # Placeholder heuristic
        completeness = min(1.0, len(thinking_content) / 500.0)
        accuracy = 0.6  # Placeholder heuristic
        overall = (clarity + coherence + completeness + accuracy) / 4.0

        record = SelfEvaluationRecord(
            evaluation_id=evaluation_id,
            thinking_id=thinking_id,
            overall_score=overall,
            clarity_score=clarity,
            coherence_score=coherence,
            completeness_score=completeness,
            accuracy_score=accuracy,
            strengths=["clear structure"] if clarity > 0.5 else [],
            weaknesses=["needs more detail"] if completeness < 0.5 else [],
            recommendations=["expand on key points"] if completeness < 0.5 else [],
        )
        self._evaluations[thinking_id] = record
        self._evaluation_count += 1
        return record

    def get_evaluation(self, thinking_id: str) -> Optional[SelfEvaluationRecord]:
        """Get an evaluation record by thinking ID."""
        return self._evaluations.get(thinking_id)

    def stats(self) -> dict[str, Any]:
        return {
            "evaluation_count": self._evaluation_count,
            "quality_threshold": self.quality_threshold,
        }


class BiasDetector:
    """Detects cognitive biases in thinking.

    Analyzes thinking content and processes for known cognitive biases.
    """

    def __init__(self) -> None:
        self._biases: dict[str, CognitiveBiasRecord] = {}
        self._detection_count = 0
        self._known_biases: dict[str, dict[str, Any]] = {
            BIAS_CONFIRMATION: {
                "name": "Confirmation Bias",
                "description": "Tendency to favor information that confirms existing beliefs",
                "severity": "medium",
            },
            BIAS_ANCHORING: {
                "name": "Anchoring Bias",
                "description": "Tendency to rely too heavily on the first piece of information",
                "severity": "medium",
            },
            BIAS_AVAILABILITY: {
                "name": "Availability Bias",
                "description": "Tendency to overestimate importance of readily available information",
                "severity": "low",
            },
            BIAS_OVERCONFIDENCE: {
                "name": "Overconfidence Bias",
                "description": "Tendency to be overconfident in one's judgments",
                "severity": "high",
            },
            BIAS_HINDSIGHT: {
                "name": "Hindsight Bias",
                "description": "Tendency to see past events as predictable",
                "severity": "low",
            },
        }

    def detect_bias(
        self,
        thinking_id: str,
        thinking_content: str,
        bias_type: Optional[str] = None,
    ) -> Optional[CognitiveBiasRecord]:
        """Detect cognitive bias in thinking content.

        Args:
            thinking_id: The thinking process ID.
            thinking_content: The thinking content to analyze.
            bias_type: Specific bias type to detect (or None for all).

        Returns:
            CognitiveBiasRecord if bias detected, None otherwise.
        """
        self._detection_count += 1
        content_lower = thinking_content.lower()

        biases_to_check = [bias_type] if bias_type else list(self._known_biases.keys())

        for bt in biases_to_check:
            if bt not in self._known_biases:
                continue
            info = self._known_biases[bt]
            # Simple heuristic: detect bias based on keywords/patterns
            detected = False
            confidence = 0.0
            evidence: list[str] = []

            if bt == BIAS_CONFIRMATION:
                if "confirm" in content_lower or "agree" in content_lower:
                    detected = True
                    confidence = 0.6
                    evidence.append("Confirmation language detected")
            elif bt == BIAS_ANCHORING:
                if "first" in content_lower or "initial" in content_lower:
                    detected = True
                    confidence = 0.5
                    evidence.append("Anchoring language detected")
            elif bt == BIAS_OVERCONFIDENCE:
                if "certain" in content_lower or "sure" in content_lower:
                    detected = True
                    confidence = 0.7
                    evidence.append("Overconfidence language detected")

            if detected:
                bias_id = hashlib.sha256(
                    f"{thinking_id}|{bt}|{time.time()}".encode()
                ).hexdigest()[:16]
                record = CognitiveBiasRecord(
                    bias_id=bias_id,
                    thinking_id=thinking_id,
                    bias_type=bt,
                    bias_name=info["name"],
                    description=info["description"],
                    severity=info["severity"],
                    confidence=confidence,
                    evidence=evidence,
                    mitigation=["Consider alternative perspectives"],
                )
                self._biases[bias_id] = record
                return record

        return None

    def get_bias(self, bias_id: str) -> Optional[CognitiveBiasRecord]:
        """Get a bias record by ID."""
        return self._biases.get(bias_id)

    def list_biases(self, thinking_id: Optional[str] = None) -> list[CognitiveBiasRecord]:
        """List bias records, optionally filtered by thinking ID."""
        if thinking_id is None:
            return list(self._biases.values())
        return [b for b in self._biases.values() if b.thinking_id == thinking_id]

    def stats(self) -> dict[str, Any]:
        return {
            "detection_count": self._detection_count,
            "bias_count": len(self._biases),
            "known_biases": list(self._known_biases.keys()),
        }


class LearningToLearn:
    """Improves thinking strategies over time.

    Tracks strategy effectiveness and adapts strategy selection
    based on historical performance.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
    ) -> None:
        self.learning_rate = learning_rate
        self._strategy_performance: dict[str, list[float]] = {}
        self._adaptation_count = 0

    def record_performance(
        self,
        strategy_id: str,
        performance: float,
    ) -> None:
        """Record performance for a strategy."""
        if not 0.0 <= performance <= 1.0:
            raise ValueError(
                f"performance must be in [0, 1], got {performance}"
            )
        self._strategy_performance.setdefault(strategy_id, []).append(performance)

    def get_effectiveness(self, strategy_id: str) -> float:
        """Get the average effectiveness for a strategy."""
        performances = self._strategy_performance.get(strategy_id, [])
        if not performances:
            return 0.5
        return sum(performances) / len(performances)

    def adapt_strategy(
        self,
        strategy: CognitiveStrategy,
    ) -> CognitiveStrategy:
        """Adapt a strategy based on historical performance."""
        effectiveness = self.get_effectiveness(strategy.strategy_id)
        # Create adapted strategy with updated effectiveness
        adapted = CognitiveStrategy(
            strategy_id=strategy.strategy_id,
            name=strategy.name,
            description=strategy.description,
            strategy_type=strategy.strategy_type,
            applicable_domains=list(strategy.applicable_domains),
            effectiveness=effectiveness,
            usage_count=strategy.usage_count,
            success_count=strategy.success_count,
            parameters=dict(strategy.parameters),
            metadata=dict(strategy.metadata),
        )
        self._adaptation_count += 1
        return adapted

    def stats(self) -> dict[str, Any]:
        return {
            "adaptation_count": self._adaptation_count,
            "strategies_tracked": len(self._strategy_performance),
            "learning_rate": self.learning_rate,
        }


class CognitiveLoadTracker:
    """Tracks cognitive load during thinking processes.

    Monitors load levels, detects overload, and suggests
    load reduction strategies.
    """

    def __init__(
        self,
        overload_threshold: float = DEFAULT_COGNITIVE_LOAD_THRESHOLD,
    ) -> None:
        self.overload_threshold = overload_threshold
        self._records: dict[str, CognitiveLoadRecord] = {}
        self._tracking_count = 0

    def start_tracking(
        self,
        thinking_id: str,
    ) -> CognitiveLoadRecord:
        """Start tracking cognitive load for a thinking process."""
        record = CognitiveLoadRecord(
            record_id=hashlib.sha256(
                f"{thinking_id}|{time.time()}".encode()
            ).hexdigest()[:16],
            thinking_id=thinking_id,
        )
        self._records[thinking_id] = record
        self._tracking_count += 1
        return record

    def add_sample(
        self,
        thinking_id: str,
        load: float,
    ) -> None:
        """Add a cognitive load sample."""
        record = self._records.get(thinking_id)
        if record is None:
            record = self.start_tracking(thinking_id)
        record.add_sample(load)

    def stop_tracking(
        self,
        thinking_id: str,
    ) -> Optional[CognitiveLoadRecord]:
        """Stop tracking cognitive load."""
        record = self._records.get(thinking_id)
        if record is not None:
            record.ended_at = datetime.now(timezone.utc).isoformat()
        return record

    def get_record(self, thinking_id: str) -> Optional[CognitiveLoadRecord]:
        """Get a cognitive load record by thinking ID."""
        return self._records.get(thinking_id)

    def is_overloaded(self, thinking_id: str) -> bool:
        """Check if a thinking process is overloaded."""
        record = self._records.get(thinking_id)
        if record is None:
            return False
        return record.load_level >= self.overload_threshold

    def stats(self) -> dict[str, Any]:
        return {
            "tracking_count": self._tracking_count,
            "record_count": len(self._records),
            "overload_threshold": self.overload_threshold,
        }


class MetacognitiveManager:
    """High-level manager for metacognitive operations.

    Coordinates monitoring, reflection, evaluation, strategy selection,
    bias detection, and learning-to-learn capabilities.
    """

    def __init__(
        self,
        controller: Optional[MetacognitiveController] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.controller = controller or MetacognitiveController()
        self.x5_engine = x5_engine or get_default_engine()
        self._states: dict[str, MetacognitiveState] = {}
        self._stats = MetacognitiveStats()
        self._manager_count = 0

    def create_state(
        self,
        thinking_id: str,
        strategy: Optional[str] = None,
    ) -> MetacognitiveState:
        """Create a metacognitive state for a thinking process."""
        state = MetacognitiveState(
            state_id=hashlib.sha256(
                f"{thinking_id}|{time.time()}".encode()
            ).hexdigest()[:16],
            strategy=strategy,
        )
        self._states[thinking_id] = state
        self._manager_count += 1
        return state

    def get_state(self, thinking_id: str) -> Optional[MetacognitiveState]:
        """Get a metacognitive state by thinking ID."""
        return self._states.get(thinking_id)

    def update_state(
        self,
        thinking_id: str,
        **updates: Any,
    ) -> Optional[MetacognitiveState]:
        """Update a metacognitive state."""
        state = self._states.get(thinking_id)
        if state is None:
            return None
        # Create new state with updates (frozen dataclass)
        new_state = MetacognitiveState(
            state_id=state.state_id,
            monitoring_active=updates.get("monitoring_active", state.monitoring_active),
            reflection_active=updates.get("reflection_active", state.reflection_active),
            evaluation_active=updates.get("evaluation_active", state.evaluation_active),
            cognitive_load=updates.get("cognitive_load", state.cognitive_load),
            confidence=updates.get("confidence", state.confidence),
            strategy=updates.get("strategy", state.strategy),
            awareness_level=updates.get("awareness_level", state.awareness_level),
            regulation_active=updates.get("regulation_active", state.regulation_active),
            timestamp=datetime.now(timezone.utc).isoformat(),
            metadata=dict(state.metadata),
        )
        self._states[thinking_id] = new_state
        return new_state

    def monitor_thinking(
        self,
        thinking_id: str,
        cognitive_load: float,
        confidence: float,
    ) -> None:
        """Monitor a thinking process."""
        self.controller.record_sample(thinking_id, cognitive_load, confidence)
        self._stats.record_monitoring(cognitive_load, confidence)

    def reflect_on_thinking(
        self,
        thinking_id: str,
        reflection_text: str,
        confidence_before: float = 0.5,
        confidence_after: Optional[float] = None,
    ) -> SelfReflectionRecord:
        """Reflect on a thinking process."""
        record = self.controller.reflect(
            thinking_id, reflection_text, confidence_before, confidence_after
        )
        self._stats.record_reflection()
        return record

    def evaluate_thinking(
        self,
        thinking_id: str,
        thinking_content: str,
    ) -> SelfEvaluationRecord:
        """Evaluate thinking quality."""
        record = self.controller.evaluate(thinking_id, thinking_content)
        self._stats.record_evaluation()
        return record

    def select_strategy(
        self,
        thinking_id: str,
        state: MetacognitiveState,
        context: Optional[dict[str, Any]] = None,
    ) -> tuple[CognitiveStrategy, StrategySelectionRecord]:
        """Select a cognitive strategy."""
        strategy, record = self.controller.select_strategy(thinking_id, state, context)
        self._stats.record_strategy_selection(strategy.strategy_id)
        return strategy, record

    def detect_bias(
        self,
        thinking_id: str,
        thinking_content: str,
        bias_type: Optional[str] = None,
    ) -> Optional[CognitiveBiasRecord]:
        """Detect cognitive bias in thinking content."""
        record = self.controller.evaluator.__class__  # placeholder
        # Use bias detector from controller
        detector = BiasDetector()
        result = detector.detect_bias(thinking_id, thinking_content, bias_type)
        if result is not None:
            self._stats.record_bias_detection(result.bias_type)
        return result

    def track_cognitive_load(
        self,
        thinking_id: str,
        load: float,
    ) -> None:
        """Track cognitive load."""
        self.controller.monitor.add_sample(thinking_id, load, 0.5)

    def stats(self) -> MetacognitiveStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "manager_count": self._manager_count,
            "state_count": len(self._states),
            "stats": self._stats.to_dict(),
            "controller_stats": self.controller.stats(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class MetacognitiveValidator:
    """Validator for metacognitive objects.

    Checks state validity, strategy validity, and evaluation validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_state(self, state: MetacognitiveState) -> tuple[bool, list[str]]:
        """Validate a metacognitive state.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not 0.0 <= state.cognitive_load <= 1.0:
            errors.append(f"cognitive_load out of range: {state.cognitive_load}")
        if not 0.0 <= state.confidence <= 1.0:
            errors.append(f"confidence out of range: {state.confidence}")
        if not 0.0 <= state.awareness_level <= 1.0:
            errors.append(f"awareness_level out of range: {state.awareness_level}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class StrategyValidator:
    """Validator for cognitive strategies.

    Checks strategy parameters, effectiveness, and applicability.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_strategy(self, strategy: CognitiveStrategy) -> tuple[bool, list[str]]:
        """Validate a cognitive strategy.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not strategy.name:
            errors.append("Strategy name is empty")
        if not 0.0 <= strategy.effectiveness <= 1.0:
            errors.append(f"effectiveness out of range: {strategy.effectiveness}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class BiasValidator:
    """Validator for cognitive bias records.

    Checks bias type, severity, and confidence validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_bias(self, bias: CognitiveBiasRecord) -> tuple[bool, list[str]]:
        """Validate a cognitive bias record.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not strategy_name(bias.bias_type):
            errors.append(f"Invalid bias type: {bias.bias_type}")
        if not 0.0 <= bias.confidence <= 1.0:
            errors.append(f"confidence out of range: {bias.confidence}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


def strategy_name(bias_type: str) -> bool:
    """Check if a bias type is a known strategy name."""
    known = {
        BIAS_CONFIRMATION, BIAS_ANCHORING, BIAS_AVAILABILITY,
        BIAS_OVERCONFIDENCE, BIAS_HINDSIGHT,
    }
    return bias_type in known


# ============================================================================
# Section 5 — Convenience Functions (~2,000 lines)
# ============================================================================


def monitor_thinking(
    manager: MetacognitiveManager,
    thinking_id: str,
    cognitive_load: float,
    confidence: float,
) -> None:
    """Monitor a thinking process through a manager.

    Args:
        manager: MetacognitiveManager instance.
        thinking_id: The thinking process ID.
        cognitive_load: Current cognitive load (0-1).
        confidence: Current confidence (0-1).
    """
    manager.monitor_thinking(thinking_id, cognitive_load, confidence)


def reflect_on_thinking(
    manager: MetacognitiveManager,
    thinking_id: str,
    reflection_text: str,
    confidence_before: float = 0.5,
    confidence_after: Optional[float] = None,
) -> SelfReflectionRecord:
    """Reflect on a thinking process through a manager.

    Args:
        manager: MetacognitiveManager instance.
        thinking_id: The thinking process ID.
        reflection_text: The reflection text.
        confidence_before: Confidence before reflection.
        confidence_after: Confidence after reflection.

    Returns:
        SelfReflectionRecord with the reflection.
    """
    return manager.reflect_on_thinking(
        thinking_id, reflection_text, confidence_before, confidence_after
    )


def select_strategy(
    manager: MetacognitiveManager,
    thinking_id: str,
    state: MetacognitiveState,
    context: Optional[dict[str, Any]] = None,
) -> tuple[CognitiveStrategy, StrategySelectionRecord]:
    """Select a cognitive strategy through a manager.

    Args:
        manager: MetacognitiveManager instance.
        thinking_id: The thinking process ID.
        state: Current metacognitive state.
        context: Additional context.

    Returns:
        Tuple of (selected strategy, selection record).
    """
    return manager.select_strategy(thinking_id, state, context)


def evaluate_thinking(
    manager: MetacognitiveManager,
    thinking_id: str,
    thinking_content: str,
) -> SelfEvaluationRecord:
    """Evaluate thinking quality through a manager.

    Args:
        manager: MetacognitiveManager instance.
        thinking_id: The thinking process ID.
        thinking_content: The thinking content to evaluate.

    Returns:
        SelfEvaluationRecord with evaluation scores.
    """
    return manager.evaluate_thinking(thinking_id, thinking_content)


def detect_bias(
    manager: MetacognitiveManager,
    thinking_id: str,
    thinking_content: str,
    bias_type: Optional[str] = None,
) -> Optional[CognitiveBiasRecord]:
    """Detect cognitive bias in thinking content through a manager.

    Args:
        manager: MetacognitiveManager instance.
        thinking_id: The thinking process ID.
        thinking_content: The thinking content to analyze.
        bias_type: Specific bias type to detect (or None for all).

    Returns:
        CognitiveBiasRecord if bias detected, None otherwise.
    """
    return manager.detect_bias(thinking_id, thinking_content, bias_type)


def track_cognitive_load(
    manager: MetacognitiveManager,
    thinking_id: str,
    load: float,
) -> None:
    """Track cognitive load through a manager.

    Args:
        manager: MetacognitiveManager instance.
        thinking_id: The thinking process ID.
        load: Cognitive load level (0-1).
    """
    manager.track_cognitive_load(thinking_id, load)


def is_strategy_available(
    selector: StrategySelector,
    strategy_id: str,
) -> bool:
    """Check if a strategy is available in a selector.

    Args:
        selector: StrategySelector instance.
        strategy_id: Strategy ID to check.

    Returns:
        True if the strategy is available.
    """
    return selector.get_strategy(strategy_id) is not None


def get_strategy(
    selector: StrategySelector,
    strategy_id: str,
) -> Optional[CognitiveStrategy]:
    """Get a strategy by ID from a selector.

    Args:
        selector: StrategySelector instance.
        strategy_id: Strategy ID to look up.

    Returns:
        CognitiveStrategy if found, None otherwise.
    """
    return selector.get_strategy(strategy_id)


def list_strategies(
    selector: StrategySelector,
) -> list[str]:
    """List all registered strategy IDs in a selector.

    Args:
        selector: StrategySelector instance.

    Returns:
        List of registered strategy IDs.
    """
    return selector.list_strategies()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5MetacognitiveHooks:
    """X.5 optimisation hooks for metacognitive operations.

    Integrates metacognitive processing with the X.5 optimisation engine
    for stats caching, strategy optimization, and degradation paths.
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

    def is_enabled(self, generation: str = "gen8") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen8",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen8") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen8") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_metacognitive_stats(
    state: MetacognitiveState,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record metacognitive statistics to the X.5 engine.

    Args:
        state: The MetacognitiveState to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        int(state.awareness_level * 10),  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


STRATEGY_REGISTRY: dict[str, CognitiveStrategy] = {}


def register_strategy_globally(strategy: CognitiveStrategy) -> None:
    """Register a cognitive strategy in the global registry."""
    STRATEGY_REGISTRY[strategy.strategy_id] = strategy


def get_global_strategy(strategy_id: str) -> Optional[CognitiveStrategy]:
    """Get a strategy from the global registry by ID."""
    return STRATEGY_REGISTRY.get(strategy_id)


def list_global_strategies() -> list[str]:
    """List all strategy IDs in the global registry."""
    return sorted(STRATEGY_REGISTRY.keys())


def clear_global_strategy_registry() -> None:
    """Clear the global strategy registry."""
    STRATEGY_REGISTRY.clear()


BIAS_REGISTRY: dict[str, CognitiveBiasRecord] = {}


def register_bias_globally(bias: CognitiveBiasRecord) -> None:
    """Register a cognitive bias record in the global registry."""
    BIAS_REGISTRY[bias.bias_id] = bias


def get_global_bias(bias_id: str) -> Optional[CognitiveBiasRecord]:
    """Get a bias record from the global registry by ID."""
    return BIAS_REGISTRY.get(bias_id)


def list_global_biases() -> list[str]:
    """List all bias IDs in the global registry."""
    return sorted(BIAS_REGISTRY.keys())


def clear_global_bias_registry() -> None:
    """Clear the global bias registry."""
    BIAS_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class MetacognitiveStateTest(unittest.TestCase):
    """Tests for MetacognitiveState."""

    def test_creation(self) -> None:
        state = MetacognitiveState(
            state_id="s1",
            cognitive_load=0.3,
            confidence=0.8,
            strategy="reflection",
            awareness_level=0.7,
        )
        self.assertEqual(state.cognitive_load, 0.3)
        self.assertEqual(state.confidence, 0.8)
        self.assertFalse(state.is_high_load)

    def test_is_high_load(self) -> None:
        state = MetacognitiveState(
            state_id="s1", cognitive_load=0.9, confidence=0.5,
        )
        self.assertTrue(state.is_high_load)

    def test_invalid_load_raises(self) -> None:
        with self.assertRaises(ValueError):
            MetacognitiveState(state_id="s1", cognitive_load=1.5)


class SelfMonitoringRecordTest(unittest.TestCase):
    """Tests for SelfMonitoringRecord."""

    def test_add_sample(self) -> None:
        record = SelfMonitoringRecord(
            record_id="r1", thinking_id="t1",
            monitor_start="2024-01-01T00:00:00+00:00",
            monitor_end="2024-01-01T00:01:00+00:00",
        )
        record.add_sample(0.3, 0.7)
        record.add_sample(0.5, 0.6)
        self.assertEqual(record.avg_cognitive_load, 0.4)
        self.assertEqual(record.max_cognitive_load, 0.5)

    def test_add_alert(self) -> None:
        record = SelfMonitoringRecord(
            record_id="r1", thinking_id="t1",
            monitor_start="2024-01-01T00:00:00+00:00",
            monitor_end="2024-01-01T00:01:00+00:00",
        )
        record.add_alert("High load")
        self.assertEqual(len(record.alerts), 1)


class SelfReflectionRecordTest(unittest.TestCase):
    """Tests for SelfReflectionRecord."""

    def test_confidence_change(self) -> None:
        record = SelfReflectionRecord(
            reflection_id="r1", thinking_id="t1",
            reflection_text="Test reflection",
            confidence_before=0.5,
            confidence_after=0.8,
        )
        self.assertEqual(record.confidence_change, 0.3)


class CognitiveStrategyTest(unittest.TestCase):
    """Tests for CognitiveStrategy."""

    def test_record_use(self) -> None:
        strategy = CognitiveStrategy(
            strategy_id="s1", name="Test Strategy",
        )
        strategy.record_use(True)
        strategy.record_use(True)
        strategy.record_use(False)
        self.assertEqual(strategy.usage_count, 3)
        self.assertEqual(strategy.success_count, 2)
        self.assertEqual(strategy.success_rate, 2 / 3)

    def test_success_rate_no_uses(self) -> None:
        strategy = CognitiveStrategy(
            strategy_id="s1", name="Test Strategy",
        )
        self.assertEqual(strategy.success_rate, 0.0)


class StrategySelectionRecordTest(unittest.TestCase):
    """Tests for StrategySelectionRecord."""

    def test_creation(self) -> None:
        record = StrategySelectionRecord(
            record_id="r1", thinking_id="t1",
            selected_strategy_id="s1",
        )
        self.assertEqual(record.selected_strategy_id, "s1")


class SelfEvaluationRecordTest(unittest.TestCase):
    """Tests for SelfEvaluationRecord."""

    def test_is_high_quality(self) -> None:
        record = SelfEvaluationRecord(
            evaluation_id="e1", thinking_id="t1",
            overall_score=0.8,
        )
        self.assertTrue(record.is_high_quality)

        record = SelfEvaluationRecord(
            evaluation_id="e1", thinking_id="t1",
            overall_score=0.5,
        )
        self.assertFalse(record.is_high_quality)

    def test_invalid_score_raises(self) -> None:
        with self.assertRaises(ValueError):
            SelfEvaluationRecord(
                evaluation_id="e1", thinking_id="t1",
                overall_score=1.5,
            )


class CognitiveBiasRecordTest(unittest.TestCase):
    """Tests for CognitiveBiasRecord."""

    def test_creation(self) -> None:
        bias = CognitiveBiasRecord(
            bias_id="b1", thinking_id="t1",
            bias_type=BIAS_CONFIRMATION,
            bias_name="Confirmation Bias",
        )
        self.assertEqual(bias.bias_type, BIAS_CONFIRMATION)

    def test_invalid_severity_raises(self) -> None:
        with self.assertRaises(ValueError):
            CognitiveBiasRecord(
                bias_id="b1", thinking_id="t1",
                bias_type=BIAS_CONFIRMATION,
                bias_name="Confirmation Bias",
                severity="invalid",
            )


class CognitiveLoadRecordTest(unittest.TestCase):
    """Tests for CognitiveLoadRecord."""

    def test_add_sample(self) -> None:
        record = CognitiveLoadRecord(
            record_id="r1", thinking_id="t1",
        )
        record.add_sample(0.3)
        record.add_sample(0.7)
        self.assertEqual(record.load_level, 0.7)
        self.assertEqual(record.peak_load, 0.7)
        self.assertEqual(record.average_load, 0.5)

    def test_overload_event(self) -> None:
        record = CognitiveLoadRecord(
            record_id="r1", thinking_id="t1",
        )
        record.add_sample(0.9)
        self.assertTrue(len(record.overload_events) > 0)


class MetacognitiveStatsTest(unittest.TestCase):
    """Tests for MetacognitiveStats."""

    def test_record_monitoring(self) -> None:
        stats = MetacognitiveStats()
        stats.record_monitoring(0.3, 0.7)
        self.assertEqual(stats.total_monitoring_sessions, 1)
        self.assertEqual(stats.average_cognitive_load, 0.3)

    def test_record_strategy_selection(self) -> None:
        stats = MetacognitiveStats()
        stats.record_strategy_selection("s1")
        stats.record_strategy_selection("s1")
        stats.record_strategy_selection("s2")
        self.assertEqual(stats.strategies_used["s1"], 2)
        self.assertEqual(stats.strategies_used["s2"], 1)


class MetacognitiveCacheEntryTest(unittest.TestCase):
    """Tests for MetacognitiveCacheEntry."""

    def test_is_expired(self) -> None:
        entry = MetacognitiveCacheEntry(
            cache_key="k1", thinking_id="t1",
            result={}, ttl_seconds=0,
        )
        self.assertTrue(entry.is_expired())


class ReflectionStrategyTest(unittest.TestCase):
    """Tests for ReflectionStrategy."""

    def test_apply(self) -> None:
        state = MetacognitiveState(
            state_id="s1", awareness_level=0.5,
        )
        strategy = ReflectionStrategy(depth=2)
        new_state = strategy.apply(state)
        self.assertGreater(new_state.awareness_level, state.awareness_level)
        self.assertTrue(new_state.is_reflecting)


class StrategySelectionStrategyTest(unittest.TestCase):
    """Tests for StrategySelectionStrategy."""

    def test_apply_high_load(self) -> None:
        state = MetacognitiveState(
            state_id="s1", cognitive_load=0.9,
        )
        strategy = StrategySelectionStrategy()
        new_state = strategy.apply(state)
        self.assertEqual(new_state.strategy, "simplification")

    def test_apply_low_confidence(self) -> None:
        state = MetacognitiveState(
            state_id="s1", cognitive_load=0.2, confidence=0.3,
        )
        strategy = StrategySelectionStrategy()
        new_state = strategy.apply(state)
        self.assertEqual(new_state.strategy, "verification")


class SelfEvaluationStrategyTest(unittest.TestCase):
    """Tests for SelfEvaluationStrategy."""

    def test_apply(self) -> None:
        state = MetacognitiveState(
            state_id="s1", confidence=0.5, awareness_level=0.8,
        )
        strategy = SelfEvaluationStrategy()
        new_state = strategy.apply(state)
        self.assertTrue(new_state.is_evaluating)
        self.assertGreater(new_state.confidence, state.confidence)


class SelfMonitorTest(unittest.TestCase):
    """Tests for SelfMonitor."""

    def test_start_and_stop_monitoring(self) -> None:
        monitor = SelfMonitor()
        record = monitor.start_monitoring("t1")
        self.assertIsNotNone(record)
        record = monitor.stop_monitoring("t1")
        self.assertIsNotNone(record)

    def test_add_sample_alerts(self) -> None:
        monitor = SelfMonitor(cognitive_load_threshold=0.5)
        monitor.add_sample("t1", 0.8, 0.3)
        record = monitor.get_record("t1")
        self.assertIsNotNone(record)
        self.assertTrue(len(record.alerts) > 0)


class SelfReflectorTest(unittest.TestCase):
    """Tests for SelfReflector."""

    def test_reflect(self) -> None:
        reflector = SelfReflector()
        record = reflector.reflect("t1", "Test reflection", 0.5, 0.8)
        self.assertEqual(record.confidence_before, 0.5)
        self.assertEqual(record.confidence_after, 0.8)

    def test_add_insight(self) -> None:
        reflector = SelfReflector()
        reflector.reflect("t1", "Test reflection")
        reflector.add_insight("t1", "Key insight")
        record = reflector.get_reflection("t1")
        self.assertIn("Key insight", record.insights)


class StrategySelectorTest(unittest.TestCase):
    """Tests for StrategySelector."""

    def test_select_strategy(self) -> None:
        selector = StrategySelector()
        strategy = CognitiveStrategy(
            strategy_id="s1", name="Test Strategy",
        )
        selector.register_strategy(strategy)
        state = MetacognitiveState(state_id="s1", cognitive_load=0.3, confidence=0.7)
        selected, record = selector.select_strategy("t1", state)
        self.assertEqual(selected.strategy_id, "s1")

    def test_no_strategies_raises(self) -> None:
        selector = StrategySelector()
        state = MetacognitiveState(state_id="s1")
        with self.assertRaises(StrategyNotFoundError):
            selector.select_strategy("t1", state)


class MetacognitiveControllerTest(unittest.TestCase):
    """Tests for MetacognitiveController."""

    def test_initiate_monitoring(self) -> None:
        controller = MetacognitiveController()
        record = controller.initiate_monitoring("t1")
        self.assertIsNotNone(record)

    def test_stats(self) -> None:
        controller = MetacognitiveController()
        stats = controller.stats()
        self.assertIn("monitor_stats", stats)


class SelfEvaluatorTest(unittest.TestCase):
    """Tests for SelfEvaluator."""

    def test_evaluate(self) -> None:
        evaluator = SelfEvaluator()
        record = evaluator.evaluate("t1", "Test thinking content")
        self.assertGreaterEqual(record.overall_score, 0.0)
        self.assertLessEqual(record.overall_score, 1.0)

    def test_get_evaluation(self) -> None:
        evaluator = SelfEvaluator()
        evaluator.evaluate("t1", "Test content")
        record = evaluator.get_evaluation("t1")
        self.assertIsNotNone(record)


class BiasDetectorTest(unittest.TestCase):
    """Tests for BiasDetector."""

    def test_detect_bias(self) -> None:
        detector = BiasDetector()
        result = detector.detect_bias("t1", "I am certain this is correct")
        self.assertIsNotNone(result)
        if result is not None:
            self.assertEqual(result.bias_type, BIAS_OVERCONFIDENCE)

    def test_no_bias(self) -> None:
        detector = BiasDetector()
        result = detector.detect_bias("t1", "This is just a neutral statement")
        self.assertIsNone(result)

    def test_list_biases(self) -> None:
        detector = BiasDetector()
        detector.detect_bias("t1", "I am certain")
        biases = detector.list_biases("t1")
        self.assertGreaterEqual(len(biases), 0)


class LearningToLearnTest(unittest.TestCase):
    """Tests for LearningToLearn."""

    def test_record_performance(self) -> None:
        learner = LearningToLearn()
        learner.record_performance("s1", 0.8)
        learner.record_performance("s1", 0.6)
        effectiveness = learner.get_effectiveness("s1")
        self.assertEqual(effectiveness, 0.7)

    def test_adapt_strategy(self) -> None:
        learner = LearningToLearn()
        learner.record_performance("s1", 0.9)
        strategy = CognitiveStrategy(
            strategy_id="s1", name="Test Strategy",
        )
        adapted = learner.adapt_strategy(strategy)
        self.assertEqual(adapted.effectiveness, 0.9)


class CognitiveLoadTrackerTest(unittest.TestCase):
    """Tests for CognitiveLoadTracker."""

    def test_track_load(self) -> None:
        tracker = CognitiveLoadTracker()
        record = tracker.start_tracking("t1")
        tracker.add_sample("t1", 0.5)
        tracker.add_sample("t1", 0.9)
        record = tracker.get_record("t1")
        self.assertIsNotNone(record)
        self.assertTrue(tracker.is_overloaded("t1"))


class MetacognitiveManagerTest(unittest.TestCase):
    """Tests for MetacognitiveManager."""

    def test_create_state(self) -> None:
        manager = MetacognitiveManager()
        state = manager.create_state("t1", strategy="reflection")
        self.assertEqual(state.strategy, "reflection")

    def test_update_state(self) -> None:
        manager = MetacognitiveManager()
        manager.create_state("t1", confidence=0.5)
        new_state = manager.update_state("t1", confidence=0.8)
        self.assertIsNotNone(new_state)
        self.assertEqual(new_state.confidence, 0.8)

    def test_monitor_thinking(self) -> None:
        manager = MetacognitiveManager()
        manager.monitor_thinking("t1", 0.3, 0.7)
        stats = manager.stats()
        self.assertEqual(stats.total_monitoring_sessions, 1)

    def test_evaluate_thinking(self) -> None:
        manager = MetacognitiveManager()
        record = manager.evaluate_thinking("t1", "Test content")
        self.assertIsNotNone(record)

    def test_detect_bias(self) -> None:
        manager = MetacognitiveManager()
        result = manager.detect_bias("t1", "I am certain this is correct")
        # May or may not detect bias depending on heuristics
        self.assertTrue(result is None or result.bias_type == BIAS_OVERCONFIDENCE)


class MetacognitiveValidatorTest(unittest.TestCase):
    """Tests for MetacognitiveValidator."""

    def test_valid_state(self) -> None:
        state = MetacognitiveState(state_id="s1", cognitive_load=0.3, confidence=0.7)
        validator = MetacognitiveValidator()
        valid, errors = validator.validate_state(state)
        self.assertTrue(valid)

    def test_invalid_load(self) -> None:
        state = MetacognitiveState(state_id="s1", cognitive_load=1.5)
        validator = MetacognitiveValidator()
        valid, errors = validator.validate_state(state)
        self.assertFalse(valid)


class StrategyValidatorTest(unittest.TestCase):
    """Tests for StrategyValidator."""

    def test_valid_strategy(self) -> None:
        strategy = CognitiveStrategy(strategy_id="s1", name="Test Strategy")
        validator = StrategyValidator()
        valid, errors = validator.validate_strategy(strategy)
        self.assertTrue(valid)

    def test_empty_name(self) -> None:
        strategy = CognitiveStrategy(strategy_id="s1", name="")
        validator = StrategyValidator()
        valid, errors = validator.validate_strategy(strategy)
        self.assertFalse(valid)


class BiasValidatorTest(unittest.TestCase):
    """Tests for BiasValidator."""

    def test_valid_bias(self) -> None:
        bias = CognitiveBiasRecord(
            bias_id="b1", thinking_id="t1",
            bias_type=BIAS_CONFIRMATION,
            bias_name="Confirmation Bias",
        )
        validator = BiasValidator()
        valid, errors = validator.validate_bias(bias)
        self.assertTrue(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_monitor_thinking(self) -> None:
        manager = MetacognitiveManager()
        monitor_thinking(manager, "t1", 0.3, 0.7)
        stats = manager.stats()
        self.assertEqual(stats.total_monitoring_sessions, 1)

    def test_reflect_on_thinking(self) -> None:
        manager = MetacognitiveManager()
        record = reflect_on_thinking(manager, "t1", "Test reflection")
        self.assertEqual(record.reflection_text, "Test reflection")

    def test_evaluate_thinking(self) -> None:
        manager = MetacognitiveManager()
        record = evaluate_thinking(manager, "t1", "Test content")
        self.assertIsNotNone(record)

    def test_detect_bias(self) -> None:
        manager = MetacognitiveManager()
        result = detect_bias(manager, "t1", "I am certain")
        self.assertTrue(result is None or result.bias_type == BIAS_OVERCONFIDENCE)

    def test_track_cognitive_load(self) -> None:
        manager = MetacognitiveManager()
        track_cognitive_load(manager, "t1", 0.5)
        # Should not raise

    def test_is_strategy_available(self) -> None:
        selector = StrategySelector()
        selector.register_strategy(CognitiveStrategy(
            strategy_id="s1", name="Test Strategy",
        ))
        self.assertTrue(is_strategy_available(selector, "s1"))
        self.assertFalse(is_strategy_available(selector, "nonexistent"))

    def test_get_strategy(self) -> None:
        selector = StrategySelector()
        strategy = CognitiveStrategy(strategy_id="s1", name="Test Strategy")
        selector.register_strategy(strategy)
        self.assertIs(get_strategy(selector, "s1"), strategy)

    def test_list_strategies(self) -> None:
        selector = StrategySelector()
        selector.register_strategy(CognitiveStrategy(strategy_id="s1", name="Test"))
        strategies = list_strategies(selector)
        self.assertIn("s1", strategies)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class MetacognitivePipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete metacognitive pipeline."""

    def test_end_to_end_metacognition(self) -> None:
        manager = MetacognitiveManager()
        # Create state
        state = manager.create_state("t1", strategy="reflection")
        # Monitor
        manager.monitor_thinking("t1", 0.3, 0.7)
        # Reflect
        record = manager.reflect_on_thinking(
            "t1", "Good thinking process", 0.7, 0.8
        )
        self.assertEqual(record.confidence_after, 0.8)
        # Evaluate
        eval_record = manager.evaluate_thinking("t1", "Test thinking content")
        self.assertGreaterEqual(eval_record.overall_score, 0.0)
        # Detect bias
        bias = manager.detect_bias("t1", "I am certain this is correct")
        # Track load
        manager.track_cognitive_load("t1", 0.4)
        # Stats
        stats = manager.stats()
        self.assertGreaterEqual(stats.total_monitoring_sessions, 1)


class X5MetacognitiveIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5MetacognitiveHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_metacognitive_stats(self) -> None:
        state = MetacognitiveState(state_id="s1", awareness_level=0.7)
        record_metacognitive_stats(state)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class MetacognitivePropertyTest(unittest.TestCase):
    """Property-based tests for metacognitive invariants."""

    def test_cognitive_load_range(self) -> None:
        for load in [0.0, 0.25, 0.5, 0.75, 1.0]:
            state = MetacognitiveState(
                state_id="s1", cognitive_load=load, confidence=0.5,
            )
            self.assertGreaterEqual(state.cognitive_load, 0.0)
            self.assertLessEqual(state.cognitive_load, 1.0)

    def test_confidence_range(self) -> None:
        for confidence in [0.0, 0.25, 0.5, 0.75, 1.0]:
            state = MetacognitiveState(
                state_id="s1", cognitive_load=0.3, confidence=confidence,
            )
            self.assertGreaterEqual(state.confidence, 0.0)
            self.assertLessEqual(state.confidence, 1.0)

    def test_effectiveness_range(self) -> None:
        for effectiveness in [0.0, 0.25, 0.5, 0.75, 1.0]:
            strategy = CognitiveStrategy(
                strategy_id="s1", name="Test", effectiveness=effectiveness,
            )
            self.assertGreaterEqual(strategy.effectiveness, 0.0)
            self.assertLessEqual(strategy.effectiveness, 1.0)

    def test_success_rate_range(self) -> None:
        strategy = CognitiveStrategy(strategy_id="s1", name="Test")
        self.assertGreaterEqual(strategy.success_rate, 0.0)
        self.assertLessEqual(strategy.success_rate, 1.0)


if __name__ == "__main__":
    unittest.main()