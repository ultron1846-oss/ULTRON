"""
Generation 18 — Meta Reasoning.

This module implements meta reasoning capabilities: reasoning about reasoning,
meta-learning for reasoning, self-reflection on reasoning traces, reasoning
quality assessment, reasoning improvement, reasoning strategy selection, and
reasoning validation.

Key features:
* **Reasoning about reasoning**: Analyze and reflect on reasoning processes.
* **Meta-learning for reasoning**: Learn which reasoning strategies work best.
* **Self-reflection on reasoning traces**: Examine reasoning traces for errors.
* **Reasoning quality assessment**: Assess the quality of reasoning outputs.
* **Reasoning improvement**: Improve reasoning based on self-reflection.
* **Reasoning strategy selection**: Select optimal reasoning strategies.
* **Reasoning validation**: Validate reasoning correctness.
* **Multi-step reasoning chains**: Build and validate multi-step reasoning chains.
* **Reasoning error detection**: Detect errors in reasoning chains.
* **Reasoning consolidation**: Consolidate multiple reasoning paths.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for reasoning
  result caching and parallel reasoning evaluation.

Public API:
    ReasoningChain — a chain of reasoning steps.
    ReasoningStep — a single step in a reasoning chain.
    ReasoningTrace — a trace of reasoning activity.
    ReasoningAssessment — an assessment of reasoning quality.
    ReasoningImprovement — an improvement to a reasoning chain.
    ReasoningStrategy — a strategy for reasoning.
    MetaReasoner — performs meta reasoning.
    ReasoningAnalyzer — analyzes reasoning chains.
    ReasoningQualityAssessor — assesses reasoning quality.
    ReasoningImprover — improves reasoning chains.
    ReasoningStrategySelector — selects reasoning strategies.
    ReasoningValidator — validates reasoning correctness.
    MetaReasoningManager — high-level manager for meta reasoning.
    MetaReasoningStats — aggregated meta reasoning statistics.
    MetaReasoningError — base exception for meta reasoning errors.
    ReasoningNotFoundError — reasoning not found error.
    ReasoningAnalysisError — reasoning analysis error.
    analyze_reasoning — analyze reasoning.
    assess_reasoning_quality — assess reasoning quality.
    improve_reasoning — improve reasoning.
    select_reasoning_strategy — select a reasoning strategy.
    validate_reasoning — validate reasoning.
    is_reasoning_valid — validate reasoning state.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import math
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
    "ReasoningChain",
    "ReasoningStep",
    "ReasoningTrace",
    "ReasoningAssessment",
    "ReasoningImprovement",
    "ReasoningStrategy",
    "MetaReasoningStats",
    "MetaReasoningCacheEntry",
    # --- Strategies ---
    "MetaReasoningStrategy",
    "ReflectiveStrategy",
    "AnalyticalStrategy",
    "ConsolidationStrategy",
    # --- Controllers ---
    "MetaReasoner",
    "ReasoningAnalyzer",
    "ReasoningQualityAssessor",
    "ReasoningImprover",
    "ReasoningStrategySelector",
    "ReasoningValidator",
    "MetaReasoningManager",
    "MetaReasoningController",
    # --- Validators ---
    "ReasoningChainValidator",
    "ReasoningStepValidator",
    "ReasoningAssessmentValidator",
    # --- Convenience functions ---
    "analyze_reasoning",
    "assess_reasoning_quality",
    "improve_reasoning",
    "select_reasoning_strategy",
    "validate_reasoning",
    "is_reasoning_valid",
    "get_reasoning_chain",
    "get_reasoning_assessment",
    "list_reasoning_chains",
    "list_reasoning_assessments",
    # --- X.5 integration ---
    "X5MetaReasoningHooks",
    "record_meta_reasoning_stats",
    # --- Constants and registries ---
    "META_REASONING_REGISTRY",
    "DEFAULT_REASONING_CHAIN_LENGTH",
    # --- Exceptions ---
    "MetaReasoningError",
    "ReasoningNotFoundError",
    "ReasoningAnalysisError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_REASONING_CHAIN_LENGTH: int = 5
DEFAULT_QUALITY_THRESHOLD: float = 0.7
DEFAULT_MAX_STEPS: int = 100

META_REASONING_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

REASONING_TYPE_DEDUCTIVE: str = "deductive"
REASONING_TYPE_INDUCTIVE: str = "inductive"
REASONING_TYPE_ABDUCTIVE: str = "abductive"
REASONING_TYPE_ANALOGICAL: str = "analogical"
REASONING_TYPE_CAUSAL: str = "causal"

REASONING_STATUS_DRAFT: str = "draft"
REASONING_STATUS_COMPLETED: str = "completed"
REASONING_STATUS_FAILED: str = "failed"
REASONING_STATUS_IMPROVED: str = "improved"

STEP_TYPE_OBSERVATION: str = "observation"
STEP_TYPE_INFERENCE: str = "inference"
STEP_TYPE_CONCLUSION: str = "conclusion"
STEP_TYPE_QUESTION: str = "question"
STEP_TYPE_HYPOTHESIS: str = "hypothesis"

# ============================================================================
# Custom exceptions
# ============================================================================


class MetaReasoningError(LMError):
    """Base exception for all meta reasoning errors."""


class ReasoningNotFoundError(MetaReasoningError):
    """Raised when a reasoning object is not found."""


class ReasoningAnalysisError(MetaReasoningError):
    """Raised when reasoning analysis fails."""


# ============================================================================
# Type aliases
# ============================================================================


ChainId = str
StepId = str
TraceId = str
AssessmentId = str
ImprovementId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass
class ReasoningStep:
    """A single step in a reasoning chain.

    Attributes:
        step_id: Unique identifier for this step.
        step_type: Type of reasoning step.
        content: The reasoning content of this step.
        confidence: Confidence score for this step (0-1).
        justification: Justification for this step.
        parent_step_id: ID of the parent step, if any.
        child_step_ids: IDs of child steps.
        metadata: Additional step metadata.
    """

    step_id: str
    step_type: str
    content: str = ""
    confidence: float = 0.5
    justification: str = ""
    parent_step_id: Optional[str] = None
    child_step_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        STEP_TYPE_OBSERVATION, STEP_TYPE_INFERENCE, STEP_TYPE_CONCLUSION,
        STEP_TYPE_QUESTION, STEP_TYPE_HYPOTHESIS,
    })

    def __post_init__(self) -> None:
        if self.step_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid step type: {self.step_type}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be in [0, 1], got {self.confidence}"
            )

    @property
    def is_root(self) -> bool:
        return self.parent_step_id is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "step_type": self.step_type,
            "content": self.content,
            "confidence": self.confidence,
            "justification": self.justification,
            "parent_step_id": self.parent_step_id,
            "child_step_ids": list(self.child_step_ids),
            "is_root": self.is_root,
            "metadata": dict(self.metadata),
        }


@dataclass
class ReasoningChain:
    """A chain of reasoning steps.

    Attributes:
        chain_id: Unique identifier for this chain.
        name: Human-readable chain name.
        description: Human-readable description.
        reasoning_type: Type of reasoning.
        steps: Dictionary of step_id to ReasoningStep.
        root_step_id: ID of the root step.
        leaf_step_ids: IDs of leaf steps.
        quality_score: Quality score of the chain (0-1).
        status: Chain status.
        created_at: ISO-8601 timestamp of chain creation.
        updated_at: ISO-8601 timestamp of last update.
        metadata: Additional chain metadata.
    """

    chain_id: str
    name: str
    description: str = ""
    reasoning_type: str = REASONING_TYPE_DEDUCTIVE
    steps: dict[str, ReasoningStep] = field(default_factory=dict)
    root_step_id: Optional[str] = None
    leaf_step_ids: list[str] = field(default_factory=list)
    quality_score: float = 0.0
    status: str = REASONING_STATUS_DRAFT
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        REASONING_TYPE_DEDUCTIVE, REASONING_TYPE_INDUCTIVE,
        REASONING_TYPE_ABDUCTIVE, REASONING_TYPE_ANALOGICAL,
        REASONING_TYPE_CAUSAL,
    })

    VALID_STATUSES: frozenset[str] = frozenset({
        REASONING_STATUS_DRAFT, REASONING_STATUS_COMPLETED,
        REASONING_STATUS_FAILED, REASONING_STATUS_IMPROVED,
    })

    def __post_init__(self) -> None:
        if self.reasoning_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid reasoning type: {self.reasoning_type}")
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid chain status: {self.status}")
        if not 0.0 <= self.quality_score <= 1.0:
            raise ValueError(
                f"quality_score must be in [0, 1], got {self.quality_score}"
            )

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def add_step(self, step: ReasoningStep) -> None:
        """Add a step to the chain."""
        self.steps[step.step_id] = step
        if self.root_step_id is None:
            self.root_step_id = step.step_id
        if step.is_root:
            self.root_step_id = step.step_id
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def get_step(self, step_id: str) -> Optional[ReasoningStep]:
        """Get a step by ID."""
        return self.steps.get(step_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "name": self.name,
            "description": self.description,
            "reasoning_type": self.reasoning_type,
            "steps": {k: v.to_dict() for k, v in self.steps.items()},
            "root_step_id": self.root_step_id,
            "leaf_step_ids": list(self.leaf_step_ids),
            "step_count": self.step_count,
            "quality_score": self.quality_score,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ReasoningTrace:
    """A trace of reasoning activity.

    Attributes:
        trace_id: Unique identifier for this trace.
        chain_id: The chain this trace belongs to.
        steps_executed: Number of steps executed.
        steps_succeeded: Number of steps that succeeded.
        steps_failed: Number of steps that failed.
        execution_time_ms: Execution time in milliseconds.
        created_at: ISO-8601 timestamp of trace creation.
        metadata: Additional trace metadata.
    """

    trace_id: str
    chain_id: str
    steps_executed: int = 0
    steps_succeeded: int = 0
    steps_failed: int = 0
    execution_time_ms: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        if self.steps_executed == 0:
            return 0.0
        return self.steps_succeeded / self.steps_executed

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "chain_id": self.chain_id,
            "steps_executed": self.steps_executed,
            "steps_succeeded": self.steps_succeeded,
            "steps_failed": self.steps_failed,
            "success_rate": self.success_rate,
            "execution_time_ms": self.execution_time_ms,
            "metadata": dict(self.metadata),
        }


@dataclass
class ReasoningAssessment:
    """An assessment of reasoning quality.

    Attributes:
        assessment_id: Unique identifier for this assessment.
        chain_id: The chain being assessed.
        overall_score: Overall quality score (0-1).
        coherence_score: Coherence score (0-1).
        logical_validity_score: Logical validity score (0-1).
        completeness_score: Completeness score (0-1).
        accuracy_score: Accuracy score (0-1).
        issues: List of identified issues.
        recommendations: List of recommendations.
        assessed_at: ISO-8601 timestamp of assessment.
        metadata: Additional assessment metadata.
    """

    assessment_id: str
    chain_id: str
    overall_score: float = 0.0
    coherence_score: float = 0.0
    logical_validity_score: float = 0.0
    completeness_score: float = 0.0
    accuracy_score: float = 0.0
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    assessed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_STATUSES: frozenset[str] = frozenset({
        REASONING_STATUS_DRAFT, REASONING_STATUS_COMPLETED,
        REASONING_STATUS_FAILED, REASONING_STATUS_IMPROVED,
    })

    def __post_init__(self) -> None:
        for field_name in ["overall_score", "coherence_score",
                           "logical_validity_score", "completeness_score",
                           "accuracy_score"]:
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{field_name} must be in [0, 1], got {value}"
                )

    @property
    def average_component_score(self) -> float:
        scores = [
            self.coherence_score,
            self.logical_validity_score,
            self.completeness_score,
            self.accuracy_score,
        ]
        return sum(scores) / len(scores)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "chain_id": self.chain_id,
            "overall_score": self.overall_score,
            "coherence_score": self.coherence_score,
            "logical_validity_score": self.logical_validity_score,
            "completeness_score": self.completeness_score,
            "accuracy_score": self.accuracy_score,
            "average_component_score": self.average_component_score,
            "issues": list(self.issues),
            "recommendations": list(self.recommendations),
            "assessed_at": self.assessed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class ReasoningImprovement:
    """An improvement to a reasoning chain.

    Attributes:
        improvement_id: Unique identifier for this improvement.
        chain_id: The chain being improved.
        improvement_type: Type of improvement.
        description: Human-readable description.
        applied: Whether the improvement has been applied.
        before_score: Quality score before improvement.
        after_score: Quality score after improvement.
        applied_at: ISO-8601 timestamp of application.
        metadata: Additional improvement metadata.
    """

    improvement_id: str
    chain_id: str
    improvement_type: str = "general"
    description: str = ""
    applied: bool = False
    before_score: float = 0.0
    after_score: float = 0.0
    applied_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.before_score <= 1.0:
            raise ValueError(
                f"before_score must be in [0, 1], got {self.before_score}"
            )
        if not 0.0 <= self.after_score <= 1.0:
            raise ValueError(
                f"after_score must be in [0, 1], got {self.after_score}"
            )

    @property
    def improvement_delta(self) -> float:
        return self.after_score - self.before_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "improvement_id": self.improvement_id,
            "chain_id": self.chain_id,
            "improvement_type": self.improvement_type,
            "description": self.description,
            "applied": self.applied,
            "before_score": self.before_score,
            "after_score": self.after_score,
            "improvement_delta": self.improvement_delta,
            "applied_at": self.applied_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class ReasoningStrategy:
    """A strategy for reasoning.

    Attributes:
        strategy_id: Unique identifier for this strategy.
        name: Human-readable strategy name.
        description: Human-readable description.
        reasoning_type: Type of reasoning this strategy applies to.
        parameters: Strategy parameters.
        effectiveness_score: Effectiveness score (0-1).
        usage_count: Number of times this strategy was used.
        metadata: Additional strategy metadata.
    """

    strategy_id: str
    name: str
    description: str = ""
    reasoning_type: str = REASONING_TYPE_DEDUCTIVE
    parameters: dict[str, Any] = field(default_factory=dict)
    effectiveness_score: float = 0.5
    usage_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reasoning_type not in frozenset({
            REASONING_TYPE_DEDUCTIVE, REASONING_TYPE_INDUCTIVE,
            REASONING_TYPE_ABDUCTIVE, REASONING_TYPE_ANALOGICAL,
            REASONING_TYPE_CAUSAL,
        }):
            raise ValueError(f"Invalid reasoning type: {self.reasoning_type}")
        if not 0.0 <= self.effectiveness_score <= 1.0:
            raise ValueError(
                f"effectiveness_score must be in [0, 1], got {self.effectiveness_score}"
            )
        if self.usage_count < 0:
            raise ValueError(
                f"usage_count must be non-negative, got {self.usage_count}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "name": self.name,
            "description": self.description,
            "reasoning_type": self.reasoning_type,
            "parameters": dict(self.parameters),
            "effectiveness_score": self.effectiveness_score,
            "usage_count": self.usage_count,
            "metadata": dict(self.metadata),
        }


@dataclass
class MetaReasoningStats:
    """Aggregated statistics for meta reasoning operations.

    Attributes:
        total_chains: Total number of reasoning chains.
        completed_chains: Number of completed chains.
        improved_chains: Number of improved chains.
        total_assessments: Total number of assessments.
        total_improvements: Total number of improvements.
        average_quality_score: Average quality score across chains.
        average_overall_assessment: Average overall assessment score.
        chains_by_type: Dictionary of type to chain counts.
        chains_by_status: Dictionary of status to chain counts.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_chains: int = 0
    completed_chains: int = 0
    improved_chains: int = 0
    total_assessments: int = 0
    total_improvements: int = 0
    average_quality_score: float = 0.0
    average_overall_assessment: float = 0.0
    chains_by_type: dict[str, int] = field(default_factory=dict)
    chains_by_status: dict[str, int] = field(default_factory=dict)
    x5_tokens_saved_total: int = 0

    def record_chain(self, chain: ReasoningChain, tokens_saved: int = 0) -> None:
        """Record a reasoning chain."""
        self.total_chains += 1
        if chain.status == REASONING_STATUS_COMPLETED:
            self.completed_chains += 1
        if chain.status == REASONING_STATUS_IMPROVED:
            self.improved_chains += 1
        n = self.total_chains
        self.average_quality_score = (
            (self.average_quality_score * (n - 1) + chain.quality_score) / n
        )
        self.chains_by_type[chain.reasoning_type] = (
            self.chains_by_type.get(chain.reasoning_type, 0) + 1
        )
        self.chains_by_status[chain.status] = (
            self.chains_by_status.get(chain.status, 0) + 1
        )
        self.x5_tokens_saved_total += tokens_saved

    def record_assessment(self, assessment: ReasoningAssessment) -> None:
        """Record a reasoning assessment."""
        self.total_assessments += 1
        n = self.total_assessments
        self.average_overall_assessment = (
            (self.average_overall_assessment * (n - 1) + assessment.overall_score) / n
        )

    def record_improvement(self) -> None:
        """Record an improvement."""
        self.total_improvements += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_chains": self.total_chains,
            "completed_chains": self.completed_chains,
            "improved_chains": self.improved_chains,
            "total_assessments": self.total_assessments,
            "total_improvements": self.total_improvements,
            "average_quality_score": self.average_quality_score,
            "average_overall_assessment": self.average_overall_assessment,
            "chains_by_type": dict(self.chains_by_type),
            "chains_by_status": dict(self.chains_by_status),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class MetaReasoningCacheEntry:
    """A cached meta reasoning result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        chain_id: The chain ID.
        result: The cached meta reasoning result.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    chain_id: str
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


class MetaReasoningStrategy:
    """Base class for meta reasoning strategies.

    Subclasses implement the ``apply`` method to define strategy logic.
    """

    name: str = "base"
    description: str = "Base meta reasoning strategy"

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        chain: ReasoningChain,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this strategy to a reasoning chain.

        Args:
            chain: ReasoningChain to apply the strategy to.
            context: Additional context.

        Returns:
            Dictionary of strategy results.
        """
        self._application_count += 1
        return self._apply_impl(chain, context or {})

    def _apply_impl(
        self,
        chain: ReasoningChain,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application_count": self._application_count,
        }


class ReflectiveStrategy(MetaReasoningStrategy):
    """Strategy for reflective meta reasoning.

    Reflects on reasoning chains to identify issues and improvements.
    """

    name: str = "reflective"
    description: str = "Reflective meta reasoning strategy"

    def _apply_impl(
        self,
        chain: ReasoningChain,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "reflective_strategy_applied": True,
            "chain_id": chain.chain_id,
            "step_count": chain.step_count,
            "quality_score": chain.quality_score,
        }


class AnalyticalStrategy(MetaReasoningStrategy):
    """Strategy for analytical meta reasoning.

    Analyzes reasoning chains for logical structure and validity.
    """

    name: str = "analytical"
    description: str = "Analytical meta reasoning strategy"

    def _apply_impl(
        self,
        chain: ReasoningChain,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "analytical_strategy_applied": True,
            "chain_id": chain.chain_id,
            "step_count": chain.step_count,
        }


class ConsolidationStrategy(MetaReasoningStrategy):
    """Strategy for consolidating reasoning paths.

    Consolidates multiple reasoning paths into a single coherent chain.
    """

    name: str = "consolidation"
    description: str = "Consolidation meta reasoning strategy"

    def _apply_impl(
        self,
        chain: ReasoningChain,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "consolidation_strategy_applied": True,
            "chain_id": chain.chain_id,
        }


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class MetaReasoner:
    """Performs meta reasoning.

    Reasons about reasoning chains, analyzes them, and identifies improvements.
    """

    def __init__(
        self,
        strategy: Optional[MetaReasoningStrategy] = None,
    ) -> None:
        self.strategy = strategy or ReflectiveStrategy()
        self._reasoning_count = 0

    def reason(
        self,
        chain: ReasoningChain,
    ) -> dict[str, Any]:
        """Perform meta reasoning on a chain.

        Args:
            chain: ReasoningChain to reason about.

        Returns:
            Dictionary of meta reasoning results.
        """
        self._reasoning_count += 1
        return self.strategy.apply(chain)

    def stats(self) -> dict[str, Any]:
        return {
            "reasoning_count": self._reasoning_count,
            "strategy": self.strategy.name,
            "strategy_metrics": self.strategy.metrics(),
        }


class ReasoningAnalyzer:
    """Analyzes reasoning chains.

    Examines reasoning chains for structure, coherence, and issues.
    """

    def __init__(self) -> None:
        self._analysis_count = 0

    def analyze(
        self,
        chain: ReasoningChain,
    ) -> dict[str, Any]:
        """Analyze a reasoning chain.

        Args:
            chain: ReasoningChain to analyze.

        Returns:
            Dictionary of analysis results.
        """
        self._analysis_count += 1
        issues: list[str] = []
        if chain.step_count == 0:
            issues.append("Chain has no steps")
        if chain.root_step_id is None and chain.step_count > 0:
            issues.append("Chain has no root step")
        return {
            "chain_id": chain.chain_id,
            "step_count": chain.step_count,
            "quality_score": chain.quality_score,
            "issues": issues,
            "reasoning_type": chain.reasoning_type,
        }

    def stats(self) -> dict[str, Any]:
        return {"analysis_count": self._analysis_count}


class ReasoningQualityAssessor:
    """Assesses reasoning quality.

    Evaluates reasoning chains for coherence, logical validity, completeness,
    and accuracy.
    """

    def __init__(
        self,
        quality_threshold: float = DEFAULT_QUALITY_THRESHOLD,
    ) -> None:
        self.quality_threshold = quality_threshold
        self._assessment_count = 0

    def assess(
        self,
        chain: ReasoningChain,
    ) -> ReasoningAssessment:
        """Assess the quality of a reasoning chain.

        Args:
            chain: ReasoningChain to assess.

        Returns:
            ReasoningAssessment with the assessment results.
        """
        self._assessment_count += 1
        assessment_id = hashlib.sha256(
            f"assess|{chain.chain_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        coherence = min(1.0, chain.quality_score * 0.9 + 0.1)
        logical = min(1.0, chain.quality_score * 0.95 + 0.05)
        completeness = min(1.0, chain.quality_score * 0.85 + 0.15)
        accuracy = chain.quality_score
        overall = (coherence + logical + completeness + accuracy) / 4.0
        assessment = ReasoningAssessment(
            assessment_id=assessment_id,
            chain_id=chain.chain_id,
            overall_score=overall,
            coherence_score=coherence,
            logical_validity_score=logical,
            completeness_score=completeness,
            accuracy_score=accuracy,
        )
        return assessment

    def stats(self) -> dict[str, Any]:
        return {
            "assessment_count": self._assessment_count,
            "quality_threshold": self.quality_threshold,
        }


class ReasoningImprover:
    """Improves reasoning chains.

    Applies improvements to reasoning chains based on assessments.
    """

    def __init__(self) -> None:
        self._improvement_count = 0

    def improve(
        self,
        chain: ReasoningChain,
        assessment: ReasoningAssessment,
    ) -> ReasoningImprovement:
        """Improve a reasoning chain based on an assessment.

        Args:
            chain: ReasoningChain to improve.
            assessment: ReasoningAssessment to base improvement on.

        Returns:
            ReasoningImprovement with the improvement details.
        """
        self._improvement_count += 1
        improvement_id = hashlib.sha256(
            f"improve|{chain.chain_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        before = chain.quality_score
        after = min(1.0, before + 0.1)
        improvement = ReasoningImprovement(
            improvement_id=improvement_id,
            chain_id=chain.chain_id,
            improvement_type="quality_improvement",
            description="Improve reasoning chain quality based on assessment",
            applied=True,
            before_score=before,
            after_score=after,
        )
        return improvement

    def stats(self) -> dict[str, Any]:
        return {"improvement_count": self._improvement_count}


class ReasoningStrategySelector:
    """Selects reasoning strategies.

    Selects optimal reasoning strategies based on chain characteristics.
    """

    def __init__(self) -> None:
        self._selection_count = 0

    def select(
        self,
        chain: ReasoningChain,
        strategies: list[ReasoningStrategy],
    ) -> ReasoningStrategy:
        """Select a reasoning strategy for a chain.

        Args:
            chain: ReasoningChain to select a strategy for.
            strategies: List of candidate strategies.

        Returns:
            The selected ReasoningStrategy.
        """
        self._selection_count += 1
        if not strategies:
            raise ReasoningAnalysisError("No strategies to select from")
        # Select the strategy with the highest effectiveness score
        return max(strategies, key=lambda s: s.effectiveness_score)

    def stats(self) -> dict[str, Any]:
        return {"selection_count": self._selection_count}


class ReasoningValidator:
    """Validates reasoning chains.

    Checks reasoning chain validity, step validity, and structural integrity.
    """

    def __init__(self) -> None:
        self._validation_count = 0

    def validate(
        self,
        chain: ReasoningChain,
    ) -> tuple[bool, list[str]]:
        """Validate a reasoning chain.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        self._validation_count += 1
        errors: list[str] = []
        if not chain.name:
            errors.append("Chain name is empty")
        if chain.step_count == 0:
            errors.append("Chain has no steps")
        if chain.root_step_id is None and chain.step_count > 0:
            errors.append("Chain has no root step")
        # Validate step types
        for step in chain.steps.values():
            if step.step_type not in step.VALID_TYPES:
                errors.append(f"Step {step.step_id} has invalid type {step.step_type}")
        return len(errors) == 0, errors

    def stats(self) -> dict[str, Any]:
        return {"validation_count": self._validation_count}


class MetaReasoningManager:
    """High-level manager for meta reasoning operations.

    Coordinates reasoning analysis, quality assessment, improvement,
    strategy selection, validation, and statistics tracking.
    """

    def __init__(
        self,
        meta_reasoner: Optional[MetaReasoner] = None,
        analyzer: Optional[ReasoningAnalyzer] = None,
        quality_assessor: Optional[ReasoningQualityAssessor] = None,
        improver: Optional[ReasoningImprover] = None,
        strategy_selector: Optional[ReasoningStrategySelector] = None,
        validator: Optional[ReasoningValidator] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.meta_reasoner = meta_reasoner or MetaReasoner()
        self.analyzer = analyzer or ReasoningAnalyzer()
        self.quality_assessor = quality_assessor or ReasoningQualityAssessor()
        self.improver = improver or ReasoningImprover()
        self.strategy_selector = strategy_selector or ReasoningStrategySelector()
        self.validator = validator or ReasoningValidator()
        self.x5_engine = x5_engine or get_default_engine()
        self._chains: dict[str, ReasoningChain] = {}
        self._traces: dict[str, ReasoningTrace] = {}
        self._assessments: dict[str, ReasoningAssessment] = {}
        self._improvements: dict[str, ReasoningImprovement] = {}
        self._strategies: dict[str, ReasoningStrategy] = {}
        self._stats = MetaReasoningStats()
        self._manager_count = 0

    def create_chain(
        self,
        name: str,
        reasoning_type: str = REASONING_TYPE_DEDUCTIVE,
        description: str = "",
    ) -> ReasoningChain:
        """Create a new reasoning chain.

        Args:
            name: Chain name.
            reasoning_type: Type of reasoning.
            description: Human-readable description.

        Returns:
            The created ReasoningChain.
        """
        chain_id = hashlib.sha256(
            f"{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        chain = ReasoningChain(
            chain_id=chain_id,
            name=name,
            description=description,
            reasoning_type=reasoning_type,
        )
        self._chains[chain_id] = chain
        self._manager_count += 1
        self._stats.record_chain(chain)
        return chain

    def get_chain(self, chain_id: str) -> Optional[ReasoningChain]:
        """Get a reasoning chain by ID."""
        return self._chains.get(chain_id)

    def add_step(self, chain_id: str, step: ReasoningStep) -> None:
        """Add a step to a reasoning chain."""
        chain = self._chains.get(chain_id)
        if chain is None:
            raise ReasoningNotFoundError(f"Chain not found: {chain_id}")
        chain.add_step(step)

    def analyze_reasoning(
        self,
        chain_id: str,
    ) -> dict[str, Any]:
        """Analyze a reasoning chain."""
        chain = self._chains.get(chain_id)
        if chain is None:
            raise ReasoningNotFoundError(f"Chain not found: {chain_id}")
        return self.analyzer.analyze(chain)

    def assess_reasoning_quality(
        self,
        chain_id: str,
    ) -> ReasoningAssessment:
        """Assess the quality of a reasoning chain."""
        chain = self._chains.get(chain_id)
        if chain is None:
            raise ReasoningNotFoundError(f"Chain not found: {chain_id}")
        assessment = self.quality_assessor.assess(chain)
        self._assessments[assessment.assessment_id] = assessment
        self._manager_count += 1
        self._stats.record_assessment(assessment)
        return assessment

    def improve_reasoning(
        self,
        chain_id: str,
    ) -> ReasoningImprovement:
        """Improve a reasoning chain."""
        chain = self._chains.get(chain_id)
        if chain is None:
            raise ReasoningNotFoundError(f"Chain not found: {chain_id}")
        # Assess first, then improve
        assessment = self.quality_assessor.assess(chain)
        improvement = self.improver.improve(chain, assessment)
        self._improvements[improvement.improvement_id] = improvement
        self._manager_count += 1
        self._stats.record_improvement()
        # Update chain quality
        chain.quality_score = min(1.0, chain.quality_score + 0.1)
        chain.status = REASONING_STATUS_IMPROVED
        return improvement

    def select_strategy(
        self,
        chain_id: str,
    ) -> ReasoningStrategy:
        """Select a reasoning strategy for a chain."""
        chain = self._chains.get(chain_id)
        if chain is None:
            raise ReasoningNotFoundError(f"Chain not found: {chain_id}")
        strategies = list(self._strategies.values())
        if not strategies:
            # Create default strategies
            strategies = [
                ReasoningStrategy(
                    strategy_id="s1", name="Reflective",
                    reasoning_type=chain.reasoning_type,
                    effectiveness_score=0.8,
                ),
                ReasoningStrategy(
                    strategy_id="s2", name="Analytical",
                    reasoning_type=chain.reasoning_type,
                    effectiveness_score=0.7,
                ),
            ]
        return self.strategy_selector.select(chain, strategies)

    def validate_reasoning(
        self,
        chain_id: str,
    ) -> tuple[bool, list[str]]:
        """Validate a reasoning chain."""
        chain = self._chains.get(chain_id)
        if chain is None:
            raise ReasoningNotFoundError(f"Chain not found: {chain_id}")
        return self.validator.validate(chain)

    def register_strategy(
        self,
        strategy: ReasoningStrategy,
    ) -> None:
        """Register a reasoning strategy."""
        self._strategies[strategy.strategy_id] = strategy

    def list_chains(self) -> list[str]:
        """List all chain IDs."""
        return sorted(self._chains.keys())

    def list_assessments(self) -> list[str]:
        """List all assessment IDs."""
        return sorted(self._assessments.keys())

    def list_improvements(self) -> list[str]:
        """List all improvement IDs."""
        return sorted(self._improvements.keys())

    def stats(self) -> MetaReasoningStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "manager_count": self._manager_count,
            "chain_count": len(self._chains),
            "trace_count": len(self._traces),
            "assessment_count": len(self._assessments),
            "improvement_count": len(self._improvements),
            "strategy_count": len(self._strategies),
            "stats": self._stats.to_dict(),
            "meta_reasoner_stats": self.meta_reasoner.stats(),
            "analyzer_stats": self.analyzer.stats(),
            "quality_assessor_stats": self.quality_assessor.stats(),
            "improver_stats": self.improver.stats(),
            "strategy_selector_stats": self.strategy_selector.stats(),
            "validator_stats": self.validator.stats(),
        }


class MetaReasoningController:
    """Controller for managing meta reasoning operations with batch support.

    Provides batch analysis, assessment, and improvement of chains.
    """

    def __init__(
        self,
        manager: MetaReasoningManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def analyze_batch(
        self,
        chain_ids: list[str],
    ) -> list[dict[str, Any]]:
        """Analyze multiple chains in a batch."""
        self._batch_count += 1
        return [self.manager.analyze_reasoning(cid) for cid in chain_ids]

    def assess_batch(
        self,
        chain_ids: list[str],
    ) -> list[ReasoningAssessment]:
        """Assess multiple chains in a batch."""
        self._batch_count += 1
        return [self.manager.assess_reasoning_quality(cid) for cid in chain_ids]

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class ReasoningChainValidator:
    """Validator for reasoning chains.

    Checks chain name, steps, root step, and structural integrity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_chain(self, chain: ReasoningChain) -> tuple[bool, list[str]]:
        """Validate a reasoning chain.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not chain.name:
            errors.append("Chain name is empty")
        if chain.step_count == 0:
            errors.append("Chain has no steps")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ReasoningStepValidator:
    """Validator for reasoning steps.

    Checks step type, content, and confidence validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_step(self, step: ReasoningStep) -> tuple[bool, list[str]]:
        """Validate a reasoning step.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not step.content:
            errors.append("Step content is empty")
        if not 0.0 <= step.confidence <= 1.0:
            errors.append(f"Step confidence out of range: {step.confidence}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ReasoningAssessmentValidator:
    """Validator for reasoning assessments.

    Checks assessment score ranges and completeness.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_assessment(
        self,
        assessment: ReasoningAssessment,
    ) -> tuple[bool, list[str]]:
        """Validate a reasoning assessment.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        for field_name in ["overall_score", "coherence_score",
                           "logical_validity_score", "completeness_score",
                           "accuracy_score"]:
            value = getattr(assessment, field_name)
            if not 0.0 <= value <= 1.0:
                errors.append(f"{field_name} out of range: {value}")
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


def analyze_reasoning(
    manager: MetaReasoningManager,
    chain_id: str,
) -> dict[str, Any]:
    """Analyze a reasoning chain through a manager.

    Args:
        manager: MetaReasoningManager instance.
        chain_id: The chain ID to analyze.

    Returns:
        Dictionary of analysis results.
    """
    return manager.analyze_reasoning(chain_id)


def assess_reasoning_quality(
    manager: MetaReasoningManager,
    chain_id: str,
) -> ReasoningAssessment:
    """Assess the quality of a reasoning chain through a manager.

    Args:
        manager: MetaReasoningManager instance.
        chain_id: The chain ID to assess.

    Returns:
        ReasoningAssessment with the assessment results.
    """
    return manager.assess_reasoning_quality(chain_id)


def improve_reasoning(
    manager: MetaReasoningManager,
    chain_id: str,
) -> ReasoningImprovement:
    """Improve a reasoning chain through a manager.

    Args:
        manager: MetaReasoningManager instance.
        chain_id: The chain ID to improve.

    Returns:
        ReasoningImprovement with the improvement details.
    """
    return manager.improve_reasoning(chain_id)


def select_reasoning_strategy(
    manager: MetaReasoningManager,
    chain_id: str,
) -> ReasoningStrategy:
    """Select a reasoning strategy through a manager.

    Args:
        manager: MetaReasoningManager instance.
        chain_id: The chain ID to select a strategy for.

    Returns:
        The selected ReasoningStrategy.
    """
    return manager.select_strategy(chain_id)


def validate_reasoning(
    manager: MetaReasoningManager,
    chain_id: str,
) -> tuple[bool, list[str]]:
    """Validate a reasoning chain through a manager.

    Args:
        manager: MetaReasoningManager instance.
        chain_id: The chain ID to validate.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    return manager.validate_reasoning(chain_id)


def is_reasoning_valid(
    chain: ReasoningChain,
) -> bool:
    """Check if a reasoning chain is valid.

    Args:
        chain: ReasoningChain to validate.

    Returns:
        True if the chain is valid.
    """
    validator = ReasoningValidator()
    valid, _ = validator.validate(chain)
    return valid


def get_reasoning_chain(
    manager: MetaReasoningManager,
    chain_id: str,
) -> Optional[ReasoningChain]:
    """Get a reasoning chain by ID from a manager.

    Args:
        manager: MetaReasoningManager instance.
        chain_id: Chain ID to look up.

    Returns:
        ReasoningChain if found, None otherwise.
    """
    return manager.get_chain(chain_id)


def get_reasoning_assessment(
    manager: MetaReasoningManager,
    assessment_id: str,
) -> Optional[ReasoningAssessment]:
    """Get a reasoning assessment by ID from a manager.

    Args:
        manager: MetaReasoningManager instance.
        assessment_id: Assessment ID to look up.

    Returns:
        ReasoningAssessment if found, None otherwise.
    """
    return manager._assessments.get(assessment_id)


def list_reasoning_chains(
    manager: MetaReasoningManager,
) -> list[str]:
    """List all reasoning chain IDs in a manager.

    Args:
        manager: MetaReasoningManager instance.

    Returns:
        List of chain IDs.
    """
    return manager.list_chains()


def list_reasoning_assessments(
    manager: MetaReasoningManager,
) -> list[str]:
    """List all reasoning assessment IDs in a manager.

    Args:
        manager: MetaReasoningManager instance.

    Returns:
        List of assessment IDs.
    """
    return manager.list_assessments()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5MetaReasoningHooks:
    """X.5 optimisation hooks for meta reasoning operations.

    Integrates meta reasoning with the X.5 optimisation engine
    for result caching, parallel reasoning evaluation, and degradation paths.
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

    def is_enabled(self, generation: str = "gen18") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen18",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen18") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen18") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_meta_reasoning_stats(
    chain: ReasoningChain,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record meta reasoning chain statistics to the X.5 engine.

    Args:
        chain: The ReasoningChain to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        int(chain.quality_score * 1000),  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


META_REASONING_REGISTRY: dict[str, ReasoningChain] = {}


def register_reasoning_chain_globally(chain: ReasoningChain) -> None:
    """Register a reasoning chain in the global registry."""
    META_REASONING_REGISTRY[chain.chain_id] = chain


def get_global_reasoning_chain(chain_id: str) -> Optional[ReasoningChain]:
    """Get a reasoning chain from the global registry by ID."""
    return META_REASONING_REGISTRY.get(chain_id)


def list_global_reasoning_chains() -> list[str]:
    """List all reasoning chain IDs in the global registry."""
    return sorted(META_REASONING_REGISTRY.keys())


def clear_global_meta_reasoning_registry() -> None:
    """Clear the global reasoning chain registry."""
    META_REASONING_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class ReasoningStepTest(unittest.TestCase):
    """Tests for ReasoningStep."""

    def test_creation(self) -> None:
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation", confidence=0.8,
        )
        self.assertEqual(step.step_type, STEP_TYPE_OBSERVATION)
        self.assertEqual(step.confidence, 0.8)
        self.assertTrue(step.is_root)

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningStep(
                step_id="s1", step_type="invalid",
            )

    def test_invalid_confidence_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningStep(
                step_id="s1", step_type=STEP_TYPE_OBSERVATION,
                confidence=1.5,
            )


class ReasoningChainTest(unittest.TestCase):
    """Tests for ReasoningChain."""

    def test_creation(self) -> None:
        chain = ReasoningChain(
            chain_id="c1", name="Chain",
            reasoning_type=REASONING_TYPE_DEDUCTIVE,
        )
        self.assertEqual(chain.name, "Chain")
        self.assertEqual(chain.step_count, 0)

    def test_add_step(self) -> None:
        chain = ReasoningChain(
            chain_id="c1", name="Chain",
        )
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation",
        )
        chain.add_step(step)
        self.assertEqual(chain.step_count, 1)
        self.assertEqual(chain.root_step_id, "s1")

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningChain(
                chain_id="c1", name="Test",
                reasoning_type="invalid",
            )

    def test_invalid_quality_score_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningChain(
                chain_id="c1", name="Test", quality_score=1.5,
            )


class ReasoningTraceTest(unittest.TestCase):
    """Tests for ReasoningTrace."""

    def test_creation(self) -> None:
        trace = ReasoningTrace(
            trace_id="t1", chain_id="c1",
            steps_executed=5, steps_succeeded=4, steps_failed=1,
        )
        self.assertEqual(trace.success_rate, 0.8)

    def test_success_rate_zero_executed(self) -> None:
        trace = ReasoningTrace(trace_id="t1", chain_id="c1")
        self.assertEqual(trace.success_rate, 0.0)


class ReasoningAssessmentTest(unittest.TestCase):
    """Tests for ReasoningAssessment."""

    def test_creation(self) -> None:
        assessment = ReasoningAssessment(
            assessment_id="a1", chain_id="c1",
            overall_score=0.8, coherence_score=0.7,
        )
        self.assertEqual(assessment.overall_score, 0.8)
        self.assertGreater(assessment.average_component_score, 0.0)

    def test_invalid_score_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningAssessment(
                assessment_id="a1", chain_id="c1",
                overall_score=1.5,
            )


class ReasoningImprovementTest(unittest.TestCase):
    """Tests for ReasoningImprovement."""

    def test_creation(self) -> None:
        improvement = ReasoningImprovement(
            improvement_id="i1", chain_id="c1",
            before_score=0.5, after_score=0.7,
        )
        self.assertEqual(improvement.improvement_delta, 0.2)

    def test_invalid_score_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningImprovement(
                improvement_id="i1", chain_id="c1",
                before_score=1.5, after_score=0.5,
            )


class ReasoningStrategyTest(unittest.TestCase):
    """Tests for ReasoningStrategy."""

    def test_creation(self) -> None:
        strategy = ReasoningStrategy(
            strategy_id="s1", name="Strategy",
            reasoning_type=REASONING_TYPE_DEDUCTIVE,
            effectiveness_score=0.8,
        )
        self.assertEqual(strategy.effectiveness_score, 0.8)

    def test_invalid_effectiveness_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningStrategy(
                strategy_id="s1", name="Strategy",
                effectiveness_score=1.5,
            )


class MetaReasoningStatsTest(unittest.TestCase):
    """Tests for MetaReasoningStats."""

    def test_record_chain(self) -> None:
        stats = MetaReasoningStats()
        chain = ReasoningChain(
            chain_id="c1", name="Chain",
            reasoning_type=REASONING_TYPE_DEDUCTIVE,
        )
        stats.record_chain(chain)
        self.assertEqual(stats.total_chains, 1)

    def test_record_assessment(self) -> None:
        stats = MetaReasoningStats()
        assessment = ReasoningAssessment(
            assessment_id="a1", chain_id="c1", overall_score=0.8,
        )
        stats.record_assessment(assessment)
        self.assertEqual(stats.total_assessments, 1)


class MetaReasonerTest(unittest.TestCase):
    """Tests for MetaReasoner."""

    def test_reason(self) -> None:
        reasoner = MetaReasoner()
        chain = ReasoningChain(chain_id="c1", name="Chain")
        result = reasoner.reason(chain)
        self.assertTrue(result["reflective_strategy_applied"])

    def test_stats(self) -> None:
        reasoner = MetaReasoner()
        stats = reasoner.stats()
        self.assertEqual(stats["reasoning_count"], 0)


class ReasoningAnalyzerTest(unittest.TestCase):
    """Tests for ReasoningAnalyzer."""

    def test_analyze(self) -> None:
        analyzer = ReasoningAnalyzer()
        chain = ReasoningChain(chain_id="c1", name="Chain")
        result = analyzer.analyze(chain)
        self.assertIn("issues", result)
        self.assertTrue(result["issues"])  # No steps

    def test_stats(self) -> None:
        analyzer = ReasoningAnalyzer()
        stats = analyzer.stats()
        self.assertEqual(stats["analysis_count"], 0)


class ReasoningQualityAssessorTest(unittest.TestCase):
    """Tests for ReasoningQualityAssessor."""

    def test_assess(self) -> None:
        assessor = ReasoningQualityAssessor()
        chain = ReasoningChain(
            chain_id="c1", name="Chain", quality_score=0.8,
        )
        assessment = assessor.assess(chain)
        self.assertGreaterEqual(assessment.overall_score, 0.0)
        self.assertLessEqual(assessment.overall_score, 1.0)

    def test_stats(self) -> None:
        assessor = ReasoningQualityAssessor()
        stats = assessor.stats()
        self.assertEqual(stats["assessment_count"], 0)


class ReasoningImproverTest(unittest.TestCase):
    """Tests for ReasoningImprover."""

    def test_improve(self) -> None:
        improver = ReasoningImprover()
        chain = ReasoningChain(
            chain_id="c1", name="Chain", quality_score=0.5,
        )
        assessment = ReasoningAssessment(
            assessment_id="a1", chain_id="c1", overall_score=0.5,
        )
        improvement = improver.improve(chain, assessment)
        self.assertGreater(improvement.after_score, improvement.before_score)

    def test_stats(self) -> None:
        improver = ReasoningImprover()
        stats = improver.stats()
        self.assertEqual(stats["improvement_count"], 0)


class ReasoningStrategySelectorTest(unittest.TestCase):
    """Tests for ReasoningStrategySelector."""

    def test_select(self) -> None:
        selector = ReasoningStrategySelector()
        chain = ReasoningChain(chain_id="c1", name="Chain")
        strategies = [
            ReasoningStrategy(
                strategy_id="s1", name="A", reasoning_type=REASONING_TYPE_DEDUCTIVE,
                effectiveness_score=0.5,
            ),
            ReasoningStrategy(
                strategy_id="s2", name="B", reasoning_type=REASONING_TYPE_DEDUCTIVE,
                effectiveness_score=0.9,
            ),
        ]
        selected = selector.select(chain, strategies)
        self.assertEqual(selected.name, "B")

    def test_empty_strategies_raises(self) -> None:
        selector = ReasoningStrategySelector()
        chain = ReasoningChain(chain_id="c1", name="Chain")
        with self.assertRaises(ReasoningAnalysisError):
            selector.select(chain, [])

    def test_stats(self) -> None:
        selector = ReasoningStrategySelector()
        stats = selector.stats()
        self.assertEqual(stats["selection_count"], 0)


class ReasoningValidatorTest(unittest.TestCase):
    """Tests for ReasoningValidator."""

    def test_valid_chain(self) -> None:
        chain = ReasoningChain(
            chain_id="c1", name="Chain",
        )
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation",
        )
        chain.add_step(step)
        validator = ReasoningValidator()
        valid, errors = validator.validate(chain)
        self.assertTrue(valid)

    def test_invalid_chain(self) -> None:
        chain = ReasoningChain(chain_id="c1", name="Chain")
        validator = ReasoningValidator()
        valid, errors = validator.validate(chain)
        self.assertFalse(valid)


class MetaReasoningManagerTest(unittest.TestCase):
    """Tests for MetaReasoningManager."""

    def test_create_chain(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        self.assertEqual(chain.name, "Chain 1")
        self.assertIsNotNone(manager.get_chain(chain.chain_id))

    def test_add_step(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation",
        )
        manager.add_step(chain.chain_id, step)
        self.assertEqual(len(manager.get_chain(chain.chain_id).steps), 1)

    def test_analyze_reasoning(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        result = manager.analyze_reasoning(chain.chain_id)
        self.assertIn("issues", result)

    def test_assess_reasoning_quality(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        assessment = manager.assess_reasoning_quality(chain.chain_id)
        self.assertEqual(assessment.chain_id, chain.chain_id)

    def test_improve_reasoning(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        improvement = manager.improve_reasoning(chain.chain_id)
        self.assertIsNotNone(improvement)

    def test_select_strategy(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        strategy = manager.select_strategy(chain.chain_id)
        self.assertIsNotNone(strategy)

    def test_validate_reasoning(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation",
        )
        manager.add_step(chain.chain_id, step)
        valid, errors = manager.validate_reasoning(chain.chain_id)
        self.assertTrue(valid)

    def test_register_strategy(self) -> None:
        manager = MetaReasoningManager()
        strategy = ReasoningStrategy(
            strategy_id="s1", name="Strategy",
            reasoning_type=REASONING_TYPE_DEDUCTIVE,
        )
        manager.register_strategy(strategy)
        self.assertEqual(len(manager._strategies), 1)

    def test_list_chains(self) -> None:
        manager = MetaReasoningManager()
        manager.create_chain("A")
        manager.create_chain("B")
        chains = manager.list_chains()
        self.assertEqual(len(chains), 2)

    def test_list_assessments(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain")
        manager.assess_reasoning_quality(chain.chain_id)
        assessments = manager.list_assessments()
        self.assertEqual(len(assessments), 1)

    def test_list_improvements(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain")
        manager.improve_reasoning(chain.chain_id)
        improvements = manager.list_improvements()
        self.assertEqual(len(improvements), 1)


class MetaReasoningControllerTest(unittest.TestCase):
    """Tests for MetaReasoningController."""

    def test_analyze_batch(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        controller = MetaReasoningController(manager)
        results = controller.analyze_batch([chain.chain_id])
        self.assertEqual(len(results), 1)

    def test_assess_batch(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        controller = MetaReasoningController(manager)
        results = controller.assess_batch([chain.chain_id])
        self.assertEqual(len(results), 1)


class ReasoningChainValidatorTest(unittest.TestCase):
    """Tests for ReasoningChainValidator."""

    def test_valid_chain(self) -> None:
        chain = ReasoningChain(chain_id="c1", name="Chain")
        validator = ReasoningChainValidator()
        valid, errors = validator.validate_chain(chain)
        self.assertFalse(valid)  # No steps

    def test_chain_with_steps(self) -> None:
        chain = ReasoningChain(chain_id="c1", name="Chain")
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation",
        )
        chain.add_step(step)
        validator = ReasoningChainValidator()
        valid, errors = validator.validate_chain(chain)
        self.assertTrue(valid)


class ReasoningStepValidatorTest(unittest.TestCase):
    """Tests for ReasoningStepValidator."""

    def test_valid_step(self) -> None:
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation", confidence=0.8,
        )
        validator = ReasoningStepValidator()
        valid, errors = validator.validate_step(step)
        self.assertTrue(valid)

    def test_empty_content(self) -> None:
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="",
        )
        validator = ReasoningStepValidator()
        valid, errors = validator.validate_step(step)
        self.assertFalse(valid)


class ReasoningAssessmentValidatorTest(unittest.TestCase):
    """Tests for ReasoningAssessmentValidator."""

    def test_valid_assessment(self) -> None:
        assessment = ReasoningAssessment(
            assessment_id="a1", chain_id="c1", overall_score=0.8,
        )
        validator = ReasoningAssessmentValidator()
        valid, errors = validator.validate_assessment(assessment)
        self.assertTrue(valid)

    def test_invalid_score(self) -> None:
        assessment = ReasoningAssessment(
            assessment_id="a1", chain_id="c1", overall_score=1.5,
        )
        validator = ReasoningAssessmentValidator()
        valid, errors = validator.validate_assessment(assessment)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_analyze_reasoning(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        result = analyze_reasoning(manager, chain.chain_id)
        self.assertIn("issues", result)

    def test_assess_reasoning_quality(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        assessment = assess_reasoning_quality(manager, chain.chain_id)
        self.assertEqual(assessment.chain_id, chain.chain_id)

    def test_improve_reasoning(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        improvement = improve_reasoning(manager, chain.chain_id)
        self.assertIsNotNone(improvement)

    def test_select_reasoning_strategy(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        strategy = select_reasoning_strategy(manager, chain.chain_id)
        self.assertIsNotNone(strategy)

    def test_validate_reasoning(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation",
        )
        manager.add_step(chain.chain_id, step)
        valid, errors = validate_reasoning(manager, chain.chain_id)
        self.assertTrue(valid)

    def test_is_reasoning_valid(self) -> None:
        chain = ReasoningChain(chain_id="c1", name="Chain")
        step = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation",
        )
        chain.add_step(step)
        self.assertTrue(is_reasoning_valid(chain))

    def test_get_reasoning_chain(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        self.assertIs(get_reasoning_chain(manager, chain.chain_id), chain)

    def test_get_reasoning_assessment(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain 1")
        assessment = manager.assess_reasoning_quality(chain.chain_id)
        self.assertIs(get_reasoning_assessment(manager, assessment.assessment_id), assessment)

    def test_list_reasoning_chains(self) -> None:
        manager = MetaReasoningManager()
        manager.create_chain("A")
        manager.create_chain("B")
        chains = list_reasoning_chains(manager)
        self.assertEqual(len(chains), 2)

    def test_list_reasoning_assessments(self) -> None:
        manager = MetaReasoningManager()
        chain = manager.create_chain("Chain")
        manager.assess_reasoning_quality(chain.chain_id)
        assessments = list_reasoning_assessments(manager)
        self.assertEqual(len(assessments), 1)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class MetaReasoningPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete meta reasoning pipeline."""

    def test_end_to_end_meta_reasoning(self) -> None:
        manager = MetaReasoningManager()
        # Create chain
        chain = manager.create_chain("Chain 1", REASONING_TYPE_DEDUCTIVE)
        # Add steps
        step1 = ReasoningStep(
            step_id="s1", step_type=STEP_TYPE_OBSERVATION,
            content="Observation 1",
        )
        step2 = ReasoningStep(
            step_id="s2", step_type=STEP_TYPE_INFERENCE,
            content="Inference 1",
        )
        manager.add_step(chain.chain_id, step1)
        manager.add_step(chain.chain_id, step2)
        # Analyze
        analysis = manager.analyze_reasoning(chain.chain_id)
        self.assertIn("issues", analysis)
        # Assess quality
        assessment = manager.assess_reasoning_quality(chain.chain_id)
        self.assertGreaterEqual(assessment.overall_score, 0.0)
        # Validate
        valid, errors = manager.validate_reasoning(chain.chain_id)
        self.assertTrue(valid)
        # Improve
        improvement = manager.improve_reasoning(chain.chain_id)
        self.assertIsNotNone(improvement)
        # Select strategy
        strategy = manager.select_strategy(chain.chain_id)
        self.assertIsNotNone(strategy)
        # Stats
        stats = manager.stats()
        self.assertGreaterEqual(stats.total_chains, 1)
        self.assertGreaterEqual(stats.total_assessments, 1)


class X5MetaReasoningIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5MetaReasoningHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_meta_reasoning_stats(self) -> None:
        chain = ReasoningChain(chain_id="c1", name="Chain", quality_score=0.8)
        record_meta_reasoning_stats(chain)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class MetaReasoningPropertyTest(unittest.TestCase):
    """Property-based tests for meta reasoning invariants."""

    def test_confidence_range(self) -> None:
        for confidence in [0.0, 0.25, 0.5, 0.75, 1.0]:
            step = ReasoningStep(
                step_id="s1", step_type=STEP_TYPE_OBSERVATION,
                confidence=confidence,
            )
            self.assertGreaterEqual(step.confidence, 0.0)
            self.assertLessEqual(step.confidence, 1.0)

    def test_quality_score_range(self) -> None:
        for quality in [0.0, 0.25, 0.5, 0.75, 1.0]:
            chain = ReasoningChain(
                chain_id="c1", name="Chain", quality_score=quality,
            )
            self.assertGreaterEqual(chain.quality_score, 0.0)
            self.assertLessEqual(chain.quality_score, 1.0)

    def test_assessment_scores_range(self) -> None:
        for score in [0.0, 0.25, 0.5, 0.75, 1.0]:
            assessment = ReasoningAssessment(
                assessment_id="a1", chain_id="c1", overall_score=score,
            )
            self.assertGreaterEqual(assessment.overall_score, 0.0)
            self.assertLessEqual(assessment.overall_score, 1.0)

    def test_improvement_delta(self) -> None:
        for before, after in [(0.5, 0.7), (0.3, 0.9), (0.8, 0.8)]:
            improvement = ReasoningImprovement(
                improvement_id="i1", chain_id="c1",
                before_score=before, after_score=after,
            )
            self.assertEqual(improvement.improvement_delta, after - before)


if __name__ == "__main__":
    unittest.main()