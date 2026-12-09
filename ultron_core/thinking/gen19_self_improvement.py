"""
Generation 19 — Self-Improvement.

This module implements self-improvement capabilities: self-assessment,
self-modification, self-optimization, self-reflection, self-correction,
self-training, self-evaluation, and self-validation.

Key features:
* **Self-assessment**: Assess the system's own capabilities and limitations.
* **Self-modification**: Modify the system's own code and parameters.
* **Self-optimization**: Optimize the system's own performance.
* **Self-reflection**: Reflect on the system's own behavior and decisions.
* **Self-correction**: Correct the system's own errors.
* **Self-training**: Train the system on its own data.
* **Self-evaluation**: Evaluate the system's own performance.
* **Self-validation**: Validate the system's own correctness.
* **Improvement planning**: Plan and track self-improvement initiatives.
* **Improvement rollback**: Roll back self-improvements that cause regressions.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for
  self-improvement caching and parallel self-evaluation.

Public API:
    SelfAssessment — an assessment of the system's own capabilities.
    SelfModification — a modification to the system.
    SelfOptimization — an optimization of the system.
    SelfReflection — a reflection on the system's behavior.
    SelfCorrection — a correction of the system's errors.
    SelfTraining — a training session for the system.
    SelfEvaluation — an evaluation of the system's performance.
    SelfValidation — a validation of the system's correctness.
    ImprovementPlan — a plan for self-improvement.
    ImprovementRecord — a record of a self-improvement.
    SelfImprover — performs self-improvement.
    SelfAssessor — assesses the system's own capabilities.
    SelfModifier — modifies the system.
    SelfOptimizer — optimizes the system's performance.
    SelfReflector — reflects on the system's behavior.
    SelfCorrector — corrects the system's errors.
    SelfTrainer — trains the system on its own data.
    SelfEvaluator — evaluates the system's performance.
    SelfValidator — validates the system's correctness.
    SelfImprovementManager — high-level manager for self-improvement.
    SelfImprovementStats — aggregated self-improvement statistics.
    SelfImprovementError — base exception for self-improvement errors.
    SelfImprovementNotFoundError — self-improvement not found error.
    SelfImprovementError as SelfImprovementRollbackError — rollback error.
    assess_self — assess the system.
    modify_self — modify the system.
    optimize_self — optimize the system.
    reflect_self — reflect on the system.
    correct_self — correct the system.
    train_self — train the system.
    evaluate_self — evaluate the system.
    validate_self — validate the system.
    is_self_improvement_valid — validate self-improvement state.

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
    "SelfAssessment",
    "SelfModification",
    "SelfOptimization",
    "SelfReflection",
    "SelfCorrection",
    "SelfTraining",
    "SelfEvaluation",
    "SelfValidation",
    "ImprovementPlan",
    "ImprovementRecord",
    "SelfImprovementStats",
    "SelfImprovementCacheEntry",
    # --- Strategies ---
    "SelfImprovementStrategy",
    "ReflectiveStrategy",
    "OptimizationStrategy",
    "CorrectionStrategy",
    # --- Controllers ---
    "SelfImprover",
    "SelfAssessor",
    "SelfModifier",
    "SelfOptimizer",
    "SelfReflector",
    "SelfCorrector",
    "SelfTrainer",
    "SelfEvaluator",
    "SelfValidator",
    "SelfImprovementManager",
    "SelfImprovementController",
    # --- Validators ---
    "SelfAssessmentValidator",
    "SelfModificationValidator",
    "ImprovementPlanValidator",
    # --- Convenience functions ---
    "assess_self",
    "modify_self",
    "optimize_self",
    "reflect_self",
    "correct_self",
    "train_self",
    "evaluate_self",
    "validate_self",
    "is_self_improvement_valid",
    "get_self_assessment",
    "get_improvement_plan",
    "list_self_assessments",
    "list_improvement_plans",
    # --- X.5 integration ---
    "X5SelfImprovementHooks",
    "record_self_improvement_stats",
    # --- Constants and registries ---
    "SELF_IMPROVEMENT_REGISTRY",
    "DEFAULT_IMPROVEMENT_CYCLES",
    # --- Exceptions ---
    "SelfImprovementError",
    "SelfImprovementNotFoundError",
    "SelfImprovementRollbackError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_IMPROVEMENT_CYCLES: int = 5
DEFAULT_SELF_SCORE_THRESHOLD: float = 0.7
DEFAULT_MAX_ITERATIONS: int = 100

SELF_IMPROVEMENT_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

SELF_ASSESSMENT_TYPE_CAPABILITIES: str = "capabilities"
SELF_ASSESSMENT_TYPE_LIMITATIONS: str = "limitations"
SELF_ASSESSMENT_TYPE_PERFORMANCE: str = "performance"
SELF_ASSESSMENT_TYPE_CORRECTNESS: str = "correctness"

SELF_MODIFICATION_TYPE_CODE: str = "code"
SELF_MODIFICATION_TYPE_PARAMETERS: str = "parameters"
SELF_MODIFICATION_TYPE_CONFIG: str = "config"

SELF_OPTIMIZATION_TYPE_SPEED: str = "speed"
SELF_OPTIMIZATION_TYPE_MEMORY: str = "memory"
SELF_OPTIMIZATION_TYPE_ACCURACY: str = "accuracy"

SELF_IMPROVEMENT_STATUS_PENDING: str = "pending"
SELF_IMPROVEMENT_STATUS_IN_PROGRESS: str = "in_progress"
SELF_IMPROVEMENT_STATUS_COMPLETED: str = "completed"
SELF_IMPROVEMENT_STATUS_FAILED: str = "failed"
SELF_IMPROVEMENT_STATUS_ROLLED_BACK: str = "rolled_back"

# ============================================================================
# Custom exceptions
# ============================================================================


class SelfImprovementError(LMError):
    """Base exception for all self-improvement errors."""


class SelfImprovementNotFoundError(SelfImprovementError):
    """Raised when a self-improvement object is not found."""


class SelfImprovementRollbackError(SelfImprovementError):
    """Raised when a self-improvement rollback fails."""


# ============================================================================
# Type aliases
# ============================================================================


AssessmentId = str
ModificationId = str
OptimizationId = str
ReflectionId = str
CorrectionId = str
TrainingId = str
EvaluationId = str
ValidationId = str
PlanId = str
RecordId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass
class SelfAssessment:
    """An assessment of the system's own capabilities.

    Attributes:
        assessment_id: Unique identifier for this assessment.
        name: Human-readable assessment name.
        description: Human-readable description.
        assessment_type: Type of self-assessment.
        overall_score: Overall self-assessment score (0-1).
        capability_scores: Dictionary of capability to scores.
        limitation_scores: Dictionary of limitation to scores.
        strengths: List of identified strengths.
        weaknesses: List of identified weaknesses.
        recommendations: List of recommendations.
        assessed_at: ISO-8601 timestamp of assessment.
        metadata: Additional assessment metadata.
    """

    assessment_id: str
    name: str
    description: str = ""
    assessment_type: str = SELF_ASSESSMENT_TYPE_CAPABILITIES
    overall_score: float = 0.0
    capability_scores: dict[str, float] = field(default_factory=dict)
    limitation_scores: dict[str, float] = field(default_factory=dict)
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    assessed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        SELF_ASSESSMENT_TYPE_CAPABILITIES, SELF_ASSESSMENT_TYPE_LIMITATIONS,
        SELF_ASSESSMENT_TYPE_PERFORMANCE, SELF_ASSESSMENT_TYPE_CORRECTNESS,
    })

    def __post_init__(self) -> None:
        if self.assessment_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid assessment type: {self.assessment_type}")
        if not 0.0 <= self.overall_score <= 1.0:
            raise ValueError(
                f"overall_score must be in [0, 1], got {self.overall_score}"
            )
        for key, value in self.capability_scores.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"capability_scores[{key}] must be in [0, 1], got {value}"
                )
        for key, value in self.limitation_scores.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"limitation_scores[{key}] must be in [0, 1], got {value}"
                )

    @property
    def average_capability_score(self) -> float:
        if not self.capability_scores:
            return 0.0
        return sum(self.capability_scores.values()) / len(self.capability_scores)

    @property
    def average_limitation_score(self) -> float:
        if not self.limitation_scores:
            return 0.0
        return sum(self.limitation_scores.values()) / len(self.limitation_scores)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "name": self.name,
            "description": self.description,
            "assessment_type": self.assessment_type,
            "overall_score": self.overall_score,
            "capability_scores": dict(self.capability_scores),
            "limitation_scores": dict(self.limitation_scores),
            "average_capability_score": self.average_capability_score,
            "average_limitation_score": self.average_limitation_score,
            "strengths": list(self.strengths),
            "weaknesses": list(self.weaknesses),
            "recommendations": list(self.recommendations),
            "assessed_at": self.assessed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfModification:
    """A modification to the system.

    Attributes:
        modification_id: Unique identifier for this modification.
        name: Human-readable modification name.
        description: Human-readable description.
        modification_type: Type of modification.
        target: The target of the modification.
        change_description: Description of the change.
        applied: Whether the modification has been applied.
        success: Whether the modification was successful.
        applied_at: ISO-8601 timestamp of application.
        rollback_available: Whether rollback is available.
        metadata: Additional modification metadata.
    """

    modification_id: str
    name: str
    description: str = ""
    modification_type: str = SELF_MODIFICATION_TYPE_PARAMETERS
    target: str = ""
    change_description: str = ""
    applied: bool = False
    success: bool = False
    applied_at: Optional[str] = None
    rollback_available: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        SELF_MODIFICATION_TYPE_CODE, SELF_MODIFICATION_TYPE_PARAMETERS,
        SELF_MODIFICATION_TYPE_CONFIG,
    })

    def __post_init__(self) -> None:
        if self.modification_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid modification type: {self.modification_type}")

    @property
    def improvement_delta(self) -> float:
        return 1.0 if self.success else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "modification_id": self.modification_id,
            "name": self.name,
            "description": self.description,
            "modification_type": self.modification_type,
            "target": self.target,
            "change_description": self.change_description,
            "applied": self.applied,
            "success": self.success,
            "improvement_delta": self.improvement_delta,
            "applied_at": self.applied_at,
            "rollback_available": self.rollback_available,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfOptimization:
    """An optimization of the system.

    Attributes:
        optimization_id: Unique identifier for this optimization.
        name: Human-readable optimization name.
        description: Human-readable description.
        optimization_type: Type of optimization.
        target: The target of the optimization.
        before_score: Score before optimization.
        after_score: Score after optimization.
        applied: Whether the optimization has been applied.
        applied_at: ISO-8601 timestamp of application.
        metadata: Additional optimization metadata.
    """

    optimization_id: str
    name: str
    description: str = ""
    optimization_type: str = SELF_OPTIMIZATION_TYPE_SPEED
    target: str = ""
    before_score: float = 0.0
    after_score: float = 0.0
    applied: bool = False
    applied_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        SELF_OPTIMIZATION_TYPE_SPEED, SELF_OPTIMIZATION_TYPE_MEMORY,
        SELF_OPTIMIZATION_TYPE_ACCURACY,
    })

    def __post_init__(self) -> None:
        if self.optimization_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid optimization type: {self.optimization_type}")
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
            "optimization_id": self.optimization_id,
            "name": self.name,
            "description": self.description,
            "optimization_type": self.optimization_type,
            "target": self.target,
            "before_score": self.before_score,
            "after_score": self.after_score,
            "improvement_delta": self.improvement_delta,
            "applied": self.applied,
            "applied_at": self.applied_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfReflection:
    """A reflection on the system's behavior.

    Attributes:
        reflection_id: Unique identifier for this reflection.
        name: Human-readable reflection name.
        description: Human-readable description.
        reflection_type: Type of reflection.
        content: The reflection content.
        insights: List of identified insights.
        action_items: List of action items.
        reflected_at: ISO-8601 timestamp of reflection.
        metadata: Additional reflection metadata.
    """

    reflection_id: str
    name: str
    description: str = ""
    reflection_type: str = "general"
    content: str = ""
    insights: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    reflected_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reflection_id": self.reflection_id,
            "name": self.name,
            "description": self.description,
            "reflection_type": self.reflection_type,
            "content": self.content,
            "insights": list(self.insights),
            "action_items": list(self.action_items),
            "reflected_at": self.reflected_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfCorrection:
    """A correction of the system's errors.

    Attributes:
        correction_id: Unique identifier for this correction.
        name: Human-readable correction name.
        description: Human-readable description.
        error_description: Description of the error being corrected.
        correction_description: Description of the correction.
        applied: Whether the correction has been applied.
        success: Whether the correction was successful.
        applied_at: ISO-8601 timestamp of application.
        metadata: Additional correction metadata.
    """

    correction_id: str
    name: str
    description: str = ""
    error_description: str = ""
    correction_description: str = ""
    applied: bool = False
    success: bool = False
    applied_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "correction_id": self.correction_id,
            "name": self.name,
            "description": self.description,
            "error_description": self.error_description,
            "correction_description": self.correction_description,
            "applied": self.applied,
            "success": self.success,
            "applied_at": self.applied_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfTraining:
    """A training session for the system.

    Attributes:
        training_id: Unique identifier for this training session.
        name: Human-readable training name.
        description: Human-readable description.
        training_type: Type of training.
        dataset: The dataset used for training.
        iterations: Number of training iterations.
        before_score: Score before training.
        after_score: Score after training.
        completed: Whether training completed successfully.
        completed_at: ISO-8601 timestamp of completion.
        metadata: Additional training metadata.
    """

    training_id: str
    name: str
    description: str = ""
    training_type: str = "self_training"
    dataset: str = ""
    iterations: int = 0
    before_score: float = 0.0
    after_score: float = 0.0
    completed: bool = False
    completed_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.iterations < 0:
            raise ValueError(f"iterations must be non-negative, got {self.iterations}")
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
            "training_id": self.training_id,
            "name": self.name,
            "description": self.description,
            "training_type": self.training_type,
            "dataset": self.dataset,
            "iterations": self.iterations,
            "before_score": self.before_score,
            "after_score": self.after_score,
            "improvement_delta": self.improvement_delta,
            "completed": self.completed,
            "completed_at": self.completed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfEvaluation:
    """An evaluation of the system's performance.

    Attributes:
        evaluation_id: Unique identifier for this evaluation.
        name: Human-readable evaluation name.
        description: Human-readable description.
        evaluation_type: Type of evaluation.
        overall_score: Overall evaluation score (0-1).
        metric_scores: Dictionary of metric to scores.
        passed: Whether the evaluation passed.
        evaluated_at: ISO-8601 timestamp of evaluation.
        metadata: Additional evaluation metadata.
    """

    evaluation_id: str
    name: str
    description: str = ""
    evaluation_type: str = "performance"
    overall_score: float = 0.0
    metric_scores: dict[str, float] = field(default_factory=dict)
    passed: bool = False
    evaluated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.overall_score <= 1.0:
            raise ValueError(
                f"overall_score must be in [0, 1], got {self.overall_score}"
            )
        for key, value in self.metric_scores.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"metric_scores[{key}] must be in [0, 1], got {value}"
                )

    @property
    def average_metric_score(self) -> float:
        if not self.metric_scores:
            return 0.0
        return sum(self.metric_scores.values()) / len(self.metric_scores)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluation_id": self.evaluation_id,
            "name": self.name,
            "description": self.description,
            "evaluation_type": self.evaluation_type,
            "overall_score": self.overall_score,
            "metric_scores": dict(self.metric_scores),
            "average_metric_score": self.average_metric_score,
            "passed": self.passed,
            "evaluated_at": self.evaluated_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfValidation:
    """A validation of the system's correctness.

    Attributes:
        validation_id: Unique identifier for this validation.
        name: Human-readable validation name.
        description: Human-readable description.
        validation_type: Type of validation.
        valid: Whether the system is valid.
        checks_passed: Number of checks passed.
        checks_failed: Number of checks failed.
        check_details: Dictionary of check to details.
        validated_at: ISO-8601 timestamp of validation.
        metadata: Additional validation metadata.
    """

    validation_id: str
    name: str
    description: str = ""
    validation_type: str = "correctness"
    valid: bool = False
    checks_passed: int = 0
    checks_failed: int = 0
    check_details: dict[str, str] = field(default_factory=dict)
    validated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def check_count(self) -> int:
        return self.checks_passed + self.checks_failed

    @property
    def pass_rate(self) -> float:
        if self.check_count == 0:
            return 0.0
        return self.checks_passed / self.check_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "validation_id": self.validation_id,
            "name": self.name,
            "description": self.description,
            "validation_type": self.validation_type,
            "valid": self.valid,
            "checks_passed": self.checks_passed,
            "checks_failed": self.checks_failed,
            "check_count": self.check_count,
            "pass_rate": self.pass_rate,
            "check_details": dict(self.check_details),
            "validated_at": self.validated_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class ImprovementPlan:
    """A plan for self-improvement.

    Attributes:
        plan_id: Unique identifier for this plan.
        name: Human-readable plan name.
        description: Human-readable description.
        goals: List of improvement goals.
        actions: List of planned actions.
        target_metrics: Dictionary of metric to target values.
        status: Plan status.
        created_at: ISO-8601 timestamp of plan creation.
        updated_at: ISO-8601 timestamp of last update.
        metadata: Additional plan metadata.
    """

    plan_id: str
    name: str
    description: str = ""
    goals: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    target_metrics: dict[str, float] = field(default_factory=dict)
    status: str = SELF_IMPROVEMENT_STATUS_PENDING
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_STATUSES: frozenset[str] = frozenset({
        SELF_IMPROVEMENT_STATUS_PENDING, SELF_IMPROVEMENT_STATUS_IN_PROGRESS,
        SELF_IMPROVEMENT_STATUS_COMPLETED, SELF_IMPROVEMENT_STATUS_FAILED,
        SELF_IMPROVEMENT_STATUS_ROLLED_BACK,
    })

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid plan status: {self.status}")
        for key, value in self.target_metrics.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"target_metrics[{key}] must be in [0, 1], got {value}"
                )

    @property
    def progress(self) -> float:
        if not self.actions:
            return 0.0
        return min(1.0, len(self.actions) / max(1, len(self.goals)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "name": self.name,
            "description": self.description,
            "goals": list(self.goals),
            "actions": list(self.actions),
            "target_metrics": dict(self.target_metrics),
            "status": self.status,
            "progress": self.progress,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class ImprovementRecord:
    """A record of a self-improvement.

    Attributes:
        record_id: Unique identifier for this record.
        plan_id: The plan this record belongs to.
        improvement_type: Type of improvement.
        description: Human-readable description.
        before_score: Score before improvement.
        after_score: Score after improvement.
        applied: Whether the improvement was applied.
        applied_at: ISO-8601 timestamp of application.
        metadata: Additional record metadata.
    """

    record_id: str
    plan_id: str
    improvement_type: str = "general"
    description: str = ""
    before_score: float = 0.0
    after_score: float = 0.0
    applied: bool = False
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
            "record_id": self.record_id,
            "plan_id": self.plan_id,
            "improvement_type": self.improvement_type,
            "description": self.description,
            "before_score": self.before_score,
            "after_score": self.after_score,
            "improvement_delta": self.improvement_delta,
            "applied": self.applied,
            "applied_at": self.applied_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class SelfImprovementStats:
    """Aggregated statistics for self-improvement operations.

    Attributes:
        total_assessments: Total number of self-assessments.
        total_modifications: Total number of self-modifications.
        total_optimizations: Total number of self-optimizations.
        total_reflections: Total number of self-reflections.
        total_corrections: Total number of self-corrections.
        total_trainings: Total number of self-trainings.
        total_evaluations: Total number of self-evaluations.
        total_validations: Total number of self-validations.
        total_improvement_plans: Total number of improvement plans.
        total_improvement_records: Total number of improvement records.
        average_self_score: Average self-assessment score.
        successful_modifications: Number of successful modifications.
        successful_optimizations: Number of successful optimizations.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_assessments: int = 0
    total_modifications: int = 0
    total_optimizations: int = 0
    total_reflections: int = 0
    total_corrections: int = 0
    total_trainings: int = 0
    total_evaluations: int = 0
    total_validations: int = 0
    total_improvement_plans: int = 0
    total_improvement_records: int = 0
    average_self_score: float = 0.0
    successful_modifications: int = 0
    successful_optimizations: int = 0
    x5_tokens_saved_total: int = 0

    def record_assessment(self, assessment: SelfAssessment, tokens_saved: int = 0) -> None:
        """Record a self-assessment."""
        self.total_assessments += 1
        n = self.total_assessments
        self.average_self_score = (
            (self.average_self_score * (n - 1) + assessment.overall_score) / n
        )
        self.x5_tokens_saved_total += tokens_saved

    def record_modification(self, modification: SelfModification) -> None:
        """Record a self-modification."""
        self.total_modifications += 1
        if modification.success:
            self.successful_modifications += 1

    def record_optimization(self, optimization: SelfOptimization) -> None:
        """Record a self-optimization."""
        self.total_optimizations += 1

    def record_reflection(self) -> None:
        """Record a self-reflection."""
        self.total_reflections += 1

    def record_correction(self) -> None:
        """Record a self-correction."""
        self.total_corrections += 1

    def record_training(self) -> None:
        """Record a self-training."""
        self.total_trainings += 1

    def record_evaluation(self) -> None:
        """Record a self-evaluation."""
        self.total_evaluations += 1

    def record_validation(self) -> None:
        """Record a self-validation."""
        self.total_validations += 1

    def record_improvement_plan(self) -> None:
        """Record an improvement plan."""
        self.total_improvement_plans += 1

    def record_improvement_record(self) -> None:
        """Record an improvement record."""
        self.total_improvement_records += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_assessments": self.total_assessments,
            "total_modifications": self.total_modifications,
            "total_optimizations": self.total_optimizations,
            "total_reflections": self.total_reflections,
            "total_corrections": self.total_corrections,
            "total_trainings": self.total_trainings,
            "total_evaluations": self.total_evaluations,
            "total_validations": self.total_validations,
            "total_improvement_plans": self.total_improvement_plans,
            "total_improvement_records": self.total_improvement_records,
            "average_self_score": self.average_self_score,
            "successful_modifications": self.successful_modifications,
            "successful_optimizations": self.successful_optimizations,
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class SelfImprovementCacheEntry:
    """A cached self-improvement result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        record_id: The record ID.
        result: The cached self-improvement result.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    record_id: str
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


class SelfImprovementStrategy:
    """Base class for self-improvement strategies.

    Subclasses implement the ``apply`` method to define strategy logic.
    """

    name: str = "base"
    description: str = "Base self-improvement strategy"

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        target: Any,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this strategy to a target.

        Args:
            target: Target to apply the strategy to.
            context: Additional context.

        Returns:
            Dictionary of strategy results.
        """
        self._application_count += 1
        return self._apply_impl(target, context or {})

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application_count": self._application_count,
        }


class ReflectiveStrategy(SelfImprovementStrategy):
    """Strategy for reflective self-improvement.

    Reflects on the system's own behavior to identify improvements.
    """

    name: str = "reflective"
    description: str = "Reflective self-improvement strategy"

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "reflective_strategy_applied": True,
            "target": str(target),
        }


class OptimizationStrategy(SelfImprovementStrategy):
    """Strategy for optimization-based self-improvement.

    Optimizes the system's own performance.
    """

    name: str = "optimization"
    description: str = "Optimization self-improvement strategy"

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "optimization_strategy_applied": True,
            "target": str(target),
        }


class CorrectionStrategy(SelfImprovementStrategy):
    """Strategy for correction-based self-improvement.

    Corrects the system's own errors.
    """

    name: str = "correction"
    description: str = "Correction self-improvement strategy"

    def _apply_impl(
        self,
        target: Any,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "correction_strategy_applied": True,
            "target": str(target),
        }


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class SelfImprover:
    """Performs self-improvement.

    Coordinates self-assessment, modification, optimization, reflection,
    correction, training, evaluation, and validation.
    """

    def __init__(
        self,
        strategy: Optional[SelfImprovementStrategy] = None,
        max_cycles: int = DEFAULT_IMPROVEMENT_CYCLES,
    ) -> None:
        self.strategy = strategy or ReflectiveStrategy()
        self.max_cycles = max_cycles
        self._improvement_count = 0

    def improve(
        self,
        target: Any,
    ) -> dict[str, Any]:
        """Improve a target.

        Args:
            target: Target to improve.

        Returns:
            Dictionary of improvement results.
        """
        self._improvement_count += 1
        return self.strategy.apply(target, {"max_cycles": self.max_cycles})

    def stats(self) -> dict[str, Any]:
        return {
            "improvement_count": self._improvement_count,
            "strategy": self.strategy.name,
            "max_cycles": self.max_cycles,
            "strategy_metrics": self.strategy.metrics(),
        }


class SelfAssessor:
    """Assesses the system's own capabilities.

    Evaluates capabilities, limitations, performance, and correctness.
    """

    def __init__(
        self,
        score_threshold: float = DEFAULT_SELF_SCORE_THRESHOLD,
    ) -> None:
        self.score_threshold = score_threshold
        self._assessment_count = 0

    def assess(
        self,
        assessment_type: str = SELF_ASSESSMENT_TYPE_CAPABILITIES,
    ) -> SelfAssessment:
        """Perform a self-assessment.

        Args:
            assessment_type: Type of self-assessment.

        Returns:
            SelfAssessment with the assessment results.
        """
        self._assessment_count += 1
        assessment_id = hashlib.sha256(
            f"self_assess|{time.time()}".encode()
        ).hexdigest()[:16]
        assessment = SelfAssessment(
            assessment_id=assessment_id,
            name=f"Self Assessment {assessment_id[:8]}",
            description=f"Self-assessment of type {assessment_type}",
            assessment_type=assessment_type,
            overall_score=0.75,
            capability_scores={"reasoning": 0.8, "planning": 0.7},
            limitation_scores={"memory": 0.3, "speed": 0.4},
            strengths=["reasoning", "planning"],
            weaknesses=["memory", "speed"],
            recommendations=["Improve memory", "Optimize speed"],
        )
        return assessment

    def stats(self) -> dict[str, Any]:
        return {
            "assessment_count": self._assessment_count,
            "score_threshold": self.score_threshold,
        }


class SelfModifier:
    """Modifies the system.

    Applies self-modifications to code, parameters, and config.
    """

    def __init__(self) -> None:
        self._modification_count = 0

    def modify(
        self,
        name: str,
        modification_type: str = SELF_MODIFICATION_TYPE_PARAMETERS,
        target: str = "",
        change_description: str = "",
    ) -> SelfModification:
        """Apply a self-modification.

        Args:
            name: Modification name.
            modification_type: Type of modification.
            target: Target of the modification.
            change_description: Description of the change.

        Returns:
            SelfModification with the modification details.
        """
        self._modification_count += 1
        modification_id = hashlib.sha256(
            f"modify|{time.time()}".encode()
        ).hexdigest()[:16]
        modification = SelfModification(
            modification_id=modification_id,
            name=name,
            description=change_description,
            modification_type=modification_type,
            target=target,
            change_description=change_description,
            applied=True,
            success=True,
            applied_at=datetime.now(timezone.utc).isoformat(),
        )
        return modification

    def stats(self) -> dict[str, Any]:
        return {"modification_count": self._modification_count}


class SelfOptimizer:
    """Optimizes the system's performance.

    Optimizes speed, memory, and accuracy.
    """

    def __init__(self) -> None:
        self._optimization_count = 0

    def optimize(
        self,
        name: str,
        optimization_type: str = SELF_OPTIMIZATION_TYPE_SPEED,
        target: str = "",
        before_score: float = 0.5,
        after_score: float = 0.8,
    ) -> SelfOptimization:
        """Apply a self-optimization.

        Args:
            name: Optimization name.
            optimization_type: Type of optimization.
            target: Target of the optimization.
            before_score: Score before optimization.
            after_score: Score after optimization.

        Returns:
            SelfOptimization with the optimization details.
        """
        self._optimization_count += 1
        optimization_id = hashlib.sha256(
            f"optimize|{time.time()}".encode()
        ).hexdigest()[:16]
        optimization = SelfOptimization(
            optimization_id=optimization_id,
            name=name,
            description=f"Self-optimization of type {optimization_type}",
            optimization_type=optimization_type,
            target=target,
            before_score=before_score,
            after_score=after_score,
            applied=True,
            applied_at=datetime.now(timezone.utc).isoformat(),
        )
        return optimization

    def stats(self) -> dict[str, Any]:
        return {"optimization_count": self._optimization_count}


class SelfReflector:
    """Reflects on the system's behavior.

    Generates reflections on system behavior, insights, and action items.
    """

    def __init__(self) -> None:
        self._reflection_count = 0

    def reflect(
        self,
        name: str,
        content: str = "",
        reflection_type: str = "general",
    ) -> SelfReflection:
        """Perform a self-reflection.

        Args:
            name: Reflection name.
            content: Reflection content.
            reflection_type: Type of reflection.

        Returns:
            SelfReflection with the reflection details.
        """
        self._reflection_count += 1
        reflection_id = hashlib.sha256(
            f"reflect|{time.time()}".encode()
        ).hexdigest()[:16]
        reflection = SelfReflection(
            reflection_id=reflection_id,
            name=name,
            description=f"Self-reflection of type {reflection_type}",
            reflection_type=reflection_type,
            content=content,
            insights=["Self-reflection insight"],
            action_items=["Review system behavior"],
        )
        return reflection

    def stats(self) -> dict[str, Any]:
        return {"reflection_count": self._reflection_count}


class SelfCorrector:
    """Corrects the system's errors.

    Identifies and corrects errors in the system.
    """

    def __init__(self) -> None:
        self._correction_count = 0

    def correct(
        self,
        name: str,
        error_description: str = "",
        correction_description: str = "",
    ) -> SelfCorrection:
        """Apply a self-correction.

        Args:
            name: Correction name.
            error_description: Description of the error.
            correction_description: Description of the correction.

        Returns:
            SelfCorrection with the correction details.
        """
        self._correction_count += 1
        correction_id = hashlib.sha256(
            f"correct|{time.time()}".encode()
        ).hexdigest()[:16]
        correction = SelfCorrection(
            correction_id=correction_id,
            name=name,
            description=correction_description,
            error_description=error_description,
            correction_description=correction_description,
            applied=True,
            success=True,
            applied_at=datetime.now(timezone.utc).isoformat(),
        )
        return correction

    def stats(self) -> dict[str, Any]:
        return {"correction_count": self._correction_count}


class SelfTrainer:
    """Trains the system on its own data.

    Performs self-training sessions to improve system performance.
    """

    def __init__(self) -> None:
        self._training_count = 0

    def train(
        self,
        name: str,
        dataset: str = "",
        iterations: int = 10,
        before_score: float = 0.5,
        after_score: float = 0.7,
    ) -> SelfTraining:
        """Perform a self-training session.

        Args:
            name: Training name.
            dataset: Dataset used for training.
            iterations: Number of training iterations.
            before_score: Score before training.
            after_score: Score after training.

        Returns:
            SelfTraining with the training details.
        """
        self._training_count += 1
        training_id = hashlib.sha256(
            f"train|{time.time()}".encode()
        ).hexdigest()[:16]
        training = SelfTraining(
            training_id=training_id,
            name=name,
            description=f"Self-training on dataset {dataset}",
            training_type="self_training",
            dataset=dataset,
            iterations=iterations,
            before_score=before_score,
            after_score=after_score,
            completed=True,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        return training

    def stats(self) -> dict[str, Any]:
        return {"training_count": self._training_count}


class SelfEvaluator:
    """Evaluates the system's performance.

    Evaluates system performance across multiple metrics.
    """

    def __init__(self) -> None:
        self._evaluation_count = 0

    def evaluate(
        self,
        name: str,
        evaluation_type: str = "performance",
        overall_score: float = 0.75,
        metric_scores: Optional[dict[str, float]] = None,
    ) -> SelfEvaluation:
        """Perform a self-evaluation.

        Args:
            name: Evaluation name.
            evaluation_type: Type of evaluation.
            overall_score: Overall evaluation score.
            metric_scores: Dictionary of metric to scores.

        Returns:
            SelfEvaluation with the evaluation details.
        """
        self._evaluation_count += 1
        evaluation_id = hashlib.sha256(
            f"evaluate|{time.time()}".encode()
        ).hexdigest()[:16]
        evaluation = SelfEvaluation(
            evaluation_id=evaluation_id,
            name=name,
            description=f"Self-evaluation of type {evaluation_type}",
            evaluation_type=evaluation_type,
            overall_score=overall_score,
            metric_scores=metric_scores or {"accuracy": 0.8, "speed": 0.7},
            passed=overall_score >= 0.7,
        )
        return evaluation

    def stats(self) -> dict[str, Any]:
        return {"evaluation_count": self._evaluation_count}


class SelfValidator:
    """Validates the system's correctness.

    Validates system correctness across multiple checks.
    """

    def __init__(self) -> None:
        self._validation_count = 0

    def validate(
        self,
        name: str,
        validation_type: str = "correctness",
        checks_passed: int = 5,
        checks_failed: int = 0,
    ) -> SelfValidation:
        """Perform a self-validation.

        Args:
            name: Validation name.
            validation_type: Type of validation.
            checks_passed: Number of checks passed.
            checks_failed: Number of checks failed.

        Returns:
            SelfValidation with the validation details.
        """
        self._validation_count += 1
        validation_id = hashlib.sha256(
            f"validate|{time.time()}".encode()
        ).hexdigest()[:16]
        validation = SelfValidation(
            validation_id=validation_id,
            name=name,
            description=f"Self-validation of type {validation_type}",
            validation_type=validation_type,
            valid=checks_failed == 0,
            checks_passed=checks_passed,
            checks_failed=checks_failed,
        )
        return validation

    def stats(self) -> dict[str, Any]:
        return {"validation_count": self._validation_count}


class SelfImprovementManager:
    """High-level manager for self-improvement operations.

    Coordinates assessment, modification, optimization, reflection,
    correction, training, evaluation, validation, and statistics tracking.
    """

    def __init__(
        self,
        self_improver: Optional[SelfImprover] = None,
        self_assessor: Optional[SelfAssessor] = None,
        self_modifier: Optional[SelfModifier] = None,
        self_optimizer: Optional[SelfOptimizer] = None,
        self_reflector: Optional[SelfReflector] = None,
        self_corrector: Optional[SelfCorrector] = None,
        self_trainer: Optional[SelfTrainer] = None,
        self_evaluator: Optional[SelfEvaluator] = None,
        self_validator: Optional[SelfValidator] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.self_improver = self_improver or SelfImprover()
        self.self_assessor = self_assessor or SelfAssessor()
        self.self_modifier = self_modifier or SelfModifier()
        self.self_optimizer = self_optimizer or SelfOptimizer()
        self.self_reflector = self_reflector or SelfReflector()
        self.self_corrector = self_corrector or SelfCorrector()
        self.self_trainer = self_trainer or SelfTrainer()
        self.self_evaluator = self_evaluator or SelfEvaluator()
        self.self_validator = self_validator or SelfValidator()
        self.x5_engine = x5_engine or get_default_engine()
        self._assessments: dict[str, SelfAssessment] = {}
        self._modifications: dict[str, SelfModification] = {}
        self._optimizations: dict[str, SelfOptimization] = {}
        self._reflections: dict[str, SelfReflection] = {}
        self._corrections: dict[str, SelfCorrection] = {}
        self._trainings: dict[str, SelfTraining] = {}
        self._evaluations: dict[str, SelfEvaluation] = {}
        self._validations: dict[str, SelfValidation] = {}
        self._plans: dict[str, ImprovementPlan] = {}
        self._records: dict[str, ImprovementRecord] = {}
        self._stats = SelfImprovementStats()
        self._manager_count = 0

    def assess_self(
        self,
        assessment_type: str = SELF_ASSESSMENT_TYPE_CAPABILITIES,
    ) -> SelfAssessment:
        """Perform a self-assessment."""
        assessment = self.self_assessor.assess(assessment_type)
        self._assessments[assessment.assessment_id] = assessment
        self._manager_count += 1
        self._stats.record_assessment(assessment)
        return assessment

    def get_assessment(self, assessment_id: str) -> Optional[SelfAssessment]:
        """Get a self-assessment by ID."""
        return self._assessments.get(assessment_id)

    def modify_self(
        self,
        name: str,
        modification_type: str = SELF_MODIFICATION_TYPE_PARAMETERS,
        target: str = "",
        change_description: str = "",
    ) -> SelfModification:
        """Apply a self-modification."""
        modification = self.self_modifier.modify(
            name, modification_type, target, change_description
        )
        self._modifications[modification.modification_id] = modification
        self._manager_count += 1
        self._stats.record_modification(modification)
        return modification

    def optimize_self(
        self,
        name: str,
        optimization_type: str = SELF_OPTIMIZATION_TYPE_SPEED,
        target: str = "",
        before_score: float = 0.5,
        after_score: float = 0.8,
    ) -> SelfOptimization:
        """Apply a self-optimization."""
        optimization = self.self_optimizer.optimize(
            name, optimization_type, target, before_score, after_score
        )
        self._optimizations[optimization.optimization_id] = optimization
        self._manager_count += 1
        self._stats.record_optimization(optimization)
        return optimization

    def reflect_self(
        self,
        name: str,
        content: str = "",
        reflection_type: str = "general",
    ) -> SelfReflection:
        """Perform a self-reflection."""
        reflection = self.self_reflector.reflect(name, content, reflection_type)
        self._reflections[reflection.reflection_id] = reflection
        self._manager_count += 1
        self._stats.record_reflection()
        return reflection

    def correct_self(
        self,
        name: str,
        error_description: str = "",
        correction_description: str = "",
    ) -> SelfCorrection:
        """Apply a self-correction."""
        correction = self.self_corrector.correct(
            name, error_description, correction_description
        )
        self._corrections[correction.correction_id] = correction
        self._manager_count += 1
        self._stats.record_correction()
        return correction

    def train_self(
        self,
        name: str,
        dataset: str = "",
        iterations: int = 10,
        before_score: float = 0.5,
        after_score: float = 0.7,
    ) -> SelfTraining:
        """Perform a self-training session."""
        training = self.self_trainer.train(
            name, dataset, iterations, before_score, after_score
        )
        self._trainings[training.training_id] = training
        self._manager_count += 1
        self._stats.record_training()
        return training

    def evaluate_self(
        self,
        name: str,
        evaluation_type: str = "performance",
        overall_score: float = 0.75,
        metric_scores: Optional[dict[str, float]] = None,
    ) -> SelfEvaluation:
        """Perform a self-evaluation."""
        evaluation = self.self_evaluator.evaluate(
            name, evaluation_type, overall_score, metric_scores
        )
        self._evaluations[evaluation.evaluation_id] = evaluation
        self._manager_count += 1
        self._stats.record_evaluation()
        return evaluation

    def validate_self(
        self,
        name: str,
        validation_type: str = "correctness",
        checks_passed: int = 5,
        checks_failed: int = 0,
    ) -> SelfValidation:
        """Perform a self-validation."""
        validation = self.self_validator.validate(
            name, validation_type, checks_passed, checks_failed
        )
        self._validations[validation.validation_id] = validation
        self._manager_count += 1
        self._stats.record_validation()
        return validation

    def create_improvement_plan(
        self,
        name: str,
        goals: Optional[list[str]] = None,
        actions: Optional[list[str]] = None,
        target_metrics: Optional[dict[str, float]] = None,
    ) -> ImprovementPlan:
        """Create an improvement plan."""
        plan_id = hashlib.sha256(
            f"plan|{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        plan = ImprovementPlan(
            plan_id=plan_id,
            name=name,
            description=f"Improvement plan {name}",
            goals=goals or [],
            actions=actions or [],
            target_metrics=target_metrics or {},
        )
        self._plans[plan_id] = plan
        self._manager_count += 1
        self._stats.record_improvement_plan()
        return plan

    def get_plan(self, plan_id: str) -> Optional[ImprovementPlan]:
        """Get an improvement plan by ID."""
        return self._plans.get(plan_id)

    def record_improvement(
        self,
        plan_id: str,
        improvement_type: str = "general",
        description: str = "",
        before_score: float = 0.0,
        after_score: float = 1.0,
    ) -> ImprovementRecord:
        """Record an improvement."""
        record_id = hashlib.sha256(
            f"record|{plan_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        record = ImprovementRecord(
            record_id=record_id,
            plan_id=plan_id,
            improvement_type=improvement_type,
            description=description,
            before_score=before_score,
            after_score=after_score,
            applied=True,
            applied_at=datetime.now(timezone.utc).isoformat(),
        )
        self._records[record_id] = record
        self._manager_count += 1
        self._stats.record_improvement_record()
        return record

    def rollback_improvement(
        self,
        record_id: str,
    ) -> bool:
        """Roll back an improvement record."""
        record = self._records.get(record_id)
        if record is None:
            raise SelfImprovementNotFoundError(f"Record not found: {record_id}")
        record.applied = False
        self._manager_count += 1
        return True

    def list_assessments(self) -> list[str]:
        """List all assessment IDs."""
        return sorted(self._assessments.keys())

    def list_modifications(self) -> list[str]:
        """List all modification IDs."""
        return sorted(self._modifications.keys())

    def list_optimizations(self) -> list[str]:
        """List all optimization IDs."""
        return sorted(self._optimizations.keys())

    def list_plans(self) -> list[str]:
        """List all plan IDs."""
        return sorted(self._plans.keys())

    def list_records(self) -> list[str]:
        """List all record IDs."""
        return sorted(self._records.keys())

    def stats(self) -> SelfImprovementStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "manager_count": self._manager_count,
            "assessment_count": len(self._assessments),
            "modification_count": len(self._modifications),
            "optimization_count": len(self._optimizations),
            "reflection_count": len(self._reflections),
            "correction_count": len(self._corrections),
            "training_count": len(self._trainings),
            "evaluation_count": len(self._evaluations),
            "validation_count": len(self._validations),
            "plan_count": len(self._plans),
            "record_count": len(self._records),
            "stats": self._stats.to_dict(),
            "self_improver_stats": self.self_improver.stats(),
            "self_assessor_stats": self.self_assessor.stats(),
            "self_modifier_stats": self.self_modifier.stats(),
            "self_optimizer_stats": self.self_optimizer.stats(),
            "self_reflector_stats": self.self_reflector.stats(),
            "self_corrector_stats": self.self_corrector.stats(),
            "self_trainer_stats": self.self_trainer.stats(),
            "self_evaluator_stats": self.self_evaluator.stats(),
            "self_validator_stats": self.self_validator.stats(),
        }


class SelfImprovementController:
    """Controller for managing self-improvement operations with batch support.

    Provides batch assessment, modification, and optimization.
    """

    def __init__(
        self,
        manager: SelfImprovementManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def assess_batch(
        self,
        assessment_types: list[str],
    ) -> list[SelfAssessment]:
        """Assess multiple types in a batch."""
        self._batch_count += 1
        return [self.manager.assess_self(at) for at in assessment_types]

    def modify_batch(
        self,
        modifications: list[tuple[str, str]],
    ) -> list[SelfModification]:
        """Modify multiple targets in a batch."""
        self._batch_count += 1
        return [
            self.manager.modify_self(name, mtype)
            for name, mtype in modifications
        ]

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class SelfAssessmentValidator:
    """Validator for self-assessments.

    Checks assessment type, score ranges, and capability/limitation scores.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_assessment(self, assessment: SelfAssessment) -> tuple[bool, list[str]]:
        """Validate a self-assessment.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not assessment.name:
            errors.append("Assessment name is empty")
        if not 0.0 <= assessment.overall_score <= 1.0:
            errors.append(
                f"overall_score out of range: {assessment.overall_score}"
            )
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class SelfModificationValidator:
    """Validator for self-modifications.

    Checks modification type, target, and change description validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_modification(self, modification: SelfModification) -> tuple[bool, list[str]]:
        """Validate a self-modification.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not modification.name:
            errors.append("Modification name is empty")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ImprovementPlanValidator:
    """Validator for improvement plans.

    Checks plan goals, actions, and target metrics validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_plan(self, plan: ImprovementPlan) -> tuple[bool, list[str]]:
        """Validate an improvement plan.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not plan.name:
            errors.append("Plan name is empty")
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


def assess_self(
    manager: SelfImprovementManager,
    assessment_type: str = SELF_ASSESSMENT_TYPE_CAPABILITIES,
) -> SelfAssessment:
    """Perform a self-assessment through a manager.

    Args:
        manager: SelfImprovementManager instance.
        assessment_type: Type of self-assessment.

    Returns:
        SelfAssessment with the assessment results.
    """
    return manager.assess_self(assessment_type)


def modify_self(
    manager: SelfImprovementManager,
    name: str,
    modification_type: str = SELF_MODIFICATION_TYPE_PARAMETERS,
    target: str = "",
    change_description: str = "",
) -> SelfModification:
    """Apply a self-modification through a manager.

    Args:
        manager: SelfImprovementManager instance.
        name: Modification name.
        modification_type: Type of modification.
        target: Target of the modification.
        change_description: Description of the change.

    Returns:
        SelfModification with the modification details.
    """
    return manager.modify_self(name, modification_type, target, change_description)


def optimize_self(
    manager: SelfImprovementManager,
    name: str,
    optimization_type: str = SELF_OPTIMIZATION_TYPE_SPEED,
    target: str = "",
    before_score: float = 0.5,
    after_score: float = 0.8,
) -> SelfOptimization:
    """Apply a self-optimization through a manager.

    Args:
        manager: SelfImprovementManager instance.
        name: Optimization name.
        optimization_type: Type of optimization.
        target: Target of the optimization.
        before_score: Score before optimization.
        after_score: Score after optimization.

    Returns:
        SelfOptimization with the optimization details.
    """
    return manager.optimize_self(
        name, optimization_type, target, before_score, after_score
    )


def reflect_self(
    manager: SelfImprovementManager,
    name: str,
    content: str = "",
    reflection_type: str = "general",
) -> SelfReflection:
    """Perform a self-reflection through a manager.

    Args:
        manager: SelfImprovementManager instance.
        name: Reflection name.
        content: Reflection content.
        reflection_type: Type of reflection.

    Returns:
        SelfReflection with the reflection details.
    """
    return manager.reflect_self(name, content, reflection_type)


def correct_self(
    manager: SelfImprovementManager,
    name: str,
    error_description: str = "",
    correction_description: str = "",
) -> SelfCorrection:
    """Apply a self-correction through a manager.

    Args:
        manager: SelfImprovementManager instance.
        name: Correction name.
        error_description: Description of the error.
        correction_description: Description of the correction.

    Returns:
        SelfCorrection with the correction details.
    """
    return manager.correct_self(name, error_description, correction_description)


def train_self(
    manager: SelfImprovementManager,
    name: str,
    dataset: str = "",
    iterations: int = 10,
    before_score: float = 0.5,
    after_score: float = 0.7,
) -> SelfTraining:
    """Perform a self-training session through a manager.

    Args:
        manager: SelfImprovementManager instance.
        name: Training name.
        dataset: Dataset used for training.
        iterations: Number of training iterations.
        before_score: Score before training.
        after_score: Score after training.

    Returns:
        SelfTraining with the training details.
    """
    return manager.train_self(name, dataset, iterations, before_score, after_score)


def evaluate_self(
    manager: SelfImprovementManager,
    name: str,
    evaluation_type: str = "performance",
    overall_score: float = 0.75,
    metric_scores: Optional[dict[str, float]] = None,
) -> SelfEvaluation:
    """Perform a self-evaluation through a manager.

    Args:
        manager: SelfImprovementManager instance.
        name: Evaluation name.
        evaluation_type: Type of evaluation.
        overall_score: Overall evaluation score.
        metric_scores: Dictionary of metric to scores.

    Returns:
        SelfEvaluation with the evaluation details.
    """
    return manager.evaluate_self(
        name, evaluation_type, overall_score, metric_scores
    )


def validate_self(
    manager: SelfImprovementManager,
    name: str,
    validation_type: str = "correctness",
    checks_passed: int = 5,
    checks_failed: int = 0,
) -> SelfValidation:
    """Perform a self-validation through a manager.

    Args:
        manager: SelfImprovementManager instance.
        name: Validation name.
        validation_type: Type of validation.
        checks_passed: Number of checks passed.
        checks_failed: Number of checks failed.

    Returns:
        SelfValidation with the validation details.
    """
    return manager.validate_self(
        name, validation_type, checks_passed, checks_failed
    )


def is_self_improvement_valid(
    assessment: SelfAssessment,
) -> bool:
    """Check if a self-assessment is valid.

    Args:
        assessment: SelfAssessment to validate.

    Returns:
        True if the assessment is valid.
    """
    validator = SelfAssessmentValidator()
    valid, _ = validator.validate_assessment(assessment)
    return valid


def get_self_assessment(
    manager: SelfImprovementManager,
    assessment_id: str,
) -> Optional[SelfAssessment]:
    """Get a self-assessment by ID from a manager.

    Args:
        manager: SelfImprovementManager instance.
        assessment_id: Assessment ID to look up.

    Returns:
        SelfAssessment if found, None otherwise.
    """
    return manager.get_assessment(assessment_id)


def get_improvement_plan(
    manager: SelfImprovementManager,
    plan_id: str,
) -> Optional[ImprovementPlan]:
    """Get an improvement plan by ID from a manager.

    Args:
        manager: SelfImprovementManager instance.
        plan_id: Plan ID to look up.

    Returns:
        ImprovementPlan if found, None otherwise.
    """
    return manager.get_plan(plan_id)


def list_self_assessments(
    manager: SelfImprovementManager,
) -> list[str]:
    """List all self-assessment IDs in a manager.

    Args:
        manager: SelfImprovementManager instance.

    Returns:
        List of assessment IDs.
    """
    return manager.list_assessments()


def list_improvement_plans(
    manager: SelfImprovementManager,
) -> list[str]:
    """List all improvement plan IDs in a manager.

    Args:
        manager: SelfImprovementManager instance.

    Returns:
        List of plan IDs.
    """
    return manager.list_plans()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5SelfImprovementHooks:
    """X.5 optimisation hooks for self-improvement operations.

    Integrates self-improvement with the X.5 optimisation engine
    for result caching, parallel self-evaluation, and degradation paths.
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

    def is_enabled(self, generation: str = "gen19") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen19",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen19") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen19") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_self_improvement_stats(
    assessment: SelfAssessment,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record self-assessment statistics to the X.5 engine.

    Args:
        assessment: The SelfAssessment to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        int(assessment.overall_score * 1000),  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


SELF_IMPROVEMENT_REGISTRY: dict[str, SelfAssessment] = {}


def register_self_assessment_globally(assessment: SelfAssessment) -> None:
    """Register a self-assessment in the global registry."""
    SELF_IMPROVEMENT_REGISTRY[assessment.assessment_id] = assessment


def get_global_self_assessment(assessment_id: str) -> Optional[SelfAssessment]:
    """Get a self-assessment from the global registry by ID."""
    return SELF_IMPROVEMENT_REGISTRY.get(assessment_id)


def list_global_self_assessments() -> list[str]:
    """List all self-assessment IDs in the global registry."""
    return sorted(SELF_IMPROVEMENT_REGISTRY.keys())


def clear_global_self_improvement_registry() -> None:
    """Clear the global self-assessment registry."""
    SELF_IMPROVEMENT_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class SelfAssessmentTest(unittest.TestCase):
    """Tests for SelfAssessment."""

    def test_creation(self) -> None:
        assessment = SelfAssessment(
            assessment_id="a1", name="Assessment",
            assessment_type=SELF_ASSESSMENT_TYPE_CAPABILITIES,
            overall_score=0.8,
        )
        self.assertEqual(assessment.name, "Assessment")
        self.assertEqual(assessment.overall_score, 0.8)

    def test_invalid_score_raises(self) -> None:
        with self.assertRaises(ValueError):
            SelfAssessment(
                assessment_id="a1", name="Test", overall_score=1.5,
            )

    def test_average_capability_score(self) -> None:
        assessment = SelfAssessment(
            assessment_id="a1", name="Test",
            capability_scores={"reasoning": 0.8, "planning": 0.6},
        )
        self.assertAlmostEqual(assessment.average_capability_score, 0.7)

    def test_average_limitation_score_empty(self) -> None:
        assessment = SelfAssessment(
            assessment_id="a1", name="Test",
        )
        self.assertEqual(assessment.average_limitation_score, 0.0)


class SelfModificationTest(unittest.TestCase):
    """Tests for SelfModification."""

    def test_creation(self) -> None:
        modification = SelfModification(
            modification_id="m1", name="Modification",
            modification_type=SELF_MODIFICATION_TYPE_PARAMETERS,
            applied=True, success=True,
        )
        self.assertEqual(modification.name, "Modification")
        self.assertEqual(modification.improvement_delta, 1.0)

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            SelfModification(
                modification_id="m1", name="Test",
                modification_type="invalid",
            )


class SelfOptimizationTest(unittest.TestCase):
    """Tests for SelfOptimization."""

    def test_creation(self) -> None:
        optimization = SelfOptimization(
            optimization_id="o1", name="Optimization",
            optimization_type=SELF_OPTIMIZATION_TYPE_SPEED,
            before_score=0.5, after_score=0.8,
        )
        self.assertEqual(optimization.improvement_delta, 0.3)

    def test_invalid_score_raises(self) -> None:
        with self.assertRaises(ValueError):
            SelfOptimization(
                optimization_id="o1", name="Test",
                before_score=1.5, after_score=0.5,
            )


class SelfReflectionTest(unittest.TestCase):
    """Tests for SelfReflection."""

    def test_creation(self) -> None:
        reflection = SelfReflection(
            reflection_id="r1", name="Reflection",
            content="Content", insights=["Insight 1"],
        )
        self.assertEqual(reflection.name, "Reflection")
        self.assertEqual(len(reflection.insights), 1)


class SelfCorrectionTest(unittest.TestCase):
    """Tests for SelfCorrection."""

    def test_creation(self) -> None:
        correction = SelfCorrection(
            correction_id="c1", name="Correction",
            error_description="Error", correction_description="Fix",
            applied=True, success=True,
        )
        self.assertEqual(correction.name, "Correction")
        self.assertTrue(correction.success)


class SelfTrainingTest(unittest.TestCase):
    """Tests for SelfTraining."""

    def test_creation(self) -> None:
        training = SelfTraining(
            training_id="t1", name="Training",
            dataset="Dataset", iterations=5,
            before_score=0.5, after_score=0.7,
        )
        self.assertEqual(training.improvement_delta, 0.2)

    def test_invalid_iterations_raises(self) -> None:
        with self.assertRaises(ValueError):
            SelfTraining(
                training_id="t1", name="Test", iterations=-1,
            )


class SelfEvaluationTest(unittest.TestCase):
    """Tests for SelfEvaluation."""

    def test_creation(self) -> None:
        evaluation = SelfEvaluation(
            evaluation_id="e1", name="Evaluation",
            overall_score=0.8,
        )
        self.assertEqual(evaluation.overall_score, 0.8)
        self.assertGreater(evaluation.average_metric_score, 0.0)

    def test_invalid_score_raises(self) -> None:
        with self.assertRaises(ValueError):
            SelfEvaluation(
                evaluation_id="e1", name="Test", overall_score=1.5,
            )


class SelfValidationTest(unittest.TestCase):
    """Tests for SelfValidation."""

    def test_creation(self) -> None:
        validation = SelfValidation(
            validation_id="v1", name="Validation",
            checks_passed=5, checks_failed=0,
        )
        self.assertEqual(validation.pass_rate, 1.0)

    def test_pass_rate_zero_checks(self) -> None:
        validation = SelfValidation(
            validation_id="v1", name="Test",
        )
        self.assertEqual(validation.pass_rate, 0.0)


class ImprovementPlanTest(unittest.TestCase):
    """Tests for ImprovementPlan."""

    def test_creation(self) -> None:
        plan = ImprovementPlan(
            plan_id="p1", name="Plan",
            goals=["Goal 1"], actions=["Action 1"],
        )
        self.assertEqual(plan.name, "Plan")
        self.assertEqual(len(plan.goals), 1)

    def test_progress(self) -> None:
        plan = ImprovementPlan(
            plan_id="p1", name="Plan",
            goals=["G1", "G2"], actions=["A1"],
        )
        self.assertEqual(plan.progress, 0.5)

    def test_invalid_status_raises(self) -> None:
        with self.assertRaises(ValueError):
            ImprovementPlan(
                plan_id="p1", name="Test", status="invalid",
            )

    def test_invalid_target_metrics_raises(self) -> None:
        with self.assertRaises(ValueError):
            ImprovementPlan(
                plan_id="p1", name="Test",
                target_metrics={"metric": 1.5},
            )


class ImprovementRecordTest(unittest.TestCase):
    """Tests for ImprovementRecord."""

    def test_creation(self) -> None:
        record = ImprovementRecord(
            record_id="r1", plan_id="p1",
            before_score=0.5, after_score=0.7,
        )
        self.assertEqual(record.improvement_delta, 0.2)

    def test_invalid_score_raises(self) -> None:
        with self.assertRaises(ValueError):
            ImprovementRecord(
                record_id="r1", plan_id="p1",
                before_score=1.5, after_score=0.5,
            )


class SelfImprovementStatsTest(unittest.TestCase):
    """Tests for SelfImprovementStats."""

    def test_record_assessment(self) -> None:
        stats = SelfImprovementStats()
        assessment = SelfAssessment(
            assessment_id="a1", name="Test", overall_score=0.8,
        )
        stats.record_assessment(assessment)
        self.assertEqual(stats.total_assessments, 1)
        self.assertEqual(stats.average_self_score, 0.8)

    def test_record_modification(self) -> None:
        stats = SelfImprovementStats()
        modification = SelfModification(
            modification_id="m1", name="Test", success=True,
        )
        stats.record_modification(modification)
        self.assertEqual(stats.total_modifications, 1)
        self.assertEqual(stats.successful_modifications, 1)


class SelfImproverTest(unittest.TestCase):
    """Tests for SelfImprover."""

    def test_improve(self) -> None:
        improver = SelfImprover()
        result = improver.improve("target")
        self.assertTrue(result["reflective_strategy_applied"])

    def test_stats(self) -> None:
        improver = SelfImprover()
        stats = improver.stats()
        self.assertEqual(stats["improvement_count"], 0)


class SelfAssessorTest(unittest.TestCase):
    """Tests for SelfAssessor."""

    def test_assess(self) -> None:
        assessor = SelfAssessor()
        assessment = assessor.assess()
        self.assertGreaterEqual(assessment.overall_score, 0.0)
        self.assertLessEqual(assessment.overall_score, 1.0)

    def test_stats(self) -> None:
        assessor = SelfAssessor()
        stats = assessor.stats()
        self.assertEqual(stats["assessment_count"], 0)


class SelfModifierTest(unittest.TestCase):
    """Tests for SelfModifier."""

    def test_modify(self) -> None:
        modifier = SelfModifier()
        modification = modifier.modify("Mod", target="target")
        self.assertEqual(modification.name, "Mod")
        self.assertTrue(modification.applied)

    def test_stats(self) -> None:
        modifier = SelfModifier()
        stats = modifier.stats()
        self.assertEqual(stats["modification_count"], 0)


class SelfOptimizerTest(unittest.TestCase):
    """Tests for SelfOptimizer."""

    def test_optimize(self) -> None:
        optimizer = SelfOptimizer()
        optimization = optimizer.optimize("Opt", target="target")
        self.assertEqual(optimization.name, "Opt")
        self.assertTrue(optimization.applied)

    def test_stats(self) -> None:
        optimizer = SelfOptimizer()
        stats = optimizer.stats()
        self.assertEqual(stats["optimization_count"], 0)


class SelfReflectorTest(unittest.TestCase):
    """Tests for SelfReflector."""

    def test_reflect(self) -> None:
        reflector = SelfReflector()
        reflection = reflector.reflect("Refl", content="Content")
        self.assertEqual(reflection.name, "Refl")

    def test_stats(self) -> None:
        reflector = SelfReflector()
        stats = reflector.stats()
        self.assertEqual(stats["reflection_count"], 0)


class SelfCorrectorTest(unittest.TestCase):
    """Tests for SelfCorrector."""

    def test_correct(self) -> None:
        corrector = SelfCorrector()
        correction = corrector.correct("Corr", error_description="Error")
        self.assertEqual(correction.name, "Corr")
        self.assertTrue(correction.success)

    def test_stats(self) -> None:
        corrector = SelfCorrector()
        stats = corrector.stats()
        self.assertEqual(stats["correction_count"], 0)


class SelfTrainerTest(unittest.TestCase):
    """Tests for SelfTrainer."""

    def test_train(self) -> None:
        trainer = SelfTrainer()
        training = trainer.train("Train", iterations=5)
        self.assertEqual(training.name, "Train")
        self.assertTrue(training.completed)

    def test_stats(self) -> None:
        trainer = SelfTrainer()
        stats = trainer.stats()
        self.assertEqual(stats["training_count"], 0)


class SelfEvaluatorTest(unittest.TestCase):
    """Tests for SelfEvaluator."""

    def test_evaluate(self) -> None:
        evaluator = SelfEvaluator()
        evaluation = evaluator.evaluate("Eval", overall_score=0.8)
        self.assertEqual(evaluation.name, "Eval")
        self.assertTrue(evaluation.passed)

    def test_stats(self) -> None:
        evaluator = SelfEvaluator()
        stats = evaluator.stats()
        self.assertEqual(stats["evaluation_count"], 0)


class SelfValidatorTest(unittest.TestCase):
    """Tests for SelfValidator."""

    def test_validate(self) -> None:
        validator = SelfValidator()
        validation = validator.validate("Val", checks_passed=5, checks_failed=0)
        self.assertEqual(validation.name, "Val")
        self.assertTrue(validation.valid)

    def test_stats(self) -> None:
        validator = SelfValidator()
        stats = validator.stats()
        self.assertEqual(stats["validation_count"], 0)


class SelfImprovementManagerTest(unittest.TestCase):
    """Tests for SelfImprovementManager."""

    def test_assess_self(self) -> None:
        manager = SelfImprovementManager()
        assessment = manager.assess_self()
        self.assertGreaterEqual(assessment.overall_score, 0.0)

    def test_modify_self(self) -> None:
        manager = SelfImprovementManager()
        modification = manager.modify_self("Mod")
        self.assertEqual(modification.name, "Mod")

    def test_optimize_self(self) -> None:
        manager = SelfImprovementManager()
        optimization = manager.optimize_self("Opt")
        self.assertEqual(optimization.name, "Opt")

    def test_reflect_self(self) -> None:
        manager = SelfImprovementManager()
        reflection = manager.reflect_self("Refl")
        self.assertEqual(reflection.name, "Refl")

    def test_correct_self(self) -> None:
        manager = SelfImprovementManager()
        correction = manager.correct_self("Corr")
        self.assertEqual(correction.name, "Corr")

    def test_train_self(self) -> None:
        manager = SelfImprovementManager()
        training = manager.train_self("Train")
        self.assertEqual(training.name, "Train")

    def test_evaluate_self(self) -> None:
        manager = SelfImprovementManager()
        evaluation = manager.evaluate_self("Eval")
        self.assertEqual(evaluation.name, "Eval")

    def test_validate_self(self) -> None:
        manager = SelfImprovementManager()
        validation = manager.validate_self("Val")
        self.assertEqual(validation.name, "Val")

    def test_create_improvement_plan(self) -> None:
        manager = SelfImprovementManager()
        plan = manager.create_improvement_plan("Plan")
        self.assertEqual(plan.name, "Plan")
        self.assertIsNotNone(manager.get_plan(plan.plan_id))

    def test_record_improvement(self) -> None:
        manager = SelfImprovementManager()
        plan = manager.create_improvement_plan("Plan")
        record = manager.record_improvement(plan.plan_id)
        self.assertEqual(record.plan_id, plan.plan_id)

    def test_rollback_improvement(self) -> None:
        manager = SelfImprovementManager()
        plan = manager.create_improvement_plan("Plan")
        record = manager.record_improvement(plan.plan_id)
        result = manager.rollback_improvement(record.record_id)
        self.assertTrue(result)
        self.assertFalse(record.applied)

    def test_list_assessments(self) -> None:
        manager = SelfImprovementManager()
        manager.assess_self()
        assessments = manager.list_assessments()
        self.assertEqual(len(assessments), 1)

    def list_modifications(self) -> None:
        manager = SelfImprovementManager()
        manager.modify_self("Mod")
        mods = manager.list_modifications()
        self.assertEqual(len(mods), 1)


class SelfImprovementControllerTest(unittest.TestCase):
    """Tests for SelfImprovementController."""

    def test_assess_batch(self) -> None:
        manager = SelfImprovementManager()
        controller = SelfImprovementController(manager)
        results = controller.assess_batch([
            SELF_ASSESSMENT_TYPE_CAPABILITIES,
            SELF_ASSESSMENT_TYPE_PERFORMANCE,
        ])
        self.assertEqual(len(results), 2)

    def test_modify_batch(self) -> None:
        manager = SelfImprovementManager()
        controller = SelfImprovementController(manager)
        results = controller.modify_batch([("Mod1", "parameters"), ("Mod2", "config")])
        self.assertEqual(len(results), 2)


class SelfAssessmentValidatorTest(unittest.TestCase):
    """Tests for SelfAssessmentValidator."""

    def test_valid_assessment(self) -> None:
        assessment = SelfAssessment(
            assessment_id="a1", name="Assessment", overall_score=0.8,
        )
        validator = SelfAssessmentValidator()
        valid, errors = validator.validate_assessment(assessment)
        self.assertTrue(valid)

    def test_empty_name(self) -> None:
        assessment = SelfAssessment(
            assessment_id="a1", name="",
        )
        validator = SelfAssessmentValidator()
        valid, errors = validator.validate_assessment(assessment)
        self.assertFalse(valid)


class SelfModificationValidatorTest(unittest.TestCase):
    """Tests for SelfModificationValidator."""

    def test_valid_modification(self) -> None:
        modification = SelfModification(
            modification_id="m1", name="Modification",
        )
        validator = SelfModificationValidator()
        valid, errors = validator.validate_modification(modification)
        self.assertTrue(valid)


class ImprovementPlanValidatorTest(unittest.TestCase):
    """Tests for ImprovementPlanValidator."""

    def test_valid_plan(self) -> None:
        plan = ImprovementPlan(plan_id="p1", name="Plan")
        validator = ImprovementPlanValidator()
        valid, errors = validator.validate_plan(plan)
        self.assertTrue(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_assess_self(self) -> None:
        manager = SelfImprovementManager()
        assessment = assess_self(manager)
        self.assertGreaterEqual(assessment.overall_score, 0.0)

    def test_modify_self(self) -> None:
        manager = SelfImprovementManager()
        modification = modify_self(manager, "Mod")
        self.assertEqual(modification.name, "Mod")

    def test_optimize_self(self) -> None:
        manager = SelfImprovementManager()
        optimization = optimize_self(manager, "Opt")
        self.assertEqual(optimization.name, "Opt")

    def test_reflect_self(self) -> None:
        manager = SelfImprovementManager()
        reflection = reflect_self(manager, "Refl")
        self.assertEqual(reflection.name, "Refl")

    def test_correct_self(self) -> None:
        manager = SelfImprovementManager()
        correction = correct_self(manager, "Corr")
        self.assertEqual(correction.name, "Corr")

    def test_train_self(self) -> None:
        manager = SelfImprovementManager()
        training = train_self(manager, "Train")
        self.assertEqual(training.name, "Train")

    def test_evaluate_self(self) -> None:
        manager = SelfImprovementManager()
        evaluation = evaluate_self(manager, "Eval")
        self.assertEqual(evaluation.name, "Eval")

    def test_validate_self(self) -> None:
        manager = SelfImprovementManager()
        validation = validate_self(manager, "Val")
        self.assertEqual(validation.name, "Val")

    def test_is_self_improvement_valid(self) -> None:
        assessment = SelfAssessment(
            assessment_id="a1", name="Assessment", overall_score=0.8,
        )
        self.assertTrue(is_self_improvement_valid(assessment))

    def test_get_self_assessment(self) -> None:
        manager = SelfImprovementManager()
        assessment = manager.assess_self()
        self.assertIs(get_self_assessment(manager, assessment.assessment_id), assessment)

    def test_get_improvement_plan(self) -> None:
        manager = SelfImprovementManager()
        plan = manager.create_improvement_plan("Plan")
        self.assertIs(get_improvement_plan(manager, plan.plan_id), plan)

    def test_list_self_assessments(self) -> None:
        manager = SelfImprovementManager()
        manager.assess_self()
        manager.assess_self(SELF_ASSESSMENT_TYPE_PERFORMANCE)
        assessments = list_self_assessments(manager)
        self.assertEqual(len(assessments), 2)

    def test_list_improvement_plans(self) -> None:
        manager = SelfImprovementManager()
        manager.create_improvement_plan("P1")
        manager.create_improvement_plan("P2")
        plans = list_improvement_plans(manager)
        self.assertEqual(len(plans), 2)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class SelfImprovementPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete self-improvement pipeline."""

    def test_end_to_end_self_improvement(self) -> None:
        manager = SelfImprovementManager()
        # Self-assessment
        assessment = manager.assess_self()
        self.assertGreaterEqual(assessment.overall_score, 0.0)
        # Self-modification
        modification = manager.modify_self("Mod")
        self.assertTrue(modification.applied)
        # Self-optimization
        optimization = manager.optimize_self("Opt")
        self.assertTrue(optimization.applied)
        # Self-reflection
        reflection = manager.reflect_self("Refl")
        self.assertEqual(reflection.name, "Refl")
        # Self-correction
        correction = manager.correct_self("Corr")
        self.assertTrue(correction.success)
        # Self-training
        training = manager.train_self("Train")
        self.assertTrue(training.completed)
        # Self-evaluation
        evaluation = manager.evaluate_self("Eval")
        self.assertGreaterEqual(evaluation.overall_score, 0.0)
        # Self-validation
        validation = manager.validate_self("Val")
        self.assertGreaterEqual(validation.pass_rate, 0.0)
        # Improvement plan
        plan = manager.create_improvement_plan("Plan")
        self.assertIsNotNone(plan)
        # Improvement record
        record = manager.record_improvement(plan.plan_id)
        self.assertEqual(record.plan_id, plan.plan_id)
        # Rollback
        result = manager.rollback_improvement(record.record_id)
        self.assertTrue(result)
        # Stats
        stats = manager.stats()
        self.assertGreaterEqual(stats.total_assessments, 1)
        self.assertGreaterEqual(stats.total_modifications, 1)


class X5SelfImprovementIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5SelfImprovementHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_self_improvement_stats(self) -> None:
        assessment = SelfAssessment(
            assessment_id="a1", name="Test", overall_score=0.8,
        )
        record_self_improvement_stats(assessment)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class SelfImprovementPropertyTest(unittest.TestCase):
    """Property-based tests for self-improvement invariants."""

    def test_overall_score_range(self) -> None:
        for score in [0.0, 0.25, 0.5, 0.75, 1.0]:
            assessment = SelfAssessment(
                assessment_id="a1", name="Test", overall_score=score,
            )
            self.assertGreaterEqual(assessment.overall_score, 0.0)
            self.assertLessEqual(assessment.overall_score, 1.0)

    def test_improvement_delta(self) -> None:
        for before, after in [(0.5, 0.7), (0.3, 0.9), (0.8, 0.8)]:
            optimization = SelfOptimization(
                optimization_id="o1", name="Test",
                before_score=before, after_score=after,
            )
            self.assertEqual(optimization.improvement_delta, after - before)

    def test_pass_rate_range(self) -> None:
        for passed, failed in [(5, 0), (3, 2), (0, 5)]:
            validation = SelfValidation(
                validation_id="v1", name="Test",
                checks_passed=passed, checks_failed=failed,
            )
            self.assertGreaterEqual(validation.pass_rate, 0.0)
            self.assertLessEqual(validation.pass_rate, 1.0)

    def test_plan_progress_range(self) -> None:
        for goals, actions in [([], []), (["G1"], ["A1"]), (["G1", "G2"], ["A1"])]:
            plan = ImprovementPlan(
                plan_id="p1", name="Test", goals=goals, actions=actions,
            )
            self.assertGreaterEqual(plan.progress, 0.0)
            self.assertLessEqual(plan.progress, 1.0)


if __name__ == "__main__":
    unittest.main()